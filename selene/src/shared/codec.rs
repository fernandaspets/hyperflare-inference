// SPDX-License-Identifier: Apache-2.0

//! Lossless packets for one rank's share of a cache page or continuation row.
//!
//! Each packet partitions the padded rank share into independent frames:
//! - 128x128 float32 recurrent state matrices use a bit-exact 64-pivot low-rank
//!   predictor with 4-lane residual low-bit packing and standard Zstandard
//!   compression on the residual bit-widths.
//! - Other typed fields apply byte-lane shuffle or compound page value/scale
//!   splitting followed by standard Zstandard compression.
//! - Any frame whose encoded payload does not shrink is stored literally.

use super::packed::{crc32, crc32_chunks};
use rayon::prelude::*;
use std::cell::RefCell;
use std::io::{Error, ErrorKind, Result};

pub use super::packed::Checksum;

const MAGIC: u32 = u32::from_le_bytes(*b"ZKV1");
const VERSION: u32 = 1;
const HEADER: usize = 16;
const ENTRY: usize = 4;
const RAW_FLAG: u32 = 1 << 31;
const MAX_UNIT: usize = 256 << 20;
const MAX_FRAMES: usize = 65536;
pub(crate) const MATRIX_BYTES: usize = 65536;
pub(crate) const MATRIX_ELEMS: usize = 16384;
const MATRIX_GROUP: usize = 4;
const MATRIX_MAX_LOW_BYTES: usize = 3968 * 4 * 4;
const MAX_BYTE_FRAME: usize = 65_536;
const MAX_FRAME_BUF: usize = 135_168;
pub(crate) const PAGE_SCALE_TMP: usize = 4096;
const PAR_CRC_MIN: usize = 1 << 20;
const PAR_CRC_CHUNK: usize = 1 << 20;

pub fn cpu_pool() -> Result<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<std::result::Result<rayon::ThreadPool, String>> =
        std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(1, 24))
            .unwrap_or(4);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("flare-kv-codec-{i}"))
            .start_handler(|_| {
                #[cfg(unix)]
                // SAFETY: lowering codec worker thread priority keeps host encode/decode
                // from preempting the model worker or CUDA launch threads.
                unsafe {
                    libc::nice(10);
                }
            })
            .build()
            .map_err(|e| format!("cannot start KV codec pool: {e}"))
    })
    .as_ref()
    .map_err(|e| Error::other(e.clone()))
}

pub(crate) fn crc32_par(bytes: &[u8], pool: Option<&rayon::ThreadPool>) -> u32 {
    let Some(pool) = pool.filter(|p| p.current_num_threads() > 1 && bytes.len() >= PAR_CRC_MIN)
    else {
        return crc32(bytes);
    };
    let chunk_len = bytes
        .len()
        .div_ceil(pool.current_num_threads())
        .clamp(256 << 10, PAR_CRC_CHUNK);
    pool.install(|| {
        bytes
            .par_chunks(chunk_len)
            .fold(crc32fast::Hasher::new, |mut h, chunk| {
                h.update(chunk);
                h
            })
            .reduce(crc32fast::Hasher::new, |mut a, b| {
                a.combine(&b);
                a
            })
    })
    .finalize()
}

pub(crate) fn crc32_chunks_par(chunks: &[&[u8]], pool: Option<&rayon::ThreadPool>) -> u32 {
    if chunks.len() == 1 {
        return crc32_par(chunks[0], pool);
    }
    let total: usize = chunks.iter().map(|c| c.len()).sum();
    let Some(pool) = pool.filter(|p| p.current_num_threads() > 1 && total >= PAR_CRC_MIN) else {
        return crc32_chunks(chunks);
    };
    pool.install(|| {
        chunks
            .par_iter()
            .fold(crc32fast::Hasher::new, |mut h, chunk| {
                h.update(chunk);
                h
            })
            .reduce(crc32fast::Hasher::new, |mut a, b| {
                a.combine(&b);
                a
            })
    })
    .finalize()
}

// Public Zstandard parameters tuned for 16 KiB per-block Huffman adaptation and L1-resident hashing.
const ZSTD_LEVEL: i32 = 1;
const ZSTD_WINDOW_LOG: u32 = 14;
const ZSTD_HASH_LOG: u32 = 10;
const ZSTD_MIN_MATCH: u32 = 7;

fn invalid(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, message)
}

/// Each field describes a contiguous interval of the padded rank share.
#[derive(Clone, Copy, Debug)]
pub struct Field {
    pub offset: usize,
    pub length: usize,
    pub encoding: Encoding,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Bytes,
    Bfloat16,
    Float32Matrix128,
    Convolution20,
    Convolution32,
    Latent528,
    Index132,
    Fp8Page512,
    WindowFp4,
    LatentFp4,
    Latent576,
}

/// Physical block geometry for compound KV page encodings (shared by CPU and GPU codecs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageSpec {
    pub kind: u32,
    pub block: usize,
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
    pub scale_w: u32,
    pub planar: i32,
}

impl Encoding {
    pub fn page_spec(self) -> Option<PageSpec> {
        Some(match self {
            Self::Latent528 => PageSpec { kind: 40, block: 135_168, rows: 256, cols: 512, stride: 528, scale_w: 4, planar: 0 },
            Self::Index132 => PageSpec { kind: 41, block: 8_448, rows: 64, cols: 128, stride: 128, scale_w: 4, planar: 1 },
            Self::Fp8Page512 => PageSpec { kind: 42, block: 32_768, rows: 64, cols: 512, stride: 512, scale_w: 1, planar: 0 },
            Self::WindowFp4 => PageSpec { kind: 45, block: 33_792, rows: 64, cols: 512, stride: 528, scale_w: 1, planar: 0 },
            Self::LatentFp4 => PageSpec { kind: 47, block: 18_432, rows: 64, cols: 256, stride: 288, scale_w: 1, planar: 0 },
            Self::Latent576 => PageSpec { kind: 48, block: 73_728, rows: 128, cols: 512, stride: 576, scale_w: 1, planar: 0 },
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Transform {
    Raw,
    Shuffle(u32),
    PageSplit(u32),
    MatrixGroup(usize),
}

#[derive(Clone, Copy, Debug)]
pub struct Frame {
    offset: usize,
    raw_bytes: usize,
    transform: Transform,
}

impl Frame {
    fn raw_bytes(&self) -> usize {
        self.raw_bytes
    }
}

unsafe extern "C" {
    fn kv_predict_pack_f32_128(
        raw_mat: *const u8,
        widths_out: *mut u8,
        low_out: *mut u8,
        lane_u32s: *mut u16,
    ) -> usize;
    fn kv_unpack_restore_f32_128(
        raw_mat: *mut u8,
        widths_in: *const u8,
        low_in: *const u8,
        low_len: usize,
        lane_u32s: *const u16,
    ) -> i32;
    fn kv_byte_shuffle(dst: *mut u8, src: *const u8, n: usize, width: u32, decode: bool);
    fn kv_page_split_shuffle(
        dst: *mut u8,
        src: *const u8,
        n: usize,
        kind: u32,
        decode: bool,
        tmp: *mut u8,
    ) -> i32;
}

pub(crate) fn unpack_restore_f32_128(
    raw_mat: &mut [u8],
    widths_in: &[u8],
    low_in: &[u8],
    lane_u32s: &[u16; 4],
) -> Result<()> {
    if raw_mat.len() != MATRIX_BYTES || widths_in.len() != MATRIX_ELEMS {
        return Err(invalid("matrix decode buffer length mismatch"));
    }
    let rc = unsafe {
        kv_unpack_restore_f32_128(
            raw_mat.as_mut_ptr(),
            widths_in.as_ptr(),
            low_in.as_ptr(),
            low_in.len(),
            lane_u32s.as_ptr(),
        )
    };
    if rc < 0 {
        return Err(invalid("invalid residual data in matrix frame"));
    }
    Ok(())
}

pub(crate) fn byte_shuffle_decode(dst: &mut [u8], src: &[u8], width: u32) {
    assert_eq!(dst.len(), src.len());
    assert!(width > 0 && src.len().is_multiple_of(width as usize));
    unsafe {
        kv_byte_shuffle(dst.as_mut_ptr(), src.as_ptr(), src.len(), width, true);
    }
}

pub(crate) fn page_split_decode(
    dst: &mut [u8],
    src: &[u8],
    kind: u32,
    tmp: &mut [u8],
) -> Result<()> {
    if dst.len() != src.len() || tmp.len() < PAGE_SCALE_TMP {
        return Err(invalid("page split decode buffer length mismatch"));
    }
    let ok = unsafe {
        kv_page_split_shuffle(
            dst.as_mut_ptr(),
            src.as_ptr(),
            src.len(),
            kind,
            true,
            tmp.as_mut_ptr(),
        )
    };
    if ok < 0 {
        return Err(invalid("page split inverse transform failed"));
    }
    Ok(())
}

struct WorkerState {
    cctx: zstd_safe::CCtx<'static>,
    dctx: zstd_safe::DCtx<'static>,
    widths: Vec<u8>,
    low: Vec<u8>,
    shuffle: Vec<u8>,
    comp: Vec<u8>,
    tmp: Vec<u8>,
}

impl WorkerState {
    fn new() -> Self {
        let mut cctx = zstd_safe::CCtx::create();
        use zstd_safe::CParameter;
        cctx.set_parameter(CParameter::CompressionLevel(ZSTD_LEVEL))
            .expect("zstd compression level");
        cctx.set_parameter(CParameter::WindowLog(ZSTD_WINDOW_LOG))
            .expect("zstd window log");
        cctx.set_parameter(CParameter::HashLog(ZSTD_HASH_LOG))
            .expect("zstd hash log");
        cctx.set_parameter(CParameter::MinMatch(ZSTD_MIN_MATCH))
            .expect("zstd min match");
        cctx.set_parameter(CParameter::ChecksumFlag(false))
            .expect("zstd checksum flag");
        cctx.set_parameter(CParameter::ContentSizeFlag(false))
            .expect("zstd content size flag");
        let dctx = zstd_safe::DCtx::create();
        Self {
            cctx,
            dctx,
            widths: vec![0; MATRIX_GROUP * MATRIX_ELEMS],
            low: vec![0; MATRIX_GROUP * (8 + MATRIX_MAX_LOW_BYTES)],
            shuffle: vec![0; MAX_FRAME_BUF],
            comp: vec![0; zstd_safe::compress_bound(MAX_FRAME_BUF)],
            tmp: vec![0; PAGE_SCALE_TMP],
        }
    }

    fn compress(&mut self, src: &[u8]) -> Result<usize> {
        self.cctx
            .compress2(&mut self.comp, src)
            .map_err(|_| invalid("zstd frame compression failed"))
    }

    fn decompress(&mut self, dst: &mut [u8], src: &[u8]) -> Result<()> {
        let n = self
            .dctx
            .decompress(dst, src)
            .map_err(|_| invalid("invalid zstd data in codec frame"))?;
        if n != dst.len() {
            return Err(invalid("zstd frame decompressed to unexpected length"));
        }
        Ok(())
    }
}

thread_local! {
    static WORKER: RefCell<Option<WorkerState>> = const { RefCell::new(None) };
}

fn with_worker<T>(f: impl FnOnce(&mut WorkerState) -> T) -> T {
    WORKER.with(|cell| {
        let mut slot = cell.borrow_mut();
        let state = slot.get_or_insert_with(WorkerState::new);
        f(state)
    })
}

fn encode_frame(state: &mut WorkerState, frame: &Frame, source: &[u8], out: &mut [u8]) -> Result<u32> {
    let raw = &source[frame.offset..frame.offset + frame.raw_bytes];
    debug_assert_eq!(out.len(), frame.raw_bytes);
    match frame.transform {
        Transform::MatrixGroup(count) => {
            let mut lpos = 0usize;
            for i in 0..count {
                let mat = &raw[i * MATRIX_BYTES..(i + 1) * MATRIX_BYTES];
                let mut lanes = [0u16; 4];
                // widths covers MATRIX_GROUP * MATRIX_ELEMS; low covers MATRIX_GROUP * (8 + MATRIX_MAX_LOW_BYTES).
                let lb = unsafe {
                    kv_predict_pack_f32_128(
                        mat.as_ptr(),
                        state.widths.as_mut_ptr().add(i * MATRIX_ELEMS),
                        state.low.as_mut_ptr().add(lpos + 8),
                        lanes.as_mut_ptr(),
                    )
                };
                for (l, words) in lanes.iter().enumerate() {
                    state.low[lpos + 2 * l..lpos + 2 * l + 2].copy_from_slice(&words.to_le_bytes());
                }
                lpos += 8 + lb;
            }
            let wlen = count * MATRIX_ELEMS;
            let zlen = state
                .cctx
                .compress2(&mut state.comp, &state.widths[..wlen])
                .map_err(|_| invalid("zstd matrix width compression failed"))?;
            let total = 4 + zlen + lpos;
            if total >= frame.raw_bytes {
                out.copy_from_slice(raw);
                return Ok(RAW_FLAG | frame.raw_bytes as u32);
            }
            out[..4].copy_from_slice(&(zlen as u32).to_le_bytes());
            out[4..4 + zlen].copy_from_slice(&state.comp[..zlen]);
            out[4 + zlen..total].copy_from_slice(&state.low[..lpos]);
            Ok(total as u32)
        }
        Transform::Raw => {
            let zlen = state.compress(raw)?;
            if zlen >= frame.raw_bytes {
                out.copy_from_slice(raw);
                return Ok(RAW_FLAG | frame.raw_bytes as u32);
            }
            out[..zlen].copy_from_slice(&state.comp[..zlen]);
            Ok(zlen as u32)
        }
        Transform::Shuffle(width) => {
            let n = frame.raw_bytes;
            // shuffle holds MAX_BYTE_FRAME >= n; raw has length n.
            unsafe {
                kv_byte_shuffle(state.shuffle.as_mut_ptr(), raw.as_ptr(), n, width, false);
            }
            let zlen = state
                .cctx
                .compress2(&mut state.comp, &state.shuffle[..n])
                .map_err(|_| invalid("zstd frame compression failed"))?;
            if zlen >= n {
                out.copy_from_slice(raw);
                return Ok(RAW_FLAG | n as u32);
            }
            out[..zlen].copy_from_slice(&state.comp[..zlen]);
            Ok(zlen as u32)
        }
        Transform::PageSplit(kind) => {
            let n = frame.raw_bytes;
            // shuffle holds MAX_BYTE_FRAME >= n; tmp holds PAGE_SCALE_TMP.
            let ok = unsafe {
                kv_page_split_shuffle(
                    state.shuffle.as_mut_ptr(),
                    raw.as_ptr(),
                    n,
                    kind,
                    false,
                    state.tmp.as_mut_ptr(),
                )
            };
            if ok < 0 {
                return Err(invalid("page split transform failed"));
            }
            let zlen = state
                .cctx
                .compress2(&mut state.comp, &state.shuffle[..n])
                .map_err(|_| invalid("zstd frame compression failed"))?;
            if zlen >= n {
                out.copy_from_slice(raw);
                return Ok(RAW_FLAG | n as u32);
            }
            out[..zlen].copy_from_slice(&state.comp[..zlen]);
            Ok(zlen as u32)
        }
    }
}

fn decode_frame(
    state: &mut WorkerState,
    frame: &Frame,
    is_raw: bool,
    payload: &[u8],
    dst: &mut [u8],
) -> Result<()> {
    debug_assert_eq!(dst.len(), frame.raw_bytes);
    if is_raw {
        if payload.len() != frame.raw_bytes {
            return Err(invalid("raw codec frame length mismatch"));
        }
        dst.copy_from_slice(payload);
        return Ok(());
    }
    match frame.transform {
        Transform::MatrixGroup(count) => {
            if payload.len() < 4 {
                return Err(invalid("short matrix codec frame"));
            }
            let zlen = u32::from_le_bytes(payload[..4].try_into().unwrap()) as usize;
            let Some(rest) = payload.get(4..) else {
                return Err(invalid("short matrix codec frame"));
            };
            let Some((zwidths, low_all)) = rest.split_at_checked(zlen) else {
                return Err(invalid("matrix width stream exceeds frame"));
            };
            let wlen = count * MATRIX_ELEMS;
            let n = state
                .dctx
                .decompress(&mut state.widths[..wlen], zwidths)
                .map_err(|_| invalid("invalid zstd data in matrix width stream"))?;
            if n != wlen {
                return Err(invalid("matrix width stream length mismatch"));
            }
            let mut lpos = 0usize;
            for i in 0..count {
                let header = low_all
                    .get(lpos..lpos + 8)
                    .ok_or_else(|| invalid("truncated matrix lane header"))?;
                let mut lanes = [0u16; 4];
                let mut lb = 0usize;
                for l in 0..4 {
                    lanes[l] = u16::from_le_bytes([header[2 * l], header[2 * l + 1]]);
                    lb += usize::from(lanes[l]) * 4;
                }
                let lane_slice = low_all
                    .get(lpos + 8..lpos + 8 + lb)
                    .ok_or_else(|| invalid("truncated matrix low-bit lanes"))?;
                let mat = &mut dst[i * MATRIX_BYTES..(i + 1) * MATRIX_BYTES];
                // widths slice is MATRIX_ELEMS bytes; lane_slice has exact length lb.
                let rc = unsafe {
                    kv_unpack_restore_f32_128(
                        mat.as_mut_ptr(),
                        state.widths.as_ptr().add(i * MATRIX_ELEMS),
                        lane_slice.as_ptr(),
                        lb,
                        lanes.as_ptr(),
                    )
                };
                if rc < 0 {
                    return Err(invalid("invalid residual data in matrix frame"));
                }
                lpos += 8 + lb;
            }
            if lpos != low_all.len() {
                return Err(invalid("trailing bytes in matrix codec frame"));
            }
            Ok(())
        }
        Transform::Raw => state.decompress(dst, payload),
        Transform::Shuffle(width) => {
            let n = frame.raw_bytes;
            let got = state
                .dctx
                .decompress(&mut state.shuffle[..n], payload)
                .map_err(|_| invalid("invalid zstd data in codec frame"))?;
            if got != n {
                return Err(invalid("zstd frame decompressed to unexpected length"));
            }
            // shuffle holds n bytes; dst has length n.
            unsafe {
                kv_byte_shuffle(dst.as_mut_ptr(), state.shuffle.as_ptr(), n, width, true);
            }
            Ok(())
        }
        Transform::PageSplit(kind) => {
            let n = frame.raw_bytes;
            let got = state
                .dctx
                .decompress(&mut state.shuffle[..n], payload)
                .map_err(|_| invalid("invalid zstd data in codec frame"))?;
            if got != n {
                return Err(invalid("zstd frame decompressed to unexpected length"));
            }
            // shuffle holds n bytes; dst has length n; tmp holds PAGE_SCALE_TMP.
            let ok = unsafe {
                kv_page_split_shuffle(
                    dst.as_mut_ptr(),
                    state.shuffle.as_ptr(),
                    n,
                    kind,
                    true,
                    state.tmp.as_mut_ptr(),
                )
            };
            if ok < 0 {
                return Err(invalid("page split inverse transform failed"));
            }
            Ok(())
        }
    }
}

#[derive(Clone, Debug)]
pub struct Plan {
    fields: Vec<Field>,
    frames: Vec<Frame>,
    original_bytes: usize,
}

impl Plan {
    /// Padding and untyped intervals are included byte for byte.
    pub fn new(original_bytes: usize, fields: &[Field]) -> Result<Self> {
        if original_bytes == 0 || original_bytes > MAX_UNIT {
            return Err(invalid("codec unit size outside supported range"));
        }
        let mut plan = Self {
            fields: fields.to_vec(),
            frames: Vec::new(),
            original_bytes,
        };
        let mut end = 0;
        for field in fields {
            if field.offset < end
                || field.length == 0
                || field
                    .offset
                    .checked_add(field.length)
                    .is_none_or(|n| n > original_bytes)
            {
                return Err(invalid("invalid codec field extent"));
            }
            plan.bytes(end, field.offset - end)?;
            plan.field(*field)?;
            end = field.offset + field.length;
        }
        plan.bytes(end, original_bytes - end)?;
        Ok(plan)
    }

    fn push(&mut self, offset: usize, raw_bytes: usize, transform: Transform) -> Result<()> {
        if self.frames.len() >= MAX_FRAMES {
            return Err(invalid("too many codec frames"));
        }
        self.frames.push(Frame {
            offset,
            raw_bytes,
            transform,
        });
        Ok(())
    }

    fn bytes(&mut self, offset: usize, size: usize) -> Result<()> {
        for start in (0..size).step_by(MAX_BYTE_FRAME) {
            let n = (size - start).min(MAX_BYTE_FRAME);
            self.push(offset + start, n, Transform::Raw)?;
        }
        Ok(())
    }

    fn field(&mut self, field: Field) -> Result<()> {
        use Encoding::*;
        let Field {
            offset,
            length,
            encoding,
        } = field;
        let multiple = |size: usize| {
            if length.is_multiple_of(size) {
                Ok(())
            } else {
                Err(invalid("field length disagrees with codec geometry"))
            }
        };
        match encoding {
            Bytes => self.bytes(offset, length)?,
            Float32Matrix128 => {
                multiple(MATRIX_BYTES)?;
                if offset % 4 != 0 {
                    return Err(invalid("unaligned codec matrix"));
                }
                let total = length / MATRIX_BYTES;
                for m0 in (0..total).step_by(MATRIX_GROUP) {
                    let count = (total - m0).min(MATRIX_GROUP);
                    self.push(
                        offset + m0 * MATRIX_BYTES,
                        count * MATRIX_BYTES,
                        Transform::MatrixGroup(count),
                    )?;
                }
            }
            Bfloat16 | Convolution20 | Convolution32 => {
                let width = match encoding {
                    Bfloat16 => 2usize,
                    Convolution20 => 20,
                    _ => 32,
                };
                multiple(width)?;
                let chunk = (MAX_BYTE_FRAME / width) * width;
                for start in (0..length).step_by(chunk) {
                    let n = (length - start).min(chunk);
                    self.push(offset + start, n, Transform::Shuffle(width as u32))?;
                }
            }
            Latent528 | Index132 | Fp8Page512 | WindowFp4 | LatentFp4 | Latent576 => {
                let spec = encoding.page_spec().unwrap();
                multiple(spec.block)?;
                let chunk = (MAX_BYTE_FRAME / spec.block).max(1) * spec.block;
                for start in (0..length).step_by(chunk) {
                    let n = (length - start).min(chunk);
                    self.push(offset + start, n, Transform::PageSplit(spec.kind))?;
                }
            }
        }
        Ok(())
    }

    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    pub fn original_bytes(&self) -> usize {
        self.original_bytes
    }

    pub fn metadata(&self) -> usize {
        HEADER + self.frames.len() * ENTRY
    }

    pub fn max_packet(&self) -> usize {
        self.metadata() + self.original_bytes
    }

    fn entries(&self, packet: &[u8], total: usize) -> Result<Vec<(bool, std::ops::Range<usize>)>> {
        let word = |p| u32::from_le_bytes(packet[p..p + 4].try_into().unwrap());
        if packet.len() < self.metadata()
            || total < self.metadata()
            || total > self.max_packet()
            || word(0) != MAGIC
            || word(4) != VERSION
            || word(8) as usize != self.frames.len()
            || word(12) as usize != self.original_bytes
        {
            return Err(invalid("invalid codec packet header"));
        }
        let mut pos = self.metadata();
        let mut ranges = Vec::with_capacity(self.frames.len());
        for (frame, entry) in self
            .frames
            .iter()
            .zip(packet[HEADER..self.metadata()].chunks_exact(ENTRY))
        {
            let word = u32::from_le_bytes(entry.try_into().unwrap());
            let is_raw = (word & RAW_FLAG) != 0;
            let len = (word & !RAW_FLAG) as usize;
            if is_raw {
                if len != frame.raw_bytes() || len > total - pos {
                    return Err(invalid("invalid raw codec frame extent"));
                }
            } else if len == 0 || len >= frame.raw_bytes() || len > total - pos {
                return Err(invalid("invalid codec frame payload extent"));
            }
            ranges.push((is_raw, pos..pos + len));
            pos += len;
        }
        if pos != total {
            return Err(invalid("trailing codec packet bytes"));
        }
        Ok(ranges)
    }

    fn encode_in(
        &self,
        source: &[u8],
        out: &mut [u8],
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<(usize, u32, u32)> {
        if source.len() != self.original_bytes {
            return Err(invalid("codec input size mismatch"));
        }
        if out.len() < self.max_packet() {
            return Err(invalid("codec packet buffer too small"));
        }
        let metadata = self.metadata();
        for (chunk, word) in out[..HEADER].chunks_exact_mut(4).zip([
            MAGIC,
            VERSION,
            self.frames.len() as u32,
            source.len() as u32,
        ]) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        let (directory, payload) = out.split_at_mut(metadata);
        let entries = &mut directory[HEADER..];
        let (pos, orig_hasher, payload_hasher) = if let Some(pool) =
            pool.filter(|p| p.current_num_threads() > 1 && self.frames.len() > 1)
        {
            // Frames partition 0..original_bytes contiguously in ascending offset order, so
            // `split_at_mut` hands each Rayon task its exact disjoint output slot safely.
            let mut slots: Vec<&mut [u8]> = Vec::with_capacity(self.frames.len());
            let mut rest = &mut payload[..self.original_bytes];
            for frame in &self.frames {
                let (slot, tail) = rest.split_at_mut(frame.raw_bytes);
                slots.push(slot);
                rest = tail;
            }
            let (orig_h, payload_h) = pool.install(|| {
                self.frames
                    .par_iter()
                    .zip(entries.par_chunks_exact_mut(ENTRY))
                    .zip(slots.into_par_iter())
                    .try_fold(
                        || (crc32fast::Hasher::new(), crc32fast::Hasher::new()),
                        |(mut orig_h, mut payload_h), ((frame, entry), slot)| -> Result<_> {
                            let word = with_worker(|state| encode_frame(state, frame, source, slot))?;
                            entry.copy_from_slice(&word.to_le_bytes());
                            let len = (word & !RAW_FLAG) as usize;
                            debug_assert!(
                                len <= frame.raw_bytes,
                                "encoded frame length {len} exceeded raw frame width {}",
                                frame.raw_bytes
                            );
                            orig_h.update(&source[frame.offset..frame.offset + frame.raw_bytes]);
                            payload_h.update(&slot[..len]);
                            Ok((orig_h, payload_h))
                        },
                    )
                    // ORDERING INVARIANT: `crc32fast::Hasher::combine` is non-commutative;
                    // correctness relies on Rayon `IndexedParallelIterator::try_reduce`
                    // combining left-to-right in ascending frame order.
                    .try_reduce(
                        || (crc32fast::Hasher::new(), crc32fast::Hasher::new()),
                        |(mut oa, mut pa), (ob, pb)| {
                            oa.combine(&ob);
                            pa.combine(&pb);
                            Ok((oa, pa))
                        },
                    )
            })?;
            let mut pos = 0usize;
            for (frame, entry) in self.frames.iter().zip(entries.chunks_exact(ENTRY)) {
                let word = u32::from_le_bytes(entry.try_into().unwrap());
                let len = (word & !RAW_FLAG) as usize;
                if frame.offset != pos {
                    payload.copy_within(frame.offset..frame.offset + len, pos);
                }
                pos += len;
            }
            (pos, orig_h, payload_h)
        } else {
            // Single-threaded fast path: each encoded frame is <= `frame.raw_bytes`, so
            // `pos <= frame.offset` holds inductively and frames can be written directly into
            // their final compacted offset without a post-encode `copy_within` pass.
            let mut pos = 0usize;
            let mut orig_h = crc32fast::Hasher::new();
            let mut payload_h = crc32fast::Hasher::new();
            with_worker(|state| -> Result<()> {
                for (frame, entry) in self.frames.iter().zip(entries.chunks_exact_mut(ENTRY)) {
                    let slot = &mut payload[pos..pos + frame.raw_bytes];
                    let word = encode_frame(state, frame, source, slot)?;
                    entry.copy_from_slice(&word.to_le_bytes());
                    let len = (word & !RAW_FLAG) as usize;
                    debug_assert!(
                        len <= frame.raw_bytes,
                        "encoded frame length {len} exceeded raw frame width {}",
                        frame.raw_bytes
                    );
                    orig_h.update(&source[frame.offset..frame.offset + frame.raw_bytes]);
                    payload_h.update(&slot[..len]);
                    pos += len;
                }
                Ok(())
            })?;
            (pos, orig_h, payload_h)
        };
        let mut stored_h = crc32fast::Hasher::new();
        stored_h.update(directory);
        stored_h.combine(&payload_hasher);
        Ok((metadata + pos, orig_hasher.finalize(), stored_h.finalize()))
    }

    fn decode_chunks(
        &self,
        chunks: &[&[u8]],
        dst: &mut [u8],
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<u32> {
        if dst.len() != self.original_bytes {
            return Err(invalid("codec destination size mismatch"));
        }
        let input = Source::new(chunks)?;
        let ranges = self.entries(&input.range(0..self.metadata())?, input.len())?;
        if let Some(pool) =
            pool.filter(|p| p.current_num_threads() > 1 && self.frames.len() > 1)
        {
            let mut targets: Vec<&mut [u8]> = Vec::with_capacity(self.frames.len());
            let mut rest = &mut *dst;
            for frame in &self.frames {
                let (target, tail) = rest.split_at_mut(frame.raw_bytes);
                targets.push(target);
                rest = tail;
            }
            let orig_h = pool.install(|| {
                self.frames
                    .par_iter()
                    .zip(ranges.par_iter())
                    .zip(targets.into_par_iter())
                    .try_fold(
                        crc32fast::Hasher::new,
                        |mut orig_h, ((frame, &(is_raw, ref range)), target)| -> Result<_> {
                            let bytes = input.range(range.clone())?;
                            with_worker(|state| decode_frame(state, frame, is_raw, &bytes, target))?;
                            orig_h.update(target);
                            Ok(orig_h)
                        },
                    )
                    // ORDERING INVARIANT: `crc32fast::Hasher::combine` is non-commutative;
                    // correctness relies on Rayon `IndexedParallelIterator::try_reduce`
                    // combining left-to-right in ascending frame order.
                    .try_reduce(crc32fast::Hasher::new, |mut a, b| {
                        a.combine(&b);
                        Ok(a)
                    })
            })?;
            Ok(orig_h.finalize())
        } else {
            let mut orig_h = crc32fast::Hasher::new();
            with_worker(|state| -> Result<()> {
                for (frame, (is_raw, range)) in self.frames.iter().zip(ranges) {
                    let bytes = input.range(range)?;
                    let target = &mut dst[frame.offset..frame.offset + frame.raw_bytes];
                    decode_frame(state, frame, is_raw, &bytes, target)?;
                    orig_h.update(target);
                }
                Ok(())
            })?;
            Ok(orig_h.finalize())
        }
    }

    /// Encode a rank share during VRAM -> DRAM capture into `out` (`ZKV1` packet or `Literal` raw).
    /// Returns `(PackedUnit, bytes_written_to_out)`.
    pub fn encode_capture(
        &self,
        mut unit: super::wire::PackedUnit,
        profile: &[u8; 32],
        source: &[u8],
        out: &mut [u8],
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<(super::wire::PackedUnit, usize)> {
        if source.len() != self.original_bytes {
            return Err(invalid("codec input size mismatch"));
        }
        if out.len() < self.max_packet() {
            return Err(invalid("codec capture buffer too small"));
        }
        let (used, original_crc, stored_crc) = self.encode_in(source, out, pool)?;
        unit.original_length = source.len() as u64;
        if used < source.len() {
            unit.representation = super::wire::packed_unit::Representation::Packet as i32;
            unit.profile = profile.to_vec();
            unit.stored_crc = stored_crc;
            unit.original_crc = original_crc;
            unit.stored_length = used as u64;
            unit.raw_xxh3 = 0;
            Ok((unit, used))
        } else {
            out[..source.len()].copy_from_slice(source);
            unit.representation = super::wire::packed_unit::Representation::Literal as i32;
            unit.profile.clear();
            unit.stored_length = source.len() as u64;
            unit.stored_crc = 0;
            unit.original_crc = 0;
            unit.raw_xxh3 = super::record::checksum(source);
            Ok((unit, source.len()))
        }
    }

    /// Check the stored CRC before decoding and the original CRC before releasing the output.
    pub fn decode_checked(
        &self,
        chunks: &[&[u8]],
        dst: &mut [u8],
        stored_crc: u32,
        original_crc: u32,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<()> {
        if crc32_chunks_par(chunks, pool) != stored_crc {
            return Err(Error::new(ErrorKind::InvalidData, Checksum::Stored));
        }
        let decoded_crc = self.decode_chunks(chunks, dst, pool)?;
        if decoded_crc != original_crc {
            return Err(Error::new(ErrorKind::InvalidData, Checksum::Original));
        }
        Ok(())
    }
}

const SOURCE_INLINE_CHUNKS: usize = 16;

enum Source<'a> {
    Single(&'a [u8]),
    Multi {
        chunks: &'a [&'a [u8]],
        ends_inline: [usize; SOURCE_INLINE_CHUNKS],
        ends_heap: Vec<usize>,
        len: usize,
    },
}

impl<'a> Source<'a> {
    fn new(chunks: &'a [&'a [u8]]) -> Result<Self> {
        if chunks.len() == 1 {
            return Ok(Self::Single(chunks[0]));
        }
        let mut len = 0usize;
        if chunks.len() <= SOURCE_INLINE_CHUNKS {
            let mut ends_inline = [0usize; SOURCE_INLINE_CHUNKS];
            for (dst, s) in ends_inline.iter_mut().zip(chunks) {
                len = len
                    .checked_add(s.len())
                    .ok_or_else(|| invalid("packet length overflow"))?;
                *dst = len;
            }
            Ok(Self::Multi {
                chunks,
                ends_inline,
                ends_heap: Vec::new(),
                len,
            })
        } else {
            let mut ends_heap = Vec::with_capacity(chunks.len());
            for s in chunks {
                len = len
                    .checked_add(s.len())
                    .ok_or_else(|| invalid("packet length overflow"))?;
                ends_heap.push(len);
            }
            Ok(Self::Multi {
                chunks,
                ends_inline: [0; SOURCE_INLINE_CHUNKS],
                ends_heap,
                len,
            })
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Single(s) => s.len(),
            Self::Multi { len, .. } => *len,
        }
    }

    fn range(&self, range: std::ops::Range<usize>) -> Result<std::borrow::Cow<'a, [u8]>> {
        match self {
            Self::Single(s) => {
                if range.end > s.len() || range.is_empty() {
                    return Err(invalid("short codec packet"));
                }
                Ok(std::borrow::Cow::Borrowed(&s[range]))
            }
            Self::Multi {
                chunks,
                ends_inline,
                ends_heap,
                len,
            } => {
                if range.end > *len || range.is_empty() {
                    return Err(invalid("short codec packet"));
                }
                let ends: &[usize] = if ends_heap.is_empty() {
                    &ends_inline[..chunks.len()]
                } else {
                    ends_heap
                };
                let i = ends.partition_point(|&end| end <= range.start);
                let start = range.start - (ends[i] - chunks[i].len());
                let first = &chunks[i][start..];
                if first.len() >= range.len() {
                    return Ok(std::borrow::Cow::Borrowed(&first[..range.len()]));
                }
                let mut frame = Vec::with_capacity(range.len());
                frame.extend_from_slice(first);
                for chunk in &chunks[i + 1..] {
                    let n = chunk.len().min(range.len() - frame.len());
                    frame.extend_from_slice(&chunk[..n]);
                    if frame.len() == range.len() {
                        break;
                    }
                }
                Ok(std::borrow::Cow::Owned(frame))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" {
        fn kv_predict_pack_f32_128_scalar(
            raw_mat: *const u8,
            widths_out: *mut u8,
            low_out: *mut u8,
            lane_u32s: *mut u16,
        ) -> usize;
        fn kv_unpack_restore_f32_128_scalar(
            raw_mat: *mut u8,
            widths_in: *const u8,
            low_in: *const u8,
            low_len: usize,
            lane_u32s: *const u16,
        ) -> i32;
    }

    fn encode_checked_packet(
        plan: &Plan,
        raw: &[u8],
        dst: &mut [u8],
        pool: Option<&rayon::ThreadPool>,
    ) -> (super::super::wire::PackedUnit, Vec<u8>) {
        let mut out = vec![0u8; plan.max_packet()];
        let (unit, used) = plan
            .encode_capture(Default::default(), &[7; 32], raw, &mut out, pool)
            .unwrap();
        out.truncate(used);
        if unit.representation == super::super::wire::packed_unit::Representation::Packet as i32 {
            plan.decode_checked(&[&out], dst, unit.stored_crc, unit.original_crc, pool)
                .unwrap();
        } else {
            dst.copy_from_slice(&out);
        }
        assert_eq!(dst, raw);
        (unit, out)
    }

    #[test]
    fn fragmented_packet_checks_both_crcs_and_rejects_corruption_and_truncation() {
        let raw: Vec<u8> = (0..4096).map(|j| ((j / 8) % 2) as u8).collect();
        let plan = Plan::new(raw.len(), &[]).unwrap();
        let mut dst = vec![0u8; raw.len()];
        let (_, packet) = encode_checked_packet(&plan, &raw, &mut dst, None);
        assert!(packet.len() < raw.len());
        let stored = crc32(&packet);
        let original = crc32(&raw);
        let spans = packet.chunks(19).collect::<Vec<_>>();
        dst.fill(0xa5);
        plan.decode_checked(&spans, &mut dst, stored, original, None)
            .unwrap();
        assert_eq!(dst, raw);
        assert!(plan
            .decode_checked(&spans, &mut dst, stored ^ 1, original, None)
            .is_err());
        assert!(plan
            .decode_checked(&spans, &mut dst, stored, original ^ 1, None)
            .is_err());

        let mut damaged = packet.clone();
        damaged[plan.metadata()] ^= 0xff;
        assert!(plan
            .decode_checked(&[&damaged], &mut dst, crc32(&damaged), original, None)
            .is_err());
        for cut in 0..packet.len() {
            let truncated = &packet[..cut];
            assert!(plan
                .decode_checked(&[truncated], &mut dst, crc32(truncated), original, None)
                .is_err());
        }
    }

    #[test]
    fn partial_sizes_restore_only_requested_bytes() {
        for size in [1, 255, 256, 257, 1023, 4095, 4097, 16385, 65535, 65537, 262_145] {
            let raw: Vec<u8> = (0..size).map(|i| ((i / 3 + i / 29) % 7) as u8).collect();
            let plan = Plan::new(size, &[]).unwrap();
            let mut guarded = vec![0xff; size + 2];
            let (unit, packet) = encode_checked_packet(&plan, &raw, &mut guarded[1..=size], None);
            guarded[1..=size].fill(0xa5);
            if unit.representation == super::super::wire::packed_unit::Representation::Packet as i32 {
                plan.decode_checked(
                    &[&packet],
                    &mut guarded[1..=size],
                    crc32(&packet),
                    crc32(&raw),
                    None,
                )
                .unwrap();
            } else {
                guarded[1..=size].copy_from_slice(&packet);
            }
            assert_eq!(&guarded[1..=size], raw);
            assert_eq!((guarded[0], guarded[size + 1]), (0xff, 0xff));
        }
    }

    #[test]
    fn matrix_simd_matches_scalar_across_edge_cases_and_rejects_malformed_lanes() {
        let mut cases = Vec::new();
        // Structured floats with pivot ties and zero pivots.
        let mut tie_case = Vec::with_capacity(MATRIX_BYTES);
        for col in 0..128 {
            for row in 0..128 {
                let word = match row % 4 {
                    0 => 0,
                    1 => 0x3f80_0000 | (((col & 1) as u32) << 31),
                    2 => 1u32 << ((row + col) % 32),
                    _ => (1u32 << ((row + col) % 32)).wrapping_sub(1),
                };
                tie_case.extend_from_slice(&word.to_le_bytes());
            }
        }
        cases.push(tie_case);
        // Subnormals, -0, NaNs, infinities, and normal floats.
        let mut special = Vec::with_capacity(MATRIX_BYTES);
        let mut rng = 0xdead_beefu32;
        for i in 0..MATRIX_ELEMS {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let word = match i % 7 {
                0 => 0u32,
                1 => 0x8000_0000u32,
                2 => 1u32 << (i % 23),
                3 => 0x7f80_0000u32,
                4 => 0x7fc0_0001u32 | (rng & 0x3fffff),
                5 => (((rng & 0xffff) as i32 - 32768) as f32 / 32768.0).to_bits(),
                _ => rng,
            };
            special.extend_from_slice(&word.to_le_bytes());
        }
        cases.push(special);

        for raw in cases {
            let mut w_simd = vec![0u8; MATRIX_ELEMS];
            let mut l_simd = vec![0u8; MATRIX_MAX_LOW_BYTES];
            let mut lanes_simd = [0u16; 4];
            let n_simd = unsafe {
                kv_predict_pack_f32_128(
                    raw.as_ptr(),
                    w_simd.as_mut_ptr(),
                    l_simd.as_mut_ptr(),
                    lanes_simd.as_mut_ptr(),
                )
            };
            let mut w_ref = vec![0u8; MATRIX_ELEMS];
            let mut l_ref = vec![0u8; MATRIX_MAX_LOW_BYTES];
            let mut lanes_ref = [0u16; 4];
            let n_ref = unsafe {
                kv_predict_pack_f32_128_scalar(
                    raw.as_ptr(),
                    w_ref.as_mut_ptr(),
                    l_ref.as_mut_ptr(),
                    lanes_ref.as_mut_ptr(),
                )
            };
            assert_eq!(lanes_simd, lanes_ref);
            assert_eq!(n_simd, n_ref);
            assert_eq!(w_simd, w_ref);
            assert_eq!(&l_simd[..n_simd], &l_ref[..n_ref]);

            let mut out_simd = vec![0xa5u8; MATRIX_BYTES];
            let mut out_ref = vec![0xa5u8; MATRIX_BYTES];
            assert_eq!(
                unsafe {
                    kv_unpack_restore_f32_128(
                        out_simd.as_mut_ptr(),
                        w_simd.as_ptr(),
                        l_simd.as_ptr(),
                        n_simd,
                        lanes_simd.as_ptr(),
                    )
                },
                0
            );
            assert_eq!(
                unsafe {
                    kv_unpack_restore_f32_128_scalar(
                        out_ref.as_mut_ptr(),
                        w_ref.as_ptr(),
                        l_ref.as_ptr(),
                        n_ref,
                        lanes_ref.as_ptr(),
                    )
                },
                0
            );
            assert_eq!(out_simd, raw);
            assert_eq!(out_ref, raw);

            // Corrupt width > 32 must fail cleanly.
            let mut bad_w = w_simd.clone();
            bad_w[0] = 33;
            assert!(
                unsafe {
                    kv_unpack_restore_f32_128(
                        out_simd.as_mut_ptr(),
                        bad_w.as_ptr(),
                        l_simd.as_ptr(),
                        n_simd,
                        lanes_simd.as_ptr(),
                    )
                } < 0
            );

            // Shortening lane 0 by one word must fail cleanly.
            if lanes_simd[0] > 0 {
                let mut bad_lanes = lanes_simd;
                bad_lanes[0] -= 1;
                assert!(
                    unsafe {
                        kv_unpack_restore_f32_128(
                            out_simd.as_mut_ptr(),
                            w_simd.as_ptr(),
                            l_simd.as_ptr(),
                            n_simd - 4,
                            bad_lanes.as_ptr(),
                        )
                    } < 0
                );
            }
        }
    }

    #[test]
    fn typed_units_preserve_bits_including_padding_and_raw_fallback() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for (kind, size) in [
            (Encoding::Float32Matrix128, MATRIX_BYTES * 2),
            (Encoding::Latent528, 135_168),
            (Encoding::Index132, 8_448),
            (Encoding::Fp8Page512, 32_768),
            (Encoding::Convolution20, 20_000),
            (Encoding::Convolution32, 32_768),
            (Encoding::Bfloat16, 6_144),
            (Encoding::WindowFp4, 33_792),
            (Encoding::LatentFp4, 18_432),
            (Encoding::Latent576, 73_728),
        ] {
            let mut state = 2026u32;
            let mut raw: Vec<u8> = (0..size + 16)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 24) as u8
                })
                .collect();
            raw[4..20].copy_from_slice(&[
                0, 0, 0, 128, 1, 0, 0, 0, 0, 0, 128, 127, 37, 2, 192, 127,
            ]);
            let plan = Plan::new(
                raw.len(),
                &[Field {
                    offset: 4,
                    length: size,
                    encoding: kind,
                }],
            )
            .unwrap();
            let mut dst = vec![1; raw.len()];
            let (unit, packet) = encode_checked_packet(&plan, &raw, &mut dst, None);
            dst.fill(0xa5);
            let (par_unit, parallel) = encode_checked_packet(&plan, &raw, &mut dst, Some(&pool));
            assert_eq!(packet, parallel);
            assert_eq!(unit, par_unit);
            let profile = [7; 32];
            if unit.representation == super::super::wire::packed_unit::Representation::Packet as i32 {
                assert_eq!(unit.profile, profile);
                assert_eq!(unit.original_length, raw.len() as u64);
                assert_eq!(unit.stored_length, packet.len() as u64);
                assert_eq!(unit.stored_crc, crc32(&packet));
                assert_eq!(unit.original_crc, crc32(&raw));
            }
        }
    }

    #[test]
    fn large_zero_row_compresses_and_round_trips_in_parallel() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let raw = vec![0u8; 9 << 20];
        let mut dst = vec![1; raw.len()];
        let plan = Plan::new(raw.len(), &[]).unwrap();
        let (_, packet) = encode_checked_packet(&plan, &raw, &mut dst, Some(&pool));
        assert!(packet.len() < 8192);
        dst.fill(0xa5);
        plan.decode_checked(&[&packet], &mut dst, crc32(&packet), crc32(&raw), Some(&pool))
            .unwrap();
        assert_eq!(dst, raw);
    }

    #[test]
    fn page_spec_invariants_and_latent576_split_geometry() {
        for enc in [
            Encoding::Latent528,
            Encoding::Index132,
            Encoding::Fp8Page512,
            Encoding::WindowFp4,
            Encoding::LatentFp4,
            Encoding::Latent576,
        ] {
            let spec = enc.page_spec().expect("page spec");
            let nval = spec.rows * spec.cols;
            let ns = spec.block - nval;
            assert!(spec.block <= MAX_FRAME_BUF);
            assert!(nval <= spec.block);
            assert_eq!(ns % spec.rows, 0);
            if spec.scale_w > 1 {
                assert!(ns <= PAGE_SCALE_TMP);
            }
            if spec.planar == 0 {
                assert_eq!(spec.rows * spec.stride, spec.block);
            }
        }

        // Verify exact 128x(512 + 64) forward and inverse split for Latent576 (kind 48).
        let spec = Encoding::Latent576.page_spec().unwrap();
        assert_eq!(
            (spec.kind, spec.block, spec.rows, spec.cols, spec.stride, spec.scale_w, spec.planar),
            (48, 73_728, 128, 512, 576, 1, 0)
        );
        let mut raw = vec![0u8; spec.block];
        for r in 0..128usize {
            for c in 0..512usize {
                raw[r * 576 + c] = ((r * 3 + c) & 0x7f) as u8;
            }
            for c in 0..64usize {
                raw[r * 576 + 512 + c] = (0x80 | ((r + c * 5) & 0x7f)) as u8;
            }
        }
        let mut split = vec![0u8; spec.block];
        let mut restored = vec![0xa5u8; spec.block];
        let mut tmp = vec![0u8; PAGE_SCALE_TMP];
        assert_eq!(
            unsafe {
                kv_page_split_shuffle(
                    split.as_mut_ptr(),
                    raw.as_ptr(),
                    raw.len(),
                    spec.kind,
                    false,
                    tmp.as_mut_ptr(),
                )
            },
            0
        );
        for r in 0..128usize {
            assert_eq!(
                &split[r * 512..(r + 1) * 512],
                &raw[r * 576..r * 576 + 512]
            );
            assert_eq!(
                &split[65_536 + r * 64..65_536 + (r + 1) * 64],
                &raw[r * 576 + 512..r * 576 + 576]
            );
        }
        page_split_decode(&mut restored, &split, spec.kind, &mut tmp).unwrap();
        assert_eq!(restored, raw);

        // Non-multiples of 73_728 are rejected; multi-block fields round-trip and reject corruption.
        for bad_len in [576usize, 73_727, 73_729] {
            assert!(
                Plan::new(
                    bad_len,
                    &[Field {
                        offset: 0,
                        length: bad_len,
                        encoding: Encoding::Latent576,
                    }]
                )
                .is_err()
            );
        }
        let mut two_blocks = Vec::with_capacity(spec.block * 2);
        two_blocks.extend_from_slice(&raw);
        two_blocks.extend_from_slice(&raw);
        let plan = Plan::new(
            two_blocks.len(),
            &[Field {
                offset: 0,
                length: two_blocks.len(),
                encoding: Encoding::Latent576,
            }],
        )
        .unwrap();
        let mut dst = vec![0u8; two_blocks.len()];
        let (unit, mut pkt) = encode_checked_packet(&plan, &two_blocks, &mut dst, None);
        assert_eq!(
            unit.representation,
            super::super::wire::packed_unit::Representation::Packet as i32
        );
        pkt[plan.metadata()] ^= 0xff;
        assert!(
            plan.decode_checked(&[&pkt], &mut dst, crc32(&pkt), unit.original_crc, None)
                .is_err()
        );
    }

    #[test]
    fn fused_crc_inplace_encode_and_zero_alloc_source_match_reference() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        // 1. crc32_par / crc32_chunks_par parity across empty, boundary, >1 MiB, and multi-chunk spans.
        for len in [0usize, 1, 19, 65_536, PAR_CRC_MIN - 1, PAR_CRC_MIN, PAR_CRC_MIN + 1, 3_287_040]
        {
            let data: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(131) ^ (i >> 7)) & 0xff) as u8)
                .collect();
            let expected = crc32(&data);
            assert_eq!(crc32_par(&data, None), expected, "1t crc32_par len={len}");
            assert_eq!(crc32_par(&data, Some(&pool)), expected, "4t crc32_par len={len}");
            if len > 0 {
                for n_chunks in [1usize, 2, 7, 16, 23] {
                    let step = len.div_ceil(n_chunks).max(1);
                    let spans: Vec<&[u8]> = data.chunks(step).collect();
                    assert_eq!(crc32_chunks_par(&spans, None), expected);
                    assert_eq!(crc32_chunks_par(&spans, Some(&pool)), expected);
                }
            }
        }
        assert_eq!(crc32_chunks_par(&[], Some(&pool)), crc32(&[]));

        // 2. Source Single, inline Multi (<=16 chunks, incl. empty chunks), and heap Multi (>16 chunks).
        let blob: Vec<u8> = (0..1024).map(|i| (i * 37 + 11) as u8).collect();
        let single_chunks = [&blob[..]];
        let single = Source::new(&single_chunks).unwrap();
        assert!(matches!(single, Source::Single(_)));
        assert_eq!(single.range(13..777).unwrap().as_ref(), &blob[13..777]);
        assert!(single.range(0..0).is_err());
        assert!(single.range(0..1025).is_err());

        let mut with_empties: Vec<&[u8]> = vec![&[]];
        with_empties.extend(blob.chunks(128));
        with_empties.push(&[]);
        assert!(with_empties.len() <= SOURCE_INLINE_CHUNKS);
        let inline_src = Source::new(&with_empties).unwrap();
        for (a, b) in [(0, 1), (0, 128), (127, 129), (100, 950), (0, 1024)] {
            assert_eq!(inline_src.range(a..b).unwrap().as_ref(), &blob[a..b]);
        }

        let many: Vec<&[u8]> = blob.chunks(31).collect();
        assert!(many.len() > SOURCE_INLINE_CHUNKS);
        let heap_src = Source::new(&many).unwrap();
        for (a, b) in [(0, 31), (30, 63), (17, 999), (0, 1024)] {
            assert_eq!(heap_src.range(a..b).unwrap().as_ref(), &blob[a..b]);
        }
        assert!(Source::new(&[]).unwrap().range(0..1).is_err());

        // 3. Bit-exact encode_capture / decode_checked parity between 1-thread (in-place) and
        //    4-thread (parallel + compact), covering mixed fields, padding gaps, literal fallback,
        //    multi-chunk decode, and Checksum::Stored vs Checksum::Original error precedence.
        let lat_sz = Encoding::Latent576.page_spec().unwrap().block;
        let idx_sz = Encoding::Index132.page_spec().unwrap().block;
        let total_len = 8 + lat_sz + 12 + idx_sz + 4 + MATRIX_BYTES + 16;
        let plan = Plan::new(
            total_len,
            &[
                Field {
                    offset: 8,
                    length: lat_sz,
                    encoding: Encoding::Latent576,
                },
                Field {
                    offset: 8 + lat_sz + 12,
                    length: idx_sz,
                    encoding: Encoding::Index132,
                },
                Field {
                    offset: 8 + lat_sz + 12 + idx_sz + 4,
                    length: MATRIX_BYTES,
                    encoding: Encoding::Float32Matrix128,
                },
            ],
        )
        .unwrap();

        let compressible: Vec<u8> = (0..total_len)
            .map(|i| (((i / 5) ^ (i / 29)) & 0x1f) as u8)
            .collect();
        let profile = [0x3cu8; 32];
        let mut out_1t = vec![0xee; plan.max_packet()];
        let mut out_4t = vec![0xdd; plan.max_packet()];
        let (u1, n1) = plan
            .encode_capture(Default::default(), &profile, &compressible, &mut out_1t, None)
            .unwrap();
        let (u4, n4) = plan
            .encode_capture(
                Default::default(),
                &profile,
                &compressible,
                &mut out_4t,
                Some(&pool),
            )
            .unwrap();
        assert_eq!(
            u1.representation,
            super::super::wire::packed_unit::Representation::Packet as i32
        );
        assert_eq!(n1, n4);
        assert_eq!(u1, u4);
        assert_eq!(&out_1t[..n1], &out_4t[..n4]);
        assert_eq!(u1.stored_crc, crc32(&out_1t[..n1]));
        assert_eq!(u1.original_crc, crc32(&compressible));

        // Decode with single-chunk, inline multi-chunk (<=16), and heap multi-chunk (>16).
        let pkt = &out_1t[..n1];
        for n_chunks in [1usize, 8, 25] {
            let step = pkt.len().div_ceil(n_chunks);
            let spans: Vec<&[u8]> = pkt.chunks(step).collect();
            for p in [None, Some(&pool)] {
                let mut dst = vec![0xa5; total_len];
                plan.decode_checked(&spans, &mut dst, u1.stored_crc, u1.original_crc, p)
                    .unwrap();
                assert_eq!(dst, compressible);

                // Wrong stored_crc must yield Checksum::Stored even if original_crc is also wrong.
                let err_stored = plan
                    .decode_checked(&spans, &mut dst, u1.stored_crc ^ 1, u1.original_crc ^ 1, p)
                    .unwrap_err();
                assert_eq!(
                    err_stored.get_ref().and_then(|e| e.downcast_ref::<Checksum>()),
                    Some(&Checksum::Stored)
                );

                // Matching stored_crc with wrong original_crc must yield Checksum::Original.
                let err_orig = plan
                    .decode_checked(&spans, &mut dst, u1.stored_crc, u1.original_crc ^ 1, p)
                    .unwrap_err();
                assert_eq!(
                    err_orig.get_ref().and_then(|e| e.downcast_ref::<Checksum>()),
                    Some(&Checksum::Original)
                );
            }
        }

        // Incompressible pseudo-random payload must fall back identically to Literal on 1t and 4t.
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let random: Vec<u8> = (0..131_072)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 56) as u8
            })
            .collect();
        let raw_plan = Plan::new(random.len(), &[]).unwrap();
        let mut lit_1t = vec![0; raw_plan.max_packet()];
        let mut lit_4t = vec![0; raw_plan.max_packet()];
        let (lu1, ln1) = raw_plan
            .encode_capture(Default::default(), &profile, &random, &mut lit_1t, None)
            .unwrap();
        let (lu4, ln4) = raw_plan
            .encode_capture(Default::default(), &profile, &random, &mut lit_4t, Some(&pool))
            .unwrap();
        assert_eq!(
            lu1.representation,
            super::super::wire::packed_unit::Representation::Literal as i32
        );
        assert_eq!(lu1, lu4);
        assert_eq!(ln1, random.len());
        assert_eq!(ln1, ln4);
        assert_eq!(&lit_1t[..ln1], random.as_slice());
        assert_eq!(&lit_4t[..ln4], random.as_slice());
        assert_eq!(lu1.raw_xxh3, super::super::record::checksum(&random));
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_codec_encode_capture_and_decode_checked() {
        use std::hint::black_box;
        use std::time::Instant;

        // Build a 40-layer DeepSeek-shaped KV page: 40 x (Latent576 73,728 B + Index132 8,448 B) = 3,287,040 B.
        let lat_sz = Encoding::Latent576.page_spec().unwrap().block;
        let idx_sz = Encoding::Index132.page_spec().unwrap().block;
        let mut fields = Vec::with_capacity(80);
        let mut off = 0usize;
        for _ in 0..40 {
            fields.push(Field {
                offset: off,
                length: lat_sz,
                encoding: Encoding::Latent576,
            });
            off += lat_sz;
            fields.push(Field {
                offset: off,
                length: idx_sz,
                encoding: Encoding::Index132,
            });
            off += idx_sz;
        }
        let page_plan = Plan::new(off, &fields).unwrap();
        let mut page_raw = vec![0u8; off];
        let mut st = 0x1234_5678u64;
        for (i, b) in page_raw.iter_mut().enumerate() {
            // Structured low-entropy-per-lane KV pattern (~45-55% compression ratio).
            if (i & 7) == 0 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            }
            let lane = i % 576;
            *b = if lane >= 512 {
                // Exponent scales cluster tightly around 124..131.
                124u8.wrapping_add(((st >> ((i & 7) * 8)) as u8) & 7)
            } else {
                // Quantized FP8 values with realistic exponent/mantissa clustering.
                let q = ((st >> ((i & 3) * 8)) as u8) & 0x1f;
                0x38u8.wrapping_add(q ^ ((lane & 3) as u8))
            };
        }

        // Build an 8 MiB Float32Matrix128 recurrent-state row (128 matrices).
        let mat_len = MATRIX_BYTES * 128;
        let mat_plan = Plan::new(
            mat_len,
            &[Field {
                offset: 0,
                length: mat_len,
                encoding: Encoding::Float32Matrix128,
            }],
        )
        .unwrap();
        let mut mat_raw = vec![0u8; mat_len];
        let mut ms = 0xdead_beef_cafe_1234u64;
        for (m, chunk) in mat_raw.chunks_exact_mut(4).enumerate() {
            ms = ms.wrapping_mul(6364136223846793005).wrapping_add(1);
            let exp = 120u32 + (((ms >> 56) as u32) & 7);
            let mant = ((ms >> 32) as u32) & 0x0007_ffff;
            let sign = ((m as u32) & 1) << 31;
            let bits = sign | (exp << 23) | mant;
            chunk.copy_from_slice(&bits.to_le_bytes());
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let profile = [0x5au8; 32];
        let mut page_out = vec![0u8; page_plan.max_packet()];
        let mut page_dst = vec![0u8; page_raw.len()];
        let mut mat_out = vec![0u8; mat_plan.max_packet()];
        let mut mat_dst = vec![0u8; mat_raw.len()];

        // Warm up Zstd contexts & thread pool.
        let (page_unit, page_used) = page_plan
            .encode_capture(Default::default(), &profile, &page_raw, &mut page_out, Some(&pool))
            .unwrap();
        assert_eq!(
            page_unit.representation,
            super::super::wire::packed_unit::Representation::Packet as i32
        );
        page_plan
            .decode_checked(
                &[&page_out[..page_used]],
                &mut page_dst,
                page_unit.stored_crc,
                page_unit.original_crc,
                Some(&pool),
            )
            .unwrap();
        assert_eq!(page_dst, page_raw);

        let (mat_unit, mat_used) = mat_plan
            .encode_capture(Default::default(), &profile, &mat_raw, &mut mat_out, Some(&pool))
            .unwrap();
        assert_eq!(
            mat_unit.representation,
            super::super::wire::packed_unit::Representation::Packet as i32
        );
        mat_plan
            .decode_checked(
                &[&mat_out[..mat_used]],
                &mut mat_dst,
                mat_unit.stored_crc,
                mat_unit.original_crc,
                Some(&pool),
            )
            .unwrap();
        assert_eq!(mat_dst, mat_raw);

        // 1. 1-thread encode_capture on 3.29 MiB 40-layer DeepSeek page (20 iters).
        let iters_1t = 20usize;
        let t0 = Instant::now();
        let mut chk = 0u64;
        for _ in 0..iters_1t {
            let (u, used) = page_plan
                .encode_capture(
                    Default::default(),
                    &profile,
                    black_box(&page_raw),
                    &mut page_out,
                    None,
                )
                .unwrap();
            chk ^= (u.stored_crc as u64) | ((u.original_crc as u64) << 32) ^ (used as u64);
        }
        let enc_1t_us = t0.elapsed().as_secs_f64() * 1e6;

        // 2. 1-thread decode_checked (contiguous single-chunk) on 3.29 MiB page (40 iters).
        let page_pkt = page_out[..page_used].to_vec();
        let iters_dec_1t = 40usize;
        let t0 = Instant::now();
        for _ in 0..iters_dec_1t {
            page_plan
                .decode_checked(
                    black_box(&[&page_pkt[..]]),
                    &mut page_dst,
                    page_unit.stored_crc,
                    page_unit.original_crc,
                    None,
                )
                .unwrap();
            chk ^= u64::from(page_dst[0]) ^ (u64::from(page_dst[page_dst.len() - 1]) << 8);
        }
        let dec_1t_us = t0.elapsed().as_secs_f64() * 1e6;

        // 3. 4-thread encode_capture on 3.29 MiB 40-layer DeepSeek page (40 iters).
        let iters_4t = 40usize;
        let t0 = Instant::now();
        for _ in 0..iters_4t {
            let (u, used) = page_plan
                .encode_capture(
                    Default::default(),
                    &profile,
                    black_box(&page_raw),
                    &mut page_out,
                    Some(&pool),
                )
                .unwrap();
            chk ^= (u.stored_crc as u64) | ((u.original_crc as u64) << 32) ^ (used as u64);
        }
        let enc_4t_us = t0.elapsed().as_secs_f64() * 1e6;

        // 4. 4-thread decode_checked (contiguous + 16-chunk fragmented) on 3.29 MiB page (60 iters each).
        let frag_chunk = page_pkt.len().div_ceil(16);
        let page_frags: Vec<&[u8]> = page_pkt.chunks(frag_chunk).collect();
        let iters_dec_4t = 60usize;
        let t0 = Instant::now();
        for _ in 0..iters_dec_4t {
            page_plan
                .decode_checked(
                    black_box(&[&page_pkt[..]]),
                    &mut page_dst,
                    page_unit.stored_crc,
                    page_unit.original_crc,
                    Some(&pool),
                )
                .unwrap();
        }
        let dec_4t_us = t0.elapsed().as_secs_f64() * 1e6;

        let t0 = Instant::now();
        for _ in 0..iters_dec_4t {
            page_plan
                .decode_checked(
                    black_box(&page_frags),
                    &mut page_dst,
                    page_unit.stored_crc,
                    page_unit.original_crc,
                    Some(&pool),
                )
                .unwrap();
        }
        let dec_4t_frag_us = t0.elapsed().as_secs_f64() * 1e6;

        // 5. 4-thread encode_capture & decode_checked on 8 MiB Float32Matrix128 row (20 iters).
        let mat_pkt = mat_out[..mat_used].to_vec();
        let iters_mat = 20usize;
        let t0 = Instant::now();
        for _ in 0..iters_mat {
            let (u, used) = mat_plan
                .encode_capture(
                    Default::default(),
                    &profile,
                    black_box(&mat_raw),
                    &mut mat_out,
                    Some(&pool),
                )
                .unwrap();
            chk ^= (u.stored_crc as u64) ^ (u.original_crc as u64) ^ (used as u64);
        }
        let mat_enc_4t_us = t0.elapsed().as_secs_f64() * 1e6;

        let t0 = Instant::now();
        for _ in 0..iters_mat {
            mat_plan
                .decode_checked(
                    black_box(&[&mat_pkt[..]]),
                    &mut mat_dst,
                    mat_unit.stored_crc,
                    mat_unit.original_crc,
                    Some(&pool),
                )
                .unwrap();
        }
        let mat_dec_4t_us = t0.elapsed().as_secs_f64() * 1e6;

        // 6. Standalone 4-thread crc32_par on 3.29 MiB page (200 iters).
        let t0 = Instant::now();
        let mut crc_acc = 0u32;
        for _ in 0..200 {
            crc_acc ^= crc32_par(black_box(&page_raw), Some(&pool));
        }
        let crc_4t_us = t0.elapsed().as_secs_f64() * 1e6;

        println!(
            "BENCH enc_1t_us={enc_1t_us:.2} dec_1t_us={dec_1t_us:.2} enc_4t_us={enc_4t_us:.2} dec_4t_us={dec_4t_us:.2} dec_4t_frag_us={dec_4t_frag_us:.2} mat_enc_4t_us={mat_enc_4t_us:.2} mat_dec_4t_us={mat_dec_4t_us:.2} crc_4t_us={crc_4t_us:.2} page_used={page_used} mat_used={mat_used} page_scrc={:08x} page_ocrc={:08x} mat_scrc={:08x} mat_ocrc={:08x} chk={chk:016x} crc_acc={crc_acc:08x}",
            page_unit.stored_crc,
            page_unit.original_crc,
            mat_unit.stored_crc,
            mat_unit.original_crc,
        );
    }
}
