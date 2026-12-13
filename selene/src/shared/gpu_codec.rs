// SPDX-License-Identifier: Apache-2.0

//! Plan layout, wire parser, and pure-Rust CPU decoder for the GPU-edge lossless checkpoint codec
//! (`GKV1/v2/64-pivots-rans32`).
//!
//! Keeping `GpuPlan` and `decode_checked_cpu` in `flare-selene` (without any CUDA Driver API
//! dependency) lets `cpu` mode and Helios share profile planning, workspace budgeting, and
//! bit-exact `GKV1/v2` CPU decoding while `helios` owns the GPU execution engine.

use super::codec::{
    Checksum, Encoding, MATRIX_BYTES, MATRIX_ELEMS, PAGE_SCALE_TMP, Plan, byte_shuffle_decode,
    crc32_chunks_par, page_split_decode, unpack_restore_f32_128,
};
use rayon::prelude::*;
use std::cell::RefCell;
use std::io::{Error, ErrorKind, Result};

pub const MAGIC: u32 = u32::from_le_bytes(*b"GKV1");
pub const VERSION: u32 = 2;
pub const HEADER_BYTES: usize = 24;
pub const RAW_FLAG: u32 = 1 << 31;
pub const ANS_CHUNK: usize = 65536;
pub const MAX_LANE_U32S: usize = 3968;
pub const LANE_STRIDE: usize = MAX_LANE_U32S + 2;

const RANS_LANES: usize = 32;
const RANS_PROB_BITS: u32 = 12;
const RANS_PROB_SCALE: u32 = 1 << RANS_PROB_BITS; // 4096
const RANS_L: u32 = 1 << 16; // 65536
const RANS_HDR_RESERVE: usize = 640;
const RANS_LANE_CAP_U16: usize = 1152;
pub const RANS_SLOT_STRIDE: usize = RANS_HDR_RESERVE + RANS_LANES * RANS_LANE_CAP_U16 * 2; // 74368 B
pub const CRC_BLOCKS: usize = 256;
pub const MAX_PAGE_BATCH: usize = 64;
const TARGET_PAGE_BATCH_BYTES: usize = 16 << 20;

/// One contiguous GPU device memory span belonging to a rank's page or row share.
#[derive(Clone, Copy, Debug)]
pub struct DeviceSpan {
    pub device: u64,
    pub offset: usize,
    pub length: usize,
}

fn invalid(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, msg.into())
}

#[derive(Clone, Copy, Debug)]
pub struct CopyOp {
    /// Offset in the transformed staging buffer.
    pub trans_offset: usize,
    /// Offset in the coalesced rANS batch buffer.
    pub ans_offset: usize,
    pub length: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct TransformOp {
    pub offset: usize,
    pub length: usize,
    pub encoding: Encoding,
}

/// Validated `GKV1/v2` packet header, chunk directory, and matrix lane table shared by CPU and
/// GPU decoders so both enforce identical wire invariants.
#[derive(Clone, Debug)]
pub struct ParsedHeader {
    pub chunk_pkt_offs: Vec<u32>,
    pub chunk_words: Vec<u32>,
    pub lane_offs: Vec<u32>,
    pub lane_u32s: Vec<u16>,
    pub low_offset: usize,
    pub low_bytes: usize,
}

/// Static GPU/CPU transform & coalesced 32-way rANS chunk plan derived from a validated [`Plan`].
#[derive(Clone, Debug)]
pub struct GpuPlan {
    id: u64,
    original_bytes: usize,
    num_mats: usize,
    matrix_offsets: Vec<u64>,
    transforms: Vec<TransformOp>,
    coalesce: Vec<CopyOp>,
    chunk_offsets: Vec<usize>,
    chunk_sizes: Vec<usize>,
    ans_total_bytes: usize,
}

impl GpuPlan {
    pub fn from_plan(plan: &Plan) -> Result<Self> {
        let original_bytes = plan.original_bytes();
        let fields = plan.fields();

        // Build complete non-overlapping interval list, tagging untyped alignment gaps separately
        // from explicit `Encoding::Bytes` fields so all-zero padding lands in its own RLE pool
        // instead of polluting high-entropy byte fields.
        let mut intervals: Vec<(TransformOp, bool)> = Vec::new();
        let mut end = 0usize;
        for &f in fields {
            if f.offset > end {
                intervals.push((
                    TransformOp {
                        offset: end,
                        length: f.offset - end,
                        encoding: Encoding::Bytes,
                    },
                    true,
                ));
            }
            intervals.push((
                TransformOp {
                    offset: f.offset,
                    length: f.length,
                    encoding: f.encoding,
                },
                false,
            ));
            end = f.offset + f.length;
        }
        if end < original_bytes {
            intervals.push((
                TransformOp {
                    offset: end,
                    length: original_bytes - end,
                    encoding: Encoding::Bytes,
                },
                true,
            ));
        }

        // Partition intervals into matrix fields and homogeneous lane pools so every rANS chunk
        // sees a single byte-lane distribution.
        let mut matrix_offsets = Vec::new();
        let mut transforms = Vec::new();
        let mut pools: std::collections::BTreeMap<(u32, u32), Vec<(usize, usize)>> =
            std::collections::BTreeMap::new();

        for (op, is_gap) in intervals {
            match op.encoding {
                Encoding::Float32Matrix128 => {
                    let count = op.length / MATRIX_BYTES;
                    for i in 0..count {
                        matrix_offsets.push((op.offset + i * MATRIX_BYTES) as u64);
                    }
                }
                Encoding::Bytes => {
                    transforms.push(op);
                    let key = if is_gap { (u32::MAX, 0) } else { (0, 0) };
                    pools.entry(key).or_default().push((op.offset, op.length));
                }
                Encoding::Bfloat16 | Encoding::Convolution20 | Encoding::Convolution32 => {
                    // Conv20 (10x bf16) and Conv32 (16x bf16) share BF16 2-byte lane structure.
                    transforms.push(TransformOp {
                        offset: op.offset,
                        length: op.length,
                        encoding: Encoding::Bfloat16,
                    });
                    let half = op.length / 2;
                    let tag = match op.encoding {
                        Encoding::Bfloat16 => 2,
                        Encoding::Convolution20 => 20,
                        _ => 32,
                    };
                    pools.entry((tag, 0)).or_default().push((op.offset, half));
                    pools
                        .entry((tag, 1))
                        .or_default()
                        .push((op.offset + half, half));
                }
                enc => {
                    let spec = enc
                        .page_spec()
                        .ok_or_else(|| invalid("unsupported GKV1 field encoding"))?;
                    transforms.push(op);
                    let nval = spec.rows * spec.cols;
                    let ns = spec.block - nval;
                    let nblocks = op.length / spec.block;
                    for b in 0..nblocks {
                        let base = op.offset + b * spec.block;
                        pools.entry((spec.kind, 0)).or_default().push((base, nval));
                        if ns > 0 {
                            if spec.scale_w > 1 {
                                let lane_len = ns / spec.scale_w as usize;
                                for l in 0..spec.scale_w {
                                    pools.entry((spec.kind, 1 + l)).or_default().push((
                                        base + nval + l as usize * lane_len,
                                        lane_len,
                                    ));
                                }
                            } else {
                                pools
                                    .entry((spec.kind, 1))
                                    .or_default()
                                    .push((base + nval, ns));
                            }
                        }
                    }
                }
            }
        }

        // Assign contiguous ranges inside `ans_in`:
        // 1. Matrix widths come first (at offset 0..num_mats * MATRIX_ELEMS).
        // 2. Each homogeneous non-matrix lane pool follows contiguously.
        let mut chunk_offsets = Vec::new();
        let mut chunk_sizes = Vec::new();
        let mut ans_pos = 0usize;

        let push_chunked =
            |start: usize, len: usize, offs: &mut Vec<usize>, szs: &mut Vec<usize>| {
                if len == 0 {
                    return;
                }
                // Balance chunks evenly across `ceil(len / ANS_CHUNK)` blocks so tail chunks avoid
                // small-chunk rANS table overhead and GPU CTAs stay load-balanced.
                let k = len.div_ceil(ANS_CHUNK);
                let mut p = 0;
                for i in 0..k {
                    let n = (len - p).div_ceil(k - i);
                    offs.push(start + p);
                    szs.push(n);
                    p += n;
                }
            };

        let num_mats = matrix_offsets.len();
        let widths_bytes = num_mats * MATRIX_ELEMS;
        if widths_bytes > 0 {
            push_chunked(0, widths_bytes, &mut chunk_offsets, &mut chunk_sizes);
            ans_pos = widths_bytes;
        }

        let mut coalesce = Vec::new();
        for spans in pools.values() {
            let pool_start = ans_pos;
            for &(trans_offset, length) in spans {
                coalesce.push(CopyOp {
                    trans_offset,
                    ans_offset: ans_pos,
                    length,
                });
                ans_pos += length;
            }
            push_chunked(
                pool_start,
                ans_pos - pool_start,
                &mut chunk_offsets,
                &mut chunk_sizes,
            );
        }

        // Deterministic fingerprint for caching uploaded static plan tables on GPU.
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        mix(original_bytes as u64);
        mix(num_mats as u64);
        mix(chunk_sizes.len() as u64);
        mix(coalesce.len() as u64);
        mix(transforms.len() as u64);
        for t in &transforms {
            mix(t.offset as u64);
            mix(t.length as u64);
            mix(t.encoding as u64);
        }
        for &m in &matrix_offsets {
            mix(m);
        }
        for &o in &chunk_offsets {
            mix(o as u64);
        }
        for &s in &chunk_sizes {
            mix(s as u64);
        }
        for c in &coalesce {
            mix(c.trans_offset as u64);
            mix(c.ans_offset as u64);
            mix(c.length as u64);
        }

        Ok(Self {
            id: h,
            original_bytes,
            num_mats,
            matrix_offsets,
            transforms,
            coalesce,
            chunk_offsets,
            chunk_sizes,
            ans_total_bytes: ans_pos,
        })
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn original_bytes(&self) -> usize {
        self.original_bytes
    }

    pub fn num_chunks(&self) -> usize {
        self.chunk_sizes.len()
    }

    pub fn num_mats(&self) -> usize {
        self.num_mats
    }

    pub fn matrix_offsets(&self) -> &[u64] {
        &self.matrix_offsets
    }

    pub fn transforms(&self) -> &[TransformOp] {
        &self.transforms
    }

    pub fn coalesce(&self) -> &[CopyOp] {
        &self.coalesce
    }

    pub fn chunk_offsets(&self) -> &[usize] {
        &self.chunk_offsets
    }

    pub fn chunk_sizes(&self) -> &[usize] {
        &self.chunk_sizes
    }

    pub fn ans_total_bytes(&self) -> usize {
        self.ans_total_bytes
    }

    pub fn metadata_bytes(&self) -> usize {
        HEADER_BYTES + self.chunk_sizes.len() * 4 + self.num_mats * 8
    }

    pub fn max_packet(&self) -> usize {
        self.metadata_bytes() + self.original_bytes
    }

    /// Maximum number of non-matrix KV pages encoded or decoded together in one GPU wave.
    /// Fits within the row workspace on large-row models (0 extra VRAM) and caps small-page
    /// models near `TARGET_PAGE_BATCH_BYTES` per aliased buffer.
    pub fn page_batch_cap(page: &Self, row: &Self) -> usize {
        if page.original_bytes == 0 || page.num_mats > 0 || page.num_chunks() == 0 {
            return 1;
        }
        let page_slot = page
            .original_bytes
            .max(page.max_packet())
            .max(page.num_chunks() * RANS_SLOT_STRIDE);
        let target = row
            .original_bytes
            .max(row.max_packet())
            .max(TARGET_PAGE_BATCH_BYTES);
        (target / page_slot.max(1)).clamp(1, MAX_PAGE_BATCH)
    }

    /// Estimate fixed device workspace bytes needed for a `(page, row)` plan pair using
    /// the 3-buffer aliased workspace matching `GpuRankCodec::new` (plus cubin module headroom).
    pub fn workspace_bytes_estimate_pair(page: &Self, row: &Self) -> u64 {
        let batch = Self::page_batch_cap(page, row) as u64;
        let max_orig = (page.original_bytes as u64 * batch).max(row.original_bytes as u64);
        let max_pkt = (page.max_packet() as u64 * batch)
            .max(row.max_packet() as u64)
            .max(max_orig);
        let max_mats = page.num_mats.max(row.num_mats).max(1) as u64;
        let max_chunks = (page.num_chunks() as u64 * batch)
            .max(row.num_chunks() as u64)
            .max(1);
        let buf_a = max_orig
            .max(max_pkt)
            .max(max_chunks * RANS_SLOT_STRIDE as u64);
        let buf_b = max_orig.max(max_pkt);
        let buf_c = max_orig.max(max_mats * 4 * LANE_STRIDE as u64 * 4);
        // 3 aliased workspace buffers + small metadata/plan descriptors + 8 MiB cubin headroom.
        buf_a + buf_b + buf_c + (8 << 20)
    }

    /// Validate a `GKV1/v2` packet header, chunk directory, and matrix lane table.
    pub fn parse_packet_header(&self, pkt: &[u8]) -> Result<ParsedHeader> {
        self.parse_packet_header_prefix(pkt, pkt.len())
    }

    /// Parse and validate a `GKV1/v2` packet header directly from scattered packet chunks
    /// without copying the payload into a contiguous staging buffer.
    pub fn parse_packet_header_chunks(&self, chunks: &[&[u8]]) -> Result<(usize, ParsedHeader)> {
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        let meta = self.metadata_bytes();
        if total < meta || total > self.max_packet() {
            return Err(invalid("invalid GKV1 packet length"));
        }
        if let Some(first) = chunks.first()
            && first.len() >= meta
        {
            return Ok((total, self.parse_packet_header_prefix(&first[..meta], total)?));
        }
        let mut header = Vec::with_capacity(meta);
        for c in chunks {
            let need = meta - header.len();
            if need == 0 {
                break;
            }
            let take = c.len().min(need);
            header.extend_from_slice(&c[..take]);
        }
        Ok((total, self.parse_packet_header_prefix(&header, total)?))
    }

    fn parse_packet_header_prefix(&self, pkt: &[u8], total: usize) -> Result<ParsedHeader> {
        let meta = self.metadata_bytes();
        if total < meta || total > self.max_packet() || pkt.len() < meta {
            return Err(invalid("invalid GKV1 packet length"));
        }
        let word = |p: usize| u32::from_le_bytes(pkt[p..p + 4].try_into().unwrap());
        let nc = self.num_chunks();
        if word(0) != MAGIC
            || word(4) != VERSION
            || word(8) as usize != self.original_bytes
            || word(12) as usize != nc
            || word(16) as usize != self.num_mats
        {
            return Err(invalid("invalid GKV1 packet header"));
        }
        let low_bytes = word(20) as usize;
        let dir_end = HEADER_BYTES + nc * 4;
        let total_lanes = self.num_mats * 4;

        let mut chunk_pkt_offs = Vec::with_capacity(nc);
        let mut chunk_words = Vec::with_capacity(nc);
        let mut pos = meta;
        for i in 0..nc {
            let entry = word(HEADER_BYTES + i * 4);
            let is_raw = (entry & RAW_FLAG) != 0;
            let len = (entry & !RAW_FLAG) as usize;
            let expected_raw = self.chunk_sizes[i];
            if len > total - pos {
                return Err(invalid("truncated GKV1 chunk"));
            }
            if is_raw {
                if len != expected_raw {
                    return Err(invalid("invalid GKV1 raw chunk length"));
                }
            } else if len == 0 || len >= expected_raw {
                return Err(invalid("invalid GKV1 compressed chunk length"));
            }
            chunk_pkt_offs.push(pos as u32);
            chunk_words.push(entry);
            pos += len;
        }
        if pos + low_bytes != total {
            return Err(invalid("GKV1 payload length mismatch"));
        }

        let mut lane_offs = Vec::with_capacity(total_lanes);
        let mut lane_u32s = Vec::with_capacity(total_lanes);
        let mut expected_low = 0usize;
        for i in 0..total_lanes {
            let nw = u16::from_le_bytes([pkt[dir_end + i * 2], pkt[dir_end + i * 2 + 1]]);
            if usize::from(nw) > MAX_LANE_U32S {
                return Err(invalid("GKV1 matrix lane exceeds maximum words"));
            }
            lane_offs.push(expected_low as u32);
            lane_u32s.push(nw);
            expected_low += usize::from(nw) * 4;
        }
        if expected_low != low_bytes {
            return Err(invalid("GKV1 matrix low-bit byte count mismatch"));
        }

        Ok(ParsedHeader {
            chunk_pkt_offs,
            chunk_words,
            lane_offs,
            lane_u32s,
            low_offset: pos,
            low_bytes,
        })
    }

    /// Verify `stored_crc`, decode a `GKV1/v2` packet on CPU (optionally using Rayon `pool`),
    /// and verify `original_crc`. Enables `cpu` nodes to natively restore `gpu`-encoded shares.
    pub fn decode_checked_cpu(
        &self,
        chunks: &[&[u8]],
        out: &mut [u8],
        stored_crc: u32,
        original_crc: u32,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<()> {
        if out.len() != self.original_bytes {
            return Err(invalid("GKV1 CPU decode destination length mismatch"));
        }
        if crc32_chunks_par(chunks, pool) != stored_crc {
            return Err(Error::new(ErrorKind::InvalidData, Checksum::Stored));
        }

        // Take per-thread scratch out of the RefCell so re-entrant decode on a rayon
        // worker thread cannot double-borrow, then trim and return it on exit.
        let scratch = CPU_DECODE_SCRATCH.with(|cell| cell.take());
        struct ReturnGuard {
            scratch: CpuDecodeScratch,
        }
        impl Drop for ReturnGuard {
            fn drop(&mut self) {
                self.scratch.trim();
                let returned = std::mem::take(&mut self.scratch);
                CPU_DECODE_SCRATCH.with(|cell| {
                    *cell.borrow_mut() = returned;
                });
            }
        }
        let mut guard = ReturnGuard { scratch };
        {
            let scratch = &mut guard.scratch;
            let pkt: &[u8] = if chunks.len() == 1 {
                chunks[0]
            } else {
                let total: usize = chunks.iter().map(|c| c.len()).sum();
                scratch.pkt_buf.clear();
                scratch.pkt_buf.reserve(total);
                for c in chunks {
                    scratch.pkt_buf.extend_from_slice(c);
                }
                &scratch.pkt_buf
            };

            let hdr = self.parse_packet_header(pkt)?;
            let nc = self.num_chunks();

            // 1. Decode all rANS32 / raw chunks into reusable `ans_buf` (parallelized when `pool` is provided).
            if scratch.ans_buf.len() < self.ans_total_bytes {
                scratch.ans_buf.resize(self.ans_total_bytes, 0);
            }
            let ans_buf = &mut scratch.ans_buf[..self.ans_total_bytes];
            if nc > 0 {
                let mut slices: Vec<&mut [u8]> = Vec::with_capacity(nc);
                let mut rest = &mut *ans_buf;
                for &sz in &self.chunk_sizes {
                    let (head, tail) = rest.split_at_mut(sz);
                    slices.push(head);
                    rest = tail;
                }
                let decode_one = |(dst, (&off, &entry)): (&mut [u8], (&u32, &u32))| {
                    let is_raw = (entry & RAW_FLAG) != 0;
                    let len = (entry & !RAW_FLAG) as usize;
                    let src = &pkt[off as usize..off as usize + len];
                    if is_raw {
                        dst.copy_from_slice(src);
                        Ok(())
                    } else {
                        rans32_decode_chunk(src, dst)
                    }
                };
                if let Some(p) = pool.filter(|p| p.current_num_threads() > 1 && nc > 1) {
                    p.install(|| {
                        slices
                            .into_par_iter()
                            .zip(hdr.chunk_pkt_offs.par_iter().zip(hdr.chunk_words.par_iter()))
                            .try_for_each(decode_one)
                    })?;
                } else {
                    for pair in slices
                        .into_iter()
                        .zip(hdr.chunk_pkt_offs.iter().zip(hdr.chunk_words.iter()))
                    {
                        decode_one(pair)?;
                    }
                }
            }

            // 2. Reconstruct 128x128 float32 matrices via existing SIMD/scalar CPU inverse predictor,
            //    computing per-matrix CRC-32 hashers while each 64 KiB matrix is hot in L1/L2 cache.
            let mut mat_crcs: Vec<crc32fast::Hasher> = Vec::new();
            if self.num_mats > 0 {
                let widths = &ans_buf[..self.num_mats * MATRIX_ELEMS];
                let low_all = &pkt[hdr.low_offset..hdr.low_offset + hdr.low_bytes];
                if let Some(p) = pool.filter(|p| p.current_num_threads() > 1 && self.num_mats > 1) {
                    let mut mat_slices: Vec<(usize, &mut [u8])> = Vec::with_capacity(self.num_mats);
                    let mut cursor = 0usize;
                    let mut rest = &mut *out;
                    for (m, &mat_off) in self.matrix_offsets.iter().enumerate() {
                        let off = mat_off as usize;
                        let (_, tail) = rest.split_at_mut(off - cursor);
                        let (mat_dst, after) = tail.split_at_mut(MATRIX_BYTES);
                        mat_slices.push((m, mat_dst));
                        cursor = off + MATRIX_BYTES;
                        rest = after;
                    }
                    mat_crcs = p.install(|| {
                        mat_slices
                            .into_par_iter()
                            .map(|(m, mat_dst)| -> Result<crc32fast::Hasher> {
                                let mat_lanes = [
                                    hdr.lane_u32s[m * 4],
                                    hdr.lane_u32s[m * 4 + 1],
                                    hdr.lane_u32s[m * 4 + 2],
                                    hdr.lane_u32s[m * 4 + 3],
                                ];
                                let lb: usize =
                                    mat_lanes.iter().map(|&w| usize::from(w) * 4).sum();
                                let lstart = hdr.lane_offs[m * 4] as usize;
                                unpack_restore_f32_128(
                                    mat_dst,
                                    &widths[m * MATRIX_ELEMS..(m + 1) * MATRIX_ELEMS],
                                    &low_all[lstart..lstart + lb],
                                    &mat_lanes,
                                )?;
                                let mut h = crc32fast::Hasher::new();
                                h.update(mat_dst);
                                Ok(h)
                            })
                            .collect::<Result<Vec<_>>>()
                    })?;
                } else {
                    mat_crcs.reserve(self.num_mats);
                    for (m, &mat_off) in self.matrix_offsets.iter().enumerate() {
                        let off = mat_off as usize;
                        let mat_lanes = [
                            hdr.lane_u32s[m * 4],
                            hdr.lane_u32s[m * 4 + 1],
                            hdr.lane_u32s[m * 4 + 2],
                            hdr.lane_u32s[m * 4 + 3],
                        ];
                        let lb: usize = mat_lanes.iter().map(|&w| usize::from(w) * 4).sum();
                        let lstart = hdr.lane_offs[m * 4] as usize;
                        let mat_dst = &mut out[off..off + MATRIX_BYTES];
                        unpack_restore_f32_128(
                            mat_dst,
                            &widths[m * MATRIX_ELEMS..(m + 1) * MATRIX_ELEMS],
                            &low_all[lstart..lstart + lb],
                            &mat_lanes,
                        )?;
                        let mut h = crc32fast::Hasher::new();
                        h.update(mat_dst);
                        mat_crcs.push(h);
                    }
                }
            }

            // 3. Uncoalesce & invert non-matrix transforms while fusing L1-hot CRC-32 verification
            //    so `out` does not require a separate trailing multi-MB `crc32_par` memory pass.
            let computed_original_crc = if self.num_mats == 0 {
                if self.transforms.is_empty() {
                    crc32fast::Hasher::new().finalize()
                } else {
                    if scratch.trans_buf.len() < self.original_bytes {
                        scratch.trans_buf.resize(self.original_bytes, 0);
                    }
                    let trans_buf = &mut scratch.trans_buf[..self.original_bytes];
                    for c in &self.coalesce {
                        trans_buf[c.trans_offset..c.trans_offset + c.length]
                            .copy_from_slice(&ans_buf[c.ans_offset..c.ans_offset + c.length]);
                    }
                    let apply_op =
                        |op: &TransformOp, dst: &mut [u8], tmp: &mut [u8; PAGE_SCALE_TMP]| -> Result<()> {
                            let src = &trans_buf[op.offset..op.offset + op.length];
                            match op.encoding {
                                Encoding::Bytes => {
                                    dst.copy_from_slice(src);
                                    Ok(())
                                }
                                Encoding::Bfloat16 => {
                                    byte_shuffle_decode(dst, src, 2);
                                    Ok(())
                                }
                                enc => {
                                    let spec = enc.page_spec().unwrap();
                                    page_split_decode(dst, src, spec.kind, tmp)
                                }
                            }
                        };
                    if let Some(p) =
                        pool.filter(|p| p.current_num_threads() > 1 && self.transforms.len() > 1)
                    {
                        let mut op_slices: Vec<(&TransformOp, &mut [u8])> =
                            Vec::with_capacity(self.transforms.len());
                        let mut cursor = 0usize;
                        let mut rest = &mut *out;
                        for op in &self.transforms {
                            let (_, tail) = rest.split_at_mut(op.offset - cursor);
                            let (dst, after) = tail.split_at_mut(op.length);
                            op_slices.push((op, dst));
                            cursor = op.offset + op.length;
                            rest = after;
                        }
                        debug_assert_eq!(cursor, self.original_bytes);
                        p.install(|| {
                            op_slices
                                .into_par_iter()
                                .try_fold(
                                    || ([0u8; PAGE_SCALE_TMP], crc32fast::Hasher::new()),
                                    |(mut tmp, mut h), (op, dst)| -> Result<_> {
                                        apply_op(op, dst, &mut tmp)?;
                                        h.update(dst);
                                        Ok((tmp, h))
                                    },
                                )
                                .map(|res| res.map(|(_, h)| h))
                                .try_reduce(crc32fast::Hasher::new, |mut a, b| {
                                    a.combine(&b);
                                    Ok(a)
                                })
                        })?
                        .finalize()
                    } else if self.transforms.len() == 1 {
                        let mut tmp = [0u8; PAGE_SCALE_TMP];
                        let op = &self.transforms[0];
                        let dst = &mut out[op.offset..op.offset + op.length];
                        apply_op(op, dst, &mut tmp)?;
                        crc32_hasher_par(dst, pool).finalize()
                    } else {
                        let mut tmp = [0u8; PAGE_SCALE_TMP];
                        let mut orig_h = crc32fast::Hasher::new();
                        for op in &self.transforms {
                            let dst = &mut out[op.offset..op.offset + op.length];
                            apply_op(op, dst, &mut tmp)?;
                            orig_h.update(dst);
                        }
                        orig_h.finalize()
                    }
                }
            } else {
                let mut trans_crcs: Vec<crc32fast::Hasher> = Vec::new();
                if !self.transforms.is_empty() {
                    if scratch.trans_buf.len() < self.original_bytes {
                        scratch.trans_buf.resize(self.original_bytes, 0);
                    }
                    let trans_buf = &mut scratch.trans_buf[..self.original_bytes];
                    for c in &self.coalesce {
                        trans_buf[c.trans_offset..c.trans_offset + c.length]
                            .copy_from_slice(&ans_buf[c.ans_offset..c.ans_offset + c.length]);
                    }
                    let apply_op =
                        |op: &TransformOp, dst: &mut [u8], tmp: &mut [u8; PAGE_SCALE_TMP]| -> Result<()> {
                            let src = &trans_buf[op.offset..op.offset + op.length];
                            match op.encoding {
                                Encoding::Bytes => {
                                    dst.copy_from_slice(src);
                                    Ok(())
                                }
                                Encoding::Bfloat16 => {
                                    byte_shuffle_decode(dst, src, 2);
                                    Ok(())
                                }
                                enc => {
                                    let spec = enc.page_spec().unwrap();
                                    page_split_decode(dst, src, spec.kind, tmp)
                                }
                            }
                        };
                    if let Some(p) =
                        pool.filter(|p| p.current_num_threads() > 1 && self.transforms.len() > 1)
                    {
                        let mut op_slices: Vec<(&TransformOp, &mut [u8])> =
                            Vec::with_capacity(self.transforms.len());
                        let mut cursor = 0usize;
                        let mut rest = &mut *out;
                        for op in &self.transforms {
                            let (_, tail) = rest.split_at_mut(op.offset - cursor);
                            let (dst, after) = tail.split_at_mut(op.length);
                            op_slices.push((op, dst));
                            cursor = op.offset + op.length;
                            rest = after;
                        }
                        trans_crcs = p.install(|| {
                            op_slices
                                .into_par_iter()
                                .map_init(
                                    || [0u8; PAGE_SCALE_TMP],
                                    |tmp, (op, dst)| -> Result<crc32fast::Hasher> {
                                        apply_op(op, dst, tmp)?;
                                        let mut h = crc32fast::Hasher::new();
                                        h.update(dst);
                                        Ok(h)
                                    },
                                )
                                .collect::<Result<Vec<_>>>()
                        })?;
                    } else {
                        let mut tmp = [0u8; PAGE_SCALE_TMP];
                        trans_crcs.reserve(self.transforms.len());
                        for op in &self.transforms {
                            let dst = &mut out[op.offset..op.offset + op.length];
                            apply_op(op, dst, &mut tmp)?;
                            trans_crcs.push(crc32_hasher_par(dst, pool));
                        }
                    }
                }
                // Merge sorted `matrix_offsets` and `transforms` CRC hashers in ascending byte
                // order; together they form an exact contiguous partition of `0..original_bytes`.
                let mut combined = crc32fast::Hasher::new();
                let (mut mi, mut ti, mut cursor) = (0usize, 0usize, 0usize);
                while mi < self.matrix_offsets.len() || ti < self.transforms.len() {
                    let take_mat = match (
                        self.matrix_offsets.get(mi).map(|&o| o as usize),
                        self.transforms.get(ti).map(|op| op.offset),
                    ) {
                        (Some(mo), Some(to)) => mo < to,
                        (Some(_), None) => true,
                        (None, Some(_)) => false,
                        (None, None) => break,
                    };
                    if take_mat {
                        debug_assert_eq!(self.matrix_offsets[mi] as usize, cursor);
                        combined.combine(&mat_crcs[mi]);
                        cursor += MATRIX_BYTES;
                        mi += 1;
                    } else {
                        debug_assert_eq!(self.transforms[ti].offset, cursor);
                        combined.combine(&trans_crcs[ti]);
                        cursor += self.transforms[ti].length;
                        ti += 1;
                    }
                }
                debug_assert_eq!(cursor, self.original_bytes);
                combined.finalize()
            };

            if computed_original_crc != original_crc {
                return Err(Error::new(ErrorKind::InvalidData, Checksum::Original));
            }
            Ok(())
        }
    }
}

/// Minimum single-interval byte length to parallelize CRC-32 across a caller-supplied rayon pool,
/// matching `crate::shared::codec::crc32_par`.
const PAR_CRC_MIN: usize = 1 << 20;
const PAR_CRC_CHUNK: usize = 256 << 10;

fn crc32_hasher_par(data: &[u8], pool: Option<&rayon::ThreadPool>) -> crc32fast::Hasher {
    if data.len() >= PAR_CRC_MIN
        && let Some(p) = pool.filter(|p| p.current_num_threads() > 1)
    {
        return p.install(|| {
            data.par_chunks(PAR_CRC_CHUNK)
                .map(|c| {
                    let mut h = crc32fast::Hasher::new();
                    h.update(c);
                    h
                })
                .reduce(crc32fast::Hasher::new, |mut a, b| {
                    a.combine(&b);
                    a
                })
        });
    }
    let mut h = crc32fast::Hasher::new();
    h.update(data);
    h
}

/// Maximum retained capacity per thread-local CPU decode scratch buffer (2 MiB).
/// Covers hot page restores without pinning multi-megabyte row buffers on worker threads.
const MAX_RETAINED_DECODE_SCRATCH: usize = 2 << 20;

#[derive(Default)]
struct CpuDecodeScratch {
    pkt_buf: Vec<u8>,
    ans_buf: Vec<u8>,
    trans_buf: Vec<u8>,
}

impl CpuDecodeScratch {
    fn trim(&mut self) {
        for buf in [&mut self.pkt_buf, &mut self.ans_buf, &mut self.trans_buf] {
            if buf.capacity() > MAX_RETAINED_DECODE_SCRATCH {
                *buf = Vec::new();
            }
        }
    }
}

thread_local! {
    static CPU_DECODE_SCRATCH: RefCell<CpuDecodeScratch> = RefCell::new(CpuDecodeScratch::default());
    static RANS_LUT_SCRATCH: RefCell<Box<[u32; RANS_PROB_SCALE as usize]>> =
        RefCell::new(Box::new([0u32; RANS_PROB_SCALE as usize]));
}

/// Pure-Rust decoder for one 32-way interleaved 12-bit static rANS (or RLE) chunk.
/// Matches `kv_rans32_encode_gpu` / `kv_rans32_decode_gpu` bit-for-bit with strict bounds checking.
pub(crate) fn rans32_decode_chunk(src: &[u8], dst: &mut [u8]) -> Result<()> {
    if src.len() < 2 {
        return Err(invalid("truncated GKV1 rANS chunk"));
    }
    match src[0] {
        1 => {
            if src.len() != 2 {
                return Err(invalid("invalid GKV1 RLE chunk length"));
            }
            dst.fill(src[1]);
            Ok(())
        }
        mode @ (2 | 3) => {
            let mut freq = [0u32; 256];
            let tbl_len;
            if mode == 2 {
                let k = usize::from(src[1]) + 1;
                let fbytes = (k * 12).div_ceil(8);
                tbl_len = 2 + k + fbytes;
                if !(2..=150).contains(&k) || src.len() < tbl_len + RANS_LANES * 6 {
                    return Err(invalid("invalid GKV1 sparse rANS table"));
                }
                let syms = &src[2..2 + k];
                let fp = &src[2 + k..tbl_len];
                let mut prev = -1i32;
                for i in 0..k {
                    let s = i32::from(syms[i]);
                    if s <= prev {
                        return Err(invalid("unsorted GKV1 sparse rANS symbols"));
                    }
                    prev = s;
                    let bi = (i >> 1) * 3;
                    let f = if (i & 1) == 0 {
                        u32::from(fp[bi]) | ((u32::from(fp[bi + 1]) & 0x0f) << 8)
                    } else {
                        (u32::from(fp[bi + 1]) >> 4) | (u32::from(fp[bi + 2]) << 4)
                    };
                    if f == 0 || f > 4095 {
                        return Err(invalid("invalid GKV1 sparse rANS frequency"));
                    }
                    freq[s as usize] = f;
                }
                if (k & 1) != 0 && (fp[(k >> 1) * 3 + 1] & 0xf0) != 0 {
                    return Err(invalid("non-zero GKV1 sparse rANS padding nibble"));
                }
            } else {
                tbl_len = 1 + 384;
                if src.len() < tbl_len + RANS_LANES * 6 {
                    return Err(invalid("invalid GKV1 dense rANS table"));
                }
                let mut active = 0usize;
                let fp = &src[1..tbl_len];
                for s in (0..256).step_by(2) {
                    let bi = (s >> 1) * 3;
                    let a = u32::from(fp[bi]) | ((u32::from(fp[bi + 1]) & 0x0f) << 8);
                    let b = (u32::from(fp[bi + 1]) >> 4) | (u32::from(fp[bi + 2]) << 4);
                    if a > 4095 || b > 4095 {
                        return Err(invalid("invalid GKV1 dense rANS frequency"));
                    }
                    freq[s] = a;
                    freq[s + 1] = b;
                    active += usize::from(a > 0) + usize::from(b > 0);
                }
                if active < 2 {
                    return Err(invalid("invalid GKV1 dense rANS active count"));
                }
            }

            let mut cdf = [0u32; 256];
            let mut sum = 0u32;
            for s in 0..256 {
                cdf[s] = sum;
                sum += freq[s];
            }
            if sum != RANS_PROB_SCALE {
                return Err(invalid("GKV1 rANS frequency sum mismatch"));
            }

            let mut states = [0u32; RANS_LANES];
            let mut p = tbl_len;
            for st in &mut states {
                let v = u32::from_le_bytes(src[p..p + 4].try_into().unwrap());
                if v < RANS_L {
                    return Err(invalid("invalid GKV1 rANS initial state"));
                }
                *st = v;
                p += 4;
            }
            let mut lane_bytes = [0usize; RANS_LANES];
            let mut payload_bytes = 0usize;
            for lb in &mut lane_bytes {
                let nb = usize::from(u16::from_le_bytes([src[p], src[p + 1]])) * 2;
                *lb = nb;
                payload_bytes += nb;
                p += 2;
            }
            if p + payload_bytes != src.len() {
                return Err(invalid("GKV1 rANS payload length mismatch"));
            }
            let mut rest_payload = &src[p..];
            let mut lanes: [&[u8]; RANS_LANES] = [&[]; RANS_LANES];
            for (slot, &nb) in lanes.iter_mut().zip(&lane_bytes) {
                let (head, tail) = rest_payload.split_at(nb);
                *slot = head;
                rest_payload = tail;
            }

            RANS_LUT_SCRATCH.with(|lut_cell| {
                let mut lut_ref = lut_cell.borrow_mut();
                let lut: &mut [u32; RANS_PROB_SCALE as usize] = &mut lut_ref;
                // Pre-bias each LUT slot with `slot - cdf[s]` in bits 20..32 so the inner loop
                // computes `f * (x >> 12) + bias` directly without subtracting `cdf[s]` per byte.
                for s in 0..256usize {
                    let f = freq[s];
                    if f > 0 {
                        let c = cdf[s] as usize;
                        let mut entry = (s as u32) | (f << 8);
                        for slot_dst in &mut lut[c..c + f as usize] {
                            *slot_dst = entry;
                            entry += 1 << 20;
                        }
                    }
                }

                #[inline(always)]
                fn step_lane(
                    state: &mut u32,
                    lane: &mut &[u8],
                    lut: &[u32; RANS_PROB_SCALE as usize],
                ) -> Result<u8> {
                    let mut x = *state;
                    let entry = lut[(x & 4095) as usize];
                    let sym = entry as u8;
                    let f = (entry >> 8) & 0xfff;
                    let bias = entry >> 20;
                    x = f * (x >> RANS_PROB_BITS) + bias;
                    if x < RANS_L {
                        let Some((word, tail)) = lane.split_first_chunk::<2>() else {
                            return Err(invalid("truncated GKV1 rANS lane stream"));
                        };
                        x = (x << 16) | u32::from(u16::from_le_bytes(*word));
                        *lane = tail;
                    }
                    *state = x;
                    Ok(sym)
                }

                // Tiled 4-lane register-resident fast path: keep 4 states and 4 lane cursors in
                // CPU registers across 32-group (1 KiB) tiles and 8-group (256 B) sub-tiles,
                // hoisting lane length checks once per tile so refills execute branchlessly with
                // zero per-symbol bounds checks down to 16 remaining bytes per lane.
                #[inline(always)]
                fn try_decode_quad_tile<const MAX_REFILL: usize>(
                    tile: &mut [u8],
                    l0: usize,
                    states: &mut [u32; RANS_LANES],
                    lanes: &mut [&[u8]; RANS_LANES],
                    lut: &[u32; RANS_PROB_SCALE as usize],
                ) -> bool {
                    const {
                        assert!(
                            MAX_REFILL.is_power_of_two()
                                && MAX_REFILL >= 2
                                && RANS_LANES.is_multiple_of(4)
                        );
                    }
                    debug_assert_eq!(tile.len(), (MAX_REFILL / 2) * RANS_LANES);
                    let lane0 = lanes[l0];
                    let lane1 = lanes[l0 + 1];
                    let lane2 = lanes[l0 + 2];
                    let lane3 = lanes[l0 + 3];
                    if lane0.len() < MAX_REFILL
                        || lane1.len() < MAX_REFILL
                        || lane2.len() < MAX_REFILL
                        || lane3.len() < MAX_REFILL
                    {
                        return false;
                    }
                    let b0: &[u8; MAX_REFILL] = lane0[..MAX_REFILL].try_into().unwrap();
                    let b1: &[u8; MAX_REFILL] = lane1[..MAX_REFILL].try_into().unwrap();
                    let b2: &[u8; MAX_REFILL] = lane2[..MAX_REFILL].try_into().unwrap();
                    let b3: &[u8; MAX_REFILL] = lane3[..MAX_REFILL].try_into().unwrap();
                    let mut s0 = states[l0];
                    let mut s1 = states[l0 + 1];
                    let mut s2 = states[l0 + 2];
                    let mut s3 = states[l0 + 3];
                    let (mut i0, mut i1, mut i2, mut i3) = (0usize, 0usize, 0usize, 0usize);
                    let mask = MAX_REFILL - 2;
                    for group in tile.chunks_exact_mut(RANS_LANES) {
                        let e0 = lut[(s0 & 4095) as usize];
                        let e1 = lut[(s1 & 4095) as usize];
                        let e2 = lut[(s2 & 4095) as usize];
                        let e3 = lut[(s3 & 4095) as usize];

                        s0 = ((e0 >> 8) & 0xfff) * (s0 >> RANS_PROB_BITS) + (e0 >> 20);
                        s1 = ((e1 >> 8) & 0xfff) * (s1 >> RANS_PROB_BITS) + (e1 >> 20);
                        s2 = ((e2 >> 8) & 0xfff) * (s2 >> RANS_PROB_BITS) + (e2 >> 20);
                        s3 = ((e3 >> 8) & 0xfff) * (s3 >> RANS_PROB_BITS) + (e3 >> 20);

                        let n0 = s0 < RANS_L;
                        let p0 = i0 & mask;
                        let w0 = u32::from(u16::from_le_bytes([b0[p0], b0[p0 | 1]]));
                        s0 = if n0 { (s0 << 16) | w0 } else { s0 };
                        i0 += usize::from(n0) * 2;

                        let n1 = s1 < RANS_L;
                        let p1 = i1 & mask;
                        let w1 = u32::from(u16::from_le_bytes([b1[p1], b1[p1 | 1]]));
                        s1 = if n1 { (s1 << 16) | w1 } else { s1 };
                        i1 += usize::from(n1) * 2;

                        let n2 = s2 < RANS_L;
                        let p2 = i2 & mask;
                        let w2 = u32::from(u16::from_le_bytes([b2[p2], b2[p2 | 1]]));
                        s2 = if n2 { (s2 << 16) | w2 } else { s2 };
                        i2 += usize::from(n2) * 2;

                        let n3 = s3 < RANS_L;
                        let p3 = i3 & mask;
                        let w3 = u32::from(u16::from_le_bytes([b3[p3], b3[p3 | 1]]));
                        s3 = if n3 { (s3 << 16) | w3 } else { s3 };
                        i3 += usize::from(n3) * 2;

                        let dst4 = &mut group[l0..l0 + 4];
                        dst4[0] = e0 as u8;
                        dst4[1] = e1 as u8;
                        dst4[2] = e2 as u8;
                        dst4[3] = e3 as u8;
                    }
                    states[l0] = s0;
                    states[l0 + 1] = s1;
                    states[l0 + 2] = s2;
                    states[l0 + 3] = s3;
                    lanes[l0] = &lane0[i0..];
                    lanes[l0 + 1] = &lane1[i1..];
                    lanes[l0 + 2] = &lane2[i2..];
                    lanes[l0 + 3] = &lane3[i3..];
                    true
                }

                #[inline(always)]
                fn decode_quad_subtile_or_scalar(
                    sub: &mut [u8],
                    l0: usize,
                    states: &mut [u32; RANS_LANES],
                    lanes: &mut [&[u8]; RANS_LANES],
                    lut: &[u32; RANS_PROB_SCALE as usize],
                ) -> Result<()> {
                    if !try_decode_quad_tile::<SUB_TILE_MAX_REFILL>(sub, l0, states, lanes, lut) {
                        for group in sub.chunks_exact_mut(RANS_LANES) {
                            for l in l0..l0 + 4 {
                                group[l] = step_lane(&mut states[l], &mut lanes[l], lut)?;
                            }
                        }
                    }
                    Ok(())
                }

                const TILE_GROUPS: usize = 32;
                const TILE_BYTES: usize = TILE_GROUPS * RANS_LANES;
                const TILE_MAX_REFILL: usize = TILE_GROUPS * 2;
                const SUB_TILE_GROUPS: usize = 8;
                const SUB_TILE_BYTES: usize = SUB_TILE_GROUPS * RANS_LANES;
                const SUB_TILE_MAX_REFILL: usize = SUB_TILE_GROUPS * 2;
                const _: () = assert!(
                    TILE_GROUPS.is_multiple_of(SUB_TILE_GROUPS)
                        && TILE_MAX_REFILL.is_power_of_two()
                        && SUB_TILE_MAX_REFILL.is_power_of_two()
                        && RANS_LANES.is_multiple_of(4)
                );

                let mut tile_iter = dst.chunks_exact_mut(TILE_BYTES);
                for tile in tile_iter.by_ref() {
                    for g4 in 0..(RANS_LANES / 4) {
                        let l0 = g4 * 4;
                        if !try_decode_quad_tile::<TILE_MAX_REFILL>(
                            tile,
                            l0,
                            &mut states,
                            &mut lanes,
                            lut,
                        ) {
                            for sub in tile.chunks_exact_mut(SUB_TILE_BYTES) {
                                decode_quad_subtile_or_scalar(
                                    sub,
                                    l0,
                                    &mut states,
                                    &mut lanes,
                                    lut,
                                )?;
                            }
                        }
                    }
                }
                let mut sub_iter = tile_iter.into_remainder().chunks_exact_mut(SUB_TILE_BYTES);
                for sub in sub_iter.by_ref() {
                    for g4 in 0..(RANS_LANES / 4) {
                        decode_quad_subtile_or_scalar(sub, g4 * 4, &mut states, &mut lanes, lut)?;
                    }
                }
                let mut iter = sub_iter.into_remainder().chunks_exact_mut(RANS_LANES);
                for group in iter.by_ref() {
                    for l in 0..RANS_LANES {
                        group[l] = step_lane(&mut states[l], &mut lanes[l], lut)?;
                    }
                }
                let tail = iter.into_remainder();
                for (l, byte) in tail.iter_mut().enumerate() {
                    *byte = step_lane(&mut states[l], &mut lanes[l], lut)?;
                }
                for l in 0..RANS_LANES {
                    if states[l] != RANS_L || !lanes[l].is_empty() {
                        return Err(invalid("corrupted GKV1 rANS terminal state"));
                    }
                }
                Ok(())
            })
        }
        _ => Err(invalid("unknown GKV1 rANS chunk mode")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::codec::{Field, crc32_par};

    #[test]
    fn gpu_plan_builds_coalesced_chunks_for_all_encodings() {
        let mut off = 0usize;
        let mut fields = Vec::new();
        for (enc, len) in [
            (Encoding::Float32Matrix128, 65536 * 2),
            (Encoding::Bfloat16, 4096),
            (Encoding::Convolution20, 20 * 64),
            (Encoding::Convolution32, 32 * 64),
            (Encoding::Latent528, 135_168),
            (Encoding::Index132, 8_448),
            (Encoding::Fp8Page512, 32_768),
            (Encoding::WindowFp4, 33_792),
            (Encoding::LatentFp4, 18_432),
            (Encoding::Latent576, 73_728),
            (Encoding::Bytes, 512),
        ] {
            fields.push(Field {
                offset: off,
                length: len,
                encoding: enc,
            });
            off += len;
        }
        let total = off.next_multiple_of(4096);
        let plan = Plan::new(total, &fields).unwrap();
        let gplan = GpuPlan::from_plan(&plan).unwrap();
        assert_eq!(gplan.num_mats(), 2);
        assert!(gplan.num_chunks() > 0);
        assert!(gplan.max_packet() > total);
        assert!(GpuPlan::workspace_bytes_estimate_pair(&gplan, &gplan) > 3 * total as u64);
    }

    #[test]
    fn rans32_cpu_decoder_handles_rle_and_rejects_malformed_chunks() {
        let mut out = vec![0u8; 1024];
        rans32_decode_chunk(&[1u8, 0x5A], &mut out).unwrap();
        assert!(out.iter().all(|&b| b == 0x5A));
        assert!(rans32_decode_chunk(&[1u8, 0x5A, 0], &mut out).is_err());
        assert!(rans32_decode_chunk(&[9u8, 0], &mut out).is_err());
        assert!(rans32_decode_chunk(&[], &mut out).is_err());
    }

    #[test]
    fn cpu_decode_scratch_trims_oversized_buffers_after_large_restore() {
        // Build a synthetic valid GKV1/v2 RLE packet for a 3 MiB (> MAX_RETAINED_DECODE_SCRATCH)
        // unit and a 64 KiB small unit to verify oversized thread-local buffers are released on exit.
        let make_rle_pkt = |orig_bytes: usize, byte_val: u8| -> (GpuPlan, Vec<u8>, u32, u32) {
            let plan = Plan::new(
                orig_bytes,
                &[Field {
                    offset: 0,
                    length: orig_bytes,
                    encoding: Encoding::Bytes,
                }],
            )
            .unwrap();
            let gplan = GpuPlan::from_plan(&plan).unwrap();
            let nc = gplan.num_chunks();
            let mut pkt = Vec::new();
            pkt.extend_from_slice(&MAGIC.to_le_bytes());
            pkt.extend_from_slice(&VERSION.to_le_bytes());
            pkt.extend_from_slice(&(orig_bytes as u32).to_le_bytes());
            pkt.extend_from_slice(&(nc as u32).to_le_bytes());
            pkt.extend_from_slice(&0u32.to_le_bytes());
            pkt.extend_from_slice(&0u32.to_le_bytes());
            for _ in 0..nc {
                pkt.extend_from_slice(&2u32.to_le_bytes());
            }
            for _ in 0..nc {
                pkt.push(1u8);
                pkt.push(byte_val);
            }
            let sc = crc32_par(&pkt, None);
            let orig = vec![byte_val; orig_bytes];
            let oc = crc32_par(&orig, None);
            (gplan, pkt, sc, oc)
        };

        let (big_plan, big_pkt, big_sc, big_oc) = make_rle_pkt(3 << 20, 0x3C);
        let mut big_out = vec![0u8; 3 << 20];
        big_plan
            .decode_checked_cpu(&[&big_pkt], &mut big_out, big_sc, big_oc, None)
            .unwrap();
        assert!(big_out.iter().all(|&b| b == 0x3C));
        CPU_DECODE_SCRATCH.with(|cell| {
            let s = cell.borrow();
            assert_eq!(s.ans_buf.capacity(), 0, "oversized ans_buf must be released");
            assert_eq!(s.trans_buf.capacity(), 0, "oversized trans_buf must be released");
            assert!(s.pkt_buf.capacity() <= MAX_RETAINED_DECODE_SCRATCH);
        });

        let (sm_plan, sm_pkt, sm_sc, sm_oc) = make_rle_pkt(64 << 10, 0x5A);
        let mut sm_out = vec![0u8; 64 << 10];
        sm_plan
            .decode_checked_cpu(&[&sm_pkt], &mut sm_out, sm_sc, sm_oc, None)
            .unwrap();
        assert!(sm_out.iter().all(|&b| b == 0x5A));
        CPU_DECODE_SCRATCH.with(|cell| {
            let s = cell.borrow();
            assert!(s.ans_buf.capacity() >= (64 << 10));
            assert!(s.ans_buf.capacity() <= MAX_RETAINED_DECODE_SCRATCH);
            assert!(s.trans_buf.capacity() <= MAX_RETAINED_DECODE_SCRATCH);
        });
    }

    #[test]
    fn gpu_plan_coalesces_latent576_latent_and_key_streams_separately() {
        use crate::geometry::{CacheGeometry, CodecField, Plane};
        use crate::offload::KvCompression;
        use crate::shared::codec_layout::{REVISION_CPU, REVISION_GPU, plans_and_profile};

        let mut planes = Vec::new();
        let mut codec_fields = Vec::new();
        for layer in 0..24usize {
            let latent_name = format!("layer{layer}.latent");
            let index_name = format!("layer{layer}.indexer");
            planes.push(Plane {
                name: latent_name.clone(),
                address: 0,
                unit_bytes: 73_728,
            });
            codec_fields.push(CodecField {
                buffer: latent_name,
                offset: 0,
                length: 73_728,
                encoding: 48,
            });
            planes.push(Plane {
                name: index_name.clone(),
                address: 0,
                unit_bytes: 16_896,
            });
            codec_fields.push(CodecField {
                buffer: index_name,
                offset: 0,
                length: 16_896,
                encoding: 41,
            });
        }
        codec_fields.push(CodecField {
            buffer: "state_pool".into(),
            offset: 0,
            length: 4096,
            encoding: 2,
        });
        let geo = CacheGeometry {
            page_tokens: 128,
            page_capacity: 4,
            row_capacity: 2,
            row: Plane {
                name: "state_pool".into(),
                address: 0,
                unit_bytes: 4096,
            },
            planes,
            snapshot_pages: Vec::new(),
            codec_fields,
            placement: KvCompression::Gpu,
        };

        let ([page_plan, _], gpu_profile) = plans_and_profile(&geo, REVISION_GPU).unwrap();
        let (_, cpu_profile) = plans_and_profile(&geo, REVISION_CPU).unwrap();
        assert_ne!(gpu_profile, cpu_profile);

        let gplan = GpuPlan::from_plan(&page_plan).unwrap();
        // Pools are ordered by `(kind, lane)`:
        // - Index132 (kind 41): 48 * 8_192 B values (6 chunks of 65_536 B) + 4 * 3_072 B scale lanes
        // - Latent576 (kind 48): 24 * 65_536 B latent (24 chunks) + 24 * 8_192 B key (3 chunks)
        // - Alignment gaps (kind u32::MAX): 24 * 3_584 B (2 chunks of 43_008 B)
        assert_eq!(gplan.num_chunks(), 6 + 4 + 24 + 3 + 2);
        assert_eq!(gplan.chunk_sizes()[0..6], [65_536; 6]);
        assert_eq!(gplan.chunk_sizes()[6..10], [3_072; 4]);
        assert_eq!(gplan.chunk_sizes()[10..37], [65_536; 27]);
        assert_eq!(gplan.chunk_sizes()[37..39], [43_008; 2]);

        // Unassigned encoding IDs are rejected while existing IDs remain valid.
        for bad_id in [43u32, 44, 46, 49, 99] {
            let mut bad_geo = geo.clone();
            bad_geo.codec_fields[0].encoding = bad_id;
            assert!(plans_and_profile(&bad_geo, REVISION_GPU).is_err());
        }
    }

    #[test]
    fn parse_packet_header_chunks_matches_contiguous_across_splits() {
        let plan = Plan::new(
            4096,
            &[Field {
                offset: 0,
                length: 4096,
                encoding: Encoding::Bfloat16,
            }],
        )
        .unwrap();
        let gplan = GpuPlan::from_plan(&plan).unwrap();
        let mut pkt = Vec::with_capacity(gplan.metadata_bytes() + 4096);
        pkt.extend_from_slice(&MAGIC.to_le_bytes());
        pkt.extend_from_slice(&VERSION.to_le_bytes());
        pkt.extend_from_slice(&(gplan.original_bytes() as u32).to_le_bytes());
        pkt.extend_from_slice(&(gplan.num_chunks() as u32).to_le_bytes());
        pkt.extend_from_slice(&(gplan.num_mats() as u32).to_le_bytes());
        pkt.extend_from_slice(&0u32.to_le_bytes());
        for &sz in gplan.chunk_sizes() {
            pkt.extend_from_slice(&(RAW_FLAG | (sz as u32)).to_le_bytes());
        }
        assert_eq!(pkt.len(), gplan.metadata_bytes());
        for &sz in gplan.chunk_sizes() {
            pkt.extend(std::iter::repeat_n(0x5Au8, sz));
        }
        let len = pkt.len();
        let expected = gplan.parse_packet_header(&pkt).unwrap();

        let (total_one, one) = gplan.parse_packet_header_chunks(&[&pkt]).unwrap();
        assert_eq!(total_one, len);
        assert_eq!(one.chunk_pkt_offs, expected.chunk_pkt_offs);
        assert_eq!(one.chunk_words, expected.chunk_words);
        assert_eq!(one.low_offset, expected.low_offset);

        // Split right through the middle of the packet header/directory.
        let split_a = 11.min(len);
        let split_b = (gplan.metadata_bytes() - 3).min(len);
        let chunks = [&pkt[..split_a], &pkt[split_a..split_b], &pkt[split_b..]];
        let (total_split, split) = gplan.parse_packet_header_chunks(&chunks).unwrap();
        assert_eq!(total_split, len);
        assert_eq!(split.chunk_pkt_offs, expected.chunk_pkt_offs);
        assert_eq!(split.chunk_words, expected.chunk_words);
        assert_eq!(split.low_offset, expected.low_offset);
    }

    /// Reference 32-way interleaved 12-bit rANS encoder matching `rans32_decode_chunk`
    /// bit-for-bit (supports both sparse mode 2 and dense mode 3 tables).
    fn encode_rans32_chunk_for_test(data: &[u8]) -> Vec<u8> {
        let mut counts = [0u64; 256];
        for &b in data {
            counts[usize::from(b)] += 1;
        }
        let mut active_syms = Vec::new();
        for (s, &c) in counts.iter().enumerate() {
            if c > 0 {
                active_syms.push(s);
            }
        }
        assert!(active_syms.len() >= 2, "test encoder requires >= 2 distinct symbols");

        // Scale counts to sum exactly to RANS_PROB_SCALE (4096), every active symbol >= 1.
        let total = data.len() as u64;
        let mut freq = [0u32; 256];
        let mut sum = 0u32;
        for &s in &active_syms {
            let f = ((counts[s] * u64::from(RANS_PROB_SCALE) + total / 2) / total).max(1) as u32;
            freq[s] = f;
            sum += f;
        }
        while sum != RANS_PROB_SCALE {
            if sum < RANS_PROB_SCALE {
                let best = *active_syms.iter().max_by_key(|&&s| counts[s]).unwrap();
                freq[best] += 1;
                sum += 1;
            } else {
                let best = *active_syms
                    .iter()
                    .filter(|&&s| freq[s] > 1)
                    .max_by_key(|&&s| freq[s])
                    .unwrap();
                freq[best] -= 1;
                sum -= 1;
            }
        }
        let mut cdf = [0u32; 256];
        let mut acc = 0u32;
        for s in 0..256 {
            cdf[s] = acc;
            acc += freq[s];
        }
        assert_eq!(acc, RANS_PROB_SCALE);

        // Encode symbols in reverse order per lane.
        let mut states = [RANS_L; RANS_LANES];
        let mut lane_words: [Vec<u16>; RANS_LANES] = std::array::from_fn(|_| Vec::new());
        for (idx, &sym) in data.iter().enumerate().rev() {
            let l = idx % RANS_LANES;
            let s = usize::from(sym);
            let f = freq[s];
            let c = cdf[s];
            let mut x = states[l];
            let max_x = ((RANS_L >> RANS_PROB_BITS) << 16) * f;
            while x >= max_x {
                lane_words[l].push((x & 0xffff) as u16);
                x >>= 16;
            }
            states[l] = ((x / f) << RANS_PROB_BITS) + (x % f) + c;
        }

        let mut out = Vec::new();
        let k = active_syms.len();
        if k <= 150 {
            // Mode 2: sparse table.
            out.push(2u8);
            out.push((k - 1) as u8);
            for &s in &active_syms {
                out.push(s as u8);
            }
            let fbytes = (k * 12).div_ceil(8);
            let mut fp = vec![0u8; fbytes];
            for (i, &s) in active_syms.iter().enumerate() {
                let f = freq[s];
                let bi = (i >> 1) * 3;
                if (i & 1) == 0 {
                    fp[bi] = (f & 0xff) as u8;
                    fp[bi + 1] |= ((f >> 8) & 0x0f) as u8;
                } else {
                    fp[bi + 1] |= ((f & 0x0f) << 4) as u8;
                    fp[bi + 2] = (f >> 4) as u8;
                }
            }
            out.extend_from_slice(&fp);
        } else {
            // Mode 3: dense 256-entry 12-bit table.
            out.push(3u8);
            let mut fp = vec![0u8; 384];
            for s in (0..256).step_by(2) {
                let bi = (s >> 1) * 3;
                let a = freq[s];
                let b = freq[s + 1];
                fp[bi] = (a & 0xff) as u8;
                fp[bi + 1] = (((a >> 8) & 0x0f) | ((b & 0x0f) << 4)) as u8;
                fp[bi + 2] = (b >> 4) as u8;
            }
            out.extend_from_slice(&fp);
        }
        for &st in &states {
            out.extend_from_slice(&st.to_le_bytes());
        }
        for words in &lane_words {
            out.extend_from_slice(&(words.len() as u16).to_le_bytes());
        }
        for words in &lane_words {
            for &w in words.iter().rev() {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    fn build_gkv1_page_packet_for_test(gplan: &GpuPlan, raw: &[u8]) -> (Vec<u8>, u32, u32) {
        assert_eq!(gplan.num_mats(), 0);
        // Forward-transform raw -> trans_buf -> ans_buf, then encode each chunk with rANS32.
        let mut trans_buf = vec![0u8; gplan.original_bytes()];
        let mut tmp = vec![0u8; PAGE_SCALE_TMP];
        for op in gplan.transforms() {
            let src = &raw[op.offset..op.offset + op.length];
            let dst = &mut trans_buf[op.offset..op.offset + op.length];
            match op.encoding {
                Encoding::Bytes => dst.copy_from_slice(src),
                Encoding::Bfloat16 => {
                    // 2-byte forward byte shuffle matching kv_byte_shuffle decode.
                    let half = src.len() / 2;
                    for i in 0..half {
                        dst[i] = src[i * 2];
                        dst[half + i] = src[i * 2 + 1];
                    }
                }
                enc => {
                    let spec = enc.page_spec().unwrap();
                    let nval = spec.rows * spec.cols;
                    let ns = spec.block - nval;
                    let nblocks = op.length / spec.block;
                    for b in 0..nblocks {
                        let bs = &src[b * spec.block..(b + 1) * spec.block];
                        let bd = &mut dst[b * spec.block..(b + 1) * spec.block];
                        if spec.planar == 0 {
                            for r in 0..spec.rows {
                                bd[r * spec.cols..(r + 1) * spec.cols]
                                    .copy_from_slice(&bs[r * spec.stride..r * spec.stride + spec.cols]);
                                if ns > 0 {
                                    let row_s = ns / spec.rows;
                                    bd[nval + r * row_s..nval + (r + 1) * row_s].copy_from_slice(
                                        &bs[r * spec.stride + spec.cols..(r + 1) * spec.stride],
                                    );
                                }
                            }
                        } else {
                            // Planar (Index132): values first, then scale_w-byte shuffled scales.
                            bd[..nval].copy_from_slice(&bs[..nval]);
                            let sw = spec.scale_w as usize;
                            let lane_len = ns / sw;
                            for i in 0..lane_len {
                                for l in 0..sw {
                                    bd[nval + l * lane_len + i] = bs[nval + i * sw + l];
                                }
                            }
                        }
                        let _ = &mut tmp;
                    }
                }
            }
        }
        let mut ans_buf = vec![0u8; gplan.ans_total_bytes()];
        for c in gplan.coalesce() {
            ans_buf[c.ans_offset..c.ans_offset + c.length]
                .copy_from_slice(&trans_buf[c.trans_offset..c.trans_offset + c.length]);
        }
        let nc = gplan.num_chunks();
        let mut encoded_chunks: Vec<(u32, Vec<u8>)> = Vec::with_capacity(nc);
        for (&off, &sz) in gplan.chunk_offsets().iter().zip(gplan.chunk_sizes()) {
            let slice = &ans_buf[off..off + sz];
            if slice.iter().all(|&b| b == slice[0]) {
                encoded_chunks.push((2u32, vec![1u8, slice[0]]));
            } else {
                let enc = encode_rans32_chunk_for_test(slice);
                if enc.len() < sz {
                    encoded_chunks.push((enc.len() as u32, enc));
                } else {
                    encoded_chunks.push((RAW_FLAG | (sz as u32), slice.to_vec()));
                }
            }
        }
        let mut pkt = Vec::with_capacity(gplan.max_packet());
        pkt.extend_from_slice(&MAGIC.to_le_bytes());
        pkt.extend_from_slice(&VERSION.to_le_bytes());
        pkt.extend_from_slice(&(gplan.original_bytes() as u32).to_le_bytes());
        pkt.extend_from_slice(&(nc as u32).to_le_bytes());
        pkt.extend_from_slice(&0u32.to_le_bytes());
        pkt.extend_from_slice(&0u32.to_le_bytes());
        for (word, _) in &encoded_chunks {
            pkt.extend_from_slice(&word.to_le_bytes());
        }
        for (_, bytes) in &encoded_chunks {
            pkt.extend_from_slice(bytes);
        }
        let sc = crc32_par(&pkt, None);
        let oc = crc32_par(raw, None);
        (pkt, sc, oc)
    }

    #[test]
    fn tiled_rans32_and_fused_cpu_crc_match_reference_across_sizes_and_errors() {
        // 1. Exhaustive size sweep across sub-tile, exact-tile, multi-tile + remainder,
        //    and both sparse (mode 2) and dense (mode 3) rANS32 tables.
        let mut st = 0x517c_c1b7_2722_0a95u64;
        for &len in &[2usize, 31, 32, 33, 63, 1023, 1024, 1025, 2048, 2079, 4096, ANS_CHUNK] {
            for dense in [false, true] {
                let mut raw = vec![0u8; len];
                for (i, b) in raw.iter_mut().enumerate() {
                    st = st
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let r = (st >> 56) as u8;
                    *b = if dense && len >= 256 {
                        if i < 200 {
                            i as u8
                        } else if r < 140 {
                            r & 31
                        } else {
                            r % 200
                        }
                    } else if i == 0 {
                        1
                    } else if i == 1 {
                        2
                    } else if r < 150 {
                        r & 3
                    } else {
                        r & 31
                    };
                }
                let enc = encode_rans32_chunk_for_test(&raw);
                if dense && len >= 256 {
                    assert_eq!(enc[0], 3);
                } else {
                    assert_eq!(enc[0], 2);
                }
                let mut out = vec![0xa5; len];
                rans32_decode_chunk(&enc, &mut out).unwrap();
                assert_eq!(out, raw, "rans32 mismatch len={len} dense={dense}");

                // Truncating encoded bytes or flipping final state must be rejected.
                let truncated = &enc[..enc.len() - 1];
                assert!(rans32_decode_chunk(truncated, &mut out).is_err());
                let mut bad_state = enc.clone();
                let last = bad_state.len() - 1;
                bad_state[last] ^= 0xff;
                if len >= 64 {
                    assert!(rans32_decode_chunk(&bad_state, &mut out).is_err());
                }
            }
        }

        // 2. Full decode_checked_cpu parity for non-matrix multi-field pages (1t & 4t, 1-chunk & multi-chunk)
        //    plus Checksum::Stored vs Checksum::Original error precedence.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let lat_sz = Encoding::Latent576.page_spec().unwrap().block;
        let idx_sz = Encoding::Index132.page_spec().unwrap().block;
        let total_page = 16 + lat_sz + 12 + idx_sz + 8 + 4096 + 4;
        let page_plan = Plan::new(
            total_page,
            &[
                Field {
                    offset: 16,
                    length: lat_sz,
                    encoding: Encoding::Latent576,
                },
                Field {
                    offset: 16 + lat_sz + 12,
                    length: idx_sz,
                    encoding: Encoding::Index132,
                },
                Field {
                    offset: 16 + lat_sz + 12 + idx_sz + 8,
                    length: 4096,
                    encoding: Encoding::Bfloat16,
                },
            ],
        )
        .unwrap();
        let page_gplan = GpuPlan::from_plan(&page_plan).unwrap();
        let page_raw: Vec<u8> = (0..total_page)
            .map(|i| ((i / 7 + (i % 19) * 3) & 0x3f) as u8)
            .collect();
        let (pkt, sc, oc) = build_gkv1_page_packet_for_test(&page_gplan, &page_raw);
        let frags: Vec<&[u8]> = pkt.chunks(pkt.len().div_ceil(7)).collect();
        for spans in [&[&pkt[..]][..], &frags[..]] {
            for p in [None, Some(&pool)] {
                let mut out = vec![0x5a; total_page];
                page_gplan.decode_checked_cpu(spans, &mut out, sc, oc, p).unwrap();
                assert_eq!(out, page_raw);

                let e_stored = page_gplan
                    .decode_checked_cpu(spans, &mut out, sc ^ 1, oc ^ 1, p)
                    .unwrap_err();
                assert_eq!(
                    e_stored.get_ref().and_then(|e| e.downcast_ref::<Checksum>()),
                    Some(&Checksum::Stored)
                );
                let e_orig = page_gplan
                    .decode_checked_cpu(spans, &mut out, sc, oc ^ 1, p)
                    .unwrap_err();
                assert_eq!(
                    e_orig.get_ref().and_then(|e| e.downcast_ref::<Checksum>()),
                    Some(&Checksum::Original)
                );
            }
        }

        // 3. Mixed interleaved matrix + non-matrix layout (exercises two-pointer matrix/transform
        //    CRC merge on both 1t and 4t pools with zero-width matrices + non-zero surrounding fields).
        let mix_total = 64 + MATRIX_BYTES + 2048 + MATRIX_BYTES + 32;
        let mix_plan = Plan::new(
            mix_total,
            &[
                Field {
                    offset: 64,
                    length: MATRIX_BYTES,
                    encoding: Encoding::Float32Matrix128,
                },
                Field {
                    offset: 64 + MATRIX_BYTES,
                    length: 2048,
                    encoding: Encoding::Bfloat16,
                },
                Field {
                    offset: 64 + MATRIX_BYTES + 2048,
                    length: MATRIX_BYTES,
                    encoding: Encoding::Float32Matrix128,
                },
            ],
        )
        .unwrap();
        let mix_gplan = GpuPlan::from_plan(&mix_plan).unwrap();
        assert_eq!(mix_gplan.num_mats(), 2);
        let mut mix_raw = vec![0u8; mix_total];
        for (i, b) in mix_raw[..64].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(13).wrapping_add(1);
        }
        let bf_off = 64 + MATRIX_BYTES;
        for (i, b) in mix_raw[bf_off..bf_off + 2048].iter_mut().enumerate() {
            *b = ((i * 7 + 3) & 0xff) as u8;
        }
        let tail_off = mix_total - 32;
        for (i, b) in mix_raw[tail_off..].iter_mut().enumerate() {
            *b = (0xe0u8).wrapping_sub(i as u8);
        }
        // Build valid GKV1/v2 packet: zero matrices have all-zero widths (RLE 0) and 0 low bytes.
        let mut trans_buf = vec![0u8; mix_total];
        for op in mix_gplan.transforms() {
            let src = &mix_raw[op.offset..op.offset + op.length];
            let dst = &mut trans_buf[op.offset..op.offset + op.length];
            match op.encoding {
                Encoding::Bytes => dst.copy_from_slice(src),
                Encoding::Bfloat16 => {
                    let half = src.len() / 2;
                    for i in 0..half {
                        dst[i] = src[i * 2];
                        dst[half + i] = src[i * 2 + 1];
                    }
                }
                _ => unreachable!(),
            }
        }
        let mut ans_buf = vec![0u8; mix_gplan.ans_total_bytes()];
        for c in mix_gplan.coalesce() {
            ans_buf[c.ans_offset..c.ans_offset + c.length]
                .copy_from_slice(&trans_buf[c.trans_offset..c.trans_offset + c.length]);
        }
        let nc = mix_gplan.num_chunks();
        let mut mix_pkt = Vec::new();
        mix_pkt.extend_from_slice(&MAGIC.to_le_bytes());
        mix_pkt.extend_from_slice(&VERSION.to_le_bytes());
        mix_pkt.extend_from_slice(&(mix_total as u32).to_le_bytes());
        mix_pkt.extend_from_slice(&(nc as u32).to_le_bytes());
        mix_pkt.extend_from_slice(&(mix_gplan.num_mats() as u32).to_le_bytes());
        mix_pkt.extend_from_slice(&0u32.to_le_bytes()); // low_bytes = 0
        for &sz in mix_gplan.chunk_sizes() {
            mix_pkt.extend_from_slice(&(RAW_FLAG | (sz as u32)).to_le_bytes());
        }
        // 2 matrices x 4 u16 lane counts = all zeros.
        mix_pkt.extend_from_slice(&[0u8; 16]);
        for (&off, &sz) in mix_gplan.chunk_offsets().iter().zip(mix_gplan.chunk_sizes()) {
            mix_pkt.extend_from_slice(&ans_buf[off..off + sz]);
        }
        let msc = crc32_par(&mix_pkt, None);
        let moc = crc32_par(&mix_raw, None);
        for p in [None, Some(&pool)] {
            let mut out = vec![0x55; mix_total];
            mix_gplan
                .decode_checked_cpu(&[&mix_pkt], &mut out, msc, moc, p)
                .unwrap();
            assert_eq!(out, mix_raw);
            let err_oc = mix_gplan
                .decode_checked_cpu(&[&mix_pkt], &mut out, msc, moc ^ 1, p)
                .unwrap_err();
            assert_eq!(
                err_oc.get_ref().and_then(|e| e.downcast_ref::<Checksum>()),
                Some(&Checksum::Original)
            );
        }
    }

    #[test]
    fn golden_cuda_layout_mode2_and_subtile_small_chunks_decode_bit_for_bit() {
        // Pinned byte-for-byte golden sparse mode-2 packet derived directly from the
        // `rans32_encode_chunk_impl` bit specification (`ignition/preparation/kv_codec_gpu.cu:892-1260`:
        // Hamilton largest-remainder normalization -> `f = [2048, 1024, 1024]`, 12-bit packed
        // table with zero high nibble on odd symbol count, `x_max = f << 20`, reverse per-lane
        // u16 word stream). Not captured on a live GPU; verified against the CUDA source layout.
        const GOLDEN_CUDA_RANS32_MODE2_512: &[u8] = &[
            0x02, 0x02, 0x11, 0x22, 0x33, 0x00, 0x08, 0x40, 0x00, 0x04, 0x65, 0xb1, 0x04, 0x01,
            0xb2, 0x58, 0x02, 0x01, 0x2c, 0x95, 0x05, 0x01, 0x96, 0xcc, 0x02, 0x01, 0x65, 0xb1,
            0x04, 0x01, 0xb2, 0x58, 0x02, 0x01, 0x2c, 0x95, 0x05, 0x01, 0x96, 0xcc, 0x02, 0x01,
            0x65, 0xb1, 0x04, 0x01, 0xb2, 0x58, 0x02, 0x01, 0x2c, 0x95, 0x05, 0x01, 0x96, 0xcc,
            0x02, 0x01, 0x65, 0xb1, 0x04, 0x01, 0xb2, 0x58, 0x02, 0x01, 0x2c, 0x95, 0x05, 0x01,
            0x96, 0xcc, 0x02, 0x01, 0x65, 0xb1, 0x04, 0x01, 0xb2, 0x58, 0x02, 0x01, 0x2c, 0x95,
            0x05, 0x01, 0x96, 0xcc, 0x02, 0x01, 0x65, 0xb1, 0x04, 0x01, 0xb2, 0x58, 0x02, 0x01,
            0x2c, 0x95, 0x05, 0x01, 0x96, 0xcc, 0x02, 0x01, 0x65, 0xb1, 0x04, 0x01, 0xb2, 0x58,
            0x02, 0x01, 0x2c, 0x95, 0x05, 0x01, 0x96, 0xcc, 0x02, 0x01, 0x65, 0xb1, 0x04, 0x01,
            0xb2, 0x58, 0x02, 0x01, 0x2c, 0x95, 0x05, 0x01, 0x96, 0xcc, 0x02, 0x01, 0x01, 0x00,
            0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
            0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
            0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
            0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
            0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x94, 0x00, 0xcc, 0x00, 0xb0, 0x00, 0x58,
            0x00, 0x94, 0x00, 0xcc, 0x00, 0xb0, 0x00, 0x58, 0x00, 0x94, 0x00, 0xcc, 0x00, 0xb0,
            0x00, 0x58, 0x00, 0x94, 0x00, 0xcc, 0x00, 0xb0, 0x00, 0x58, 0x00, 0x94, 0x00, 0xcc,
            0x00, 0xb0, 0x00, 0x58, 0x00, 0x94, 0x00, 0xcc, 0x00, 0xb0, 0x00, 0x58, 0x00, 0x94,
            0x00, 0xcc, 0x00, 0xb0, 0x00, 0x58, 0x00, 0x94, 0x00, 0xcc, 0x00, 0xb0, 0x00, 0x58,
        ];
        let expected_512: Vec<u8> = (0..512)
            .map(|i| [0x11u8, 0x22, 0x11, 0x33][(i + (i / 32)) % 4])
            .collect();
        let mut out = vec![0xAAu8; 512];
        rans32_decode_chunk(GOLDEN_CUDA_RANS32_MODE2_512, &mut out).unwrap();
        assert_eq!(out, expected_512);
        // Also confirm our test encoder produces the exact same bytes on this exact distribution.
        assert_eq!(
            encode_rans32_chunk_for_test(&expected_512),
            GOLDEN_CUDA_RANS32_MODE2_512
        );

        // Exercise the 8-group sub-tile fast path (16..63 bytes/lane, below the 64-byte main tile
        // threshold) across sub-tile, multi-sub-tile, and ragged tail lengths.
        let mut st = 0x517c_c1b7_2722_0a95u64;
        for &len in &[256usize, 512, 768, 1024, 1536, 2048, 2305, 3072, 4096, 4353] {
            let mut raw = vec![0u8; len];
            for b in &mut raw {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                let r = (st >> 56) as u8;
                *b = if r < 150 { r & 15 } else { r };
            }
            let enc = encode_rans32_chunk_for_test(&raw);
            let mut got = vec![0x55u8; len];
            rans32_decode_chunk(&enc, &mut got).unwrap();
            assert_eq!(got, raw, "sub-tile mismatch at len={len}");
            // Corrupting the final payload byte must still fail terminal-state verification.
            let mut bad = enc.clone();
            *bad.last_mut().unwrap() ^= 0x01;
            let mut bad_out = vec![0u8; len];
            assert!(
                rans32_decode_chunk(&bad, &mut bad_out).is_err(),
                "expected corruption failure at len={len}"
            );
        }
    }

    #[test]
    fn single_large_bytes_transform_uses_parallel_crc_and_matches_reference() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let bytes_len = PAR_CRC_MIN + 262_144; // 1.25 MiB (> PAR_CRC_MIN)

        // 1. Standalone single-Bytes plan (`num_mats == 0`, `transforms.len() == 1`).
        let plan = Plan::new(
            bytes_len,
            &[Field {
                offset: 0,
                length: bytes_len,
                encoding: Encoding::Bytes,
            }],
        )
        .unwrap();
        let gplan = GpuPlan::from_plan(&plan).unwrap();
        assert_eq!(gplan.num_mats(), 0);
        assert_eq!(gplan.transforms().len(), 1);
        let raw: Vec<u8> = (0..bytes_len)
            .map(|i| ((i.wrapping_mul(29) ^ (i >> 7)) & 0xff) as u8)
            .collect();
        let (pkt, sc, oc) = build_gkv1_page_packet_for_test(&gplan, &raw);
        for p in [None, Some(&pool)] {
            let mut out = vec![0x5Au8; bytes_len];
            gplan
                .decode_checked_cpu(&[&pkt], &mut out, sc, oc, p)
                .unwrap();
            assert_eq!(out, raw);
            let err = gplan
                .decode_checked_cpu(&[&pkt], &mut out, sc, oc ^ 1, p)
                .unwrap_err();
            assert_eq!(
                err.get_ref().and_then(|e| e.downcast_ref::<Checksum>()),
                Some(&Checksum::Original)
            );
        }

        // 2. Mixed matrix + single large Bytes interval (`num_mats == 1`, `transforms.len() == 1`).
        let mix_total = MATRIX_BYTES + bytes_len;
        let mix_plan = Plan::new(
            mix_total,
            &[
                Field {
                    offset: 0,
                    length: MATRIX_BYTES,
                    encoding: Encoding::Float32Matrix128,
                },
                Field {
                    offset: MATRIX_BYTES,
                    length: bytes_len,
                    encoding: Encoding::Bytes,
                },
            ],
        )
        .unwrap();
        let mix_gplan = GpuPlan::from_plan(&mix_plan).unwrap();
        assert_eq!(mix_gplan.num_mats(), 1);
        assert_eq!(mix_gplan.transforms().len(), 1);
        let mut mix_raw = vec![0u8; mix_total];
        mix_raw[MATRIX_BYTES..].copy_from_slice(&raw);
        let mut ans_buf = vec![0u8; mix_gplan.ans_total_bytes()];
        for c in mix_gplan.coalesce() {
            ans_buf[c.ans_offset..c.ans_offset + c.length]
                .copy_from_slice(&mix_raw[c.trans_offset..c.trans_offset + c.length]);
        }
        let mut mix_pkt = Vec::new();
        mix_pkt.extend_from_slice(&MAGIC.to_le_bytes());
        mix_pkt.extend_from_slice(&VERSION.to_le_bytes());
        mix_pkt.extend_from_slice(&(mix_total as u32).to_le_bytes());
        mix_pkt.extend_from_slice(&(mix_gplan.num_chunks() as u32).to_le_bytes());
        mix_pkt.extend_from_slice(&(mix_gplan.num_mats() as u32).to_le_bytes());
        mix_pkt.extend_from_slice(&0u32.to_le_bytes());
        for &sz in mix_gplan.chunk_sizes() {
            mix_pkt.extend_from_slice(&(RAW_FLAG | (sz as u32)).to_le_bytes());
        }
        mix_pkt.extend_from_slice(&[0u8; 8]); // 1 matrix x 4 u16 lane counts = 0
        for (&off, &sz) in mix_gplan
            .chunk_offsets()
            .iter()
            .zip(mix_gplan.chunk_sizes())
        {
            mix_pkt.extend_from_slice(&ans_buf[off..off + sz]);
        }
        let msc = crc32_par(&mix_pkt, None);
        let moc = crc32_par(&mix_raw, None);
        for p in [None, Some(&pool)] {
            let mut out = vec![0xA5u8; mix_total];
            mix_gplan
                .decode_checked_cpu(&[&mix_pkt], &mut out, msc, moc, p)
                .unwrap();
            assert_eq!(out, mix_raw);
            let err = mix_gplan
                .decode_checked_cpu(&[&mix_pkt], &mut out, msc, moc ^ 1, p)
                .unwrap_err();
            assert_eq!(
                err.get_ref().and_then(|e| e.downcast_ref::<Checksum>()),
                Some(&Checksum::Original)
            );
        }
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_gpu_codec_rans32_and_decode_checked_cpu() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. Standalone 64 KiB rANS32 chunk benchmarks (sparse mode 2 and dense mode 3).
        let mut sparse_raw = vec![0u8; ANS_CHUNK];
        let mut dense_raw = vec![0u8; ANS_CHUNK];
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        for i in 0..ANS_CHUNK {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Skewed 32-symbol distribution -> mode 2 sparse table (~4.2 bits/byte).
            let r = (st >> 56) as u8;
            sparse_raw[i] = if r < 140 {
                124 + (r & 3)
            } else {
                112 + (r & 31)
            };
            // Skewed 220-symbol distribution -> mode 3 dense table (~5.8 bits/byte).
            dense_raw[i] = if r < 160 {
                0x38 + (r & 15)
            } else {
                ((st >> 40) as u8) % 220
            };
        }
        let sparse_enc = encode_rans32_chunk_for_test(&sparse_raw);
        let dense_enc = encode_rans32_chunk_for_test(&dense_raw);
        assert_eq!(sparse_enc[0], 2);
        assert_eq!(dense_enc[0], 3);

        let mut chunk_out = vec![0u8; ANS_CHUNK];
        rans32_decode_chunk(&sparse_enc, &mut chunk_out).unwrap();
        assert_eq!(chunk_out, sparse_raw);
        rans32_decode_chunk(&dense_enc, &mut chunk_out).unwrap();
        assert_eq!(chunk_out, dense_raw);

        let chunk_iters = 500usize;
        let t0 = Instant::now();
        for _ in 0..chunk_iters {
            rans32_decode_chunk(black_box(&sparse_enc), &mut chunk_out).unwrap();
        }
        let rans_sparse_us = t0.elapsed().as_secs_f64() * 1e6;
        let chk_sparse = crc32_par(&chunk_out, None);

        let t0 = Instant::now();
        for _ in 0..chunk_iters {
            rans32_decode_chunk(black_box(&dense_enc), &mut chunk_out).unwrap();
        }
        let rans_dense_us = t0.elapsed().as_secs_f64() * 1e6;
        let chk_dense = crc32_par(&chunk_out, None);

        // 2. Full 40-layer DeepSeek Latent576 + Index132 (3.29 MiB) GKV1/v2 decode_checked_cpu (1t and 4t).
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
        let plan = Plan::new(off, &fields).unwrap();
        let gplan = GpuPlan::from_plan(&plan).unwrap();
        let mut page_raw = vec![0u8; off];
        let mut ps = 0x1234_5678_9abc_def0u64;
        for (i, b) in page_raw.iter_mut().enumerate() {
            if (i & 3) == 0 {
                ps = ps.wrapping_mul(6364136223846793005).wrapping_add(1);
            }
            let r = (ps >> ((i & 3) * 16)) as u8;
            let lane = i % 576;
            *b = if lane >= 512 {
                124u8.wrapping_add(r & 7)
            } else if r < 180 {
                0x38u8.wrapping_add(r & 15)
            } else {
                0x20u8.wrapping_add(r & 63)
            };
        }
        let (page_pkt, page_sc, page_oc) = build_gkv1_page_packet_for_test(&gplan, &page_raw);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let mut page_out = vec![0u8; off];
        gplan
            .decode_checked_cpu(&[&page_pkt], &mut page_out, page_sc, page_oc, Some(&pool))
            .unwrap();
        assert_eq!(page_out, page_raw);

        let dec_1t_iters = 12usize;
        let t0 = Instant::now();
        for _ in 0..dec_1t_iters {
            gplan
                .decode_checked_cpu(
                    black_box(&[&page_pkt[..]]),
                    &mut page_out,
                    page_sc,
                    page_oc,
                    None,
                )
                .unwrap();
        }
        let dec_1t_us = t0.elapsed().as_secs_f64() * 1e6;

        let dec_4t_iters = 30usize;
        let t0 = Instant::now();
        for _ in 0..dec_4t_iters {
            gplan
                .decode_checked_cpu(
                    black_box(&[&page_pkt[..]]),
                    &mut page_out,
                    page_sc,
                    page_oc,
                    Some(&pool),
                )
                .unwrap();
        }
        let dec_4t_us = t0.elapsed().as_secs_f64() * 1e6;
        let chk_page = crc32_par(&page_out, None);

        println!(
            "BENCH rans_sparse_us={rans_sparse_us:.2} rans_dense_us={rans_dense_us:.2} dec_1t_us={dec_1t_us:.2} dec_4t_us={dec_4t_us:.2} pkt_bytes={} chk_sparse={chk_sparse:08x} chk_dense={chk_dense:08x} chk_page={chk_page:08x}",
            page_pkt.len()
        );
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_gpu_codec_subtile_2k_and_par_crc() {
        use std::hint::black_box;
        use std::time::Instant;

        // 2 KiB dense chunk: ~46 bytes/lane (< 64-byte main tile threshold -> 0 main tiles,
        // hits the 8-group 16-byte sub-tile fast path instead of scalar `step_lane`).
        let mut small_raw = vec![0u8; 2048];
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        for b in &mut small_raw {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = (st >> 56) as u8;
            *b = if r < 160 {
                0x38 + (r & 15)
            } else {
                ((st >> 40) as u8) % 220
            };
        }
        let small_enc = encode_rans32_chunk_for_test(&small_raw);
        let mut small_out = vec![0u8; 2048];
        rans32_decode_chunk(&small_enc, &mut small_out).unwrap();
        assert_eq!(small_out, small_raw);

        let iters = 25_000usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            rans32_decode_chunk(black_box(&small_enc), &mut small_out).unwrap();
        }
        let small2k_us = t0.elapsed().as_secs_f64() * 1e6;
        let chk_2k = crc32_par(&small_out, None);

        // Single 4 MiB Bytes transform plan under 4-thread pool (parallel CRC restoration).
        let big_len = 4 << 20;
        let big_plan = Plan::new(
            big_len,
            &[Field {
                offset: 0,
                length: big_len,
                encoding: Encoding::Bytes,
            }],
        )
        .unwrap();
        let big_gplan = GpuPlan::from_plan(&big_plan).unwrap();
        let big_raw: Vec<u8> = (0..big_len)
            .map(|i| ((i.wrapping_mul(17) ^ (i >> 9)) & 0xff) as u8)
            .collect();
        let mut big_pkt = Vec::new();
        big_pkt.extend_from_slice(&MAGIC.to_le_bytes());
        big_pkt.extend_from_slice(&VERSION.to_le_bytes());
        big_pkt.extend_from_slice(&(big_len as u32).to_le_bytes());
        big_pkt.extend_from_slice(&(big_gplan.num_chunks() as u32).to_le_bytes());
        big_pkt.extend_from_slice(&0u32.to_le_bytes());
        big_pkt.extend_from_slice(&0u32.to_le_bytes());
        for &sz in big_gplan.chunk_sizes() {
            big_pkt.extend_from_slice(&(RAW_FLAG | (sz as u32)).to_le_bytes());
        }
        big_pkt.extend_from_slice(&big_raw);
        let big_sc = crc32_par(&big_pkt, None);
        let big_oc = crc32_par(&big_raw, None);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let mut big_out = vec![0u8; big_len];
        big_gplan
            .decode_checked_cpu(&[&big_pkt], &mut big_out, big_sc, big_oc, Some(&pool))
            .unwrap();
        assert_eq!(big_out, big_raw);

        let big_iters = 40usize;
        let t0 = Instant::now();
        for _ in 0..big_iters {
            big_gplan
                .decode_checked_cpu(
                    black_box(&[&big_pkt[..]]),
                    &mut big_out,
                    big_sc,
                    big_oc,
                    Some(&pool),
                )
                .unwrap();
        }
        let big_4t_us = t0.elapsed().as_secs_f64() * 1e6;
        let chk_big = crc32_par(&big_out, None);

        println!(
            "SUBTILE_BENCH small2k_us={small2k_us:.2} big_4t_us={big_4t_us:.2} chk_2k={chk_2k:08x} chk_big={chk_big:08x}"
        );
    }
}
