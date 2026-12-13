/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Self-healing per-directory metadata catalog (`.catalog`) for `.ckpt` startup scans.
//!
//! `.ckpt` files remain the authoritative on-disk source of truth. On Unix, the
//! catalog is a compact, CRC32-framed, append-only sidecar inside each
//! `DirectoryLock`-owned namespace directory that caches each record's trimmed
//! header metadata keyed by `(file_name, FileStamp)`.
//!
//! On startup, `record::scan` streams `.catalog` sequentially, sweeps `.ckpt`
//! entries in `d_ino` order via `symlink_metadata`, verifies POSIX
//! identity/size/timestamps/mode/ownership and owner-only DAC readability, and
//! skips opening `.ckpt` files whose stamp matches. Any missing, resized,
//! replaced, chmodded, chowned, foreign-owned, or unreadable file misses the
//! catalog and falls back to opening and reading the `.ckpt` header from disk.
//!
//! Trade-off and assumptions: the catalog assumes exclusive ownership under
//! `DirectoryLock` by the current Unix user (sidecars with foreign ownership
//! or group/world write bits are ignored). Skipping `.ckpt` opens on a matching
//! POSIX `FileStamp` means silent on-disk media errors with unchanged inode
//! metadata are detected on subsequent read rather than at boot, and an
//! external same-tick, same-length in-place edit that alters header parent
//! metadata could affect orphan pruning before a read detects it. All catalog
//! writes are best-effort hints: failures never fail startup or record
//! publication.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, Hash, Hasher};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use super::packed;
use super::record::{HEADER_BYTES, Header, open_read_nofollow_nonblock, parse_file_name};
use crate::PrefixKey;

pub(crate) const CATALOG_NAME: &str = ".catalog";
pub(crate) const CATALOG_TEMP_NAME: &str = ".catalog.tmp";

const MAGIC: [u8; 8] = *b"FLRCAT01";
const VERSION: u32 = 1;
const FILE_HEADER_BYTES: usize = 12;
const KIND_FULL: u8 = 1;
const KIND_STAT: u8 = 2;
const KIND_CAPPED: u8 = 3;
const STAMP_BYTES: usize = 68;
const MAX_META_BYTES: usize = HEADER_BYTES + packed::MAX_DIRECTORY;
const MAX_NAME_BYTES: usize = 256;
const MAX_PAYLOAD_BYTES: usize = full_frame_payload_len(MAX_NAME_BYTES, MAX_META_BYTES);
pub(crate) const MAX_CATALOG_BYTES: u64 = 512 << 20;
const CAPPED_FRAME_BYTES: u64 = 9;
const LOCK_STRIPES: usize = 64;
const CATALOG_IO_BUF_BYTES: usize = 256 * 1024;
const STACK_FRAME_BYTES: usize = 1024;
const MAX_STAT_FRAME_BYTES: usize = 8 + 1 + STAMP_BYTES * 2 + 2 + MAX_NAME_BYTES;

/// Lowercase ASCII hex LUT matching `record::parse_file_name` (`0-9`, `a-f` only).
const HEX_LOWER_VAL: [u8; 256] = {
    let mut lut = [0xffu8; 256];
    let mut b = b'0';
    while b <= b'9' {
        lut[b as usize] = b - b'0';
        b += 1;
    }
    let mut b = b'a';
    while b <= b'f' {
        lut[b as usize] = b - b'a' + 10;
        b += 1;
    }
    lut
};

/// Fast non-cryptographic hasher for process-local `DirectoryLock`-owned `Catalog` maps
/// keyed by `PrefixKey` (`consumed_tokens: u64` + 128-bit digest).
#[derive(Clone, Copy, Default)]
struct PrefixKeyBuildHasher;

struct PrefixKeyHasher {
    state: u64,
}

impl BuildHasher for PrefixKeyBuildHasher {
    type Hasher = PrefixKeyHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        PrefixKeyHasher {
            state: 0x9e37_79b9_7f4a_7c15,
        }
    }
}

impl Hasher for PrefixKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.state;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^ (h >> 33)
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.state = self
            .state
            .rotate_left(5)
            .wrapping_mul(0x517c_c1b7_2722_0a95)
            ^ i.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            self.write_u64(word);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (idx, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (idx * 8);
            }
            self.write_u64(tail ^ ((rem.len() as u64) << 56));
        }
    }
}

#[inline]
fn trimmed_fixed_len(fixed_block: &[u8]) -> usize {
    let mut len = fixed_block.len();
    while len >= 32 {
        let s = &fixed_block[len - 32..len];
        let w0 = u64::from_ne_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
        let w1 = u64::from_ne_bytes([s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]]);
        let w2 = u64::from_ne_bytes([s[16], s[17], s[18], s[19], s[20], s[21], s[22], s[23]]);
        let w3 = u64::from_ne_bytes([s[24], s[25], s[26], s[27], s[28], s[29], s[30], s[31]]);
        if (w0 | w1 | w2 | w3) != 0 {
            break;
        }
        len -= 32;
    }
    while len >= 8 {
        let s = &fixed_block[len - 8..len];
        let w = u64::from_ne_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
        if w != 0 {
            break;
        }
        len -= 8;
    }
    while len > 0 && fixed_block[len - 1] == 0 {
        len -= 1;
    }
    len
}

#[inline]
fn parse_ckpt_name_bytes(bytes: &[u8]) -> Option<PrefixKey> {
    if bytes.len() != 54 || bytes[16] != b'-' || &bytes[49..54] != b".ckpt" {
        return None;
    }
    let mut consumed = 0u64;
    let mut bad = 0u8;
    for i in 0..8 {
        let hi = HEX_LOWER_VAL[bytes[i * 2] as usize];
        let lo = HEX_LOWER_VAL[bytes[i * 2 + 1] as usize];
        bad |= hi | lo;
        consumed = (consumed << 8) | u64::from((hi << 4) | lo);
    }
    let mut digest = [0u8; 16];
    let d_bytes = &bytes[17..49];
    for i in 0..16 {
        let hi = HEX_LOWER_VAL[d_bytes[i * 2] as usize];
        let lo = HEX_LOWER_VAL[d_bytes[i * 2 + 1] as usize];
        bad |= hi | lo;
        digest[i] = (hi << 4) | lo;
    }
    if (bad & 0xf0) != 0 {
        return None;
    }
    Some(PrefixKey {
        consumed_tokens: consumed,
        digest,
    })
}

/// Validates UTF-8 and parses `<16-lower-hex>-<32-lower-hex>.ckpt` in a single pass for
/// well-formed `.ckpt` catalog frames, falling back to `from_utf8` + `parse_file_name`
/// so invalid UTF-8 still fails closed (`Err(())`) and non-`.ckpt` UTF-8 names return `Ok(None)`.
#[inline]
fn parse_catalog_name(bytes: &[u8]) -> Result<Option<PrefixKey>, ()> {
    if let Some(key) = parse_ckpt_name_bytes(bytes) {
        return Ok(Some(key));
    }
    let name = std::str::from_utf8(bytes).map_err(|_| ())?;
    Ok(parse_file_name(name))
}

const fn full_frame_payload_len(name_len: usize, meta_len: usize) -> usize {
    1 + STAMP_BYTES + 2 + name_len + 2 + 4 + meta_len
}

/// Exact POSIX inode identity, size, timestamps, mode, and ownership stamp.
/// Combined with an owner-only DAC readability check, this invalidates entries
/// across normal local filesystem mutations (`write`, `truncate`, `rename`,
/// `chmod`, `chown`, cross-device copy, and credential changes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileStamp {
    pub(crate) dev: u64,
    pub(crate) ino: u64,
    pub(crate) size: u64,
    pub(crate) mtime_sec: i64,
    pub(crate) mtime_nsec: i64,
    pub(crate) ctime_sec: i64,
    pub(crate) ctime_nsec: i64,
    pub(crate) mode: u32,
    pub(crate) uid: u32,
    pub(crate) gid: u32,
}

impl FileStamp {
    pub(crate) fn from_metadata(metadata: &fs::Metadata) -> Self {
        Self {
            dev: metadata.dev(),
            ino: metadata.ino(),
            size: metadata.size(),
            mtime_sec: metadata.mtime(),
            mtime_nsec: metadata.mtime_nsec(),
            ctime_sec: metadata.ctime(),
            ctime_nsec: metadata.ctime_nsec(),
            mode: metadata.mode(),
            uid: metadata.uid(),
            gid: metadata.gid(),
        }
    }

    #[inline]
    fn to_bytes(self) -> [u8; STAMP_BYTES] {
        let mut out = [0u8; STAMP_BYTES];
        out[0..8].copy_from_slice(&self.dev.to_le_bytes());
        out[8..16].copy_from_slice(&self.ino.to_le_bytes());
        out[16..24].copy_from_slice(&self.size.to_le_bytes());
        out[24..32].copy_from_slice(&self.mtime_sec.to_le_bytes());
        out[32..40].copy_from_slice(&self.mtime_nsec.to_le_bytes());
        out[40..48].copy_from_slice(&self.ctime_sec.to_le_bytes());
        out[48..56].copy_from_slice(&self.ctime_nsec.to_le_bytes());
        out[56..60].copy_from_slice(&self.mode.to_le_bytes());
        out[60..64].copy_from_slice(&self.uid.to_le_bytes());
        out[64..68].copy_from_slice(&self.gid.to_le_bytes());
        out
    }

    #[inline]
    fn decode(bytes: &[u8]) -> Option<Self> {
        let b: &[u8; STAMP_BYTES] = bytes.get(..STAMP_BYTES)?.try_into().ok()?;
        Some(Self {
            dev: u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            ino: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
            size: u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
            mtime_sec: i64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]),
            mtime_nsec: i64::from_le_bytes([b[32], b[33], b[34], b[35], b[36], b[37], b[38], b[39]]),
            ctime_sec: i64::from_le_bytes([b[40], b[41], b[42], b[43], b[44], b[45], b[46], b[47]]),
            ctime_nsec: i64::from_le_bytes([b[48], b[49], b[50], b[51], b[52], b[53], b[54], b[55]]),
            mode: u32::from_le_bytes([b[56], b[57], b[58], b[59]]),
            uid: u32::from_le_bytes([b[60], b[61], b[62], b[63]]),
            gid: u32::from_le_bytes([b[64], b[65], b[66], b[67]]),
        })
    }
}

pub(crate) fn current_euid() -> u32 {
    // SAFETY: `geteuid` is thread-safe, has no preconditions, and cannot fail.
    unsafe { libc::geteuid() }
}

/// Conservative POSIX DAC fast path: accept a catalog hit without opening the
/// checkpoint only when the current effective UID owns the file and the owner
/// read bit (`0o400`) is set. Any non-owner file (including supplementary-group
/// or `0604` edge cases) or `0000` mode forces an authoritative `open()` so the
/// kernel decides readability.
fn stamp_is_readable(stamp: FileStamp, euid: u32) -> bool {
    stamp.uid == euid && (stamp.mode & 0o400) != 0
}

/// Verify that an opened `.catalog` sidecar is a single-linked regular file
/// owned by the current effective user and not group- or world-writable.
fn sidecar_metadata_trusted(meta: &fs::Metadata, euid: u32) -> bool {
    meta.is_file() && meta.nlink() == 1 && meta.uid() == euid && (meta.mode() & 0o022) == 0
}

/// Borrowed view of a compact `.ckpt` header stored in a `CompactMeta` or in
/// `Catalog`'s contiguous metadata arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompactMetaRef<'a> {
    fixed: &'a [u8],
    dir: &'a [u8],
}

impl<'a> CompactMetaRef<'a> {
    pub(crate) fn from_raw(raw: &'a [u8]) -> Option<Self> {
        if raw.len() < HEADER_BYTES {
            return None;
        }
        let fixed_block = &raw[..HEADER_BYTES];
        let dir = &raw[HEADER_BYTES..];
        if dir.len() > packed::MAX_DIRECTORY {
            return None;
        }
        let trimmed_len = trimmed_fixed_len(fixed_block);
        Some(Self {
            fixed: &fixed_block[..trimmed_len],
            dir,
        })
    }

    pub(crate) fn fixed(self) -> &'a [u8] {
        self.fixed
    }

    pub(crate) fn dir(self) -> &'a [u8] {
        self.dir
    }

    pub(crate) fn decode_header_into(self, scratch: &mut Vec<u8>) -> crate::Result<Header> {
        if self.dir.is_empty() {
            let mut block = [0u8; HEADER_BYTES];
            block[..self.fixed.len()].copy_from_slice(self.fixed);
            Header::decode(&block)
        } else {
            let total = HEADER_BYTES + self.dir.len();
            scratch.clear();
            scratch.reserve(total);
            scratch.extend_from_slice(self.fixed);
            scratch.resize(HEADER_BYTES, 0);
            scratch.extend_from_slice(self.dir);
            Header::decode(scratch)
        }
    }
}

/// Lossless compact representation of a `.ckpt` record's raw header metadata.
///
/// The fixed 4,096-byte header block is stored only through its last nonzero
/// byte and zero-padded back to `HEADER_BYTES` on decode; any trailing v4
/// packed directory is stored verbatim after it. This preserves exact original
/// bytes (including legacy encoding versions) while avoiding trailing zero
/// padding in the sidecar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompactMeta {
    fixed_len: u16,
    bytes: Vec<u8>,
}

impl CompactMeta {
    pub(crate) fn from_raw(raw: &[u8]) -> Option<Self> {
        let borrowed = CompactMetaRef::from_raw(raw)?;
        let mut bytes = Vec::with_capacity(borrowed.fixed.len() + borrowed.dir.len());
        bytes.extend_from_slice(borrowed.fixed);
        bytes.extend_from_slice(borrowed.dir);
        Some(Self {
            fixed_len: borrowed.fixed.len() as u16,
            bytes,
        })
    }

    pub(crate) fn as_ref(&self) -> CompactMetaRef<'_> {
        CompactMetaRef {
            fixed: &self.bytes[..self.fixed_len as usize],
            dir: &self.bytes[self.fixed_len as usize..],
        }
    }

    #[cfg(test)]
    fn fixed(&self) -> &[u8] {
        self.as_ref().fixed()
    }

    #[cfg(test)]
    fn dir(&self) -> &[u8] {
        self.as_ref().dir()
    }

    #[cfg(test)]
    fn decode_header(&self) -> crate::Result<Header> {
        let mut scratch = Vec::new();
        self.as_ref().decode_header_into(&mut scratch)
    }

    pub(crate) fn encoded_frame_bytes(&self, name_len: usize) -> u64 {
        (8 + full_frame_payload_len(name_len, self.bytes.len())) as u64
    }
}

struct CatalogEntry {
    stamp: FileStamp,
    offset: usize,
    fixed_len: u16,
    dir_len: u32,
}

pub(crate) struct Catalog {
    entries: HashMap<PrefixKey, CatalogEntry, PrefixKeyBuildHasher>,
    blob: Vec<u8>,
    euid: u32,
    existed: bool,
    total_frames: usize,
    had_corruption: bool,
    capped: bool,
}

impl Catalog {
    fn empty(
        euid: u32,
        existed: bool,
        had_corruption: bool,
        entry_capacity: usize,
        blob_capacity: usize,
    ) -> Self {
        Self {
            entries: HashMap::with_capacity_and_hasher(entry_capacity, PrefixKeyBuildHasher),
            blob: Vec::with_capacity(blob_capacity),
            euid,
            existed,
            total_frames: 0,
            had_corruption,
            capped: false,
        }
    }

    /// Sequentially stream `.catalog` from `directory`. Never fails: missing,
    /// symlinked, multiply linked, foreign-owned, group/world-writable,
    /// non-regular, oversized, or partially written catalogs degrade cleanly to
    /// whatever valid prefix was recovered.
    pub(crate) fn load(directory: &Path) -> Self {
        Self::load_with_limit(directory, MAX_CATALOG_BYTES)
    }

    fn load_with_limit(directory: &Path, max_bytes: u64) -> Self {
        let euid = current_euid();
        let path = directory.join(CATALOG_NAME);
        let Ok(file) = open_read_nofollow_nonblock(&path) else {
            return Self::empty(euid, false, false, 0, 0);
        };
        let Ok(meta) = file.metadata() else {
            return Self::empty(euid, false, false, 0, 0);
        };
        if !sidecar_metadata_trusted(&meta, euid) {
            return Self::empty(euid, false, false, 0, 0);
        }
        if meta.len() > max_bytes {
            return Self::empty(euid, true, true, 0, 0);
        }
        let entry_hint = ((meta.len() / 256) as usize).min(65_536);
        let blob_hint = ((meta.len() * 3 / 4) as usize).min(max_bytes as usize);
        Self::parse_buf_reader(
            BufReader::with_capacity(CATALOG_IO_BUF_BYTES, file),
            euid,
            max_bytes,
            entry_hint,
            blob_hint,
        )
    }

    fn parse_buf_reader(
        mut reader: impl BufRead,
        euid: u32,
        max_bytes: u64,
        entry_hint: usize,
        blob_hint: usize,
    ) -> Self {
        let mut header = [0u8; FILE_HEADER_BYTES];
        if reader.read_exact(&mut header).is_err()
            || header[..8] != MAGIC
            || u32::from_le_bytes(header[8..12].try_into().unwrap()) != VERSION
        {
            return Self::empty(euid, true, true, 0, 0);
        }
        let mut catalog = Self::empty(euid, true, false, entry_hint, blob_hint);
        let mut read_bytes = FILE_HEADER_BYTES as u64;
        let mut frame_head = [0u8; 8];
        let mut scratch = Vec::new();
        loop {
            let (pos, avail_len, corrupted) = match reader.fill_buf() {
                Ok(avail) if avail.is_empty() => break, // Clean EOF
                Ok(avail) => {
                    let avail_len = avail.len();
                    let mut pos = 0usize;
                    let mut corrupted = false;
                    while avail_len - pos >= 8 {
                        let payload_len = u32::from_le_bytes([
                            avail[pos],
                            avail[pos + 1],
                            avail[pos + 2],
                            avail[pos + 3],
                        ]) as usize;
                        let expected_crc = u32::from_le_bytes([
                            avail[pos + 4],
                            avail[pos + 5],
                            avail[pos + 6],
                            avail[pos + 7],
                        ]);
                        let next_bytes = read_bytes
                            .saturating_add(8)
                            .saturating_add(payload_len as u64);
                        if payload_len == 0
                            || payload_len > MAX_PAYLOAD_BYTES
                            || next_bytes > max_bytes
                        {
                            corrupted = true;
                            break;
                        }
                        let frame_len = 8 + payload_len;
                        if avail_len - pos < frame_len {
                            break;
                        }
                        let payload = &avail[pos + 8..pos + frame_len];
                        pos += frame_len;
                        read_bytes = next_bytes;
                        if crc32fast::hash(payload) != expected_crc {
                            corrupted = true;
                            break;
                        }
                        catalog.total_frames += 1;
                        if !catalog.apply_payload(payload) {
                            corrupted = true;
                            break;
                        }
                    }
                    (pos, avail_len, corrupted)
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    catalog.had_corruption = true;
                    break;
                }
            };
            reader.consume(pos);
            if corrupted {
                catalog.had_corruption = true;
                break;
            }
            if pos == avail_len {
                continue;
            }
            // Frame header or payload straddles the buffer boundary; read one frame via scratch.
            match read_frame_header(&mut reader, &mut frame_head) {
                Ok(false) => break,
                Ok(true) => {}
                Err(()) => {
                    catalog.had_corruption = true;
                    break;
                }
            }
            let payload_len = u32::from_le_bytes(frame_head[0..4].try_into().unwrap()) as usize;
            let expected_crc = u32::from_le_bytes(frame_head[4..8].try_into().unwrap());
            let next_bytes = read_bytes
                .saturating_add(8)
                .saturating_add(payload_len as u64);
            if payload_len == 0 || payload_len > MAX_PAYLOAD_BYTES || next_bytes > max_bytes {
                catalog.had_corruption = true;
                break;
            }
            if scratch.len() < payload_len {
                scratch.resize(payload_len, 0);
            }
            let payload = &mut scratch[..payload_len];
            if reader.read_exact(payload).is_err() {
                catalog.had_corruption = true;
                break;
            }
            read_bytes = next_bytes;
            if crc32fast::hash(payload) != expected_crc {
                catalog.had_corruption = true;
                break;
            }
            catalog.total_frames += 1;
            if !catalog.apply_payload(payload) {
                catalog.had_corruption = true;
                break;
            }
        }
        catalog
    }

    pub(crate) fn is_capped(&self) -> bool {
        self.capped
    }

    fn meta_for(&self, entry: &CatalogEntry) -> CompactMetaRef<'_> {
        let fixed_end = entry.offset + entry.fixed_len as usize;
        let dir_end = fixed_end + entry.dir_len as usize;
        CompactMetaRef {
            fixed: &self.blob[entry.offset..fixed_end],
            dir: &self.blob[fixed_end..dir_end],
        }
    }

    pub(crate) fn lookup(&self, key: PrefixKey, stamp: FileStamp) -> Option<CompactMetaRef<'_>> {
        if !stamp_is_readable(stamp, self.euid) {
            return None;
        }
        let entry = self.entries.get(&key)?;
        (entry.stamp == stamp).then(|| self.meta_for(entry))
    }

    /// Return true when `key` matched `stamp` in `.catalog` and only missed
    /// lookup because the owner-only DAC fast path declined it.
    pub(crate) fn is_dac_only_unchanged(&self, key: PrefixKey, stamp: FileStamp) -> bool {
        !stamp_is_readable(stamp, self.euid)
            && self
                .entries
                .get(&key)
                .is_some_and(|entry| entry.stamp == stamp)
    }

    pub(crate) fn entry(&self, key: PrefixKey) -> Option<(FileStamp, CompactMetaRef<'_>)> {
        self.entries
            .get(&key)
            .map(|entry| (entry.stamp, self.meta_for(entry)))
    }

    fn apply_payload(&mut self, payload: &[u8]) -> bool {
        let Some(&kind) = payload.first() else {
            return false;
        };
        let body = &payload[1..];
        match kind {
            KIND_FULL => {
                let Some(stamp) = FileStamp::decode(body) else {
                    return false;
                };
                let rest = &body[STAMP_BYTES..];
                if rest.len() < 2 {
                    return false;
                }
                let name_len = u16::from_le_bytes(rest[0..2].try_into().unwrap()) as usize;
                let rest = &rest[2..];
                if name_len == 0 || name_len > MAX_NAME_BYTES || rest.len() < name_len + 6 {
                    return false;
                }
                let name_bytes = &rest[..name_len];
                let rest = &rest[name_len..];
                let fixed_len = u16::from_le_bytes(rest[0..2].try_into().unwrap()) as usize;
                let dir_len = u32::from_le_bytes(rest[2..6].try_into().unwrap()) as usize;
                let rest = &rest[6..];
                let Some(expected) = fixed_len.checked_add(dir_len) else {
                    return false;
                };
                if fixed_len > HEADER_BYTES
                    || dir_len > packed::MAX_DIRECTORY
                    || rest.len() != expected
                {
                    return false;
                }
                let Ok(maybe_key) = parse_catalog_name(name_bytes) else {
                    return false;
                };
                if let Some(key) = maybe_key {
                    let offset = self.blob.len();
                    self.blob.extend_from_slice(rest);
                    self.entries.insert(
                        key,
                        CatalogEntry {
                            stamp,
                            offset,
                            fixed_len: fixed_len as u16,
                            dir_len: dir_len as u32,
                        },
                    );
                }
                true
            }
            KIND_STAT => {
                if body.len() < STAMP_BYTES * 2 + 2 {
                    return false;
                }
                let Some(old_stamp) = FileStamp::decode(&body[..STAMP_BYTES]) else {
                    return false;
                };
                let Some(new_stamp) = FileStamp::decode(&body[STAMP_BYTES..STAMP_BYTES * 2]) else {
                    return false;
                };
                let rest = &body[STAMP_BYTES * 2..];
                let name_len = u16::from_le_bytes(rest[0..2].try_into().unwrap()) as usize;
                let rest = &rest[2..];
                if name_len == 0 || name_len > MAX_NAME_BYTES || rest.len() != name_len {
                    return false;
                }
                let Ok(maybe_key) = parse_catalog_name(rest) else {
                    return false;
                };
                if new_stamp.dev == old_stamp.dev
                    && new_stamp.ino == old_stamp.ino
                    && new_stamp.size < old_stamp.size
                    && new_stamp.size >= HEADER_BYTES as u64
                    && let Some(key) = maybe_key
                    && let Some(entry) = self.entries.get_mut(&key)
                    && entry.stamp == old_stamp
                {
                    entry.stamp = new_stamp;
                }
                true
            }
            KIND_CAPPED => {
                if !body.is_empty() {
                    return false;
                }
                self.capped = true;
                true
            }
            _ => false,
        }
    }

    pub(crate) fn needs_rewrite(
        &self,
        live_records: usize,
        hits: usize,
        changed_misses: usize,
    ) -> bool {
        if live_records == 0 {
            return self.existed;
        }
        if !self.existed || self.had_corruption {
            return true;
        }
        if self.capped {
            // A capped catalog intentionally covers a bounded prefix of the
            // directory. Avoid rewriting on every boot unless its live hit
            // coverage has materially degraded or stale frames accumulated.
            let stale_entries = self.entries.len().saturating_sub(hits);
            return stale_entries > self.entries.len() / 4
                || self.total_frames > self.entries.len() + self.entries.len() / 4 + 16;
        }
        changed_misses > 0
            || self.entries.len() > live_records + live_records / 4
            || self.total_frames > live_records + live_records / 4 + 16
    }
}

/// Read an 8-byte frame header; returns `Ok(false)` on clean EOF at offset 0,
/// `Ok(true)` when all 8 bytes were read, or `Err(())` on a truncated header or
/// I/O error.
fn read_frame_header(reader: &mut impl Read, buf: &mut [u8; 8]) -> Result<bool, ()> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => return if filled == 0 { Ok(false) } else { Err(()) },
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(()),
        }
    }
    Ok(true)
}

/// Per-directory in-process serialization so concurrent writeback workers
/// (e.g. `selene-manager`) never race on initial `.catalog` header creation
/// or partial-write rollback.
fn directory_lock(directory: &Path) -> &'static Mutex<()> {
    static STRIPES: OnceLock<[Mutex<()>; LOCK_STRIPES]> = OnceLock::new();
    let stripes = STRIPES.get_or_init(|| std::array::from_fn(|_| Mutex::new(())));
    let mut hasher = DefaultHasher::new();
    directory.hash(&mut hasher);
    &stripes[(hasher.finish() as usize) % LOCK_STRIPES]
}

/// Best-effort removal of a leftover `.catalog.tmp` sidecar so failure to
/// remove a catalog temporary file never aborts mandatory startup recovery.
pub(crate) fn cleanup_temp(directory: &Path) {
    let _ = fs::remove_file(directory.join(CATALOG_TEMP_NAME));
}

/// Atomically rewrite `.catalog` with the verified surviving records (or remove
/// it if empty), enforcing `MAX_CATALOG_BYTES`. Best-effort: I/O errors are
/// ignored and `.catalog.tmp` is cleaned up on failure.
pub(crate) fn rewrite(directory: &Path, items: &[(FileStamp, &str, CompactMetaRef<'_>)]) {
    rewrite_with_limit(directory, items, MAX_CATALOG_BYTES);
}

fn rewrite_with_limit(
    directory: &Path,
    items: &[(FileStamp, &str, CompactMetaRef<'_>)],
    max_bytes: u64,
) {
    let _guard = directory_lock(directory)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let final_path = directory.join(CATALOG_NAME);
    if let Ok(existing) = fs::symlink_metadata(&final_path)
        && !sidecar_metadata_trusted(&existing, current_euid())
    {
        return;
    }
    if items.is_empty() {
        let _ = fs::remove_file(&final_path);
        return;
    }
    if max_bytes < FILE_HEADER_BYTES as u64 + CAPPED_FRAME_BYTES {
        return;
    }
    let temp_path = directory.join(CATALOG_TEMP_NAME);
    let _ = fs::remove_file(&temp_path);
    let result: io::Result<()> = (|| {
        let mut file = create_new_nofollow(&temp_path)?;
        let mut buf = Vec::with_capacity(CATALOG_IO_BUF_BYTES);
        buf.extend_from_slice(&file_header_bytes());
        let mut written = FILE_HEADER_BYTES as u64;
        let mut capped = false;
        for &(stamp, name, meta) in items {
            let Some(payload_len) = validated_full_frame_payload_len(name, meta) else {
                continue;
            };
            let frame_bytes = 8 + payload_len;
            let next_written = written.saturating_add(frame_bytes as u64);
            // Reserve space for `KIND_CAPPED` whenever more items may follow.
            if next_written.saturating_add(CAPPED_FRAME_BYTES) > max_bytes {
                capped = true;
                break;
            }
            if !buf.is_empty() && buf.len() + frame_bytes > CATALOG_IO_BUF_BYTES {
                file.write_all(&buf)?;
                buf.clear();
            }
            append_full_frame_unchecked(&mut buf, payload_len, stamp, name, meta);
            written = next_written;
        }
        if capped {
            if !buf.is_empty() && buf.len() + (CAPPED_FRAME_BYTES as usize) > CATALOG_IO_BUF_BYTES {
                file.write_all(&buf)?;
                buf.clear();
            }
            append_capped_frame(&mut buf);
        }
        if !buf.is_empty() {
            file.write_all(&buf)?;
        }
        drop(file);
        fs::rename(&temp_path, &final_path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
}

/// Best-effort append of a newly published `.ckpt` record to `.catalog` using
/// the already-open file descriptor (`fstat`) and raw metadata bytes.
pub(crate) fn append_published(path: &Path, file: &File, raw_meta: &[u8]) {
    let Some(directory) = path.parent() else {
        return;
    };
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let Ok(file_meta) = file.metadata() else {
        return;
    };
    let stamp = FileStamp::from_metadata(&file_meta);
    let Some(compact) = CompactMetaRef::from_raw(raw_meta) else {
        return;
    };
    let Some(payload_len) = validated_full_frame_payload_len(name, compact) else {
        return;
    };
    let total_len = 8 + payload_len;
    if total_len <= STACK_FRAME_BYTES {
        let mut stack = [0u8; STACK_FRAME_BYTES];
        write_full_frame_slice(&mut stack[..total_len], payload_len, stamp, name, compact);
        append_frame(directory, &stack[..total_len], true);
    } else {
        let mut frame = Vec::with_capacity(total_len);
        append_full_frame_unchecked(&mut frame, payload_len, stamp, name, compact);
        append_frame(directory, &frame, true);
    }
}

/// Best-effort append of a post-truncate stat update so row-truncated `.ckpt`
/// files remain catalog hits without re-reading their headers on next boot.
pub(crate) fn append_stat_update(path: &Path, old_meta: &fs::Metadata, new_meta: &fs::Metadata) {
    let Some(directory) = path.parent() else {
        return;
    };
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let old_stamp = FileStamp::from_metadata(old_meta);
    let new_stamp = FileStamp::from_metadata(new_meta);
    if old_stamp.dev != new_stamp.dev
        || old_stamp.ino != new_stamp.ino
        || new_stamp.size >= old_stamp.size
        || new_stamp.size < HEADER_BYTES as u64
    {
        return;
    }
    if name.is_empty() || name.len() > MAX_NAME_BYTES {
        return;
    }
    let payload_len = 1 + STAMP_BYTES * 2 + 2 + name.len();
    let total_len = 8 + payload_len;
    let mut stack = [0u8; MAX_STAT_FRAME_BYTES];
    let buf = &mut stack[..total_len];
    buf[0..4].copy_from_slice(&(payload_len as u32).to_le_bytes());
    buf[8] = KIND_STAT;
    buf[9..9 + STAMP_BYTES].copy_from_slice(&old_stamp.to_bytes());
    buf[9 + STAMP_BYTES..9 + STAMP_BYTES * 2].copy_from_slice(&new_stamp.to_bytes());
    let name_len_off = 9 + STAMP_BYTES * 2;
    buf[name_len_off..name_len_off + 2].copy_from_slice(&(name.len() as u16).to_le_bytes());
    buf[name_len_off + 2..total_len].copy_from_slice(name.as_bytes());
    let crc = crc32fast::hash(&buf[8..total_len]);
    buf[4..8].copy_from_slice(&crc.to_le_bytes());
    append_frame(directory, buf, false);
}

#[inline]
fn file_header_bytes() -> [u8; FILE_HEADER_BYTES] {
    let mut header = [0u8; FILE_HEADER_BYTES];
    header[..8].copy_from_slice(&MAGIC);
    header[8..12].copy_from_slice(&VERSION.to_le_bytes());
    header
}

#[cfg(test)]
fn write_file_header(writer: &mut impl Write) -> io::Result<()> {
    writer.write_all(&file_header_bytes())
}

#[inline]
fn validated_full_frame_payload_len(name: &str, meta: CompactMetaRef<'_>) -> Option<usize> {
    let fixed = meta.fixed();
    let dir = meta.dir();
    if name.is_empty() || name.len() > MAX_NAME_BYTES || fixed.len() > HEADER_BYTES {
        return None;
    }
    let payload_len = full_frame_payload_len(name.len(), fixed.len() + dir.len());
    (payload_len > 0 && payload_len <= MAX_PAYLOAD_BYTES).then_some(payload_len)
}

#[inline]
fn write_full_frame_slice(
    out: &mut [u8],
    payload_len: usize,
    stamp: FileStamp,
    name: &str,
    meta: CompactMetaRef<'_>,
) {
    let fixed = meta.fixed();
    let dir = meta.dir();
    let name_bytes = name.as_bytes();
    debug_assert_eq!(out.len(), 8 + payload_len);
    out[0..4].copy_from_slice(&(payload_len as u32).to_le_bytes());
    out[8] = KIND_FULL;
    let mut pos = 9;
    out[pos..pos + STAMP_BYTES].copy_from_slice(&stamp.to_bytes());
    pos += STAMP_BYTES;
    out[pos..pos + 2].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
    pos += 2;
    out[pos..pos + name_bytes.len()].copy_from_slice(name_bytes);
    pos += name_bytes.len();
    out[pos..pos + 2].copy_from_slice(&(fixed.len() as u16).to_le_bytes());
    pos += 2;
    out[pos..pos + 4].copy_from_slice(&(dir.len() as u32).to_le_bytes());
    pos += 4;
    out[pos..pos + fixed.len()].copy_from_slice(fixed);
    pos += fixed.len();
    out[pos..pos + dir.len()].copy_from_slice(dir);
    pos += dir.len();
    debug_assert_eq!(pos, out.len());
    let crc = crc32fast::hash(&out[8..]);
    out[4..8].copy_from_slice(&crc.to_le_bytes());
}

fn append_full_frame_unchecked(
    out: &mut Vec<u8>,
    payload_len: usize,
    stamp: FileStamp,
    name: &str,
    meta: CompactMetaRef<'_>,
) {
    let fixed = meta.fixed();
    let dir = meta.dir();
    let frame_start = out.len();
    out.reserve(8 + payload_len);
    out.extend_from_slice(&(payload_len as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 4]);
    let payload_start = out.len();
    out.push(KIND_FULL);
    out.extend_from_slice(&stamp.to_bytes());
    out.extend_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(&(fixed.len() as u16).to_le_bytes());
    out.extend_from_slice(&(dir.len() as u32).to_le_bytes());
    out.extend_from_slice(fixed);
    out.extend_from_slice(dir);
    debug_assert_eq!(out.len() - payload_start, payload_len);
    let crc = crc32fast::hash(&out[payload_start..]);
    out[frame_start + 4..frame_start + 8].copy_from_slice(&crc.to_le_bytes());
}

fn append_capped_frame(out: &mut Vec<u8>) {
    let frame_start = out.len();
    out.reserve(9);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&[0u8; 4]);
    let payload_start = out.len();
    out.push(KIND_CAPPED);
    let crc = crc32fast::hash(&out[payload_start..]);
    out[frame_start + 4..frame_start + 8].copy_from_slice(&crc.to_le_bytes());
}

#[cfg(test)]
fn encode_full_frame(
    out: &mut Vec<u8>,
    stamp: FileStamp,
    name: &str,
    meta: CompactMetaRef<'_>,
) -> bool {
    let Some(payload_len) = validated_full_frame_payload_len(name, meta) else {
        return false;
    };
    out.clear();
    append_full_frame_unchecked(out, payload_len, stamp, name, meta);
    true
}

#[cfg(test)]
fn encode_capped_frame(out: &mut Vec<u8>) {
    out.clear();
    append_capped_frame(out);
}

fn append_frame(directory: &Path, frame: &[u8], create: bool) {
    let _guard = directory_lock(directory)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let catalog_path = directory.join(CATALOG_NAME);
    let Ok(mut file) = OpenOptions::new()
        .create(create)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(&catalog_path)
    else {
        return;
    };
    let Ok(meta) = file.metadata() else {
        return;
    };
    if !sidecar_metadata_trusted(&meta, current_euid()) {
        return;
    }
    let prev_len = meta.len();
    let extra = if prev_len == 0 {
        FILE_HEADER_BYTES.saturating_add(frame.len()) as u64
    } else {
        frame.len() as u64
    };
    if prev_len.saturating_add(extra) > MAX_CATALOG_BYTES {
        return;
    }
    let write_result = if prev_len == 0 {
        let total = FILE_HEADER_BYTES + frame.len();
        if total <= STACK_FRAME_BYTES {
            let mut combined = [0u8; STACK_FRAME_BYTES];
            combined[..FILE_HEADER_BYTES].copy_from_slice(&file_header_bytes());
            combined[FILE_HEADER_BYTES..total].copy_from_slice(frame);
            file.write_all(&combined[..total])
        } else {
            let mut combined = Vec::with_capacity(total);
            combined.extend_from_slice(&file_header_bytes());
            combined.extend_from_slice(frame);
            file.write_all(&combined)
        }
    } else {
        file.write_all(frame)
    };
    if write_result.is_err() {
        // Roll back any torn partial frame so subsequent appends stay readable.
        let _ = file.set_len(prev_len);
    }
}

fn create_new_nofollow(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PrefixKey;
    use crate::shared::disk::{DiskThread, Job, PackedPayload};
    use crate::shared::record::{DirectoryLock, RankSizes, file_name, scan_with_stats};
    use crate::shared::wire::{
        PackedOffer, PackedUnit,
        packed_unit::{Kind, Representation},
    };
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    const IDENTITY: [u8; 32] = [0x44; 32];
    const FINGERPRINT: [u8; 16] = [0x55; 16];
    const BUCKET: [u8; 16] = [0x66; 16];
    const PAGE_TOKENS: u64 = 64;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "flare-catalog-test-{}-{}-{n}",
                std::process::id(),
                label
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn ranks() -> Vec<RankSizes> {
        vec![RankSizes {
            planes: vec![4096],
            row_bytes: 4096,
        }]
    }

    fn make_key(chain: u64, step: u64) -> PrefixKey {
        let mut digest = [0u8; 16];
        digest[..8].copy_from_slice(&chain.to_be_bytes());
        digest[8..16].copy_from_slice(&step.to_be_bytes());
        PrefixKey {
            consumed_tokens: (step + 1) * PAGE_TOKENS,
            digest,
        }
    }

    fn make_header(chain: u64, step: u64, packed: bool) -> Header {
        let ranks = ranks();
        let key = make_key(chain, step);
        let parent = (step > 0).then(|| make_key(chain, step - 1));
        let base = Header::from_sizes(
            PAGE_TOKENS,
            ranks.clone(),
            IDENTITY,
            FINGERPRINT,
            key,
            parent,
            BUCKET,
            1,
            1_750_000_000 + chain * 10 + step,
        )
        .unwrap();
        if !packed {
            return base;
        }
        let first_page = parent.map_or(0, |p| p.consumed_tokens / PAGE_TOKENS);
        let units = vec![
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: first_page,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x42; 32],
                original_length: ranks[0].page_record_bytes(),
                stored_length: 256,
                replicas: Vec::new(),
                stored_crc: 11,
                original_crc: 22,
                raw_xxh3: 0,
            },
            PackedUnit {
                kind: Kind::Row as i32,
                logical_index: 0,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x42; 32],
                original_length: ranks[0].row_record_bytes(),
                stored_length: 256,
                replicas: Vec::new(),
                stored_crc: 33,
                original_crc: 44,
                raw_xxh3: 0,
            },
        ];
        base.with_packed(PackedOffer { first_page, units }).unwrap()
    }

    fn write_ckpt(dir: &Path, header: &Header) -> (PathBuf, Vec<u8>) {
        let path = dir.join(file_name(&header.key));
        let meta = if header.packed.is_some() {
            header.packed_metadata().unwrap()
        } else {
            header.encode().unwrap().to_vec()
        };
        let mut bytes = vec![0u8; header.length_with_row() as usize];
        bytes[..meta.len()].copy_from_slice(&meta);
        fs::write(&path, &bytes).unwrap();
        (path, meta)
    }

    #[test]
    fn compact_meta_trims_v3_padding_and_roundtrips_v3_and_v4() {
        let v3 = make_header(1, 0, false);
        let v3_raw = v3.encode().unwrap();
        let v3_compact = CompactMeta::from_raw(&v3_raw).unwrap();
        assert!(
            v3_compact.fixed().len() < 300,
            "expected trimmed v3 fixed header < 300B, got {}",
            v3_compact.fixed().len()
        );
        assert!(v3_compact.dir().is_empty());
        assert_eq!(v3_compact.decode_header().unwrap(), v3);

        let v4 = make_header(2, 0, true);
        let v4_raw = v4.packed_metadata().unwrap();
        let v4_compact = CompactMeta::from_raw(&v4_raw).unwrap();
        assert!(v4_compact.fixed().len() < 300);
        assert_eq!(v4_compact.dir(), &v4_raw[HEADER_BYTES..]);
        assert_eq!(v4_compact.decode_header().unwrap(), v4);
    }

    #[test]
    fn cold_scan_builds_compact_0600_catalog_and_warm_rescan_hits_all() {
        let dir = TempDir::new("cold-warm");
        let ranks = ranks();
        let mut expected = Vec::new();
        for chain in 0..8 {
            for step in 0..3 {
                let h = make_header(chain, step, (chain + step) % 2 == 1);
                write_ckpt(&dir.0, &h);
                expected.push(h.key);
            }
        }
        let lock = DirectoryLock::acquire(&dir.0).unwrap();

        let (first, first_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(first.len(), expected.len());
        assert_eq!(first_stats.hits, 0);
        assert_eq!(first_stats.misses, expected.len());

        let catalog_meta = fs::symlink_metadata(dir.0.join(CATALOG_NAME)).unwrap();
        assert_eq!(catalog_meta.permissions().mode() & 0o777, 0o600);
        assert!(
            catalog_meta.len() < 16 * 1024,
            "expected compact catalog < 16 KiB for 24 records, got {}",
            catalog_meta.len()
        );

        let (second, second_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(second.len(), expected.len());
        assert_eq!(second_stats.hits, expected.len());
        assert_eq!(second_stats.misses, 0);
        assert_eq!(
            first.iter().map(|r| (r.header.key, r.row)).collect::<Vec<_>>(),
            second.iter().map(|r| (r.header.key, r.row)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn corrupt_cached_metadata_with_matching_stamp_self_heals_on_scan() {
        let dir = TempDir::new("self-heal-corrupt-meta");
        let ranks = ranks();
        let h0 = make_header(90, 0, false);
        let (p0, _) = write_ckpt(&dir.0, &h0);
        let stamp = FileStamp::from_metadata(&fs::symlink_metadata(&p0).unwrap());
        let name = p0.file_name().unwrap().to_str().unwrap();

        // Seed `.catalog` with a valid CRC frame whose `FileStamp` matches `p0`
        // exactly, but whose cached header bytes are invalid (`BADMAGIC`).
        let mut bogus_raw = vec![0u8; HEADER_BYTES];
        bogus_raw[..8].copy_from_slice(b"BADMAGIC");
        let bogus_meta = CompactMeta::from_raw(&bogus_raw).unwrap();
        rewrite(&dir.0, &[(stamp, name, bogus_meta.as_ref())]);

        // First scan must detect the invalid cached metadata, fall back to
        // reading `p0`, treat it as a changed miss, and rewrite `.catalog` with
        // the real header.
        let lock = DirectoryLock::acquire(&dir.0).unwrap();
        let (first, first_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(first_stats.hits, 0);
        assert_eq!(first_stats.misses, 1);

        // Second scan must now hit `.catalog` cleanly with zero misses.
        let (second, second_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(second.len(), 1);
        assert_eq!(second_stats.hits, 1);
        assert_eq!(second_stats.misses, 0);
    }

    #[test]
    fn external_mutations_and_credential_drift_force_miss_or_fail_closed() {
        let dir = TempDir::new("mutations");
        let ranks = ranks();
        let h0 = make_header(1, 0, false);
        let h1 = make_header(1, 1, false);
        let h2 = make_header(2, 0, true);
        let (p0, _) = write_ckpt(&dir.0, &h0);
        let (p1, _) = write_ckpt(&dir.0, &h1);
        let (p2, _) = write_ckpt(&dir.0, &h2);
        let lock = DirectoryLock::acquire(&dir.0).unwrap();

        let (_, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.misses, 3);

        // Verify owner-only DAC check rejects different UIDs (including 0604
        // supplementary-group edge cases) even with an identical FileStamp.
        let p0_stamp = FileStamp::from_metadata(&fs::symlink_metadata(&p0).unwrap());
        let mut restricted_stamp = p0_stamp;
        restricted_stamp.mode = 0o100604;
        assert!(stamp_is_readable(restricted_stamp, restricted_stamp.uid));
        assert!(!stamp_is_readable(
            restricted_stamp,
            restricted_stamp.uid.wrapping_add(1),
        ));

        // 1) Truncating h0 externally to page-only misses and recomputes `row = false`.
        let file = File::options().write(true).open(&p0).unwrap();
        file.set_len(h0.row_segment).unwrap();
        drop(file);
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 1);
        assert!(!scanned.iter().find(|r| r.header.key == h0.key).unwrap().row);

        // 2) Corrupting h1 externally causes a miss and invalidation/deletion.
        fs::write(&p1, b"corrupt-bytes").unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 1);
        assert!(!p1.exists());
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].header.key, h2.key);

        // 3) Unreadable chmod 0000 misses catalog and fails closed (non-root).
        if current_euid() != 0 {
            fs::set_permissions(&p2, fs::Permissions::from_mode(0o000)).unwrap();
            let err = scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks);
            fs::set_permissions(&p2, fs::Permissions::from_mode(0o600)).unwrap();
            assert!(err.is_err(), "unreadable 0000 file must fail scan closed");
            assert!(p2.exists(), "unreadable file must not be deleted");
        }
    }

    #[test]
    fn stat_update_rejects_stale_header_before_truncate() {
        let dir = TempDir::new("stat-stale");
        let ranks = ranks();
        let h0 = make_header(10, 0, false);
        let h1 = make_header(10, 1, false);
        let (p0, _) = write_ckpt(&dir.0, &h0);
        write_ckpt(&dir.0, &h1);
        let lock = DirectoryLock::acquire(&dir.0).unwrap();

        let (_, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.misses, 2);

        let mut corrupt = fs::read(&p0).unwrap();
        corrupt[0..8].copy_from_slice(b"BADMAGIC");
        // Ensure the in-place overwrite changes size/timestamp deterministically
        // regardless of coarse filesystem timer granularity.
        corrupt.push(0);
        fs::write(&p0, &corrupt).unwrap();
        let f = File::options().write(true).open(&p0).unwrap();
        let old_meta = f.metadata().unwrap();
        f.set_len(h0.row_segment).unwrap();
        let new_meta = f.metadata().unwrap();
        append_stat_update(&p0, &old_meta, &new_meta);
        drop(f);

        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
        assert!(scanned.is_empty());
        assert!(!p0.exists());
    }

    #[test]
    fn corrupt_tail_and_symlink_and_fifo_and_hardlink_sidecars_are_safe() {
        let dir = TempDir::new("corrupt-safe");
        let ranks = ranks();
        let h0 = make_header(3, 0, false);
        let h1 = make_header(4, 0, true);
        write_ckpt(&dir.0, &h0);
        write_ckpt(&dir.0, &h1);
        let lock = DirectoryLock::acquire(&dir.0).unwrap();

        scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        let catalog_path = dir.0.join(CATALOG_NAME);

        // 1) Truncate catalog mid-second-frame: valid prefix survives, tail repaired.
        let raw = fs::read(&catalog_path).unwrap();
        fs::write(&catalog_path, &raw[..raw.len() - 17]).unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 2);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);

        let (_, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 0);

        // 2) Symlink at `.catalog` is ignored and never overwritten.
        let outside = dir.0.join("outside.txt");
        fs::write(&outside, b"do-not-touch").unwrap();
        fs::remove_file(&catalog_path).unwrap();
        std::os::unix::fs::symlink(&outside, &catalog_path).unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 2);
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 2);
        assert_eq!(fs::read(&outside).unwrap(), b"do-not-touch");
        fs::remove_file(&catalog_path).unwrap();

        // 3) Hard-linked `.catalog` (`nlink == 2`) is never read or written.
        fs::hard_link(&outside, &catalog_path).unwrap();
        let (p0, meta0) = write_ckpt(&dir.0, &h0);
        let f0 = File::open(&p0).unwrap();
        append_published(&p0, &f0, &meta0);
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 2);
        assert_eq!(stats.hits, 0);
        assert_eq!(fs::read(&outside).unwrap(), b"do-not-touch");
        fs::remove_file(&catalog_path).unwrap();

        // 4) FIFO at `.catalog` never blocks `Catalog::load` or `append_published`.
        let c_path = std::ffi::CString::new(catalog_path.to_str().unwrap()).unwrap();
        // SAFETY: valid NUL-terminated path with 0600 mode.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        append_published(&p0, &f0, &meta0);
        let loaded = Catalog::load(&dir.0);
        assert!(loaded.entries.is_empty());
        fs::remove_file(&catalog_path).unwrap();

        // 5) Group- or world-writable `.catalog` is rejected on load and append.
        append_published(&p0, &f0, &meta0);
        fs::set_permissions(&catalog_path, fs::Permissions::from_mode(0o660)).unwrap();
        let before_len = fs::symlink_metadata(&catalog_path).unwrap().len();
        append_published(&p0, &f0, &meta0);
        assert_eq!(
            fs::symlink_metadata(&catalog_path).unwrap().len(),
            before_len,
            "append must refuse group-writable sidecar"
        );
        assert!(Catalog::load(&dir.0).entries.is_empty());
        fs::remove_file(&catalog_path).unwrap();
    }

    #[test]
    fn concurrent_first_publishes_write_one_valid_header_and_all_frames() {
        let dir = TempDir::new("concurrent-init");
        let ranks = ranks();
        let mut files = Vec::new();
        for chain in 0..24 {
            let h = make_header(chain, 0, chain % 2 == 1);
            let (path, meta) = write_ckpt(&dir.0, &h);
            files.push((path, meta));
        }

        let barrier = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for chunk in files.chunks(3) {
                let b = &barrier;
                scope.spawn(move || {
                    b.wait();
                    for (path, meta) in chunk {
                        let f = File::open(path).unwrap();
                        append_published(path, &f, meta);
                    }
                });
            }
        });

        let lock = DirectoryLock::acquire(&dir.0).unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), files.len());
        assert_eq!(stats.hits, files.len());
        assert_eq!(stats.misses, 0);
    }

    #[test]
    fn byte_cap_bounds_rewrite_and_avoids_infinite_rewrite_loop() {
        let dir = TempDir::new("byte-cap");
        let mut items = Vec::new();
        for chain in 0..20 {
            let h = make_header(chain, 0, false);
            let (path, meta) = write_ckpt(&dir.0, &h);
            let stamp = FileStamp::from_metadata(&fs::symlink_metadata(&path).unwrap());
            let name = path.file_name().unwrap().to_str().unwrap().to_owned();
            items.push((stamp, name, CompactMeta::from_raw(&meta).unwrap()));
        }
        let borrowed: Vec<(FileStamp, &str, CompactMetaRef<'_>)> = items
            .iter()
            .map(|(s, n, m)| (*s, n.as_str(), m.as_ref()))
            .collect();

        let limit = 2_000u64;
        rewrite_with_limit(&dir.0, &borrowed, limit);
        let len = fs::symlink_metadata(dir.0.join(CATALOG_NAME)).unwrap().len();
        assert!(len <= limit, "catalog size {len} exceeded cap {limit}");

        let loaded = Catalog::load_with_limit(&dir.0, limit);
        assert!(loaded.existed);
        assert!(!loaded.had_corruption);
        assert!(loaded.capped);
        assert!(!loaded.entries.is_empty());
        assert!(loaded.entries.len() < items.len());
        assert!(!loaded.needs_rewrite(
            items.len(),
            loaded.entries.len(),
            items.len() - loaded.entries.len()
        ));
        assert!(loaded.needs_rewrite(items.len(), 0, items.len()));
    }

    #[test]
    fn capped_catalog_rewrite_drops_stale_and_corrupt_entries_whose_meta_was_unbudgeted() {
        let dir = TempDir::new("capped-stale-drop");
        let ranks = ranks();
        let mut files = Vec::new();
        for chain in 0..8 {
            let h = make_header(100 + chain, 0, chain % 2 == 1);
            let (path, raw_meta) = write_ckpt(&dir.0, &h);
            let stamp = FileStamp::from_metadata(&fs::symlink_metadata(&path).unwrap());
            let name = path.file_name().unwrap().to_str().unwrap().to_owned();
            let compact = CompactMeta::from_raw(&raw_meta).unwrap();
            files.push((h, path, name, stamp, compact));
        }
        // Give records 2 and 3 step-1 children so they remain live parents after
        // in-place page-only truncation instead of being pruned as page-only leaves.
        for chain in 2..4 {
            let child = make_header(100 + chain, 1, false);
            write_ckpt(&dir.0, &child);
        }

        // Seed a `KIND_CAPPED` catalog covering records 0..8 (children omitted) where:
        // - 0, 1 have matching stamps but corrupt cached headers (`BADMAGIC`),
        // - 2, 3 have stale stamps because the `.ckpt` files are truncated in-place,
        // - 4..8 are valid matching entries.
        let mut bogus_raw = vec![0u8; HEADER_BYTES];
        bogus_raw[..8].copy_from_slice(b"BADMAGIC");
        let bogus_meta = CompactMeta::from_raw(&bogus_raw).unwrap();

        let catalog_path = dir.0.join(CATALOG_NAME);
        let mut cat_file = create_new_nofollow(&catalog_path).unwrap();
        write_file_header(&mut cat_file).unwrap();
        let mut frame = Vec::new();
        for (i, (_, _, name, stamp, compact)) in files.iter().enumerate() {
            let meta = if i < 2 { &bogus_meta } else { compact };
            assert!(encode_full_frame(&mut frame, *stamp, name, meta.as_ref()));
            cat_file.write_all(&frame).unwrap();
        }
        encode_capped_frame(&mut frame);
        cat_file.write_all(&frame).unwrap();
        drop(cat_file);

        // Truncate records 2 and 3 to page-only so their on-disk stamps differ
        // from the cached stamps in `.catalog`.
        for (h, path, _, _, _) in &files[2..4] {
            let f = File::options().write(true).open(path).unwrap();
            f.set_len(h.row_segment).unwrap();
        }

        // First scan: `catalog.is_capped()` is true, so `miss_meta_budget` is
        // `None` and every changed miss returns `meta = None`. Because 4 of 8
        // cached entries missed (>25%), `needs_rewrite` triggers. The rewrite
        // must drop the stale/corrupt entries 0..4 instead of copying them back
        // from `catalog.entries`.
        let lock = DirectoryLock::acquire(&dir.0).unwrap();
        let (first, first_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(first.len(), 10);
        assert_eq!(first_stats.hits, 4);
        assert_eq!(first_stats.misses, 6);
        for (i, (h, _, _, _, _)) in files.iter().enumerate() {
            let scanned = first.iter().find(|r| r.header.key == h.key).unwrap();
            assert_eq!(scanned.row, !(2..4).contains(&i));
        }

        let after_first = Catalog::load(&dir.0);
        assert!(after_first.existed);
        assert!(!after_first.had_corruption);
        assert_eq!(after_first.entries.len(), 4);
        for (h, _, name, _, _) in &files[0..4] {
            assert!(
                after_first.entry(h.key).is_none(),
                "stale or corrupt changed miss {name} must not be re-emitted into .catalog"
            );
        }
        for (h, _, _, _, _) in &files[4..8] {
            assert!(after_first.entry(h.key).is_some());
        }

        // Second scan heals the uncapped catalog with fresh metadata for the
        // remaining 6 records; third scan hits all 10 with zero misses.
        let (_, second_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(second_stats.hits, 4);
        assert_eq!(second_stats.misses, 6);

        let (third, third_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(third.len(), 10);
        assert_eq!(third_stats.hits, 10);
        assert_eq!(third_stats.misses, 0);
    }

    #[test]
    fn disk_thread_write_record_write_packed_and_truncate_populate_catalog() {
        let dir = TempDir::new("disk-thread-e2e");
        let ranks = ranks();
        let mut disk = DiskThread::start("catalog-e2e").unwrap();
        let wait_one = |disk: &DiskThread| {
            let mut replies = Vec::new();
            while replies.is_empty() {
                disk.poll(&mut replies);
                if replies.is_empty() {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            replies.pop().unwrap()
        };

        let h0 = make_header(50, 0, false);
        let h0_len = h0.length_with_row();
        let mut h0_buf = vec![0u8; h0_len as usize];
        h0_buf[..HEADER_BYTES].copy_from_slice(&h0.encode().unwrap());
        let p0 = dir.0.join(file_name(&h0.key));
        let tmp0 = dir.0.join(".tmp-h0.tmp");
        disk.submit(Job::write_record(
            crate::store::JobId(1),
            tmp0,
            0,
            &h0_buf,
            Some((p0.clone(), h0_len)),
        ))
        .unwrap();
        assert!(wait_one(&disk).result.is_ok());

        let h1 = make_header(50, 1, true);
        let p1 = dir.0.join(file_name(&h1.key));
        let tmp1 = dir.0.join(".tmp-h1.tmp");
        let meta1 = h1.packed_metadata().unwrap();
        let payload1 = vec![0xABu8; (h1.length_with_row() as usize) - meta1.len()];
        disk.submit(Job::WritePacked {
            id: crate::store::JobId(2),
            temporary: tmp1,
            path: p1.clone(),
            header: h1.clone(),
            metadata: meta1,
            payloads: PackedPayload::Owned(vec![payload1]),
            sync: false,
        })
        .unwrap();
        assert!(wait_one(&disk).result.is_ok());

        disk.submit(Job::Truncate {
            id: crate::store::JobId(3),
            path: p0.clone(),
            length: h0.row_segment,
        })
        .unwrap();
        assert!(wait_one(&disk).result.is_ok());
        disk.close().unwrap();

        let lock = DirectoryLock::acquire(&dir.0).unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 2);
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 0);
        assert!(!scanned[0].row);
        assert!(scanned[1].row);
    }

    #[test]
    fn catalog_tmp_leftover_does_not_fail_scan_and_gets_cleaned() {
        let dir = TempDir::new("catalog-tmp");
        let ranks = ranks();
        let h0 = make_header(70, 0, false);
        write_ckpt(&dir.0, &h0);
        let tmp = dir.0.join(CATALOG_TEMP_NAME);
        let mut f = File::create(&tmp).unwrap();
        f.write_all(b"partial").unwrap();
        drop(f);

        let lock = DirectoryLock::acquire(&dir.0).unwrap();
        let (scanned, _) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 1);
        assert!(!tmp.exists());
    }

    #[test]
    fn trimmed_fixed_len_matches_rposition_at_every_position() {
        let mut block = [0u8; HEADER_BYTES];
        assert_eq!(trimmed_fixed_len(&block), 0);
        // Check every possible last-nonzero position across 0..HEADER_BYTES,
        // including all 8-byte and 32-byte word boundaries.
        for pos in 0..HEADER_BYTES {
            block[pos] = ((pos % 255) + 1) as u8;
            let expected = block.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
            assert_eq!(trimmed_fixed_len(&block), expected, "mismatch at pos={pos}");
            block[pos] = 0;
        }
        // Check shorter slices (not multiples of 8/32).
        for slice_len in [0usize, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65] {
            let mut s = vec![0u8; slice_len];
            assert_eq!(trimmed_fixed_len(&s), 0);
            for pos in 0..slice_len {
                s[pos] = 0x5a;
                let expected = s.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
                assert_eq!(trimmed_fixed_len(&s), expected);
                s[pos] = 0;
            }
        }
    }

    #[test]
    fn parse_catalog_name_matches_from_utf8_and_parse_file_name_exhaustively() {
        let key = PrefixKey {
            consumed_tokens: 0x0123_4567_89ab_cdef,
            digest: [
                0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54,
                0x32, 0x10,
            ],
        };
        let valid = file_name(&key);
        assert_eq!(parse_catalog_name(valid.as_bytes()), Ok(Some(key)));

        // Uppercase hex must match `parse_file_name` (valid UTF-8, returns Ok(None)).
        let upper = valid.to_ascii_uppercase();
        assert_eq!(parse_file_name(&upper), None);
        assert_eq!(parse_catalog_name(upper.as_bytes()), Ok(None));

        // Mutating any single character to every possible byte value must match reference.
        let base = valid.as_bytes();
        for &pos in &[0usize, 1, 15, 16, 17, 48, 49, 53] {
            for b in 0u8..=255 {
                let mut mutated = base.to_vec();
                mutated[pos] = b;
                let expected = std::str::from_utf8(&mutated)
                    .map(parse_file_name)
                    .map_err(|_| ());
                assert_eq!(
                    parse_catalog_name(&mutated),
                    expected,
                    "mismatch at pos={pos} byte={b:#04x}"
                );
            }
        }

        // Non-.ckpt UTF-8 and invalid UTF-8 of arbitrary lengths.
        for sample in [
            b"".as_slice(),
            b"other.txt",
            b"0000000000000000-00000000000000000000000000000000.tmp",
            &[0xff, 0xfe, 0xfd],
        ] {
            let expected = std::str::from_utf8(sample)
                .map(parse_file_name)
                .map_err(|_| ());
            assert_eq!(parse_catalog_name(sample), expected);
        }
    }

    #[test]
    fn parse_buf_reader_matches_reference_across_buffer_sizes_and_truncations() {
        // Verbatim pre-optimization streaming reader oracle.
        let reference_parse = |bytes: &[u8], euid: u32, max_bytes: u64| -> Catalog {
            let mut reader = io::Cursor::new(bytes);
            let mut header = [0u8; FILE_HEADER_BYTES];
            if reader.read_exact(&mut header).is_err()
                || header[..8] != MAGIC
                || u32::from_le_bytes(header[8..12].try_into().unwrap()) != VERSION
            {
                return Catalog::empty(euid, true, true, 0, 0);
            }
            let mut catalog = Catalog::empty(euid, true, false, 64, 4096);
            let mut read_bytes = FILE_HEADER_BYTES as u64;
            let mut frame_head = [0u8; 8];
            let mut payload = Vec::new();
            loop {
                match read_frame_header(&mut reader, &mut frame_head) {
                    Ok(false) => break,
                    Ok(true) => {}
                    Err(()) => {
                        catalog.had_corruption = true;
                        break;
                    }
                }
                let payload_len =
                    u32::from_le_bytes(frame_head[0..4].try_into().unwrap()) as usize;
                let expected_crc = u32::from_le_bytes(frame_head[4..8].try_into().unwrap());
                let next_bytes = read_bytes
                    .saturating_add(8)
                    .saturating_add(payload_len as u64);
                if payload_len == 0 || payload_len > MAX_PAYLOAD_BYTES || next_bytes > max_bytes {
                    catalog.had_corruption = true;
                    break;
                }
                payload.resize(payload_len, 0);
                if reader.read_exact(&mut payload).is_err() {
                    catalog.had_corruption = true;
                    break;
                }
                read_bytes = next_bytes;
                if crc32fast::hash(&payload) != expected_crc {
                    catalog.had_corruption = true;
                    break;
                }
                catalog.total_frames += 1;
                if !catalog.apply_payload(&payload) {
                    catalog.had_corruption = true;
                    break;
                }
            }
            catalog
        };

        let assert_same_catalog = |actual: &Catalog, expected: &Catalog, label: &str| {
            assert_eq!(actual.existed, expected.existed, "{label}: existed");
            assert_eq!(
                actual.had_corruption, expected.had_corruption,
                "{label}: had_corruption"
            );
            assert_eq!(actual.capped, expected.capped, "{label}: capped");
            assert_eq!(
                actual.total_frames, expected.total_frames,
                "{label}: total_frames"
            );
            assert_eq!(
                actual.entries.len(),
                expected.entries.len(),
                "{label}: entries.len"
            );
            for (&k, exp_entry) in &expected.entries {
                let act_entry = actual
                    .entries
                    .get(&k)
                    .unwrap_or_else(|| panic!("{label}: missing key {k:?}"));
                assert_eq!(act_entry.stamp, exp_entry.stamp, "{label}: stamp");
                assert_eq!(
                    actual.meta_for(act_entry),
                    expected.meta_for(exp_entry),
                    "{label}: meta"
                );
            }
        };

        let euid = current_euid();
        let mut raw_stream = Vec::new();
        raw_stream.extend_from_slice(&file_header_bytes());
        let mut frame = Vec::new();
        for i in 0..18u64 {
            let h = make_header(i / 3, i % 3, i % 2 == 1);
            let meta = if h.packed.is_some() {
                h.packed_metadata().unwrap()
            } else {
                h.encode().unwrap().to_vec()
            };
            let compact = CompactMetaRef::from_raw(&meta).unwrap();
            let stamp = FileStamp {
                dev: 7,
                ino: 1000 + i,
                size: h.length_with_row(),
                mtime_sec: 1_750_000_000 + i as i64,
                mtime_nsec: 0,
                ctime_sec: 1_750_000_000 + i as i64,
                ctime_nsec: 0,
                mode: 0o100600,
                uid: euid,
                gid: 0,
            };
            let name = if i == 5 {
                "non-ckpt-ignored.txt".to_owned()
            } else {
                file_name(&h.key)
            };
            assert!(encode_full_frame(&mut frame, stamp, &name, compact));
            raw_stream.extend_from_slice(&frame);
        }
        encode_capped_frame(&mut frame);
        raw_stream.extend_from_slice(&frame);

        let mut test_streams: Vec<(String, Vec<u8>, u64)> = vec![
            ("valid-full".into(), raw_stream.clone(), MAX_CATALOG_BYTES),
            ("max-bytes-mid".into(), raw_stream.clone(), (raw_stream.len() / 2) as u64),
        ];
        // Truncations at every offset in the last 24 bytes (header + payload + cap boundaries).
        for drop_n in [1usize, 3, 5, 7, 8, 9, 12, 17, 24] {
            if drop_n < raw_stream.len() {
                test_streams.push((
                    format!("trunc-{drop_n}"),
                    raw_stream[..raw_stream.len() - drop_n].to_vec(),
                    MAX_CATALOG_BYTES,
                ));
            }
        }
        // Flipped CRC in middle of stream.
        let mut bad_crc = raw_stream.clone();
        bad_crc[raw_stream.len() / 2] ^= 0x01;
        test_streams.push(("bad-crc".into(), bad_crc, MAX_CATALOG_BYTES));

        // Zero-length payload frame appended to valid stream.
        let mut zero_payload = raw_stream.clone();
        zero_payload.extend_from_slice(&[0u8; 8]);
        test_streams.push(("zero-payload".into(), zero_payload, MAX_CATALOG_BYTES));

        // Invalid UTF-8 filename inside a validly-CRC'd frame.
        let mut bad_utf8 = raw_stream.clone();
        let h0 = make_header(99, 0, false);
        let raw0 = h0.encode().unwrap();
        let c0 = CompactMetaRef::from_raw(&raw0).unwrap();
        let bad_name: &[u8] = &[0xff, 0xfe, b'.', b'c', b'k', b'p', b't'];
        let payload_len = full_frame_payload_len(bad_name.len(), c0.fixed().len());
        let mut bad_frame = Vec::with_capacity(8 + payload_len);
        bad_frame.extend_from_slice(&(payload_len as u32).to_le_bytes());
        bad_frame.extend_from_slice(&[0u8; 4]);
        let p_start = bad_frame.len();
        bad_frame.push(KIND_FULL);
        bad_frame.extend_from_slice(&FileStamp {
            dev: 1,
            ino: 2,
            size: HEADER_BYTES as u64,
            mtime_sec: 0,
            mtime_nsec: 0,
            ctime_sec: 0,
            ctime_nsec: 0,
            mode: 0o100600,
            uid: euid,
            gid: 0,
        }.to_bytes());
        bad_frame.extend_from_slice(&(bad_name.len() as u16).to_le_bytes());
        bad_frame.extend_from_slice(bad_name);
        bad_frame.extend_from_slice(&(c0.fixed().len() as u16).to_le_bytes());
        bad_frame.extend_from_slice(&0u32.to_le_bytes());
        bad_frame.extend_from_slice(c0.fixed());
        let crc = crc32fast::hash(&bad_frame[p_start..]);
        bad_frame[4..8].copy_from_slice(&crc.to_le_bytes());
        bad_utf8.extend_from_slice(&bad_frame);
        test_streams.push(("bad-utf8-name".into(), bad_utf8, MAX_CATALOG_BYTES));

        for (label, stream, limit) in &test_streams {
            let expected = reference_parse(stream, euid, *limit);
            for &buf_cap in &[1usize, 3, 7, 8, 9, 17, 64, 512, 4096, 65536] {
                let reader = BufReader::with_capacity(buf_cap, io::Cursor::new(stream.as_slice()));
                let actual = Catalog::parse_buf_reader(reader, euid, *limit, 64, 4096);
                assert_same_catalog(&actual, &expected, &format!("{label}/cap={buf_cap}"));
            }
        }
    }

    #[test]
    fn append_published_stack_and_heap_paths_match_encoded_bytes() {
        let dir = TempDir::new("append-stack-heap");
        let h_small = make_header(1, 0, false);
        let (p_small, meta_small) = write_ckpt(&dir.0, &h_small);
        let f_small = File::open(&p_small).unwrap();
        let stamp_small = FileStamp::from_metadata(&f_small.metadata().unwrap());

        // First publish creates `.catalog` via the stack header+frame path (<= 1024 B).
        append_published(&p_small, &f_small, &meta_small);

        // Second publish exercises the > 1024 B heap fallback via a large 40-page v4 directory.
        let ranks = ranks();
        let big_pages = 40u64;
        let big_key = PrefixKey {
            consumed_tokens: big_pages * PAGE_TOKENS,
            digest: [0x22; 16],
        };
        let h_big_base = Header::from_sizes(
            PAGE_TOKENS,
            ranks.clone(),
            IDENTITY,
            FINGERPRINT,
            big_key,
            None,
            BUCKET,
            big_pages as u32,
            1_750_000_200,
        )
        .unwrap();
        let mut units: Vec<PackedUnit> = (0..big_pages)
            .map(|idx| PackedUnit {
                kind: Kind::Page as i32,
                logical_index: idx,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x42; 32],
                original_length: ranks[0].page_record_bytes(),
                stored_length: 256,
                replicas: Vec::new(),
                stored_crc: idx as u32 + 1,
                original_crc: idx as u32 + 101,
                raw_xxh3: 0,
            })
            .collect();
        units.push(PackedUnit {
            kind: Kind::Row as i32,
            logical_index: 0,
            stored_rank: 0,
            representation: Representation::Packet as i32,
            profile: vec![0x42; 32],
            original_length: ranks[0].row_record_bytes(),
            stored_length: 256,
            replicas: Vec::new(),
            stored_crc: 999,
            original_crc: 1999,
            raw_xxh3: 0,
        });
        let h_big = h_big_base
            .with_packed(PackedOffer {
                first_page: 0,
                units,
            })
            .unwrap();
        let (p_big, meta_big) = write_ckpt(&dir.0, &h_big);
        assert!(
            CompactMetaRef::from_raw(&meta_big).unwrap().dir().len() > STACK_FRAME_BYTES,
            "expected large v4 directory exceeding STACK_FRAME_BYTES"
        );
        let f_big = File::open(&p_big).unwrap();
        let stamp_big = FileStamp::from_metadata(&f_big.metadata().unwrap());
        append_published(&p_big, &f_big, &meta_big);

        // Compare on-disk `.catalog` byte-for-byte against `encode_full_frame`.
        let mut expected = Vec::new();
        expected.extend_from_slice(&file_header_bytes());
        let mut frame = Vec::new();
        assert!(encode_full_frame(
            &mut frame,
            stamp_small,
            p_small.file_name().unwrap().to_str().unwrap(),
            CompactMetaRef::from_raw(&meta_small).unwrap()
        ));
        expected.extend_from_slice(&frame);
        assert!(encode_full_frame(
            &mut frame,
            stamp_big,
            p_big.file_name().unwrap().to_str().unwrap(),
            CompactMetaRef::from_raw(&meta_big).unwrap()
        ));
        expected.extend_from_slice(&frame);
        let actual_bytes = fs::read(dir.0.join(CATALOG_NAME)).unwrap();
        assert_eq!(actual_bytes, expected);

        let loaded = Catalog::load(&dir.0);
        assert!(!loaded.had_corruption);
        assert_eq!(loaded.entries.len(), 2);
        assert_eq!(
            loaded
                .lookup(h_small.key, stamp_small)
                .unwrap()
                .decode_header_into(&mut Vec::new())
                .unwrap(),
            h_small
        );
        assert_eq!(
            loaded
                .lookup(h_big.key, stamp_big)
                .unwrap()
                .decode_header_into(&mut Vec::new())
                .unwrap(),
            h_big
        );
    }

    #[test]
    fn prefix_key_hasher_distinguishes_keys_and_folds_state() {
        let bh = PrefixKeyBuildHasher;
        let hash_of = |k: PrefixKey| {
            let mut h = bh.build_hasher();
            k.hash(&mut h);
            h.finish()
        };
        let mut seen = std::collections::HashSet::with_capacity(1024);
        for chain in 0..128u64 {
            for step in 0..8u64 {
                assert!(seen.insert(hash_of(make_key(chain, step))));
            }
        }
        // Single-bit perturbations in consumed_tokens and every digest byte change the hash.
        let base = make_key(7, 3);
        let base_h = hash_of(base);
        let mut k_tok = base;
        k_tok.consumed_tokens ^= 1;
        assert_ne!(hash_of(k_tok), base_h);
        for byte_idx in 0..16 {
            let mut k_dig = base;
            k_dig.digest[byte_idx] ^= 1;
            assert_ne!(hash_of(k_dig), base_h);
        }
    }

    #[test]
    #[ignore = "microbenchmark: run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_catalog_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        let dir = TempDir::new("bench-catalog");
        let n_records = 16_384usize;
        let euid = current_euid();

        // Build realistic v3 + v4 headers and raw metadata buffers outside timed regions.
        let mut raw_v3 = Vec::with_capacity(64);
        let mut raw_v4 = Vec::with_capacity(64);
        let mut records = Vec::with_capacity(n_records);
        for i in 0..n_records {
            let chain = (i / 8) as u64;
            let step = (i % 8) as u64;
            let packed = i % 3 == 0;
            let h = make_header(chain, step, packed);
            let name = file_name(&h.key);
            let stamp = FileStamp {
                dev: 42,
                ino: 100_000 + i as u64,
                size: h.length_with_row(),
                mtime_sec: 1_750_000_000 + (i as i64),
                mtime_nsec: 123_456_789,
                ctime_sec: 1_750_000_000 + (i as i64),
                ctime_nsec: 123_456_789,
                mode: 0o100600,
                uid: euid,
                gid: 0,
            };
            let raw = if packed {
                h.packed_metadata().unwrap()
            } else {
                h.encode().unwrap().to_vec()
            };
            if raw_v3.len() < 64 && !packed {
                raw_v3.push(raw.clone());
            } else if raw_v4.len() < 64 && packed {
                raw_v4.push(raw.clone());
            }
            let compact = CompactMeta::from_raw(&raw).unwrap();
            records.push((h.key, stamp, name, compact));
        }

        // 1. CompactMeta::from_raw on 163,840 realistic v3/v4 raw headers.
        let t0 = Instant::now();
        let mut trim_acc = 0usize;
        for iter in 0..163_840usize {
            let buf = if iter % 3 == 0 {
                &raw_v4[iter % raw_v4.len()]
            } else {
                &raw_v3[iter % raw_v3.len()]
            };
            let cm = CompactMeta::from_raw(black_box(buf)).unwrap();
            trim_acc = trim_acc.wrapping_add(cm.fixed().len() + cm.dir().len());
        }
        let from_raw_ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box(trim_acc);

        // 2. rewrite() writing a 16,384-record catalog (15 iterations).
        let borrowed: Vec<(FileStamp, &str, CompactMetaRef<'_>)> = records
            .iter()
            .map(|(_, s, n, m)| (*s, n.as_str(), m.as_ref()))
            .collect();
        let t1 = Instant::now();
        for _ in 0..15 {
            rewrite(&dir.0, black_box(&borrowed));
        }
        let rewrite_ms = t1.elapsed().as_secs_f64() * 1e3;

        // 3. Catalog::load reading the 16,384-record catalog from disk (30 iterations).
        // Warm once so page cache is hot for both BASE and OPT.
        let warm = Catalog::load(&dir.0);
        assert_eq!(warm.entries.len(), n_records);
        drop(warm);
        let t2 = Instant::now();
        let mut load_acc = 0usize;
        for _ in 0..30 {
            let cat = Catalog::load(black_box(&dir.0));
            load_acc = load_acc.wrapping_add(cat.entries.len());
        }
        let load_ms = t2.elapsed().as_secs_f64() * 1e3;
        black_box(load_acc);

        // 4. Catalog::lookup hot hits + ~12.5% misses (60 passes over 16,384 records).
        let cat = Catalog::load(&dir.0);
        let miss_key = make_key(999_999, 7);
        let t3 = Instant::now();
        let mut lookup_acc = 0usize;
        for _ in 0..60 {
            for (i, &(key, stamp, _, _)) in records.iter().enumerate() {
                let q = if i & 7 == 7 { miss_key } else { key };
                if let Some(m) = cat.lookup(black_box(q), black_box(stamp)) {
                    lookup_acc = lookup_acc.wrapping_add(m.fixed().len() + m.dir().len());
                }
            }
        }
        let lookup_ms = t3.elapsed().as_secs_f64() * 1e3;
        black_box(lookup_acc);

        // 5. append_published (10,000 v3/v4 appends into a fresh directory).
        let app_dir = TempDir::new("bench-catalog-append");
        let sample_ckpt = app_dir.0.join(&records[0].2);
        fs::write(&sample_ckpt, &raw_v3[0]).unwrap();
        let sample_file = File::open(&sample_ckpt).unwrap();
        let t4 = Instant::now();
        for i in 0..10_000usize {
            let buf = if i % 3 == 0 {
                &raw_v4[i % raw_v4.len()]
            } else {
                &raw_v3[i % raw_v3.len()]
            };
            append_published(black_box(&sample_ckpt), black_box(&sample_file), black_box(buf));
        }
        let append_ms = t4.elapsed().as_secs_f64() * 1e3;

        println!(
            "BENCH_CATALOG records={} from_raw_ms={:.2} rewrite_ms={:.2} load_ms={:.2} lookup_ms={:.2} append_ms={:.2}",
            n_records, from_raw_ms, rewrite_ms, load_ms, lookup_ms, append_ms
        );
    }
}
