/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Record files: one checkpoint per file, self-describing, aligned for direct I/O.
//!
//! A record lives at `<directory>/<consumed>-<digest>.ckpt`, with the consumed
//! count as 16 lowercase hexadecimal digits and the digest as 32. Its segments
//! are, in order and each starting at a [`BLOCK_BYTES`] boundary:
//!
//! 1. a header of [`HEADER_BYTES`], laid out as described below;
//! 2. a checksum segment of one 64-bit xxh3 per tail page, padded to a block;
//! 3. the page segment, page-major: page `i`, then rank `r`, then that rank's
//!    planes in geometry order, every plane padded to a block;
//! 4. the row segment, rank-major, every row padded to a block.
//!
//! The header occupies the first block. Every field is little-endian and the
//! fields are packed in this order with these widths:
//!
//! | offset | bytes | field |
//! |---|---|---|
//! | 0 | 8 | magic `FLARECKP` |
//! | 8 | 4 | format version, `u32` |
//! | 12 | 4 | flags, `u32`. Bits 8–9 encode the capture role. |
//! | 16 | 32 | model identity |
//! | 48 | 16 | layout fingerprint |
//! | 64 | 8 | key consumed count, `u64` |
//! | 72 | 16 | key digest |
//! | 88 | 1 | parent presence, `0` or `1` |
//! | 89 | 8 | parent consumed count, `u64`, zero when absent |
//! | 97 | 16 | parent digest, zero when absent |
//! | 113 | 16 | bucket digest |
//! | 129 | 8 | page token count, `u64` |
//! | 137 | 4 | tail page count, `u32` |
//! | 141 | 8 | page segment offset, `u64` |
//! | 149 | 8 | row segment offset, `u64` |
//! | 157 | 8 | row checksum, `u64` |
//! | 165 | 8 | creation time, seconds since the Unix epoch, `u64` |
//! | 173 | 4 | rank count, `u32` |
//! | 177 | variable | rank entries |
//!
//! Each rank entry is a plane count as `u32`, that many plane unit sizes, and
//! the row unit size as `u64`. Versions 1 and 2 encode plane sizes as `u64`;
//! version 3 uses `u32` so large tensor-parallel geometries fit the same block.
//! Unit sizes are the unpadded sizes the GPU geometry declares; padding is derived.
//! Version 2 uses flag bit 31 for replicated pages and bit 30 for a replicated row.
//! Version 3 permits both replicated and ordinary records. The bytes after
//! the last rank entry are zero. A geometry whose entries do not fit in the block is
//! rejected. The segment offsets are derived: the page segment starts after
//! the checksum segment and the row segment after `tail_pages` page records.
//!
//! The row exists when the file length covers the row segment; compaction
//! truncates the file at the row segment offset and changes nothing else. Writes
//! go to a temporary name in the same directory and rename into place.
//! Per-page checksums let a restore that reads only a suffix of the pages verify
//! what it read.

#[cfg(unix)]
use std::os::{fd::AsRawFd as _, unix::fs::OpenOptionsExt as _};

use std::{
    collections::HashMap,
    fs, io,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use crate::{Error, PrefixKey, Result};

use crate::geometry::{BLOCK_BYTES, CacheGeometry, Layout, RankLayout, invalid};

use super::{
    packed,
    wire::{PackedOffer, RankPlanes},
};
use prost::Message;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

pub const MAGIC: [u8; 8] = *b"FLARECKP";
/// Header version byte for raw records (packed codec records use `packed::REVISION = 4`).
pub const VERSION: u32 = 3;
const LEGACY_VERSION: u32 = 1;
const LEGACY_REPLICATED_VERSION: u32 = 2;
const REPLICATED: u32 = 1 << 31;
const REPLICATED_ROW: u32 = 1 << 30;
pub const HEADER_BYTES: usize = BLOCK_BYTES as usize;
pub const EXTENSION: &str = "ckpt";
const SUFFIX: &str = ".ckpt";

/// Bytes of the fixed header fields that precede the rank entries.
const FIXED_FIELD_BYTES: usize = 177;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RankSizes {
    pub planes: Vec<u64>,
    pub row_bytes: u64,
}

impl RankSizes {
    pub fn page_record_bytes(&self) -> u64 {
        self.planes.iter().map(|size| padded(*size)).sum()
    }

    pub fn row_record_bytes(&self) -> u64 {
        padded(self.row_bytes)
    }

    fn encoded_bytes(&self, version: u32) -> usize {
        let plane_bytes = if version == VERSION { 4 } else { 8 };
        4 + plane_bytes * self.planes.len() + 8
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Replication {
    pub pages: bool,
    pub row: bool,
}

#[derive(Clone, Debug)]
pub struct Header {
    /// Encoding version retained across legacy read/rewrite cycles; not semantic identity.
    version: u32,
    pub packed: Option<Arc<packed::Layout>>,
    pub identity: [u8; 32],
    pub fingerprint: [u8; 16],
    pub flags: u32,
    pub key: PrefixKey,
    pub parent: Option<PrefixKey>,
    pub bucket: [u8; 16],
    pub page_tokens: u64,
    pub tail_pages: u32,
    pub ranks: Vec<RankSizes>,
    pub page_segment: u64,
    pub row_segment: u64,
    pub row_checksum: u64,
    /// Seconds since the Unix epoch.
    pub created: u64,
}

impl PartialEq for Header {
    fn eq(&self, other: &Self) -> bool {
        self.packed == other.packed
            && self.identity == other.identity
            && self.fingerprint == other.fingerprint
            && self.flags == other.flags
            && self.key == other.key
            && self.parent == other.parent
            && self.bucket == other.bucket
            && self.page_tokens == other.page_tokens
            && self.tail_pages == other.tail_pages
            && self.ranks == other.ranks
            && self.page_segment == other.page_segment
            && self.row_segment == other.row_segment
            && self.row_checksum == other.row_checksum
            && self.created == other.created
    }
}

impl Eq for Header {}

impl std::hash::Hash for Header {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // Exhaustive destructure so adding a field to Header forces keeping
        // Hash in lockstep with PartialEq above; `version` is omitted because
        // PartialEq ignores encoding version.
        let Self {
            version: _,
            packed,
            identity,
            fingerprint,
            flags,
            key,
            parent,
            bucket,
            page_tokens,
            tail_pages,
            ranks,
            page_segment,
            row_segment,
            row_checksum,
            created,
        } = self;
        packed.hash(state);
        identity.hash(state);
        fingerprint.hash(state);
        flags.hash(state);
        key.hash(state);
        parent.hash(state);
        bucket.hash(state);
        page_tokens.hash(state);
        tail_pages.hash(state);
        ranks.hash(state);
        page_segment.hash(state);
        row_segment.hash(state);
        row_checksum.hash(state);
        created.hash(state);
    }
}

impl crate::CaptureRole {
    pub fn merge(self, other: Self) -> Self {
        self.max(other)
    }
}

impl Header {
    pub fn capture_role(&self) -> crate::CaptureRole {
        crate::CaptureRole::try_from(((self.flags >> 8) & 3) as i32).unwrap()
    }

    pub fn with_capture_role(mut self, role: crate::CaptureRole) -> Self {
        self.flags = (self.flags & !(3 << 8)) | ((role as u32) << 8);
        self
    }

    /// A header for a record under `layout`, with segment offsets derived from
    /// the tail page count and checksums left zero until the writer fills them.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        geometry: &[CacheGeometry],
        identity: [u8; 32],
        fingerprint: [u8; 16],
        key: PrefixKey,
        parent: Option<PrefixKey>,
        bucket: [u8; 16],
        tail_pages: u32,
        created: SystemTime,
    ) -> Result<Self> {
        let layout = Layout::new(geometry)?;
        let ranks = rank_sizes(geometry);
        Self::from_sizes(
            layout.page_tokens,
            ranks,
            identity,
            fingerprint,
            key,
            parent,
            bucket,
            tail_pages,
            created
                .duration_since(UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_secs()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_sizes(
        page_tokens: u64,
        ranks: Vec<RankSizes>,
        identity: [u8; 32],
        fingerprint: [u8; 16],
        key: PrefixKey,
        parent: Option<PrefixKey>,
        bucket: [u8; 16],
        tail_pages: u32,
        created: u64,
    ) -> Result<Self> {
        let mut header = Self {
            packed: None,
            version: Self::version_for_sizes(&ranks),
            identity,
            fingerprint,
            flags: 0,
            key,
            parent,
            bucket,
            page_tokens,
            tail_pages,
            ranks,
            page_segment: 0,
            row_segment: 0,
            row_checksum: 0,
            created,
        };
        let derived = header.derive()?;
        header.page_segment = derived.page_segment;
        header.row_segment = derived.row_segment;
        header.validate_fields(header.version)?;
        Ok(header)
    }

    pub fn encode(&self) -> Result<[u8; HEADER_BYTES]> {
        let version = if self.packed.is_some() {
            packed::REVISION
        } else if self.version == VERSION {
            VERSION
        } else if self.replicated() {
            LEGACY_REPLICATED_VERSION
        } else {
            LEGACY_VERSION
        };
        self.encode_version(version)
    }

    fn build_directory(&self, layout: &packed::Layout) -> packed::Directory {
        packed::Directory {
            ranks: self
                .ranks
                .iter()
                .map(|r| RankPlanes {
                    plane_bytes: r.planes.clone(),
                    row_bytes: r.row_bytes,
                })
                .collect(),
            offer: Some(layout.offer().clone()),
        }
    }

    fn directory_bytes(&self, layout: &packed::Layout) -> Vec<u8> {
        self.build_directory(layout).encode_to_vec()
    }

    pub fn with_packed(mut self, offer: PackedOffer) -> Result<Self> {
        if self.page_tokens == 0 {
            return Err(invalid("zero page tokens"));
        }
        let first = self
            .parent
            .map_or(0, |p| p.consumed_tokens / self.page_tokens);
        let layout = packed::Layout::new(offer, &self.ranks, first, self.tail_pages)?;
        let size = self.build_directory(&layout).encoded_len();
        if size > packed::MAX_DIRECTORY {
            return Err(invalid("oversized v4 directory"));
        }
        self.page_segment = HEADER_BYTES as u64 + size as u64;
        self.row_segment = self
            .page_segment
            .checked_add(layout.page_offset(layout.page_count()))
            .ok_or_else(|| invalid("v4 page offset overflow"))?;
        self.row_segment
            .checked_add(layout.row_bytes())
            .filter(|n| *n <= isize::MAX as u64)
            .ok_or_else(|| invalid("v4 row offset overflow"))?;
        // v4 authenticates and names replicas per unit.
        self.row_checksum = 0;
        self.flags &= !(REPLICATED | REPLICATED_ROW);
        self.version = packed::REVISION;
        self.packed = Some(Arc::new(layout));
        self.validate()?;
        Ok(self)
    }

    pub fn packed_metadata(&self) -> Result<Vec<u8>> {
        let layout = self
            .packed
            .as_ref()
            .ok_or_else(|| invalid("expected v4 header"))?;
        let directory = self.directory_bytes(layout);
        let header = self.encode_version_with_directory(packed::REVISION, Some(&directory))?;
        let mut bytes = Vec::with_capacity(HEADER_BYTES + directory.len());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&directory);
        Ok(bytes)
    }

    /// Return `Some(Ok(len))` for a v4 header with a valid directory length,
    /// `Some(Err(()))` for a v4 header whose directory length is zero or
    /// exceeds `packed::MAX_DIRECTORY`, and `None` for non-v4 headers.
    fn v4_directory_len(header: &[u8]) -> Option<std::result::Result<usize, ()>> {
        if header.len() >= 185
            && header[..8] == MAGIC
            && header[8..12] == packed::REVISION.to_le_bytes()
        {
            let size = u32::from_le_bytes(header[181..185].try_into().unwrap()) as usize;
            if size == 0 || size > packed::MAX_DIRECTORY {
                Some(Err(()))
            } else {
                Some(Ok(size))
            }
        } else {
            None
        }
    }

    /// Extract the exact metadata prefix (`HEADER_BYTES` for v3, or
    /// `HEADER_BYTES + dir_len` for v4) from an in-memory record buffer.
    #[cfg(unix)]
    pub(crate) fn metadata_slice(bytes: &[u8]) -> Option<&[u8]> {
        if bytes.len() < HEADER_BYTES {
            return None;
        }
        match Self::v4_directory_len(bytes) {
            Some(Ok(size)) => bytes.get(..HEADER_BYTES.checked_add(size)?),
            Some(Err(())) => None,
            None => Some(&bytes[..HEADER_BYTES]),
        }
    }

    /// Read only metadata into `bytes`, reusing its buffer capacity across scans.
    /// A corrupt length never allocates more than the directory bound.
    pub fn read_metadata_into(mut file: impl io::Read, bytes: &mut Vec<u8>) -> io::Result<()> {
        bytes.resize(HEADER_BYTES, 0);
        file.read_exact(bytes)?;
        if let Some(size) = Self::v4_directory_len(bytes) {
            let size = size.map_err(|()| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid v4 directory length")
            })?;
            bytes.resize(HEADER_BYTES + size, 0);
            file.read_exact(&mut bytes[HEADER_BYTES..])?;
        }
        Ok(())
    }

    /// Read only metadata. A corrupt length never allocates more than the directory bound.
    pub fn read_metadata(file: impl io::Read) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(HEADER_BYTES);
        Self::read_metadata_into(file, &mut bytes)?;
        Ok(bytes)
    }

    fn version_for_sizes(ranks: &[RankSizes]) -> u32 {
        if ranks
            .iter()
            .any(|rank| rank.planes.iter().any(|size| *size > u64::from(u32::MAX)))
        {
            LEGACY_VERSION
        } else {
            VERSION
        }
    }

    /// Equal header fields yield equal bytes regardless of the source file version.
    pub(crate) fn canonical_encoding(&self) -> Result<[u8; HEADER_BYTES]> {
        if self.packed.is_some() {
            return self.encode();
        }
        let version = Self::version_for_sizes(&self.ranks);
        self.encode_version(if version == LEGACY_VERSION && self.replicated() {
            LEGACY_REPLICATED_VERSION
        } else {
            version
        })
    }

    fn encode_version(&self, version: u32) -> Result<[u8; HEADER_BYTES]> {
        self.encode_version_with_directory(version, None)
    }

    fn encode_version_with_directory(
        &self,
        version: u32,
        preencoded_directory: Option<&[u8]>,
    ) -> Result<[u8; HEADER_BYTES]> {
        debug_assert!(
            self.packed.is_some() || preencoded_directory.is_none(),
            "preencoded_directory must only be supplied for packed (v4) headers"
        );
        self.validate_version(version)?;
        let mut bytes = [0u8; HEADER_BYTES];
        let mut cursor = Cursor::new(&mut bytes);
        cursor.put(&MAGIC);
        cursor.put(&version.to_le_bytes());
        cursor.put(&self.flags.to_le_bytes());
        cursor.put(&self.identity);
        cursor.put(&self.fingerprint);
        cursor.put(&self.key.consumed_tokens.to_le_bytes());
        cursor.put(&self.key.digest);
        cursor.put(&[self.parent.is_some() as u8]);
        let parent = self.parent.unwrap_or(PrefixKey {
            consumed_tokens: 0,
            digest: [0; 16],
        });
        cursor.put(&parent.consumed_tokens.to_le_bytes());
        cursor.put(&parent.digest);
        cursor.put(&self.bucket);
        cursor.put(&self.page_tokens.to_le_bytes());
        cursor.put(&self.tail_pages.to_le_bytes());
        cursor.put(&self.page_segment.to_le_bytes());
        cursor.put(&self.row_segment.to_le_bytes());
        cursor.put(&self.row_checksum.to_le_bytes());
        cursor.put(&self.created.to_le_bytes());
        if let Some(layout) = &self.packed {
            let owned_dir;
            let directory = match preencoded_directory {
                Some(dir) => dir,
                None => {
                    owned_dir = self.directory_bytes(layout);
                    owned_dir.as_slice()
                }
            };
            cursor.put(&(HEADER_BYTES as u64).to_le_bytes());
            cursor.put(&(directory.len() as u32).to_le_bytes());
            cursor.put(&packed::crc32(directory).to_le_bytes());
            cursor.put(&self.length_with_row().to_le_bytes());
            return Ok(bytes);
        }
        cursor.put(&(self.ranks.len() as u32).to_le_bytes());
        for rank in &self.ranks {
            cursor.put(&(rank.planes.len() as u32).to_le_bytes());
            for size in &rank.planes {
                if version == VERSION {
                    cursor.put(&(*size as u32).to_le_bytes());
                } else {
                    cursor.put(&size.to_le_bytes());
                }
            }
            cursor.put(&rank.row_bytes.to_le_bytes());
        }
        Ok(bytes)
    }

    #[cfg(test)]
    fn encode_legacy_for_test(&self, version: u32) -> Result<[u8; HEADER_BYTES]> {
        assert_ne!(version, VERSION);
        self.encode_version(version)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER_BYTES {
            return Err(invalid(format!(
                "record header block is {} bytes; a header occupies {HEADER_BYTES}",
                bytes.len()
            )));
        }
        let mut cursor = Reader::new(&bytes[..HEADER_BYTES]);
        if cursor.array::<8>("magic")? != MAGIC {
            return Err(invalid("record header magic is not FLARECKP"));
        }
        let version = cursor.u32("version")?;
        if ![
            LEGACY_VERSION,
            LEGACY_REPLICATED_VERSION,
            VERSION,
            packed::REVISION,
        ]
        .contains(&version)
        {
            return Err(invalid(format!(
                "record header version {version} is unsupported; expected versions 1 through 4"
            )));
        }
        let flags = cursor.u32("flags")?;
        let identity = cursor.array::<32>("identity")?;
        let fingerprint = cursor.array::<16>("fingerprint")?;
        let key = PrefixKey {
            consumed_tokens: cursor.u64("key consumed count")?,
            digest: cursor.array::<16>("key digest")?,
        };
        let parent_present = cursor.array::<1>("parent presence")?[0];
        let parent_key = PrefixKey {
            consumed_tokens: cursor.u64("parent consumed count")?,
            digest: cursor.array::<16>("parent digest")?,
        };
        let parent = match parent_present {
            0 => None,
            1 => Some(parent_key),
            other => {
                return Err(invalid(format!(
                    "record header parent presence flag is {other}; it must be 0 or 1"
                )));
            }
        };
        let bucket = cursor.array::<16>("bucket digest")?;
        let page_tokens = cursor.u64("page token count")?;
        let tail_pages = cursor.u32("tail page count")?;
        let page_segment = cursor.u64("page segment offset")?;
        let row_segment = cursor.u64("row segment offset")?;
        let row_checksum = cursor.u64("row checksum")?;
        let created = cursor.u64("creation time")?;
        if version == packed::REVISION {
            if cursor.u64("directory offset")? != HEADER_BYTES as u64 {
                return Err(invalid("v4 directory offset"));
            }
            let length = cursor.u32("directory length")? as usize;
            let crc = cursor.u32("directory CRC")?;
            let full = cursor.u64("stored length")?;
            let directory = bytes
                .get(HEADER_BYTES..HEADER_BYTES + length.min(packed::MAX_DIRECTORY))
                .filter(|d| d.len() == length && packed::crc32(d) == crc)
                .ok_or_else(|| invalid("bad v4 directory"))?;
            let value = packed::Directory::decode(directory)
                .map_err(|_| invalid("bad v4 directory encoding"))?;
            let ranks = value
                .ranks
                .into_iter()
                .map(|r| RankSizes {
                    planes: r.plane_bytes,
                    row_bytes: r.row_bytes,
                })
                .collect();
            let header = Self {
                version,
                packed: None,
                identity,
                fingerprint,
                flags,
                key,
                parent,
                bucket,
                page_tokens,
                tail_pages,
                ranks,
                page_segment,
                row_segment,
                row_checksum,
                created,
            };
            if page_tokens == 0 {
                return Err(invalid("zero page tokens"));
            }
            if header.ranks.is_empty() {
                return Err(invalid("record header rank count is zero"));
            }
            if header.replicated() {
                return Err(invalid("v4 record header cannot set replication flags"));
            }
            header.derive()?;
            let header =
                header.with_packed(value.offer.ok_or_else(|| invalid("missing v4 units"))?)?;
            if header.page_segment != page_segment
                || header.row_segment != row_segment
                || header.length_with_row() != full
                || row_checksum != 0
            {
                return Err(invalid("v4 physical offsets disagree with directory"));
            }
            return Ok(header);
        }
        let rank_count = cursor.u32("rank count")?;
        let plane_bytes = if version == VERSION { 4usize } else { 8usize };
        let min_rank_bytes = 4 + plane_bytes + 8;
        let max_var_bytes = HEADER_BYTES.saturating_sub(FIXED_FIELD_BYTES);
        let max_ranks = cursor.remaining().min(max_var_bytes) / min_rank_bytes;
        let mut ranks = Vec::with_capacity((rank_count as usize).min(max_ranks));
        for rank in 0..rank_count {
            let plane_count = cursor.u32("plane count")?;
            let max_planes =
                cursor.remaining().min(max_var_bytes).saturating_sub(8) / plane_bytes;
            let mut planes = Vec::with_capacity((plane_count as usize).min(max_planes));
            for _ in 0..plane_count {
                planes.push(if version == VERSION {
                    u64::from(cursor.u32("plane size")?)
                } else {
                    cursor.u64("plane size")?
                });
            }
            let row_bytes = cursor.u64("row size")?;
            if planes.is_empty() {
                return Err(invalid(format!(
                    "record header rank {rank} declares no page planes"
                )));
            }
            ranks.push(RankSizes { planes, row_bytes });
        }
        let header = Self {
            packed: None,
            version,
            identity,
            fingerprint,
            flags,
            key,
            parent,
            bucket,
            page_tokens,
            tail_pages,
            ranks,
            page_segment,
            row_segment,
            row_checksum,
            created,
        };
        if (version == LEGACY_VERSION && header.replicated())
            || (version == LEGACY_REPLICATED_VERSION && !header.replicated())
        {
            return Err(invalid("record version disagrees with replication flags"));
        }
        header.validate_version(version)?;
        Ok(header)
    }

    pub fn replicated(&self) -> bool {
        self.replication() != Replication::default()
    }

    pub fn replication(&self) -> Replication {
        Replication {
            pages: self.flags & REPLICATED != 0,
            row: self.flags & REPLICATED_ROW != 0,
        }
    }

    pub fn set_replication(&mut self, replication: Replication) -> Result<()> {
        if self.packed.is_some() {
            return Err(invalid(
                "replicas of a v4 record are fixed by its directory",
            ));
        }
        self.flags = (self.flags & !(REPLICATED | REPLICATED_ROW))
            | (u32::from(replication.pages) * REPLICATED)
            | (u32::from(replication.row) * REPLICATED_ROW);
        if self.version != VERSION {
            self.version = if self.replicated() {
                LEGACY_REPLICATED_VERSION
            } else {
                LEGACY_VERSION
            };
        }
        let derived = self.derive()?;
        self.page_segment = derived.page_segment;
        self.row_segment = derived.row_segment;
        Ok(())
    }

    pub fn stored_page_bytes(&self) -> u64 {
        if self.replication().pages {
            self.ranks[0].page_record_bytes()
        } else {
            self.page_record_bytes()
        }
    }

    pub fn stored_row_bytes(&self) -> u64 {
        if let Some(layout) = &self.packed {
            return layout.row_bytes();
        }
        if self.replication().row {
            self.ranks[0].row_record_bytes()
        } else {
            self.row_record_bytes()
        }
    }

    /// Every field agrees with the layout rules: nonzero sizes, a key that
    /// extends its parent by exactly the tail pages, derived segment offsets,
    /// and rank entries that fit in the header block. The derived sizes are
    /// computed with overflow checks here, so the unchecked size accessors are
    /// safe on any header `new` or `decode` returned.
    fn validate(&self) -> Result<()> {
        self.validate_version(self.version)
    }

    fn validate_fields(&self, version: u32) -> Result<()> {
        if self.ranks.is_empty() {
            return Err(invalid("record header rank count is zero"));
        }
        let replication = self.replication();
        if (replication.pages || replication.row)
            && self.ranks.iter().any(|r| {
                (replication.pages && r.planes != self.ranks[0].planes)
                    || (replication.row && r.row_bytes != self.ranks[0].row_bytes)
            })
        {
            return Err(invalid("record replication disagrees with rank sizes"));
        }
        if version == VERSION
            && self
                .ranks
                .iter()
                .any(|rank| rank.planes.iter().any(|size| *size > u32::MAX as u64))
        {
            return Err(invalid(
                "record header plane size does not fit the version 3 u32 encoding",
            ));
        }
        let entry_bytes: usize = self.ranks.iter().map(|rank| rank.encoded_bytes(version)).sum();
        if version != packed::REVISION && FIXED_FIELD_BYTES + entry_bytes > HEADER_BYTES {
            return Err(invalid(format!(
                "record header for {} ranks and {} planes needs {} bytes, more than the \
                 {HEADER_BYTES}-byte header block",
                self.ranks.len(),
                self.ranks
                    .iter()
                    .map(|rank| rank.planes.len())
                    .sum::<usize>(),
                FIXED_FIELD_BYTES + entry_bytes
            )));
        }
        for (index, rank) in self.ranks.iter().enumerate() {
            if rank.planes.is_empty() {
                return Err(invalid(format!(
                    "record header rank {index} declares no page planes"
                )));
            }
            if rank.planes.contains(&0) {
                return Err(invalid(format!(
                    "record header rank {index} declares a zero-byte plane"
                )));
            }
            if rank.row_bytes == 0 {
                return Err(invalid(format!(
                    "record header rank {index} declares a zero-byte row"
                )));
            }
        }
        if self.page_tokens == 0 {
            return Err(invalid("record header page token count is zero"));
        }
        if self.key.consumed_tokens == 0 {
            return Err(invalid("record header key consumed count is zero"));
        }
        let parent_tokens = match self.parent {
            Some(parent) if parent.consumed_tokens >= self.key.consumed_tokens => {
                return Err(invalid(format!(
                    "record header parent consumed count {} is not below the key consumed count {}",
                    parent.consumed_tokens, self.key.consumed_tokens
                )));
            }
            Some(parent) => parent.consumed_tokens,
            None => 0,
        };
        let expected_tail =
            self.key.consumed_tokens / self.page_tokens - parent_tokens / self.page_tokens;
        if expected_tail != self.tail_pages as u64 {
            return Err(invalid(format!(
                "record header tail page count {} disagrees with the {expected_tail} complete \
                 pages between the parent and the key",
                self.tail_pages
            )));
        }
        Ok(())
    }

    fn validate_version(&self, version: u32) -> Result<()> {
        self.validate_fields(version)?;
        let derived = self.derive()?;
        if self.packed.is_some() {
            return Ok(());
        }
        if self.page_segment != derived.page_segment {
            return Err(invalid(format!(
                "record header page segment offset {} is not the derived offset {}",
                self.page_segment, derived.page_segment
            )));
        }
        if self.row_segment != derived.row_segment {
            return Err(invalid(format!(
                "record header row segment offset {} is not the derived offset {}",
                self.row_segment, derived.row_segment
            )));
        }
        Ok(())
    }

    /// Segment offsets derived from the rank entries and tail page count with
    /// overflow checks; the error names the field whose size overflows. The
    /// file length with the row is checked as well, so `length_with_row`
    /// cannot overflow on a validated header.
    fn derive(&self) -> Result<Derived> {
        let mut total_page_record_bytes = 0u64;
        let mut total_row_record_bytes = 0u64;
        let mut rank0_page_record_bytes = 0u64;
        let mut rank0_row_record_bytes = 0u64;
        for (index, rank) in self.ranks.iter().enumerate() {
            let mut rank_page_bytes = 0u64;
            for size in &rank.planes {
                let padded = checked_padded(*size).ok_or_else(|| {
                    invalid(format!(
                        "record header rank {index} plane size {size} overflows the page record"
                    ))
                })?;
                total_page_record_bytes =
                    total_page_record_bytes.checked_add(padded).ok_or_else(|| {
                        invalid(format!(
                            "record header rank {index} plane size {size} overflows the page record"
                        ))
                    })?;
                rank_page_bytes += padded;
            }
            let padded_row = checked_padded(rank.row_bytes).ok_or_else(|| {
                invalid(format!(
                    "record header rank {index} row size {} overflows the row record",
                    rank.row_bytes
                ))
            })?;
            total_row_record_bytes =
                total_row_record_bytes
                    .checked_add(padded_row)
                    .ok_or_else(|| {
                        invalid(format!(
                            "record header rank {index} row size {} overflows the row record",
                            rank.row_bytes
                        ))
                    })?;
            if index == 0 {
                rank0_page_record_bytes = rank_page_bytes;
                rank0_row_record_bytes = padded_row;
            }
        }
        let replication = self.replication();
        let page_record_bytes = if replication.pages {
            rank0_page_record_bytes
        } else {
            total_page_record_bytes
        };
        let row_record_bytes = if let Some(layout) = &self.packed {
            layout.row_bytes()
        } else if replication.row {
            rank0_row_record_bytes
        } else {
            total_row_record_bytes
        };
        let page_segment = self.checksum_segment() + self.checksum_bytes();
        let row_segment = (self.tail_pages as u64)
            .checked_mul(page_record_bytes)
            .and_then(|pages| page_segment.checked_add(pages))
            .ok_or_else(|| {
                invalid(format!(
                    "record header tail page count {} of {page_record_bytes}-byte page records \
                     overflows the row segment offset",
                    self.tail_pages
                ))
            })?;
        if row_segment.checked_add(row_record_bytes).is_none() {
            return Err(invalid(format!(
                "record header row record size {row_record_bytes} overflows the file length"
            )));
        }
        Ok(Derived {
            page_segment,
            row_segment,
        })
    }

    /// Offset of the per-page checksum segment.
    pub fn checksum_segment(&self) -> u64 {
        HEADER_BYTES as u64
    }

    /// Bytes of the checksum segment, padded to a block.
    pub fn checksum_bytes(&self) -> u64 {
        (self.tail_pages as u64 * 8).div_ceil(BLOCK_BYTES) * BLOCK_BYTES
    }

    /// Bytes of one page record across ranks under this header's sizes. This
    /// and the other size accessors rely on the overflow checks of `new` and
    /// `decode`; a header whose public fields were changed afterwards must be
    /// re-validated through `encode` or `layout` before they are used.
    pub fn page_record_bytes(&self) -> u64 {
        self.ranks.iter().map(RankSizes::page_record_bytes).sum()
    }

    pub fn row_record_bytes(&self) -> u64 {
        self.ranks.iter().map(RankSizes::row_record_bytes).sum()
    }

    /// File length with or without the state row.
    pub fn length(&self, row: bool) -> u64 {
        self.row_segment + if row { self.stored_row_bytes() } else { 0 }
    }

    pub fn length_with_row(&self) -> u64 {
        self.row_segment + self.stored_row_bytes()
    }

    pub fn row_present(&self, file_length: u64) -> bool {
        self.packed.as_ref().is_none_or(|p| p.row_bytes() != 0)
            && file_length >= self.length_with_row()
    }

    /// The header's sizes equal the live geometry's.
    pub fn matches(&self, geometry: &[CacheGeometry]) -> bool {
        self.ranks.len() == geometry.len()
            && self.ranks.iter().zip(geometry).all(|(sizes, rank)| {
                rank.page_tokens == self.page_tokens
                    && rank.row.unit_bytes == sizes.row_bytes
                    && rank.planes.len() == sizes.planes.len()
                    && rank
                        .planes
                        .iter()
                        .zip(&sizes.planes)
                        .all(|(plane, size)| plane.unit_bytes == *size)
            })
    }

    /// The cross-rank layout the header describes.
    pub fn layout(&self) -> Result<Layout> {
        self.validate()?;
        let mut ranks = Vec::with_capacity(self.ranks.len());
        let (mut page_record_bytes, mut row_record_bytes) = (0u64, 0u64);
        for rank in &self.ranks {
            let mut plane_offsets = Vec::with_capacity(rank.planes.len());
            let mut offset = 0;
            for size in &rank.planes {
                plane_offsets.push(offset);
                offset += padded(*size);
            }
            ranks.push(RankLayout {
                page_offset: page_record_bytes,
                plane_offsets,
                plane_bytes: rank.planes.clone(),
                row_bytes: rank.row_bytes,
                row_offset: row_record_bytes,
            });
            page_record_bytes += offset;
            row_record_bytes += rank.row_record_bytes();
        }
        Ok(Layout {
            page_tokens: self.page_tokens,
            ranks,
            page_record_bytes,
            row_record_bytes,
        })
    }
}

/// Segment offsets a header's sizes imply, computed without overflow.
struct Derived {
    page_segment: u64,
    row_segment: u64,
}

fn padded(bytes: u64) -> u64 {
    crate::geometry::padded_bytes(bytes).expect("padded block length overflow")
}

fn checked_padded(bytes: u64) -> Option<u64> {
    crate::geometry::padded_bytes(bytes)
}

struct Cursor<'a> {
    bytes: &'a mut [u8],
    position: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a mut [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    // The header is validated to fit before encoding, so the block never overruns.
    fn put(&mut self, field: &[u8]) {
        self.bytes[self.position..self.position + field.len()].copy_from_slice(field);
        self.position += field.len();
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.bytes.len() - self.position
    }

    #[inline]
    fn take(&mut self, count: usize, field: &str) -> Result<&'a [u8]> {
        let end = self.position + count;
        if end > self.bytes.len() {
            return Err(invalid(format!(
                "record header {field} extends past the header block"
            )));
        }
        let taken = &self.bytes[self.position..end];
        self.position = end;
        Ok(taken)
    }

    #[inline]
    fn array<const N: usize>(&mut self, field: &str) -> Result<[u8; N]> {
        let mut array = [0u8; N];
        array.copy_from_slice(self.take(N, field)?);
        Ok(array)
    }

    #[inline]
    fn u32(&mut self, field: &str) -> Result<u32> {
        self.array::<4>(field).map(u32::from_le_bytes)
    }

    #[inline]
    fn u64(&mut self, field: &str) -> Result<u64> {
        self.array::<8>(field).map(u64::from_le_bytes)
    }
}

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn push_hex(out: &mut Vec<u8>, bytes: &[u8]) {
    for &byte in bytes {
        out.push(HEX_LOWER[(byte >> 4) as usize]);
        out.push(HEX_LOWER[(byte & 0x0f) as usize]);
    }
}

pub fn hex(bytes: &[u8]) -> String {
    let mut out = Vec::with_capacity(bytes.len() * 2);
    push_hex(&mut out, bytes);
    String::from_utf8(out).expect("hex LUT produces valid ASCII")
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

fn hex_bytes<const N: usize>(text: &str) -> Option<[u8; N]> {
    let bytes = text.as_bytes();
    if bytes.len() != N * 2 {
        return None;
    }
    let mut out = [0u8; N];
    for (slot, pair) in out.iter_mut().zip(bytes.chunks_exact(2)) {
        *slot = (hex_nibble(pair[0])? << 4) | hex_nibble(pair[1])?;
    }
    Some(out)
}

/// `<identity prefix>-<fingerprint>`: 16 hexadecimal digits of the model
/// identity and 32 of the layout fingerprint.
pub fn directory_name(identity: &[u8; 32], fingerprint: &[u8; 16]) -> String {
    let mut out = Vec::with_capacity(16 + 1 + 32);
    push_hex(&mut out, &identity[..8]);
    out.push(b'-');
    push_hex(&mut out, fingerprint);
    String::from_utf8(out).expect("hex LUT and '-' produce valid ASCII")
}

pub fn file_name(key: &PrefixKey) -> String {
    file_name_with_suffix(key, SUFFIX)
}

pub fn file_name_with_suffix(key: &PrefixKey, suffix: &str) -> String {
    let mut out = Vec::with_capacity(16 + 1 + 32 + suffix.len());
    push_hex(&mut out, &key.consumed_tokens.to_be_bytes());
    out.push(b'-');
    push_hex(&mut out, &key.digest);
    out.extend_from_slice(suffix.as_bytes());
    String::from_utf8(out).expect("hex prefix and UTF-8 suffix produce valid UTF-8")
}

pub fn temporary_name(key: &PrefixKey) -> String {
    let mut out = Vec::with_capacity(1 + 16 + 1 + 32 + SUFFIX.len() + 4);
    out.push(b'.');
    push_hex(&mut out, &key.consumed_tokens.to_be_bytes());
    out.push(b'-');
    push_hex(&mut out, &key.digest);
    out.extend_from_slice(SUFFIX.as_bytes());
    out.extend_from_slice(b".tmp");
    String::from_utf8(out).expect("temporary record name is valid ASCII")
}

pub fn parse_file_name(name: &str) -> Option<PrefixKey> {
    parse_file_name_with_suffix(name, SUFFIX)
}

pub fn parse_file_name_with_suffix(name: &str, expected_suffix: &str) -> Option<PrefixKey> {
    if name.len() != 49 + expected_suffix.len() || !name.is_ascii() {
        return None;
    }
    let (consumed, rest) = name.split_at(16);
    let rest = rest.strip_prefix('-')?;
    let (digest, suffix) = rest.split_at(32);
    if suffix != expected_suffix {
        return None;
    }
    let consumed = u64::from_be_bytes(hex_bytes::<8>(consumed)?);
    let digest = hex_bytes::<16>(digest)?;
    Some(PrefixKey {
        consumed_tokens: consumed,
        digest,
    })
}

/// The record sizes carried by a runtime geometry.
pub fn rank_sizes(geometry: &[CacheGeometry]) -> Vec<RankSizes> {
    geometry
        .iter()
        .map(|rank| RankSizes {
            planes: rank.planes.iter().map(|plane| plane.unit_bytes).collect(),
            row_bytes: rank.row.unit_bytes,
        })
        .collect()
}

/// A record found by the startup scan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scanned {
    pub header: Header,
    pub path: PathBuf,
    pub row: bool,
    pub bytes: u64,
    pub modified: SystemTime,
}

/// Exclusive ownership of a disk prefix cache, held through pending I/O.
#[derive(Clone, Debug)]
pub struct DirectoryLock {
    path: PathBuf,
    _file: std::sync::Arc<fs::File>,
}

impl DirectoryLock {
    pub fn acquire(path: &Path) -> Result<Self> {
        fs::create_dir_all(path).map_err(|error| {
            io_failure(format!("create record directory {}", path.display()), error)
        })?;
        #[cfg(unix)]
        let file = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
            .open(path)
            .map_err(|error| {
                io_failure(format!("open record directory {}", path.display()), error)
            })?;
        #[cfg(unix)]
        loop {
            // SAFETY: The directory descriptor remains open for the guard's lifetime.
            if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
                break;
            }
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            let message = if error.kind() == io::ErrorKind::WouldBlock {
                format!(
                    "host prefix cache directory {} is already in use; stop its Flare process or choose a different --prefix-cache-disk directory",
                    path.display()
                )
            } else {
                format!("lock record directory {}", path.display())
            };
            return Err(io_failure(message, error));
        }
        #[cfg(windows)]
        let file = {
            use std::os::windows::fs::OpenOptionsExt;
            fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .share_mode(0)
                .open(path.join(".lock"))
                .map_err(|e| {
                    let action = if e.raw_os_error()
                        == Some(windows_sys::Win32::Foundation::ERROR_SHARING_VIOLATION as i32)
                    {
                        format!(
                            "host prefix cache directory {} is already in use",
                            path.display()
                        )
                    } else {
                        format!("lock prefix cache directory {}", path.display())
                    };
                    io_failure(action, e)
                })?
        };
        Ok(Self {
            path: path.to_owned(),
            _file: std::sync::Arc::new(file),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

const PARALLEL_SCAN_THRESHOLD: usize = 64;
const PARALLEL_SCAN_CHUNK: usize = 8;
const MAX_SCAN_WORKERS: usize = 16;

/// Map `f` over `items` in bounded parallel chunks when large enough to amortize
/// thread spawn overhead, preserving the input order with zero `unsafe`, and
/// invoking `on_chunk_done(chunk_len)` after each completed chunk so callers
/// can drive a monotonic progress indicator without per-item synchronization.
pub(crate) fn par_map_with_progress<
    T: Sync,
    R: Send,
    P: Fn(usize) + Sync,
    F: Fn(&T) -> R + Sync,
>(
    items: &[T],
    on_chunk_done: P,
    f: F,
) -> Vec<R> {
    par_map_with_scratch(items, on_chunk_done, || (), |(), item| f(item))
}

/// Like [`par_map_with_progress`], initializing one reusable scratch state per
/// worker thread via `init` so per-item work can reuse heap allocations.
fn par_map_with_scratch<
    T: Sync,
    R: Send,
    S,
    P: Fn(usize) + Sync,
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, &T) -> R + Sync,
>(
    items: &[T],
    on_chunk_done: P,
    init: Init,
    f: F,
) -> Vec<R> {
    let chunk_count = items.len().div_ceil(PARALLEL_SCAN_CHUNK);
    let workers = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(MAX_SCAN_WORKERS)
        .min(chunk_count);
    if items.len() < PARALLEL_SCAN_THRESHOLD || workers <= 1 {
        let mut scratch = init();
        let mut out = Vec::with_capacity(items.len());
        for chunk in items.chunks(PARALLEL_SCAN_CHUNK) {
            out.extend(chunk.iter().map(|item| f(&mut scratch, item)));
            on_chunk_done(chunk.len());
        }
        return out;
    }
    let next = AtomicUsize::new(0);
    let worker = || {
        let mut scratch = init();
        let mut chunks = Vec::new();
        loop {
            let start = next.fetch_add(PARALLEL_SCAN_CHUNK, Ordering::Relaxed);
            if start >= items.len() {
                break;
            }
            let end = (start + PARALLEL_SCAN_CHUNK).min(items.len());
            let mapped = items[start..end]
                .iter()
                .map(|item| f(&mut scratch, item))
                .collect::<Vec<_>>();
            on_chunk_done(end - start);
            chunks.push((start, mapped));
        }
        chunks
    };
    let mut chunks = Vec::with_capacity(chunk_count);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (1..workers)
            .filter_map(|_| {
                std::thread::Builder::new()
                    .name("flare-scan".into())
                    .spawn_scoped(scope, worker)
                    .ok()
            })
            .collect();
        chunks.extend(worker());
        for handle in handles {
            chunks.extend(
                handle
                    .join()
                    .unwrap_or_else(|payload| std::panic::resume_unwind(payload)),
            );
        }
    });
    chunks.sort_unstable_by_key(|(start, _)| *start);
    let mut ordered = Vec::with_capacity(items.len());
    for (_, chunk) in chunks {
        ordered.extend(chunk);
    }
    ordered
}

/// Reports discovered candidate totals and per-chunk progress during startup
/// directory scans (`record::scan_with_progress` and `InputStore` recovery).
pub trait ScanObserver: Send + Sync {
    fn start(&self, label: &str, total: usize);
    fn advance(&self, label: &str, delta: usize);
}

/// Read every record header in `directory`, delete temporary files, files
/// whose header or name is invalid or belongs to another identity, fingerprint,
/// or layout, and records whose parent is missing together with their
/// descendants. Returns the survivors ordered by consumed count ascending, so
/// parents precede children.
///
/// The caller retains exclusive ownership through all subsequent I/O. Entries
/// are inspected without following symbolic links; symbolic links, subdirectories, and files whose
/// names are neither `.*.tmp` nor `*.ckpt` are left alone. A `.ckpt` file
/// shorter than its page segment cannot supply its pages and is deleted; a
/// file covering the page segment but not the row segment is a page-only
/// record. A file that vanishes while the scan runs is treated as absent.
/// Only a file whose contents fail a check is deleted: a `.ckpt` file the
/// scan cannot open or read for another reason, such as a permission or
/// device error, fails the scan with an error naming it before deleting
/// temporary or invalid files.
pub fn scan(
    directory: &DirectoryLock,
    identity: &[u8; 32],
    fingerprint: &[u8; 16],
    page_tokens: u64,
    ranks: &[RankSizes],
) -> Result<Vec<Scanned>> {
    scan_with_progress(directory, identity, fingerprint, page_tokens, ranks, None)
}

/// Like [`scan`], reporting the discovered candidate count and per-chunk
/// progress to `observer` when provided.
pub fn scan_with_progress(
    directory: &DirectoryLock,
    identity: &[u8; 32],
    fingerprint: &[u8; 16],
    page_tokens: u64,
    ranks: &[RankSizes],
    observer: Option<&dyn ScanObserver>,
) -> Result<Vec<Scanned>> {
    let (records, _) = scan_inner(
        directory,
        identity,
        fingerprint,
        page_tokens,
        ranks,
        observer,
    )?;
    Ok(records)
}

#[cfg(all(test, unix))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScanCatalogStats {
    pub(crate) hits: usize,
    pub(crate) misses: usize,
}

#[cfg(all(test, unix))]
pub(crate) fn scan_with_stats(
    directory: &DirectoryLock,
    identity: &[u8; 32],
    fingerprint: &[u8; 16],
    page_tokens: u64,
    ranks: &[RankSizes],
) -> Result<(Vec<Scanned>, ScanCatalogStats)> {
    scan_inner(directory, identity, fingerprint, page_tokens, ranks, None)
}

#[cfg(not(all(test, unix)))]
#[derive(Default)]
struct ScanCatalogStats;

fn scan_inner(
    directory: &DirectoryLock,
    identity: &[u8; 32],
    fingerprint: &[u8; 16],
    page_tokens: u64,
    ranks: &[RankSizes],
    observer: Option<&dyn ScanObserver>,
) -> Result<(Vec<Scanned>, ScanCatalogStats)> {
    const LABEL: &str = "scanning disk records";
    #[cfg(unix)]
    use super::catalog::{self, Catalog, CompactMeta, CompactMetaRef, FileStamp};
    #[cfg(unix)]
    use std::sync::atomic::AtomicU64;

    let directory = directory.path();
    #[cfg(unix)]
    let catalog = Catalog::load(directory);
    #[cfg(unix)]
    let miss_meta_bytes = AtomicU64::new(0);
    #[cfg(unix)]
    let miss_meta_budget = (!catalog.is_capped()).then_some(&miss_meta_bytes);
    let entries = fs::read_dir(directory).map_err(|error| {
        io_failure(
            format!("list record directory {}", directory.display()),
            error,
        )
    })?;
    let mut candidates: Vec<(u64, PathBuf)> = Vec::new();
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(io_failure(
                    format!("list record directory {}", directory.display()),
                    error,
                ));
            }
        };
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        #[cfg(unix)]
        if name == catalog::CATALOG_TEMP_NAME {
            continue;
        }
        if !name.ends_with(SUFFIX) && !(name.starts_with('.') && name.ends_with(".tmp")) {
            continue;
        }
        #[cfg(unix)]
        let ino = {
            use std::os::unix::fs::DirEntryExt;
            entry.ino()
        };
        #[cfg(not(unix))]
        let ino = 0u64;
        candidates.push((ino, entry.path()));
    }
    // Sweep entries in inode order so `symlink_metadata` reads dense inode
    // tables sequentially on spinning platters and misses sweep monotonically.
    #[cfg(unix)]
    candidates.sort_unstable_by_key(|(ino, _)| *ino);

    if let Some(observer) = observer
        && !candidates.is_empty()
    {
        observer.start(LABEL, candidates.len());
    }
    let outcomes = par_map_with_scratch(
        &candidates,
        |delta| {
            if let Some(observer) = observer {
                observer.advance(LABEL, delta);
            }
        },
        || Vec::<u8>::with_capacity(HEADER_BYTES),
        |scratch, (_, path)| {
            let metadata = match fs::symlink_metadata(path) {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    return Inspection::Absent;
                }
                Err(error) => {
                    return Inspection::Unreadable(io_failure(
                        format!("inspect record file {}", path.display()),
                        error,
                    ));
                }
            };
            if !metadata.is_file() {
                return Inspection::Absent;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                return Inspection::Absent;
            };
            if !name.ends_with(SUFFIX) {
                return Inspection::TempFile;
            }
            let parsed_key = parse_file_name(name);
            #[cfg(unix)]
            {
                let file_stamp = FileStamp::from_metadata(&metadata);
                if let Some(key) = parsed_key
                    && let Some(meta) = catalog.lookup(key, file_stamp)
                    && let Ok(header) = meta.decode_header_into(scratch)
                    && let Some(scanned) = validate_decoded_header(
                        path,
                        parsed_key,
                        &metadata,
                        header,
                        identity,
                        fingerprint,
                        page_tokens,
                        ranks,
                    )
                {
                    return Inspection::Hit(scanned);
                }
            }
            inspect_with_meta(
                path,
                name,
                parsed_key,
                scratch,
                #[cfg(not(unix))]
                &metadata,
                identity,
                fingerprint,
                page_tokens,
                ranks,
                #[cfg(unix)]
                miss_meta_budget,
            )
        },
    );

    let mut records = Vec::with_capacity(candidates.len());
    let mut removals = Vec::new();
    #[cfg(unix)]
    let mut miss_entries: HashMap<PrefixKey, Option<(FileStamp, CompactMeta)>> = HashMap::new();
    #[cfg(unix)]
    let mut hits = 0usize;
    #[cfg(all(test, unix))]
    let mut misses = 0usize;
    #[cfg(unix)]
    let mut changed_misses = 0usize;
    for ((_, path), outcome) in candidates.into_iter().zip(outcomes) {
        match outcome {
            #[cfg(unix)]
            Inspection::Hit(scanned) => {
                hits += 1;
                records.push(scanned);
            }
            Inspection::Miss {
                scanned,
                #[cfg(unix)]
                stamp,
                #[cfg(unix)]
                meta,
            } => {
                #[cfg(all(test, unix))]
                {
                    misses += 1;
                }
                #[cfg(unix)]
                {
                    // Only treat an authoritative open as unchanged when the
                    // catalog entry matched `stamp` and fell through solely due
                    // to the owner-only DAC check. Any readable entry that
                    // missed (corrupt or mismatched cached metadata) must
                    // trigger self-healing and never copy stale entries back if
                    // its replacement metadata was dropped by the byte budget.
                    if !catalog.is_dac_only_unchanged(scanned.header.key, stamp) {
                        changed_misses += 1;
                        miss_entries.insert(scanned.header.key, meta.map(|meta| (stamp, meta)));
                    }
                }
                records.push(scanned);
            }
            Inspection::TempFile => removals.push(path),
            Inspection::InvalidCkpt => {
                #[cfg(all(test, unix))]
                {
                    misses += 1;
                }
                #[cfg(unix)]
                {
                    changed_misses += 1;
                }
                removals.push(path);
            }
            Inspection::Unreadable(error) => return Err(error),
            Inspection::Absent => {}
        }
    }
    for path in removals {
        remove(&path)?;
    }
    let records = remove_orphans(records)?;
    #[cfg(unix)]
    {
        catalog::cleanup_temp(directory);
        if catalog.needs_rewrite(records.len(), hits, changed_misses) {
            let items: Vec<(FileStamp, &str, CompactMetaRef<'_>)> = records
                .iter()
                .filter_map(|record| {
                    let name = record.path.file_name()?.to_str()?;
                    match miss_entries.get(&record.header.key) {
                        Some(Some((stamp, meta))) => Some((*stamp, name, meta.as_ref())),
                        Some(None) => None,
                        None => catalog
                            .entry(record.header.key)
                            .map(|(stamp, meta)| (stamp, name, meta)),
                    }
                })
                .collect();
            catalog::rewrite(directory, &items);
        }
    }
    #[cfg(all(test, unix))]
    let stats = ScanCatalogStats { hits, misses };
    #[cfg(not(all(test, unix)))]
    let stats = ScanCatalogStats;
    Ok((records, stats))
}

pub(crate) fn remove_orphans(records: Vec<Scanned>) -> Result<Vec<Scanned>> {
    remove_orphans_with(records, remove)
}

fn remove_orphans_with<F>(mut records: Vec<Scanned>, mut remove_path: F) -> Result<Vec<Scanned>>
where
    F: FnMut(&Path) -> Result<()>,
{
    const NO_PARENT: u32 = u32::MAX;
    const MISSING_PARENT: u32 = u32::MAX - 1;

    let n = records.len();
    if n == 0 {
        return Ok(records);
    }

    // Assign each unique PrefixKey a compact id `0..key_count`.
    let mut key_to_id: HashMap<PrefixKey, u32> = HashMap::with_capacity(n);
    let mut rec_key_id: Vec<u32> = Vec::with_capacity(n);
    let mut key_live_count: Vec<u32> = Vec::with_capacity(n);
    for record in &records {
        let kid = match key_to_id.entry(record.header.key) {
            std::collections::hash_map::Entry::Occupied(entry) => {
                let id = *entry.get();
                key_live_count[id as usize] += 1;
                id
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                let id = key_live_count.len() as u32;
                entry.insert(id);
                key_live_count.push(1);
                id
            }
        };
        rec_key_id.push(kid);
    }
    let key_count = key_live_count.len();
    let has_duplicates = key_count < n;

    // Resolve parent ids and count live children per key id.
    let mut rec_parent_id: Vec<u32> = Vec::with_capacity(n);
    let mut key_child_count: Vec<u32> = vec![0; key_count];
    let mut total_parent_edges = 0usize;
    for record in &records {
        let pid = match record.header.parent {
            None => NO_PARENT,
            Some(parent) => match key_to_id.get(&parent) {
                Some(&id) => {
                    key_child_count[id as usize] += 1;
                    total_parent_edges += 1;
                    id
                }
                None => MISSING_PARENT,
            },
        };
        rec_parent_id.push(pid);
    }
    drop(key_to_id);

    // Collect Wave 1 orphans; healthy directories with zero orphans skip CSR construction.
    let mut queue: Vec<usize> = Vec::new();
    for (idx, record) in records.iter().enumerate() {
        let kid = rec_key_id[idx] as usize;
        if rec_parent_id[idx] == MISSING_PARENT || (!record.row && key_child_count[kid] == 0) {
            queue.push(idx);
        }
    }

    if !queue.is_empty() {
        // Build flat CSR adjacency `children_of[pid]` in one O(N) counting-sort pass.
        let mut child_head: Vec<u32> = Vec::with_capacity(key_count + 1);
        let mut cursor = 0u32;
        for &count in &key_child_count {
            child_head.push(cursor);
            cursor += count;
        }
        child_head.push(cursor);
        let mut child_write = child_head[..key_count].to_vec();
        let mut child_list: Vec<u32> = vec![0; total_parent_edges];
        for (idx, &pid) in rec_parent_id.iter().enumerate() {
            if pid < key_count as u32 {
                let slot = child_write[pid as usize] as usize;
                child_list[slot] = idx as u32;
                child_write[pid as usize] = (slot + 1) as u32;
            }
        }
        drop(child_write);

        // Only allocate a key -> records CSR if duplicate PrefixKeys were passed.
        let dup_recs = if has_duplicates {
            let mut rec_head: Vec<u32> = Vec::with_capacity(key_count + 1);
            let mut pos = 0u32;
            for &count in &key_live_count {
                rec_head.push(pos);
                pos += count;
            }
            rec_head.push(pos);
            let mut rec_write = rec_head[..key_count].to_vec();
            let mut rec_list: Vec<u32> = vec![0; n];
            for (idx, &kid) in rec_key_id.iter().enumerate() {
                let slot = rec_write[kid as usize] as usize;
                rec_list[slot] = idx as u32;
                rec_write[kid as usize] = (slot + 1) as u32;
            }
            Some((rec_head, rec_list))
        } else {
            None
        };

        let mut alive = vec![true; n];
        for &idx in &queue {
            alive[idx] = false;
        }

        // Process wave-by-wave to preserve exact fixed-point deletion wave order (including
        // ascending surviving-record index order on waves >= 2 so mid-wave filesystem errors
        // leave the exact same partial unlink prefix as the linear fixed-point scan).
        let mut wave_start = 0usize;
        while wave_start < queue.len() {
            let wave_end = queue.len();
            if wave_start > 0 {
                queue[wave_start..wave_end].sort_unstable();
            }
            for &idx in &queue[wave_start..wave_end] {
                remove_path(&records[idx].path)?;
            }
            for q_pos in wave_start..wave_end {
                let idx = queue[q_pos];
                let kid = rec_key_id[idx] as usize;
                key_live_count[kid] -= 1;
                if key_live_count[kid] == 0 {
                    let start = child_head[kid] as usize;
                    let end = child_head[kid + 1] as usize;
                    for &child in &child_list[start..end] {
                        let c = child as usize;
                        if alive[c] {
                            alive[c] = false;
                            queue.push(c);
                        }
                    }
                }
                let pid = rec_parent_id[idx];
                if pid < key_count as u32 {
                    let pid = pid as usize;
                    key_child_count[pid] -= 1;
                    if key_child_count[pid] == 0 {
                        if let Some((rec_head, rec_list)) = &dup_recs {
                            let start = rec_head[pid] as usize;
                            let end = rec_head[pid + 1] as usize;
                            for &parent_rec in &rec_list[start..end] {
                                let p = parent_rec as usize;
                                if alive[p] && !records[p].row {
                                    alive[p] = false;
                                    queue.push(p);
                                }
                            }
                        } else {
                            debug_assert_eq!(rec_key_id[pid] as usize, pid);
                            if alive[pid] && !records[pid].row {
                                alive[pid] = false;
                                queue.push(pid);
                            }
                        }
                    }
                }
            }
            wave_start = wave_end;
        }

        let mut idx = 0usize;
        records.retain(|_| {
            let keep = alive[idx];
            idx += 1;
            keep
        });
    }

    records.sort_by_key(|record| (record.header.key.consumed_tokens, record.header.key.digest));
    Ok(records)
}

/// Outcome of inspecting a candidate directory entry (`.ckpt` or `.*.tmp`).
enum Inspection {
    /// Satisfied from `.catalog` without opening the `.ckpt` file.
    #[cfg(unix)]
    Hit(Scanned),
    /// Opened and verified directly from the `.ckpt` file on disk.
    Miss {
        scanned: Scanned,
        #[cfg(unix)]
        stamp: super::catalog::FileStamp,
        #[cfg(unix)]
        meta: Option<super::catalog::CompactMeta>,
    },
    /// The entry vanished while the scan ran or is not a regular file.
    Absent,
    /// A temporary `.*.tmp` file; the scan deletes it.
    TempFile,
    /// A `.ckpt` whose name or contents fail a record check; the scan deletes it.
    InvalidCkpt,
    /// Entry metadata or file contents could not be read; the scan fails and keeps it.
    Unreadable(Error),
}

#[allow(clippy::too_many_arguments)]
fn validate_decoded_header(
    path: &Path,
    parsed_key: Option<PrefixKey>,
    metadata: &fs::Metadata,
    header: Header,
    identity: &[u8; 32],
    fingerprint: &[u8; 16],
    page_tokens: u64,
    ranks: &[RankSizes],
) -> Option<Scanned> {
    let bytes = metadata.len();
    let belongs_here = header.identity == *identity
        && header.fingerprint == *fingerprint
        && header.page_tokens == page_tokens
        && header.ranks == ranks;
    let named_by_key = parsed_key == Some(header.key);
    let covers_pages = bytes >= header.row_segment
        && (header.packed.is_none() || bytes <= header.length_with_row());
    if !belongs_here || !named_by_key || !covers_pages {
        return None;
    }
    Some(Scanned {
        row: header.row_present(bytes),
        header,
        path: path.to_path_buf(),
        bytes,
        modified: metadata.modified().unwrap_or(UNIX_EPOCH),
    })
}

/// Open a regular file read-only without following symbolic links or blocking on FIFOs.
pub fn open_read_nofollow_nonblock(path: &Path) -> io::Result<fs::File> {
    #[cfg(unix)]
    {
        fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(path)
    }
    #[cfg(not(unix))]
    {
        fs::File::open(path)
    }
}

#[allow(clippy::too_many_arguments)]
fn inspect_with_meta(
    path: &Path,
    #[cfg_attr(not(unix), allow(unused_variables))] name: &str,
    parsed_key: Option<PrefixKey>,
    scratch: &mut Vec<u8>,
    #[cfg(not(unix))] metadata: &fs::Metadata,
    identity: &[u8; 32],
    fingerprint: &[u8; 16],
    page_tokens: u64,
    ranks: &[RankSizes],
    #[cfg(unix)] miss_meta_budget: Option<&std::sync::atomic::AtomicU64>,
) -> Inspection {
    let mut file = match open_read_nofollow_nonblock(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Inspection::Absent,
        #[cfg(unix)]
        Err(error) if error.raw_os_error() == Some(libc::ELOOP) => return Inspection::Absent,
        Err(error) => {
            return Inspection::Unreadable(io_failure(
                format!("open record file {}", path.display()),
                error,
            ));
        }
    };
    #[cfg(unix)]
    let fd_meta = match file.metadata() {
        Ok(meta) => meta,
        Err(error) => {
            return Inspection::Unreadable(io_failure(
                format!("inspect record file {}", path.display()),
                error,
            ));
        }
    };
    #[cfg(unix)]
    if !fd_meta.is_file() {
        return Inspection::Absent;
    }
    #[cfg(unix)]
    let metadata = &fd_meta;
    if let Err(error) = Header::read_metadata_into(&mut file, scratch) {
        return if matches!(
            error.kind(),
            io::ErrorKind::UnexpectedEof | io::ErrorKind::InvalidData
        ) {
            Inspection::InvalidCkpt
        } else {
            Inspection::Unreadable(io_failure(
                format!("read record header of {}", path.display()),
                error,
            ))
        };
    }
    let Ok(header) = Header::decode(scratch) else {
        return Inspection::InvalidCkpt;
    };
    match validate_decoded_header(
        path,
        parsed_key,
        metadata,
        header,
        identity,
        fingerprint,
        page_tokens,
        ranks,
    ) {
        Some(scanned) => {
            #[cfg(unix)]
            let meta = miss_meta_budget.and_then(|used_bytes| {
                super::catalog::CompactMeta::from_raw(scratch).filter(|compact| {
                    let frame_bytes = compact.encoded_frame_bytes(name.len());
                    used_bytes
                        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                            let next = used.checked_add(frame_bytes)?;
                            (next <= super::catalog::MAX_CATALOG_BYTES).then_some(next)
                        })
                        .is_ok()
                })
            });
            Inspection::Miss {
                scanned,
                #[cfg(unix)]
                stamp: super::catalog::FileStamp::from_metadata(metadata),
                #[cfg(unix)]
                meta,
            }
        }
        None => Inspection::InvalidCkpt,
    }
}

pub(crate) fn remove(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(io_failure(
            format!("delete record file {}", path.display()),
            error,
        )),
    }
}

/// A state error carrying the operating-system failure as its cause.
pub fn io_failure(message: impl Into<String>, error: io::Error) -> Error {
    let message = message.into();
    Error::caused_by(format!("{message}: {error}"), error)
}

/// Hash scattered row bytes in persisted record order. The caller retains every piece.
pub(crate) fn row_checksum(layout: &Layout, slots: &[usize]) -> u64 {
    checksum_pieces(crate::slab::row_pieces(layout, slots).map(|(a, _, n)| (a, n)))
}

/// Copy rank zero's padded row into the target layout in the same owned slots.
pub(crate) fn copy_row(layout: &Layout, slots: &[usize], target: &Layout) {
    let share = layout.page_share(0) as usize;
    for (rank, part) in target.ranks.iter().enumerate() {
        let stride = target.page_share(rank) as usize;
        for offset in (0..layout.row_share(0) as usize).step_by(BLOCK_BYTES as usize) {
            let from = slots[offset / share] + offset % share;
            let to = slots[offset / stride] + part.page_offset as usize + offset % stride;
            // SAFETY: The caller owns both complete blocks; packing moves backwards.
            unsafe { std::ptr::copy(from as *const u8, to as *mut u8, BLOCK_BYTES as usize) };
        }
    }
}

/// Compare only live unit bytes; padding in reused slots is unspecified.
/// The caller owns CPU-readable buffers through this comparison.
pub(crate) fn identical(layout: &Layout, pages: &[usize], row: Option<&[usize]>) -> Replication {
    let first = &layout.ranks[0];
    let equal = |a, b, n| {
        // SAFETY: Both unit ranges belong to the caller's pinned record buffers.
        unsafe {
            std::slice::from_raw_parts(a as *const u8, n)
                == std::slice::from_raw_parts(b as *const u8, n)
        }
    };
    let mut same = Replication {
        pages: layout.ranks.len() > 1 && !pages.is_empty(),
        row: layout.ranks.len() > 1 && row.is_some(),
    };
    for (i, rank) in layout.ranks.iter().enumerate().skip(1) {
        if same.pages {
            same.pages = rank.plane_bytes == first.plane_bytes
                && pages.iter().all(|address| {
                    first
                        .plane_offsets
                        .iter()
                        .zip(&first.plane_bytes)
                        .all(|(offset, n)| {
                            equal(
                                *address + *offset as usize,
                                *address + (rank.page_offset + offset) as usize,
                                *n as usize,
                            )
                        })
                });
        }
        if let Some(slots) = row.filter(|_| same.row) {
            let a = layout.page_share(0) as usize;
            let b = layout.page_share(i) as usize;
            same.row = rank.row_bytes == first.row_bytes
                && (0..first.row_bytes as usize)
                    .step_by(BLOCK_BYTES as usize)
                    .all(|offset| {
                        equal(
                            slots[offset / a] + offset % a,
                            slots[offset / b] + rank.page_offset as usize + offset % b,
                            (first.row_bytes as usize - offset).min(BLOCK_BYTES as usize),
                        )
                    });
        }
    }
    same
}

pub(crate) fn checksum_pieces(pieces: impl IntoIterator<Item = (usize, usize)>) -> u64 {
    use std::hash::Hasher;
    let mut hash = twox_hash::XxHash3_64::new();
    for (address, length) in pieces {
        // SAFETY: Callers pin these CPU-readable pieces until this pass completes.
        hash.write(unsafe { std::slice::from_raw_parts(address as *const u8, length) });
    }
    hash.finish()
}

pub(crate) fn replicated_row_layout(layout: &Layout) -> Layout {
    let mut packed = layout.clone();
    packed.ranks.truncate(1);
    packed.row_record_bytes = layout.row_share(0);
    packed
}

/// 64-bit xxh3 over `bytes`.
pub fn checksum(bytes: &[u8]) -> u64 {
    twox_hash::XxHash3_64::oneshot(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{index::Index, testing::geometry};
    #[cfg(unix)]
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::{fs::File, io::Write as _};

    const IDENTITY: [u8; 32] = [0xab; 32];
    const FINGERPRINT: [u8; 16] = [0xcd; 16];

    fn key(consumed: u64, salt: u8) -> PrefixKey {
        PrefixKey {
            consumed_tokens: consumed,
            digest: [salt; 16],
        }
    }

    fn header(geometry: &[CacheGeometry], consumed: u64, parent: Option<u64>) -> Header {
        let page_tokens = geometry[0].page_tokens;
        let tail = consumed / page_tokens - parent.unwrap_or(0) / page_tokens;
        Header::new(
            geometry,
            IDENTITY,
            FINGERPRINT,
            key(consumed, consumed as u8),
            parent.map(|parent| key(parent, parent as u8)),
            [0x11; 16],
            tail as u32,
            UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000),
        )
        .unwrap()
    }

    fn geometries() -> Vec<Vec<CacheGeometry>> {
        vec![
            vec![geometry(
                64,
                &[("k", 8192), ("v", 8192), ("sel", 100)],
                10_000,
            )],
            vec![
                geometry(64, &[("k", 8192), ("v", 8192), ("sel", 100)], 10_000),
                geometry(64, &[("k", 8192), ("v", 8192), ("sel", 100)], 10_000),
            ],
            vec![
                geometry(128, &[("latent", 73_728), ("index", 16_384)], 1 << 20),
                geometry(128, &[("latent", 73_728), ("index", 16_384)], 1 << 20),
                geometry(128, &[("latent", 73_728), ("index", 16_384)], 1 << 20),
                geometry(128, &[("latent", 73_728), ("index", 16_384)], 1 << 20),
            ],
        ]
    }

    #[test]
    fn decoder_accepts_capture_role_flag_bits() {
        let geometry = &geometries()[0];
        let original = header(geometry, 128, None);
        for bits in 1u32..=3 {
            let mut bytes = original.encode().unwrap();
            bytes[12..16].copy_from_slice(&(original.flags | bits << 8).to_le_bytes());
            let decoded = Header::decode(&bytes).unwrap();
            assert_eq!(decoded.key, original.key);
            assert_eq!(decoded.layout().unwrap(), original.layout().unwrap());
            assert_eq!(decoded.encode().unwrap(), bytes);
        }
    }

    #[test]
    fn an_explicit_rewrite_classifies_a_legacy_record() {
        use crate::CaptureRole::{Anchor, Endpoint, Legacy, Message};
        assert_eq!(Legacy.merge(Endpoint), Endpoint);
        assert_eq!(Legacy.merge(Message), Message);
        assert_eq!(Message.merge(Endpoint), Message);
        assert_eq!(Anchor.merge(Message), Anchor);
        assert_eq!(Message.merge(Legacy), Message);
        assert_eq!(Legacy.merge(Legacy), Legacy);
    }

    #[test]
    fn capture_role_encoding_preserves_the_other_header_flags() {
        use crate::CaptureRole::{Anchor, Endpoint, Legacy, Message};
        let mut original = header(&geometries()[0], 128, None);
        original.flags = 7;
        for (bits, role) in [Legacy, Endpoint, Message, Anchor].into_iter().enumerate() {
            let header = original.clone().with_capture_role(role);
            assert_eq!(header.flags, original.flags | (bits as u32) << 8);
            assert_eq!(
                Header::decode(&header.encode().unwrap())
                    .unwrap()
                    .capture_role(),
                role
            );
        }
    }

    #[test]
    fn header_round_trips_and_derives_aligned_segments() {
        for geometry in geometries() {
            let page_tokens = geometry[0].page_tokens;
            let mut header = header(&geometry, 7 * page_tokens + 3, Some(2 * page_tokens + 5));
            header.row_checksum = 0x1234_5678_9abc_def0;
            header.flags = 3;
            let layout = Layout::new(&geometry).unwrap();
            assert_eq!(header.tail_pages, 5);
            assert_eq!(header.page_record_bytes(), layout.page_record_bytes);
            assert_eq!(header.row_record_bytes(), layout.row_record_bytes);
            assert_eq!(header.checksum_bytes(), BLOCK_BYTES);
            assert_eq!(header.page_segment, 2 * BLOCK_BYTES);
            assert_eq!(
                header.row_segment,
                header.page_segment + 5 * layout.page_record_bytes
            );
            assert_eq!(
                header.length_with_row(),
                header.page_segment + layout.record_bytes(5)
            );
            assert!(header.matches(&geometry));
            assert_eq!(header.layout().unwrap(), layout);
            let encoded = header.encode().unwrap();
            assert_eq!(&encoded[..8], &MAGIC);
            let decoded = Header::decode(&encoded).unwrap();
            assert_eq!(decoded, header);
            assert_eq!(decoded.encode().unwrap(), encoded);
            for rank in &decoded.layout().unwrap().ranks {
                assert!(rank.page_offset.is_multiple_of(BLOCK_BYTES));
                assert!(rank.row_offset.is_multiple_of(BLOCK_BYTES));
                for offset in &rank.plane_offsets {
                    assert!(offset.is_multiple_of(BLOCK_BYTES));
                }
            }
        }
    }

    #[test]
    fn compact_v3_supports_sixteen_ranks_and_reads_legacy_headers() {
        let ranks = (0..16)
            .map(|_| RankSizes {
                planes: vec![4096; 48],
                row_bytes: 4096,
            })
            .collect::<Vec<_>>();
        let compact = Header::from_sizes(
            2048,
            ranks,
            IDENTITY,
            FINGERPRINT,
            key(640, 1),
            Some(key(100, 2)),
            [0; 16],
            0,
            0,
        )
        .unwrap();
        let encoded = compact.encode().unwrap();
        assert_eq!(u32::from_le_bytes(encoded[8..12].try_into().unwrap()), VERSION);
        assert_eq!(Header::decode(&encoded).unwrap(), compact);
        assert!(
            compact
                .encode_legacy_for_test(LEGACY_VERSION)
                .unwrap_err()
                .to_string()
                .contains("6513")
        );

        let small = Header::from_sizes(
            2048,
            compact.ranks[..1].to_vec(),
            IDENTITY,
            FINGERPRINT,
            key(640, 1),
            Some(key(100, 2)),
            [0; 16],
            0,
            0,
        )
        .unwrap();
        let legacy = small.encode_legacy_for_test(LEGACY_VERSION).unwrap();
        assert_eq!(Header::decode(&legacy).unwrap(), small);
        let mut replicated = small.clone();
        replicated
            .set_replication(Replication {
                pages: true,
                row: false,
            })
            .unwrap();
        let legacy_replicated = replicated
            .encode_legacy_for_test(LEGACY_REPLICATED_VERSION)
            .unwrap();
        assert_eq!(Header::decode(&legacy_replicated).unwrap(), replicated);

        let mut oversized = compact.clone();
        oversized.ranks[0].planes[0] = u64::MAX;
        assert!(oversized.encode().unwrap_err().to_string().contains("u32"));
    }

    #[test]
    fn legacy_wide_planes_preserve_layout_and_encoded_bytes() {
        let wide_plane = u64::from(u32::MAX) + 1;
        for (version, replication) in [
            (LEGACY_VERSION, Replication::default()),
            (
                LEGACY_REPLICATED_VERSION,
                Replication { pages: true, row: true },
            ),
        ] {
            let mut header = Header::from_sizes(
                64,
                vec![RankSizes { planes: vec![4096], row_bytes: 4096 }; 2],
                IDENTITY,
                FINGERPRINT,
                key(64, 1),
                None,
                [0; 16],
                1,
                0,
            )
            .unwrap();
            for rank in &mut header.ranks {
                rank.planes[0] = wide_plane;
            }
            header.set_replication(replication).unwrap();
            let bytes = header.encode_legacy_for_test(version).unwrap();

            let decoded = Header::decode(&bytes).unwrap();

            assert_eq!(decoded.encode().unwrap(), bytes);
            let layout = decoded.layout().unwrap();
            assert_eq!(layout.page_record_bytes, wide_plane * 2);
            assert_eq!(layout.ranks[0].plane_bytes, [wide_plane]);
            assert_eq!(layout.ranks[1].page_offset, wide_plane);
            assert_eq!(decoded.replication(), replication);
        }
    }

    #[test]
    fn fresh_wide_planes_use_a_lossless_legacy_encoding() {
        let wide_plane = u64::from(u32::MAX) + 1;
        let header = Header::from_sizes(
            64,
            vec![RankSizes { planes: vec![wide_plane], row_bytes: 4096 }],
            IDENTITY,
            FINGERPRINT,
            key(64, 1),
            None,
            [0; 16],
            1,
            0,
        )
        .unwrap();
        let bytes = header.encode().unwrap();
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), LEGACY_VERSION);
        let decoded = Header::decode(&bytes).unwrap();
        assert_eq!(decoded, header);
        assert_eq!(decoded.encode().unwrap(), bytes);
        assert_eq!(decoded.layout().unwrap().page_record_bytes, wide_plane);
    }

    #[test]
    fn legacy_public_replication_flags_select_a_decodable_encoding() {
        let header = header(&geometries().remove(0), 64, None);
        let original = header.encode_legacy_for_test(LEGACY_VERSION).unwrap();
        let mut decoded = Header::decode(&original).unwrap();
        decoded.flags |= REPLICATED_ROW;
        let replicated = decoded.encode().unwrap();
        assert_eq!(
            u32::from_le_bytes(replicated[8..12].try_into().unwrap()),
            LEGACY_REPLICATED_VERSION,
        );
        decoded = Header::decode(&replicated).unwrap();
        assert_eq!(decoded.encode().unwrap(), replicated);
        decoded.flags &= !REPLICATED_ROW;
        assert_eq!(decoded.encode().unwrap(), original);
        assert_eq!(Header::decode(&decoded.encode().unwrap()).unwrap(), header);
    }

    #[test]
    fn row_presence_follows_the_file_length() {
        let geometry = geometries().remove(0);
        let paged = header(&geometry, 64 * 3, None);
        assert_eq!(paged.row_record_bytes(), 3 * BLOCK_BYTES);
        assert!(!paged.row_present(paged.row_segment));
        assert!(!paged.row_present(paged.length_with_row() - 1));
        assert!(paged.row_present(paged.length_with_row()));
        assert!(paged.row_present(paged.length_with_row() + BLOCK_BYTES));
        let rootless = header(&geometry, 30, None);
        assert_eq!(rootless.tail_pages, 0);
        assert_eq!(rootless.checksum_bytes(), 0);
        assert_eq!(rootless.page_segment, BLOCK_BYTES);
        assert_eq!(rootless.row_segment, BLOCK_BYTES);
        let decoded = Header::decode(&rootless.encode().unwrap()).unwrap();
        assert_eq!(decoded, rootless);
    }

    #[test]
    fn matches_compares_sizes_not_addresses() {
        let geometry = geometries().remove(1);
        let header = header(&geometry, 640, None);
        let mut moved = geometry.clone();
        moved[1].planes[0].address += 0x10_0000;
        moved[0].page_capacity *= 3;
        assert!(header.matches(&moved));
        let mut widened = geometry.clone();
        widened[1].planes[2].unit_bytes = 101;
        assert!(!header.matches(&widened));
        let mut extra = geometry.clone();
        let duplicate = extra[0].planes[0].clone();
        extra[0].planes.push(duplicate);
        assert!(!header.matches(&extra));
        assert!(!header.matches(&geometry[..1]));
        let mut repaged = geometry.clone();
        repaged[0].page_tokens = 128;
        assert!(!header.matches(&repaged));
    }

    #[test]
    fn decode_rejects_corrupt_headers() {
        let geometry = geometries().remove(0);
        let header = header(&geometry, 640, Some(100));
        let encoded = header.encode().unwrap();
        let corrupt = |offset: usize, value: u8| {
            let mut bytes = encoded;
            bytes[offset] = value;
            Header::decode(&bytes).unwrap_err().to_string()
        };
        assert!(corrupt(0, b'X').contains("magic"));
        assert!(corrupt(8, 5).contains("version"));
        assert!(corrupt(88, 2).contains("parent presence"));
        assert!(corrupt(142, 0).contains("page segment"));
        assert!(corrupt(150, 0).contains("row segment"));
        assert!(corrupt(137, 8).contains("tail page count"));
        assert!(corrupt(173, 0).contains("rank count"));
        assert!(corrupt(173, 2).contains("rank 1"));
        assert!(corrupt(129, 0).contains("page token count"));
        assert!(corrupt(177, 0).contains("no page planes"));
        assert!(corrupt(182, 0).contains("zero-byte plane"));
        assert!(
            Header::decode(&encoded[..HEADER_BYTES - 1])
                .unwrap_err()
                .to_string()
                .contains("header block")
        );
        let mut wide = header.clone();
        wide.ranks = vec![
            RankSizes {
                planes: vec![4096; 2000],
                row_bytes: 4096,
            };
            1
        ];
        assert!(
            wide.encode()
                .unwrap_err()
                .to_string()
                .contains("header block")
        );
        let mut too_many = header.clone();
        too_many.ranks = vec![
            RankSizes {
                planes: vec![4096; 200],
                row_bytes: 4096,
            };
            5
        ];
        assert!(
            too_many
                .encode()
                .unwrap_err()
                .to_string()
                .contains("header block")
        );
        assert!(
            Header::new(
                &geometry,
                IDENTITY,
                FINGERPRINT,
                key(640, 1),
                Some(key(700, 2)),
                [0; 16],
                0,
                UNIX_EPOCH
            )
            .is_err()
        );
        assert!(
            Header::new(
                &geometry,
                IDENTITY,
                FINGERPRINT,
                key(640, 1),
                Some(key(100, 2)),
                [0; 16],
                7,
                UNIX_EPOCH
            )
            .is_err()
        );
    }

    /// Byte offsets of rank 0's entries in a one-rank, three-plane header:
    /// the plane count at 177, the plane sizes at 181, 189, and 197, and the
    /// row size at 205.
    const PLANE_0: usize = 181;
    const PLANE_1: usize = 189;
    const ROW_0: usize = 205;

    #[test]
    fn decode_rejects_overflowing_sizes_without_panicking() {
        let geometry = geometries().remove(0);
        let header = header(&geometry, 640, Some(100));
        assert_eq!(header.tail_pages, 9);
        let encoded = header.encode_legacy_for_test(LEGACY_VERSION).unwrap();
        let patched = |fields: &[(usize, u64)]| {
            let mut bytes = encoded;
            for (offset, value) in fields {
                bytes[*offset..*offset + 8].copy_from_slice(&value.to_le_bytes());
            }
            Header::decode(&bytes).unwrap_err().to_string()
        };
        let message = patched(&[(PLANE_0, u64::MAX)]);
        assert!(message.contains("rank 0 plane size"), "{message}");
        let message = patched(&[(PLANE_0, 1 << 63), (PLANE_1, 1 << 63)]);
        assert!(message.contains("rank 0 plane size"), "{message}");
        let message = patched(&[(ROW_0, u64::MAX - 1)]);
        assert!(message.contains("rank 0 row size"), "{message}");
        let message = patched(&[(PLANE_0, 1 << 61)]);
        assert!(message.contains("tail page count 9"), "{message}");
        let message = patched(&[(PLANE_0, 1 << 60), (ROW_0, 1 << 63)]);
        assert!(message.contains("overflows the file length"), "{message}");
        let mut widened = header.clone();
        widened.ranks[0].row_bytes = u64::MAX;
        assert!(
            widened
                .encode()
                .unwrap_err()
                .to_string()
                .contains("row size")
        );
        assert!(widened.layout().is_err());
    }

    #[test]
    fn names_round_trip() {
        let key = PrefixKey {
            consumed_tokens: 0x1234,
            digest: [
                0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
                0xee, 0xff,
            ],
        };
        let name = file_name(&key);
        assert_eq!(
            name,
            "0000000000001234-00112233445566778899aabbccddeeff.ckpt"
        );
        assert_eq!(temporary_name(&key), format!(".{name}.tmp"));
        assert_eq!(parse_file_name(&name), Some(key));
        assert_eq!(parse_file_name(&temporary_name(&key)), None);
        assert_eq!(parse_file_name(&name.to_uppercase()), None);
        assert_eq!(parse_file_name(&name[1..]), None);
        assert_eq!(parse_file_name(&name.replace('-', "+")), None);
        assert_eq!(parse_file_name(&name.replace(".ckpt", ".ckpx")), None);
        assert_eq!(
            parse_file_name("+000000000001234-00112233445566778899aabbccddeeff.ckpt"),
            None
        );
        let extreme = PrefixKey {
            consumed_tokens: u64::MAX,
            digest: [0xff; 16],
        };
        assert_eq!(parse_file_name(&file_name(&extreme)), Some(extreme));
        let mut identity = [0u8; 32];
        identity[..8].copy_from_slice(&[0xde, 0xad, 0xbe, 0xef, 0x01, 0x02, 0x03, 0x04]);
        identity[8] = 0xff;
        assert_eq!(
            directory_name(&identity, &key.digest),
            "deadbeef01020304-00112233445566778899aabbccddeeff"
        );
    }

    fn write_record(directory: &Path, header: &Header, name: &str, length: u64) -> PathBuf {
        let path = directory.join(name);
        let mut file = File::create(&path).unwrap();
        file.write_all(&header.encode().unwrap()).unwrap();
        file.set_len(length).unwrap();
        path
    }

    fn names(records: &[Scanned]) -> Vec<String> {
        records
            .iter()
            .map(|record| {
                record
                    .path
                    .file_name()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_owned()
            })
            .collect()
    }

    struct Directory(PathBuf);
    impl Directory {
        fn new(label: &str) -> Self {
            static SERIAL: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "flare-record-{label}-{}-{}",
                std::process::id(),
                SERIAL.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&path);
            Self(path)
        }
    }
    impl std::ops::Deref for Directory {
        type Target = Path;
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn scan_keeps_the_valid_tree_and_deletes_everything_else() {
        let directory = Directory::new("scan");
        let geometry = geometries().remove(0);
        let root = header(&geometry, 200, None);
        let child = header(&geometry, 400, Some(200));
        let grandchild = header(&geometry, 600, Some(400));
        let sibling = header(&geometry, 330, Some(200));
        let orphan = header(&geometry, 1000, Some(900));
        let orphan_child = header(&geometry, 1100, Some(1000));
        let mut other_identity = header(&geometry, 250, None);
        other_identity.identity = [1; 32];
        let mut other_fingerprint = header(&geometry, 260, None);
        other_fingerprint.fingerprint = [2; 16];
        let misnamed = header(&geometry, 270, None);
        let other_geometry = Header::new(
            &geometries().remove(1),
            IDENTITY,
            FINGERPRINT,
            key(280, 28),
            None,
            [0; 16],
            4,
            UNIX_EPOCH,
        )
        .unwrap();

        let lock = crate::testing::directory_lock(&directory).unwrap();
        assert!(
            scan(&lock, &IDENTITY, &FINGERPRINT, geometry[0].page_tokens, &rank_sizes(&geometry))
                .unwrap()
                .is_empty()
        );
        let keep = |header: &Header| {
            write_record(
                &directory,
                header,
                &file_name(&header.key),
                header.length_with_row(),
            )
        };
        keep(&root);
        let compacted = write_record(
            &directory,
            &child,
            &file_name(&child.key),
            child.row_segment,
        );
        keep(&grandchild);
        keep(&sibling);
        let deleted = vec![
            keep(&orphan),
            keep(&orphan_child),
            keep(&other_identity),
            keep(&other_fingerprint),
            keep(&other_geometry),
            write_record(
                &directory,
                &misnamed,
                &file_name(&key(271, 71)),
                misnamed.length_with_row(),
            ),
            write_record(&directory, &root, &temporary_name(&root.key), 0),
            write_record(
                &directory,
                &child,
                &file_name(&key(401, 42)),
                child.row_segment - 1,
            ),
            directory.join("junk.ckpt"),
            directory.join(file_name(&key(290, 29))),
        ];
        fs::write(&deleted[8], b"not a record").unwrap();
        let mut overflowing = header(&geometry, 290, None)
            .encode_legacy_for_test(LEGACY_VERSION)
            .unwrap();
        overflowing[PLANE_0..PLANE_0 + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        fs::write(&deleted[9], overflowing).unwrap();
        let foreign = directory.join("README");
        fs::write(&foreign, b"ignored").unwrap();
        let subdirectory = directory.join("nested.ckpt");
        fs::create_dir(&subdirectory).unwrap();
        #[cfg(unix)]
        let link = directory.join(file_name(&key(999, 9)));
        #[cfg(unix)]
        symlink("/nonexistent/target.ckpt", &link).unwrap();

        let records = scan(&lock, &IDENTITY, &FINGERPRINT, geometry[0].page_tokens, &rank_sizes(&geometry)).unwrap();
        assert_eq!(
            names(&records),
            [&root, &sibling, &child, &grandchild]
                .iter()
                .map(|header| file_name(&header.key))
                .collect::<Vec<_>>()
        );
        assert_eq!(records[0].header, root);
        assert!(records[0].row);
        assert_eq!(records[0].bytes, root.length_with_row());
        assert!(!records[2].row);
        assert_eq!(records[2].path, compacted);
        assert_eq!(records[2].bytes, child.row_segment);
        for path in &deleted {
            assert!(!path.exists(), "{} survived", path.display());
        }
        assert!(foreign.exists());
        assert!(subdirectory.is_dir());
        #[cfg(unix)]
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());

        let again = scan(&lock, &IDENTITY, &FINGERPRINT, geometry[0].page_tokens, &rank_sizes(&geometry)).unwrap();
        assert_eq!(again, records);

        let mut index = Index::new(64);
        for record in &records {
            index
                .insert(
                    record.header.key,
                    record.header.parent,
                    record.header.bucket,
                    record.header.tail_pages as usize,
                    record.row,
                    true,
                    (),
                )
                .unwrap();
        }
        let mut tree: Vec<_> = index
            .nodes()
            .map(|node| {
                (
                    node.key,
                    node.parent,
                    node.tail_pages,
                    node.row,
                    node.children(),
                )
            })
            .collect();
        tree.sort_by_key(|node| node.0.consumed_tokens);
        assert_eq!(
            tree,
            vec![
                (root.key, None, 3, true, 2),
                (sibling.key, Some(root.key), 2, true, 0),
                (child.key, Some(root.key), 3, false, 1),
                (grandchild.key, Some(child.key), 3, true, 0),
            ]
        );

        // Deleting the child orphans the grandchild on the next scan.
        fs::remove_file(directory.join(file_name(&child.key))).unwrap();
        let pruned = scan(&lock, &IDENTITY, &FINGERPRINT, geometry[0].page_tokens, &rank_sizes(&geometry)).unwrap();
        assert_eq!(
            names(&pruned),
            [file_name(&root.key), file_name(&sibling.key)]
        );
        assert!(!compacted.exists());

        let file = directory.join("file");
        fs::write(&file, b"").unwrap();
        assert!(crate::testing::directory_lock(&file).is_err());
    }

    #[test]
    fn scan_prunes_page_only_leaves_left_by_an_incomplete_spill_chain() {
        let directory = Directory::new("page-only-leaves");
        let lock = crate::testing::directory_lock(&directory).unwrap();
        let geometry = geometries().remove(0);
        let root = header(&geometry, 64, None);
        write_record(
            &directory,
            &root,
            &file_name(&root.key),
            root.length_with_row(),
        );
        let dead = [
            header(&geometry, 128, Some(64)),
            header(&geometry, 192, Some(128)),
            header(&geometry, 256, None),
        ]
        .map(|header| {
            write_record(
                &directory,
                &header,
                &file_name(&header.key),
                header.row_segment,
            )
        });
        let records = scan_default(&lock, &geometry).unwrap();
        assert_eq!(names(&records), [file_name(&root.key)]);
        assert!(dead.iter().all(|path| !path.exists()));
    }

    #[test]
    #[cfg(unix)]
    fn scan_keeps_a_record_it_cannot_read_and_fails() {
        // SAFETY: `geteuid` has no preconditions.
        if unsafe { libc::geteuid() } == 0 {
            eprintln!("skipping: file modes do not restrict the superuser");
            return;
        }
        let directory = Directory::new("unreadable");
        let lock = crate::testing::directory_lock(&directory).unwrap();
        let geometry = geometries().remove(0);
        let root = header(&geometry, 200, None);
        let path = write_record(
            &directory,
            &root,
            &file_name(&root.key),
            root.length_with_row(),
        );
        fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).unwrap();
        let error = scan(&lock, &IDENTITY, &FINGERPRINT, geometry[0].page_tokens, &rank_sizes(&geometry))
            .unwrap_err()
            .to_string();
        assert!(error.contains(&file_name(&root.key)), "{error}");
        assert!(path.exists());
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        let records = scan(&lock, &IDENTITY, &FINGERPRINT, geometry[0].page_tokens, &rank_sizes(&geometry)).unwrap();
        assert_eq!(names(&records), [file_name(&root.key)]);
    }

    #[test]
    fn directory_lock_prevents_another_scan_from_deleting_an_active_write() {
        let directory = Directory::new("lock");
        let geometry = geometries().remove(0);
        let owner = crate::testing::directory_lock(&directory).unwrap();
        assert!(
            scan(&owner, &IDENTITY, &FINGERPRINT, geometry[0].page_tokens, &rank_sizes(&geometry))
                .unwrap()
                .is_empty()
        );
        let temporary = directory.join(temporary_name(&key(200, 17)));
        fs::write(&temporary, b"pending record").unwrap();

        let error = crate::testing::directory_lock(&directory)
            .unwrap_err()
            .to_string();
        assert!(error.contains("already in use"), "{error}");
        assert!(error.contains(directory.to_str().unwrap()), "{error}");
        assert_eq!(fs::read(&temporary).unwrap(), b"pending record");
        let alias = directory.join(".");
        assert!(crate::testing::directory_lock(&alias).is_err());

        drop(owner);
        let next = crate::testing::directory_lock(&directory).unwrap();
        assert!(
            scan(&next, &IDENTITY, &FINGERPRINT, geometry[0].page_tokens, &rank_sizes(&geometry))
                .unwrap()
                .is_empty()
        );
        assert!(!temporary.exists());
    }
    #[test]
    fn replication_header_preserves_geometry_and_old_records() {
        let geometry = vec![geometry(64, &[("kv", 4096)], 12288); 4];
        let mut h = header(&geometry, 640, None);
        let old = h.clone();
        h.set_replication(Replication {
            pages: true,
            row: true,
        })
        .unwrap();
        assert_eq!(h.layout().unwrap(), old.layout().unwrap());
        assert_eq!(h.fingerprint, old.fingerprint);
        assert_eq!(Header::decode(&h.encode().unwrap()).unwrap(), h);
        assert_eq!(h.stored_page_bytes(), 4096);
        assert_eq!(h.row_segment, h.page_segment + 10 * 4096);
        assert_eq!(h.stored_row_bytes(), 12288);
        assert_eq!(Header::decode(&old.encode().unwrap()).unwrap(), old);
        h.ranks[1].planes[0] += BLOCK_BYTES;
        assert!(h.encode().is_err());
    }
    #[test]
    fn comparison_handles_unequal_page_strides_and_partial_row_pieces() {
        let geometry = [
            geometry(64, &[("kv", 4095)], 10001),
            geometry(64, &[("kv", 8000)], 10001),
        ];
        let layout = Layout::new(&geometry).unwrap();
        let pool =
            crate::slab::SlabPool::new(layout.page_record_bytes, layout.row_slots(), 0).unwrap();
        let slots = pool.allocate(layout.row_slots()).unwrap();
        let addresses = pool.addresses(&slots);
        for (address, offset, n) in crate::slab::row_pieces(&layout, &addresses) {
            let local = offset % layout.row_share(0);
            let n = n.min(10001usize.saturating_sub(local as usize));
            // SAFETY: The test owns these mapped row pieces and retains them through comparison.
            for (i, byte) in unsafe { std::slice::from_raw_parts_mut(address as *mut u8, n) }
                .iter_mut()
                .enumerate()
            {
                *byte = (local as usize + i) as u8;
            }
        }
        assert!(identical(&layout, &[], Some(&addresses)).row);
        // SAFETY: This is the last live byte of rank one's owned row, in its second piece.
        unsafe {
            *((addresses[1] + layout.ranks[1].page_offset as usize + 1808) as *mut u8) ^= 1;
        }
        assert!(!identical(&layout, &[], Some(&addresses)).row);
        pool.release(slots);
    }

    #[test]
    fn header_eq_implies_same_hash() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        fn digest(header: &Header) -> u64 {
            let mut hasher = DefaultHasher::new();
            header.hash(&mut hasher);
            hasher.finish()
        }

        let geometry = geometries().remove(0);
        let a = header(&geometry, 512, Some(256));
        let mut b = a.clone();
        b.version = if a.version == VERSION {
            LEGACY_VERSION
        } else {
            VERSION
        };
        assert_eq!(a, b);
        assert_eq!(digest(&a), digest(&b));

        let mut c = a.clone();
        c.created += 1;
        assert_ne!(a, c);
        assert_ne!(digest(&a), digest(&c));

        let packed = packed_header(&geometry, 512, Some(256)).packed;
        let mut d = a.clone();
        d.packed = packed.clone();
        assert_ne!(a, d);
        assert_ne!(digest(&a), digest(&d));

        let mut e = a.clone();
        e.packed = packed;
        assert_eq!(d, e);
        assert_eq!(digest(&d), digest(&e));
    }

    #[test]
    fn decode_rejects_v4_empty_ranks_and_replication_flags_without_panicking() {
        use prost::Message;
        let dir = packed::Directory {
            ranks: Vec::new(),
            offer: None,
        }
        .encode_to_vec();
        let mut raw = vec![0u8; HEADER_BYTES + dir.len()];
        raw[..8].copy_from_slice(&MAGIC);
        raw[8..12].copy_from_slice(&packed::REVISION.to_le_bytes());
        // Set REPLICATED flag (bit 0) with empty ranks: previously panicked on ranks[0].
        raw[60..64].copy_from_slice(&REPLICATED.to_le_bytes());
        // key.consumed_tokens = 64, page_tokens = 64, tail_pages = 1
        raw[64..72].copy_from_slice(&64u64.to_le_bytes());
        raw[136..144].copy_from_slice(&64u64.to_le_bytes());
        raw[144..148].copy_from_slice(&1u32.to_le_bytes());
        // v4 directory offset / len / crc / full length
        let off = 172;
        raw[off..off + 8].copy_from_slice(&(HEADER_BYTES as u64).to_le_bytes());
        raw[off + 8..off + 12].copy_from_slice(&(dir.len() as u32).to_le_bytes());
        raw[off + 12..off + 16].copy_from_slice(&packed::crc32(&dir).to_le_bytes());
        let full_len = raw.len() as u64;
        raw[off + 16..off + 24].copy_from_slice(&full_len.to_le_bytes());
        raw[HEADER_BYTES..].copy_from_slice(&dir);
        assert!(Header::decode(&raw).is_err());
    }

    fn packed_header(geometry: &[CacheGeometry], consumed_tokens: u64, parent: Option<u64>) -> Header {
        use crate::shared::wire::{
            PackedUnit,
            packed_unit::{Kind, Representation},
        };
        let base = header(geometry, consumed_tokens, parent);
        let first_page = parent.map_or(0, |p| p / base.page_tokens);
        let unit = |kind: Kind, logical_index, stored_rank, original_length, stored_crc, original_crc| {
            PackedUnit {
                kind: kind as i32,
                logical_index,
                stored_rank: stored_rank as u32,
                representation: Representation::Packet as i32,
                profile: vec![0x42; 32],
                original_length,
                stored_length: 256,
                stored_crc,
                original_crc,
                ..Default::default()
            }
        };
        let mut units = Vec::new();
        for offset in 0..u64::from(base.tail_pages) {
            for (rank_idx, rank_sizes) in base.ranks.iter().enumerate() {
                units.push(unit(
                    Kind::Page,
                    first_page + offset,
                    rank_idx,
                    rank_sizes.page_record_bytes(),
                    11,
                    22,
                ));
            }
        }
        for (rank_idx, rank_sizes) in base.ranks.iter().enumerate() {
            units.push(unit(
                Kind::Row,
                0,
                rank_idx,
                rank_sizes.row_record_bytes(),
                33,
                44,
            ));
        }
        base.with_packed(PackedOffer { first_page, units }).unwrap()
    }

    fn scan_default(lock: &DirectoryLock, geometry: &[CacheGeometry]) -> Result<Vec<Scanned>> {
        scan(lock, &IDENTITY, &FINGERPRINT, geometry[0].page_tokens, &rank_sizes(geometry))
    }

    #[test]
    fn parallel_scan_handles_large_mixed_v3_v4_directory_deterministically() {
        let directory = Directory::new("parallel-scan");
        let lock = crate::testing::directory_lock(&directory).unwrap();
        let geometry = geometries().remove(0);

        let mut expected = Vec::new();
        // 100 valid v3 records in 20 chains of length 5
        for chain in 0u64..20 {
            let mut prev = None;
            for step in 1u64..=5 {
                let tokens = (chain * 10 + step) * 64;
                let h = header(&geometry, tokens, prev);
                write_record(&directory, &h, &file_name(&h.key), h.length_with_row());
                expected.push(h);
                prev = Some(tokens);
            }
        }
        // 40 valid v4 packed records in 10 chains of length 4
        for chain in 0u64..10 {
            let mut prev = None;
            for step in 1u64..=4 {
                let tokens = (300 + chain * 10 + step) * 64;
                let h = packed_header(&geometry, tokens, prev);
                let path = directory.join(file_name(&h.key));
                let mut file = File::create(&path).unwrap();
                file.write_all(&h.packed_metadata().unwrap()).unwrap();
                file.set_len(h.length_with_row()).unwrap();
                expected.push(h);
                prev = Some(tokens);
            }
        }
        assert!(expected.len() >= PARALLEL_SCAN_THRESHOLD * 2);

        let mut deleted = Vec::new();
        // 12 .tmp files
        for i in 0u64..12 {
            let path = directory.join(temporary_name(&key(50_000 + i * 64, i as u8)));
            fs::write(&path, b"pending").unwrap();
            deleted.push(path);
        }
        // 10 truncated .ckpt files
        for i in 0u64..10 {
            let h = header(&geometry, (600 + i) * 64, None);
            let path = write_record(&directory, &h, &file_name(&h.key), h.row_segment - 1);
            deleted.push(path);
        }
        // 10 bogus-header .ckpt files
        for i in 0u64..10 {
            let path = directory.join(format!("bogus-{i}.ckpt"));
            fs::write(&path, b"not a valid header").unwrap();
            deleted.push(path);
        }
        // 6 wrong-identity .ckpt files
        for i in 0u64..6 {
            let mut h = header(&geometry, (700 + i) * 64, None);
            h.identity = [9; 32];
            deleted.push(write_record(&directory, &h, &file_name(&h.key), h.length_with_row()));
        }
        // 10 cascading orphans (missing root at 800 * 64)
        for i in 1u64..=10 {
            let h = header(&geometry, (800 + i) * 64, Some((800 + i - 1) * 64));
            deleted.push(write_record(&directory, &h, &file_name(&h.key), h.length_with_row()));
        }
        // Foreign file, subdirectories, and symlinks (dangling and live) must survive untouched.
        let foreign = directory.join("README");
        fs::write(&foreign, b"keep").unwrap();
        let subdir = directory.join("nested.ckpt");
        fs::create_dir(&subdir).unwrap();
        let tmp_subdir = directory.join(".dir.tmp");
        fs::create_dir(&tmp_subdir).unwrap();
        #[cfg(unix)]
        let link = directory.join(file_name(&key(999 * 64, 9)));
        #[cfg(unix)]
        symlink("/nonexistent/target.ckpt", &link).unwrap();
        #[cfg(unix)]
        let live_link = directory.join(file_name(&key(998 * 64, 8)));
        #[cfg(unix)]
        symlink(&foreign, &live_link).unwrap();
        #[cfg(unix)]
        let tmp_link = directory.join(".link.tmp");
        #[cfg(unix)]
        symlink(&foreign, &tmp_link).unwrap();

        expected.sort_by_key(|h| (h.key.consumed_tokens, h.key.digest));
        let expected_names: Vec<_> = expected.iter().map(|h| file_name(&h.key)).collect();

        let records = scan_default(&lock, &geometry).unwrap();
        assert_eq!(names(&records), expected_names);
        assert_eq!(records.iter().filter(|r| r.header.packed.is_some()).count(), 40);
        assert_eq!(records.iter().filter(|r| r.header.packed.is_none()).count(), 100);
        for path in &deleted {
            assert!(!path.exists(), "{} survived parallel scan", path.display());
        }
        assert!(foreign.exists());
        assert!(subdir.is_dir());
        assert!(tmp_subdir.is_dir());
        #[cfg(unix)]
        {
            assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
            assert!(fs::symlink_metadata(&live_link).unwrap().is_symlink());
            assert!(fs::symlink_metadata(&tmp_link).unwrap().is_symlink());
        }

        let again = scan_default(&lock, &geometry).unwrap();
        assert_eq!(again, records);
    }

    #[test]
    #[cfg(unix)]
    fn parallel_scan_preserves_directory_on_unreadable_entry() {
        // SAFETY: `geteuid` has no preconditions.
        if unsafe { libc::geteuid() } == 0 {
            eprintln!("skipping: file modes do not restrict the superuser");
            return;
        }
        let directory = Directory::new("parallel-unreadable");
        let lock = crate::testing::directory_lock(&directory).unwrap();
        let geometry = geometries().remove(0);

        let mut preserved = Vec::new();
        let seed_invalid_siblings = |batch: u64, out: &mut Vec<PathBuf>| {
            for i in 0u64..8 {
                let temp = directory.join(temporary_name(&key(
                    90_000 + batch * 1_000 + i * 64,
                    i as u8,
                )));
                fs::write(&temp, b"pending").unwrap();
                out.push(temp);
                let bogus = directory.join(format!("bogus-unreadable-{batch}-{i}.ckpt"));
                fs::write(&bogus, b"not a valid header").unwrap();
                out.push(bogus);
            }
        };
        for i in 1u64..=35 {
            let h = header(&geometry, i * 64, None);
            preserved.push(write_record(
                &directory,
                &h,
                &file_name(&h.key),
                h.length_with_row(),
            ));
        }
        seed_invalid_siblings(0, &mut preserved);
        let blocked = header(&geometry, 100 * 64, None);
        let blocked_path = write_record(
            &directory,
            &blocked,
            &file_name(&blocked.key),
            blocked.length_with_row(),
        );
        fs::set_permissions(&blocked_path, fs::Permissions::from_mode(0o000)).unwrap();
        preserved.push(blocked_path.clone());
        seed_invalid_siblings(1, &mut preserved);
        for i in 36u64..=70 {
            let h = header(&geometry, i * 64, None);
            preserved.push(write_record(
                &directory,
                &h,
                &file_name(&h.key),
                h.length_with_row(),
            ));
        }

        let error = scan_default(&lock, &geometry).unwrap_err().to_string();
        assert!(error.contains(&file_name(&blocked.key)), "{error}");
        for path in &preserved {
            assert!(
                path.exists(),
                "{} must not be deleted on unreadable scan failure",
                path.display()
            );
        }

        fs::set_permissions(&blocked_path, fs::Permissions::from_mode(0o600)).unwrap();
    }

    #[test]
    fn scan_with_progress_reports_exact_totals_across_empty_serial_and_parallel_scans() {
        struct RecordingObserver {
            starts: std::sync::Mutex<Vec<(String, usize)>>,
            advanced: AtomicUsize,
        }
        impl ScanObserver for RecordingObserver {
            fn start(&self, label: &str, total: usize) {
                self.starts.lock().unwrap().push((label.to_owned(), total));
            }
            fn advance(&self, _label: &str, delta: usize) {
                self.advanced.fetch_add(delta, Ordering::Relaxed);
            }
        }

        let geometry = geometries().remove(0);
        let ranks = rank_sizes(&geometry);

        // Empty directory emits no counted progress bar.
        let empty = Directory::new("progress-empty");
        let lock = crate::testing::directory_lock(&empty).unwrap();
        let obs = RecordingObserver {
            starts: std::sync::Mutex::new(Vec::new()),
            advanced: AtomicUsize::new(0),
        };
        let scanned = scan_with_progress(
            &lock,
            &IDENTITY,
            &FINGERPRINT,
            geometry[0].page_tokens,
            &ranks,
            Some(&obs),
        )
        .unwrap();
        assert!(scanned.is_empty());
        assert!(obs.starts.lock().unwrap().is_empty());
        assert_eq!(obs.advanced.load(Ordering::Relaxed), 0);

        // Both serial (10) and parallel (75 >= 64) directories report exact totals.
        for count in [10usize, 75usize] {
            let dir = Directory::new(&format!("progress-{count}"));
            let lock = crate::testing::directory_lock(&dir).unwrap();
            for i in 1..=count as u64 {
                let h = header(&geometry, i * 64, None);
                write_record(&dir, &h, &file_name(&h.key), h.length_with_row());
            }
            let obs = RecordingObserver {
                starts: std::sync::Mutex::new(Vec::new()),
                advanced: AtomicUsize::new(0),
            };
            let scanned = scan_with_progress(
                &lock,
                &IDENTITY,
                &FINGERPRINT,
                geometry[0].page_tokens,
                &ranks,
                Some(&obs),
            )
            .unwrap();
            assert_eq!(scanned.len(), count);
            assert_eq!(
                *obs.starts.lock().unwrap(),
                vec![("scanning disk records".to_owned(), count)]
            );
            assert_eq!(obs.advanced.load(Ordering::Relaxed), count);
        }
    }

    #[test]
    fn lut_hex_and_names_match_fmt_reference() {
        use std::fmt::Write as _;
        fn ref_hex(bytes: &[u8]) -> String {
            let mut s = String::with_capacity(bytes.len() * 2);
            for b in bytes {
                write!(s, "{b:02x}").unwrap();
            }
            s
        }

        let all_bytes: Vec<u8> = (0u8..=255).collect();
        assert_eq!(hex(&all_bytes), ref_hex(&all_bytes));
        assert_eq!(hex(&[]), "");

        let id = [
            0x00, 0x01, 0x0a, 0x0f, 0x10, 0x7f, 0x80, 0xff, 0xde, 0xad, 0xbe, 0xef, 0x12, 0x34,
            0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
            0x99, 0xaa, 0xbb, 0xcc,
        ];
        let fp = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        assert_eq!(
            directory_name(&id, &fp),
            format!("{}-{}", ref_hex(&id[..8]), ref_hex(&fp))
        );

        for consumed in [0u64, 1, 64, 0x0123_4567_89ab_cdef, u64::MAX] {
            let k = PrefixKey {
                consumed_tokens: consumed,
                digest: fp,
            };
            let ref_file = format!("{consumed:016x}-{}.ckpt", ref_hex(&fp));
            assert_eq!(file_name(&k), ref_file);
            assert_eq!(
                file_name_with_suffix(&k, ".meta"),
                format!("{consumed:016x}-{}.meta", ref_hex(&fp))
            );
            assert_eq!(temporary_name(&k), format!(".{ref_file}.tmp"));
            assert_eq!(parse_file_name(&file_name(&k)), Some(k));
        }
    }

    #[test]
    fn remove_orphans_o_n_matches_fixed_point_oracle_across_chains_trees_cycles_and_duplicates() {
        use std::collections::HashSet;

        fn legacy_remove_orphans(mut records: Vec<Scanned>) -> Vec<Scanned> {
            loop {
                let keys: HashSet<PrefixKey> =
                    records.iter().map(|record| record.header.key).collect();
                let parents: HashSet<PrefixKey> =
                    records.iter().filter_map(|r| r.header.parent).collect();
                let (kept, orphans): (Vec<Scanned>, Vec<Scanned>) =
                    records.into_iter().partition(|record| {
                        (record.row || parents.contains(&record.header.key))
                            && record
                                .header
                                .parent
                                .is_none_or(|parent| keys.contains(&parent))
                    });
                records = kept;
                if orphans.is_empty() {
                    break;
                }
            }
            records
                .sort_by_key(|record| (record.header.key.consumed_tokens, record.header.key.digest));
            records
        }

        let geometry = geometries().remove(0);
        let dir = Directory::new("orphan-oracle");
        let make_scanned = |k: PrefixKey, parent: Option<PrefixKey>, row: bool, tag: &str| {
            let mut h = header(&geometry, k.consumed_tokens.max(64), None);
            h.key = k;
            h.parent = parent;
            // Nonexistent path returns Ok(()) from `remove()` via NotFound.
            Scanned {
                row,
                bytes: h.length(row),
                header: h,
                path: dir.join(format!("nonexistent-{tag}.ckpt")),
                modified: UNIX_EPOCH,
            }
        };

        // 1. Clean forest (zero orphans -> clean fast path)
        let mut clean = Vec::new();
        for c in 0u64..20 {
            let mut prev = None;
            for step in 1u64..=10 {
                let k = key((c * 20 + step) * 64, (c as u8).wrapping_add(step as u8));
                clean.push(make_scanned(k, prev, step == 10 || step % 3 == 0, "clean"));
                prev = Some(k);
            }
        }
        assert_eq!(
            remove_orphans(clean.clone()).unwrap(),
            legacy_remove_orphans(clean)
        );

        // 2. Deep broken chain (missing root, depth 150) + deep page-only tail (depth 150)
        //    + surviving anchored subtree + synthetic cycle + duplicate keys (one row, one page-only).
        let mut mixed = Vec::new();
        // Missing-root chain of depth 150 (all must cascade downward and be pruned)
        let missing_root = key(64, 0xaa);
        let mut prev = missing_root;
        for step in 1u64..=150 {
            let k = key((step + 1) * 64, 0xaa);
            mixed.push(make_scanned(k, Some(prev), true, "down"));
            prev = k;
        }
        // Page-only chain of depth 150 off an anchored root (root survives via row=true; 150 page-only children cascade upward)
        let anchor = key(64, 0xbb);
        mixed.push(make_scanned(anchor, None, true, "anchor"));
        prev = anchor;
        for step in 1u64..=150 {
            let k = key((step + 1) * 64, 0xbb);
            mixed.push(make_scanned(k, Some(prev), false, "up"));
            prev = k;
        }
        // Synthetic 2-cycle of page-only records (both survive in legacy oracle)
        let cyc_a = key(64, 0xcc);
        let cyc_b = key(128, 0xcc);
        mixed.push(make_scanned(cyc_a, Some(cyc_b), false, "cyca"));
        mixed.push(make_scanned(cyc_b, Some(cyc_a), false, "cycb"));
        // Duplicate keys: one has row=true, one has row=false (no children) -> row=false removed, row=true kept
        let dup_k = key(64, 0xdd);
        let dup_child = key(128, 0xdd);
        mixed.push(make_scanned(dup_k, None, true, "dup-row"));
        mixed.push(make_scanned(dup_k, None, false, "dup-norow"));
        mixed.push(make_scanned(dup_child, Some(dup_k), false, "dup-child-leaf"));
        // Duplicate page-only keys sharing a dying child -> both page-only parents must die in wave 2
        let dup_p = key(64, 0xee);
        let dup_c = key(128, 0xee);
        mixed.push(make_scanned(dup_p, None, false, "dupp1"));
        mixed.push(make_scanned(dup_p, None, false, "dupp2"));
        mixed.push(make_scanned(dup_c, Some(dup_p), false, "dupc"));

        // Reversed input order to exercise arbitrary ordering.
        mixed.reverse();
        let expected = legacy_remove_orphans(mixed.clone());
        let got = remove_orphans(mixed).unwrap();
        assert_eq!(got, expected);

        // 3. Deterministic randomized differential oracle over 40 random DAGs.
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for trial in 0u64..40 {
            let count = 64usize;
            let mut recs = Vec::with_capacity(count);
            let mut pool: Vec<PrefixKey> = Vec::with_capacity(count);
            for i in 0..count {
                let k = if i > 0 && next_u64() % 11 == 0 {
                    pool[(next_u64() as usize) % pool.len()]
                } else {
                    PrefixKey {
                        consumed_tokens: ((i as u64) + 1) * 64,
                        digest: [trial as u8, i as u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    }
                };
                let parent = match next_u64() % 5 {
                    0 => None,
                    1 => Some(key(999_999 * 64, 0xff)), // missing parent
                    _ if !pool.is_empty() => Some(pool[(next_u64() as usize) % pool.len()]),
                    _ => None,
                };
                let row = (next_u64() % 3) == 0;
                pool.push(k);
                recs.push(make_scanned(k, parent, row, "rand"));
            }
            let expected = legacy_remove_orphans(recs.clone());
            let got = remove_orphans(recs).unwrap();
            assert_eq!(got, expected, "mismatch on random trial {trial}");
        }
    }

    #[test]
    fn packed_metadata_and_read_metadata_into_reuse_scratch_cleanly() {
        let geometry = geometries().remove(2); // 4-rank DP/TP geometry
        let v3 = header(&geometry, 512, Some(256));
        let v4 = packed_header(&geometry, 512, Some(256));

        let v3_bytes = v3.encode().unwrap().to_vec();
        let v4_meta = v4.packed_metadata().unwrap();
        // Verify single-encode packed_metadata matches encode() + directory_bytes() bit-for-bit.
        let mut expected_v4 = v4.encode().unwrap().to_vec();
        expected_v4.extend(v4.directory_bytes(v4.packed.as_ref().unwrap()));
        assert_eq!(v4_meta, expected_v4);
        assert_eq!(Header::decode(&v4_meta).unwrap(), v4);

        // Reuse one scratch Vec across v3 -> v4 -> v3 reads (testing grow and shrink cleanly).
        let mut scratch = Vec::with_capacity(HEADER_BYTES);
        Header::read_metadata_into(&v3_bytes[..], &mut scratch).unwrap();
        assert_eq!(scratch, v3_bytes);
        assert_eq!(Header::decode(&scratch).unwrap(), v3);

        Header::read_metadata_into(&v4_meta[..], &mut scratch).unwrap();
        assert_eq!(scratch, v4_meta);
        assert_eq!(Header::decode(&scratch).unwrap(), v4);

        Header::read_metadata_into(&v3_bytes[..], &mut scratch).unwrap();
        assert_eq!(scratch, v3_bytes);
        assert_eq!(Header::decode(&scratch).unwrap(), v3);
    }

    #[test]
    #[ignore = "manual release A/B microbenchmark"]
    fn bench_record_scan_orphans_and_names_ab() {
        use std::collections::HashSet;
        use std::fmt::Write as _;
        use std::hint::black_box;
        use std::time::Instant;

        fn legacy_hex(bytes: &[u8]) -> String {
            let mut text = String::with_capacity(bytes.len() * 2);
            for byte in bytes {
                write!(text, "{byte:02x}").unwrap();
            }
            text
        }
        fn legacy_directory_name(identity: &[u8; 32], fingerprint: &[u8; 16]) -> String {
            format!("{}-{}", legacy_hex(&identity[..8]), legacy_hex(fingerprint))
        }
        fn legacy_file_name(key: &PrefixKey) -> String {
            format!("{:016x}-{}.ckpt", key.consumed_tokens, legacy_hex(&key.digest))
        }
        fn legacy_temporary_name(key: &PrefixKey) -> String {
            format!(".{}.tmp", legacy_file_name(key))
        }
        fn legacy_remove_orphans(mut records: Vec<Scanned>) -> Result<Vec<Scanned>> {
            loop {
                let keys: HashSet<PrefixKey> =
                    records.iter().map(|record| record.header.key).collect();
                let parents: HashSet<PrefixKey> =
                    records.iter().filter_map(|r| r.header.parent).collect();
                let (kept, orphans): (Vec<Scanned>, Vec<Scanned>) =
                    records.into_iter().partition(|record| {
                        (record.row || parents.contains(&record.header.key))
                            && record
                                .header
                                .parent
                                .is_none_or(|parent| keys.contains(&parent))
                    });
                records = kept;
                if orphans.is_empty() {
                    break;
                }
                for orphan in &orphans {
                    remove(&orphan.path)?;
                }
            }
            records
                .sort_by_key(|record| (record.header.key.consumed_tokens, record.header.key.digest));
            Ok(records)
        }

        // 1. Naming & hex formatting (100,000 iterations)
        let keys: Vec<PrefixKey> = (0u64..1024)
            .map(|i| PrefixKey {
                consumed_tokens: i * 128 + 64,
                digest: [(i & 0xff) as u8; 16],
            })
            .collect();
        let iters = 100usize;
        let t0 = Instant::now();
        let mut legacy_sum = 0usize;
        for _ in 0..iters {
            for k in &keys {
                legacy_sum += black_box(legacy_file_name(k)).len()
                    + black_box(legacy_temporary_name(k)).len()
                    + black_box(legacy_directory_name(&IDENTITY, &FINGERPRINT)).len();
            }
        }
        let dt_legacy = t0.elapsed();

        let t1 = Instant::now();
        let mut fast_sum = 0usize;
        for _ in 0..iters {
            for k in &keys {
                fast_sum += black_box(file_name(k)).len()
                    + black_box(temporary_name(k)).len()
                    + black_box(directory_name(&IDENTITY, &FINGERPRINT)).len();
            }
        }
        let dt_fast = t1.elapsed();
        assert_eq!(legacy_sum, fast_sum);
        println!(
            "record_names_102k: legacy={:.2} ms fast={:.2} ms speedup={:.2}x",
            dt_legacy.as_secs_f64() * 1e3,
            dt_fast.as_secs_f64() * 1e3,
            dt_legacy.as_secs_f64() / dt_fast.as_secs_f64()
        );

        // 2. remove_orphans: clean 16,384-record forest (startup happy path)
        let geometry = geometries().remove(2);
        let base_h = header(&geometry, 128, None);
        let dir = Directory::new("bench-orphans");
        let dummy_path = dir.join("none.ckpt");
        let make_rec = |k: PrefixKey, parent: Option<PrefixKey>, row: bool| {
            let mut h = base_h.clone();
            h.key = k;
            h.parent = parent;
            Scanned {
                header: h,
                path: dummy_path.clone(),
                row,
                bytes: 4096,
                modified: UNIX_EPOCH,
            }
        };
        let mut clean_forest = Vec::with_capacity(16_384);
        for c in 0u64..1024 {
            let mut prev = None;
            for step in 1u64..=16 {
                let mut d = [0u8; 16];
                d[..8].copy_from_slice(&c.to_le_bytes());
                d[8..].copy_from_slice(&step.to_le_bytes());
                let k = PrefixKey {
                    consumed_tokens: step * 128,
                    digest: d,
                };
                clean_forest.push(make_rec(k, prev, step == 16));
                prev = Some(k);
            }
        }
        let legacy_clean_inputs: Vec<Vec<Scanned>> =
            (0..10).map(|_| clean_forest.clone()).collect();
        let fast_clean_inputs: Vec<Vec<Scanned>> =
            (0..10).map(|_| clean_forest.clone()).collect();
        let mut legacy_clean_outs = Vec::with_capacity(10);
        let t0 = Instant::now();
        for inp in legacy_clean_inputs {
            legacy_clean_outs.push(black_box(legacy_remove_orphans(inp).unwrap()));
        }
        let dt_legacy = t0.elapsed();
        let mut fast_clean_outs = Vec::with_capacity(10);
        let t1 = Instant::now();
        for inp in fast_clean_inputs {
            fast_clean_outs.push(black_box(remove_orphans(inp).unwrap()));
        }
        let dt_fast = t1.elapsed();
        let l_cnt: usize = legacy_clean_outs.iter().map(Vec::len).sum();
        let f_cnt: usize = fast_clean_outs.iter().map(Vec::len).sum();
        assert_eq!(l_cnt, f_cnt);
        drop(legacy_clean_outs);
        drop(fast_clean_outs);
        println!(
            "remove_orphans_clean_16k (10x): legacy={:.2} ms fast={:.2} ms speedup={:.2}x",
            dt_legacy.as_secs_f64() * 1e3,
            dt_fast.as_secs_f64() * 1e3,
            dt_legacy.as_secs_f64() / dt_fast.as_secs_f64()
        );

        // 3. remove_orphans: 4,096 records with 64-deep cascading orphan chains
        let mut cascade = Vec::with_capacity(4_096);
        for c in 0u64..32 {
            // 32 surviving chains of length 64
            let mut prev = None;
            for step in 1u64..=64 {
                let mut d = [0u8; 16];
                d[..8].copy_from_slice(&c.to_le_bytes());
                d[8..].copy_from_slice(&step.to_le_bytes());
                let k = PrefixKey {
                    consumed_tokens: step * 128,
                    digest: d,
                };
                cascade.push(make_rec(k, prev, step == 64));
                prev = Some(k);
            }
        }
        for c in 32u64..64 {
            // 32 broken/page-only chains of length 64 (missing root -> 64 cascade waves)
            let mut d0 = [0u8; 16];
            d0[..8].copy_from_slice(&c.to_le_bytes());
            let mut prev = PrefixKey {
                consumed_tokens: 128,
                digest: d0,
            };
            for step in 2u64..=65 {
                let mut d = [0u8; 16];
                d[..8].copy_from_slice(&c.to_le_bytes());
                d[8..].copy_from_slice(&step.to_le_bytes());
                let k = PrefixKey {
                    consumed_tokens: step * 128,
                    digest: d,
                };
                cascade.push(make_rec(k, Some(prev), true));
                prev = k;
            }
        }
        let legacy_cascade_inputs: Vec<Vec<Scanned>> = (0..5).map(|_| cascade.clone()).collect();
        let fast_cascade_inputs: Vec<Vec<Scanned>> = (0..5).map(|_| cascade.clone()).collect();
        let mut legacy_cascade_outs = Vec::with_capacity(5);
        let t0 = Instant::now();
        for inp in legacy_cascade_inputs {
            legacy_cascade_outs.push(black_box(legacy_remove_orphans(inp).unwrap()));
        }
        let dt_legacy = t0.elapsed();
        let mut fast_cascade_outs = Vec::with_capacity(5);
        let t1 = Instant::now();
        for inp in fast_cascade_inputs {
            fast_cascade_outs.push(black_box(remove_orphans(inp).unwrap()));
        }
        let dt_fast = t1.elapsed();
        let l_cnt: usize = legacy_cascade_outs.iter().map(Vec::len).sum();
        let f_cnt: usize = fast_cascade_outs.iter().map(Vec::len).sum();
        assert_eq!(l_cnt, f_cnt);
        drop(legacy_cascade_outs);
        drop(fast_cascade_outs);
        println!(
            "remove_orphans_cascade_4k_depth64 (5x): legacy={:.2} ms fast={:.2} ms speedup={:.2}x",
            dt_legacy.as_secs_f64() * 1e3,
            dt_fast.as_secs_f64() * 1e3,
            dt_legacy.as_secs_f64() / dt_fast.as_secs_f64()
        );

        // 4. v4 packed_metadata (single directory encode vs double encode)
        let v4 = packed_header(&geometry, 1024, Some(256));
        let t0 = Instant::now();
        let mut l_bytes = 0usize;
        for _ in 0..5_000 {
            let mut out = v4.encode().unwrap().to_vec();
            out.extend(v4.directory_bytes(v4.packed.as_ref().unwrap()));
            l_bytes += black_box(out).len();
        }
        let dt_legacy = t0.elapsed();
        let t1 = Instant::now();
        let mut f_bytes = 0usize;
        for _ in 0..5_000 {
            f_bytes += black_box(v4.packed_metadata().unwrap()).len();
        }
        let dt_fast = t1.elapsed();
        assert_eq!(l_bytes, f_bytes);
        println!(
            "packed_metadata_5k: legacy={:.2} ms fast={:.2} ms speedup={:.2}x",
            dt_legacy.as_secs_f64() * 1e3,
            dt_fast.as_secs_f64() * 1e3,
            dt_legacy.as_secs_f64() / dt_fast.as_secs_f64()
        );
    }

    #[test]
    fn corrupt_large_file_legacy_header_caps_rank_and_plane_reservations() {
        // Construct a 1 MiB whole-file buffer whose legacy v3 header declares absurd
        // `rank_count` / `plane_count` values; decode must reject cleanly without
        // reserving proportionally to the 1 MiB trailing payload.
        let geometry = geometries().remove(0);
        let valid = header(&geometry, 128, None);
        let encoded = valid.encode().unwrap();

        let mut huge_bad_ranks = vec![0u8; 1024 * 1024];
        huge_bad_ranks[..HEADER_BYTES].copy_from_slice(&encoded);
        huge_bad_ranks[173..177].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Header::decode(&huge_bad_ranks).is_err());

        let mut huge_bad_planes = vec![0u8; 1024 * 1024];
        huge_bad_planes[..HEADER_BYTES].copy_from_slice(&encoded);
        huge_bad_planes[173..177].copy_from_slice(&1u32.to_le_bytes());
        huge_bad_planes[177..181].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Header::decode(&huge_bad_planes).is_err());
    }

    #[test]
    fn remove_orphans_mid_wave_error_preserves_exact_legacy_unlink_order() {
        // Build a 2-wave orphan graph where wave 2 contains multiple children whose
        // CSR discovery order (grouped by dying parent) differs from ascending record order,
        // and inject an error on the middle wave-2 unlink to pin exact partial-unlink order.
        let geometry = geometries().remove(0);
        let base_h = header(&geometry, 128, None);
        let k_p1 = key(128, 1);
        let k_p2 = key(128, 2);
        let k_missing = key(128, 99);
        let k_c_a = key(256, 10);
        let k_c_b = key(256, 11);
        let k_c_c = key(256, 12);
        let rec = |name: &str, k: PrefixKey, parent: Option<PrefixKey>, row: bool| {
            let mut h = base_h.clone();
            h.key = k;
            h.parent = parent;
            Scanned {
                header: h,
                path: PathBuf::from(name),
                row,
                bytes: 4096,
                modified: UNIX_EPOCH,
            }
        };
        // Record indices:
        //   0: c_a (parent=p2)      <- wave 2, lowest index (0), discovered via p2 (index 4)
        //   1: p1  (parent=missing) <- wave 1
        //   2: c_b (parent=p1)      <- wave 2, middle index (2), discovered via p1 (index 1)
        //   3: c_c (parent=p2)      <- wave 2, highest index (3), discovered via p2 (index 4)
        //   4: p2  (parent=missing) <- wave 1
        let records = vec![
            rec("0_c_a.ckpt", k_c_a, Some(k_p2), true),
            rec("1_p1.ckpt", k_p1, Some(k_missing), true),
            rec("2_c_b.ckpt", k_c_b, Some(k_p1), true),
            rec("3_c_c.ckpt", k_c_c, Some(k_p2), true),
            rec("4_p2.ckpt", k_p2, Some(k_missing), true),
        ];

        let mut seen = Vec::new();
        let err = remove_orphans_with(records, |path| {
            seen.push(path.to_path_buf());
            if path == Path::new("2_c_b.ckpt") {
                return Err("permission denied".into());
            }
            Ok(())
        })
        .unwrap_err();
        assert!(!err.to_string().is_empty());
        // Wave 1 unlinks indices 1, 4 in ascending order; wave 2 must unlink index 0 before 2
        // (matching legacy surviving-record scan order) and halt at 2 before touching 3.
        assert_eq!(
            seen,
            vec![
                PathBuf::from("1_p1.ckpt"),
                PathBuf::from("4_p2.ckpt"),
                PathBuf::from("0_c_a.ckpt"),
                PathBuf::from("2_c_b.ckpt"),
            ]
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "preencoded_directory must only be supplied for packed (v4) headers")]
    fn non_packed_header_rejects_preencoded_directory_in_debug() {
        let geometry = geometries().remove(0);
        let h = header(&geometry, 128, None);
        let _ = h.encode_version_with_directory(VERSION, Some(&[]));
    }
}
