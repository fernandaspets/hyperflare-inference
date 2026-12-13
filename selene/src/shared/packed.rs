/*
 * SPDX-License-Identifier: Apache-2.0
 */

//! Physical layout of v4 records. The packet payload is opaque to Selene.

use std::collections::HashSet;
use std::hash::{BuildHasher, Hasher};

use super::{
    record::RankSizes,
    wire::packed_unit::{Kind, Representation},
    wire::{CodecCaps, PackedOffer, PackedUnit, RankPlanes},
};
use crate::{Result, geometry::invalid};
use prost::Message;

#[inline]
fn profile_hash_seed() -> u64 {
    use std::collections::hash_map::RandomState;
    use std::sync::OnceLock;
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| RandomState::new().hash_one(0x9E37_79B9_7F4A_7C15u64))
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_profile_bytes(seed: u64, bytes: &[u8]) -> u64 {
    let mut acc = seed ^ (bytes.len() as u64);
    if bytes.len() == 32 {
        let w0 = u64::from_ne_bytes(bytes[0..8].try_into().unwrap());
        let w1 = u64::from_ne_bytes(bytes[8..16].try_into().unwrap());
        let w2 = u64::from_ne_bytes(bytes[16..24].try_into().unwrap());
        let w3 = u64::from_ne_bytes(bytes[24..32].try_into().unwrap());
        acc = mix64(acc ^ w0);
        acc = mix64(acc ^ w1);
        acc = mix64(acc ^ w2);
        return mix64(acc ^ w3);
    }
    let mut chunks = bytes.chunks_exact(8);
    for chunk in chunks.by_ref() {
        let w = u64::from_ne_bytes(chunk.try_into().unwrap());
        acc = mix64(acc ^ w);
    }
    for &b in chunks.remainder() {
        acc = mix64(acc ^ u64::from(b));
    }
    acc
}

#[derive(Clone, Copy)]
struct ProfileBuildHasher(u64);

struct ProfileHasher(u64);

impl Hasher for ProfileHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.0 = hash_profile_bytes(self.0, bytes);
    }
}

impl BuildHasher for ProfileBuildHasher {
    type Hasher = ProfileHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        ProfileHasher(self.0)
    }
}

/// Header version byte for v4 packed records (raw records use `record::VERSION = 3`).
pub const REVISION: u32 = 4;
pub const MAX_DIRECTORY: usize = 2 * 1024 * 1024;
pub const MAX_UNITS: usize = 16384;
pub const MAX_RANKS: usize = 64;

/// Whether a record tail with `pages`, optional `row`, and `ranks` fits within `MAX_UNITS`.
pub(crate) fn fits_units(pages: usize, row: bool, ranks: usize) -> bool {
    pages.saturating_add(usize::from(row)).saturating_mul(ranks) <= MAX_UNITS
}

pub fn raw_reader() -> CodecCaps {
    CodecCaps {
        envelope_revision: REVISION,
        receive_profiles: Vec::new(),
    }
}

pub fn canonical_caps(caps: Option<&CodecCaps>) -> Result<Option<CodecCaps>> {
    let Some(caps) = caps else { return Ok(None) };
    if caps.receive_profiles.len() > 64 || caps.receive_profiles.iter().any(|p| p.len() != 32) {
        return Err(invalid("invalid codec profile set"));
    }
    let mut profiles = caps.receive_profiles.clone();
    profiles.sort_unstable();
    profiles.dedup();
    Ok(Some(CodecCaps {
        envelope_revision: caps.envelope_revision,
        receive_profiles: profiles,
    }))
}

pub fn permits<'a>(
    caps: Option<&CodecCaps>,
    profiles: impl IntoIterator<Item = &'a Vec<u8>>,
) -> bool {
    let Some(c) = caps else {
        return false;
    };
    if c.envelope_revision != REVISION || c.receive_profiles.is_empty() {
        return false;
    }
    let receive = &c.receive_profiles;
    if receive.len() == 1 {
        let allowed = receive[0].as_slice();
        return profiles.into_iter().all(|p| p.as_slice() == allowed);
    }
    let mut last_ok: Option<&[u8]> = None;
    let mut is_sorted: Option<bool> = None;
    for p in profiles {
        let bytes = p.as_slice();
        if last_ok == Some(bytes) {
            continue;
        }
        let matched = if receive.len() > 8 {
            let sorted = *is_sorted.get_or_insert_with(|| {
                receive
                    .windows(2)
                    .all(|w| w[0].as_slice() <= w[1].as_slice())
            });
            if sorted {
                receive
                    .binary_search_by(|r| r.as_slice().cmp(bytes))
                    .is_ok()
            } else {
                receive.iter().any(|r| r.as_slice() == bytes)
            }
        } else {
            receive.iter().any(|r| r.as_slice() == bytes)
        };
        if !matched {
            return false;
        }
        last_ok = Some(bytes);
    }
    true
}

pub fn permits_offer(caps: Option<&CodecCaps>, offer: &PackedOffer) -> bool {
    permits(
        caps,
        offer
            .units
            .iter()
            .filter(|u| u.representation != Representation::Literal as i32)
            .map(|u| &u.profile),
    )
}

pub fn permits_holding(caps: Option<&CodecCaps>, packed: bool, profiles: &[Vec<u8>]) -> bool {
    (!packed && profiles.is_empty()) || permits(caps, profiles)
}

pub fn crc32(bytes: &[u8]) -> u32 {
    crc32fast::hash(bytes)
}

pub fn crc32_chunks(chunks: &[&[u8]]) -> u32 {
    let mut hash = crc32fast::Hasher::new();
    for chunk in chunks {
        hash.update(chunk);
    }
    hash.finalize()
}

/// Directory on disk, protected as one length-delimited blob.
#[derive(Clone, PartialEq, Message)]
pub(crate) struct Directory {
    #[prost(message, repeated, tag = "1")]
    pub ranks: Vec<RankPlanes>,
    #[prost(message, optional, tag = "2")]
    pub offer: Option<PackedOffer>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub(crate) offer: PackedOffer,
    // Offset of each unit, and one end sentinel. Relative to the payload.
    offsets: Vec<u64>,
    // Index of the first unit of each page, then the first row unit.
    pages: Vec<usize>,
}

impl Eq for Layout {}

impl std::hash::Hash for Layout {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // Exhaustive destructures keep Hash aligned with PartialEq whenever
        // fields are added to Layout, PackedOffer, or PackedUnit.
        let Self {
            offer: PackedOffer { first_page, units },
            offsets,
            pages,
        } = self;
        first_page.hash(state);
        units.len().hash(state);
        for PackedUnit {
            kind,
            logical_index,
            stored_rank,
            representation,
            profile,
            original_length,
            stored_length,
            replicas,
            stored_crc,
            original_crc,
            raw_xxh3,
        } in units
        {
            kind.hash(state);
            logical_index.hash(state);
            stored_rank.hash(state);
            representation.hash(state);
            profile.hash(state);
            original_length.hash(state);
            stored_length.hash(state);
            replicas.hash(state);
            stored_crc.hash(state);
            original_crc.hash(state);
            raw_xxh3.hash(state);
        }
        offsets.hash(state);
        pages.hash(state);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Span {
    pub first: u32,
    pub pages: u32,
    pub row: bool,
    pub offset: u64,
    pub length: u64,
}

impl Layout {
    /// Windows contain whole pages. The row is one independent grant, even above the target size.
    pub fn windows(&self, skip: u32, row: bool, max: u64) -> Vec<Span> {
        let page_count = self.page_count();
        let mut i = skip as usize;
        let mut windows =
            Vec::with_capacity(page_count.saturating_sub(i).div_ceil(64) + usize::from(row));
        if i < page_count {
            let mut offset = self.page_offset(i);
            while i < page_count {
                let limit = page_count.min(i + 64);
                let mut end = i + 1;
                let mut end_offset = self.page_offset(end);
                while end < limit {
                    let next_offset = self.page_offset(end + 1);
                    if next_offset - offset > max {
                        break;
                    }
                    end += 1;
                    end_offset = next_offset;
                }
                windows.push(Span {
                    first: i as u32,
                    pages: (end - i) as u32,
                    row: false,
                    offset,
                    length: end_offset - offset,
                });
                i = end;
                offset = end_offset;
            }
        }
        if row {
            let row_bytes = self.row_bytes();
            if row_bytes != 0 {
                windows.push(Span {
                    first: page_count as u32,
                    pages: 0,
                    row: true,
                    offset: self.page_offset(page_count),
                    length: row_bytes,
                });
            }
        }
        windows
    }

    pub fn new(offer: PackedOffer, ranks: &[RankSizes], first: u64, tail: u32) -> Result<Self> {
        let num_ranks = ranks.len();
        if num_ranks == 0
            || num_ranks > MAX_RANKS
            || offer.first_page != first
            || offer.units.is_empty()
            || offer.units.len() > MAX_UNITS
            || tail as usize > offer.units.len()
            || offer.encoded_len() > MAX_DIRECTORY
        {
            return Err(invalid(
                "packed directory exceeds bounds or has the wrong first page",
            ));
        }
        // Geometry from disk is untrusted. Check the padding once and cache per-rank sizes on the
        // stack so the per-unit validation loop does not re-sum plane paddings up to MAX_UNITS×.
        use crate::geometry::padded_bytes;
        let mut rank_page_bytes = [0u64; MAX_RANKS];
        let mut rank_row_bytes = [0u64; MAX_RANKS];
        for (idx, rank) in ranks.iter().enumerate() {
            if rank.planes.is_empty() || rank.row_bytes == 0 {
                return Err(invalid("packed geometry exceeds address space"));
            }
            let Some(row_bytes) = padded_bytes(rank.row_bytes) else {
                return Err(invalid("packed geometry exceeds address space"));
            };
            let mut page_bytes = 0u64;
            for &plane in &rank.planes {
                if plane == 0 {
                    return Err(invalid("packed geometry exceeds address space"));
                }
                let Some(padded) = padded_bytes(plane) else {
                    return Err(invalid("packed geometry exceeds address space"));
                };
                let Some(sum) = page_bytes.checked_add(padded) else {
                    return Err(invalid("packed geometry exceeds address space"));
                };
                page_bytes = sum;
            }
            rank_page_bytes[idx] = page_bytes;
            rank_row_bytes[idx] = row_bytes;
        }
        let end = first
            .checked_add(tail.into())
            .ok_or_else(|| invalid("packed page overflow"))?;
        let full_mask = if num_ranks == 64 {
            u64::MAX
        } else {
            (1u64 << num_ranks) - 1
        };
        let mut offsets = Vec::with_capacity(offer.units.len() + 1);
        offsets.push(0u64);
        let mut pages = Vec::with_capacity(tail as usize + 1);
        let mut total_offset = 0u64;
        let mut i = 0usize;

        let validate_group = |kind: Kind,
                              index: u64,
                              rank_lengths: &[u64],
                              units: &[PackedUnit],
                              i: &mut usize,
                              total_offset: &mut u64,
                              offsets: &mut Vec<u64>|
         -> Result<()> {
            let kind_i32 = kind as i32;
            let mut seen = 0u64;
            let mut previous: Option<u32> = None;
            while let Some(unit) = units
                .get(*i)
                .filter(|u| u.kind == kind_i32 && u.logical_index == index)
            {
                if previous.is_some_and(|p| p >= unit.stored_rank)
                    || unit.stored_length == 0
                    || unit.stored_length > unit.original_length
                    || unit.replicas.len() >= num_ranks
                {
                    return Err(invalid("invalid packed unit order or size"));
                }
                previous = Some(unit.stored_rank);
                match Representation::try_from(unit.representation) {
                    Ok(Representation::Literal)
                        if unit.profile.is_empty()
                            && unit.original_length == unit.stored_length
                            && unit.stored_crc == 0
                            && unit.original_crc == 0 => {}
                    Ok(Representation::Packet)
                        if unit.profile.len() == 32 && unit.raw_xxh3 == 0 => {}
                    _ => return Err(invalid("unknown unit representation or checksum domain")),
                }
                let stored = unit.stored_rank;
                let stored_len = *rank_lengths
                    .get(stored as usize)
                    .ok_or_else(|| invalid("packed unit rank"))?;
                let stored_bit = 1u64 << stored;
                if seen & stored_bit != 0 || stored_len != unit.original_length {
                    return Err(invalid("packed unit geometry or replica"));
                }
                seen |= stored_bit;
                if !unit.replicas.is_empty() {
                    let mut last = stored;
                    for &rank in &unit.replicas {
                        let length = *rank_lengths
                            .get(rank as usize)
                            .ok_or_else(|| invalid("packed unit rank"))?;
                        let bit = 1u64 << rank;
                        if last >= rank || seen & bit != 0 || length != unit.original_length {
                            return Err(invalid("packed unit geometry or replica"));
                        }
                        last = rank;
                        seen |= bit;
                    }
                }
                let next = total_offset
                    .checked_add(unit.stored_length)
                    .ok_or_else(|| invalid("packed length overflow"))?;
                *total_offset = next;
                offsets.push(next);
                *i += 1;
            }
            if seen != full_mask {
                return Err(invalid("incomplete packed rank coverage"));
            }
            Ok(())
        };

        let page_lengths = &rank_page_bytes[..num_ranks];
        for page in first..end {
            pages.push(i);
            validate_group(
                Kind::Page,
                page,
                page_lengths,
                &offer.units,
                &mut i,
                &mut total_offset,
                &mut offsets,
            )?;
        }
        pages.push(i);
        if i != offer.units.len() {
            validate_group(
                Kind::Row,
                0,
                &rank_row_bytes[..num_ranks],
                &offer.units,
                &mut i,
                &mut total_offset,
                &mut offsets,
            )?;
        }
        if i != offer.units.len() {
            return Err(invalid("unexpected trailing packed units"));
        }
        Ok(Self {
            offer,
            offsets,
            pages,
        })
    }

    pub fn offer(&self) -> &PackedOffer {
        &self.offer
    }
    pub fn physical_bytes(&self) -> u64 {
        *self.offsets.last().unwrap()
    }
    pub fn page_offset(&self, local: usize) -> u64 {
        self.offsets[self.pages[local]]
    }
    pub fn page_count(&self) -> usize {
        self.pages.len() - 1
    }
    pub fn row_bytes(&self) -> u64 {
        self.physical_bytes() - self.page_offset(self.page_count())
    }
    pub fn units(&self, first: usize, pages: usize, row: bool) -> Option<&[PackedUnit]> {
        let tail = self.page_count();
        let first = if pages == 0 && row { tail } else { first };
        let end = first.checked_add(pages)?;
        if end > tail || (row && end != tail) {
            return None;
        }
        let stop = if row {
            self.offer.units.len()
        } else {
            self.pages[end]
        };
        self.offer.units.get(self.pages[first]..stop)
    }
    pub fn required_profiles(&self, row: bool) -> Vec<Vec<u8>> {
        const SMALL_CAP: usize = 4;
        const TABLE_SLOTS: usize = 32;
        const TABLE_MASK: usize = TABLE_SLOTS - 1;
        const TABLE_MAX_LEN: usize = 16;

        enum Dedup<'a> {
            Small {
                items: [&'a [u8]; SMALL_CAP],
                len: usize,
            },
            StackTable {
                seed: u64,
                slots: [Option<&'a [u8]>; TABLE_SLOTS],
                items: [&'a [u8]; TABLE_MAX_LEN],
                len: usize,
            },
            HeapSet(HashSet<&'a [u8], ProfileBuildHasher>),
        }

        #[inline]
        fn stack_table_insert<'a>(
            seed: u64,
            slots: &mut [Option<&'a [u8]>; TABLE_SLOTS],
            prof: &'a [u8],
        ) -> bool {
            let mut idx = (hash_profile_bytes(seed, prof) as usize) & TABLE_MASK;
            loop {
                match slots[idx] {
                    None => {
                        slots[idx] = Some(prof);
                        return true;
                    }
                    Some(existing) if existing == prof => return false,
                    Some(_) => idx = (idx + 1) & TABLE_MASK,
                }
            }
        }

        let units = self.units(0, self.page_count(), row).unwrap();
        let mut dedup = Dedup::Small {
            items: [&[]; SMALL_CAP],
            len: 0,
        };
        let mut last: Option<&[u8]> = None;
        for unit in units {
            if unit.representation != Representation::Packet as i32 {
                continue;
            }
            let prof = unit.profile.as_slice();
            if last == Some(prof) {
                continue;
            }
            last = Some(prof);
            match &mut dedup {
                Dedup::Small { items, len } => {
                    if items[..*len].contains(&prof) {
                        continue;
                    }
                    if *len < SMALL_CAP {
                        items[*len] = prof;
                        *len += 1;
                    } else {
                        let seed = profile_hash_seed();
                        let mut slots = [None; TABLE_SLOTS];
                        let mut table_items: [&[u8]; TABLE_MAX_LEN] = [&[]; TABLE_MAX_LEN];
                        for (i, &existing) in items.iter().enumerate() {
                            stack_table_insert(seed, &mut slots, existing);
                            table_items[i] = existing;
                        }
                        stack_table_insert(seed, &mut slots, prof);
                        table_items[SMALL_CAP] = prof;
                        dedup = Dedup::StackTable {
                            seed,
                            slots,
                            items: table_items,
                            len: SMALL_CAP + 1,
                        };
                    }
                }
                Dedup::StackTable {
                    seed,
                    slots,
                    items,
                    len,
                } => {
                    if !stack_table_insert(*seed, slots, prof) {
                        continue;
                    }
                    if *len < TABLE_MAX_LEN {
                        items[*len] = prof;
                        *len += 1;
                    } else {
                        let mut set =
                            HashSet::with_capacity_and_hasher(32, ProfileBuildHasher(*seed));
                        for &existing in items.iter() {
                            set.insert(existing);
                        }
                        set.insert(prof);
                        dedup = Dedup::HeapSet(set);
                    }
                }
                Dedup::HeapSet(set) => {
                    set.insert(prof);
                }
            }
        }
        match dedup {
            Dedup::Small { mut items, len } => {
                let slice = &mut items[..len];
                if slice.len() > 1 {
                    slice.sort_unstable();
                }
                let mut out = Vec::with_capacity(slice.len());
                for &prof in slice.iter() {
                    out.push(prof.to_vec());
                }
                out
            }
            Dedup::StackTable { mut items, len, .. } => {
                let slice = &mut items[..len];
                slice.sort_unstable();
                let mut out = Vec::with_capacity(slice.len());
                for &prof in slice.iter() {
                    out.push(prof.to_vec());
                }
                out
            }
            Dedup::HeapSet(set) => {
                let mut sorted: Vec<&[u8]> = set.into_iter().collect();
                sorted.sort_unstable();
                let mut out = Vec::with_capacity(sorted.len());
                for prof in sorted {
                    out.push(prof.to_vec());
                }
                out
            }
        }
    }
}

/// Authenticate the presented grant against the pinned selection before consuming it.
#[cfg(any(test, feature = "test-support"))]
pub fn verify_window(
    expected: &[PackedUnit],
    manifest: &super::wire::PackedWindow,
    bytes: &[u8],
) -> Result<()> {
    if expected != manifest.units {
        return Err(invalid("packed window differs from the pinned selection"));
    }
    verify_units(expected, bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Checksum {
    Stored,
    Original,
}

impl std::fmt::Display for Checksum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Stored => "stored codec checksum mismatch",
            Self::Original => "original codec checksum mismatch",
        })
    }
}

impl std::error::Error for Checksum {}

// Check before handing the bytes to a decoder, including on shared-memory reads.
pub fn verify_units(units: &[PackedUnit], bytes: &[u8]) -> Result<()> {
    let mut rest = bytes;
    for unit in units {
        let n = usize::try_from(unit.stored_length).map_err(|_| invalid("packed unit length"))?;
        let (data, tail) = rest
            .split_at_checked(n)
            .ok_or_else(|| invalid("short packed window"))?;
        let valid = match Representation::try_from(unit.representation) {
            Ok(Representation::Literal) => super::record::checksum(data) == unit.raw_xxh3,
            Ok(Representation::Packet) => crc32(data) == unit.stored_crc,
            _ => false,
        };
        if !valid {
            return Err(crate::Error::carrying(Checksum::Stored));
        }
        rest = tail;
    }
    if !rest.is_empty() {
        return Err(invalid("extra packed window bytes"));
    }
    Ok(())
}

/// Select the rank's units while retaining their offsets in the shared extent.
pub fn leg_units(
    window: &super::wire::PackedWindow,
    rank: Option<u32>,
) -> impl Iterator<Item = (u64, &PackedUnit)> {
    window
        .units
        .iter()
        .scan(0u64, |offset, u| {
            let at = *offset;
            *offset = at.checked_add(u.stored_length)?;
            Some((at, u))
        })
        .filter(move |(_, u)| rank.is_none_or(|r| r == u.stored_rank || u.replicas.contains(&r)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::wire::PackedWindow;

    fn unit(rank: u32, data: &[u8], replicas: Vec<u32>) -> PackedUnit {
        PackedUnit {
            stored_rank: rank,
            replicas,
            representation: 1,
            profile: vec![4; 32],
            original_length: 4096,
            stored_length: data.len() as u64,
            stored_crc: crc32(data),
            original_crc: 7,
            ..Default::default()
        }
    }

    #[test]
    fn replica_legs_read_the_owner_bytes() {
        let a = unit(0, b"aaa", vec![2]);
        let b = unit(1, b"bb", vec![]);
        let window = PackedWindow { units: vec![a, b] };
        let ranks = vec![
            RankSizes {
                planes: vec![4096],
                row_bytes: 1
            };
            3
        ];
        let offer = PackedOffer {
            first_page: 0,
            units: window.units.clone(),
        };
        Layout::new(offer, &ranks, 0, 1).unwrap();
        for (rank, expected) in [
            (None, vec![(0, 3), (3, 2)]),
            (Some(1), vec![(3, 2)]),
            (Some(2), vec![(0, 3)]),
            (Some(0), vec![(0, 3)]),
        ] {
            let spans: Vec<_> = leg_units(&window, rank)
                .map(|(at, u)| (at, u.stored_length))
                .collect();
            assert_eq!(spans, expected);
        }
    }

    #[test]
    fn packed_receive_checks_selection_length_and_stored_crc() {
        let expected = vec![unit(0, b"abc", vec![])];
        let window = PackedWindow {
            units: expected.clone(),
        };
        let mut mutated = window.clone();
        mutated.units[0].original_crc ^= 1;
        assert!(verify_window(&expected, &mutated, b"abc").is_err());
        assert!(verify_window(&expected, &window, b"abd").is_err());
        assert!(verify_window(&expected, &window, b"ab").is_err());
        assert!(verify_window(&expected, &window, b"abcd").is_err());
        verify_window(&expected, &window, b"abc").unwrap();
    }

    #[test]
    fn a_raw_only_receiver_or_missing_ack_cannot_receive_a_packet() {
        let literal = PackedOffer {
            units: vec![PackedUnit::default()],
            ..Default::default()
        };
        assert!(!permits_offer(Some(&raw_reader()), &literal));
        let need = vec![vec![9; 32]];
        assert!(!permits(None, &need));
        assert!(!permits(Some(&raw_reader()), &need));
        let mut caps = CodecCaps {
            envelope_revision: 4,
            receive_profiles: vec![vec![9; 32], vec![5; 32], vec![9; 32]],
        };
        let negotiated_caps = canonical_caps(Some(&caps)).unwrap().unwrap();
        assert_eq!(
            negotiated_caps.receive_profiles,
            vec![vec![5; 32], vec![9; 32]]
        );
        assert!(permits(Some(&negotiated_caps), &need));
        assert!(permits_offer(Some(&negotiated_caps), &literal));
        caps.receive_profiles[1].pop();
        assert!(canonical_caps(Some(&caps)).is_err());
    }

    #[test]
    fn fits_units_enforces_max_units_boundary() {
        // TP4: 4,095 pages + 1 row = 4,096 * 4 = 16,384 (fits); 4,096 pages + 1 row = 16,388 (exceeds).
        assert!(fits_units(4095, true, 4));
        assert!(!fits_units(4096, true, 4));
        assert!(fits_units(4096, false, 4));
        assert!(!fits_units(4097, false, 4));
        assert!(!fits_units(usize::MAX, true, 4));
    }

    fn reference_permits<'a>(
        caps: Option<&CodecCaps>,
        profiles: impl IntoIterator<Item = &'a Vec<u8>>,
    ) -> bool {
        caps.is_some_and(|c| {
            c.envelope_revision == REVISION
                && !c.receive_profiles.is_empty()
                && profiles.into_iter().all(|p| c.receive_profiles.contains(p))
        })
    }

    fn reference_layout_new(
        offer: PackedOffer,
        ranks: &[RankSizes],
        first: u64,
        tail: u32,
    ) -> Result<Layout> {
        if ranks.is_empty()
            || ranks.len() > MAX_RANKS
            || offer.first_page != first
            || offer.units.is_empty()
            || offer.units.len() > MAX_UNITS
            || tail as usize > offer.units.len()
            || offer.encoded_len() > MAX_DIRECTORY
        {
            return Err(invalid(
                "packed directory exceeds bounds or has the wrong first page",
            ));
        }
        use crate::geometry::padded_bytes;
        for rank in ranks {
            if rank.planes.is_empty()
                || rank.planes.contains(&0)
                || rank.row_bytes == 0
                || padded_bytes(rank.row_bytes).is_none()
                || rank
                    .planes
                    .iter()
                    .try_fold(0u64, |n, &p| n.checked_add(padded_bytes(p)?))
                    .is_none()
            {
                return Err(invalid("packed geometry exceeds address space"));
            }
        }
        let end = first
            .checked_add(tail.into())
            .ok_or_else(|| invalid("packed page overflow"))?;
        let mut offsets = vec![0u64];
        let mut pages = Vec::new();
        let mut i = 0;
        for (kind, index) in (first..end)
            .map(|p| (Kind::Page, p))
            .chain(std::iter::once((Kind::Row, 0)))
        {
            pages.push(i);
            if kind == Kind::Row && i == offer.units.len() {
                break;
            }
            let mut seen = 0u64;
            let mut previous = None;
            while let Some(unit) = offer
                .units
                .get(i)
                .filter(|u| u.kind == kind as i32 && u.logical_index == index)
            {
                if previous.is_some_and(|p| p >= unit.stored_rank)
                    || unit.stored_length == 0
                    || unit.stored_length > unit.original_length
                    || unit.replicas.len() >= ranks.len()
                {
                    return Err(invalid("invalid packed unit order or size"));
                }
                previous = Some(unit.stored_rank);
                match Representation::try_from(unit.representation) {
                    Ok(Representation::Literal)
                        if unit.profile.is_empty()
                            && unit.original_length == unit.stored_length
                            && unit.stored_crc == 0
                            && unit.original_crc == 0 => {}
                    Ok(Representation::Packet)
                        if unit.profile.len() == 32 && unit.raw_xxh3 == 0 => {}
                    _ => return Err(invalid("unknown unit representation or checksum domain")),
                }
                let mut last = None;
                for rank in std::iter::once(&unit.stored_rank)
                    .chain(&unit.replicas)
                    .copied()
                {
                    let geometry = ranks
                        .get(rank as usize)
                        .ok_or_else(|| invalid("packed unit rank"))?;
                    let length = if kind == Kind::Page {
                        geometry.page_record_bytes()
                    } else {
                        geometry.row_record_bytes()
                    };
                    if last.is_some_and(|r| r >= rank)
                        || seen & (1u64 << rank) != 0
                        || length != unit.original_length
                    {
                        return Err(invalid("packed unit geometry or replica"));
                    }
                    last = Some(rank);
                    seen |= 1u64 << rank;
                }
                let next = offsets
                    .last()
                    .unwrap()
                    .checked_add(unit.stored_length)
                    .ok_or_else(|| invalid("packed length overflow"))?;
                offsets.push(next);
                i += 1;
            }
            if seen.count_ones() as usize != ranks.len() {
                return Err(invalid("incomplete packed rank coverage"));
            }
        }
        if i != offer.units.len() {
            return Err(invalid("unexpected trailing packed units"));
        }
        Ok(Layout {
            offer,
            offsets,
            pages,
        })
    }

    fn reference_required_profiles(layout: &Layout, row: bool) -> Vec<Vec<u8>> {
        let mut profiles: Vec<_> = layout
            .units(0, layout.page_count(), row)
            .unwrap()
            .iter()
            .filter(|u| u.representation == Representation::Packet as i32)
            .map(|u| u.profile.clone())
            .collect();
        profiles.sort_unstable();
        profiles.dedup();
        profiles
    }

    fn reference_windows(layout: &Layout, skip: u32, row: bool, max: u64) -> Vec<Span> {
        let mut windows = Vec::new();
        let mut i = skip as usize;
        while i < layout.page_count() {
            let mut end = i + 1;
            let offset = layout.page_offset(i);
            while end < layout.page_count()
                && end - i < 64
                && layout.page_offset(end + 1) - offset <= max
            {
                end += 1;
            }
            windows.push(Span {
                first: i as u32,
                pages: (end - i) as u32,
                row: false,
                offset,
                length: layout.page_offset(end) - offset,
            });
            i = end;
        }
        if row && layout.row_bytes() != 0 {
            windows.push(Span {
                first: layout.page_count() as u32,
                pages: 0,
                row: true,
                offset: layout.page_offset(layout.page_count()),
                length: layout.row_bytes(),
            });
        }
        windows
    }

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn make_profile(id: u8) -> Vec<u8> {
        let mut p = vec![id.wrapping_mul(37); 32];
        p[0] = id;
        p[31] = !id;
        p
    }

    #[test]
    fn optimized_layout_profiles_permits_and_windows_match_reference_oracle() {
        let mut rng = 0x5E1E_AE00_C0DE_0001u64;

        // 1. Valid layouts across 1, 2, 4, 8, and 64 ranks (MAX_RANKS full_mask = u64::MAX),
        //    tail == 0 (row-only), rowless, replicas, literal/packet mix, and 0..=20 profiles
        //    (covering inline 0..=8 and BTreeSet overflow 9+).
        for &(num_ranks, tail, has_row, num_profiles, use_replicas) in &[
            (1usize, 0u32, true, 1usize, false),
            (1, 5, false, 0, false),
            (2, 16, true, 2, true),
            (4, 70, true, 1, false),
            (4, 70, true, 8, true),
            (4, 70, true, 9, false),
            (4, 140, false, 16, true),
            (8, 20, true, 20, true),
            (64, 3, true, 12, false),
            (64, 2, false, 4, true),
        ] {
            let ranks: Vec<RankSizes> = (0..num_ranks)
                .map(|r| RankSizes {
                    planes: vec![4096 * (1 + (r as u64 % 3)); 1 + (r % 4)],
                    row_bytes: 4096 * (1 + (r as u64 % 2)),
                })
                .collect();
            let first = (splitmix64(&mut rng) % 100) as u64;
            let profiles: Vec<Vec<u8>> = (0..num_profiles).map(|i| make_profile(i as u8)).collect();

            let mut units = Vec::new();
            let mut push_group = |kind: Kind, index: u64| {
                let mut r = 0usize;
                while r < num_ranks {
                    let orig = if kind == Kind::Page {
                        ranks[r].page_record_bytes()
                    } else {
                        ranks[r].row_record_bytes()
                    };
                    let mut replicas = Vec::new();
                    if use_replicas && r + 1 < num_ranks {
                        let next_orig = if kind == Kind::Page {
                            ranks[r + 1].page_record_bytes()
                        } else {
                            ranks[r + 1].row_record_bytes()
                        };
                        if next_orig == orig && (splitmix64(&mut rng) & 1) == 0 {
                            replicas.push((r + 1) as u32);
                        }
                    }
                    let is_packet = num_profiles > 0 && (splitmix64(&mut rng) % 5) != 0;
                    let (representation, profile, stored_length, raw_xxh3, stored_crc) =
                        if is_packet {
                            let p =
                                profiles[(splitmix64(&mut rng) as usize) % num_profiles].clone();
                            let len = 1 + (splitmix64(&mut rng) % orig);
                            (Representation::Packet as i32, p, len, 0, 1234)
                        } else {
                            (Representation::Literal as i32, Vec::new(), orig, 5678, 0)
                        };
                    units.push(PackedUnit {
                        kind: kind as i32,
                        logical_index: index,
                        stored_rank: r as u32,
                        replicas: replicas.clone(),
                        representation,
                        profile,
                        original_length: orig,
                        stored_length,
                        stored_crc,
                        original_crc: 0,
                        raw_xxh3,
                    });
                    r += 1 + replicas.len();
                }
            };
            for page in first..first + u64::from(tail) {
                push_group(Kind::Page, page);
            }
            if has_row {
                push_group(Kind::Row, 0);
            }
            let offer = PackedOffer {
                first_page: first,
                units,
            };

            let got = Layout::new(offer.clone(), &ranks, first, tail).unwrap();
            let exp = reference_layout_new(offer.clone(), &ranks, first, tail).unwrap();
            assert_eq!(got, exp);

            for row_flag in [false, true] {
                assert_eq!(
                    got.required_profiles(row_flag),
                    reference_required_profiles(&exp, row_flag)
                );
            }

            for &skip in &[0u32, 1, tail / 2, tail.saturating_sub(1), tail, tail + 3] {
                for row_flag in [false, true] {
                    for &max in &[0u64, 1, 4096, 32_768, 1 << 20, u64::MAX] {
                        assert_eq!(
                            got.windows(skip, row_flag, max),
                            reference_windows(&exp, skip, row_flag, max)
                        );
                    }
                }
            }

            // Exercise permits / permits_offer with None, empty, 1, 4, 12 sorted, 12 unsorted,
            // missing-one, and wrong-revision caps.
            let mut caps_variants: Vec<Option<CodecCaps>> = vec![
                None,
                Some(raw_reader()),
                Some(CodecCaps {
                    envelope_revision: REVISION + 1,
                    receive_profiles: profiles.clone(),
                }),
                Some(CodecCaps {
                    envelope_revision: REVISION,
                    receive_profiles: profiles.iter().take(1).cloned().collect(),
                }),
                Some(CodecCaps {
                    envelope_revision: REVISION,
                    receive_profiles: profiles.iter().rev().cloned().collect(),
                }),
            ];
            let mut sorted_extra = profiles.clone();
            for extra in 100u8..112 {
                sorted_extra.push(make_profile(extra));
            }
            sorted_extra.sort_unstable();
            caps_variants.push(Some(CodecCaps {
                envelope_revision: REVISION,
                receive_profiles: sorted_extra.clone(),
            }));
            if !sorted_extra.is_empty() {
                let mut unsorted_missing = sorted_extra.clone();
                unsorted_missing.reverse();
                unsorted_missing.retain(|p| p != profiles.first().unwrap_or(p));
                caps_variants.push(Some(CodecCaps {
                    envelope_revision: REVISION,
                    receive_profiles: unsorted_missing,
                }));
            }
            for caps in &caps_variants {
                let c = caps.as_ref();
                assert_eq!(permits_offer(c, &offer), {
                    reference_permits(
                        c,
                        offer
                            .units
                            .iter()
                            .filter(|u| u.representation != Representation::Literal as i32)
                            .map(|u| &u.profile),
                    )
                });
                assert_eq!(permits(c, &profiles), reference_permits(c, &profiles));
            }
        }

        // 2. Error-path parity between Layout::new and reference_layout_new.
        let base_ranks = vec![
            RankSizes {
                planes: vec![4096],
                row_bytes: 4096,
            };
            2
        ];
        let base_units = vec![
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: 0,
                stored_rank: 0,
                replicas: Vec::new(),
                representation: Representation::Packet as i32,
                profile: make_profile(1),
                original_length: 4096,
                stored_length: 1024,
                stored_crc: 1,
                original_crc: 2,
                raw_xxh3: 0,
            },
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: 0,
                stored_rank: 1,
                replicas: Vec::new(),
                representation: Representation::Packet as i32,
                profile: make_profile(1),
                original_length: 4096,
                stored_length: 1024,
                stored_crc: 1,
                original_crc: 2,
                raw_xxh3: 0,
            },
        ];
        let base_offer = PackedOffer {
            first_page: 0,
            units: base_units.clone(),
        };
        let mut bad_cases: Vec<(PackedOffer, Vec<RankSizes>, u64, u32)> = vec![
            (base_offer.clone(), Vec::new(), 0, 1),
            (
                base_offer.clone(),
                vec![
                    RankSizes {
                        planes: vec![0],
                        row_bytes: 4096,
                    };
                    2
                ],
                0,
                1,
            ),
            (
                base_offer.clone(),
                vec![
                    RankSizes {
                        planes: vec![u64::MAX],
                        row_bytes: 4096,
                    };
                    2
                ],
                0,
                1,
            ),
            (
                base_offer.clone(),
                vec![
                    RankSizes {
                        planes: vec![4096],
                        row_bytes: 0,
                    };
                    2
                ],
                0,
                1,
            ),
            (
                PackedOffer {
                    first_page: 1,
                    units: base_units.clone(),
                },
                base_ranks.clone(),
                0,
                1,
            ),
            (
                PackedOffer {
                    first_page: 0,
                    units: vec![base_units[0].clone()],
                },
                base_ranks.clone(),
                0,
                1,
            ),
        ];
        // Duplicate / out-of-order stored_rank, invalid rank, bad replica order, wrong orig length,
        // trailing unit, and invalid representation.
        let mut dup_rank = base_units.clone();
        dup_rank[1].stored_rank = 0;
        bad_cases.push((
            PackedOffer {
                first_page: 0,
                units: dup_rank,
            },
            base_ranks.clone(),
            0,
            1,
        ));
        let mut oob_rank = base_units.clone();
        oob_rank[1].stored_rank = 2;
        bad_cases.push((
            PackedOffer {
                first_page: 0,
                units: oob_rank,
            },
            base_ranks.clone(),
            0,
            1,
        ));
        let mut bad_rep = vec![base_units[0].clone()];
        bad_rep[0].stored_rank = 1;
        bad_rep[0].replicas = vec![0];
        bad_cases.push((
            PackedOffer {
                first_page: 0,
                units: bad_rep,
            },
            base_ranks.clone(),
            0,
            1,
        ));
        let mut bad_orig = base_units.clone();
        bad_orig[0].original_length = 8192;
        bad_cases.push((
            PackedOffer {
                first_page: 0,
                units: bad_orig,
            },
            base_ranks.clone(),
            0,
            1,
        ));
        let mut trailing = base_units.clone();
        trailing.push(PackedUnit {
            kind: Kind::Page as i32,
            logical_index: 99,
            ..base_units[0].clone()
        });
        bad_cases.push((
            PackedOffer {
                first_page: 0,
                units: trailing,
            },
            base_ranks.clone(),
            0,
            1,
        ));
        let mut bad_repr = base_units.clone();
        bad_repr[0].representation = 99;
        bad_cases.push((
            PackedOffer {
                first_page: 0,
                units: bad_repr,
            },
            base_ranks.clone(),
            0,
            1,
        ));
        for (offer, ranks, first, tail) in bad_cases {
            let got = Layout::new(offer.clone(), &ranks, first, tail).unwrap_err();
            let exp = reference_layout_new(offer, &ranks, first, tail).unwrap_err();
            assert_eq!(got.to_string(), exp.to_string());
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark for shared::packed A/B"]
    fn bench_packed_layout_profiles_permits_windows_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let num_ranks = 4usize;
        let tail_pages = 1024u32;
        let ranks: Vec<RankSizes> = (0..num_ranks)
            .map(|_| RankSizes {
                planes: vec![16_384; 80],
                row_bytes: 65_536,
            })
            .collect();
        let page_orig = ranks[0].page_record_bytes();
        let row_orig = ranks[0].row_record_bytes();

        let make_offer = |distinct_profiles: usize| -> PackedOffer {
            let profiles: Vec<Vec<u8>> = (0..distinct_profiles)
                .map(|i| {
                    let mut p = vec![0xA0u8; 32];
                    p[0] = (i as u8).wrapping_mul(17).wrapping_add(1);
                    p[31] = i as u8;
                    p
                })
                .collect();
            let mut units = Vec::with_capacity((tail_pages as usize + 1) * num_ranks);
            for page in 0..u64::from(tail_pages) {
                for r in 0..num_ranks as u32 {
                    let prof = &profiles[((page as usize) / 64) % distinct_profiles];
                    units.push(PackedUnit {
                        kind: Kind::Page as i32,
                        logical_index: page,
                        stored_rank: r,
                        replicas: Vec::new(),
                        representation: Representation::Packet as i32,
                        profile: prof.clone(),
                        original_length: page_orig,
                        stored_length: 120_000 + (page % 4096),
                        stored_crc: 0x1234_5678,
                        original_crc: 0x8765_4321,
                        raw_xxh3: 0,
                    });
                }
            }
            for r in 0..num_ranks as u32 {
                units.push(PackedUnit {
                    kind: Kind::Row as i32,
                    logical_index: 0,
                    stored_rank: r,
                    replicas: Vec::new(),
                    representation: Representation::Packet as i32,
                    profile: profiles[0].clone(),
                    original_length: row_orig,
                    stored_length: 32_768,
                    stored_crc: 0x1234_5678,
                    original_crc: 0x8765_4321,
                    raw_xxh3: 0,
                });
            }
            PackedOffer {
                first_page: 0,
                units,
            }
        };

        let offer_1p = make_offer(1);
        let offer_4p = make_offer(4);
        let layout_1p = Layout::new(offer_1p.clone(), &ranks, 0, tail_pages).unwrap();
        let layout_4p = Layout::new(offer_4p.clone(), &ranks, 0, tail_pages).unwrap();
        let mut caps_16 = CodecCaps {
            envelope_revision: REVISION,
            receive_profiles: (0..16)
                .map(|i| {
                    let mut p = vec![0xA0u8; 32];
                    p[0] = (i as u8).wrapping_mul(17).wrapping_add(1);
                    p[31] = i as u8;
                    p
                })
                .collect(),
        };
        caps_16 = canonical_caps(Some(&caps_16)).unwrap().unwrap();
        let caps_1 = CodecCaps {
            envelope_revision: REVISION,
            receive_profiles: vec![offer_1p.units[0].profile.clone()],
        };

        // 1. Layout::new (4,100 units, 80 planes/rank, 4 ranks)
        let offers: Vec<PackedOffer> = (0..200).map(|_| offer_1p.clone()).collect();
        let mut chk_layout = 0u64;
        let t0 = Instant::now();
        for offer in offers {
            let l = Layout::new(black_box(offer), black_box(&ranks), 0, tail_pages).unwrap();
            chk_layout = chk_layout.wrapping_add(l.physical_bytes());
        }
        let layout_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // 2. required_profiles (1-profile & 4-profile, 4,100 units)
        let mut chk_prof = 0usize;
        let t1 = Instant::now();
        for _ in 0..1000 {
            let p1 = black_box(&layout_1p).required_profiles(true);
            let p4 = black_box(&layout_4p).required_profiles(true);
            chk_prof = chk_prof.wrapping_add(p1.len() + p4.len() * 17 + usize::from(p4[0][0]));
        }
        let prof_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // 3. permits_offer (16-profile caps + 1-profile caps on 4,100 units)
        let mut chk_perm = 0usize;
        let t2 = Instant::now();
        for _ in 0..2000 {
            chk_perm += usize::from(permits_offer(
                Some(black_box(&caps_16)),
                black_box(&offer_4p),
            ));
            chk_perm += usize::from(permits_offer(
                Some(black_box(&caps_1)),
                black_box(&offer_1p),
            ));
        }
        let perm_ms = t2.elapsed().as_secs_f64() * 1000.0;

        // 4. Layout::windows (1,024 pages + row)
        let mut chk_win = 0u64;
        let t3 = Instant::now();
        for _ in 0..20_000 {
            let w = black_box(&layout_1p).windows(0, true, 8 << 20);
            chk_win = chk_win.wrapping_add(w.len() as u64 + w.last().unwrap().length);
        }
        let win_ms = t3.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "PACKED_BENCH layout_ms={layout_ms:.3} prof_ms={prof_ms:.3} perm_ms={perm_ms:.3} win_ms={win_ms:.3} chk=({chk_layout},{chk_prof},{chk_perm},{chk_win})"
        );
    }

    #[test]
    fn required_profiles_matches_reference_across_inline_and_overflow_cardinalities() {
        let ranks = vec![RankSizes {
            planes: vec![4096],
            row_bytes: 4096,
        }];
        for &distinct in &[0usize, 1, 8, 9, 15, 16, 17, 24, 32, 64, 150] {
            let pages = (distinct * 3).max(4);
            let mut units = Vec::with_capacity(pages + 1);
            for p in 0..pages {
                let is_literal = distinct == 0 || (p % 7 == 5);
                let prof = if is_literal {
                    Vec::new()
                } else {
                    let id = (p.wrapping_mul(13).wrapping_add(5)) % distinct;
                    let mut v = vec![0x40u8; 32];
                    v[0] = (id as u8).wrapping_mul(37).wrapping_add(3);
                    v[1] = (id >> 8) as u8;
                    v[31] = (id & 0xff) as u8;
                    v
                };
                units.push(PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: p as u64,
                    stored_rank: 0,
                    replicas: Vec::new(),
                    representation: if is_literal {
                        Representation::Literal as i32
                    } else {
                        Representation::Packet as i32
                    },
                    profile: prof,
                    original_length: 4096,
                    stored_length: if is_literal { 4096 } else { 1024 },
                    stored_crc: if is_literal { 0 } else { 1 },
                    original_crc: if is_literal { 0 } else { 2 },
                    raw_xxh3: 0,
                });
            }
            let row_literal = distinct == 0;
            let row_prof = if row_literal {
                Vec::new()
            } else {
                vec![0xFFu8; 32]
            };
            units.push(PackedUnit {
                kind: Kind::Row as i32,
                logical_index: 0,
                stored_rank: 0,
                replicas: Vec::new(),
                representation: if row_literal {
                    Representation::Literal as i32
                } else {
                    Representation::Packet as i32
                },
                profile: row_prof,
                original_length: 4096,
                stored_length: if row_literal { 4096 } else { 1024 },
                stored_crc: if row_literal { 0 } else { 3 },
                original_crc: if row_literal { 0 } else { 4 },
                raw_xxh3: 0,
            });
            let offer = PackedOffer {
                first_page: 0,
                units,
            };
            let layout = Layout::new(offer, &ranks, 0, pages as u32).unwrap();
            for row in [false, true] {
                let got = layout.required_profiles(row);
                let want = reference_required_profiles(&layout, row);
                assert_eq!(got, want, "mismatch for distinct={distinct}, row={row}");
            }
        }
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_packed_required_profiles_mixed_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let num_ranks = 4usize;
        let tail_pages = 1024u32;
        let ranks: Vec<RankSizes> = (0..num_ranks)
            .map(|_| RankSizes {
                planes: vec![4096],
                row_bytes: 4096,
            })
            .collect();
        let make_mixed = |distinct: usize| -> Layout {
            let profiles: Vec<Vec<u8>> = (0..distinct)
                .map(|i| {
                    let mut p = vec![0xB0u8; 32];
                    p[0] = (i as u8).wrapping_mul(29).wrapping_add(7);
                    p[1] = (i >> 8) as u8;
                    p[31] = i as u8;
                    p
                })
                .collect();
            let mut units = Vec::with_capacity((tail_pages as usize + 1) * num_ranks);
            for p in 0..u64::from(tail_pages) {
                for r in 0..num_ranks as u32 {
                    let idx = ((p as usize).wrapping_mul(7) + r as usize) % distinct;
                    units.push(PackedUnit {
                        kind: Kind::Page as i32,
                        logical_index: p,
                        stored_rank: r,
                        replicas: Vec::new(),
                        representation: Representation::Packet as i32,
                        profile: profiles[idx].clone(),
                        original_length: 4096,
                        stored_length: 1024,
                        stored_crc: 1,
                        original_crc: 2,
                        raw_xxh3: 0,
                    });
                }
            }
            for r in 0..num_ranks as u32 {
                units.push(PackedUnit {
                    kind: Kind::Row as i32,
                    logical_index: 0,
                    stored_rank: r,
                    replicas: Vec::new(),
                    representation: Representation::Packet as i32,
                    profile: profiles[r as usize % distinct].clone(),
                    original_length: 4096,
                    stored_length: 1024,
                    stored_crc: 3,
                    original_crc: 4,
                    raw_xxh3: 0,
                });
            }
            Layout::new(
                PackedOffer {
                    first_page: 0,
                    units,
                },
                &ranks,
                0,
                tail_pages,
            )
            .unwrap()
        };

        let l12 = make_mixed(12);
        let l32 = make_mixed(32);
        let l128 = make_mixed(128);

        let mut chk12 = 0usize;
        let t0 = Instant::now();
        for _ in 0..1000 {
            let p = black_box(&l12).required_profiles(true);
            chk12 = chk12.wrapping_add(p.len() * 31 + usize::from(p[0][0]) + usize::from(p[11][0]));
        }
        let p12_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut chk32 = 0usize;
        let t1 = Instant::now();
        for _ in 0..1000 {
            let p = black_box(&l32).required_profiles(true);
            chk32 = chk32.wrapping_add(p.len() * 31 + usize::from(p[0][0]) + usize::from(p[31][0]));
        }
        let p32_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let mut chk128 = 0usize;
        let t2 = Instant::now();
        for _ in 0..1000 {
            let p = black_box(&l128).required_profiles(true);
            chk128 =
                chk128.wrapping_add(p.len() * 31 + usize::from(p[0][0]) + usize::from(p[127][0]));
        }
        let p128_ms = t2.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "PACKED_MIXED_BENCH p12_ms={p12_ms:.3} p32_ms={p32_ms:.3} p128_ms={p128_ms:.3} chk=({chk12},{chk32},{chk128})"
        );
    }
}
