/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Frozen kernel-visible shared-memory ABI (`PROXY_ABI = 14`), layout geometry,
//! and wire blob types shared between Helios's RoCE proxy and captured GPU kernels.

pub const ROCE_MAX_PEERS: usize = 16;
pub const ROCE_MAX_HCAS: usize = 4;
pub const ROCE_MAX_RAILS: usize = 2;
pub const ROCE_MAX_LANES: usize = 4;
pub const ROCE_SLOTS: usize = 2;
pub const ROCE_FLAG_STRIDE: u64 = 128;
pub const ROCE_PORT: u8 = 1;
pub const ROCE_SEND_DEPTH: u32 = 512;

// Signaled-op ceilings per (HCA, peer, lane) QP. Direct stripes chain two WRs
// and ring relay packets chain three. Keeping local origin writes strictly
// below the relay forwarding cap preserves lane-0 priority for inbound relays
// while leaving room for up to ROCE_MAX_PEERS * RING_WINDOW unreserved
// per-origin ACKs plus provider SQE overhead.
pub const ROCE_RELAY_OPS: u32 = ROCE_SEND_DEPTH / 8;
pub const ROCE_RESERVE_OPS: u32 = 48;

pub const ROCE_ABI_VERSION: u32 = 14;
pub const ROCE_DEFAULT_LANES: usize = 4;
pub const ROCE_MAX_CHUNKS: usize = 64;
pub const ROCE_VARLEN_MAX_CHUNKS: usize = 512;
pub const ROCE_CTRL_BYTES: u64 = 4096;

// Control page u32 word offsets.
pub const CTRL_SEQ: usize = 0;
pub const CTRL_ERROR: usize = 2;
pub const CTRL_SLOT_NBYTES: usize = 4;
pub const CTRL_SLOT_KIND: usize = 8;
pub const CTRL_SLOT_CHUNK_PACKS: usize = 10;
pub const CTRL_SLOT_CHUNKS: usize = 12;
pub const CTRL_PIPE_DONE: usize = 48;
pub const CTRL_READY_RS: usize = 64;
pub const CTRL_READY_AG: usize = 128;
pub const CTRL_READY_VL: usize = 256;
pub const CTRL_CREDIT: usize = 768;

// Start-of-op credit phase masks.
pub const CREDIT_RS: u32 = 1;
pub const CREDIT_AG: u32 = 2;

// Operation kinds written by captured GPU kernels into ctrl[CTRL_SLOT_KIND + slot].
pub const KIND_ONESHOT: u32 = 0;
pub const KIND_TWOSHOT: u32 = 1;
pub const KIND_VARLEN: u32 = 2;
pub const KIND_REDUCE_SCATTER: u32 = 3;
pub const KIND_GATHER_SHARDS: u32 = 4;
pub const KIND_RING2_STEP1: u32 = 5;
pub const KIND_RING2_STEP2: u32 = 6;
pub const KIND_RING_RS: u32 = 7;
pub const KIND_RING_AG: u32 = 8;
pub const KIND_RING_RSAG: u32 = 9;

// Two-step 4-rank closed-ring batched signaling bounds.
pub const RING2_SIGNAL_STRIDE: u8 = 16;
pub const RING2_MAX_OUTSTANDING: u32 = 6;

// Hardware-hairpin multi-hop transit pacing (128 KiB per egress HCA across all
// multi-hop peers and lanes, bounded below ConnectX-7's 512 KiB hairpin RQ SRAM).
pub const HAIRPIN_SEG_BYTES: u32 = 64 * 1024;
pub const HAIRPIN_MAX_INFLIGHT_SEGS: u32 = 2;

// Pipelined phase masks.
pub const PIPE_PHASE_RS: u32 = 1;
pub const PIPE_PHASE_AG: u32 = 2;

// Idle spin iterations before sleeping 20 us between doorbell polls.
pub const ROCE_IDLE_SPINS: u64 = 20_000_000;

// Experimental CPU ring relay mailbox geometry.
pub const RING_CHUNK_BYTES: usize = 65_536;
pub const RING_WINDOW: usize = 16;
pub const RING_COMPLETION: u64 = 1u64 << 63;

const _: () = assert!(ROCE_RESERVE_OPS < ROCE_RELAY_OPS);
const _: () = assert!(
    CTRL_CREDIT >= CTRL_READY_VL + ROCE_VARLEN_MAX_CHUNKS
        && ((CTRL_CREDIT + ROCE_MAX_PEERS) as u64) * 4
            + ((ROCE_MAX_RAILS - 1) as u64) * ROCE_FLAG_STRIDE
            <= ROCE_CTRL_BYTES
);
const _: () = assert!((RING2_SIGNAL_STRIDE & (RING2_SIGNAL_STRIDE - 1)) == 0);
const _: () = assert!(HAIRPIN_MAX_INFLIGHT_SEGS < ROCE_RESERVE_OPS);
const _: () = assert!(
    ROCE_RELAY_OPS * 3 + (ROCE_MAX_PEERS * RING_WINDOW) as u32 <= ROCE_SEND_DEPTH
);
const _: () = assert!(
    RING2_MAX_OUTSTANDING * (RING2_SIGNAL_STRIDE as u32) * 2
        + ((RING2_SIGNAL_STRIDE as u32) - 1) * 2
        + ROCE_RELAY_OPS * 3
        + 4 * (RING_WINDOW as u32)
        <= ROCE_SEND_DEPTH
);

/// Descriptor prepended to every CPU ring relay mailbox slot (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RingDescriptor {
    pub serial: u64,
    pub target: u64,
    pub offset: u64,
    pub flag_offset: u64,
    pub flag_value: u64,
    pub nbytes: u64,
    pub previous: u64,
    pub padding: [u8; 72],
}

const _: () = assert!(std::mem::size_of::<RingDescriptor>() == 128);

impl Default for RingDescriptor {
    fn default() -> Self {
        Self {
            serial: 0,
            target: 0,
            offset: 0,
            flag_offset: 0,
            flag_value: 0,
            nbytes: 0,
            previous: 0,
            padding: [0; 72],
        }
    }
}

/// One ring relay mailbox slot (128-byte descriptor followed by 64 KiB payload).
#[repr(C)]
pub struct RingMailbox {
    pub descriptor: RingDescriptor,
    pub data: [u8; RING_CHUNK_BYTES],
}

const _: () = assert!(std::mem::size_of::<RingMailbox>() == 128 + RING_CHUNK_BYTES);
const _: () = assert!(std::mem::offset_of!(RingMailbox, data) == 128);

/// Queue-pair and memory registration record exchanged between ranks (1,176 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoceBlob {
    pub region_addr: u64,
    pub ring_addr: u64,
    pub ring_rkey: [u32; ROCE_MAX_HCAS],
    pub rkey: [u32; ROCE_MAX_HCAS],
    pub lid: [u16; ROCE_MAX_HCAS],
    pub gid: [[u8; 16]; ROCE_MAX_HCAS],
    pub mtu: [u32; ROCE_MAX_HCAS],
    pub qp_num: [[[u32; ROCE_MAX_LANES]; ROCE_MAX_PEERS]; ROCE_MAX_HCAS],
    pub lanes: u32,
    pub ring_window: u32,
    pub ring_bytes: u64,
}

pub const ROCE_BLOB_BYTES: usize = std::mem::size_of::<RoceBlob>();
const _: () = assert!(ROCE_BLOB_BYTES == 1176);

impl Default for RoceBlob {
    fn default() -> Self {
        Self {
            region_addr: 0,
            ring_addr: 0,
            ring_rkey: [0; ROCE_MAX_HCAS],
            rkey: [0; ROCE_MAX_HCAS],
            lid: [0; ROCE_MAX_HCAS],
            gid: [[0; 16]; ROCE_MAX_HCAS],
            mtu: [0; ROCE_MAX_HCAS],
            qp_num: [[[0; ROCE_MAX_LANES]; ROCE_MAX_PEERS]; ROCE_MAX_HCAS],
            lanes: 0,
            ring_window: 0,
            ring_bytes: 0,
        }
    }
}

impl RoceBlob {
    pub fn to_bytes(&self) -> [u8; ROCE_BLOB_BYTES] {
        // SAFETY: `RoceBlob` is `#[repr(C)]` with no padding bytes (verified by size == 1176).
        unsafe { std::mem::transmute::<RoceBlob, [u8; ROCE_BLOB_BYTES]>(*self) }
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let arr: [u8; ROCE_BLOB_BYTES] = bytes.try_into().ok()?;
        // SAFETY: Any bit pattern of length `ROCE_BLOB_BYTES` is valid for `RoceBlob`.
        Some(unsafe { std::mem::transmute::<[u8; ROCE_BLOB_BYTES], RoceBlob>(arr) })
    }
}

#[inline]
pub const fn ring_slot(origin: usize, rail: usize, slot: usize) -> usize {
    (origin * ROCE_MAX_RAILS + rail) * RING_WINDOW + slot
}

#[inline]
pub const fn ring_slots(world: usize) -> usize {
    world * ROCE_MAX_RAILS * RING_WINDOW
}

#[inline]
pub const fn ring_inbox_offset(index: usize) -> usize {
    index * std::mem::size_of::<RingMailbox>()
}

#[inline]
pub const fn ring_ack_offset(world: usize, index: usize) -> usize {
    ring_slots(world) * std::mem::size_of::<RingMailbox>() + index * std::mem::size_of::<u64>()
}

#[inline]
pub const fn ring_outgoing_offset(world: usize, index: usize) -> usize {
    ring_slots(world) * (std::mem::size_of::<RingMailbox>() + std::mem::size_of::<u64>())
        + index * std::mem::size_of::<RingDescriptor>()
}

#[inline]
pub const fn ring_bytes(world: usize) -> usize {
    ring_slots(world)
        * (std::mem::size_of::<RingMailbox>()
            + std::mem::size_of::<u64>()
            + std::mem::size_of::<RingDescriptor>())
}

/// Computed pinned-region layout offsets for a RoCE transport geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoceLayout {
    pub recv_off: u64,
    pub flag_off: u64,
    pub send_off: u64,
    pub ctrl_off: u64,
    pub total_bytes: u64,
    pub flag_stride: u64,
    pub slots: u64,
    pub pipe_send_off: u64,
    pub pipe_recv_off: u64,
    pub pipe_flag_off: u64,
    pub shard_cap: u64,
    pub max_chunks: u64,
    pub pipe_bytes: u64,
    pub varlen_recv_off: u64,
    pub varlen_flag_off: u64,
    pub varlen_bytes: u64,
    pub varlen_max_chunks: u64,
}

impl RoceLayout {
    pub fn to_array(&self) -> [u64; 17] {
        [
            self.recv_off,
            self.flag_off,
            self.send_off,
            self.ctrl_off,
            self.total_bytes,
            self.flag_stride,
            self.slots,
            self.pipe_send_off,
            self.pipe_recv_off,
            self.pipe_flag_off,
            self.shard_cap,
            self.max_chunks,
            self.pipe_bytes,
            self.varlen_recv_off,
            self.varlen_flag_off,
            self.varlen_bytes,
            self.varlen_max_chunks,
        ]
    }
}

/// Compute the 17-word pinned-region layout matching GPU kernels at `PROXY_ABI = 14`.
pub fn roce_layout(
    world: usize,
    slot_bytes: u64,
    pipe_bytes: u64,
    varlen_bytes: u64,
) -> Option<RoceLayout> {
    if !(2..=ROCE_MAX_PEERS).contains(&world)
        || slot_bytes == 0
        || slot_bytes % 4096 != 0
        || pipe_bytes % 4096 != 0
        || varlen_bytes % 4096 != 0
        || slot_bytes > (1u64 << 40)
        || pipe_bytes > (1u64 << 32)
        || varlen_bytes > (1u64 << 32)
    {
        return None;
    }
    let world_u64 = world as u64;
    let slots_u64 = ROCE_SLOTS as u64;
    let max_rails_u64 = ROCE_MAX_RAILS as u64;
    let recv_bytes = (world_u64 * slots_u64).checked_mul(slot_bytes)?;
    let flag_bytes = (world_u64 * slots_u64 * max_rails_u64).checked_mul(ROCE_FLAG_STRIDE)?;
    let send_bytes = slots_u64.checked_mul(slot_bytes)?;
    let send_off = recv_bytes.checked_add(flag_bytes)?;
    let ctrl_off = send_off.checked_add(send_bytes)?;
    let pipe_send_off = ctrl_off.checked_add(ROCE_CTRL_BYTES)?;

    let shard_packs = (pipe_bytes / 16)
        .checked_add(world_u64 - 1)?
        / world_u64;
    let shard_cap = shard_packs
        .checked_mul(16)?
        .checked_add(4095)?
        / 4096
        * 4096;
    let pipe_recv_off = pipe_send_off.checked_add(pipe_bytes)?;
    let pipe_recv_bytes = world_u64.checked_mul(2)?.checked_mul(shard_cap)?;
    let pipe_flag_off = pipe_recv_off.checked_add(pipe_recv_bytes)?;
    let pipe_flag_bytes = if pipe_bytes == 0 {
        0
    } else {
        2u64 * world_u64 * (ROCE_MAX_CHUNKS as u64) * max_rails_u64 * ROCE_FLAG_STRIDE
    };
    let varlen_recv_off = pipe_flag_off.checked_add(pipe_flag_bytes)?;
    let varlen_recv_bytes = slots_u64.checked_mul(world_u64)?.checked_mul(varlen_bytes)?;
    let varlen_flag_off = varlen_recv_off.checked_add(varlen_recv_bytes)?;
    let varlen_flag_bytes = if varlen_bytes == 0 {
        0
    } else {
        slots_u64 * world_u64 * (ROCE_VARLEN_MAX_CHUNKS as u64) * max_rails_u64 * ROCE_FLAG_STRIDE
    };
    let total_bytes = varlen_flag_off.checked_add(varlen_flag_bytes)?;

    Some(RoceLayout {
        recv_off: 0,
        flag_off: recv_bytes,
        send_off,
        ctrl_off,
        total_bytes,
        flag_stride: ROCE_FLAG_STRIDE,
        slots: slots_u64,
        pipe_send_off,
        pipe_recv_off,
        pipe_flag_off,
        shard_cap,
        max_chunks: ROCE_MAX_CHUNKS as u64,
        pipe_bytes,
        varlen_recv_off,
        varlen_flag_off,
        varlen_bytes,
        varlen_max_chunks: ROCE_VARLEN_MAX_CHUNKS as u64,
    })
}

#[inline]
pub const fn kind_phases(kind: u32) -> u32 {
    match kind {
        KIND_TWOSHOT | KIND_RING_RSAG => PIPE_PHASE_RS | PIPE_PHASE_AG,
        KIND_REDUCE_SCATTER | KIND_RING_RS => PIPE_PHASE_RS,
        KIND_GATHER_SHARDS | KIND_RING_AG => PIPE_PHASE_AG,
        _ => 0,
    }
}

#[inline]
pub const fn kind_1hop(kind: u32) -> bool {
    kind >= KIND_RING_RS && kind <= KIND_RING_RSAG
}

/// Phases of an op of `kind` following `prev` that must wait for every peer's
/// start-of-op credit before posting.
#[inline]
pub const fn credit_phases(prev: u32, kind: u32) -> u32 {
    let prev_p = kind_phases(prev);
    let cur_p = kind_phases(kind);
    if prev_p == 0 || cur_p == 0 {
        return 0;
    }
    if kind_1hop(prev) != kind_1hop(kind) {
        return if (cur_p & PIPE_PHASE_RS) != 0 {
            CREDIT_RS
        } else {
            CREDIT_AG
        };
    }
    let mut need = 0u32;
    if prev_p == PIPE_PHASE_RS && (cur_p & PIPE_PHASE_RS) != 0 {
        need |= CREDIT_RS;
    }
    if (prev_p & PIPE_PHASE_AG) != 0 && cur_p == PIPE_PHASE_AG {
        need |= CREDIT_AG;
    }
    need
}

#[inline]
pub const fn rail_stripe_packs(packs: u32, rail: usize, n_rail: usize) -> u32 {
    let n = n_rail as u32;
    packs / n + if (rail as u32) < (packs % n) { 1 } else { 0 }
}

#[inline]
pub const fn shard_start(world: usize, total: u32, shard: usize) -> u32 {
    ((shard as u64 * total as u64) / world as u64) as u32
}

#[inline]
pub const fn ring_dir_shard_bounds(
    world: usize,
    dir: usize,
    shard: usize,
    total: u32,
) -> (u32, u32) {
    let half_p = total / 2;
    let base = if dir == 0 { 0 } else { half_p };
    let len = if dir == 0 { half_p } else { total - half_p };
    let first = base + ((shard as u64 * len as u64) / world as u64) as u32;
    let end = base + (((shard + 1) as u64 * len as u64) / world as u64) as u32;
    (first, end)
}
