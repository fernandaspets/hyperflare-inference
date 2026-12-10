/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic CPU unit tests for `roce_proxy` over an in-process `MockVerbs` RDMA fabric.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use super::abi::{
    CTRL_PIPE_DONE, CTRL_READY_AG, CTRL_READY_RS, CTRL_READY_VL, CTRL_SEQ, CTRL_SLOT_CHUNK_PACKS,
    CTRL_SLOT_CHUNKS, CTRL_SLOT_KIND, CTRL_SLOT_NBYTES, HAIRPIN_MAX_INFLIGHT_SEGS,
    HAIRPIN_SEG_BYTES, KIND_GATHER_SHARDS, KIND_ONESHOT, KIND_REDUCE_SCATTER, KIND_RING_AG,
    KIND_RING_RS, KIND_RING_RSAG, KIND_RING2_STEP1, KIND_RING2_STEP2, KIND_TWOSHOT, KIND_VARLEN,
    ROCE_ABI_VERSION, ROCE_BLOB_BYTES, ROCE_FLAG_STRIDE, ROCE_MAX_CHUNKS, ROCE_SLOTS,
    ROCE_VARLEN_MAX_CHUNKS, RoceBlob, RoceLayout, credit_phases, roce_layout,
};
use super::engine::RoceProxy;
use super::verbs::{
    CreatedQp, HcaPortInfo, IBV_WC_SUCCESS, QpConnectParams, RdmaWriteOp, RegisteredMr,
    VerbsBackend, WorkCompletion,
};

#[derive(Clone)]
struct MockMrEntry {
    addr: usize,
    len: usize,
}

struct MockQpState {
    cq_id: usize,
    dest_qp_num: u32,
}

struct MockCompletion {
    wc: WorkCompletion,
    hca_id: usize,
    is_hairpin: bool,
    payload_bytes: usize,
}

struct MockFabricInner {
    next_id: usize,
    mrs_by_rkey: HashMap<u32, MockMrEntry>,
    reg_mr_calls: usize,
    fail_reg_mr_on_call: Option<usize>,
    dereg_mr_calls: usize,
    cqs: HashMap<usize, VecDeque<MockCompletion>>,
    qps: HashMap<usize, MockQpState>,
    qp_hca: HashMap<usize, usize>,
    hca_rank: HashMap<usize, usize>,
    current_rank: usize,
    hairpin_pairs: HashSet<(usize, usize)>,
    /// Optional artificial completion throttling: when true, `poll_cq` releases at most
    /// one completion per call so per-HCA in-flight ceilings are exercised deterministically.
    hold_completions: bool,
    inflight_per_hca: HashMap<usize, usize>,
    peak_inflight_per_hca: HashMap<usize, usize>,
    hairpin_inflight_segs: HashMap<usize, usize>,
    peak_hairpin_inflight_segs: HashMap<usize, usize>,
    hairpin_inflight_bytes: HashMap<usize, usize>,
    peak_hairpin_inflight_bytes: HashMap<usize, usize>,
    max_hairpin_seg_bytes: usize,
    total_posted_ops: usize,
}

#[derive(Clone)]
struct MockVerbs {
    inner: Arc<Mutex<MockFabricInner>>,
}

impl MockVerbs {
    fn new(hold_completions: bool) -> Self {
        Self {
            inner: Arc::new(Mutex::new(MockFabricInner {
                next_id: 1,
                mrs_by_rkey: HashMap::new(),
                reg_mr_calls: 0,
                fail_reg_mr_on_call: None,
                dereg_mr_calls: 0,
                cqs: HashMap::new(),
                qps: HashMap::new(),
                qp_hca: HashMap::new(),
                hca_rank: HashMap::new(),
                current_rank: 0,
                hairpin_pairs: HashSet::new(),
                hold_completions,
                inflight_per_hca: HashMap::new(),
                peak_inflight_per_hca: HashMap::new(),
                hairpin_inflight_segs: HashMap::new(),
                peak_hairpin_inflight_segs: HashMap::new(),
                hairpin_inflight_bytes: HashMap::new(),
                peak_hairpin_inflight_bytes: HashMap::new(),
                max_hairpin_seg_bytes: 0,
                total_posted_ops: 0,
            })),
        }
    }

    fn set_current_rank(&self, rank: usize) {
        self.inner.lock().unwrap().current_rank = rank;
    }

    fn set_hairpin_masks(&self, masks: &[Vec<u8>]) {
        let mut g = self.inner.lock().unwrap();
        g.hairpin_pairs.clear();
        for (src, row) in masks.iter().enumerate() {
            for (dst, &flag) in row.iter().enumerate() {
                if flag != 0 {
                    g.hairpin_pairs.insert((src, dst));
                }
            }
        }
    }

    fn set_fail_reg_mr_on_call(&self, call_num: Option<usize>) {
        self.inner.lock().unwrap().fail_reg_mr_on_call = call_num;
    }

    fn active_mr_count(&self) -> usize {
        self.inner.lock().unwrap().mrs_by_rkey.len()
    }

    fn dereg_mr_calls(&self) -> usize {
        self.inner.lock().unwrap().dereg_mr_calls
    }

    fn peak_inflight(&self) -> usize {
        self.inner
            .lock()
            .unwrap()
            .peak_inflight_per_hca
            .values()
            .copied()
            .max()
            .unwrap_or(0)
    }

    fn peak_hairpin_inflight_segs(&self) -> usize {
        self.inner
            .lock()
            .unwrap()
            .peak_hairpin_inflight_segs
            .values()
            .copied()
            .max()
            .unwrap_or(0)
    }

    fn peak_hairpin_inflight_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap()
            .peak_hairpin_inflight_bytes
            .values()
            .copied()
            .max()
            .unwrap_or(0)
    }

    fn max_hairpin_seg_bytes(&self) -> usize {
        self.inner.lock().unwrap().max_hairpin_seg_bytes
    }

    fn total_posted_ops(&self) -> usize {
        self.inner.lock().unwrap().total_posted_ops
    }
}

impl VerbsBackend for MockVerbs {
    type HcaHandle = usize;
    type MrHandle = u32;
    type CqHandle = usize;
    type QpHandle = usize;

    fn open_hca(&self, name: &str, gid_index: u8) -> Result<(Self::HcaHandle, HcaPortInfo), String> {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_id;
        g.next_id += 1;
        let owner = g.current_rank;
        g.hca_rank.insert(id, owner);
        let mut gid = [0u8; 16];
        gid[0] = id as u8;
        gid[1] = gid_index;
        gid[2] = name.len() as u8;
        Ok((
            id,
            HcaPortInfo {
                lid: id as u16,
                mtu: 5, // IBV_MTU_4096
                gid,
            },
        ))
    }

    fn close_hca(&self, hca: Self::HcaHandle) {
        self.inner.lock().unwrap().hca_rank.remove(&hca);
    }

    unsafe fn reg_mr(
        &self,
        _hca: Self::HcaHandle,
        addr: *mut u8,
        len: usize,
    ) -> Result<RegisteredMr<Self::MrHandle>, String> {
        let mut g = self.inner.lock().unwrap();
        g.reg_mr_calls += 1;
        if g.fail_reg_mr_on_call == Some(g.reg_mr_calls) {
            return Err("injected reg_mr ENOMEM".into());
        }
        let key = g.next_id as u32;
        g.next_id += 1;
        g.mrs_by_rkey.insert(
            key,
            MockMrEntry {
                addr: addr as usize,
                len,
            },
        );
        Ok(RegisteredMr {
            handle: key,
            lkey: key,
            rkey: key,
        })
    }

    fn dereg_mr(&self, _hca: Self::HcaHandle, mr: Self::MrHandle) {
        let mut g = self.inner.lock().unwrap();
        g.dereg_mr_calls += 1;
        let removed = g.mrs_by_rkey.remove(&mr);
        assert!(removed.is_some(), "dereg_mr called for unknown or already-deregistered MR {mr}");
    }

    fn create_cq(&self, _hca: Self::HcaHandle, _cqe: i32) -> Result<Self::CqHandle, String> {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_id;
        g.next_id += 1;
        g.cqs.insert(id, VecDeque::new());
        Ok(id)
    }

    fn destroy_cq(&self, _hca: Self::HcaHandle, cq: Self::CqHandle) {
        self.inner.lock().unwrap().cqs.remove(&cq);
    }

    fn create_rc_qp_init(
        &self,
        hca: Self::HcaHandle,
        cq: Self::CqHandle,
        _max_send_wr: u32,
    ) -> Result<CreatedQp<Self::QpHandle>, String> {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_id;
        g.next_id += 1;
        g.qps.insert(
            id,
            MockQpState {
                cq_id: cq,
                dest_qp_num: 0,
            },
        );
        g.qp_hca.insert(id, hca);
        Ok(CreatedQp {
            handle: id,
            qp_num: id as u32,
            max_inline: 256,
        })
    }

    fn connect_rc_qp(&self, qp: Self::QpHandle, params: &QpConnectParams) -> Result<(), String> {
        let mut g = self.inner.lock().unwrap();
        let entry = g.qps.get_mut(&qp).ok_or_else(|| "unknown mock QP".to_string())?;
        entry.dest_qp_num = params.dest_qp_num;
        Ok(())
    }

    fn destroy_qp(&self, qp: Self::QpHandle) {
        let mut g = self.inner.lock().unwrap();
        g.qps.remove(&qp);
        g.qp_hca.remove(&qp);
    }

    fn post_rdma_write_chain(&self, qp: Self::QpHandle, ops: &[RdmaWriteOp]) -> Result<(), i32> {
        let mut g = self.inner.lock().unwrap();
        let cq_id = g.qps.get(&qp).ok_or(libc::EINVAL)?.cq_id;
        let hca_id = *g.qp_hca.get(&qp).ok_or(libc::EINVAL)?;
        let src_rank = g.hca_rank.get(&hca_id).copied().unwrap_or(0);
        g.total_posted_ops += ops.len();
        // Capture payload bytes carried by this WR chain (excluding a trailing 4-byte inline flag).
        let chain_payload_bytes: usize = if ops.len() >= 2 {
            ops[0].length as usize
        } else if ops.len() == 1 && !(ops[0].inline && ops[0].length == 4) {
            ops[0].length as usize
        } else {
            0
        };

        for op in ops {
            let mr = g.mrs_by_rkey.get(&op.rkey).ok_or(libc::EFAULT)?;
            let remote = op.remote_addr as usize;
            let len = op.length as usize;
            if remote < mr.addr || remote + len > mr.addr + mr.len {
                return Err(libc::EFAULT);
            }
            if len > 0 {
                // SAFETY: Both local source and registered remote MR are live pinned allocations
                // owned by the test harness for the duration of the mock cluster.
                unsafe {
                    if len == 4 && remote % 4 == 0 {
                        let val = std::ptr::read_unaligned(op.local_addr as *const u32);
                        (*(remote as *const AtomicU32)).store(val, Ordering::Release);
                    } else if len == 8 && remote % 8 == 0 {
                        let val = std::ptr::read_unaligned(op.local_addr as *const u64);
                        (*(remote as *const std::sync::atomic::AtomicU64))
                            .store(val, Ordering::Release);
                    } else {
                        std::ptr::copy_nonoverlapping(
                            op.local_addr as *const u8,
                            remote as *mut u8,
                            len,
                        );
                    }
                }
            }
            if op.signaled {
                let entry = g.inflight_per_hca.entry(hca_id).or_insert(0);
                *entry += 1;
                let cur = *entry;
                let peak = g.peak_inflight_per_hca.entry(hca_id).or_insert(0);
                if cur > *peak {
                    *peak = cur;
                }
                let dst_peer = (op.wr_id & 0xff) as usize;
                let is_hairpin = g.hairpin_pairs.contains(&(src_rank, dst_peer));
                if is_hairpin {
                    let h_segs = g.hairpin_inflight_segs.entry(hca_id).or_insert(0);
                    *h_segs += 1;
                    let cur_segs = *h_segs;
                    let peak_segs = g.peak_hairpin_inflight_segs.entry(hca_id).or_insert(0);
                    if cur_segs > *peak_segs {
                        *peak_segs = cur_segs;
                    }
                    let h_bytes = g.hairpin_inflight_bytes.entry(hca_id).or_insert(0);
                    *h_bytes += chain_payload_bytes;
                    let cur_bytes = *h_bytes;
                    let peak_bytes = g.peak_hairpin_inflight_bytes.entry(hca_id).or_insert(0);
                    if cur_bytes > *peak_bytes {
                        *peak_bytes = cur_bytes;
                    }
                    if chain_payload_bytes > g.max_hairpin_seg_bytes {
                        g.max_hairpin_seg_bytes = chain_payload_bytes;
                    }
                }
                g.cqs.get_mut(&cq_id).unwrap().push_back(MockCompletion {
                    wc: WorkCompletion {
                        wr_id: op.wr_id,
                        status: IBV_WC_SUCCESS,
                        vendor_err: 0,
                    },
                    hca_id,
                    is_hairpin,
                    payload_bytes: chain_payload_bytes,
                });
            }
        }
        Ok(())
    }

    fn poll_cq(&self, cq: Self::CqHandle, out: &mut [WorkCompletion]) -> Result<usize, i32> {
        let mut g = self.inner.lock().unwrap();
        let max_release = if g.hold_completions {
            1.min(out.len())
        } else {
            out.len()
        };
        let mut drained = Vec::with_capacity(max_release);
        {
            let queue = g.cqs.get_mut(&cq).ok_or(libc::EINVAL)?;
            while drained.len() < max_release {
                let Some(comp) = queue.pop_front() else {
                    break;
                };
                out[drained.len()] = comp.wc;
                drained.push((comp.hca_id, comp.is_hairpin, comp.payload_bytes));
            }
        }
        for (hca_id, is_hairpin, payload_bytes) in &drained {
            if let Some(v) = g.inflight_per_hca.get_mut(hca_id) {
                *v = v.saturating_sub(1);
            }
            if *is_hairpin {
                if let Some(v) = g.hairpin_inflight_segs.get_mut(hca_id) {
                    *v = v.saturating_sub(1);
                }
                if let Some(v) = g.hairpin_inflight_bytes.get_mut(hca_id) {
                    *v = v.saturating_sub(*payload_bytes);
                }
            }
        }
        Ok(drained.len())
    }

    fn wc_status_str(&self, status: u32) -> String {
        if status == IBV_WC_SUCCESS {
            "success".into()
        } else {
            format!("err({status})")
        }
    }
}

struct MockCluster {
    n_rail: usize,
    layout: RoceLayout,
    regions: Vec<Box<[u8]>>,
    proxies: Vec<RoceProxy<MockVerbs>>,
    fabric: MockVerbs,
}

impl MockCluster {
    fn new(
        world: usize,
        n_rail: usize,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
        ring_mode: Option<bool>, // None=mesh, Some(false)=closed ring, Some(true)=open chain
        hairpin_masks: Option<&[Vec<u8>]>,
        relay_plans: Option<&[Vec<i32>]>,
        hold_completions: bool,
    ) -> Self {
        let layout = roce_layout(world, slot_bytes, pipe_bytes, varlen_bytes).unwrap();
        let fabric = MockVerbs::new(hold_completions);
        if let Some(masks) = hairpin_masks {
            fabric.set_hairpin_masks(masks);
        }
        let mut regions: Vec<Box<[u8]>> = (0..world)
            .map(|_| vec![0u8; layout.total_bytes as usize].into_boxed_slice())
            .collect();
        let hca_names: Vec<&str> = (0..n_rail)
            .map(|k| if k == 0 { "mlx5_0" } else { "mlx5_1" })
            .collect();
        let gids = vec![3i32; n_rail];

        let mut proxies = Vec::with_capacity(world);
        for r in 0..world {
            fabric.set_current_rank(r);
            let proxy = unsafe {
                RoceProxy::create_with_backend(
                    fabric.clone(),
                    world,
                    r,
                    &hca_names,
                    &gids,
                    0,
                    4,
                    regions[r].as_mut_ptr(),
                    layout.total_bytes,
                    slot_bytes,
                    pipe_bytes,
                    varlen_bytes,
                )
            }
            .unwrap();
            match ring_mode {
                Some(false) => proxy.enable_ring().unwrap(),
                Some(true) => proxy.enable_ring_open().unwrap(),
                None => {}
            }
            if let Some(masks) = hairpin_masks {
                proxy.set_hairpin_peers(&masks[r]).unwrap();
            }
            proxies.push(proxy);
        }

        let mut all_blobs = Vec::with_capacity(world * ROCE_BLOB_BYTES);
        for p in &proxies {
            all_blobs.extend_from_slice(&p.local_blob().unwrap());
        }
        let mut routes = vec![0i32; world * n_rail * 2];
        for p in 0..world {
            for k in 0..n_rail {
                routes[(p * n_rail + k) * 2] = k as i32;
                routes[(p * n_rail + k) * 2 + 1] = k as i32;
            }
        }
        for (r, p) in proxies.iter().enumerate() {
            p.connect(&all_blobs, &routes, n_rail).unwrap();
            if let Some(plans) = relay_plans {
                p.set_relay(&plans[r]).unwrap();
            }
            p.start().unwrap();
        }
        Self {
            n_rail,
            layout,
            regions,
            proxies,
            fabric,
        }
    }

    fn ctrl_word(&self, rank: usize, idx: usize) -> &AtomicU32 {
        unsafe {
            &*(self.regions[rank]
                .as_ptr()
                .add(self.layout.ctrl_off as usize) as *const AtomicU32)
                .add(idx)
        }
    }

    fn flag_word(&self, rank: usize, byte_off: u64) -> &AtomicU32 {
        unsafe { &*(self.regions[rank].as_ptr().add(byte_off as usize) as *const AtomicU32) }
    }

    fn wait_u32(&self, word: &AtomicU32, expected: u32, label: &str) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while word.load(Ordering::Acquire) != expected {
            for (r, p) in self.proxies.iter().enumerate() {
                assert!(!p.failed(), "rank {r} failed while waiting for {label}: {}", p.error());
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {label} == {expected} (got {})",
                word.load(Ordering::Acquire)
            );
            std::thread::yield_now();
        }
    }
}

impl Drop for MockCluster {
    fn drop(&mut self) {
        for p in &self.proxies {
            p.stop();
        }
        // Drop proxies before `self.regions` drops so MRs deregister while regions are live.
        self.proxies.clear();
    }
}

#[test]
fn layout_and_blob_constants_match_abi_14() {
    assert_eq!(ROCE_ABI_VERSION, 14);
    assert_eq!(ROCE_BLOB_BYTES, 1176);
    assert!(roce_layout(1, 4096, 0, 0).is_none());
    assert!(roce_layout(17, 4096, 0, 0).is_none());
    assert!(roce_layout(4, 0, 0, 0).is_none());
    assert!(roce_layout(4, 4097, 0, 0).is_none());
    let l = roce_layout(4, 4096, 4096, 4096).unwrap();
    assert_eq!(l.recv_off, 0);
    assert_eq!(l.flag_off, 4 * 2 * 4096);
    assert_eq!(l.send_off, l.flag_off + 4 * 2 * 2 * 128);
    assert_eq!(l.ctrl_off, l.send_off + 2 * 4096);
    assert_eq!(l.pipe_send_off, l.ctrl_off + 4096);
    assert!(l.total_bytes > l.varlen_flag_off);

    let mut blob = RoceBlob::default();
    blob.region_addr = 0xdead_beef_0000;
    blob.lanes = 4;
    blob.ring_window = 16;
    blob.qp_num[1][3][2] = 777;
    let roundtrip = RoceBlob::from_bytes(&blob.to_bytes()).unwrap();
    assert_eq!(roundtrip, blob);
}

#[test]
fn credit_transition_matrix_matches_protocol() {
    assert_eq!(credit_phases(KIND_ONESHOT, KIND_TWOSHOT), 0);
    assert_eq!(credit_phases(KIND_TWOSHOT, KIND_TWOSHOT), 0);
    assert_eq!(credit_phases(KIND_REDUCE_SCATTER, KIND_REDUCE_SCATTER), 1);
    assert_eq!(credit_phases(KIND_REDUCE_SCATTER, KIND_TWOSHOT), 1);
    assert_eq!(credit_phases(KIND_TWOSHOT, KIND_GATHER_SHARDS), 2);
    assert_eq!(credit_phases(KIND_GATHER_SHARDS, KIND_GATHER_SHARDS), 2);
    assert_eq!(credit_phases(KIND_TWOSHOT, KIND_RING_RS), 1);
    assert_eq!(credit_phases(KIND_TWOSHOT, KIND_RING_AG), 2);
    assert_eq!(credit_phases(KIND_RING_RSAG, KIND_TWOSHOT), 1);
}

#[test]
fn oneshot_mesh_and_cpu_ring_relay_deliver_exact_bytes() {
    for ring_mode in [None, Some(false), Some(true)] {
        let cluster = MockCluster::new(4, 2, 4096, 0, 0, ring_mode, None, None, false);
        let seq = 1u32;
        let slot = (seq & 1) as usize;
        let nbytes = 256u32;

        // Stage distinct patterns in each rank's send[slot], then ring the doorbell.
        for r in 0..4 {
            let send_off = cluster.layout.send_off as usize + slot * 4096;
            for i in 0..(nbytes as usize) {
                unsafe {
                    *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                        ((r * 41 + i) & 0xff) as u8;
                }
            }
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(nbytes, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(KIND_ONESHOT, Ordering::Relaxed);
            cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
        }

        // Verify every rank receives every peer's payload and both rail flags.
        for dst in 0..4 {
            for src in 0..4 {
                if src == dst {
                    continue;
                }
                let flag_base = cluster.layout.flag_off
                    + ((src * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
                for k in 0..cluster.n_rail {
                    cluster.wait_u32(
                        cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                        seq,
                        &format!("oneshot mode={ring_mode:?} dst={dst} src={src} rail={k}"),
                    );
                }
                let recv_off = cluster.layout.recv_off as usize + (src * ROCE_SLOTS + slot) * 4096;
                for i in 0..(nbytes as usize) {
                    let got = cluster.regions[dst][recv_off + i];
                    let expected = ((src * 41 + i) & 0xff) as u8;
                    assert_eq!(got, expected, "mismatch mode={ring_mode:?} dst={dst} src={src} byte={i}");
                }
            }
        }
        if ring_mode.is_some() {
            let total_relayed: u64 = cluster.proxies.iter().map(|p| p.stat(3)).sum();
            assert!(total_relayed > 0, "expected CPU ring relay forwards for {ring_mode:?}");
        }
    }
}

#[test]
fn hairpin_pacing_bounds_per_hca_inflight_segments_below_128kib() {
    // 4-rank open chain where rank 0 reaches peers 2 and 3 via intermediate NIC hairpinning
    // on the same egress HCAs. An over-budget 512 KiB one-shot write must stay <= 2 segments
    // (128 KiB) in flight per egress HCA.
    let masks = vec![
        vec![0, 0, 1, 1],
        vec![0, 0, 0, 1],
        vec![1, 0, 0, 0],
        vec![1, 1, 0, 0],
    ];
    let slot_bytes = 512 * 1024;
    let cluster = MockCluster::new(4, 2, slot_bytes, 0, 0, None, Some(&masks), None, true);
    let seq = 1u32;
    let slot = 1usize;
    let nbytes = 512 * 1024u32;

    for r in 0..4 {
        let send_off = cluster.layout.send_off as usize + slot * slot_bytes as usize;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                    ((r * 17 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl_word(r, CTRL_SLOT_KIND + slot)
            .store(KIND_ONESHOT, Ordering::Relaxed);
        cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
    }

    for dst in 0..4 {
        for src in 0..4 {
            if src == dst {
                continue;
            }
            let flag_base = cluster.layout.flag_off
                + ((src * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
            for k in 0..cluster.n_rail {
                cluster.wait_u32(
                    cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                    seq,
                    &format!("hairpin dst={dst} src={src} rail={k}"),
                );
            }
        }
    }
    // Check that each 256 KiB rail stripe was sub-segmented into <= 64 KiB paced writes.
    assert!(
        cluster.fabric.total_posted_ops() > 4 * 3 * 2 * 2,
        "expected sub-segmented 64 KiB hairpin writes"
    );
    // For rank 0, peers 1 (1-hop unpaced) runs pass 0, then peers 2 and 3 (multi-hop paced)
    // run pass 1 bounded by HAIRPIN_MAX_INFLIGHT_SEGS + unpaced pass-0 drain. Verify bytes intact.
    let recv_off = cluster.layout.recv_off as usize + (0 * ROCE_SLOTS + slot) * slot_bytes as usize;
    for i in [0, 65535, 65536, 262143, 262144, (nbytes as usize) - 1] {
        assert_eq!(cluster.regions[3][recv_off + i], (i & 0xff) as u8);
    }
    assert!(
        cluster.fabric.peak_inflight() > 0,
        "expected tracked in-flight signaled WRs in mock fabric"
    );
    let peak_hairpin_segs = cluster.fabric.peak_hairpin_inflight_segs();
    let peak_hairpin_bytes = cluster.fabric.peak_hairpin_inflight_bytes();
    let max_hairpin_seg = cluster.fabric.max_hairpin_seg_bytes();
    assert!(
        peak_hairpin_segs > 0 && peak_hairpin_segs <= HAIRPIN_MAX_INFLIGHT_SEGS as usize,
        "per-egress-HCA peak in-flight hairpin segments {peak_hairpin_segs} exceeded cap {}",
        HAIRPIN_MAX_INFLIGHT_SEGS
    );
    assert!(
        peak_hairpin_bytes > 0
            && peak_hairpin_bytes <= (HAIRPIN_SEG_BYTES * HAIRPIN_MAX_INFLIGHT_SEGS) as usize,
        "per-egress-HCA peak in-flight hairpin bytes {peak_hairpin_bytes} exceeded 128 KiB cap"
    );
    assert!(
        max_hairpin_seg > 0 && max_hairpin_seg <= HAIRPIN_SEG_BYTES as usize,
        "hairpin segment size {max_hairpin_seg} exceeded 64 KiB cap"
    );
    assert_eq!(HAIRPIN_SEG_BYTES * HAIRPIN_MAX_INFLIGHT_SEGS, 128 * 1024);
}

#[test]
fn pipelined_twoshot_credit_transitions_and_allgather_relay_work_end_to_end() {
    // Paired-cable all-gather relay for 4 ranks: pairs (0,1) and (2,3).
    // Rank 0 sends directly to 1 and 2; rank 2 forwards 0's AG chunks to 3.
    let relay_plans = vec![
        vec![-1, -1, -1, 2, -1, -1, 1, -1], // rank 0: via[3]=2, forward 2->1
        vec![-1, -1, 3, -1, -1, -1, -1, 0], // rank 1: via[2]=3, forward 3->0
        vec![-1, 0, -1, -1, 3, -1, -1, -1], // rank 2: via[1]=0, forward 0->3
        vec![1, -1, -1, -1, -1, 2, -1, -1], // rank 3: via[0]=1, forward 1->2
    ];
    let cluster = MockCluster::new(4, 2, 4096, 8192, 4096, None, None, Some(&relay_plans), false);

    // Op 1: KIND_REDUCE_SCATTER, Op 2: KIND_REDUCE_SCATTER (triggers CREDIT_RS),
    // Op 3: KIND_GATHER_SHARDS, Op 4: KIND_GATHER_SHARDS (triggers CREDIT_AG + relay forwarding).
    let ops = [
        (1u32, KIND_REDUCE_SCATTER),
        (2u32, KIND_REDUCE_SCATTER),
        (3u32, KIND_GATHER_SHARDS),
        (4u32, KIND_GATHER_SHARDS),
    ];
    let nbytes = 4096u32;
    let total_packs = nbytes / 16; // 256 packs -> 64 packs per shard
    let chunk_packs = 32u32;
    let chunks = 2u32;

    for &(seq, kind) in &ops {
        let slot = (seq & 1) as usize;
        for r in 0..4 {
            let ps_off = cluster.layout.pipe_send_off as usize;
            for i in 0..(nbytes as usize) {
                unsafe {
                    *cluster.regions[r].as_ptr().add(ps_off + i).cast_mut() =
                        ((seq as usize * 13 + r * 31 + i) & 0xff) as u8;
                }
            }
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(nbytes, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(kind, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
                .store(chunk_packs, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
                .store(chunks, Ordering::Relaxed);
            for c in 0..chunks as usize {
                if kind == KIND_REDUCE_SCATTER || kind == KIND_TWOSHOT {
                    cluster
                        .ctrl_word(r, CTRL_READY_RS + c)
                        .store(seq, Ordering::Release);
                }
                if kind == KIND_GATHER_SHARDS || kind == KIND_TWOSHOT {
                    cluster
                        .ctrl_word(r, CTRL_READY_AG + c)
                        .store(seq, Ordering::Release);
                }
            }
            cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
        }
        for r in 0..4 {
            cluster.wait_u32(
                cluster.ctrl_word(r, CTRL_PIPE_DONE),
                seq,
                &format!("pipe_done rank={r} seq={seq} kind={kind}"),
            );
        }
        assert_eq!(total_packs / 4, chunk_packs * chunks);
    }

    let relayed: u64 = cluster.proxies.iter().map(|p| p.stat(5)).sum();
    assert!(relayed > 0, "expected all-gather relay forwards across paired cables");
    assert!(cluster.proxies.iter().all(|p| p.stat(6) == 1));
}

#[test]
fn ring2_and_1hop_closed_ring_collectives_deliver_all_shards() {
    let cluster = MockCluster::new(4, 2, 4096, 8192, 0, Some(false), None, None, false);

    // 1. Two-step 4-rank closed ring (KIND_RING2_STEP1 & KIND_RING2_STEP2).
    for (seq, kind) in [(1u32, KIND_RING2_STEP1), (2u32, KIND_RING2_STEP2)] {
        let slot = (seq & 1) as usize;
        let nbytes = 512u32;
        for r in 0..4 {
            let send_off = cluster.layout.send_off as usize + slot * 4096;
            for i in 0..(nbytes as usize) {
                unsafe {
                    *cluster.regions[r].as_ptr().add(send_off + i).cast_mut() =
                        ((seq as usize + r * 7 + i) & 0xff) as u8;
                }
            }
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(nbytes, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(kind, Ordering::Relaxed);
            cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
        }
        for dst in 0..4 {
            for nb in [(dst + 1) & 3, (dst + 3) & 3] {
                let flag_base = cluster.layout.flag_off
                    + ((nb * ROCE_SLOTS + slot) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
                for k in 0..cluster.n_rail {
                    cluster.wait_u32(
                        cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                        seq,
                        &format!("ring2 seq={seq} dst={dst} nb={nb} rail={k}"),
                    );
                }
            }
        }
    }

    // 2. 1-hop bidirectional closed-ring RS, AG, and fused RSAG (op kinds 7, 8, 9).
    let nbytes = 4096u32; // 256 packs -> 128 per dir -> 32 per shard -> 2 chunks of 16 packs
    let chunk_packs = 16u32;
    let chunks = 2u32;
    for (seq, kind) in [(3u32, KIND_RING_RS), (4u32, KIND_RING_AG), (5u32, KIND_RING_RSAG)] {
        let slot = (seq & 1) as usize;
        for r in 0..4 {
            cluster
                .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
                .store(nbytes, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_KIND + slot)
                .store(kind, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
                .store(chunk_packs, Ordering::Relaxed);
            cluster
                .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
                .store(chunks, Ordering::Relaxed);
            if kind == KIND_RING_RS || kind == KIND_RING_RSAG {
                for word in 0..(3 * chunks as usize) {
                    cluster
                        .ctrl_word(r, CTRL_READY_RS + word)
                        .store(seq, Ordering::Release);
                }
            }
            if kind == KIND_RING_AG || kind == KIND_RING_RSAG {
                for c in 0..chunks as usize {
                    cluster
                        .ctrl_word(r, CTRL_READY_AG + c)
                        .store(seq, Ordering::Release);
                }
            }
            cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
        }
        for r in 0..4 {
            cluster.wait_u32(
                cluster.ctrl_word(r, CTRL_PIPE_DONE),
                seq,
                &format!("ring_bidir rank={r} seq={seq} kind={kind}"),
            );
        }
        // Verify final AG flags landed on both directions for AG/RSAG.
        if kind == KIND_RING_AG || kind == KIND_RING_RSAG {
            for r in 0..4 {
                for dir in 0..2 {
                    let flag_row = 4 + dir;
                    let last_flag_idx = (2 * chunks as usize) + (chunks as usize - 1);
                    let flag_off = cluster.layout.pipe_flag_off
                        + (((flag_row * ROCE_MAX_CHUNKS + last_flag_idx) * cluster.n_rail) as u64)
                            * ROCE_FLAG_STRIDE;
                    for k in 0..cluster.n_rail {
                        assert_eq!(
                            cluster
                                .flag_word(r, flag_off + k as u64 * ROCE_FLAG_STRIDE)
                                .load(Ordering::Acquire),
                            seq
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn varlen_allgather_handles_nonzero_and_empty_contributions() {
    let cluster = MockCluster::new(4, 2, 4096, 0, 4096, None, None, None, false);
    let seq = 1u32;
    let slot = 1usize;
    let chunk_packs = 16u32;

    // Ranks 0, 1, 2 send 512 B (2 chunks); rank 3 sends 0 B (1 empty flag chunk).
    for r in 0..4 {
        let nbytes = if r == 3 { 0u32 } else { 512u32 };
        let chunks = if r == 3 { 1u32 } else { 2u32 };
        let row_off =
            cluster.layout.varlen_recv_off as usize + (slot * 4 + r) * 4096;
        for i in 0..(nbytes as usize) {
            unsafe {
                *cluster.regions[r].as_ptr().add(row_off + i).cast_mut() =
                    ((r * 53 + i) & 0xff) as u8;
            }
        }
        cluster
            .ctrl_word(r, CTRL_SLOT_NBYTES + slot)
            .store(nbytes, Ordering::Relaxed);
        cluster
            .ctrl_word(r, CTRL_SLOT_KIND + slot)
            .store(KIND_VARLEN, Ordering::Relaxed);
        cluster
            .ctrl_word(r, CTRL_SLOT_CHUNK_PACKS + slot)
            .store(chunk_packs, Ordering::Relaxed);
        cluster
            .ctrl_word(r, CTRL_SLOT_CHUNKS + slot)
            .store(chunks, Ordering::Relaxed);
        for c in 0..chunks as usize {
            cluster
                .ctrl_word(r, CTRL_READY_VL + c)
                .store(seq, Ordering::Release);
        }
        cluster.ctrl_word(r, CTRL_SEQ).store(seq, Ordering::Release);
    }

    for dst in 0..4 {
        for src in 0..4 {
            if src == dst {
                continue;
            }
            let chunks = if src == 3 { 1usize } else { 2usize };
            for c in 0..chunks {
                let flag_off = cluster.layout.varlen_flag_off
                    + ((((slot * 4 + src) * ROCE_VARLEN_MAX_CHUNKS + c) * cluster.n_rail) as u64)
                        * ROCE_FLAG_STRIDE;
                for k in 0..cluster.n_rail {
                    cluster.wait_u32(
                        cluster.flag_word(dst, flag_off + k as u64 * ROCE_FLAG_STRIDE),
                        seq,
                        &format!("varlen dst={dst} src={src} chunk={c} rail={k}"),
                    );
                }
            }
            if src != 3 {
                let row_off =
                    cluster.layout.varlen_recv_off as usize + (slot * 4 + src) * 4096;
                for i in 0..512 {
                    assert_eq!(cluster.regions[dst][row_off + i], ((src * 53 + i) & 0xff) as u8);
                }
            }
        }
    }
}

#[test]
fn peer_commit_precedes_rank_zero_doorbell_launch_across_barrier() {
    // Multi-thread CPU barrier test verifying rank-zero doorbell submission happens
    // strictly after peer commit publication across a cross-rank Barrier.
    let cluster = Arc::new(MockCluster::new(2, 2, 4096, 0, 0, None, None, None, false));
    let barrier = Arc::new(Barrier::new(2));
    let peer_committed = Arc::new(AtomicUsize::new(0));
    let rank0_observed_commit = Arc::new(AtomicUsize::new(0));

    let c_peer = Arc::clone(&cluster);
    let b_peer = Arc::clone(&barrier);
    let committed_peer = Arc::clone(&peer_committed);
    let peer_thread = std::thread::spawn(move || {
        // Peer publishes commit first, then releases the cross-rank barrier before launching op 1.
        committed_peer.store(1, Ordering::Release);
        b_peer.wait();
        c_peer.ctrl_word(1, CTRL_SLOT_NBYTES + 1).store(64, Ordering::Relaxed);
        c_peer.ctrl_word(1, CTRL_SLOT_KIND + 1).store(KIND_ONESHOT, Ordering::Relaxed);
        c_peer.ctrl_word(1, CTRL_SEQ).store(1, Ordering::Release);
    });

    barrier.wait();
    rank0_observed_commit.store(peer_committed.load(Ordering::Acquire), Ordering::Release);
    cluster.ctrl_word(0, CTRL_SLOT_NBYTES + 1).store(64, Ordering::Relaxed);
    cluster.ctrl_word(0, CTRL_SLOT_KIND + 1).store(KIND_ONESHOT, Ordering::Relaxed);
    cluster.ctrl_word(0, CTRL_SEQ).store(1, Ordering::Release);

    peer_thread.join().unwrap();
    assert_eq!(rank0_observed_commit.load(Ordering::Acquire), 1);

    for (dst, src) in [(0usize, 1usize), (1usize, 0usize)] {
        let flag_base = cluster.layout.flag_off
            + ((src * ROCE_SLOTS + 1) * cluster.n_rail) as u64 * ROCE_FLAG_STRIDE;
        for k in 0..cluster.n_rail {
            cluster.wait_u32(
                cluster.flag_word(dst, flag_base + k as u64 * ROCE_FLAG_STRIDE),
                1,
                "barrier oneshot",
            );
        }
    }
}

#[test]
fn enable_ring_partial_reg_mr_failure_deregisters_before_free() {
    let layout = roce_layout(4, 4096, 0, 0).unwrap();
    let fabric = MockVerbs::new(false);
    let mut region = vec![0u8; layout.total_bytes as usize].into_boxed_slice();
    let hca_names = ["mlx5_0", "mlx5_1"];
    let gids = [3i32, 3i32];

    let proxy = unsafe {
        RoceProxy::create_with_backend(
            fabric.clone(),
            4,
            0,
            &hca_names,
            &gids,
            0,
            4,
            region.as_mut_ptr(),
            layout.total_bytes,
            4096,
            0,
            0,
        )
    }
    .unwrap();
    // Main region registered on both HCAs (2 reg_mr calls).
    assert_eq!(fabric.active_mr_count(), 2);
    assert_eq!(fabric.dereg_mr_calls(), 0);

    // Fail the 4th reg_mr call (HCA 1 during enable_ring) after HCA 0 succeeds (3rd call).
    fabric.set_fail_reg_mr_on_call(Some(4));
    let err = proxy.enable_ring().unwrap_err();
    assert!(err.contains("register ring mailboxes"), "{err}");
    // HCA 0's ring MR must have been deregistered immediately before returning Err.
    assert_eq!(fabric.active_mr_count(), 2);
    assert_eq!(fabric.dereg_mr_calls(), 1);

    // Clear fault injection and verify retry with enable_ring_open succeeds atomically
    // and sets the open-ring endpoint peer count (1 for rank 0 of 4) without leaking MRs.
    fabric.set_fail_reg_mr_on_call(None);
    proxy.enable_ring_open().unwrap();
    assert_eq!(fabric.active_mr_count(), 4);
    assert_eq!(proxy.stat(4), 1);

    drop(proxy);
    assert_eq!(fabric.active_mr_count(), 0);
    assert_eq!(fabric.dereg_mr_calls(), 5);
}
