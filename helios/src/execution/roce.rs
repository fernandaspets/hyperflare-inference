/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! RoCEnante's native Rust RDMA transport for cores whose ranks run on separate hosts.
//!
//! A rank's graphs launch RoCE doorbell kernels against a pinned region restored at its recorded
//! address. This side opens the devices of the fabric this host discovered (`roce_fabric`),
//! registers that region, exchanges queue-pair records with every peer, connects each peer's
//! rails, and runs the native Rust posting thread (`roce_proxy`).

use std::sync::atomic::{AtomicU32, Ordering};

use super::roce_fabric::{Shape, Topology};
use super::roce_proxy::{
    LiveVerbs, ROCE_ABI_VERSION, ROCE_BLOB_BYTES, ROCE_DEFAULT_LANES, RoceProxy,
    ensure_libibverbs, roce_layout,
};
use crate::runtime_core::RoceSpec;
use crate::{ExecutionError, Failure, Result};

/// The proxy ABI compiled into this runtime; cores record the one their kernels use.
pub const PROXY_ABI: u32 = ROCE_ABI_VERSION;
/// Reliable queue pairs per rail; cores record no lane count so every rank uses the same count.
const PROXY_LANES: usize = ROCE_DEFAULT_LANES;
/// Control word 7 after a variable-length all-gather met a byte count it cannot send.
const INVALID_VARLEN_COUNT: u32 = 1;

fn failure(message: impl Into<String>) -> crate::Error {
    ExecutionError::Poisoned(Failure::new(message.into())).into()
}

fn peer_blobs(records: &[Vec<u8>], world: usize) -> Result<Vec<u8>> {
    // Records carry this runtime's proxy ABI; all live peers must use its wire layout, which
    // includes the queue-pair lane count.
    let size = ROCE_BLOB_BYTES;
    if records.len() != world
        || records
            .iter()
            .any(|record| record.len() != size + 4 || record[..4] != PROXY_ABI.to_le_bytes())
    {
        return Err(failure(
            "RoCE queue-pair records must cover every rank with the same native proxy ABI",
        ));
    }
    Ok(records
        .iter()
        .flat_map(|record| record[4..].iter().copied())
        .collect())
}

/// One rank's connected transport. Dropping it stops the proxy and releases the HCAs; the region
/// itself belongs to the core.
pub struct RoceTransport {
    proxy: RoceProxy<LiveVerbs>,
    spec: RoceSpec,
    topology: Topology,
    // The control record: words 2, 3 and 6 name a failed wait's sequence, peer and rail; word 7
    // why a kernel stopped without a timeout.
    control: *const AtomicU32,
}

// SAFETY: `RoceProxy` manages its worker thread with internal synchronization and `control` points
// to atomic words inside the core's live pinned region.
unsafe impl Send for RoceTransport {}
unsafe impl Sync for RoceTransport {}

impl RoceTransport {
    /// Open the topology's devices and register the restored region.
    ///
    /// # Safety
    /// `spec.region_address` must name `spec.region_bytes` of mapped, locked host memory that the
    /// core restored for this rank and that outlives the transport; no graph may run on it
    /// before `connect` returns.
    pub unsafe fn open(spec: &RoceSpec, topology: &Topology) -> Result<Self> {
        let abi = ROCE_ABI_VERSION;
        // ABI 9, 10, 11 and 14 have identical kernel-visible layouts: the same `roce_layout` and
        // control words. ABI 10's wider CPU ring window is allocated by this runtime at startup.
        // ABI 11 adds the reduce-scatter and shard-gather op kinds, which cores recording ABI 9 or
        // 10 never post. ABI 14's queue-pair lanes and start-of-op credits live between the
        // proxies. ABI 12 and 13 cores are not accepted.
        if !matches!(spec.proxy_abi, 9 | 10 | 11 | 14) || abi != PROXY_ABI {
            return Err(failure(format!(
                "core RoCE kernels use proxy ABI {}, this runtime provides {abi}",
                spec.proxy_abi
            )));
        }
        let Some(layout) = roce_layout(spec.world, spec.slot_bytes, spec.pipe_bytes, spec.varlen_bytes)
        else {
            return Err(failure(
                "core RoCE region differs from the proxy's layout for its geometry",
            ));
        };
        if layout.ctrl_off != spec.ctrl_offset || layout.total_bytes != spec.region_bytes {
            return Err(failure(
                "core RoCE region differs from the proxy's layout for its geometry",
            ));
        }
        topology.shape.validate_serving_world(spec.world)?;
        topology
            .shape
            .validate_serving_collectives(spec.requires_closed_ring_proxy)?;
        if topology.routes.len() != spec.world
            || !(1..=super::roce_fabric::MAX_RAILS).contains(&topology.rails)
        {
            return Err(failure(format!(
                "RoCE topology does not match the core's ranks: {} routes and {} rails for {} ranks",
                topology.routes.len(),
                topology.rails,
                spec.world
            )));
        }
        for (peer, links) in topology.routes.iter().enumerate() {
            let absent = !topology.shape.linked(spec.rank, peer, spec.world);
            if absent != links.is_empty()
                || (!absent && links.len() != topology.rails)
                || links
                    .iter()
                    .any(|(local, _)| *local as usize >= topology.hcas.len())
            {
                return Err(failure(format!(
                    "RoCE topology does not match the core's ranks: rank {} has {} links to rank {peer}, expected {} ({} rails, {} HCAs)",
                    spec.rank,
                    links.len(),
                    if absent { 0 } else { topology.rails },
                    topology.rails,
                    topology.hcas.len()
                )));
            }
        }
        if topology.direct.len() != spec.world {
            return Err(failure(format!(
                "RoCE topology has {} direct-link flags for {} ranks",
                topology.direct.len(),
                spec.world
            )));
        }
        if topology.hairpin_transit.len() != spec.world {
            return Err(failure(format!(
                "RoCE topology has {} hairpin-transit flags for {} ranks",
                topology.hairpin_transit.len(),
                spec.world
            )));
        }
        if topology.gid_indices.len() != topology.hcas.len() {
            return Err(failure(format!(
                "RoCE topology has {} GID indices for {} HCAs",
                topology.gid_indices.len(),
                topology.hcas.len()
            )));
        }
        if topology.hcas.iter().any(|name| name.as_bytes().contains(&0)) {
            return Err(failure("RoCE HCA name contains a NUL byte"));
        }
        if spec.region_address == 0 {
            return Err(failure("RoCE transport region address is null"));
        }
        if let Err(text) = ensure_libibverbs() {
            return Err(failure(format!("RoCE transport setup failed: {text}")));
        }
        let region = spec.region_address as *mut u8;
        // Flags and the control record must start at zero: every rank begins again at sequence 1.
        unsafe { std::ptr::write_bytes(region, 0, spec.region_bytes as usize) };
        let hca_names: Vec<&str> = topology.hcas.iter().map(|s| s.as_str()).collect();
        let gid_indices: Vec<i32> = topology.gid_indices.iter().map(|&g| g as i32).collect();
        let proxy = unsafe {
            RoceProxy::create_with_gids(
                spec.world,
                spec.rank,
                &hca_names,
                &gid_indices,
                topology.traffic_class as i32,
                PROXY_LANES,
                region,
                spec.region_bytes,
                spec.slot_bytes,
                spec.pipe_bytes,
                spec.varlen_bytes,
            )
        }
        .map_err(|text| failure(format!("RoCE transport setup failed: {text}")))?;

        let setup_res = match topology.shape {
            Shape::Mesh => Ok(()),
            Shape::HairpinRing | Shape::HairpinChain => {
                let transit = hairpin_transit_mask(topology, spec.rank);
                proxy.set_hairpin_peers(&transit)
            }
            Shape::Ring => proxy.enable_ring(),
            Shape::Chain => proxy.enable_ring_open(),
        };
        if let Err(message) = setup_res {
            return Err(failure(format!("RoCE ring setup failed: {message}")));
        }
        Ok(Self {
            proxy,
            spec: spec.clone(),
            topology: topology.clone(),
            control: (spec.region_address + spec.ctrl_offset) as *const AtomicU32,
        })
    }

    pub fn spec(&self) -> &RoceSpec {
        &self.spec
    }

    pub fn topology(&self) -> &Topology {
        &self.topology
    }

    /// This rank's queue-pair record, sent to every peer.
    pub fn local_record(&self) -> Result<Vec<u8>> {
        let record = self
            .proxy
            .local_blob()
            .map_err(|_| failure("RoCE queue-pair record does not fit its buffer"))?;
        let mut versioned = Vec::with_capacity(record.len() + 4);
        versioned.extend_from_slice(&PROXY_ABI.to_le_bytes());
        versioned.extend_from_slice(&record);
        Ok(versioned)
    }

    /// Connect every peer's rails from all ranks' records, in rank order, and start posting.
    pub fn connect(&mut self, records: &[Vec<u8>]) -> Result<()> {
        let joined = peer_blobs(records, self.spec.world)?;
        let rails = self.topology.rails;
        let mut routes = Vec::with_capacity(self.spec.world * rails * 2);
        for (peer, links) in self.topology.routes.iter().enumerate() {
            for rail in 0..rails {
                let (local, remote) =
                    if peer == self.spec.rank || self.topology.shape.relays() && links.is_empty() {
                        (0, 0)
                    } else {
                        links[rail]
                    };
                routes.push(local as i32);
                routes.push(remote as i32);
            }
        }
        self.proxy
            .connect(&joined, &routes, rails)
            .map_err(|err| failure(format!("RoCE queue-pair connect failed: {err}")))?;
        self.proxy
            .start()
            .map_err(|err| failure(format!("RoCE proxy thread failed to start: {err}")))?;
        Ok(())
    }

    /// Fail when the proxy stopped or a kernel's peer wait timed out; a frame that completed after
    /// either carries no trustworthy collective result.
    pub fn health(&self) -> Result<()> {
        if self.proxy.failed() {
            return Err(failure(format!(
                "RoCE proxy failed: {}",
                self.proxy.error()
            )));
        }
        // SAFETY: The control record lies inside the region the transport was opened over.
        let words = unsafe { std::slice::from_raw_parts(self.control, 8) };
        check_control(self.spec.rank, words)
    }
}

fn check_control(rank: usize, words: &[AtomicU32]) -> Result<()> {
    let sequence = words[2].load(Ordering::Acquire);
    if sequence != 0 && words[7].load(Ordering::Relaxed) == INVALID_VARLEN_COUNT {
        return Err(failure(format!(
            "RoCE variable-length all-gather at sequence {sequence} received an unusable \
             byte count for rank {}; every rank stopped before sending, and the transport \
             is poisoned",
            words[3].load(Ordering::Relaxed),
        )));
    }
    if sequence != 0 {
        return Err(failure(format!(
            "RoCE collective on rank {} timed out waiting for rank {}, HCA {}, at sequence \
             {sequence}; the transport is poisoned",
            rank,
            words[3].load(Ordering::Relaxed),
            words[6].load(Ordering::Relaxed),
        )));
    }
    Ok(())
}

fn hairpin_transit_mask(topology: &Topology, rank: usize) -> Vec<u8> {
    if !topology.shape.is_hairpin() {
        return vec![0; topology.hairpin_transit.len()];
    }
    topology
        .hairpin_transit
        .iter()
        .enumerate()
        .map(|(peer, &transit)| u8::from(peer != rank && transit))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn specification() -> (Vec<u8>, RoceSpec, Topology) {
        let layout = roce_layout(4, 4096, 4096, 4096).unwrap();
        let mut region = vec![0x5a; layout.total_bytes as usize];
        let spec = RoceSpec {
            proxy_abi: PROXY_ABI,
            world: 4,
            rank: 0,
            region_address: region.as_mut_ptr() as u64,
            region_bytes: layout.total_bytes,
            counters_address: 0,
            counters_bytes: 0,
            slot_bytes: 4096,
            pipe_bytes: 4096,
            varlen_bytes: 4096,
            ctrl_offset: layout.ctrl_off,
            requires_closed_ring_proxy: false,
        };
        let topology = Topology {
            hcas: vec!["rail0".into(), "rail1".into()],
            gid_indices: vec![3, 3],
            traffic_class: 0,
            rails: 2,
            routes: vec![vec![], vec![(0, 0), (1, 1)], vec![], vec![(0, 0), (1, 1)]],
            direct: vec![false; 4],
            hairpin_transit: vec![false; 4],
            shape: Shape::Ring,
            links: super::super::roce_fabric::Links::All,
        };
        (region, spec, topology)
    }

    #[test]
    fn native_proxy_abi_matches_core_contract() {
        assert_eq!(ROCE_ABI_VERSION, PROXY_ABI);
    }

    #[test]
    fn compatible_core_abis_still_validate_the_captured_region() {
        let (region, spec, topology) = specification();
        for abi in [9, 10, 11, 12, 13, 14, 15] {
            let mut spec = spec.clone();
            spec.proxy_abi = abi;
            spec.ctrl_offset += 128;
            let error = unsafe { RoceTransport::open(&spec, &topology) }
                .err()
                .expect("invalid layout must fail")
                .to_string();
            assert!(
                error.contains(if matches!(abi, 9 | 10 | 11 | 14) {
                    "region differs"
                } else {
                    "proxy ABI"
                }),
                "ABI {abi}: {error}"
            );
            assert!(region.iter().all(|byte| *byte == 0x5a));
        }
    }

    #[test]
    fn closed_ring_collective_core_rejected_for_hairpin_and_allowed_for_ring_proxy_at_same_abi() {
        let (region, mut spec, mut topology) = specification();
        assert_eq!(spec.proxy_abi, PROXY_ABI);
        spec.requires_closed_ring_proxy = true;

        for (shape, routes) in [
            (
                Shape::HairpinRing,
                vec![
                    vec![],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                ],
            ),
            (
                Shape::HairpinChain,
                vec![
                    vec![],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                ],
            ),
            (
                Shape::Mesh,
                vec![
                    vec![],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                    vec![(0, 0), (1, 1)],
                ],
            ),
            (
                Shape::Chain,
                vec![vec![], vec![(0, 0), (1, 1)], vec![], vec![]],
            ),
        ] {
            let mut topo = topology.clone();
            topo.shape = shape;
            topo.routes = routes;
            let err = unsafe { RoceTransport::open(&spec, &topo) }
                .err()
                .expect("closed-ring core must not open without CPU ring proxy")
                .to_string();
            assert!(
                err.contains("--roce-ring --roce-proxy"),
                "{shape:?}: {err}"
            );
            assert!(region.iter().all(|byte| *byte == 0x5a));
        }

        let mut ring_spec = spec.clone();
        ring_spec.region_address = 0;
        let err = unsafe { RoceTransport::open(&ring_spec, &topology) }
            .err()
            .expect("null address must fail after collective check")
            .to_string();
        assert!(err.contains("region address is null"), "{err}");

        let mut mesh_spec = spec;
        mesh_spec.requires_closed_ring_proxy = false;
        mesh_spec.region_address = 0;
        topology.shape = Shape::HairpinRing;
        topology.routes = vec![
            vec![],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
        ];
        let err = unsafe { RoceTransport::open(&mesh_spec, &topology) }
            .err()
            .expect("null address must fail after collective check")
            .to_string();
        assert!(err.contains("region address is null"), "{err}");
    }

    #[test]
    fn peer_records_require_one_native_ring_protocol() {
        let size = ROCE_BLOB_BYTES;
        assert_eq!(size, 1176);
        let record = |abi: u32, value: u8| {
            let mut bytes = abi.to_le_bytes().to_vec();
            bytes.extend(vec![value; size]);
            bytes
        };
        let records = vec![record(PROXY_ABI, 0x12), record(PROXY_ABI, 0x34)];
        let expected = [vec![0x12; size], vec![0x34; size]].concat();
        assert_eq!(peer_blobs(&records, 2).unwrap(), expected);
        assert!(peer_blobs(&records, 3).is_err());
        let mut legacy = records.clone();
        legacy[1].truncate(4 + 1168);
        assert!(peer_blobs(&legacy, 2).is_err());
        let mut foreign = records.clone();
        foreign[1] = record(9, 0x34);
        assert!(peer_blobs(&foreign, 2).is_err());
        let mut unversioned = records.clone();
        unversioned[1] = vec![0; size];
        assert!(peer_blobs(&unversioned, 2).is_err());
        let mut truncated = records;
        truncated[1].truncate(3);
        assert!(peer_blobs(&truncated, 2).is_err());
    }

    #[test]
    fn rejects_incompatible_core_and_routes_before_modifying_region() {
        let (region, spec, topology) = specification();
        for case in 0..13 {
            let mut spec = spec.clone();
            let mut topology = topology.clone();
            match case {
                0 => spec.proxy_abi += 1,
                1 => spec.ctrl_offset += 128,
                2 => spec.region_bytes -= 128,
                3 => {
                    topology.routes.pop();
                }
                4 => topology.rails = 0,
                5 => topology.rails = 3,
                6 => topology.routes[0] = vec![(0, 0), (1, 1)],
                7 => topology.routes[1].clear(),
                8 => topology.routes[2] = vec![(0, 0), (1, 1)],
                9 => topology.routes[3][1].0 = 2,
                10 => {
                    topology.gid_indices.pop();
                }
                11 => {
                    topology.direct.pop();
                }
                12 => {
                    topology.hairpin_transit.pop();
                }
                _ => unreachable!(),
            }
            let result = unsafe { RoceTransport::open(&spec, &topology) };
            assert!(
                result.is_err(),
                "invalid transport case {case} passed preflight"
            );
            assert!(region.iter().all(|byte| *byte == 0x5a));
        }
    }

    #[test]
    fn hairpin_open_rejects_more_than_four_ranks_before_modifying_region() {
        let layout = roce_layout(6, 4096, 4096, 4096).unwrap();
        let mut region = vec![0x5a; layout.total_bytes as usize];
        let spec = RoceSpec {
            proxy_abi: PROXY_ABI,
            world: 6,
            rank: 0,
            region_address: region.as_mut_ptr() as u64,
            region_bytes: layout.total_bytes,
            counters_address: 0,
            counters_bytes: 0,
            slot_bytes: 4096,
            pipe_bytes: 4096,
            varlen_bytes: 4096,
            ctrl_offset: layout.ctrl_off,
            requires_closed_ring_proxy: false,
        };
        let full_routes = vec![
            vec![],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
            vec![(0, 0), (1, 1)],
        ];
        for shape in [Shape::HairpinRing, Shape::HairpinChain] {
            let topology = Topology {
                hcas: vec!["rail0".into(), "rail1".into()],
                gid_indices: vec![3, 3],
                traffic_class: 0,
                rails: 2,
                routes: full_routes.clone(),
                direct: vec![false; 6],
                hairpin_transit: vec![false, false, true, true, true, false],
                shape,
                links: super::super::roce_fabric::Links::All,
            };
            let err = unsafe { RoceTransport::open(&spec, &topology) }
                .err()
                .expect("6-rank hairpin transport must be rejected")
                .to_string();
            assert!(err.contains("at most 4 ranks"), "{shape:?}: {err}");
            assert!(err.contains("--roce-proxy"), "{shape:?}: {err}");
            assert!(region.iter().all(|byte| *byte == 0x5a));
        }

        let mut ring_spec = spec;
        ring_spec.region_address = 0;
        let ring_topology = Topology {
            hcas: vec!["rail0".into(), "rail1".into()],
            gid_indices: vec![3, 3],
            traffic_class: 0,
            rails: 2,
            routes: vec![
                vec![],
                vec![(0, 0), (1, 1)],
                vec![],
                vec![],
                vec![],
                vec![(0, 0), (1, 1)],
            ],
            direct: vec![false; 6],
            hairpin_transit: vec![false; 6],
            shape: Shape::Ring,
            links: super::super::roce_fabric::Links::All,
        };
        let err = unsafe { RoceTransport::open(&ring_spec, &ring_topology) }
            .err()
            .expect("null address must fail after world validation")
            .to_string();
        assert!(err.contains("region address is null"), "{err}");
    }

    #[test]
    fn control_errors_stay_poisoned_across_health_checks() {
        let words: [AtomicU32; 8] = std::array::from_fn(|_| AtomicU32::new(0));
        check_control(2, &words).unwrap();
        words[3].store(1, Ordering::Relaxed);
        words[6].store(1, Ordering::Relaxed);
        words[7].store(INVALID_VARLEN_COUNT, Ordering::Relaxed);
        check_control(2, &words).unwrap();
        words[2].store(37, Ordering::Release);
        let error = check_control(2, &words).unwrap_err().to_string();
        assert!(error.contains("variable-length all-gather at sequence 37"));
        assert!(error.contains("rank 1"));
        assert!(error.contains("transport is poisoned"));
        words[7].store(0, Ordering::Relaxed);
        let error = check_control(2, &words).unwrap_err().to_string();
        assert!(error.contains("rank 2 timed out waiting for rank 1, HCA 1"));
        assert!(error.contains("sequence 37"));
        assert!(error.contains("transport is poisoned"));
        assert!(check_control(2, &words).is_err());
    }

    #[test]
    fn lazy_libibverbs_loader_resolves_symbols_or_reports_install_hint() {
        if let Err(text) = ensure_libibverbs() {
            assert!(
                text.contains("libibverbs.so.1") && text.contains("libibverbs1"),
                "unexpected dlopen error: {text}"
            );
        }
    }

    #[test]
    fn roce_create_with_gids_rejects_mismatched_and_out_of_range_gid_indices() {
        let (mut region, spec, _) = specification();
        let names = ["rail0", "rail1"];

        let err = unsafe {
            RoceProxy::create_with_gids(
                spec.world,
                spec.rank,
                &names,
                &[],
                0,
                PROXY_LANES,
                region.as_mut_ptr(),
                spec.region_bytes,
                spec.slot_bytes,
                spec.pipe_bytes,
                spec.varlen_bytes,
            )
        }
        .err()
        .expect("empty gid_indices must fail");
        assert!(err.contains("invalid roce runtime geometry"), "{err}");

        for bad in [-1, 256] {
            let err = unsafe {
                RoceProxy::create_with_gids(
                    spec.world,
                    spec.rank,
                    &names,
                    &[3, bad],
                    0,
                    PROXY_LANES,
                    region.as_mut_ptr(),
                    spec.region_bytes,
                    spec.slot_bytes,
                    spec.pipe_bytes,
                    spec.varlen_bytes,
                )
            }
            .err()
            .expect("out-of-range gid must fail");
            assert!(
                err.contains(&format!("invalid roce gid index {bad} for HCA 1")),
                "{err}"
            );
        }
    }

    #[test]
    fn hairpin_transit_mask_paces_only_multihop_peers() {
        use super::super::roce_fabric::{Endpoint, Fabric, Links};

        let endpoint = |name: &str, address: &str| {
            let (ip, prefix) = address.split_once('/').unwrap();
            Endpoint {
                name: name.into(),
                ipv4: Some((ip.parse().unwrap(), prefix.parse().unwrap())),
                ..Default::default()
            }
        };
        let topology_for =
            |endpoints: &[Vec<Endpoint>], rank: usize, shape: Shape, links: Links| {
                let fabric = Fabric {
                    gid_indices: vec![3; endpoints[rank].len()],
                    traffic_class: 0,
                    endpoints: endpoints[rank].clone(),
                };
                fabric.topology(endpoints, rank, shape, links).unwrap()
            };

        let ring4: Vec<Vec<Endpoint>> = (0..4)
            .map(|rank| {
                let prev = (rank + 3) % 4;
                vec![
                    endpoint("cw0", &format!("10.{}.0.1/30", rank + 1)),
                    endpoint("cw1", &format!("10.{}.1.1/30", rank + 1)),
                    endpoint("ccw0", &format!("10.{}.0.2/30", prev + 1)),
                    endpoint("ccw1", &format!("10.{}.1.2/30", prev + 1)),
                ]
            })
            .collect();
        let topo = topology_for(&ring4, 1, Shape::HairpinRing, Links::All);
        assert_eq!(hairpin_transit_mask(&topo, 1), vec![0, 0, 0, 1]);

        let ring2 = vec![
            vec![
                endpoint("d0", "10.1.0.1/30"),
                endpoint("d1", "10.1.1.1/30"),
            ],
            vec![
                endpoint("d0", "10.1.0.2/30"),
                endpoint("d1", "10.1.1.2/30"),
            ],
        ];
        let topo = topology_for(&ring2, 0, Shape::HairpinRing, Links::All);
        assert_eq!(hairpin_transit_mask(&topo, 0), vec![0, 0]);

        let chain4 = vec![
            vec![
                endpoint("r0", "10.1.0.1/30"),
                endpoint("r1", "10.1.1.1/30"),
            ],
            vec![
                endpoint("l0", "10.1.0.2/30"),
                endpoint("l1", "10.1.1.2/30"),
                endpoint("r0", "10.2.0.1/30"),
                endpoint("r1", "10.2.1.1/30"),
            ],
            vec![
                endpoint("l0", "10.2.0.2/30"),
                endpoint("l1", "10.2.1.2/30"),
                endpoint("r0", "10.3.0.1/30"),
                endpoint("r1", "10.3.1.1/30"),
            ],
            vec![
                endpoint("l0", "10.3.0.2/30"),
                endpoint("l1", "10.3.1.2/30"),
            ],
        ];
        let topo = topology_for(&chain4, 0, Shape::HairpinChain, Links::All);
        assert_eq!(hairpin_transit_mask(&topo, 0), vec![0, 0, 1, 1]);
        let topo = topology_for(&chain4, 1, Shape::HairpinChain, Links::All);
        assert_eq!(hairpin_transit_mask(&topo, 1), vec![0, 0, 0, 1]);

        let switched4: Vec<Vec<Endpoint>> = (0..4)
            .map(|rank| {
                vec![
                    endpoint("f0", &format!("10.1.0.{}/24", rank + 1)),
                    endpoint("f1", &format!("10.2.0.{}/24", rank + 1)),
                ]
            })
            .collect();
        for shape in [Shape::HairpinRing, Shape::HairpinChain] {
            for links in [Links::All, Links::Shared] {
                let topo = topology_for(&switched4, 0, shape, links);
                assert_eq!(
                    hairpin_transit_mask(&topo, 0),
                    vec![0, 0, 0, 0],
                    "{shape:?} {links:?}"
                );
            }
        }
    }
}
