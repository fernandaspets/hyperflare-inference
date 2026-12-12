/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

fn inputs(max_active: usize) -> PrepareInputs {
    PrepareInputs {
        max_active,
        input_staging: 0,
        shard: None,
        integrated: false,
        max_sequence_pages: None,
    }
}

fn prepare(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
) -> Result<Preparation> {
    super::prepare_with_inputs(
        options,
        identity,
        geometry,
        contexts,
        inputs(1),
        &crate::testing::IdentityRegistrar,
    )
}
fn prepare_with_inputs(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    input_staging: u64,
    shard: Option<(usize, usize)>,
) -> Result<Preparation> {
    super::prepare_with_inputs(
        options,
        identity,
        geometry,
        contexts,
        PrepareInputs {
            max_active: 1,
            input_staging,
            shard,
            integrated: false,
            max_sequence_pages: None,
        },
        &crate::testing::IdentityRegistrar,
    )
}

fn test_directory() -> PathBuf {
    static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    std::env::temp_dir().join(format!(
        "flare-offload-disabled-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
}

fn pool(address: &str) -> PoolOptions {
    PoolOptions {
        address: address.into(),
        ca: None,
    }
}

#[test]
fn a_pool_with_shards_keeps_one_local_rank_and_refuses_memory_retention() {
    let mut options = PrefixCacheOffload {
        pool: Some(pool("unix:/run/selene.sock")),
        ..Default::default()
    };
    let local = crate::testing::geometry(64, &[("kv", 4096)], 4096);
    let prepare = |options: &PrefixCacheOffload| {
        prepare_with_inputs(
            options,
            [0; 32],
            vec![local.clone()],
            vec![(0, 0)],
            0,
            Some((1, 2)),
        )
    };
    let Preparation::Store(prepared) = prepare(&options).unwrap() else {
        panic!("no pool store")
    };
    assert_eq!(prepared.geometry.len(), 1);
    assert!(prepared.summary().contains("across rank processes: restores only"));
    assert!(prepared.memory_pool.is_none());
    assert_eq!(prepared.warm_bytes, 0);
    assert_eq!(
        prepared.fingerprint,
        geometry::shard_fingerprint(&local, 1, 2)
    );
    for pooled in [false, true] {
        for disk in [false, true] {
            options.pool = pooled.then(|| pool("unix:/run/selene.sock"));
            options.disk = disk.then(|| test_directory());
            options.memory_bytes = Some(1);
            assert!(
                prepare(&options)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("disk only")
            );
            if let Some(directory) = &options.disk {
                assert!(!directory.exists());
            }
        }
    }
}

fn qualified_rank() -> CacheGeometry {
    let mut g = crate::testing::geometry(64, &[("kv", 4096)], 4096);
    for name in ["kv", "state"] {
        g.codec_fields.push(crate::geometry::CodecField {
            buffer: name.into(),
            offset: 0,
            length: 4096,
            encoding: 0,
        });
    }
    g
}

#[test]
fn restore_placement_preserves_warm_capacity() {
    let memory = 4 << 20;
    let g = qualified_rank();
    for placement in [KvCompression::Off, KvCompression::Cpu] {
        let options = PrefixCacheOffload {
            memory_bytes: Some(memory),
            compression: placement,
            pool: Some(pool("unix:/run/selene.sock")),
            ..Default::default()
        };
        let Preparation::Store(p) = prepare(&options, [0; 32], vec![g.clone()], vec![(0, 0)])
            .unwrap()
        else {
            panic!("missing store")
        };
        let pool = p.memory_pool.unwrap();
        assert_eq!(p.warm_bytes, memory);
        assert_eq!(pool.intake_slots(), 0);
        let warm_slots = (memory / 4096) as usize;
        let warm = pool.allocate(warm_slots).unwrap();
        assert_eq!(pool.free_slots(), 0);
        assert_eq!(pool.bytes(), memory);
        pool.release(warm);
    }
}

#[test]
fn disk_only_restore_preserves_minimum_staging() {
    let directory = test_directory();
    let options = PrefixCacheOffload {
        memory_bytes: Some(0),
        disk: Some(directory.clone()),
        disk_limit: Some(4 << 20),
        ..Default::default()
    };
    for max_active in [1, 9] {
        let Preparation::Store(p) = super::prepare_with_inputs(
            &options,
            [0; 32],
            vec![qualified_rank()],
            vec![(0, 0)],
            inputs(max_active),
            &crate::testing::IdentityRegistrar,
        )
        .unwrap() else {
            panic!("missing disk store")
        };
        let (_, budget) = options
            .headroom_with_inputs(1, &p.layout, inputs(max_active), None)
            .unwrap();
        let pool = p.memory_pool.as_ref().unwrap();
        assert_eq!(pool.bytes(), budget);
        assert!(pool.intake_slots() >= intake_slots(&p.layout, 1));
        assert_eq!(pool.free_slots(), pool.intake_slots());
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn without_a_pool_nothing_for_it_is_budgeted_or_built() {
    let layout = Layout::new(&[crate::testing::geometry(64, &[("kv", 4096)], 4096)]).unwrap();
    assert_eq!(
        PrefixCacheOffload::default()
            .headroom_with_inputs(1, &layout, inputs(1), None)
            .unwrap(),
        (0, 0)
    );
    let tiers = PrefixCacheOffload {
        memory_bytes: Some(1 << 30),
        ..Default::default()
    };
    let pooled = PrefixCacheOffload {
        pool: Some(pool("host:7000")),
        ..tiers.clone()
    };
    let (device, host) = tiers
        .headroom_with_inputs(1, &layout, inputs(1), None)
        .unwrap();
    // Static headroom covers the copier; Hello's regions are budgeted at startup.
    assert_eq!(
        pooled
            .headroom_with_inputs(1, &layout, inputs(1), None)
            .unwrap(),
        (device + STORE_DEVICE_MARGIN_BYTES, host)
    );
    // A pool shares what the CPU reads, so its memory is mapped whole by the device
    // instead of split across ranks.
    let split = tiers
        .headroom_with_inputs(2, &layout, inputs(1), None)
        .unwrap()
        .0;
    let whole = pooled
        .headroom_with_inputs(2, &layout, inputs(1), None)
        .unwrap()
        .0;
    assert!(whole > split + STORE_DEVICE_MARGIN_BYTES, "{whole} {split}");
    let alone = PrefixCacheOffload {
        pool: Some(pool("host:7000")),
        ..Default::default()
    };
    assert!(alone.enabled());
    assert_eq!(
        alone
            .headroom_with_inputs(1, &layout, inputs(1), None)
            .unwrap(),
        (STORE_DEVICE_MARGIN_BYTES, 0)
    );
}

#[test]
fn disabled_preparation_requires_no_geometry_context_or_worker_binding() {
    for options in [
        PrefixCacheOffload::default(),
        PrefixCacheOffload {
            memory_bytes: Some(0),
            ..Default::default()
        },
        PrefixCacheOffload {
            memory_bytes: Some(0),
            disk_limit: Some(0),
            ..Default::default()
        },
    ] {
        let prepared = prepare(&options, [0; 32], Vec::new(), Vec::new()).unwrap();
        assert_eq!(prepared.summary(), "disabled");
        assert!(matches!(&prepared, Preparation::None(reason) if reason == "disabled"));
        assert!(prepared.into_shared().is_none());
    }
}

#[test]
fn zero_disk_limit_does_not_create_a_record_directory() {
    let directory = test_directory();
    let prepared = prepare(
        &PrefixCacheOffload {
            disk: Some(directory.clone()),
            disk_limit: Some(0),
            ..Default::default()
        },
        [0; 32],
        vec![crate::testing::geometry(64, &[("kv", 4096)], 4096)],
        Vec::new(),
    )
    .unwrap();
    let created = directory.exists();
    if created {
        std::fs::remove_dir_all(&directory).unwrap();
    }
    assert!(
        !created,
        "disabled disk store created {}",
        directory.display()
    );
    assert!(prepared.into_shared().is_none());
}

#[test]
fn zero_disk_limit_avoids_disk_setup_when_memory_is_enabled() {
    let directory = test_directory();
    let geometry = vec![crate::testing::geometry(64, &[("kv", 4096)], 4096)];
    let memory_bytes = 4096;
    let error = prepare(
        &PrefixCacheOffload {
            memory_bytes: Some(memory_bytes),
            disk: Some(directory.clone()),
            disk_limit: Some(0),
            ..Default::default()
        },
        [0; 32],
        geometry,
        Vec::new(),
    )
    .err()
    .expect("a memory store requires a CUDA context");
    let created = directory.exists();
    if created {
        std::fs::remove_dir_all(&directory).unwrap();
    }
    assert_eq!(
        error.to_string(),
        "the host prefix store requires at least one rank"
    );
    assert!(
        !created,
        "disabled disk store created {}",
        directory.display()
    );
}

#[test]
fn zero_disk_limit_does_not_lock_or_scan_existing_records() {
    let base = test_directory();
    let geometry = vec![crate::testing::geometry(64, &[("kv", 4096)], 4096)];
    let fingerprint = geometry::fingerprint(&geometry);
    let directory = base.join(record::directory_name(&[0; 32], &fingerprint));
    std::fs::create_dir_all(&directory).unwrap();
    let lock = crate::testing::directory_lock(&directory).unwrap();
    let active_write = directory.join("active-record.tmp");
    std::fs::write(&active_write, b"active writer payload").unwrap();
    let prepared = prepare(
        &PrefixCacheOffload {
            disk: Some(base.clone()),
            disk_limit: Some(0),
            ..Default::default()
        },
        [0; 32],
        geometry,
        Vec::new(),
    )
    .unwrap();
    assert!(prepared.into_shared().is_none());
    assert_eq!(
        std::fs::read(active_write).unwrap(),
        b"active writer payload"
    );
    drop(lock);
    std::fs::remove_dir_all(base).unwrap();
}

#[test]
fn sizes_parse_binary_suffixes_like_the_ignition_configuration() {
    assert_eq!(parse_size("16G").unwrap(), 16 << 30);
    assert_eq!(parse_size("1.5 GiB").unwrap(), 3 << 29);
    assert_eq!(parse_size("512m").unwrap(), 512 << 20);
    assert_eq!(parse_size("2TB").unwrap(), 2 << 40);
    assert_eq!(parse_size("4096").unwrap(), 4096);
    assert_eq!(parse_size("0").unwrap(), 0);
    for text in ["", "G", "16X", "1.2.3G", "-1G", "16 GB extra"] {
        assert!(parse_size(text).is_err(), "{text:?}");
    }
}

#[test]
fn memory_headroom_accounts_for_warm_slots_and_intake() {
    let layout = Layout {
        page_tokens: 64,
        ranks: vec![crate::geometry::RankLayout {
            page_offset: 0,
            plane_offsets: vec![0],
            plane_bytes: vec![32 << 20],
            row_bytes: 8 << 20,
            row_offset: 0,
        }],
        page_record_bytes: 32 << 20,
        row_record_bytes: 8 << 20,
    };
    let mut options = PrefixCacheOffload::default();
    assert_eq!(
        options
            .headroom_with_inputs(2, &layout, inputs(1), None)
            .unwrap(),
        (0, 0)
    );
    let intake = intake_slots(&layout, 1) as u64 * layout.page_record_bytes;
    options.memory_bytes = Some(16 << 30);
    assert_eq!(
        options
            .headroom_with_inputs(2, &layout, inputs(1), None)
            .unwrap(),
        (
            (16u64 << 30).div_ceil(2).div_ceil(512) + STORE_DEVICE_MARGIN_BYTES,
            16 << 30
        )
    );
    options.disk = Some("records".into());
    let host = (16u64 << 30) + intake;
    assert_eq!(
        options
            .headroom_with_inputs(2, &layout, inputs(1), None)
            .unwrap(),
        (host.div_ceil(512) + STORE_DEVICE_MARGIN_BYTES, host)
    );
    options.memory_bytes = Some(0);
    assert_eq!(
        options
            .headroom_with_inputs(2, &layout, inputs(1), None)
            .unwrap(),
        (intake.div_ceil(512) + STORE_DEVICE_MARGIN_BYTES, intake)
    );
    options.memory_bytes = Some(16 << 30);
    options.disk_limit = Some(0);
    assert_eq!(
        options
            .headroom_with_inputs(2, &layout, inputs(1), None)
            .unwrap()
            .1,
        16 << 30
    );
}

#[test]
fn ordinary_input_share_preserves_mapping() {
    assert_eq!(input_memory_bytes(0, true), 0);
    assert_eq!(input_memory_bytes(8192, true), 0);
    assert_eq!(input_memory_bytes(1 << 30, true), 128 << 20);
    assert_eq!(input_memory_bytes(1 << 30, false), 0);
    let layout = Layout {
        page_tokens: 64,
        ranks: vec![crate::geometry::RankLayout {
            page_offset: 0,
            plane_offsets: vec![0],
            plane_bytes: vec![4096],
            row_bytes: 4096,
            row_offset: 0,
        }],
        page_record_bytes: 4096,
        row_record_bytes: 4096,
    };
    let options = PrefixCacheOffload {
        memory_bytes: Some(1 << 30),
        ..Default::default()
    };
    let ordinary = input_memory_bytes(1 << 30, true);
    let (device, host) = options
        .headroom_with_inputs(
            2,
            &layout,
            PrepareInputs {
                input_staging: 4096,
                ..inputs(1)
            },
            None,
        )
        .unwrap();
    assert_eq!(host, 1 << 30);
    assert_eq!(
        device,
        ((1u64 << 30) - ordinary).div_ceil(2).div_ceil(512) + STORE_DEVICE_MARGIN_BYTES
    );
}

#[test]
fn intake_warning_reports_shrinkage_and_the_required_memory() {
    let directory = test_directory();
    let geometry = vec![crate::testing::geometry(64, &[("kv", 4096)], 4096)];
    let layout = Layout::new(&geometry).unwrap();
    let options = PrefixCacheOffload {
        memory_bytes: Some(layout.page_record_bytes * 128),
        disk: Some(directory.clone()),
        disk_limit: Some(1 << 30),
        pool: Some(pool("unix:/run/selene.sock")),
        ..Default::default()
    };
    let build = |options: &PrefixCacheOffload| {
        let Preparation::Store(prepared) = super::prepare_with_inputs(
            options,
            [0; 32],
            geometry.clone(),
            vec![(0, 0)],
            inputs(32),
            &crate::testing::IdentityRegistrar,
        )
        .unwrap() else {
            panic!("no store")
        };
        prepared
    };
    let mut prepared = build(&options);
    let required = intake_slots(&layout, 32);
    let bytes = required as u64 * layout.page_record_bytes;
    for warm in [0, prepared.warm_bytes] {
        prepared.warm_bytes = warm;
        for allocated in [
            required - 1,
            intake_slots(&layout, 1),
            required,
            required + 1,
        ] {
            prepared.memory_pool = Some(
                crate::slab::SlabPool::new(layout.page_record_bytes, 128 + allocated, allocated)
                    .unwrap(),
            );
            let warning = prepared.intake_warning();
            if allocated >= required {
                assert!(warning.is_none());
            } else {
                assert_eq!(
                    warning.unwrap(),
                    format!(
                        "host prefix intake shrunk to {allocated} slots to fit the host budget; \
                     full intake at max concurrency 32 needs {bytes} bytes ({}) of host memory",
                        gibibytes(bytes)
                    )
                );
            }
        }
    }
    drop(prepared);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn pool_only_sizes_registered_capture_and_headroom_for_local_ranks() {
    let options = PrefixCacheOffload {
        pool: Some(pool("unix:/run/selene.sock")),
        ..Default::default()
    };
    for (pages, max_sequence_pages) in [
        (10, None),
        (512, None),
        (512, std::num::NonZeroU64::new(64)),
    ] {
        let mut ranks = vec![crate::testing::geometry(64, &[("kv", 4096)], 8192); 2];
        ranks[0].page_capacity = 8;
        ranks[1].page_capacity = pages;
        let registrar = crate::testing::TrackingRegistrar::default();
        let test_inputs = PrepareInputs {
            max_sequence_pages,
            ..inputs(4)
        };
        let Preparation::Store(prepared) = super::prepare_with_inputs(
            &options,
            [0; 32],
            ranks,
            vec![(0, 0), (1, 1)],
            test_inputs,
            &registrar,
        )
        .unwrap() else {
            panic!("missing capture buffer");
        };
        let layout = &prepared.layout;
        let chain_pages = max_sequence_pages.map_or(pages, |limit| pages.min(limit.get()));
        let slots = intake_slots(layout, 4).max(chain_pages as usize + layout.row_slots());
        if max_sequence_pages.is_some() {
            assert!(slots < intake_slots(layout, 4).max(pages as usize + layout.row_slots()));
        }
        let bytes = slots as u64 * layout.page_record_bytes;
        let buffer = prepared.memory_pool.as_ref().unwrap();
        assert_eq!((buffer.slot_count(), buffer.intake_slots()), (slots, 0));
        assert!(buffer.rank_parts().is_none());
        assert_eq!(registrar.calls.lock().unwrap().len(), 1);
        assert_eq!(prepared.warm_bytes, 0);
        assert!(prepared.intake_warning().is_none());
        assert!(prepared.summary().contains(&format!("pool only: capture buffer {}", gibibytes(bytes))));
        assert_eq!(
            options
                .headroom_with_inputs(2, layout, test_inputs, Some(pages))
                .unwrap(),
            (2 * STORE_DEVICE_MARGIN_BYTES + bytes.div_ceil(512), bytes)
        );
    }
}

struct RecordingFactory {
    maps: std::cell::RefCell<Vec<usize>>,
    closed: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
    fail: Option<usize>,
}
struct ClosingCopier {
    layout: Layout,
    id: usize,
    closed: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
    fail: bool,
}
impl crate::PageCopier for ClosingCopier {
    fn layout(&self) -> &Layout {
        &self.layout
    }
    fn submit(&mut self, _: crate::Job) -> Result<()> {
        Err("no copies expected".into())
    }
    fn poll(&mut self, _: &mut Vec<crate::Reply>) {}
    fn in_flight(&self) -> usize {
        0
    }
    fn close(&mut self) -> Result<()> {
        self.closed.lock().unwrap().push(self.id);
        if self.fail {
            Err("copier failed to drain".into())
        } else {
            Ok(())
        }
    }
}
impl CopierFactory for RecordingFactory {
    fn mapped(
        &self,
        _: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
        pool: &slab::SlabPool,
    ) -> Result<crate::SharedCopier> {
        let mut maps = self.maps.borrow_mut();
        let id = maps.len();
        maps.push(pool.slot_address(slab::Slot(0)));
        Ok(std::sync::Arc::new(std::sync::Mutex::new(ClosingCopier {
            layout: Layout::new(&geometry)?,
            id,
            closed: self.closed.clone(),
            fail: self.fail == Some(id),
        })))
    }
    fn unmapped(
        &self,
        _: &[(usize, i32)],
        _: Vec<CacheGeometry>,
    ) -> Result<Box<dyn crate::PageCopier>> {
        unreachable!()
    }
}

#[test]
fn disk_and_memory_share_one_registration_with_independent_copiers_and_safe_close() {
    for warm in [0, 16 * 4096] {
        for fail in [None, Some(0), Some(1)]
            .into_iter()
            .filter(|fail| warm != 0 || *fail != Some(1))
        {
            let directory = test_directory();
            let registrar = crate::testing::TrackingRegistrar::default();
            let options = PrefixCacheOffload {
                memory_bytes: Some(warm),
                disk: Some(directory.clone()),
                disk_limit: Some(1 << 30),
                ..Default::default()
            };
            let Preparation::Store(prepared) = super::prepare_with_inputs(
                &options,
                [0; 32],
                vec![crate::testing::geometry(64, &[("kv", 4096)], 4096)],
                vec![(0, 0)],
                inputs(1),
                &registrar,
            )
            .unwrap() else {
                panic!("no store")
            };
            assert_eq!(registrar.calls.lock().unwrap().len(), 1);
            let pool = prepared.memory_pool.as_ref().unwrap().clone();
            let slot = pool.allocate_page().unwrap();
            let factory = RecordingFactory {
                maps: Default::default(),
                closed: Default::default(),
                fail,
            };
            let mut store = open(*prepared, &factory).unwrap();
            let maps = factory.maps.borrow();
            assert_eq!(maps.len(), if warm == 0 { 1 } else { 2 });
            assert!(
                maps.iter()
                    .all(|&address| address == pool.slot_address(slab::Slot(0)))
            );
            assert_eq!(store.close().is_err(), fail.is_some());
            let order = factory.closed.lock().unwrap().clone();
            assert_eq!(order, if warm == 0 { vec![0] } else { vec![1, 0] });
            drop(store);
            assert_eq!(*registrar.drops.lock().unwrap(), 0);
            pool.release_page(slot);
            if fail.is_some() {
                assert_eq!(pool.free_slots(), 0);
                assert_eq!(pool.allocate_page(), None);
            }
            drop(pool);
            assert_eq!(
                *registrar.drops.lock().unwrap(),
                usize::from(fail.is_none())
            );
            std::fs::remove_dir_all(directory).unwrap();
        }
    }
}

#[test]
fn intake_sizes_active_rows_and_rounds_warm_memory_down() {
    let directory = test_directory();
    let geometry = vec![crate::testing::geometry(64, &[("kv", 4096)], 3 * 4096)];
    let layout = Layout::new(&geometry).unwrap();
    let active = 32;
    assert_eq!(
        intake_slots(&layout, active),
        2 * active * 3 + 2 * slab::WINDOW_PAGES
    );
    let disk_options = PrefixCacheOffload {
        memory_bytes: Some(17 * 4096 + 1),
        disk: Some(directory.clone()),
        disk_limit: Some(1 << 30),
        pool: Some(pool("unix:/run/selene.sock")),
        ..Default::default()
    };
    let Preparation::Store(prepared) = super::prepare_with_inputs(
        &disk_options,
        [0; 32],
        geometry.clone(),
        vec![(0, 0)],
        inputs(active),
        &crate::testing::IdentityRegistrar,
    )
    .unwrap() else {
        panic!("no store")
    };
    assert!(prepared.intake_warning().is_none());
    let pool_mem = prepared.memory_pool.as_ref().unwrap();
    assert_eq!(pool_mem.intake_slots(), intake_slots(&layout, active));
    assert_eq!(pool_mem.slot_count(), 17 + pool_mem.intake_slots());
    drop(prepared);
    std::fs::remove_dir_all(directory).unwrap();

    // Without local disk, positive warm memory allocates zero intake slots.
    let memory_pool_options = PrefixCacheOffload {
        memory_bytes: Some(17 * 4096 + 1),
        pool: Some(pool("unix:/run/selene.sock")),
        ..Default::default()
    };
    let Preparation::Store(prepared) = super::prepare_with_inputs(
        &memory_pool_options,
        [0; 32],
        geometry,
        vec![(0, 0)],
        inputs(active),
        &crate::testing::IdentityRegistrar,
    )
    .unwrap() else {
        panic!("no store")
    };
    assert!(prepared.intake_warning().is_none());
    let pool_mem = prepared.memory_pool.unwrap();
    assert_eq!(pool_mem.intake_slots(), 0);
    assert_eq!(pool_mem.slot_count(), 17);
}

#[test]
fn intake_shrinks_to_two_full_windows_without_refusing() {
    let layout = Layout::new(&[crate::testing::geometry(64, &[("kv", 4096)], 3 * 4096)]).unwrap();
    let memory = u64::MAX - intake_slots(&layout, 1) as u64 * layout.page_record_bytes;
    let options = PrefixCacheOffload {
        memory_bytes: Some(memory),
        disk: Some("records".into()),
        ..Default::default()
    };
    let (_, host) = options
        .headroom_with_inputs(1, &layout, inputs(64), None)
        .unwrap();
    assert_eq!(
        host - memory,
        intake_slots(&layout, 1) as u64 * layout.page_record_bytes
    );
}

#[test]
fn host_pool_budget_scales_small_socs_and_honors_explicit_limit_override() {
    let mib = 1u64 << 20;
    let gib = 1u64 << 30;
    // <= 16 GiB SoCs use 64 MiB service headroom + total/20.
    assert_eq!(host_service_headroom_bytes(8 * gib), 64 * mib);
    assert_eq!(host_service_headroom_bytes(16 * gib), 64 * mib);
    // Above 16 GiB scales as min(2 GiB, total/32).
    assert_eq!(host_service_headroom_bytes(32 * gib), gib);
    assert_eq!(host_service_headroom_bytes(64 * gib), 2 * gib);
    assert_eq!(host_service_headroom_bytes(128 * gib), 2 * gib);

    // 8 GiB Jetson Orin with 3 GiB available: scaled reserve is 64 MiB + 409.6 MiB,
    // leaving ~2.54 GiB rather than 0 (which an unscaled 2 GiB + total/20 reserve would leave).
    let expected_8g = 3 * gib - (64 * mib + (8 * gib) / HOST_SYSTEM_SHARE);
    assert_eq!(host_pool_budget_from(3 * gib, 8 * gib, 0, true), expected_8g);
    // Explicit limit bypasses implicit service/system reserves.
    assert_eq!(host_pool_budget_from(3 * gib, 8 * gib, 512 * mib, false), 3 * gib - 512 * mib);
    assert_eq!(host_pool_budget_from(3 * gib, 128 * gib, 512 * mib, false), 3 * gib - 512 * mib);
}

#[test]
fn prepare_with_inputs_budget_avoids_post_kv_alloc_shrinkage_and_capture_failure() {
    let directory = test_directory();
    let g = qualified_rank();
    let layout = Layout::new(std::slice::from_ref(&g)).unwrap();
    let full_intake = intake_slots(&layout, 16) as u64 * layout.page_record_bytes;
    let options = PrefixCacheOffload {
        memory_bytes: Some(8 * layout.page_record_bytes),
        disk: Some(directory.clone()),
        disk_limit: Some(1 << 30),
        pool: Some(pool("unix:/run/selene.sock")),
        ..Default::default()
    };
    for integrated in [false, true] {
        // Explicit pre-planned host budget preserves exact reserved intake slots.
        let Preparation::Store(prepared) = super::prepare_with_inputs_budget(
            &options,
            [0; 32],
            vec![g.clone()],
            vec![(0, 0)],
            PrepareInputs {
                integrated,
                ..inputs(16)
            },
            Some(full_intake),
            &crate::testing::IdentityRegistrar,
        )
        .unwrap() else {
            panic!("missing store");
        };
        let pool_mem = prepared.memory_pool.as_ref().unwrap();
        assert_eq!(
            pool_mem.intake_slots(),
            intake_slots(&layout, if integrated { 1 } else { 16 })
        );
        assert!(prepared.intake_warning().is_none());
        drop(prepared);
    }
    std::fs::remove_dir_all(directory).unwrap();

    // Pool-only capture honors the pre-planned host budget without failing post-KV-alloc.
    let mut ranked = g;
    ranked.page_capacity = 256;
    let capture_opts = PrefixCacheOffload {
        pool: Some(pool("unix:/run/selene.sock")),
        ..Default::default()
    };
    let capture_bytes = (256 + layout.row_slots() as u64) * layout.page_record_bytes;
    for integrated in [false, true] {
        let Preparation::Store(captured) = super::prepare_with_inputs_budget(
            &capture_opts,
            [0; 32],
            vec![ranked.clone()],
            vec![(0, 0)],
            PrepareInputs {
                integrated,
                ..inputs(4)
            },
            Some(capture_bytes),
            &crate::testing::IdentityRegistrar,
        )
        .unwrap() else {
            panic!("missing capture store");
        };
        assert_eq!(
            captured.memory_pool.as_ref().unwrap().slot_count(),
            256 + layout.row_slots()
        );
    }
}

struct UnsupportedSplitRegistrar {
    inner: crate::testing::TrackingRegistrar,
    split_error: Option<&'static str>,
}

impl crate::HostRegistrar for UnsupportedSplitRegistrar {
    fn register(
        &self,
        context: usize,
        address: usize,
        bytes: usize,
    ) -> Result<Box<dyn crate::Registration>> {
        self.inner.register(context, address, bytes)
    }

    fn map_split(&self, _requests: &[(usize, i32, usize)]) -> Result<Box<dyn crate::SplitMapping>> {
        Err(self
            .split_error
            .unwrap_or("HOST_NUMA split mapping unsupported")
            .into())
    }

    fn try_map_split(
        &self,
        _requests: &[(usize, i32, usize)],
    ) -> Result<Option<Box<dyn crate::SplitMapping>>> {
        match self.split_error {
            Some(err) => Err(err.into()),
            None => Ok(None),
        }
    }
}

#[test]
fn memory_only_falls_back_to_registered_mapping_when_host_numa_split_is_unsupported() {
    let options = PrefixCacheOffload {
        memory_bytes: Some(16 * 4096),
        ..Default::default()
    };
    let geometry = vec![crate::testing::geometry(64, &[("kv", 4096)], 4096)];
    let registrar = UnsupportedSplitRegistrar {
        inner: crate::testing::TrackingRegistrar::default(),
        split_error: None,
    };
    let Preparation::Store(prepared) = super::prepare_with_inputs(
        &options,
        [0; 32],
        geometry.clone(),
        vec![(0, 0)],
        inputs(1),
        &registrar,
    )
    .unwrap() else {
        panic!("missing memory store");
    };
    let pool = prepared.memory_pool.as_ref().unwrap();
    assert!(pool.registered());
    assert!(pool.rank_parts().is_none());
    assert_eq!(registrar.inner.calls.lock().unwrap().len(), 1);

    // Real split allocation errors (e.g. OOM) must propagate rather than falling back.
    let oom = UnsupportedSplitRegistrar {
        inner: crate::testing::TrackingRegistrar::default(),
        split_error: Some("out of memory"),
    };
    let error = super::prepare_with_inputs(
        &options,
        [0; 32],
        geometry,
        vec![(0, 0)],
        inputs(1),
        &oom,
    )
    .err()
    .expect("OOM must not fall back");
    assert!(error.to_string().contains("out of memory"));
    assert!(oom.inner.calls.lock().unwrap().is_empty());
}

#[test]
fn integrated_disk_only_bounds_intake_without_warning_and_preserves_other_modes() {
    let geometry = vec![crate::testing::geometry(64, &[("kv", 4096)], 5 * 4096)];
    let layout = Layout::new(&geometry).unwrap();
    let active = 32;
    let bounded = intake_slots(&layout, 1);
    let full = intake_slots(&layout, active);
    assert!(bounded < full);
    let bounded_bytes = bounded as u64 * layout.page_record_bytes;
    let full_bytes = full as u64 * layout.page_record_bytes;

    let directory = test_directory();
    let disk_only = PrefixCacheOffload {
        memory_bytes: Some(0),
        disk: Some(directory.clone()),
        disk_limit: Some(1 << 30),
        ..Default::default()
    };
    assert!(disk_only.disk_only());
    let integrated_inputs = PrepareInputs {
        integrated: true,
        ..inputs(active)
    };
    let (device, host) = disk_only
        .headroom_with_inputs(1, &layout, integrated_inputs, None)
        .unwrap();
    assert_eq!(host, bounded_bytes);
    assert_eq!(
        device,
        bounded_bytes.div_ceil(512) + STORE_DEVICE_MARGIN_BYTES
    );

    // Integrated disk-only stays bounded at two streaming windows across tight (`0`),
    // small-SoC (`8 GiB`), and generous explicit `--memory-limit` (`128 GiB`) budgets,
    // without post-KV shrinkage or false warnings.
    let mib = 1u64 << 20;
    let gib = 1u64 << 30;
    let soc_budget = host_pool_budget_from(3 * gib, 8 * gib, 0, true);
    let explicit_limit_budget = host_pool_budget_from(80 * gib, 128 * gib, 512 * mib, false);
    for budget in [0, bounded_bytes, soc_budget, explicit_limit_budget] {
        assert_eq!(
            disk_only
                .headroom_with_inputs_for_budget(1, &layout, integrated_inputs, None, budget)
                .unwrap()
                .1,
            bounded_bytes
        );
        let Preparation::Store(prepared) = super::prepare_with_inputs_budget(
            &disk_only,
            [0; 32],
            geometry.clone(),
            vec![(0, 0)],
            integrated_inputs,
            Some(budget),
            &crate::testing::IdentityRegistrar,
        )
        .unwrap() else {
            panic!("no disk store")
        };
        assert_eq!(prepared.required_intake, bounded);
        assert_eq!(prepared.sized_concurrency, 1);
        assert!(prepared.intake_warning().is_none());
        let integrated_pool = prepared.memory_pool.as_ref().unwrap();
        assert_eq!(
            (integrated_pool.slot_count(), integrated_pool.intake_slots()),
            (bounded, bounded)
        );
        drop(prepared);
    }

    // Discrete disk-only shrunk to the same two-window floor via `prepare_with_inputs_budget`
    // warns for the full `active` concurrency.
    let (_, shrunk_host) = disk_only
        .headroom_with_inputs_for_budget(1, &layout, inputs(active), None, 0)
        .unwrap();
    assert_eq!(shrunk_host, bounded_bytes);
    let Preparation::Store(discrete) = super::prepare_with_inputs_budget(
        &disk_only,
        [0; 32],
        geometry.clone(),
        vec![(0, 0)],
        inputs(active),
        Some(0),
        &crate::testing::IdentityRegistrar,
    )
    .unwrap() else {
        panic!("no discrete disk store")
    };
    assert_eq!(discrete.required_intake, full);
    assert_eq!(discrete.sized_concurrency, active);
    let discrete_pool = discrete.memory_pool.as_ref().unwrap();
    assert_eq!(
        (discrete_pool.slot_count(), discrete_pool.intake_slots()),
        (bounded, bounded)
    );
    let warning = discrete.intake_warning().unwrap();
    assert!(
        warning.contains(&format!("max concurrency {active}")),
        "{warning}"
    );
    drop(discrete);

    // Discrete GPUs keep concurrency-scaled intake; integrated GPUs with nonzero warm memory
    // (composite or memory-only) also bound intake to two streaming windows without warnings.
    let (_, discrete_host) = disk_only
        .headroom_with_inputs(1, &layout, inputs(active), None)
        .unwrap();
    assert_eq!(discrete_host, full_bytes);

    let warm_bytes = 16 * layout.page_record_bytes;
    let warm_and_disk = PrefixCacheOffload {
        memory_bytes: Some(warm_bytes),
        disk: Some(directory.clone()),
        disk_limit: Some(1 << 30),
        ..Default::default()
    };
    assert!(!warm_and_disk.disk_only());
    let (_, warm_host) = warm_and_disk
        .headroom_with_inputs_for_budget(1, &layout, integrated_inputs, None, soc_budget)
        .unwrap();
    assert_eq!(warm_host, warm_bytes + bounded_bytes);
    let Preparation::Store(warm_prepared) = super::prepare_with_inputs_budget(
        &warm_and_disk,
        [0; 32],
        geometry.clone(),
        vec![(0, 0)],
        integrated_inputs,
        Some(warm_host - warm_bytes),
        &crate::testing::IdentityRegistrar,
    )
    .unwrap() else {
        panic!("no warm+disk store")
    };
    assert_eq!(warm_prepared.required_intake, bounded);
    assert_eq!(warm_prepared.sized_concurrency, 1);
    assert_eq!(
        warm_prepared.memory_pool.as_ref().unwrap().intake_slots(),
        bounded
    );
    assert!(warm_prepared.intake_warning().is_none());
    drop(warm_prepared);

    let warm_only = PrefixCacheOffload {
        memory_bytes: Some(warm_bytes),
        ..Default::default()
    };
    let (_, warm_only_host) = warm_only
        .headroom_with_inputs_for_budget(1, &layout, integrated_inputs, None, soc_budget)
        .unwrap();
    assert_eq!(warm_only_host, warm_bytes);
    let (_, discrete_warm_host) = warm_and_disk
        .headroom_with_inputs_for_budget(1, &layout, inputs(active), None, soc_budget)
        .unwrap();
    assert_eq!(discrete_warm_host, warm_bytes + full_bytes);

    let disabled_disk = PrefixCacheOffload {
        disk_limit: Some(0),
        ..disk_only
    };
    assert!(!disabled_disk.disk_only());
    assert_eq!(
        disabled_disk
            .headroom_with_inputs(1, &layout, integrated_inputs, None)
            .unwrap(),
        (0, 0)
    );

    let pool_only = PrefixCacheOffload {
        memory_bytes: Some(0),
        pool: Some(pool("unix:/run/selene.sock")),
        ..Default::default()
    };
    let pages = 32u64;
    let (_, pool_host) = pool_only
        .headroom_with_inputs(1, &layout, integrated_inputs, Some(pages))
        .unwrap();
    let expected_capture =
        full.max(pages as usize + layout.row_slots()) as u64 * layout.page_record_bytes;
    assert_eq!(pool_host, expected_capture);

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn degraded_disk_with_pool_stays_restore_only_under_planned_budget() {
    let directory = test_directory();
    std::fs::create_dir_all(&directory).unwrap();
    let blocker = directory.join("not-a-directory");
    std::fs::write(&blocker, b"file").unwrap();

    let mut rank = crate::testing::geometry(64, &[("kv", 4096)], 5 * 4096);
    rank.page_capacity = 512;
    let geometry = vec![rank];
    let layout = Layout::new(&geometry).unwrap();
    let bounded_bytes = intake_slots(&layout, 1) as u64 * layout.page_record_bytes;
    let options = PrefixCacheOffload {
        memory_bytes: Some(0),
        disk: Some(blocker.join("records")),
        disk_limit: Some(1 << 30),
        pool: Some(pool("unix:/run/selene.sock")),
        ..Default::default()
    };
    assert!(options.disk_only());
    assert!(!options.pool_only());

    for (integrated, host_budget) in [(true, Some(bounded_bytes)), (false, None)] {
        let registrar = crate::testing::TrackingRegistrar::default();
        let Preparation::Store(prepared) = super::prepare_with_inputs_budget(
            &options,
            [0; 32],
            geometry.clone(),
            vec![(0, 0)],
            PrepareInputs {
                integrated,
                ..inputs(16)
            },
            host_budget,
            &registrar,
        )
        .unwrap() else {
            panic!("expected restore-only pool store when disk setup fails")
        };
        assert!(prepared.memory_pool.is_none());
        assert!(prepared.intake_warning().is_none());
        assert!(registrar.calls.lock().unwrap().is_empty());
        assert_eq!(
            prepared.summary(),
            "no local prefix cache available: restores only"
        );
    }

    std::fs::remove_dir_all(directory).unwrap();
}

struct SyntheticSplitMapping {
    base: usize,
    nbytes: usize,
    part_offsets: Vec<usize>,
}

impl crate::SplitMapping for SyntheticSplitMapping {
    fn address(&self) -> usize {
        self.base
    }

    fn nbytes(&self) -> usize {
        self.nbytes
    }

    fn part_address(&self, index: usize) -> usize {
        self.base + self.part_offsets[index]
    }
}

struct SplitFixtureRegistrar;

impl crate::HostRegistrar for SplitFixtureRegistrar {
    fn register(
        &self,
        _context: usize,
        _address: usize,
        _bytes: usize,
    ) -> Result<Box<dyn crate::Registration>> {
        Err("contiguous registration should not run for a split pool".into())
    }

    fn map_split(&self, requests: &[(usize, i32, usize)]) -> Result<Box<dyn crate::SplitMapping>> {
        let mut offset = 0usize;
        let mut part_offsets = Vec::with_capacity(requests.len());
        for &(_, _, bytes) in requests {
            part_offsets.push(offset);
            offset += bytes;
        }
        Ok(Box::new(SyntheticSplitMapping {
            base: 0x4000_0000,
            nbytes: offset,
            part_offsets,
        }))
    }
}

#[test]
fn prepare_reports_split_by_rank_timings_and_steps() {
    let options = PrefixCacheOffload {
        memory_bytes: Some(16 * 4096),
        ..Default::default()
    };
    let geometry = vec![crate::testing::geometry(64, &[("kv", 4096)], 4096)];
    let mut steps = Vec::new();
    let Preparation::Store(mut prepared) = super::prepare_with_inputs_budget_with_progress(
        &options,
        [0; 32],
        geometry,
        vec![(0, 0)],
        inputs(1),
        None,
        &SplitFixtureRegistrar,
        |step| steps.push(step.to_owned()),
    )
    .unwrap() else {
        panic!("missing memory store");
    };
    let (size, slot_count, has_rank_parts) = {
        let pool = prepared.memory_pool.as_ref().unwrap();
        (
            gibibytes(pool.bytes()),
            pool.slot_count(),
            pool.rank_parts().is_some(),
        )
    };
    assert!(has_rank_parts);
    assert_eq!(steps, vec![format!("allocating {size} split host slab")]);
    assert!(prepared.timings.slab_populate.is_some());
    assert!(prepared.timings.cuda_register.is_none());
    assert!(prepared.timings.disk_scan.is_none());

    prepared.timings.slab_populate = Some(Duration::from_millis(1_200));
    assert_eq!(
        prepared.summary(),
        format!("memory {size} ({slot_count} slots, split by rank, allocate 1.2s)")
    );
}

#[test]
fn prepare_reports_split_fallback_to_contiguous_timings_and_steps() {
    let options = PrefixCacheOffload {
        memory_bytes: Some(16 * 4096),
        ..Default::default()
    };
    let geometry = vec![crate::testing::geometry(64, &[("kv", 4096)], 4096)];
    let registrar = UnsupportedSplitRegistrar {
        inner: crate::testing::TrackingRegistrar::default(),
        split_error: None,
    };
    let mut steps = Vec::new();
    let Preparation::Store(mut prepared) = super::prepare_with_inputs_budget_with_progress(
        &options,
        [0; 32],
        geometry,
        vec![(0, 0)],
        inputs(1),
        None,
        &registrar,
        |step| steps.push(step.to_owned()),
    )
    .unwrap() else {
        panic!("missing memory store");
    };
    let (size, slot_count, has_rank_parts) = {
        let pool = prepared.memory_pool.as_ref().unwrap();
        (
            gibibytes(pool.bytes()),
            pool.slot_count(),
            pool.rank_parts().is_some(),
        )
    };
    assert!(!has_rank_parts);
    assert_eq!(
        steps,
        vec![
            format!("allocating {size} split host slab"),
            format!("populating {size} host slab"),
            format!("registering {size} host slab with CUDA"),
        ]
    );
    assert!(prepared.timings.slab_populate.is_some());
    assert!(prepared.timings.cuda_register.is_some());
    assert!(prepared.timings.disk_scan.is_none());

    prepared.timings = PrepareTimings {
        slab_populate: Some(Duration::from_millis(2_400)),
        cuda_register: Some(Duration::from_millis(700)),
        disk_scan: None,
    };
    assert_eq!(
        prepared.summary(),
        format!("memory {size} ({slot_count} slots, populate 2.4s, register 0.7s)")
    );
}

#[test]
fn prepare_reports_contiguous_and_disk_timings_and_steps() {
    let directory = test_directory();
    let options = PrefixCacheOffload {
        memory_bytes: Some(16 * 4096),
        disk: Some(directory.clone()),
        disk_limit: Some(1 << 30),
        ..Default::default()
    };
    let geometry = vec![crate::testing::geometry(64, &[("kv", 4096)], 4096)];
    let mut steps = Vec::new();
    let Preparation::Store(mut prepared) = super::prepare_with_inputs_budget_with_progress(
        &options,
        [0; 32],
        geometry,
        vec![(0, 0)],
        inputs(1),
        None,
        &crate::testing::IdentityRegistrar,
        |step| steps.push(step.to_owned()),
    )
    .unwrap() else {
        panic!("missing composite store");
    };
    let (size, slot_count) = {
        let pool = prepared.memory_pool.as_ref().unwrap();
        (gibibytes(pool.bytes()), pool.slot_count())
    };
    let record_dir = prepared
        .resolved
        .directory
        .as_ref()
        .unwrap()
        .display()
        .to_string();
    assert_eq!(
        steps,
        vec![
            format!("populating {size} host slab"),
            format!("registering {size} host slab with CUDA"),
            "scanning disk records".to_owned(),
        ]
    );
    assert!(prepared.timings.slab_populate.is_some());
    assert!(prepared.timings.cuda_register.is_some());
    assert!(prepared.timings.disk_scan.is_some());

    prepared.timings = PrepareTimings {
        slab_populate: Some(Duration::from_millis(12_300)),
        cuda_register: Some(Duration::from_millis(4_800)),
        disk_scan: Some(Duration::from_millis(900)),
    };
    assert_eq!(
        prepared.summary(),
        format!(
            "memory {size} ({slot_count} slots, populate 12.3s, register 4.8s) · disk {record_dir} (limit {}, 0 records, staged, scan 0.9s)",
            gibibytes(1 << 30),
        )
    );
    drop(prepared);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn prepare_restore_only_emits_no_steps_and_preserves_summary() {
    let directory = test_directory();
    std::fs::create_dir_all(&directory).unwrap();
    let blocker = directory.join("not-a-directory");
    std::fs::write(&blocker, b"file").unwrap();

    let degraded_options = PrefixCacheOffload {
        memory_bytes: Some(0),
        disk: Some(blocker.join("records")),
        disk_limit: Some(1 << 30),
        pool: Some(pool("unix:/run/selene.sock")),
        ..Default::default()
    };
    let mut steps = Vec::new();
    let Preparation::Store(degraded) = super::prepare_with_inputs_budget_with_progress(
        &degraded_options,
        [0; 32],
        vec![crate::testing::geometry(64, &[("kv", 4096)], 4096)],
        vec![(0, 0)],
        inputs(1),
        None,
        &crate::testing::IdentityRegistrar,
        |step| steps.push(step.to_owned()),
    )
    .unwrap() else {
        panic!("missing degraded restore-only store");
    };
    assert!(steps.is_empty());
    assert_eq!(degraded.timings, PrepareTimings::default());
    assert_eq!(
        degraded.summary(),
        "no local prefix cache available: restores only"
    );

    let shard_options = PrefixCacheOffload {
        pool: Some(pool("unix:/run/selene.sock")),
        ..Default::default()
    };
    let Preparation::Store(sharded) = super::prepare_with_inputs_budget_with_progress(
        &shard_options,
        [0; 32],
        vec![crate::testing::geometry(64, &[("kv", 4096)], 4096)],
        vec![(0, 0)],
        PrepareInputs {
            shard: Some((1, 2)),
            ..inputs(1)
        },
        None,
        &crate::testing::IdentityRegistrar,
        |step| steps.push(step.to_owned()),
    )
    .unwrap() else {
        panic!("missing sharded restore-only store");
    };
    assert!(steps.is_empty());
    assert_eq!(sharded.timings, PrepareTimings::default());
    assert_eq!(
        sharded.summary(),
        "pool only across rank processes: restores only"
    );

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn positive_memory_without_disk_allocates_exact_warm_slots_and_rejects_subpage_budget() {
    let geometry = vec![crate::testing::geometry(64, &[("kv", 8192)], 8192)];
    let layout = Layout::new(&geometry).unwrap();
    let memory = 128 * layout.page_record_bytes;
    let input_share = input_memory_bytes(memory, true);
    let checkpoint_slots = ((memory - input_share) / layout.page_record_bytes) as usize;

    for with_pool in [false, true] {
        let options = PrefixCacheOffload {
            memory_bytes: Some(memory),
            pool: with_pool.then(|| pool("unix:/run/selene.sock")),
            ..Default::default()
        };
        let (_, host) = options
            .headroom_with_inputs(
                1,
                &layout,
                PrepareInputs {
                    input_staging: 4096,
                    ..inputs(32)
                },
                None,
            )
            .unwrap();
        assert_eq!(host, memory);

        let registrar: &dyn crate::HostRegistrar = if options.pool.is_some() {
            &crate::testing::IdentityRegistrar
        } else {
            &SplitFixtureRegistrar
        };
        let Preparation::Store(prepared) = super::prepare_with_inputs(
            &options,
            [0; 32],
            geometry.clone(),
            vec![(0, 0)],
            PrepareInputs {
                input_staging: 4096,
                ..inputs(32)
            },
            registrar,
        )
        .unwrap() else {
            panic!("missing store");
        };
        let slab = prepared.memory_pool.as_ref().unwrap();
        assert_eq!(slab.intake_slots(), 0);
        assert_eq!(slab.slot_count(), checkpoint_slots);
        assert!(prepared.intake_warning().is_none());
        assert_eq!(
            prepared.inputs.as_ref().unwrap().stats().memory_limit,
            input_share
        );
    }

    // Warm memory smaller than one page record without local disk fails cleanly.
    let tiny = PrefixCacheOffload {
        memory_bytes: Some(layout.page_record_bytes - 1),
        ..Default::default()
    };
    let err = super::prepare_with_inputs(
        &tiny,
        [0; 32],
        geometry,
        vec![(0, 0)],
        inputs(1),
        &crate::testing::IdentityRegistrar,
    )
    .err()
    .expect("sub-page memory budget must fail cleanly");
    assert!(
        err.to_string().contains("smaller than one"),
        "{err}"
    );
}

#[test]
fn capture_headroom_decouples_warm_retention_from_disk_streaming_reserve() {
    let geometry = vec![crate::testing::geometry(64, &[("kv", 4096)], 24 * 4096)];
    let layout = Layout::new(&geometry).unwrap();
    assert_eq!(layout.row_slots(), 24);
    let streaming_reserve = intake_slots(&layout, 32);
    assert_eq!(streaming_reserve, 2 * 32 * 24 + 2 * crate::slab::WINDOW_PAGES);

    // Inside a 2,123-slot warm retention region, foreground capture headroom is bounded
    // at 5% (106 slots), decoupled from the 1,664-slot disk streaming reserve.
    let retention_slots = 2123usize;
    let headroom = capture_headroom_slots(&layout, retention_slots);
    assert_eq!(headroom, 106);
    assert!(headroom < streaming_reserve / 10);
    assert_eq!(capture_headroom_slots(&layout, 0), 0);

    // Small warm regions respect the 10% ceiling and 2 * row_slots floor.
    assert_eq!(capture_headroom_slots(&layout, 100), 10);
    assert_eq!(capture_headroom_slots(&layout, 600), 48);
}

#[cfg(unix)]
#[test]
fn host_memory_bytes_reports_positive_bounded_snapshot() {
    let (available, total) = super::host_memory_bytes().expect("host memory query");
    assert!(total > 0);
    assert!(available <= total);
}

#[test]
fn startup_attach_per_rank_issues_distinct_single_rank_bindings() {
    let geometry = vec![crate::testing::geometry(64, &[("kv", 8192)], 8192)];
    let layout = Layout::new(&geometry).unwrap();
    let options = PrefixCacheOffload {
        memory_bytes: Some(16 * layout.page_record_bytes),
        ..Default::default()
    };
    let mut preps = Vec::new();
    for rank in 0..2 {
        preps.push(
            super::prepare_with_inputs(
                &options,
                [rank as u8; 32],
                geometry.clone(),
                vec![(rank + 1, rank as i32)],
                inputs(4),
                &SplitFixtureRegistrar,
            )
            .unwrap(),
        );
    }
    let mut startup = super::Startup::default();
    let summary = startup.attach_per_rank(preps).unwrap();
    assert!(summary.starts_with("2 independent ranks"), "{summary}");
    assert!(startup.shared().is_none());

    let b0 = startup.binding(0).expect("rank 0 binding");
    let b1 = startup.binding(1).expect("rank 1 binding");
    assert!(startup.binding(2).is_none());
    assert!(!b0.shares(&b1));
    assert_eq!(b0.rank(), 0);
    assert_eq!(b1.rank(), 1);
    assert!(!b0.has_pool());
    assert!(!b0.sharded());
    assert_eq!(b0.geometry_ranks(), Some(1));
    assert_eq!(b1.geometry_ranks(), Some(1));

    assert!(b0.take().is_some());
    assert!(b0.take().is_none());
    assert!(b1.take().is_some());
    assert!(b1.take().is_none());

    // Mixed Store / None preparations fail closed.
    let mixed = vec![
        super::Preparation::None("disabled".to_owned()),
        super::prepare_with_inputs(
            &options,
            [9; 32],
            geometry,
            vec![(1, 0)],
            inputs(4),
            &SplitFixtureRegistrar,
        )
        .unwrap(),
    ];
    assert!(startup.attach_per_rank(mixed).is_err());

    startup.reset();
    assert!(startup.binding(0).is_none());
}

#[test]
fn prepare_shared_dp_ep_builds_single_rank_layout_and_rejects_mismatched_ranks() {
    let g0 = crate::testing::geometry(64, &[("kv", 8192)], 8192);
    let layout1 = Layout::new(&[g0.clone()]).unwrap();
    let options = PrefixCacheOffload {
        memory_bytes: Some(32 * layout1.page_record_bytes),
        ..Default::default()
    };
    let geoms = vec![g0.clone(); 4];
    let ctxs = vec![(1, 0), (2, 1), (3, 2), (4, 3)];
    let Preparation::Store(prepared) = super::prepare_shared_dp_ep_with_scan_progress(
        &options,
        [0x42; 32],
        geoms,
        ctxs.clone(),
        inputs(8),
        None,
        &crate::testing::IdentityRegistrar,
        |_| {},
        None,
    )
    .unwrap() else {
        panic!("expected shared DP-EP store preparation");
    };
    assert!(prepared.data_parallel_shared);
    assert_eq!(prepared.geometry.len(), 4);
    assert_eq!(prepared.layout.ranks.len(), 1);
    assert_eq!(prepared.layout.page_record_bytes, layout1.page_record_bytes);
    assert!(
        prepared
            .memory_pool
            .as_ref()
            .expect("memory pool")
            .rank_parts()
            .is_none(),
        "shared DP-EP pool must be portable/unsplit so all ranks can access every slab"
    );
    assert!(prepared.summary().contains("shared across 4 DP-EP ranks"));

    // Mismatched rank layout must fail closed.
    let mut bad_geoms = vec![g0.clone(); 4];
    bad_geoms[2] = crate::testing::geometry(64, &[("kv", 16384)], 8192);
    assert!(
        super::prepare_shared_dp_ep_with_scan_progress(
            &options,
            [0x42; 32],
            bad_geoms,
            ctxs.clone(),
            inputs(8),
            None,
            &crate::testing::IdentityRegistrar,
            |_| {},
            None,
        )
        .is_err()
    );

    // Remote pool must fail closed on shared DP-EP.
    let pool_opts = PrefixCacheOffload {
        pool: Some(crate::pool::PoolOptions {
            address: "127.0.0.1:9001".into(),
            ca: None,
        }),
        ..options
    };
    assert!(
        super::prepare_shared_dp_ep_with_scan_progress(
            &pool_opts,
            [0x42; 32],
            vec![g0; 4],
            ctxs,
            inputs(8),
            None,
            &crate::testing::IdentityRegistrar,
            |_| {},
            None,
        )
        .is_err()
    );
}

#[test]
fn shared_dp_ep_store_routes_target_rank_dedups_concurrent_work_and_drains_cleanly() {
    use crate::{
        CheckpointId, History, HostStore, InboundTicket, PageId, StateSlotId, StoreEvent,
        StoreOutcome, StoreReason,
        copier::{Direction, Job, PageCopier, Reply},
        memory::MemoryStore,
        slab::SlabPool,
        testing::{Ids, TestHistory, checkpoint},
    };
    use std::sync::{Arc, Mutex};

    struct RecordingCopier {
        layout: Layout,
        submitted: Vec<Job>,
        pending: Vec<Job>,
        hold: bool,
        closed: bool,
    }
    impl PageCopier for RecordingCopier {
        fn layout(&self) -> &Layout {
            &self.layout
        }
        fn submit(&mut self, job: Job) -> crate::Result<()> {
            self.submitted.push(job.clone());
            self.pending.push(job);
            Ok(())
        }
        fn poll(&mut self, replies: &mut Vec<Reply>) {
            if self.hold {
                return;
            }
            for job in self.pending.drain(..) {
                let bytes = (job.pages.len() as u64) * self.layout.page_record_bytes
                    + if job.row.is_some() {
                        self.layout.row_record_bytes
                    } else {
                        0
                    };
                replies.push(Reply {
                    id: job.id,
                    window: job.window,
                    direction: job.direction,
                    result: Ok(()),
                    bytes,
                    elapsed: Duration::from_micros(50),
                    active_elapsed: Some(Duration::from_micros(50)),
                });
            }
        }
        fn in_flight(&self) -> usize {
            self.pending.len()
        }
        fn close(&mut self) -> crate::Result<()> {
            self.closed = true;
            Ok(())
        }
    }

    let g = crate::testing::geometry(64, &[("kv", 8192)], 8192);
    let layout = Layout::new(&[g]).unwrap();
    let pool = SlabPool::sized(&layout, 64 * layout.page_record_bytes, 8).unwrap();
    let copier_inner = Arc::new(Mutex::new(RecordingCopier {
        layout: layout.clone(),
        submitted: Vec::new(),
        pending: Vec::new(),
        hold: true,
        closed: false,
    }));
    let copier: crate::SharedCopier = copier_inner.clone();
    let mem = MemoryStore::new([0x42; 32], pool, copier).unwrap();
    let mut handles = super::share_across_dp_ep_ranks(Box::new(mem), 4).unwrap();

    // Rank 0 publishes checkpoint A (local CheckpointId 1).
    let mut ids = Ids::new();
    let mut hist_a = TestHistory::new([0x42; 32]);
    let toks_a: Vec<u32> = (100..356).collect();
    hist_a.append(&toks_a, &[]).unwrap();
    let mut ckpt_a = checkpoint(
        &mut ids,
        &hist_a,
        256,
        None,
        (0..4).map(PageId).collect(),
        4,
        StateSlotId(1),
    );
    ckpt_a.id = CheckpointId::new(1);
    assert_eq!(handles[0].store(&ckpt_a).unwrap(), StoreOutcome::Queued);

    // Duplicate concurrent store of identical key A from Rank 1 retries cleanly with Inflight.
    assert_eq!(
        handles[1].store(&ckpt_a).unwrap(),
        StoreOutcome::Retry(StoreReason::Inflight)
    );

    // Concurrently, Rank 1 publishes distinct checkpoint B ALSO using local CheckpointId 1.
    let mut hist_b = TestHistory::new([0x42; 32]);
    let toks_b: Vec<u32> = (1000..1320).collect();
    hist_b.append(&toks_b, &[]).unwrap();
    let mut ckpt_b = checkpoint(
        &mut ids,
        &hist_b,
        320,
        None,
        (10..15).map(PageId).collect(),
        5,
        StateSlotId(2),
    );
    ckpt_b.id = CheckpointId::new(1);
    assert_eq!(handles[1].store(&ckpt_b).unwrap(), StoreOutcome::Queued);

    // Verify copier saw exact per-rank target_rank assignments before releasing completions.
    {
        let mut rec = copier_inner.lock().unwrap();
        assert!(rec.submitted.iter().any(|j| j.direction == Direction::Out && j.target_rank == Some(0)));
        assert!(rec.submitted.iter().any(|j| j.direction == Direction::Out && j.target_rank == Some(1)));
        rec.hold = false;
    }

    // Drain events: Rank 0 gets A with original CheckpointId(1); Rank 1 gets B with original CheckpointId(1).
    let mut ev0 = Vec::new();
    handles[0].poll(&mut ev0).unwrap();
    assert_eq!(ev0.len(), 1);
    assert!(matches!(
        &ev0[0],
        StoreEvent::Stored { checkpoint, key, result: Ok(_) }
            if *checkpoint == CheckpointId::new(1) && *key == ckpt_a.key
    ));
    let mut ev1 = Vec::new();
    handles[1].poll(&mut ev1).unwrap();
    assert_eq!(ev1.len(), 1);
    assert!(matches!(
        &ev1[0],
        StoreEvent::Stored { checkpoint, key, result: Ok(_) }
            if *checkpoint == CheckpointId::new(1) && *key == ckpt_b.key
    ));

    // Rank 1 retrying A after Rank 0 stored it sees Present with zero duplicate copy-out.
    assert_eq!(handles[1].store(&ckpt_a).unwrap(), StoreOutcome::Present);

    // Rank 2 (different rank!) looks up A published by Rank 0 and fetches it (hold completion).
    copier_inner.lock().unwrap().hold = true;
    let hit = handles[2]
        .lookup(&hist_a, 0, hist_a.token_count() + 1)
        .expect("rank 2 must hit rank 0's checkpoint in shared store");
    assert_eq!(hit.key, ckpt_a.key);
    assert!(handles[2].can_fetch(&hit));
    assert!(handles[0].can_fetch_ranks(&hit, 4));
    let ticket2 = InboundTicket {
        key: hit.key,
        pages: (0..hit.pages as u32).map(PageId).collect(),
        slot: StateSlotId(5),
    };
    handles[2].fetch(hit.clone(), ticket2).unwrap();

    // While Rank 2's fetch of A is in flight, Rank 2 itself cannot double-fetch A,
    // while Rank 3 CAN fetch the exact same PrefixKey A concurrently in parallel!
    assert!(!handles[2].can_fetch(&hit));
    assert!(handles[3].can_fetch(&hit));
    assert!(handles[3].inbound_in_flight() >= 1);

    let ticket3 = InboundTicket {
        key: hit.key,
        pages: (20..20 + hit.pages as u32).map(PageId).collect(),
        slot: StateSlotId(6),
    };
    handles[3].fetch(hit.clone(), ticket3).unwrap();
    assert!(!handles[3].can_fetch(&hit));

    // Verify BOTH Rank 2 (Some(2)) and Rank 3 (Some(3)) have concurrent Direction::In jobs,
    // then release and confirm exact per-rank Fetched demuxing with zero cross-rank leak!
    {
        let mut rec = copier_inner.lock().unwrap();
        assert!(rec.submitted.iter().any(|j| j.direction == Direction::In && j.target_rank == Some(2)));
        assert!(rec.submitted.iter().any(|j| j.direction == Direction::In && j.target_rank == Some(3)));
        rec.hold = false;
    }
    let mut ev0_empty = Vec::new();
    handles[0].poll(&mut ev0_empty).unwrap();
    assert!(ev0_empty.is_empty(), "rank 2/3 fetch events must not leak to rank 0");
    let mut ev2 = Vec::new();
    handles[2].poll(&mut ev2).unwrap();
    assert_eq!(ev2.len(), 1);
    assert!(matches!(
        &ev2[0],
        StoreEvent::Fetched { key, result: Ok(_) } if *key == ckpt_a.key
    ));
    let mut ev3 = Vec::new();
    handles[3].poll(&mut ev3).unwrap();
    assert_eq!(ev3.len(), 1);
    assert!(matches!(
        &ev3[0],
        StoreEvent::Fetched { key, result: Ok(_) } if *key == ckpt_a.key
    ));

    // Once both complete, Rank 3 can fetch A again cleanly.
    assert!(handles[3].can_fetch(&hit));
    let ticket3_again = InboundTicket {
        key: hit.key,
        pages: (30..30 + hit.pages as u32).map(PageId).collect(),
        slot: StateSlotId(7),
    };
    handles[3].fetch(hit, ticket3_again).unwrap();

    // Closing ranks 0..=2 leaves the shared store open until rank 3 closes (draining its in-flight fetch).
    handles[0].close().unwrap();
    handles[1].close().unwrap();
    handles[2].close().unwrap();
    assert!(!copier_inner.lock().unwrap().closed);
    handles[3].close().unwrap();
    assert!(copier_inner.lock().unwrap().closed);
}

#[test]
fn shared_dp_ep_disk_store_routes_target_rank_and_demuxes_deferred_events() {
    use crate::{
        CheckpointId, History, HostHit, HostStore, InboundTicket, JobId, PageId, PrefixKey,
        PublishedCheckpoint, StateSlotId, StoreEvent, StoreOutcome, StoreReason, StoreStats,
        disk_store::{DiskStore, DiskTransport, FetchSegment, TransportEvent},
        record::Header,
        testing::{Ids, TestHistory, checkpoint},
    };
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct DiskLog {
        store_ranks: Vec<Option<usize>>,
        fetch_ranks: Vec<Option<usize>>,
        pending: Vec<TransportEvent>,
        closed: bool,
    }
    struct MockDiskTransport {
        current_rank: Option<usize>,
        log: Arc<Mutex<DiskLog>>,
    }
    impl DiskTransport for MockDiskTransport {
        fn set_target_rank(&mut self, rank: Option<usize>) {
            self.current_rank = rank;
        }
        fn store(
            &mut self,
            id: JobId,
            header: Header,
            _temporary: PathBuf,
            _path: PathBuf,
            _checkpoint: &PublishedCheckpoint,
            _detect: bool,
        ) -> crate::Result<()> {
            let mut log = self.log.lock().unwrap();
            log.store_ranks.push(self.current_rank);
            let bytes = header.length_with_row();
            log.pending.push(TransportEvent::Stored {
                id,
                result: Ok(bytes),
                header: Some(Box::new(header)),
            });
            Ok(())
        }
        fn fetch(
            &mut self,
            id: JobId,
            _plan: Vec<FetchSegment>,
            ticket: &InboundTicket,
        ) -> crate::Result<()> {
            let mut log = self.log.lock().unwrap();
            log.fetch_ranks.push(self.current_rank);
            log.pending.push(TransportEvent::Fetched {
                id,
                result: Ok((ticket.pages.len() as u64) * 8192 + 8192),
                excluded_wait: Duration::ZERO,
            });
            Ok(())
        }
        fn truncate(&mut self, id: JobId, _path: PathBuf, _length: u64) -> crate::Result<()> {
            self.log
                .lock()
                .unwrap()
                .pending
                .push(TransportEvent::Truncated { id, result: Ok(()) });
            Ok(())
        }
        fn unlink(&mut self, id: JobId, _path: PathBuf) -> crate::Result<()> {
            self.log
                .lock()
                .unwrap()
                .pending
                .push(TransportEvent::Unlinked { id, result: Ok(()) });
            Ok(())
        }
        fn poll(&mut self, events: &mut Vec<TransportEvent>) -> crate::Result<()> {
            events.extend(self.log.lock().unwrap().pending.drain(..));
            Ok(())
        }
        fn close(&mut self) -> crate::Result<()> {
            self.log.lock().unwrap().closed = true;
            Ok(())
        }
    }

    // 1. Cross-rank DiskStore routing: Rank 0 stores -> Rank 2 fetches.
    let dir = test_directory();
    std::fs::create_dir_all(&dir).unwrap();
    let g = crate::testing::geometry(64, &[("kv", 8192)], 8192);
    let fp = geometry::fingerprint(&[g.clone()]);
    let log = Arc::new(Mutex::new(DiskLog::default()));
    let disk = DiskStore::new(
        crate::testing::directory_lock(&dir).unwrap(),
        [0x77; 32],
        fp,
        64 << 20,
        vec![g],
        Vec::new(),
        Box::new(MockDiskTransport {
            current_rank: None,
            log: Arc::clone(&log),
        }),
    )
    .unwrap();
    let mut handles = super::share_across_dp_ep_ranks(Box::new(disk), 4).unwrap();

    let mut ids = Ids::new();
    let mut hist = TestHistory::new([0x77; 32]);
    let toks: Vec<u32> = (500..756).collect();
    hist.append(&toks, &[]).unwrap();
    let mut ckpt = checkpoint(
        &mut ids,
        &hist,
        256,
        None,
        (0..4).map(PageId).collect(),
        4,
        StateSlotId(1),
    );
    ckpt.id = CheckpointId::new(1);
    assert_eq!(handles[0].store(&ckpt).unwrap(), StoreOutcome::Queued);
    let mut ev0 = Vec::new();
    handles[0].poll(&mut ev0).unwrap();
    assert!(matches!(
        ev0.as_slice(),
        [StoreEvent::Stored { checkpoint, key, result: Ok(_) }]
            if *checkpoint == CheckpointId::new(1) && *key == ckpt.key
    ));

    let hit = handles[2]
        .lookup(&hist, 0, hist.token_count() + 1)
        .expect("rank 2 must hit rank 0's disk record in shared DiskStore");
    assert!(handles[0].can_fetch_ranks(&hit, 4));
    let ticket2 = InboundTicket {
        key: hit.key,
        pages: (0..hit.pages as u32).map(PageId).collect(),
        slot: StateSlotId(3),
    };
    let ticket3 = InboundTicket {
        key: hit.key,
        pages: (10..10 + hit.pages as u32).map(PageId).collect(),
        slot: StateSlotId(4),
    };
    handles[2].fetch(hit.clone(), ticket2).unwrap();
    handles[3].fetch(hit, ticket3).unwrap();
    let mut ev2 = Vec::new();
    handles[2].poll(&mut ev2).unwrap();
    assert!(matches!(
        ev2.as_slice(),
        [StoreEvent::Fetched { key, result: Ok(_) }] if *key == ckpt.key
    ));
    let mut ev3 = Vec::new();
    handles[3].poll(&mut ev3).unwrap();
    assert!(matches!(
        ev3.as_slice(),
        [StoreEvent::Fetched { key, result: Ok(_) }] if *key == ckpt.key
    ));
    {
        let guard = log.lock().unwrap();
        assert_eq!(guard.store_ranks, vec![Some(0)]);
        assert_eq!(guard.fetch_ranks, vec![Some(2), Some(3)]);
    }
    for handle in &mut handles {
        handle.close().unwrap();
    }
    assert!(log.lock().unwrap().closed);
    let _ = std::fs::remove_dir_all(&dir);

    // 2. Key-less StoreEvent::Deferred demuxing across colliding per-rank CheckpointIds.
    struct DeferringStore {
        pending: Vec<StoreEvent>,
    }
    impl HostStore for DeferringStore {
        fn lookup(&mut self, _: &dyn History, _: u64, _: u64) -> Option<HostHit> {
            None
        }
        fn store(&mut self, checkpoint: &PublishedCheckpoint) -> crate::Result<StoreOutcome> {
            self.pending.push(StoreEvent::Deferred {
                checkpoint: checkpoint.id,
                reason: StoreReason::Slabs,
            });
            Ok(StoreOutcome::Queued)
        }
        fn can_retry_slabs(&self, _: &PublishedCheckpoint) -> bool {
            true
        }
        fn can_fetch(&self, _: &HostHit) -> bool {
            false
        }
        fn inbound_in_flight(&self) -> usize {
            0
        }
        fn reused(&mut self, _: PrefixKey) {}
        fn fetch(&mut self, _: HostHit, _: InboundTicket) -> crate::Result<()> {
            Ok(())
        }
        fn poll(&mut self, events: &mut Vec<StoreEvent>) -> crate::Result<()> {
            events.extend(self.pending.drain(..));
            Ok(())
        }
        fn stats(&self) -> StoreStats {
            StoreStats::default()
        }
        fn close(&mut self) -> crate::Result<()> {
            Ok(())
        }
    }
    let mut defer_handles =
        super::share_across_dp_ep_ranks(Box::new(DeferringStore { pending: Vec::new() }), 2)
            .unwrap();
    let mut hist2 = TestHistory::new([0x77; 32]);
    let toks2: Vec<u32> = (900..1156).collect();
    hist2.append(&toks2, &[]).unwrap();
    let mut ckpt2 = checkpoint(
        &mut ids,
        &hist2,
        256,
        None,
        (0..4).map(PageId).collect(),
        4,
        StateSlotId(2),
    );
    ckpt2.id = CheckpointId::new(1);
    assert_eq!(defer_handles[0].store(&ckpt).unwrap(), StoreOutcome::Queued);
    // Notice rank 1 ALSO uses local CheckpointId(1) on a distinct prefix key.
    assert_eq!(defer_handles[1].store(&ckpt2).unwrap(), StoreOutcome::Queued);

    let mut d0 = Vec::new();
    let mut d1 = Vec::new();
    defer_handles[0].poll(&mut d0).unwrap();
    defer_handles[1].poll(&mut d1).unwrap();
    assert!(matches!(
        d0.as_slice(),
        [StoreEvent::Deferred { checkpoint, reason: StoreReason::Slabs }]
            if *checkpoint == CheckpointId::new(1)
    ));
    assert!(matches!(
        d1.as_slice(),
        [StoreEvent::Deferred { checkpoint, reason: StoreReason::Slabs }]
            if *checkpoint == CheckpointId::new(1)
    ));
    // Deferred cleared outbound_keys so rank 1 can immediately retry ckpt without Inflight.
    assert_eq!(defer_handles[1].store(&ckpt).unwrap(), StoreOutcome::Queued);
}
