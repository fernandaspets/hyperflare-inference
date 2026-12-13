// SPDX-License-Identifier: Apache-2.0

use super::super::OffloadPriority;
use super::{
    gpu_codec::{GpuRankCodec, PreparedGpuDecodeBatch, PreparedGpuDecodeUnit},
    *,
};
use crate::cuda::PinnedHost;
use flare_selene::{
    codec_copy::{DecodeCounters, DecodeStats, PinnedPacket, Window},
    offload::KvCompression,
    shared::{
        codec::{Checksum, Plan},
        gpu_codec::{DeviceSpan, GpuPlan},
        packed,
        wire::{
            PackedUnit,
            packed_unit::{Kind, Representation},
        },
    },
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub(super) type SharedGpuCodecs = Arc<Mutex<HashMap<(usize, usize), Arc<Mutex<GpuRankCodec>>>>>;

fn cpu_pool() -> flare_selene::Result<&'static rayon::ThreadPool> {
    flare_selene::shared::codec::cpu_pool()
        .map_err(|e| flare_selene::geometry::invalid(e.to_string()))
}

struct CpuCodec {
    page: Plan,
    row: Plan,
    gpu_page: GpuPlan,
    gpu_row: GpuPlan,
    staging: PinnedHost,
    staging_alias: u64,
    encode_buf: Vec<u8>,
}

struct GpuCodec {
    codec: Arc<Mutex<GpuRankCodec>>,
    page_batch_cap: usize,
}

pub(super) struct RankCodec {
    counters: DecodeCounters,
    write_mode: KvCompression,
    cpu_profile: [u8; 32],
    gpu_profile: [u8; 32],
    cpu: CpuCodec,
    gpu: Option<GpuCodec>,
}

impl RankCodec {
    fn original_bytes(&self, row: bool) -> usize {
        if row {
            self.cpu.row.original_bytes()
        } else {
            self.cpu.page.original_bytes()
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        rank: usize,
        context: usize,
        stream: &Stream,
        event: &Event,
        geometry: &CacheGeometry,
        counters: DecodeCounters,
        gpu_cubin: Option<&[u8]>,
        shared_gpu: Option<&SharedGpuCodecs>,
    ) -> Result<Self> {
        let ([page, row], cpu_profile) = flare_selene::shared::codec_layout::plans_and_profile(
            geometry,
            flare_selene::shared::codec_layout::REVISION_CPU,
        )
        .map_err(|e| invalid(e.to_string()))?;
        let gpu_profile = flare_selene::shared::codec_layout::profile(
            geometry,
            flare_selene::shared::codec_layout::REVISION_GPU,
        )
        .map_err(|e| invalid(e.to_string()))?;

        // Both Cpu and Gpu modes keep one CPU pinned staging buffer so Gpu mode can
        // transparently decode existing ZKV1 checkpoints and Literal shares.
        let bytes = page.original_bytes().max(row.original_bytes());
        let staging = stream.mapped_host_buffer(bytes)?;
        let staging_alias = stream.mapped_address(&staging)? as u64;
        let encode_buf = if geometry.placement == KvCompression::Cpu {
            vec![0; page.max_packet().max(row.max_packet())]
        } else {
            Vec::new()
        };

        // Always derive lightweight CPU-side `GpuPlan` metadata (0 GPU VRAM) so both
        // `cpu` and `gpu` modes can natively decode `GKV1/v2` checkpoints.
        let gpu_page = GpuPlan::from_plan(&page).map_err(|e| invalid(e.to_string()))?;
        let gpu_row = GpuPlan::from_plan(&row).map_err(|e| invalid(e.to_string()))?;

        // Only GPU mode loads the embedded GPU codec cubin and allocates the shared
        // per-rank GPU workspace; CPU mode allocates no GPU VRAM.
        let gpu = match geometry.placement {
            KvCompression::Gpu => {
                let cubin = gpu_cubin
                    .ok_or_else(|| invalid("missing embedded GPU codec module for rank"))?;
                let max_spans = geometry.planes.len().max(1);
                let make_codec = || -> Result<Arc<Mutex<GpuRankCodec>>> {
                    Ok(Arc::new(Mutex::new(
                        GpuRankCodec::new(&gpu_page, &gpu_row, max_spans, cubin, stream, event)
                            .map_err(|e| invalid(e.to_string()))?,
                    )))
                };
                let codec = if let Some(shared) = shared_gpu {
                    let mut map = shared.lock().unwrap();
                    if let Some(existing) = map.get(&(context, rank)) {
                        existing.clone()
                    } else {
                        let created = make_codec()?;
                        map.insert((context, rank), created.clone());
                        created
                    }
                } else {
                    make_codec()?
                };
                let page_batch_cap = codec.lock().unwrap().page_batch_cap();
                Some(GpuCodec {
                    codec,
                    page_batch_cap,
                })
            }
            KvCompression::Cpu | KvCompression::Off => None,
        };

        Ok(Self {
            counters,
            write_mode: geometry.placement,
            cpu_profile,
            gpu_profile,
            cpu: CpuCodec {
                page,
                row,
                gpu_page,
                gpu_row,
                staging,
                staging_alias,
                encode_buf,
            },
            gpu,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &mut self,
        rank: usize,
        geometry: &CacheGeometry,
        layout: &RankLayout,
        row_resolver: Option<&dyn crate::offload::RowAddressResolver>,
        stream: &Stream,
        event: &Event,
        copy_gate: Option<&TimedGate<'_>>,
        job: &Job,
        window: &Window,
    ) -> Result<u64> {
        let mut stats = DecodeStats::default();
        let result = match job.direction {
            Direction::In => self.restore_window(
                rank,
                geometry,
                layout,
                row_resolver,
                stream,
                event,
                copy_gate,
                job,
                window,
                &mut stats,
            ),
            Direction::Out => self.capture_window(
                rank,
                geometry,
                layout,
                row_resolver,
                stream,
                event,
                copy_gate,
                job,
                window,
                &mut stats,
            ),
        };
        {
            let mut totals = self.counters.lock().unwrap();
            totals.transform_ns += stats.transform_ns;
            totals.stored_bytes += stats.stored_bytes;
            match &result {
                Ok(_) => {
                    totals.original_bytes +=
                        self.original_bytes(false) as u64 * job.pages.len() as u64;
                    if job.row.is_some() {
                        totals.original_bytes += self.original_bytes(true) as u64;
                    }
                }
                Err(error) => {
                    totals.failed_windows += 1;
                    if let Some(cause) = error.carried() {
                        match cause.downcast_ref::<Checksum>() {
                            Some(Checksum::Stored) => totals.stored_failures += 1,
                            Some(Checksum::Original) => totals.original_failures += 1,
                            None => {}
                        }
                    }
                }
            }
        }
        if result.is_err() {
            stream.synchronize()?;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_window(
        &mut self,
        rank: usize,
        geometry: &CacheGeometry,
        layout: &RankLayout,
        row_resolver: Option<&dyn crate::offload::RowAddressResolver>,
        stream: &Stream,
        event: &Event,
        copy_gate: Option<&TimedGate<'_>>,
        job: &Job,
        window: &Window,
        stats: &mut DecodeStats,
    ) -> Result<u64> {
        let capture = window
            .capture
            .as_ref()
            .ok_or_else(|| invalid("capture job missing capture target"))?;
        reject_duplicate_pages(job)?;
        let first = window.first;
        let mut transferred = 0u64;
        let mut stored = 0u64;
        match self.write_mode {
            KvCompression::Gpu => {
                let page_bytes = self.original_bytes(false);
                let page_plan = &self.cpu.gpu_page;
                let gpu = self
                    .gpu
                    .as_mut()
                    .ok_or_else(|| invalid("GPU codec unavailable"))?;
                let batch_cap = if page_plan.num_mats() == 0 && page_plan.num_chunks() > 0 {
                    gpu.page_batch_cap
                } else {
                    1
                };
                if batch_cap > 1 && job.pages.len() > 1 {
                    let mut page_offset = 0usize;
                    if copy_gate.is_some() {
                        // With CopyEngineGate attached, pace background D2H captures in
                        // bounded 4 MiB quanta and drop the gate lease immediately after
                        // D2H sync before CPU slab emission and literal hashing.
                        let gated_batch_cap = batch_cap.min(
                            (copy_batch_limit(Direction::Out, true) / page_bytes.max(1)).max(1),
                        );
                        for chunk in job.pages.chunks(gated_batch_cap) {
                            let mut units = Vec::with_capacity(chunk.len());
                            let mut spans_per_page = Vec::with_capacity(chunk.len());
                            for (i, (page, _)) in chunk.iter().enumerate() {
                                spans_per_page.push(device_spans(
                                    geometry,
                                    layout,
                                    false,
                                    u64::from(page.0),
                                )?);
                                units.push(PackedUnit {
                                    kind: Kind::Page as i32,
                                    logical_index: first + (page_offset + i) as u64,
                                    stored_rank: rank as u32,
                                    ..Default::default()
                                });
                            }
                            page_offset += chunk.len();
                            let (stored_len, elapsed) = with_gpu_codec_releasing_gate(
                                copy_gate,
                                OffloadPriority::Background,
                                &gpu.codec,
                                |guard, ce| {
                                    let start = Instant::now();
                                    let res = guard.encode_pages_batch_with_release(
                                        page_plan,
                                        &units,
                                        &self.gpu_profile,
                                        &spans_per_page,
                                        stream,
                                        event,
                                        || {
                                            ce.take();
                                        },
                                        |unit, bytes| capture.push_slice(unit, bytes),
                                    );
                                    Ok((
                                        sync_on_err(stream, res).map_err(decode_error)?,
                                        start.elapsed(),
                                    ))
                                },
                            )?;
                            stats.transform_ns += elapsed.as_nanos() as u64;
                            stored += stored_len;
                        }
                    } else {
                        // Without CopyEngineGate, pipeline up to 4 batches per lock acquisition
                        // so host slab copies overlap with GPU encoding while bounding mutex
                        // hold time and span-list allocation for concurrent restores.
                        const MAX_PIPELINE_BATCHES: usize = 4;
                        let wave_pages = batch_cap * MAX_PIPELINE_BATCHES;
                        for wave in job.pages.chunks(wave_pages) {
                            let mut owned_batches: Vec<(Vec<PackedUnit>, Vec<Vec<DeviceSpan>>)> =
                                Vec::with_capacity(wave.len().div_ceil(batch_cap));
                            for chunk in wave.chunks(batch_cap) {
                                let mut units = Vec::with_capacity(chunk.len());
                                let mut spans_per_page = Vec::with_capacity(chunk.len());
                                for (i, (page, _)) in chunk.iter().enumerate() {
                                    spans_per_page.push(device_spans(
                                        geometry,
                                        layout,
                                        false,
                                        u64::from(page.0),
                                    )?);
                                    units.push(PackedUnit {
                                        kind: Kind::Page as i32,
                                        logical_index: first + (page_offset + i) as u64,
                                        stored_rank: rank as u32,
                                        ..Default::default()
                                    });
                                }
                                owned_batches.push((units, spans_per_page));
                                page_offset += chunk.len();
                            }
                            let batch_refs: Vec<(&[PackedUnit], &[Vec<DeviceSpan>])> =
                                owned_batches
                                    .iter()
                                    .map(|(u, s)| (u.as_slice(), s.as_slice()))
                                    .collect();
                            let (stored_len, elapsed) =
                                with_gpu_codec_locked(None, &gpu.codec, |guard| {
                                    let start = Instant::now();
                                    let res = guard.encode_pages_batches_with(
                                        page_plan,
                                        &batch_refs,
                                        &self.gpu_profile,
                                        stream,
                                        event,
                                        |unit, bytes| capture.push_slice(unit, bytes),
                                    );
                                    Ok((
                                        sync_on_err(stream, res).map_err(decode_error)?,
                                        start.elapsed(),
                                    ))
                                })?;
                            stats.transform_ns += elapsed.as_nanos() as u64;
                            stored += stored_len;
                        }
                    }
                    transferred += (page_bytes * job.pages.len()) as u64;
                } else {
                    for (i, (page, _)) in job.pages.iter().enumerate() {
                        let spans = device_spans(geometry, layout, false, u64::from(page.0))?;
                        let base_unit = PackedUnit {
                            kind: Kind::Page as i32,
                            logical_index: first + i as u64,
                            stored_rank: rank as u32,
                            ..Default::default()
                        };
                        let (stored_len, elapsed) = with_gpu_codec_releasing_gate(
                            copy_gate,
                            OffloadPriority::Background,
                            &gpu.codec,
                            |guard, ce| {
                                let start = Instant::now();
                                let res = guard.encode_from_device_with_release(
                                    page_plan,
                                    base_unit,
                                    &self.gpu_profile,
                                    &spans,
                                    stream,
                                    event,
                                    || {
                                        ce.take();
                                    },
                                    |unit, bytes| {
                                        let slen = unit.stored_length;
                                        capture.push_slice(unit, bytes);
                                        slen
                                    },
                                );
                                Ok((
                                    sync_on_err(stream, res).map_err(decode_error)?,
                                    start.elapsed(),
                                ))
                            },
                        )?;
                        stats.transform_ns += elapsed.as_nanos() as u64;
                        stored += stored_len;
                        transferred += page_bytes as u64;
                    }
                }
                if let Some((slot, _)) = &job.row {
                    let n = self.cpu.row.original_bytes();
                    let spans = device_spans_with_resolver(
                        geometry,
                        layout,
                        row_resolver,
                        true,
                        u64::from(slot.0),
                    )?;
                    let base_unit = PackedUnit {
                        kind: Kind::Row as i32,
                        logical_index: 0,
                        stored_rank: rank as u32,
                        ..Default::default()
                    };
                    let (stored_len, elapsed) = with_gpu_codec_releasing_gate(
                        copy_gate,
                        OffloadPriority::Background,
                        &gpu.codec,
                        |guard, ce| {
                            let start = Instant::now();
                            let res = guard.encode_from_device_with_release(
                                &self.cpu.gpu_row,
                                base_unit,
                                &self.gpu_profile,
                                &spans,
                                stream,
                                event,
                                || {
                                    ce.take();
                                },
                                |unit, bytes| {
                                    let slen = unit.stored_length;
                                    capture.push_slice(unit, bytes);
                                    slen
                                },
                            );
                            Ok((
                                sync_on_err(stream, res).map_err(decode_error)?,
                                start.elapsed(),
                            ))
                        },
                    )?;
                    stats.transform_ns += elapsed.as_nanos() as u64;
                    stored += stored_len;
                    transferred += n as u64;
                }
            }
            KvCompression::Cpu | KvCompression::Off => {
                let pool = cpu_pool()?;
                // Batch multiple pages into the existing pinned staging buffer (sized for
                // max(page, row)): one D2H burst + one sync, then parallel Rayon encode.
                let page_bytes = self.cpu.page.original_bytes();
                let batch_cap = (self.cpu.staging.bytes().len() / page_bytes.max(1)).max(1);
                let mut page_offset = 0usize;
                for chunk in job.pages.chunks(batch_cap) {
                    let mut batch_spans = Vec::with_capacity(chunk.len());
                    for (slot_idx, (page, _)) in chunk.iter().enumerate() {
                        let spans = device_spans(geometry, layout, false, u64::from(page.0))?;
                        let slot_start = slot_idx * page_bytes;
                        zero_span_gaps(
                            &mut self.cpu.staging.bytes_mut()[slot_start..slot_start + page_bytes],
                            &spans,
                        );
                        batch_spans.push((slot_start, spans));
                    }
                    copy_spans_batch(
                        stream,
                        event,
                        copy_gate,
                        Direction::Out,
                        &batch_spans,
                        self.cpu.staging_alias,
                    )?;
                    let start = Instant::now();
                    let staging = self.cpu.staging.bytes();
                    let page_plan = &self.cpu.page;
                    let profile = &self.cpu_profile;
                    let encoded: Result<Vec<(PackedUnit, Vec<u8>)>> = if chunk.len() == 1 {
                        let base_unit = PackedUnit {
                            kind: Kind::Page as i32,
                            logical_index: first + page_offset as u64,
                            stored_rank: rank as u32,
                            ..Default::default()
                        };
                        let (unit, used) = page_plan
                            .encode_capture(
                                base_unit,
                                profile,
                                &staging[..page_bytes],
                                &mut self.cpu.encode_buf,
                                Some(pool),
                            )
                            .map_err(decode_error)?;
                        Ok(vec![(unit, self.cpu.encode_buf[..used].to_vec())])
                    } else {
                        let max_pkt = page_plan.max_packet();
                        pool.install(|| {
                            (0..chunk.len())
                                .into_par_iter()
                                .map(|slot_idx| {
                                    let base_unit = PackedUnit {
                                        kind: Kind::Page as i32,
                                        logical_index: first + (page_offset + slot_idx) as u64,
                                        stored_rank: rank as u32,
                                        ..Default::default()
                                    };
                                    let slot_start = slot_idx * page_bytes;
                                    let mut out = vec![0u8; max_pkt];
                                    let (unit, used) = page_plan
                                        .encode_capture(
                                            base_unit,
                                            profile,
                                            &staging[slot_start..slot_start + page_bytes],
                                            &mut out,
                                            None,
                                        )
                                        .map_err(decode_error)?;
                                    out.truncate(used);
                                    Ok((unit, out))
                                })
                                .collect()
                        })
                    };
                    let encoded = encoded?;
                    stats.transform_ns += start.elapsed().as_nanos() as u64;
                    for (unit, bytes) in encoded {
                        stored += unit.stored_length;
                        capture.push(unit, bytes);
                        transferred += page_bytes as u64;
                    }
                    page_offset += chunk.len();
                }
                if let Some((slot, _)) = &job.row {
                    let n = self.cpu.row.original_bytes();
                    let spans = device_spans_with_resolver(
                        geometry,
                        layout,
                        row_resolver,
                        true,
                        u64::from(slot.0),
                    )?;
                    zero_span_gaps(&mut self.cpu.staging.bytes_mut()[..n], &spans);
                    copy_spans_batch(
                        stream,
                        event,
                        copy_gate,
                        Direction::Out,
                        &[(0, spans)],
                        self.cpu.staging_alias,
                    )?;
                    let base_unit = PackedUnit {
                        kind: Kind::Row as i32,
                        logical_index: 0,
                        stored_rank: rank as u32,
                        ..Default::default()
                    };
                    let start = Instant::now();
                    let (unit, used) = self
                        .cpu
                        .row
                        .encode_capture(
                            base_unit,
                            &self.cpu_profile,
                            &self.cpu.staging.bytes()[..n],
                            &mut self.cpu.encode_buf,
                            Some(pool),
                        )
                        .map_err(decode_error)?;
                    stats.transform_ns += start.elapsed().as_nanos() as u64;
                    stored += unit.stored_length;
                    capture.push(unit, self.cpu.encode_buf[..used].to_vec());
                    transferred += n as u64;
                }
            }
        }
        stats.stored_bytes = stored;
        Ok(transferred)
    }

    fn decode_route(&self, u: &PackedUnit, representation: Representation) -> Result<DecodeRoute> {
        /// Minimum non-matrix unit size decoded on GPU during critical-path restores.
        /// Smaller non-matrix pages (< 256 KiB) amortize poorly across GPU stream syncs under
        /// foreground saturation and decode in milliseconds on CPU over async HtoD DMA without
        /// contending for SMs or the shared GPU codec mutex.
        const GPU_DECODE_MIN_BYTES: usize = 256 << 10;

        if representation == Representation::Literal {
            Ok(DecodeRoute::Literal)
        } else if u.profile.as_slice() == self.cpu_profile.as_slice() {
            Ok(DecodeRoute::Cpu)
        } else if u.profile.as_slice() == self.gpu_profile.as_slice() {
            let plan = if u.kind == Kind::Row as i32 {
                &self.cpu.gpu_row
            } else {
                &self.cpu.gpu_page
            };
            if self.gpu.is_some()
                && (plan.num_mats() > 0 || plan.original_bytes() >= GPU_DECODE_MIN_BYTES)
            {
                Ok(DecodeRoute::GpuOnDevice)
            } else {
                Ok(DecodeRoute::GpuOnCpu)
            }
        } else {
            Err(invalid("incompatible codec share"))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_pages_cpu_batch(
        &mut self,
        items: &[(&PackedUnit, DecodeRoute, &[&[u8]])],
        batch_spans: &[(usize, &[DeviceSpan])],
        stream: &Stream,
        event: &Event,
        copy_gate: Option<&TimedGate<'_>>,
        stats: &mut DecodeStats,
    ) -> Result<()> {
        let pool = cpu_pool()?;
        let page_bytes = self.cpu.page.original_bytes();
        let staging_slice = &mut self.cpu.staging.bytes_mut()[..items.len() * page_bytes];
        let page_plan = &self.cpu.page;
        let gpu_page_plan = &self.cpu.gpu_page;
        let start = Instant::now();
        if items.len() == 1 {
            let (u, route, chunks) = &items[0];
            decode_unit_cpu(
                u,
                *route,
                chunks,
                staging_slice,
                page_plan,
                gpu_page_plan,
                Some(pool),
            )?;
        } else {
            pool.install(|| -> Result<()> {
                staging_slice
                    .par_chunks_mut(page_bytes)
                    .zip(items.par_iter())
                    .try_for_each(|(raw, (u, route, chunks))| -> Result<()> {
                        decode_unit_cpu(u, *route, chunks, raw, page_plan, gpu_page_plan, None)
                    })
            })?;
        }
        if items
            .iter()
            .any(|(_, route, _)| *route != DecodeRoute::Literal)
        {
            stats.transform_ns += start.elapsed().as_nanos() as u64;
        }
        copy_spans_batch(
            stream,
            event,
            copy_gate,
            Direction::In,
            batch_spans,
            self.cpu.staging_alias,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_single_unit(
        &mut self,
        row: bool,
        u: &PackedUnit,
        mut route: DecodeRoute,
        chunks: &[&[u8]],
        spans: &[DeviceSpan],
        stream: &Stream,
        event: &Event,
        copy_gate: Option<&TimedGate<'_>>,
        stats: &mut DecodeStats,
    ) -> Result<usize> {
        let n = self.original_bytes(row);
        if route == DecodeRoute::GpuOnDevice {
            let plan = if row {
                &self.cpu.gpu_row
            } else {
                &self.cpu.gpu_page
            };
            let gpu_elapsed = try_with_gpu_codec_staged(
                copy_gate,
                OffloadPriority::Urgent,
                &self.gpu.as_ref().unwrap().codec,
                || PreparedGpuDecodeUnit::prepare(plan, chunks, u.stored_crc).map_err(decode_error),
                |guard, prepared| {
                    guard
                        .stage_decode_unit(plan, prepared, chunks)
                        .map_err(decode_error)
                },
                |guard, prepared| {
                    let start = Instant::now();
                    let res = guard.execute_staged_decode_unit(
                        plan,
                        prepared,
                        spans,
                        u.original_crc,
                        stream,
                        event,
                    );
                    sync_on_err(stream, res).map_err(decode_error)?;
                    Ok(start.elapsed())
                },
            )?;
            if let Some(elapsed) = gpu_elapsed {
                stats.transform_ns += elapsed.as_nanos() as u64;
            } else {
                route = DecodeRoute::GpuOnCpu;
            }
        }
        if route != DecodeRoute::GpuOnDevice {
            let cpu_plan = if row { &self.cpu.row } else { &self.cpu.page };
            let gpu_plan = if row {
                &self.cpu.gpu_row
            } else {
                &self.cpu.gpu_page
            };
            let raw = &mut self.cpu.staging.bytes_mut()[..n];
            let pool = (route != DecodeRoute::Literal).then(cpu_pool).transpose()?;
            let start = Instant::now();
            decode_unit_cpu(u, route, chunks, raw, cpu_plan, gpu_plan, pool)?;
            if route != DecodeRoute::Literal {
                stats.transform_ns += start.elapsed().as_nanos() as u64;
            }
            copy_spans_batch(
                stream,
                event,
                copy_gate,
                Direction::In,
                &[(0, spans)],
                self.cpu.staging_alias,
            )?;
        }
        Ok(n)
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_window(
        &mut self,
        rank: usize,
        geometry: &CacheGeometry,
        layout: &RankLayout,
        row_resolver: Option<&dyn crate::offload::RowAddressResolver>,
        stream: &Stream,
        event: &Event,
        copy_gate: Option<&TimedGate<'_>>,
        job: &Job,
        window: &Window,
        stats: &mut DecodeStats,
    ) -> Result<u64> {
        reject_duplicate_pages(job)?;
        let first = window.first;
        let mut transferred = 0u64;
        let mut stored = 0u64;
        let page_bytes = self.cpu.page.original_bytes();
        let cpu_batch_cap = (self.cpu.staging.bytes().len() / page_bytes.max(1)).max(1);
        let gpu_batch_cap =
            if self.cpu.gpu_page.num_mats() == 0 && self.cpu.gpu_page.num_chunks() > 0 {
                self.gpu.as_ref().map_or(1, |gpu| gpu.page_batch_cap)
            } else {
                1
            };

        let page_packet_slots =
            index_page_packet_slots(&window.packets, first, job.pages.len(), rank, |p| &p.unit);
        let mut pages = Vec::with_capacity(job.pages.len());
        for (i, (page, _)) in job.pages.iter().enumerate() {
            let spans = device_spans(geometry, layout, false, u64::from(page.0))?;
            let pkt_idx =
                page_packet_slots[i].ok_or_else(|| invalid("missing codec rank share"))?;
            let (u, representation, chunks) =
                validate_packet(&window.packets[pkt_idx], page_bytes)?;
            let route = self.decode_route(u, representation)?;
            pages.push((u, route, chunks, spans));
        }

        // Partition the window into maximal GPU-batched, CPU-batched, and singleton runs
        // so Literal or CPU-encoded pages never disable GPU batching for later pages.
        for run in partition_restore_pages_by(
            pages.len(),
            |idx| pages[idx].1,
            gpu_batch_cap,
            cpu_batch_cap,
        ) {
            match run.kind {
                PageRunKind::GpuBatch => {
                    let slice = &pages[run.start..run.end];
                    let run_stored: u64 = slice.iter().map(|(u, _, _, _)| u.stored_length).sum();
                    let gpu_elapsed = try_with_gpu_codec_staged(
                        copy_gate,
                        OffloadPriority::Urgent,
                        &self.gpu.as_ref().unwrap().codec,
                        || {
                            let packets: Vec<(&[&[u8]], u32, u32)> = slice
                                .iter()
                                .map(|(u, _, ch, _)| (ch.as_slice(), u.stored_crc, u.original_crc))
                                .collect();
                            let prepared =
                                PreparedGpuDecodeBatch::prepare(&self.cpu.gpu_page, &packets)
                                    .map_err(decode_error)?;
                            Ok((packets, prepared))
                        },
                        |guard, (packets, prepared)| {
                            guard
                                .stage_decode_pages_batch(&self.cpu.gpu_page, prepared, packets)
                                .map_err(decode_error)
                        },
                        |guard, (packets, prepared)| {
                            let start = Instant::now();
                            let run_spans: Vec<Vec<DeviceSpan>> =
                                slice.iter().map(|(_, _, _, sp)| sp.clone()).collect();
                            let res = guard.execute_staged_decode_pages_batch(
                                &self.cpu.gpu_page,
                                prepared,
                                packets,
                                &run_spans,
                                stream,
                                event,
                            );
                            sync_on_err(stream, res).map_err(decode_error)?;
                            Ok(start.elapsed())
                        },
                    )?;
                    if let Some(elapsed) = gpu_elapsed {
                        stats.transform_ns += elapsed.as_nanos() as u64;
                    } else {
                        // Background GPU capture holds the codec mutex or a peer-copy graph
                        // blocks CopyEngineGate: decode this run on CPU instead of blocking.
                        let mut off = 0usize;
                        while off < slice.len() {
                            let take = (slice.len() - off).min(cpu_batch_cap);
                            let items: Vec<(&PackedUnit, DecodeRoute, &[&[u8]])> = slice
                                [off..off + take]
                                .iter()
                                .map(|(u, _, ch, _)| (*u, DecodeRoute::GpuOnCpu, ch.as_slice()))
                                .collect();
                            let batch_spans: Vec<(usize, &[DeviceSpan])> = slice[off..off + take]
                                .iter()
                                .enumerate()
                                .map(|(s, (_, _, _, sp))| (s * page_bytes, sp.as_slice()))
                                .collect();
                            self.decode_pages_cpu_batch(
                                &items,
                                &batch_spans,
                                stream,
                                event,
                                copy_gate,
                                stats,
                            )?;
                            off += take;
                        }
                    }
                    stored += run_stored;
                    transferred += (page_bytes * slice.len()) as u64;
                }
                PageRunKind::CpuBatch => {
                    let slice = &pages[run.start..run.end];
                    let run_stored: u64 = slice.iter().map(|(u, _, _, _)| u.stored_length).sum();
                    let items: Vec<(&PackedUnit, DecodeRoute, &[&[u8]])> = slice
                        .iter()
                        .map(|(u, route, ch, _)| (*u, *route, ch.as_slice()))
                        .collect();
                    let batch_spans: Vec<(usize, &[DeviceSpan])> = slice
                        .iter()
                        .enumerate()
                        .map(|(s, (_, _, _, sp))| (s * page_bytes, sp.as_slice()))
                        .collect();
                    self.decode_pages_cpu_batch(
                        &items,
                        &batch_spans,
                        stream,
                        event,
                        copy_gate,
                        stats,
                    )?;
                    stored += run_stored;
                    transferred += (page_bytes * slice.len()) as u64;
                }
                PageRunKind::Single => {
                    let (u, route, chunks, spans) = &pages[run.start];
                    stored += u.stored_length;
                    transferred += self.restore_single_unit(
                        false, u, *route, chunks, spans, stream, event, copy_gate, stats,
                    )? as u64;
                }
            }
        }

        if let Some((slot, _)) = &job.row {
            let n = self.original_bytes(true);
            let spans = device_spans_with_resolver(
                geometry,
                layout,
                row_resolver,
                true,
                u64::from(slot.0),
            )?;
            let (u, representation, chunks) = select_packet(window, true, 0, rank, n)?;
            let route = self.decode_route(u, representation)?;
            stored += u.stored_length;
            transferred += self.restore_single_unit(
                true, u, route, &chunks, &spans, stream, event, copy_gate, stats,
            )? as u64;
        }
        stats.stored_bytes = stored;
        Ok(transferred)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageRunKind {
    GpuBatch,
    CpuBatch,
    Single,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PageRun {
    kind: PageRunKind,
    start: usize,
    end: usize,
}

fn partition_restore_pages_by(
    len: usize,
    route_at: impl Fn(usize) -> DecodeRoute,
    gpu_batch_cap: usize,
    cpu_batch_cap: usize,
) -> Vec<PageRun> {
    if len == 0 {
        return Vec::new();
    }
    let gpu_cap = gpu_batch_cap.max(1);
    let cpu_cap = cpu_batch_cap.max(1);
    let mut runs = Vec::with_capacity(len.div_ceil(gpu_cap.max(cpu_cap)));
    let mut i = 0;
    let mut cur_is_gpu: Option<bool> = None;
    while i < len {
        let is_gpu = cur_is_gpu
            .take()
            .unwrap_or_else(|| route_at(i) == DecodeRoute::GpuOnDevice);
        let cap = if is_gpu { gpu_cap } else { cpu_cap };
        let mut j = i + 1;
        while j < len && j - i < cap {
            let next_gpu = route_at(j) == DecodeRoute::GpuOnDevice;
            if next_gpu != is_gpu {
                cur_is_gpu = Some(next_gpu);
                break;
            }
            j += 1;
        }
        let kind = if j - i > 1 {
            if is_gpu {
                PageRunKind::GpuBatch
            } else {
                PageRunKind::CpuBatch
            }
        } else {
            PageRunKind::Single
        };
        runs.push(PageRun {
            kind,
            start: i,
            end: j,
        });
        i = j;
    }
    runs
}

/// Acquires `CopyEngineGate::enter_offload_batch` at `priority` before locking the GPU
/// codec mutex (preserving lock order) and exposes the gate lease to `f` so capture paths
/// can release `CopyEngineGate` immediately after D2H sync while still holding the codec
/// mutex for CPU slab emission out of pinned staging memory.
fn with_gpu_codec_releasing_gate<T, R>(
    copy_gate: Option<&TimedGate<'_>>,
    priority: OffloadPriority,
    codec: &Mutex<T>,
    f: impl FnOnce(&mut T, &mut Option<crate::offload::copy_gate::OffloadBatchGuard<'_>>) -> Result<R>,
) -> Result<R> {
    let mut ce = copy_gate
        .map(|gate| gate.enter_offload_batch(priority))
        .transpose()?;
    let mut guard = codec.lock().unwrap();
    f(&mut guard, &mut ce)
}

/// Acquires `CopyEngineGate::enter_offload_batch` before locking the GPU codec mutex so
/// background capture threads waiting on active peer-copy graphs never hold the codec mutex.
fn with_gpu_codec_locked<T, R>(
    copy_gate: Option<&TimedGate<'_>>,
    codec: &Mutex<T>,
    f: impl FnOnce(&mut T) -> Result<R>,
) -> Result<R> {
    with_gpu_codec_releasing_gate(
        copy_gate,
        OffloadPriority::Background,
        codec,
        |guard, _ce| f(guard),
    )
}

/// Runs CPU packet validation (`prepare`) outside both locks, stages into pinned host
/// buffers (`stage`) under `codec.try_lock()` without holding `CopyEngineGate`, and
/// acquires an immediate `CopyEngineGate` offload lease strictly around GPU H2D/kernel
/// execution (`execute`). Returns `Ok(None)` without waiting, running `prepare`, or
/// burning a wave token when another thread already holds the codec mutex or a
/// peer-copy graph blocks entry, allowing foreground restores to fall back immediately
/// to CPU decoding without duplicate CRC32 work or deadlock.
fn try_with_gpu_codec_staged<T, P, R>(
    copy_gate: Option<&TimedGate<'_>>,
    priority: OffloadPriority,
    codec: &Mutex<T>,
    prepare: impl FnOnce() -> Result<P>,
    stage: impl FnOnce(&mut T, &P) -> Result<()>,
    execute: impl FnOnce(&mut T, &P) -> Result<R>,
) -> Result<Option<R>> {
    if let Some(gate) = copy_gate
        && gate.would_wait_offload(priority)?
    {
        return Ok(None);
    }
    // Bail before CPU CRC32 and header parsing when another thread already holds the
    // codec mutex, dropping the probe guard immediately so `prepare` runs unlocked.
    if codec.try_lock().is_err() {
        return Ok(None);
    }
    let prepared = prepare()?;
    // A concurrent capture thread can claim `codec.lock()` in `with_gpu_codec_releasing_gate`
    // while `prepare` ran unlocked; bail to CPU fallback rather than blocking.
    let Ok(mut guard) = codec.try_lock() else {
        return Ok(None);
    };
    stage(&mut guard, &prepared)?;
    // Lock-order invariant: `with_gpu_codec_releasing_gate` acquires `CopyEngineGate` before
    // `codec.lock()`, so this acquisition while holding `guard` MUST remain non-blocking
    // (`try_enter_offload_batch`) to prevent an ABBA deadlock.
    let _ce = match copy_gate {
        Some(gate) => match gate.try_enter_offload_batch(priority)? {
            Some(ce) => Some(ce),
            None => return Ok(None),
        },
        None => None,
    };
    execute(&mut guard, &prepared).map(Some)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeRoute {
    Literal,
    Cpu,
    GpuOnCpu,
    GpuOnDevice,
}

fn sync_on_err<T, E>(stream: &Stream, res: std::result::Result<T, E>) -> std::result::Result<T, E> {
    if res.is_err() {
        let _ = stream.synchronize();
    }
    res
}

/// Single-pass O(packets.len() + count) page-packet lookup for one rank across
/// logical indices `first..first + count`, preserving the exact first-match
/// tie-breaking of `packets.iter().find(...)` for every slot.
fn index_page_packet_slots<T>(
    packets: &[T],
    first: u64,
    count: usize,
    rank: usize,
    unit_of: impl Fn(&T) -> &PackedUnit,
) -> Vec<Option<usize>> {
    let mut indexed = vec![None; count];
    if count == 0 {
        return indexed;
    }
    let kind = Kind::Page as i32;
    let rank_u32 = rank as u32;
    let mut filled = 0usize;
    for (pkt_idx, item) in packets.iter().enumerate() {
        let u = unit_of(item);
        if u.kind != kind {
            continue;
        }
        let Some(offset) = u.logical_index.checked_sub(first) else {
            continue;
        };
        let Ok(slot) = usize::try_from(offset) else {
            continue;
        };
        if slot >= count || indexed[slot].is_some() {
            continue;
        }
        if u.stored_rank == rank_u32 || u.replicas.contains(&rank_u32) {
            indexed[slot] = Some(pkt_idx);
            filled += 1;
            if filled == count {
                break;
            }
        }
    }
    indexed
}

fn validate_packet<'a>(
    packet: &'a PinnedPacket,
    original_bytes: usize,
) -> Result<(&'a PackedUnit, Representation, Vec<&'a [u8]>)> {
    let u = &packet.unit;
    // The pool lease holds the source through the all-rank fence.
    let chunks = unsafe { packet.chunks() };
    let representation = Representation::try_from(u.representation)
        .map_err(|_| invalid("unknown codec share representation"))?;
    if u.original_length != original_bytes as u64
        || u.stored_length != chunks.iter().map(|c| c.len() as u64).sum::<u64>()
    {
        return Err(invalid("incompatible codec share"));
    }
    Ok((u, representation, chunks))
}

fn select_packet<'a>(
    window: &'a Window,
    row: bool,
    index: u64,
    rank: usize,
    original_bytes: usize,
) -> Result<(&'a PackedUnit, Representation, Vec<&'a [u8]>)> {
    let kind = (if row { Kind::Row } else { Kind::Page }) as i32;
    let packet = window
        .packets
        .iter()
        .find(|p| {
            let u = &p.unit;
            u.kind == kind
                && u.logical_index == index
                && (u.stored_rank == rank as u32 || u.replicas.contains(&(rank as u32)))
        })
        .ok_or_else(|| invalid("missing codec rank share"))?;
    validate_packet(packet, original_bytes)
}

fn decode_unit_cpu(
    u: &PackedUnit,
    route: DecodeRoute,
    chunks: &[&[u8]],
    raw: &mut [u8],
    cpu_plan: &Plan,
    gpu_plan: &GpuPlan,
    pool: Option<&rayon::ThreadPool>,
) -> Result<()> {
    match route {
        DecodeRoute::Literal => {
            let mut pos = 0;
            for c in chunks {
                let end = pos + c.len();
                raw.get_mut(pos..end)
                    .ok_or_else(|| invalid("literal length mismatch"))?
                    .copy_from_slice(c);
                pos = end;
            }
            if pos != raw.len() {
                return Err(invalid("literal length mismatch"));
            }
            packed::verify_units(std::slice::from_ref(u), raw)?;
            Ok(())
        }
        DecodeRoute::Cpu => cpu_plan
            .decode_checked(chunks, raw, u.stored_crc, u.original_crc, pool)
            .map_err(decode_error),
        DecodeRoute::GpuOnCpu => gpu_plan
            .decode_checked_cpu(chunks, raw, u.stored_crc, u.original_crc, pool)
            .map_err(decode_error),
        DecodeRoute::GpuOnDevice => Err(invalid("GPU packet dispatched to CPU decoder")),
    }
}

fn reject_duplicate_pages(job: &Job) -> Result<()> {
    let pages = &job.pages;
    let len = pages.len();
    if len <= 1 {
        return Ok(());
    }
    let first = pages[0].0.0;
    let mut prev = first;
    let mut min_id = first;
    let mut max_id = first;
    let mut strictly_ascending = true;
    for &(page, _) in &pages[1..] {
        let id = page.0;
        if id == prev {
            return Err(invalid("codec window repeats a device page"));
        }
        if id < prev {
            strictly_ascending = false;
        }
        if id < min_id {
            min_id = id;
        }
        if id > max_id {
            max_id = id;
        }
        prev = id;
    }
    if strictly_ascending {
        return Ok(());
    }
    if len <= 16 {
        for (i, &(page, _)) in pages.iter().enumerate() {
            if pages[..i].iter().any(|&(prior, _)| prior == page) {
                return Err(invalid("codec window repeats a device page"));
            }
        }
        return Ok(());
    }
    let span = u64::from(max_id) - u64::from(min_id);
    if span < 4096 {
        let mut seen = [0u64; 64];
        for &(page, _) in pages {
            let offset = (page.0 - min_id) as usize;
            let word = offset >> 6;
            let bit = 1u64 << (offset & 63);
            if (seen[word] & bit) != 0 {
                return Err(invalid("codec window repeats a device page"));
            }
            seen[word] |= bit;
        }
        return Ok(());
    }
    if span < 65_536 {
        let words = ((span as usize) >> 6) + 1;
        let mut seen = vec![0u64; words];
        for &(page, _) in pages {
            let offset = (page.0 - min_id) as usize;
            let word = offset >> 6;
            let bit = 1u64 << (offset & 63);
            if (seen[word] & bit) != 0 {
                return Err(invalid("codec window repeats a device page"));
            }
            seen[word] |= bit;
        }
        return Ok(());
    }
    let mut seen = std::collections::HashSet::with_capacity(len);
    for &(page, _) in pages {
        if !seen.insert(page.0) {
            return Err(invalid("codec window repeats a device page"));
        }
    }
    Ok(())
}

fn device_spans(
    geometry: &CacheGeometry,
    layout: &RankLayout,
    row: bool,
    id: u64,
) -> Result<Vec<DeviceSpan>> {
    device_spans_with_resolver(geometry, layout, None, row, id)
}

fn device_spans_with_resolver(
    geometry: &CacheGeometry,
    layout: &RankLayout,
    row_resolver: Option<&dyn crate::offload::RowAddressResolver>,
    row: bool,
    id: u64,
) -> Result<Vec<DeviceSpan>> {
    if row {
        let device = super::resolve_row_unit_address(geometry, row_resolver, id)?;
        return Ok(vec![DeviceSpan {
            device,
            offset: 0,
            length: geometry.row.unit_bytes as usize,
        }]);
    }
    if id >= geometry.page_capacity {
        return Err(invalid("codec destination id outside cache"));
    }
    Ok(geometry
        .planes
        .iter()
        .zip(&layout.plane_offsets)
        .map(|(p, off)| DeviceSpan {
            device: p.unit_address(id),
            offset: *off as usize,
            length: p.unit_bytes as usize,
        })
        .collect())
}

fn decode_error(error: std::io::Error) -> Error {
    if let Some(checksum) = error
        .get_ref()
        .and_then(|cause| cause.downcast_ref::<Checksum>())
    {
        Error::carrying(*checksum)
    } else {
        Error::carrying(error)
    }
}

fn zero_span_gaps(buf: &mut [u8], spans: &[DeviceSpan]) {
    let mut covered = 0usize;
    let mut contiguous = true;
    for s in spans {
        if s.offset != covered {
            contiguous = false;
            break;
        }
        covered += s.length;
    }
    if contiguous && covered == buf.len() {
        return;
    }
    buf.fill(0);
}

fn copy_spans_batch<S: AsRef<[DeviceSpan]>>(
    stream: &Stream,
    event: &Event,
    copy_gate: Option<&TimedGate<'_>>,
    direction: Direction,
    batch: &[(usize, S)],
    host: u64,
) -> Result<()> {
    let max_batch = copy_batch_limit(direction, copy_gate.is_some());
    let mut copies = GatedCopies::new(stream, event, copy_gate, direction);
    let mut dsts = Vec::new();
    let mut srcs = Vec::new();
    let mut lens = Vec::new();
    let mut queued = 0usize;
    let mut flush = |dsts: &mut Vec<u64>,
                     srcs: &mut Vec<u64>,
                     lens: &mut Vec<usize>,
                     queued: &mut usize|
     -> Result<()> {
        if !lens.is_empty() {
            // SAFETY: Each span is inside this rank's cache and the pinned staging buffer stays mapped.
            unsafe {
                copies.batch(dsts, srcs, lens)?;
            }
            dsts.clear();
            srcs.clear();
            lens.clear();
            *queued = 0;
        }
        Ok(())
    };
    for (slot_start, spans) in batch {
        let base = host + *slot_start as u64;
        for p in spans.as_ref() {
            for start in (0..p.length).step_by(max_batch) {
                let n = (p.length - start).min(max_batch);
                if !lens.is_empty() && (lens.len() >= BATCH_ENTRIES || queued + n > max_batch) {
                    flush(&mut dsts, &mut srcs, &mut lens, &mut queued)?;
                }
                let dev = p.device + start as u64;
                let hst = base + p.offset as u64 + start as u64;
                let (dst, src) = match direction {
                    Direction::In => (dev, hst),
                    Direction::Out => (hst, dev),
                };
                dsts.push(dst);
                srcs.push(src);
                lens.push(n);
                queued += n;
            }
        }
    }
    flush(&mut dsts, &mut srcs, &mut lens, &mut queued)?;
    copies.finish()
}

#[cfg(all(test, target_os = "linux", feature = "runtime-core"))]
mod tests {
    use super::*;
    use crate::runtime_core::driver::Driver;
    use flare_selene::{
        PageId, StateSlotId,
        codec_copy::PinnedPacket,
        geometry::{CacheGeometry, CodecField, Plane},
        offload::KvCompression,
        shared::wire::packed_unit::Kind,
    };
    use std::time::Duration;

    fn run_roundtrip_mode(
        placement: KvCompression,
        copy_gate: Option<Arc<crate::offload::CopyEngineGate>>,
    ) {
        let driver = Driver::load().unwrap();
        let mut ctx = std::ptr::null_mut();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver
                .check(
                    "cuDevicePrimaryCtxRetain",
                    (driver.primary_ctx_retain)(&mut ctx, 0),
                )
                .unwrap();
        }
        struct PrimaryCtx<'a>(&'a Driver);
        impl Drop for PrimaryCtx<'_> {
            fn drop(&mut self) {
                unsafe {
                    let _ = (self.0.primary_ctx_release)(0);
                }
            }
        }
        let _guard = PrimaryCtx(&driver);
        let context = ctx as usize;
        let stream = Stream::open_lowest_priority(context, 0).unwrap();
        let (page_bytes, row_bytes) = (4096usize, 65536usize);
        let n_pages = 4usize;
        let mut page_mem = stream.mapped_host_buffer(page_bytes * n_pages * 2).unwrap();
        let mut row_mem = stream.mapped_host_buffer(row_bytes * 3).unwrap();
        let page_addr = stream.mapped_address(&page_mem).unwrap() as u64;
        let row_addr = stream.mapped_address(&row_mem).unwrap() as u64;
        let mut geometry = CacheGeometry {
            placement,
            codec_fields: vec![
                CodecField {
                    buffer: "kv".into(),
                    offset: 0,
                    length: page_bytes as u64,
                    encoding: 2, // Bfloat16
                },
                CodecField {
                    buffer: "state".into(),
                    offset: 0,
                    length: row_bytes as u64,
                    encoding: 1, // Float32Matrix128
                },
            ],
            snapshot_pages: Vec::new(),
            page_tokens: 64,
            page_capacity: (n_pages * 2) as u64,
            row_capacity: 3,
            planes: vec![Plane {
                name: "kv".into(),
                address: page_addr,
                unit_bytes: page_bytes as u64,
            }],
            row: Plane {
                name: "state".into(),
                address: row_addr,
                unit_bytes: row_bytes as u64,
            },
        };

        // Populate source pages 0..n_pages and row 1 in device-visible memory (row 0 is null).
        let src_pages: Vec<Vec<u8>> = (0..n_pages)
            .map(|p| {
                (0..page_bytes)
                    .map(|i| (((i + p * 17) / 7) % 13) as u8)
                    .collect()
            })
            .collect();
        let mut row1 = vec![0u8; row_bytes];
        for c in 0..128 {
            for r in 0..128 {
                let v = ((r as f32 * 0.01).sin() * (c as f32 * 0.02).cos()).to_bits();
                let idx = (c * 128 + r) * 4;
                row1[idx..idx + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        for (p, data) in src_pages.iter().enumerate() {
            page_mem.bytes_mut()[p * page_bytes..(p + 1) * page_bytes].copy_from_slice(data);
        }
        row_mem.bytes_mut()[..row_bytes].fill(0);
        row_mem.bytes_mut()[row_bytes..row_bytes * 2].copy_from_slice(&row1);
        page_mem.bytes_mut()[n_pages * page_bytes..].fill(0xa5);
        row_mem.bytes_mut()[row_bytes * 2..].fill(0xa5);

        let mut transfers = if geometry.placement == KvCompression::Gpu {
            let path = std::env::var("FLARE_TEST_KV_CODEC_CUBIN")
                .expect("set FLARE_TEST_KV_CODEC_CUBIN to a compiled kv_codec_gpu.cubin");
            let cubin = Arc::new(std::fs::read(path).unwrap());
            Copiers::with_gate(vec![cubin], copy_gate.clone())
                .start(&[(context, 0)], vec![geometry.clone()], None)
                .unwrap()
        } else {
            Copiers::with_gate(Vec::new(), copy_gate.clone())
                .start(&[(context, 0)], vec![geometry.clone()], None)
                .unwrap()
        };

        // 1. Capture VRAM -> packed host (Direction::Out) across multiple pages + row.
        let cap_win = Window::capture(0);
        let peer_guard = copy_gate.as_ref().map(|g| g.enter_peer_graph().unwrap());
        transfers
            .submit(Job {
                target_rank: None,
                id: flare_selene::JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: (0..n_pages as u32)
                    .map(|p| (PageId(p), p as usize))
                    .collect(),
                row: Some((StateSlotId(1), vec![0])),
                replication: Default::default(),
                codec: Some(cap_win.clone()),
            })
            .unwrap();
        if let Some(guard) = peer_guard {
            std::thread::sleep(Duration::from_millis(30));
            let mut early = Vec::new();
            transfers.poll(&mut early);
            assert!(
                early.is_empty(),
                "gated codec capture completed while PeerGraphGuard was held"
            );
            drop(guard);
        }
        let cap_reply = loop {
            let mut out = Vec::new();
            transfers.poll(&mut out);
            if let Some(reply) = out.pop() {
                break reply;
            }
            std::thread::yield_now();
        };
        cap_reply.result.unwrap();
        let slots = cap_win.capture.as_ref().unwrap().take_sorted();
        assert_eq!(slots.len(), n_pages + 1);
        for p in 0..n_pages {
            assert_eq!(slots[p].unit.kind, Kind::Page as i32);
            assert_eq!(slots[p].unit.representation, Representation::Packet as i32);
            assert!(slots[p].bytes.len() < page_bytes);
        }
        assert_eq!(slots[n_pages].unit.kind, Kind::Row as i32);
        assert_eq!(
            slots[n_pages].unit.representation,
            Representation::Packet as i32
        );
        assert!(slots[n_pages].bytes.len() < row_bytes);

        // 2. Restore packed host -> VRAM pages n_pages..2*n_pages and row 2 (Direction::In)
        let restore_win = Window::restore_pinned(
            0,
            slots
                .iter()
                .map(|s| unsafe {
                    PinnedPacket::from_registered(
                        s.unit.clone(),
                        vec![(s.bytes.as_ptr() as usize, s.bytes.len())],
                    )
                })
                .collect(),
        );
        transfers
            .submit(Job {
                target_rank: None,
                id: flare_selene::JobId(2),
                window: 0,
                direction: Direction::In,
                pages: (0..n_pages as u32)
                    .map(|p| (PageId(n_pages as u32 + p), p as usize))
                    .collect(),
                row: Some((StateSlotId(2), vec![0])),
                replication: Default::default(),
                codec: Some(restore_win),
            })
            .unwrap();
        let res_reply = loop {
            let mut out = Vec::new();
            transfers.poll(&mut out);
            if let Some(reply) = out.pop() {
                break reply;
            }
            std::thread::yield_now();
        };
        res_reply.result.unwrap();
        for (p, data) in src_pages.iter().enumerate() {
            let dst_off = (n_pages + p) * page_bytes;
            assert_eq!(
                &page_mem.bytes()[dst_off..dst_off + page_bytes],
                data.as_slice()
            );
        }
        assert_eq!(&row_mem.bytes()[row_bytes * 2..row_bytes * 3], &row1);

        // 3. Corrupt stored CRC must fail cleanly and count a stored verification failure.
        let mut bad_u = slots[0].unit.clone();
        bad_u.stored_crc ^= 1;
        let bad_win = Window::restore_pinned(
            0,
            vec![unsafe {
                PinnedPacket::from_registered(
                    bad_u,
                    vec![(slots[0].bytes.as_ptr() as usize, slots[0].bytes.len())],
                )
            }],
        );
        transfers
            .submit(Job {
                target_rank: None,
                id: flare_selene::JobId(3),
                window: 0,
                direction: Direction::In,
                pages: vec![(PageId(1), 0)],
                row: None,
                replication: Default::default(),
                codec: Some(bad_win),
            })
            .unwrap();
        let bad_reply = loop {
            let mut out = Vec::new();
            transfers.poll(&mut out);
            if let Some(reply) = out.pop() {
                break reply;
            }
            std::thread::yield_now();
        };
        assert!(bad_reply.result.is_err());
        let stats = *transfers.decode_counters().unwrap().lock().unwrap();
        assert_eq!(stats.stored_failures, 1);
        assert_eq!(stats.failed_windows, 1);

        geometry.placement = KvCompression::Off;
        let mut off = Copiers::new(Vec::new())
            .start(&[(context, 0)], vec![geometry], None)
            .unwrap();
        assert!(off.codec_profile().is_none());
        transfers.close().unwrap();
        off.close().unwrap();
    }

    #[test]
    #[ignore = "exercises CPU VRAM <-> DRAM capture and restore onto a GPU"]
    fn cpu_vram_capture_and_restore_copies_exact_bytes_and_rejects_corruption() {
        run_roundtrip_mode(KvCompression::Cpu, None);
    }

    #[test]
    #[ignore = "exercises GPU GKV1 VRAM <-> DRAM capture and restore onto a GPU"]
    fn gpu_vram_capture_and_restore_copies_exact_bytes_and_rejects_corruption() {
        run_roundtrip_mode(KvCompression::Gpu, None);
    }

    #[test]
    #[ignore = "exercises gated CPU and GPU codec capture and restore against CopyEngineGate"]
    fn gated_cpu_and_gpu_codec_capture_and_restore_defer_while_peer_graph_holds_gate() {
        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        run_roundtrip_mode(KvCompression::Cpu, Some(Arc::clone(&gate)));
        run_roundtrip_mode(KvCompression::Gpu, Some(gate));
    }

    #[test]
    #[ignore = "exercises mixed CPU ZKV1 <-> GPU GKV1 cross-mode restore without abandoning cache"]
    fn mixed_cpu_and_gpu_modes_restore_each_others_packets_and_write_their_own() {
        let driver = Driver::load().unwrap();
        let mut ctx = std::ptr::null_mut();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver
                .check(
                    "cuDevicePrimaryCtxRetain",
                    (driver.primary_ctx_retain)(&mut ctx, 0),
                )
                .unwrap();
        }
        struct PrimaryCtx<'a>(&'a Driver);
        impl Drop for PrimaryCtx<'_> {
            fn drop(&mut self) {
                unsafe {
                    let _ = (self.0.primary_ctx_release)(0);
                }
            }
        }
        let _guard = PrimaryCtx(&driver);
        let context = ctx as usize;
        let stream = Stream::open_lowest_priority(context, 0).unwrap();
        let (page_bytes, row_bytes) = (4096usize, 65536usize);
        let mut page_mem = stream.mapped_host_buffer(page_bytes * 2).unwrap();
        let mut row_mem = stream.mapped_host_buffer(row_bytes * 3).unwrap();
        let page_addr = stream.mapped_address(&page_mem).unwrap() as u64;
        let row_addr = stream.mapped_address(&row_mem).unwrap() as u64;
        let mut base_geo = CacheGeometry {
            placement: KvCompression::Cpu,
            codec_fields: vec![
                CodecField {
                    buffer: "kv".into(),
                    offset: 0,
                    length: page_bytes as u64,
                    encoding: 2,
                },
                CodecField {
                    buffer: "state".into(),
                    offset: 0,
                    length: row_bytes as u64,
                    encoding: 1,
                },
            ],
            snapshot_pages: Vec::new(),
            page_tokens: 64,
            page_capacity: 2,
            row_capacity: 3,
            planes: vec![Plane {
                name: "kv".into(),
                address: page_addr,
                unit_bytes: page_bytes as u64,
            }],
            row: Plane {
                name: "state".into(),
                address: row_addr,
                unit_bytes: row_bytes as u64,
            },
        };
        let page0: Vec<u8> = (0..page_bytes).map(|i| ((i / 7) % 13) as u8).collect();
        let mut row1 = vec![0u8; row_bytes];
        for c in 0..128 {
            for r in 0..128 {
                let v = ((r as f32 * 0.01).sin() * (c as f32 * 0.02).cos()).to_bits();
                let idx = (c * 128 + r) * 4;
                row1[idx..idx + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        page_mem.bytes_mut()[..page_bytes].copy_from_slice(&page0);
        row_mem.bytes_mut()[..row_bytes].fill(0);
        row_mem.bytes_mut()[row_bytes..row_bytes * 2].copy_from_slice(&row1);

        let cpu_profile = flare_selene::shared::codec_layout::profile(
            &base_geo,
            flare_selene::shared::codec_layout::REVISION_CPU,
        )
        .unwrap();
        let gpu_profile = flare_selene::shared::codec_layout::profile(
            &base_geo,
            flare_selene::shared::codec_layout::REVISION_GPU,
        )
        .unwrap();
        assert_ne!(cpu_profile, gpu_profile);

        let test_cubin = || -> Vec<Arc<Vec<u8>>> {
            let path = std::env::var("FLARE_TEST_KV_CODEC_CUBIN")
                .expect("set FLARE_TEST_KV_CODEC_CUBIN to a compiled kv_codec_gpu.cubin");
            vec![Arc::new(std::fs::read(path).unwrap())]
        };
        let mut cpu_xfer = Copiers::new(Vec::new())
            .start(&[(context, 0)], vec![base_geo.clone()], None)
            .unwrap();
        base_geo.placement = KvCompression::Gpu;
        let gpu_copiers = Copiers::new(test_cubin());
        let mut gpu_xfer = gpu_copiers
            .start(&[(context, 0)], vec![base_geo], None)
            .unwrap();

        // Both CPU and GPU modes advertise [ZKV1, GKV1] for full bidirectional pool interop.
        assert_eq!(
            cpu_xfer.codec_receive_profiles(),
            vec![cpu_profile, gpu_profile]
        );
        assert_eq!(
            gpu_xfer.codec_receive_profiles(),
            vec![cpu_profile, gpu_profile]
        );

        let run_one = |xfer: &mut Transfers, job: Job| {
            xfer.submit(job).unwrap();
            loop {
                let mut out = Vec::new();
                xfer.poll(&mut out);
                if let Some(reply) = out.pop() {
                    reply.result.unwrap();
                    return;
                }
                std::thread::yield_now();
            }
        };

        // 1. Capture in CPU mode (writes ZKV1 / cpu_profile)
        let cpu_cap = Window::capture(0);
        run_one(
            &mut cpu_xfer,
            Job {
                target_rank: None,
                id: flare_selene::JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: vec![(PageId(0), 0)],
                row: Some((StateSlotId(1), vec![0])),
                replication: Default::default(),
                codec: Some(cpu_cap.clone()),
            },
        );
        let cpu_slots = cpu_cap.capture.as_ref().unwrap().take_sorted();
        assert!(
            cpu_slots
                .iter()
                .all(|s| s.unit.profile.as_slice() == cpu_profile.as_slice())
        );

        // 2. Restore CPU ZKV1 packets using GPU-mode Transfers (decodes on CPU -> VRAM)
        page_mem.bytes_mut()[page_bytes..].fill(0xaa);
        row_mem.bytes_mut()[row_bytes * 2..].fill(0xaa);
        let zkv_win = Window::restore_pinned(
            0,
            cpu_slots
                .iter()
                .map(|s| unsafe {
                    PinnedPacket::from_registered(
                        s.unit.clone(),
                        vec![(s.bytes.as_ptr() as usize, s.bytes.len())],
                    )
                })
                .collect(),
        );
        run_one(
            &mut gpu_xfer,
            Job {
                target_rank: None,
                id: flare_selene::JobId(2),
                window: 0,
                direction: Direction::In,
                pages: vec![(PageId(1), 0)],
                row: Some((StateSlotId(2), vec![0])),
                replication: Default::default(),
                codec: Some(zkv_win),
            },
        );
        assert_eq!(&page_mem.bytes()[page_bytes..], &page0);
        assert_eq!(&row_mem.bytes()[row_bytes * 2..], &row1);

        // 3. Re-capture in GPU mode (writes GKV1 / gpu_profile)
        let gpu_cap = Window::capture(0);
        run_one(
            &mut gpu_xfer,
            Job {
                target_rank: None,
                id: flare_selene::JobId(3),
                window: 0,
                direction: Direction::Out,
                pages: vec![(PageId(1), 0)],
                row: Some((StateSlotId(2), vec![0])),
                replication: Default::default(),
                codec: Some(gpu_cap.clone()),
            },
        );
        let gpu_slots = gpu_cap.capture.as_ref().unwrap().take_sorted();
        assert!(
            gpu_slots
                .iter()
                .all(|s| s.unit.profile.as_slice() == gpu_profile.as_slice())
        );

        // 4. CPU-mode Transfers natively restores GKV1/v2 packets on CPU with zero GPU VRAM!
        page_mem.bytes_mut()[page_bytes..].fill(0x55);
        row_mem.bytes_mut()[row_bytes * 2..].fill(0x55);
        let gkv_win = Window::restore_pinned(
            0,
            gpu_slots
                .iter()
                .map(|s| unsafe {
                    PinnedPacket::from_registered(
                        s.unit.clone(),
                        vec![(s.bytes.as_ptr() as usize, s.bytes.len())],
                    )
                })
                .collect(),
        );
        run_one(
            &mut cpu_xfer,
            Job {
                target_rank: None,
                id: flare_selene::JobId(4),
                window: 0,
                direction: Direction::In,
                pages: vec![(PageId(1), 0)],
                row: Some((StateSlotId(2), vec![0])),
                replication: Default::default(),
                codec: Some(gkv_win),
            },
        );
        assert_eq!(&page_mem.bytes()[page_bytes..], &page0);
        assert_eq!(&row_mem.bytes()[row_bytes * 2..], &row1);

        cpu_xfer.close().unwrap();
        gpu_xfer.close().unwrap();
    }

    #[test]
    fn device_spans_rejects_null_state_slot_zero() {
        let geometry = CacheGeometry {
            placement: KvCompression::Cpu,
            codec_fields: Vec::new(),
            snapshot_pages: Vec::new(),
            page_tokens: 64,
            page_capacity: 4,
            row_capacity: 4,
            planes: vec![Plane {
                name: "kv".into(),
                address: 0x1000,
                unit_bytes: 4096,
            }],
            row: Plane {
                name: "state".into(),
                address: 0x10000,
                unit_bytes: 8192,
            },
        };
        let layout = flare_selene::Layout::new(std::slice::from_ref(&geometry)).unwrap();
        assert!(device_spans(&geometry, &layout.ranks[0], false, 0).is_ok());
        assert!(device_spans(&geometry, &layout.ranks[0], true, 0).is_err());
        assert!(device_spans(&geometry, &layout.ranks[0], true, 1).is_ok());
        assert!(device_spans(&geometry, &layout.ranks[0], true, 4).is_err());
    }

    #[test]
    fn partition_restore_pages_continues_gpu_batching_after_literal_and_cpu_pages() {
        use DecodeRoute::*;
        use PageRunKind::*;

        let partition_restore_pages = |routes: &[DecodeRoute], gpu_cap: usize, cpu_cap: usize| {
            partition_restore_pages_by(routes.len(), |i| routes[i], gpu_cap, cpu_cap)
        };

        // Leading Literal page must not abort GPU batching for trailing GpuOnDevice pages.
        let runs = partition_restore_pages(
            &[Literal, GpuOnDevice, GpuOnDevice, GpuOnDevice, GpuOnDevice],
            4,
            4,
        );
        assert_eq!(
            runs,
            vec![
                PageRun {
                    kind: Single,
                    start: 0,
                    end: 1
                },
                PageRun {
                    kind: GpuBatch,
                    start: 1,
                    end: 5
                },
            ]
        );

        // Interleaved singleton GpuOnDevice, Literal, Cpu batches, and multi-page GpuOnDevice runs.
        let runs = partition_restore_pages(
            &[
                GpuOnDevice,
                Literal,
                GpuOnDevice,
                GpuOnDevice,
                GpuOnDevice,
                Cpu,
                GpuOnCpu,
                GpuOnDevice,
                GpuOnDevice,
            ],
            4,
            4,
        );
        assert_eq!(
            runs,
            vec![
                PageRun {
                    kind: Single,
                    start: 0,
                    end: 1
                },
                PageRun {
                    kind: Single,
                    start: 1,
                    end: 2
                },
                PageRun {
                    kind: GpuBatch,
                    start: 2,
                    end: 5
                },
                PageRun {
                    kind: CpuBatch,
                    start: 5,
                    end: 7
                },
                PageRun {
                    kind: GpuBatch,
                    start: 7,
                    end: 9
                },
            ]
        );

        // Respects gpu_batch_cap and cpu_batch_cap limits and degenerates cleanly at cap == 1.
        let runs = partition_restore_pages(
            &[GpuOnDevice, GpuOnDevice, GpuOnDevice, Cpu, Cpu, Cpu],
            2,
            2,
        );
        assert_eq!(
            runs,
            vec![
                PageRun {
                    kind: GpuBatch,
                    start: 0,
                    end: 2
                },
                PageRun {
                    kind: Single,
                    start: 2,
                    end: 3
                },
                PageRun {
                    kind: CpuBatch,
                    start: 3,
                    end: 5
                },
                PageRun {
                    kind: Single,
                    start: 5,
                    end: 6
                },
            ]
        );
        let single_cap = partition_restore_pages(&[GpuOnDevice, GpuOnDevice], 1, 4);
        assert_eq!(
            single_cap,
            vec![
                PageRun {
                    kind: Single,
                    start: 0,
                    end: 1
                },
                PageRun {
                    kind: Single,
                    start: 1,
                    end: 2
                },
            ]
        );
        assert!(partition_restore_pages(&[], 4, 4).is_empty());
    }

    #[test]
    fn copy_engine_gate_before_codec_mutex_leaves_mutex_unheld_while_waiting_on_peer_graph() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let codec_mutex = Arc::new(Mutex::new(0usize));
        let peer_guard = gate.enter_peer_graph().unwrap();

        let finished = Arc::new(AtomicBool::new(false));
        let gate_c = Arc::clone(&gate);
        let mutex_c = Arc::clone(&codec_mutex);
        let finished_c = Arc::clone(&finished);

        // Exercises the production capture lock helper while a peer-copy graph holds CopyEngineGate.
        let capture = std::thread::spawn(move || {
            let timed_gate = TimedGate::new(&gate_c);
            with_gpu_codec_locked(Some(&timed_gate), &mutex_c, |count| {
                *count += 1;
                Ok(())
            })
            .unwrap();
            finished_c.store(true, Ordering::Release);
            timed_gate.wait()
        });

        gate.wait_offload_waiting(1, Duration::from_secs(10));
        let hold_started = Instant::now();
        std::thread::sleep(Duration::from_millis(30));
        let hold_elapsed = hold_started.elapsed();
        assert!(!finished.load(Ordering::Acquire));
        // Waiting background capture must not hold the codec mutex while blocked on CopyEngineGate.
        assert!(
            codec_mutex.try_lock().is_ok(),
            "background capture blocked on CopyEngineGate must not hold gpu.codec mutex"
        );

        // While PeerGraphGuard is held, foreground try_with_gpu_codec_staged must return Ok(None)
        // immediately (without blocking on CopyEngineGate or running prepare/stage) so CPU decode runs in parallel.
        let foreground_gate = TimedGate::new(&gate);
        let try_start = Instant::now();
        let prepare_ran = std::cell::Cell::new(false);
        assert!(
            try_with_gpu_codec_staged(
                Some(&foreground_gate),
                crate::offload::OffloadPriority::Urgent,
                &codec_mutex,
                || {
                    prepare_ran.set(true);
                    Ok(())
                },
                |_count, ()| Ok(()),
                |count, ()| {
                    *count += 1;
                    Ok(())
                },
            )
            .unwrap()
            .is_none(),
            "foreground try_with_gpu_codec_staged must fall back immediately while peer graph holds gate"
        );
        assert!(
            !prepare_ran.get(),
            "foreground fallback while peer graph holds gate must skip prepare"
        );
        assert!(
            try_start.elapsed() < Duration::from_millis(50),
            "try_with_gpu_codec_staged blocked behind PeerGraphGuard"
        );

        drop(peer_guard);
        let gate_wait = capture.join().unwrap();
        assert!(
            gate_wait >= hold_elapsed / 2,
            "expected gate_wait to capture CopyEngineGate block ({hold_elapsed:?}), got {gate_wait:?}"
        );
        assert!(finished.load(Ordering::Acquire));
        assert_eq!(*codec_mutex.lock().unwrap(), 1);

        // Contended codec.try_lock() returns Ok(None) immediately without running prepare,
        // blocking, or touching CopyEngineGate.
        let held = codec_mutex.lock().unwrap();
        let prepare_ran_contended = std::cell::Cell::new(false);
        assert!(
            try_with_gpu_codec_staged(
                Some(&foreground_gate),
                crate::offload::OffloadPriority::Urgent,
                &codec_mutex,
                || {
                    prepare_ran_contended.set(true);
                    Ok(())
                },
                |_count, ()| Ok(()),
                |count, ()| {
                    *count += 1;
                    Ok(())
                },
            )
            .unwrap()
            .is_none()
        );
        assert!(
            !prepare_ran_contended.get(),
            "contended codec mutex must bail before running CPU CRC32/header prepare"
        );
        let peer_after_contention = gate.enter_peer_graph().unwrap();
        drop(peer_after_contention);
        drop(held);

        // Uncontended foreground staged path succeeds through the same helper.
        assert_eq!(
            try_with_gpu_codec_staged(
                Some(&foreground_gate),
                crate::offload::OffloadPriority::Urgent,
                &codec_mutex,
                || Ok(10usize),
                |count, _| {
                    *count += 1;
                    Ok(())
                },
                |count, &v| Ok(*count + v),
            )
            .unwrap(),
            Some(12)
        );
    }

    #[test]
    fn try_with_gpu_codec_staged_keeps_prepare_and_stage_outside_copy_gate() {
        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let codec_mutex = Arc::new(Mutex::new(0usize));
        let timed_gate = TimedGate::new(&gate);

        let res = try_with_gpu_codec_staged(
            Some(&timed_gate),
            crate::offload::OffloadPriority::Urgent,
            &codec_mutex,
            || {
                // Neither codec mutex nor CopyEngineGate is held during CPU CRC32/header prep.
                assert!(codec_mutex.try_lock().is_ok());
                let peer = gate.enter_peer_graph().unwrap();
                drop(peer);
                Ok(42usize)
            },
            |count, &prepared| {
                // Codec mutex is held during h_pinned staging, but CopyEngineGate is NOT held.
                assert_eq!(prepared, 42);
                *count += 1;
                let peer = gate.enter_peer_graph().unwrap();
                drop(peer);
                Ok(())
            },
            |count, &prepared| {
                // CopyEngineGate IS held during CUDA H2D/kernel execution.
                assert_eq!(*count, 1);
                assert!(
                    gate.try_enter_offload_batch(crate::offload::OffloadPriority::Urgent)
                        .unwrap()
                        .is_some(),
                    "concurrent offload batches remain allowed during execute"
                );
                Ok(prepared + *count)
            },
        )
        .unwrap();
        assert_eq!(res, Some(43));

        // If a peer graph enters while staging is in progress, execute is skipped cleanly
        // (returning Ok(None)) so the caller falls back to CPU decode without blocking.
        let executed = std::cell::Cell::new(false);
        let mut peer_during_stage = None;
        let fallback = try_with_gpu_codec_staged(
            Some(&timed_gate),
            crate::offload::OffloadPriority::Urgent,
            &codec_mutex,
            || Ok(()),
            |_count, ()| {
                peer_during_stage = Some(gate.enter_peer_graph().unwrap());
                Ok(())
            },
            |_count, ()| {
                executed.set(true);
                Ok(())
            },
        )
        .unwrap();
        assert!(fallback.is_none());
        assert!(!executed.get());
        drop(peer_during_stage);
    }

    #[test]
    fn with_gpu_codec_releasing_gate_unblocks_peer_graph_before_cpu_emission_and_yields_per_batch()
    {
        use std::sync::{
            Barrier,
            atomic::{AtomicUsize, Ordering},
        };

        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let codec_mutex = Arc::new(Mutex::new(0usize));
        let emit_entered = Arc::new(Barrier::new(2));
        let emit_release = Arc::new(Barrier::new(2));
        let batches_started = Arc::new(AtomicUsize::new(0));

        let g = Arc::clone(&gate);
        let m = Arc::clone(&codec_mutex);
        let ee = Arc::clone(&emit_entered);
        let er = Arc::clone(&emit_release);
        let bs = Arc::clone(&batches_started);
        let capture = std::thread::spawn(move || {
            let timed_gate = TimedGate::new(&g);
            for batch in 0..2 {
                with_gpu_codec_releasing_gate(
                    Some(&timed_gate),
                    crate::offload::OffloadPriority::Background,
                    &m,
                    |count, ce| {
                        bs.fetch_add(1, Ordering::Release);
                        *count += 1;
                        // Simulated D2H sync completed: release CopyEngineGate before CPU slab memcpy.
                        ce.take();
                        if batch == 0 {
                            ee.wait();
                            er.wait();
                        }
                        Ok(())
                    },
                )
                .unwrap();
            }
        });

        // Wait until batch 0 has dropped CopyEngineGate and entered simulated CPU slab emission.
        emit_entered.wait();
        // Codec mutex remains held to protect pinned staging memory during CPU emission.
        assert!(
            codec_mutex.try_lock().is_err(),
            "codec mutex must stay held during CPU slab emission from pinned staging"
        );
        // Peer-copy graph must enter immediately while batch 0 is still performing CPU slab emission.
        let peer_guard = gate.enter_peer_graph().unwrap();
        emit_release.wait();

        // While peer_guard is held, batch 1 must yield and block at CopyEngineGate instead of
        // running back-to-back under batch 0's lease.
        gate.wait_offload_waiting(1, Duration::from_secs(5));
        assert_eq!(
            batches_started.load(Ordering::Acquire),
            1,
            "batch 1 must not start while a waiting peer-copy graph holds CopyEngineGate"
        );
        assert!(
            codec_mutex.try_lock().is_ok(),
            "batch 1 waiting at CopyEngineGate must not hold the codec mutex"
        );

        drop(peer_guard);
        capture.join().unwrap();
        assert_eq!(batches_started.load(Ordering::Acquire), 2);
        assert_eq!(*codec_mutex.lock().unwrap(), 2);

        // Error before ce.take() still releases CopyEngineGate cleanly on return.
        let timed_gate = TimedGate::new(&gate);
        let err = with_gpu_codec_releasing_gate(
            Some(&timed_gate),
            crate::offload::OffloadPriority::Background,
            &codec_mutex,
            |_count, ce| {
                assert!(ce.is_some());
                Err::<(), _>(invalid("simulated D2H failure"))
            },
        );
        assert!(err.is_err());
        let _peer_after_err = gate.enter_peer_graph().unwrap();
    }

    #[test]
    fn reject_duplicate_pages_randomized_differential_parity() {
        // Frozen verbatim pre-change oracle from commit 29073c14.
        fn legacy_reject_duplicate_pages(job: &Job) -> Result<()> {
            if job
                .pages
                .iter()
                .enumerate()
                .any(|(i, (page, _))| job.pages[..i].iter().any(|(prior, _)| prior == page))
            {
                return Err(invalid("codec window repeats a device page"));
            }
            Ok(())
        }

        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
        }

        let mk_job = |ids: &[u32]| Job {
            target_rank: None,
            id: flare_selene::JobId(1),
            window: 0,
            direction: Direction::In,
            pages: ids
                .iter()
                .enumerate()
                .map(|(i, &p)| (PageId(p), i))
                .collect(),
            row: None,
            replication: Default::default(),
            codec: None,
        };

        // Targeted edge cases covering every branch:
        // empty, singleton, ascending, adjacent dup, <=16, stack bitset (<4096),
        // heap bitset (4096..65536), HashSet (>=65536 including 0 & u32::MAX).
        let explicit: Vec<Vec<u32>> = vec![
            vec![],
            vec![7],
            vec![1, 2, 3, 4, 5],
            vec![1, 2, 2, 3],
            vec![9, 4, 7, 1, 9],
            (0..32u32).rev().collect(),
            {
                let mut v: Vec<u32> = (1000..1040).rev().collect();
                v.push(1017);
                v
            },
            {
                let mut v: Vec<u32> = (0..40u32).map(|i| 500 + i * 250).collect();
                v.reverse();
                v
            },
            {
                let mut v: Vec<u32> = (0..40u32).map(|i| 500 + i * 250).collect();
                v.reverse();
                v[35] = v[3];
                v
            },
            {
                let mut v: Vec<u32> = (0..32u32).map(|i| i * 10_000).collect();
                v.push(u32::MAX);
                v.reverse();
                v
            },
            {
                let mut v: Vec<u32> = (0..32u32).map(|i| i * 10_000).collect();
                v.push(u32::MAX);
                v.push(0);
                v
            },
        ];
        for ids in &explicit {
            let job = mk_job(ids);
            let got = reject_duplicate_pages(&job);
            let want = legacy_reject_duplicate_pages(&job);
            assert_eq!(got.is_ok(), want.is_ok(), "mismatch on explicit {ids:?}");
            if let (Err(ge), Err(we)) = (got, want) {
                assert_eq!(ge.to_string(), we.to_string());
            }
        }

        let mut rng = SplitMix64(0xdead_beef_cafe_0001);
        for trial in 0..1000usize {
            let len = match trial % 5 {
                0 => (rng.next() % 18) as usize,
                1 => 17 + (rng.next() % 48) as usize,
                2 => 20 + (rng.next() % 64) as usize,
                3 => 20 + (rng.next() % 64) as usize,
                _ => 20 + (rng.next() % 80) as usize,
            };
            let stride: u32 = match trial % 4 {
                0 => 1,
                1 => 37,
                2 => 800,
                _ => 50_000,
            };
            let mut ids = Vec::with_capacity(len);
            let base = (rng.next() % 500) as u32;
            for i in 0..len {
                let raw = base.wrapping_add((i as u32).wrapping_mul(stride));
                ids.push(raw);
            }
            if trial % 3 != 0 && len > 1 {
                // Fisher-Yates shuffle to exercise non-ascending paths.
                for i in (1..len).rev() {
                    let j = (rng.next() as usize) % (i + 1);
                    ids.swap(i, j);
                }
            }
            if trial % 2 == 0 && len > 1 {
                let a = (rng.next() as usize) % len;
                let mut b = (rng.next() as usize) % len;
                if a == b {
                    b = (a + 1) % len;
                }
                ids[b] = ids[a];
            }
            let job = mk_job(&ids);
            assert_eq!(
                reject_duplicate_pages(&job).is_ok(),
                legacy_reject_duplicate_pages(&job).is_ok(),
                "randomized dup mismatch trial={trial}"
            );
        }
    }

    #[test]
    fn index_page_packet_slots_randomized_differential_parity() {
        // Frozen verbatim pre-change `.iter().position(...)` selection from `select_packet`
        // at commit 29073c14.
        fn legacy_select_page_slots(
            units: &[PackedUnit],
            first: u64,
            count: usize,
            rank: usize,
        ) -> Vec<Option<usize>> {
            let kind = Kind::Page as i32;
            let rank_u32 = rank as u32;
            (0..count)
                .map(|i| {
                    let index = first + i as u64;
                    units.iter().position(|u| {
                        u.kind == kind
                            && u.logical_index == index
                            && (u.stored_rank == rank_u32 || u.replicas.contains(&rank_u32))
                    })
                })
                .collect()
        }

        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
        }

        // Edge case: count == 0 and high `first` near u64::MAX without overflow.
        let near_max = u64::MAX - 2;
        let edge_units = vec![
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: near_max - 1,
                stored_rank: 0,
                ..Default::default()
            },
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: near_max,
                stored_rank: 0,
                ..Default::default()
            },
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: near_max,
                stored_rank: 0,
                ..Default::default()
            },
            PackedUnit {
                kind: Kind::Row as i32,
                logical_index: near_max + 1,
                stored_rank: 0,
                ..Default::default()
            },
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: near_max + 1,
                stored_rank: 3,
                replicas: vec![0, 2],
                ..Default::default()
            },
        ];
        assert!(index_page_packet_slots(&edge_units, near_max, 0, 0, |u| u).is_empty());
        assert_eq!(
            index_page_packet_slots(&edge_units, near_max, 2, 0, |u| u),
            legacy_select_page_slots(&edge_units, near_max, 2, 0)
        );
        // Duplicate at logical_index=near_max must resolve to index 1 (first match), not 2.
        assert_eq!(
            index_page_packet_slots(&edge_units, near_max, 2, 0, |u| u),
            vec![Some(1), Some(4)]
        );

        let mut rng = SplitMix64(0x1234_5678_9abc_def0);
        for trial in 0..500usize {
            let first = rng.next() % 50;
            let count = (rng.next() % 40) as usize;
            let n_units = (rng.next() % 120) as usize;
            let mut units = Vec::with_capacity(n_units);
            for _ in 0..n_units {
                let kind = if rng.next() % 6 == 0 {
                    Kind::Row as i32
                } else {
                    Kind::Page as i32
                };
                let logical_index = (rng.next() % 80) as u64;
                let stored_rank = (rng.next() % 5) as u32;
                let n_rep = (rng.next() % 3) as usize;
                let replicas = (0..n_rep).map(|_| (rng.next() % 5) as u32).collect();
                units.push(PackedUnit {
                    kind,
                    logical_index,
                    stored_rank,
                    replicas,
                    ..Default::default()
                });
            }
            for rank in 0..5usize {
                let got = index_page_packet_slots(&units, first, count, rank, |u| u);
                let want = legacy_select_page_slots(&units, first, count, rank);
                assert_eq!(
                    got, want,
                    "packet slot mismatch trial={trial} rank={rank} first={first} count={count}"
                );
            }
        }
    }

    #[test]
    fn partition_restore_pages_by_differential_parity_and_single_eval() {
        // Frozen verbatim pre-change oracle from commit 29073c14.
        fn legacy_partition_restore_pages_by(
            len: usize,
            route_at: impl Fn(usize) -> DecodeRoute,
            gpu_batch_cap: usize,
            cpu_batch_cap: usize,
        ) -> Vec<PageRun> {
            let gpu_cap = gpu_batch_cap.max(1);
            let cpu_cap = cpu_batch_cap.max(1);
            let mut runs = Vec::new();
            let mut i = 0;
            while i < len {
                let is_gpu = route_at(i) == DecodeRoute::GpuOnDevice;
                let cap = if is_gpu { gpu_cap } else { cpu_cap };
                let mut j = i;
                while j < len && (route_at(j) == DecodeRoute::GpuOnDevice) == is_gpu && j - i < cap
                {
                    j += 1;
                }
                let kind = if j - i > 1 {
                    if is_gpu {
                        PageRunKind::GpuBatch
                    } else {
                        PageRunKind::CpuBatch
                    }
                } else {
                    PageRunKind::Single
                };
                runs.push(PageRun {
                    kind,
                    start: i,
                    end: j,
                });
                i = j;
            }
            runs
        }

        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
        }

        let all_routes = [
            DecodeRoute::Literal,
            DecodeRoute::Cpu,
            DecodeRoute::GpuOnCpu,
            DecodeRoute::GpuOnDevice,
        ];
        let mut rng = SplitMix64(0xfeed_face_0bad_f00d);
        for trial in 0..500usize {
            let len = (rng.next() % 129) as usize;
            let gpu_cap = (rng.next() % 18) as usize;
            let cpu_cap = (rng.next() % 18) as usize;
            let routes: Vec<DecodeRoute> = (0..len)
                .map(|_| all_routes[(rng.next() as usize) % all_routes.len()])
                .collect();
            let eval_counts = std::cell::RefCell::new(vec![0usize; len]);
            let got = partition_restore_pages_by(
                len,
                |idx| {
                    eval_counts.borrow_mut()[idx] += 1;
                    routes[idx]
                },
                gpu_cap,
                cpu_cap,
            );
            let want = legacy_partition_restore_pages_by(len, |idx| routes[idx], gpu_cap, cpu_cap);
            assert_eq!(got, want, "partition mismatch trial={trial}");
            assert!(
                eval_counts.borrow().iter().all(|&c| c == 1),
                "expected exactly one route_at evaluation per page, got {:?}",
                eval_counts.borrow()
            );
        }
    }

    /// Host-specific, non-gating CPU microbenchmark for `reject_duplicate_pages`,
    /// window page-packet indexing, and `partition_restore_pages_by`.
    #[test]
    #[ignore = "host-specific non-gating CPU A/B benchmark; run with --release --ignored --nocapture --test-threads=1"]
    fn bench_codec_restore_prep_ab() {
        fn mk_job(page_ids: &[u32]) -> Job {
            Job {
                target_rank: None,
                id: flare_selene::JobId(1),
                window: 0,
                direction: Direction::In,
                pages: page_ids
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| (PageId(p), i))
                    .collect(),
                row: None,
                replication: Default::default(),
                codec: None,
            }
        }

        // 1. Duplicate page rejection: P=256 ascending, P=256 shuffled (dense span),
        //    P=512 shuffled (wide span > 65536).
        let asc_256: Vec<u32> = (100..356).collect();
        let mut shuf_256: Vec<u32> = (100..356).map(|x| x * 3).collect();
        shuf_256.reverse();
        let shuf_512_wide: Vec<u32> = (0..512u32).map(|i| ((i * 257 + 13) % 512) * 200).collect();

        let job_asc = mk_job(&asc_256);
        let job_shuf = mk_job(&shuf_256);
        let job_wide = mk_job(&shuf_512_wide);

        let t0 = Instant::now();
        let mut crc_dup = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..8000 {
            crc_dup = crc_dup.wrapping_mul(0x1000_0000_01b3)
                ^ u64::from(reject_duplicate_pages(&job_asc).is_ok());
            crc_dup = crc_dup.wrapping_mul(0x1000_0000_01b3)
                ^ u64::from(reject_duplicate_pages(&job_shuf).is_ok());
            crc_dup = crc_dup.wrapping_mul(0x1000_0000_01b3)
                ^ u64::from(reject_duplicate_pages(&job_wide).is_ok());
        }
        let dup_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("BENCH dup_pages_mix: {dup_ms:.3} ms (8000 iters, crc=0x{crc_dup:016x})");

        // 2. Window page packet resolution for P=256 and P=512 across R=4 ranks.
        let mk_units = |count: usize, ranks: u32, first: u64| -> Vec<PackedUnit> {
            let mut units = Vec::with_capacity(count * ranks as usize + ranks as usize);
            for r in 0..ranks {
                for i in 0..count {
                    units.push(PackedUnit {
                        kind: Kind::Page as i32,
                        logical_index: first + i as u64,
                        stored_rank: r,
                        replicas: if r == 0 && i % 4 == 0 {
                            vec![ranks]
                        } else {
                            Vec::new()
                        },
                        representation: Representation::Packet as i32,
                        original_length: 4096,
                        stored_length: 1024,
                        ..Default::default()
                    });
                }
            }
            for r in 0..ranks {
                units.push(PackedUnit {
                    kind: Kind::Row as i32,
                    logical_index: 0,
                    stored_rank: r,
                    representation: Representation::Packet as i32,
                    ..Default::default()
                });
            }
            units
        };
        let units_256 = mk_units(256, 4, 100);
        let units_512 = mk_units(512, 4, 100);

        let resolve_units = |units: &[PackedUnit], first: u64, count: usize, rank: usize| {
            index_page_packet_slots(units, first, count, rank, |u| u)
        };

        let t1 = Instant::now();
        let mut crc_pkt256 = 0xcbf2_9ce4_8422_2325u64;
        for iter in 0..1000usize {
            let rank = iter & 3;
            let slots = resolve_units(&units_256, 100, 256, rank);
            for s in slots {
                crc_pkt256 =
                    crc_pkt256.wrapping_mul(0x1000_0000_01b3) ^ s.map_or(u64::MAX, |v| v as u64);
            }
        }
        let pkt256_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "BENCH packet_index_p256_r4: {pkt256_ms:.3} ms (1000 iters, crc=0x{crc_pkt256:016x})"
        );

        let t2 = Instant::now();
        let mut crc_pkt512 = 0xcbf2_9ce4_8422_2325u64;
        for iter in 0..400usize {
            let rank = iter & 3;
            let slots = resolve_units(&units_512, 100, 512, rank);
            for s in slots {
                crc_pkt512 =
                    crc_pkt512.wrapping_mul(0x1000_0000_01b3) ^ s.map_or(u64::MAX, |v| v as u64);
            }
        }
        let pkt512_ms = t2.elapsed().as_secs_f64() * 1e3;
        println!(
            "BENCH packet_index_p512_r4: {pkt512_ms:.3} ms (400 iters, crc=0x{crc_pkt512:016x})"
        );

        // 3. partition_restore_pages_by on P=512 mixed routes.
        let routes: Vec<DecodeRoute> = (0..512)
            .map(|i| match i % 7 {
                0 => DecodeRoute::Literal,
                1 | 2 => DecodeRoute::Cpu,
                _ => DecodeRoute::GpuOnDevice,
            })
            .collect();
        let t3 = Instant::now();
        let mut crc_part = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..40_000 {
            let runs = partition_restore_pages_by(routes.len(), |i| routes[i], 16, 16);
            for r in runs {
                crc_part = crc_part.wrapping_mul(0x1000_0000_01b3)
                    ^ ((r.start as u64) << 16 | (r.end as u64) << 2 | r.kind as u64);
            }
        }
        let part_ms = t3.elapsed().as_secs_f64() * 1e3;
        println!(
            "BENCH partition_p512_mixed: {part_ms:.3} ms (40000 iters, crc=0x{crc_part:016x})"
        );
    }
}
