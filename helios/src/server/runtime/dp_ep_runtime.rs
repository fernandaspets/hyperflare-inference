/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native multi-rank DP-EP serving runtime over independent per-rank workers and a
//! lockstep collective wave coordinator.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use crate::{
    Error, ExecutionError, Result, Shutdown,
    cache::Fence,
    execution::{
        ExecutionManifest, FrameCompletion, GraphExecutor, GraphKind, RankPeers, Upload,
        dp_ep::{
            DecodeProposal, DpEpCatalog, DpEpCoordinator, DpEpGraphInfo, DpEpRankAction,
            DpEpRankProposal, DpEpWaveDecision, DpRouter, PrefillProposal,
        },
    },
    model::ModelConfig,
    scheduler::{PolicyConfig, ScheduledPlan, ScheduledStep, SchedulerStats},
};

use super::{
    ImagePreparation, Incoming, ModelRuntime, RuntimeIngress, Worker,
    check_async_transfers_health, collect_async_transfer_health, collect_engram_stats,
    configure_scheduler, observe_submission, validate_sampling_admissions,
};

/// Minimal rank execution seam allowing production [`GraphExecutor`] execution and
/// deterministic multi-thread CPU tests backed by a blocking cross-rank barrier.
pub(super) trait RankBackend {
    fn manifest(&self) -> &ExecutionManifest;
    fn next_fence(&self) -> Result<Fence>;
    fn outstanding(&self) -> usize;
    fn submit_step(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>>;
    fn poll(&mut self) -> Result<Option<FrameCompletion>>;
    fn park(&self) -> bool;
}

impl RankBackend for GraphExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        GraphExecutor::manifest(self)
    }

    fn next_fence(&self) -> Result<Fence> {
        GraphExecutor::next_fence(self)
    }

    fn outstanding(&self) -> usize {
        GraphExecutor::outstanding(self)
    }

    fn submit_step(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        GraphExecutor::submit_step(
            self,
            graph_index,
            uploads,
            requires_empty_queue,
            blocks_following,
        )
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        GraphExecutor::poll(self)
    }

    fn park(&self) -> bool {
        GraphExecutor::park(self)
    }
}

struct DpEpFleetMetricsState {
    ranks: Vec<(SchedulerStats, usize)>,
    total: SchedulerStats,
    total_pending: usize,
}

fn apply_scheduler_stats_delta(
    total: &mut SchedulerStats,
    old: SchedulerStats,
    new: SchedulerStats,
) {
    macro_rules! delta {
        ($($field:ident),+ $(,)?) => {
            let SchedulerStats { $($field: _),+ } = old;
            $(
                total.$field = total.$field.wrapping_sub(old.$field).wrapping_add(new.$field);
            )+
        };
    }
    delta!(
        cache_lookups,
        cache_hits,
        reused_tokens,
        snapshot_publications,
        snapshot_evictions,
        message_checkpoints,
        prompt_checkpoints,
        active_requests,
        free_slots,
        retiring_slots,
        free_pages,
        free_snapshots,
        snapshot_capacity,
        snapshot_backing_pages,
        cached_checkpoints,
        cached_pages,
        host_lookups,
        host_hits,
        host_reused_tokens,
        inbound_waiting,
        preemptions,
        checkpoint_anchor_captures,
        checkpoint_message_captures,
        checkpoint_endpoint_captures,
        checkpoint_skip_unknown_cost,
        checkpoint_skip_work_budget,
        checkpoint_skip_storage,
        checkpoint_extra_work_ns,
        checkpoint_anchor_guards,
    );
}

/// Aggregates per-rank scheduler gauges into the server's fleet-wide [`Metrics`].
pub(super) struct DpEpFleetMetrics {
    metrics: Arc<super::super::metrics::Metrics>,
    state: Mutex<DpEpFleetMetricsState>,
}

impl DpEpFleetMetrics {
    pub fn new(metrics: Arc<super::super::metrics::Metrics>, world_size: usize) -> Self {
        Self {
            metrics,
            state: Mutex::new(DpEpFleetMetricsState {
                ranks: vec![(SchedulerStats::default(), 0); world_size],
                total: SchedulerStats::default(),
                total_pending: 0,
            }),
        }
    }

    pub fn update(&self, rank: usize, stats: SchedulerStats, pending: usize) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&(old_stats, old_pending)) = state.ranks.get(rank) else {
            return;
        };
        if old_stats == stats && old_pending == pending {
            return;
        }
        state.ranks[rank] = (stats, pending);
        apply_scheduler_stats_delta(&mut state.total, old_stats, stats);
        state.total_pending = state
            .total_pending
            .wrapping_sub(old_pending)
            .wrapping_add(pending);
        // Keep `state` locked across gauge publication so concurrent rank updates cannot
        // interleave torn or reordered fleet-total writes (callers may still sample rank-local
        // `stats` in arbitrary order before acquiring the lock).
        self.metrics.scheduler(state.total);
        self.metrics
            .pending
            .store(state.total_pending as u64, Ordering::Relaxed);
    }

    pub fn clear_pending(&self, rank: usize) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_, pending)) = state.ranks.get_mut(rank) else {
            return;
        };
        let old_pending = std::mem::take(pending);
        if old_pending == 0 {
            return;
        }
        state.total_pending = state.total_pending.wrapping_sub(old_pending);
        self.metrics
            .pending
            .store(state.total_pending as u64, Ordering::Relaxed);
    }
}

/// Validates every rank manifest for multi-rank DP-EP serving, including cross-rank graph
/// catalog parity, tuning-graph schema and reference-order parity, and rejection of
/// unsupported features (host prefix offload, host-hashed Engram tables, persistent workers).
fn validate_dp_ep_rank_manifests(
    config: &ModelConfig,
    manifests: &[ExecutionManifest],
) -> Result<DpEpCatalog> {
    for (rank, manifest) in manifests.iter().enumerate() {
        crate::model::catalog::validate(config, manifest)
            .map_err(|err| Error::from(format!("DP-EP rank {rank} catalog validation failed: {err}")))?;
        if manifest.offload.is_some() {
            return Err(
                "host prefix offload is not yet supported with multi-rank DP-EP serving".into(),
            );
        }
        if !manifest.persistent_workers.is_empty() {
            return Err(
                "persistent workers are not supported with multi-rank DP-EP serving".into(),
            );
        }
        if manifest.engram.as_ref().is_some_and(|binding| {
            binding
                .shared
                .index
                .tables
                .iter()
                .any(|table| table.request.is_none())
        }) {
            return Err(
                "host-hashed Engram tables are not supported with multi-rank DP-EP serving".into(),
            );
        }
    }
    let catalog = DpEpCatalog::from_manifest(&manifests[0], config.parallelism)?;
    let rank0_tuning_refs = manifests[0].referenced_tuning_graphs();
    for (rank, manifest) in manifests.iter().enumerate().skip(1) {
        let peer_catalog = DpEpCatalog::from_manifest(manifest, config.parallelism)
            .map_err(|err| Error::from(format!("DP-EP rank {rank} catalog build failed: {err}")))?;
        if peer_catalog.graphs != catalog.graphs
            || !manifests[0]
                .graphs
                .iter()
                .zip(&manifest.graphs)
                .all(|(a, b)| a.name == b.name)
        {
            return Err(Error::from(format!(
                "DP-EP rank {rank} graph catalog differs from rank 0"
            )));
        }
        let tuning_schema_matches = manifests[0].tuning_graphs.len() == manifest.tuning_graphs.len()
            && manifests[0]
                .tuning_graphs
                .iter()
                .zip(&manifest.tuning_graphs)
                .all(|(a, b)| {
                    a.name == b.name && a.outputs == b.outputs && a.status_buffer == b.status_buffer
                });
        if !tuning_schema_matches || manifest.referenced_tuning_graphs() != rank0_tuning_refs {
            return Err(Error::from(format!(
                "DP-EP rank {rank} tuning graphs differ from rank 0"
            )));
        }
        if !manifests[0]
            .graphs
            .iter()
            .zip(&manifest.graphs)
            .all(|(a, b)| a.tuned_bindings == b.tuned_bindings)
        {
            return Err(Error::from(format!(
                "DP-EP rank {rank} tuning graph bindings differ from rank 0"
            )));
        }
    }
    Ok(catalog)
}

/// Launches `world_size` independent per-rank worker threads sharing one [`DpEpCoordinator`].
///
/// # Safety
/// Every rank manifest's prepared CUDA resources must remain exclusively owned and
/// retained until [`ModelRuntime::close`] confirms all rank streams have drained.
pub(super) unsafe fn start_dp_ep_runtime(
    rank0_manifest: ExecutionManifest,
    config: ModelConfig,
    queue_capacity: usize,
    event_capacity: usize,
    frontend: Arc<crate::frontend::Frontend>,
    peers: Option<RankPeers>,
    policy: PolicyConfig,
) -> std::result::Result<ModelRuntime, crate::server::StartFailure> {
    let world_size = config.parallelism.world_size();
    let engram_stats = collect_engram_stats(&rank0_manifest, peers.as_ref());
    let async_transfer_health = collect_async_transfer_health(&rank0_manifest, peers.as_ref());
    let peer_manifests = match peers {
        Some(RankPeers::Threads(manifests)) if 1 + manifests.len() == world_size => manifests,
        Some(RankPeers::Processes(_)) => {
            return Err("in-process DP-EP serving requires all ranks in one process".into());
        }
        _ => {
            return Err(Error::from(format!(
                "DP-EP core declares {world_size} ranks but received mismatched rank manifests"
            ))
            .into());
        }
    };
    let mut manifests = Vec::with_capacity(world_size);
    manifests.push(rank0_manifest);
    manifests.extend(peer_manifests);
    let catalog = validate_dp_ep_rank_manifests(&config, &manifests)?;
    let coordinator = Arc::new(DpEpCoordinator::new(catalog));
    let router = Arc::new(DpRouter::new(world_size, config.limits.max_active));

    let fleet_slots = config
        .limits
        .max_active
        .checked_mul(world_size)
        .ok_or("DP-EP fleet active slot capacity overflow")?;
    let fleet_pages = config
        .limits
        .pages
        .checked_mul(world_size as u32)
        .ok_or("DP-EP fleet KV page capacity overflow")?;
    let capacity = Arc::new(tokio::sync::Semaphore::new(queue_capacity + fleet_slots));
    let mut metrics = super::super::metrics::Metrics::new(
        fleet_pages,
        config.contract.cache.page_tokens,
        config.decode_weight_bytes,
        config.completion_token_capacity,
    );
    metrics.engram = engram_stats;
    metrics.async_transfer_health = async_transfer_health;
    let metrics = Arc::new(metrics);
    metrics.scheduler_trace.configure(&manifests[0].graphs);
    let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), world_size));

    let config = Arc::new(config);
    let stop = Arc::new(AtomicBool::new(false));
    let healthy = Arc::new(AtomicBool::new(false));
    let finished = Arc::new((Mutex::new(false), Condvar::new()));
    let finished_ranks = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let channel_cap = queue_capacity.saturating_add(config.limits.max_active);
    let (ready_tx, ready_rx) = mpsc::channel::<(usize, Result<()>)>();
    let mut senders = Vec::with_capacity(world_size);
    let mut rank_inputs = Vec::with_capacity(world_size);
    for manifest in manifests {
        let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(channel_cap);
        senders.push(tx);
        rank_inputs.push((manifest, rx, ready_tx.clone()));
    }
    drop(ready_tx);

    let threads = spawn_rank_threads(rank_inputs, &stop, &coordinator, |rank, (manifest, rx, ready_tx)| {
        let r_config = config.clone();
        let r_frontend = frontend.clone();
        let r_stop = stop.clone();
        let r_health = healthy.clone();
        let r_metrics = metrics.clone();
        let r_fleet = fleet_metrics.clone();
        let r_coord = coordinator.clone();
        let r_finished = finished.clone();
        let r_finished_ranks = finished_ranks.clone();

        thread::Builder::new()
            .name(format!("flare-dpep-r{rank}"))
            .spawn(move || {
                let shutdown = run_dp_ep_rank_thread(
                    rank,
                    manifest,
                    &r_config,
                    &r_frontend,
                    &r_stop,
                    &r_health,
                    &r_metrics,
                    &r_fleet,
                    &r_coord,
                    rx,
                    queue_capacity,
                    policy,
                    ready_tx,
                );
                r_health.store(false, Ordering::Release);
                if r_finished_ranks.fetch_add(1, Ordering::AcqRel) + 1 == world_size {
                    *r_finished.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    r_finished.1.notify_all();
                }
                shutdown
            })
    })?;

    let threads = collect_startup_readiness(world_size, ready_rx, &stop, &coordinator, threads)?;
    // `healthy` was published inside the final readiness `startup_barrier_with_release`
    // before any rank entered `run_dp_ep_rank`; do not overwrite a post-ready exit here.
    Ok(ModelRuntime {
        ingress: RuntimeIngress::DpEp {
            senders,
            router,
            coordinator,
        },
        stop,
        healthy,
        config,
        event_capacity,
        input_store: None,
        capacity,
        threads: Mutex::new(threads),
        shutdown: Mutex::new(None),
        finished,
        metrics,
    })
}

fn abort_and_join_startup(
    stop: &AtomicBool,
    coordinator: &DpEpCoordinator,
    threads: Vec<JoinHandle<Shutdown>>,
    error: Error,
) -> crate::server::StartFailure {
    stop.store(true, Ordering::Release);
    coordinator.abort(error.clone());
    let mut all_drained = true;
    let mut first_err = Some(error);
    for handle in threads {
        let s = handle.join().unwrap_or_else(|_| Shutdown {
            drained: false,
            error: Some(Error::execution(
                ExecutionError::Worker,
                "DP-EP rank thread panicked before readiness",
            )),
        });
        all_drained &= s.drained;
        if first_err.is_none() {
            first_err = s.error;
        }
    }
    crate::server::StartFailure {
        message: first_err.unwrap_or_else(|| "DP-EP startup failed".into()),
        drained: all_drained,
    }
}

fn spawn_rank_threads<T, F>(
    items: Vec<T>,
    stop: &AtomicBool,
    coordinator: &DpEpCoordinator,
    mut spawn_one: F,
) -> std::result::Result<Vec<JoinHandle<Shutdown>>, crate::server::StartFailure>
where
    F: FnMut(usize, T) -> std::io::Result<JoinHandle<Shutdown>>,
{
    let mut threads = Vec::with_capacity(items.len());
    for (rank, item) in items.into_iter().enumerate() {
        match spawn_one(rank, item) {
            Ok(handle) => threads.push(handle),
            Err(error) => {
                let err = Error::Execution(ExecutionError::Worker(crate::Failure::caused_by(
                    format!("cannot start DP-EP rank {rank} thread: {error}"),
                    error,
                )));
                return Err(abort_and_join_startup(stop, coordinator, threads, err));
            }
        }
    }
    Ok(threads)
}

/// Minimal startup seam allowing production [`GraphExecutor`] tuning/startup execution and
/// deterministic multi-thread CPU tests of peer-abort abandonment during startup tuning.
pub(super) trait StartupBackend {
    fn referenced_tuning_graphs(&self) -> Vec<usize>;
    fn run_tuning_graph(&mut self, index: usize) -> Result<()>;
    fn finish_startup(&mut self) -> Result<()>;
    fn outstanding(&self) -> usize;
    fn close(&mut self) -> Shutdown;
    fn abandon(&mut self, error: Error) -> Shutdown;
}

impl StartupBackend for GraphExecutor {
    fn referenced_tuning_graphs(&self) -> Vec<usize> {
        self.manifest().referenced_tuning_graphs()
    }

    fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
        GraphExecutor::run_tuning_graph(self, index)
    }

    fn finish_startup(&mut self) -> Result<()> {
        GraphExecutor::finish_startup(self)
    }

    fn outstanding(&self) -> usize {
        GraphExecutor::outstanding(self)
    }

    fn close(&mut self) -> Shutdown {
        GraphExecutor::close(self)
    }

    fn abandon(&mut self, error: Error) -> Shutdown {
        GraphExecutor::abandon(self, error)
    }
}

/// Runs synchronized startup tuning graphs and startup finalization across DP-EP ranks.
/// Once any tuning graph barrier has released, peer or local failure abandons rather than
/// closing so potentially stranded collective GPU work retains its prepared allocations.
fn run_dp_ep_startup_tuning<S: StartupBackend>(
    rank: usize,
    executor: &mut S,
    coordinator: &DpEpCoordinator,
) -> std::result::Result<(), Shutdown> {
    let tuning_order = executor.referenced_tuning_graphs();
    let has_tuning = !tuning_order.is_empty();
    let abandon_on_tuning_abort = |executor: &mut S, err: Error| -> Shutdown {
        // Once the first tuning barrier has released (`startup_generation > 0`), at least
        // one peer may have entered a collective tuning graph, so every rank must abandon.
        let mut s = if (has_tuning && coordinator.startup_generation() > 0)
            || executor.outstanding() > 0
        {
            executor.abandon(err.clone())
        } else {
            executor.close()
        };
        s.error.get_or_insert(err);
        s
    };
    for graph_idx in tuning_order {
        if let Err(err) = coordinator.startup_barrier(rank) {
            return Err(abandon_on_tuning_abort(executor, err));
        }
        if let Err(err) = executor.run_tuning_graph(graph_idx) {
            coordinator.abort(err.clone());
            let mut s = executor.abandon(err.clone());
            s.error.get_or_insert(err);
            return Err(s);
        }
    }
    if let Err(err) = coordinator.startup_barrier(rank) {
        return Err(abandon_on_tuning_abort(executor, err));
    }
    if let Err(err) = executor.finish_startup() {
        coordinator.abort(err.clone());
        let mut s = if executor.outstanding() > 0 {
            executor.abandon(err.clone())
        } else {
            executor.close()
        };
        s.error.get_or_insert(err);
        return Err(s);
    }
    Ok(())
}

fn collect_startup_readiness(
    world_size: usize,
    ready_rx: mpsc::Receiver<(usize, Result<()>)>,
    stop: &AtomicBool,
    coordinator: &DpEpCoordinator,
    threads: Vec<JoinHandle<Shutdown>>,
) -> std::result::Result<Vec<JoinHandle<Shutdown>>, crate::server::StartFailure> {
    for _ in 0..world_size {
        match ready_rx.recv() {
            Ok((_, Ok(()))) => {}
            Ok((_, Err(error))) => {
                return Err(abort_and_join_startup(stop, coordinator, threads, error));
            }
            Err(_) => {
                let error = Error::execution(
                    ExecutionError::Worker,
                    "DP-EP rank exited before readiness",
                );
                return Err(abort_and_join_startup(stop, coordinator, threads, error));
            }
        }
    }
    Ok(threads)
}

/// Runs one DP-EP rank's full startup sequence (`create_backend`, synchronized startup
/// tuning, worker construction, and final readiness barrier) inside `catch_unwind`.
///
/// Any error or panic prior to passing the final readiness barrier aborts `coordinator`,
/// sends `(rank, Err(..))` on `ready_tx` so `collect_startup_readiness` unwinds immediately,
/// and properly abandons or closes `executor` based on whether collective tuning or device
/// work may remain stranded.
fn run_dp_ep_startup_phase<S, W, FCreate, FSetup>(
    rank: usize,
    coordinator: &DpEpCoordinator,
    healthy: &AtomicBool,
    ready_tx: &mpsc::Sender<(usize, Result<()>)>,
    create_backend: FCreate,
    setup_worker: FSetup,
) -> std::result::Result<(S, W), Shutdown>
where
    S: StartupBackend,
    FCreate: FnOnce() -> Result<S>,
    FSetup: FnOnce(&S) -> Result<W>,
{
    let mut executor: Option<S> = None;
    let mut has_tuning = false;
    let mut tuning_finished = false;
    let mut tuning_shutdown: Option<Shutdown> = None;

    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<W> {
        let exec = create_backend()?;
        has_tuning = !exec.referenced_tuning_graphs().is_empty();
        executor = Some(exec);
        if let Err(shutdown) =
            run_dp_ep_startup_tuning(rank, executor.as_mut().unwrap(), coordinator)
        {
            let err = shutdown
                .error
                .clone()
                .unwrap_or_else(|| "DP-EP startup tuning failed".into());
            tuning_shutdown = Some(shutdown);
            return Err(err);
        }
        tuning_finished = true;
        let worker = setup_worker(executor.as_ref().unwrap())?;
        coordinator.startup_barrier_with_release(rank, || {
            healthy.store(true, Ordering::Release);
        })?;
        Ok(worker)
    }));

    match outcome {
        Ok(Ok(worker)) => {
            let _ = ready_tx.send((rank, Ok(())));
            Ok((
                executor.expect("startup backend initialized before readiness"),
                worker,
            ))
        }
        Ok(Err(err)) => {
            coordinator.abort(err.clone());
            let _ = ready_tx.send((rank, Err(err.clone())));
            if let Some(mut shutdown) = tuning_shutdown {
                shutdown.error.get_or_insert(err);
                return Err(shutdown);
            }
            if let Some(mut exec) = executor.take() {
                let mut s = if exec.outstanding() > 0 {
                    exec.abandon(err.clone())
                } else {
                    exec.close()
                };
                s.error.get_or_insert(err);
                return Err(s);
            }
            Err(Shutdown {
                drained: true,
                error: Some(err),
            })
        }
        Err(_) => {
            let err = Error::execution(
                ExecutionError::Worker,
                format!("DP-EP rank {rank} panicked during startup"),
            );
            coordinator.abort(err.clone());
            let _ = ready_tx.send((rank, Err(err.clone())));
            if let Some(mut shutdown) = tuning_shutdown {
                shutdown.error.get_or_insert(err);
                return Err(shutdown);
            }
            if let Some(mut exec) = executor.take() {
                let may_have_stranded_tuning =
                    !tuning_finished && has_tuning && coordinator.startup_generation() > 0;
                let mut s = if may_have_stranded_tuning || exec.outstanding() > 0 {
                    exec.abandon(err.clone())
                } else {
                    exec.close()
                };
                s.error.get_or_insert(err);
                return Err(s);
            }
            Err(Shutdown {
                drained: true,
                error: Some(err),
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_dp_ep_rank_thread(
    rank: usize,
    manifest: ExecutionManifest,
    config: &ModelConfig,
    frontend: &crate::frontend::Frontend,
    stop: &AtomicBool,
    healthy: &AtomicBool,
    metrics: &super::super::metrics::Metrics,
    fleet_metrics: &DpEpFleetMetrics,
    coordinator: &DpEpCoordinator,
    receiver: mpsc::Receiver<Vec<Incoming>>,
    queue_capacity: usize,
    policy: PolicyConfig,
    ready_tx: mpsc::Sender<(usize, Result<()>)>,
) -> Shutdown {
    let (mut executor, mut worker) = match run_dp_ep_startup_phase(
        rank,
        coordinator,
        healthy,
        &ready_tx,
        // SAFETY: Caller retains every rank's prepared resources until ModelRuntime::close
        // confirms all rank streams have drained; this rank thread exclusively owns `executor`.
        || unsafe { GraphExecutor::new_unstarted(manifest) },
        |executor| {
            let scheduler = configure_scheduler(config, executor.manifest(), policy)?;
            let inputs = crate::model::Inputs::new(config, executor.manifest())?;
            let mut worker = Worker::new(
                config,
                frontend,
                stop,
                metrics,
                scheduler,
                receiver,
                queue_capacity,
            );
            worker.inputs = Some(inputs);
            if worker.config.contract.vision.enabled() {
                worker.image_preparation = Some(ImagePreparation::new(None));
            }
            worker.check_async_transfers()?;
            fleet_metrics.update(rank, worker.scheduler.stats(), worker.pending.len());
            Ok(worker)
        },
    ) {
        Ok(ready) => ready,
        Err(shutdown) => return shutdown,
    };

    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_dp_ep_rank(rank, &mut worker, &mut executor, coordinator, fleet_metrics)
    }));
    let error = match run {
        Ok(Ok(())) => None,
        Ok(Err(err)) => {
            coordinator.abort(err.clone());
            Some(err)
        }
        Err(_) => {
            let err = Error::execution(
                ExecutionError::Worker,
                format!("DP-EP rank {rank} worker panicked"),
            );
            coordinator.abort(err.clone());
            Some(err)
        }
    };
    finalize_dp_ep_rank_shutdown(rank, &mut worker, &mut executor, coordinator, fleet_metrics, error)
}

fn finalize_dp_ep_rank_shutdown<S: StartupBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    executor: &mut S,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
    error: Option<Error>,
) -> Shutdown {
    let final_error = error.clone().unwrap_or_else(|| {
        Error::execution(ExecutionError::Closed, "DP-EP model runtime stopped")
    });
    worker.fail_all(&final_error);
    fleet_metrics.clear_pending(rank);
    let mut shutdown = if let Some(aborted) = coordinator.is_aborted() {
        if executor.outstanding() > 0 {
            executor.abandon(aborted)
        } else {
            let mut s = executor.close();
            s.error.get_or_insert(aborted);
            s
        }
    } else {
        executor.close()
    };
    if shutdown.drained {
        let _ = worker.scheduler.release_after_shutdown(&shutdown);
        fleet_metrics.update(rank, worker.scheduler.stats(), 0);
    }
    if shutdown.error.is_none() {
        shutdown.error = error;
    }
    shutdown
}

/// Executes one DP-EP rank's serving loop over any [`RankBackend`].
pub(super) fn run_dp_ep_rank<B: RankBackend>(
    rank: usize,
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
) -> Result<()> {
    let mut prefill_wait_waves = 0usize;
    let mut decode_wait_waves = 0usize;
    loop {
        if !worker.stop.load(Ordering::Acquire) {
            worker.check_async_transfers()?;
        }
        let mut progress = false;
        match worker.admit()? {
            std::ops::ControlFlow::Continue(admitted) => progress |= admitted,
            std::ops::ControlFlow::Break(()) => {
                worker.stop.store(true, Ordering::Release);
                coordinator.wake_all();
            }
        }
        // Flush slots retired during admission (such as local cancellation into `Finishing`)
        // and immediately re-admit queued work before proposing a wave or entering `wait_idle`.
        if progress && worker.publish()? {
            match worker.admit()? {
                std::ops::ControlFlow::Continue(admitted) => progress |= admitted,
                std::ops::ControlFlow::Break(()) => {
                    worker.stop.store(true, Ordering::Release);
                    coordinator.wake_all();
                }
            }
        }
        // Drain rank-local work (`Snapshot`, `Init`, `Restore`, `Vision`, `Resume`) without
        // blocking peer ranks. Yield after one local step whenever a peer is already waiting
        // at the collective wave barrier so local bursts cannot starve collective waves.
        let mut local_steps = 0usize;
        while let Some(local_plan) = worker.scheduler.plan_rank_local() {
            let graph = crate::model::catalog::select_shape_with_drafts(
                worker.config,
                backend.manifest(),
                local_plan.kind,
                local_plan.batch_capacity,
                local_plan.token_capacity,
                local_plan.prefill_capacity(),
                local_plan.packed_token_capacity,
                local_plan.draft_tokens,
                crate::execution::SamplingMode::General,
            )?;
            execute_active_single_phase(worker, backend, coordinator, graph, &local_plan)?;
            let _ = worker.publish()?;
            fleet_metrics.update(rank, worker.scheduler.stats(), worker.pending.len());
            local_steps += 1;
            if coordinator.any_waiting_at_wave() && local_steps >= 1 {
                break;
            }
            if worker.stop.load(Ordering::Acquire) {
                break;
            }
            match worker.admit()? {
                std::ops::ControlFlow::Continue(admitted) => progress |= admitted,
                std::ops::ControlFlow::Break(()) => {
                    worker.stop.store(true, Ordering::Release);
                    coordinator.wake_all();
                    break;
                }
            }
        }

        let summary = worker.scheduler.dp_ep_ready_summary();
        if summary.ready_scored_prefill_lanes > 0 {
            return Err(Error::admission(
                crate::AdmissionError::Feature,
                "prompt logprobs are not supported with data-parallel expert-parallel serving",
            ));
        }
        let (proposal, cached_prefill_plan) = build_rank_proposal(
            worker,
            coordinator.catalog(),
            summary,
            prefill_wait_waves,
            decode_wait_waves,
        );
        let offered_prefill = proposal.prefill.is_some();
        let offered_decode = proposal.decode.is_some();
        if local_steps > 0 && (offered_prefill || offered_decode) {
            coordinator.wake_all();
        }

        let (wake_epoch, decision) = coordinator.agree_wave(rank, proposal, worker.stop)?;
        let (did_prefill, did_decode) = match decision {
            DpEpWaveDecision::Stop => return Ok(()),
            DpEpWaveDecision::Idle => {
                worker.scheduler.assert_idle()?;
                if worker.scheduler.plan_rank_local().is_none() {
                    coordinator.wait_idle(wake_epoch, worker.stop, Duration::from_millis(2))?;
                }
                (false, false)
            }
            DpEpWaveDecision::Hetero { actions, .. } => {
                let action = actions[rank];
                execute_hetero_action(worker, backend, coordinator, action, cached_prefill_plan)?
            }
            DpEpWaveDecision::Homogeneous { graph_index } => execute_homogeneous_wave(
                worker,
                backend,
                coordinator,
                graph_index,
                cached_prefill_plan,
            )?,
        };

        if offered_prefill && !did_prefill {
            prefill_wait_waves = prefill_wait_waves.saturating_add(1);
        } else {
            prefill_wait_waves = 0;
        }
        if offered_decode && !did_decode {
            decode_wait_waves = decode_wait_waves.saturating_add(1);
        } else {
            decode_wait_waves = 0;
        }

        let published = worker.publish()?;
        if progress || did_prefill || did_decode || published {
            fleet_metrics.update(rank, worker.scheduler.stats(), worker.pending.len());
        }
    }
}

fn build_rank_proposal(
    worker: &Worker<'_>,
    catalog: &DpEpCatalog,
    summary: crate::scheduler::DpEpReadySummary,
    prefill_wait_waves: usize,
    decode_wait_waves: usize,
) -> (DpEpRankProposal, Option<(usize, ScheduledPlan)>) {
    let mut proposal = DpEpRankProposal {
        prefill_wait_waves,
        decode_wait_waves,
        ..Default::default()
    };

    if summary.ready_decode_lanes > 0 {
        if !worker.config.speculative_widths.is_empty() {
            let want_width = summary.max_decode_width.max(1);
            let fixed_width = worker.config.speculative_fixed_width;
            if let Some(graph_index) =
                best_speculative_graph(catalog, summary.ready_decode_lanes, want_width, fixed_width)
            {
                proposal.decode = Some(DecodeProposal {
                    graph_index,
                    lanes: summary.ready_decode_lanes,
                });
            }
            if let Some(w1) = catalog.smallest_width_one_for(summary.ready_decode_lanes)
                && speculative_graph_allowed_for_fixed(catalog, catalog.graph(w1), fixed_width)
            {
                proposal.width_one_decode = Some(DecodeProposal {
                    graph_index: w1,
                    lanes: summary.ready_decode_lanes,
                });
            }
        } else if let Some(graph_index) = catalog
            .decode_indices
            .iter()
            .map(|&idx| &catalog.graphs[idx])
            .filter(|g| g.batch_capacity >= summary.ready_decode_lanes)
            .min_by_key(|g| (g.batch_capacity, g.index))
            .or_else(|| {
                catalog
                    .decode_indices
                    .iter()
                    .map(|&idx| &catalog.graphs[idx])
                    .max_by_key(|g| g.batch_capacity)
            })
            .map(|g| g.index)
        {
            proposal.decode = Some(DecodeProposal {
                graph_index,
                lanes: summary.ready_decode_lanes,
            });
        }
    }

    let mut cached_prefill_plan = None;
    if summary.ready_prefill_lanes > 0
        && let Some((prefill, plan)) = select_best_prefill_proposal(worker, catalog, summary)
    {
        cached_prefill_plan = Some((prefill.graph_index, plan));
        proposal.prefill = Some(prefill);
    }

    (proposal, cached_prefill_plan)
}

/// Mirrors `RequestScheduler::speculative_graphs`: when `fixed_width` is pinned and a
/// batch capacity includes that width, suppress alternate widths for that batch.
fn speculative_graph_allowed_for_fixed(
    catalog: &DpEpCatalog,
    graph: &DpEpGraphInfo,
    fixed_width: Option<usize>,
) -> bool {
    match fixed_width {
        Some(fixed) => {
            graph.token_capacity == fixed
                || !catalog.speculative_indices.iter().any(|&idx| {
                    let other = &catalog.graphs[idx];
                    other.batch_capacity == graph.batch_capacity && other.token_capacity == fixed
                })
        }
        None => true,
    }
}

fn best_speculative_graph(
    catalog: &DpEpCatalog,
    lanes: usize,
    want_width: usize,
    fixed_width: Option<usize>,
) -> Option<usize> {
    if fixed_width.is_none()
        && want_width <= 1
        && let Some(w1) = catalog.smallest_width_one_for(lanes)
    {
        return Some(w1);
    }
    let specs = || {
        catalog
            .speculative_indices
            .iter()
            .map(|&idx| &catalog.graphs[idx])
            .filter(|g| speculative_graph_allowed_for_fixed(catalog, g, fixed_width))
    };
    specs()
        .filter(|g| g.token_capacity >= want_width && g.batch_capacity >= lanes)
        .min_by_key(|g| (g.batch_capacity, g.token_capacity, g.packed_token_capacity, g.index))
        .or_else(|| {
            specs()
                .filter(|g| g.batch_capacity >= lanes)
                .max_by_key(|g| (g.token_capacity, std::cmp::Reverse(g.batch_capacity)))
        })
        .or_else(|| specs().max_by_key(|g| (g.batch_capacity, g.token_capacity)))
        .map(|g| g.index)
}

fn select_best_prefill_proposal(
    worker: &Worker<'_>,
    catalog: &DpEpCatalog,
    summary: crate::scheduler::DpEpReadySummary,
) -> Option<(PrefillProposal, ScheduledPlan)> {
    // 1. Prefer multi-lane packed prefill when >= 2 non-scored prefill lanes fit a
    //    declared packed prefill graph.
    if summary.ready_prefill_lanes >= 2 {
        let mut best_packed: Option<(PrefillProposal, ScheduledPlan)> = None;
        for kind in [GraphKind::TerminalPrefill, GraphKind::Prefill] {
            let indices = catalog.packed_prefill_indices_for(kind);
            if indices.is_empty() {
                continue;
            }
            let (ready_lanes, ready_tokens) =
                if kind == GraphKind::TerminalPrefill || catalog.has_standalone_packed_prefill {
                    (
                        summary.ready_terminal_prefill_lanes + summary.ready_encoder_prefill_lanes,
                        summary.ready_terminal_prefill_tokens
                            + summary.ready_encoder_prefill_tokens,
                    )
                } else {
                    (
                        summary.ready_encoder_prefill_lanes,
                        summary.ready_encoder_prefill_tokens,
                    )
                };
            if ready_lanes < 2 {
                continue;
            }
            let candidates = || indices.iter().map(|&idx| &catalog.graphs[idx]);
            let chosen = candidates()
                .filter(|g| {
                    g.batch_capacity >= ready_lanes && g.packed_token_capacity >= ready_tokens
                })
                .min_by_key(|g| (g.packed_token_capacity, g.batch_capacity, g.index))
                .or_else(|| {
                    candidates()
                        .filter(|g| {
                            g.packed_token_capacity
                                >= ready_tokens.min(worker.config.limits.prefill_chunk_size)
                        })
                        .max_by_key(|g| (g.batch_capacity, g.packed_token_capacity))
                })
                .or_else(|| candidates().max_by_key(|g| (g.packed_token_capacity, g.batch_capacity)));
            if let Some(info) = chosen
                && let Some(plan) = worker.scheduler.plan_packed_prefill(
                    info.kind,
                    info.batch_capacity,
                    info.token_capacity,
                    info.packed_token_capacity,
                )
                && plan.lanes.len() >= 2
            {
                let work_tokens: usize = plan.lanes.iter().map(|l| l.tokens).sum();
                let cand = PrefillProposal {
                    graph_index: info.index,
                    lanes: plan.lanes.len(),
                    work_tokens,
                    packed: true,
                };
                if best_packed
                    .as_ref()
                    .is_none_or(|(b, _)| (cand.work_tokens, cand.lanes) > (b.work_tokens, b.lanes))
                {
                    best_packed = Some((cand, plan));
                }
            }
        }
        if best_packed.is_some() {
            return best_packed;
        }
    }

    // 2. Single-lane prefill: check TerminalPrefill and Prefill using pre-sorted
    //    catalog indices. ScoredPrefill is rejected at DP-EP admission because
    //    zero-live idle peers do not stage prompt_target_tokens.
    let kinds: &[GraphKind] =
        if summary.ready_terminal_prefill_lanes > 0 && summary.ready_encoder_prefill_lanes == 0 {
            &[GraphKind::TerminalPrefill, GraphKind::Prefill]
        } else if summary.ready_encoder_prefill_lanes > 0
            && summary.ready_terminal_prefill_lanes == 0
        {
            &[GraphKind::Prefill, GraphKind::TerminalPrefill]
        } else {
            &[GraphKind::TerminalPrefill, GraphKind::Prefill]
        };

    let target_tokens = summary.max_single_prefill_tokens;
    for &kind in kinds {
        let indices = catalog.single_prefill_indices_for(kind);
        if indices.is_empty() {
            continue;
        }
        // Probe the first sorted bucket covering `target_tokens` (or the first largest bucket
        // when `target_tokens` exceeds the catalog max) so the common case plans once instead
        // of allocating a `ScheduledPlan` and checkpoints for every smaller/larger bucket.
        let raw_pos = indices.partition_point(|&idx| catalog.graphs[idx].token_capacity < target_tokens);
        let probe_pos = if raw_pos < indices.len() {
            raw_pos
        } else {
            let max_cap = catalog.graphs[*indices.last().unwrap()].token_capacity;
            indices.partition_point(|&idx| catalog.graphs[idx].token_capacity < max_cap)
        };
        let probe_info = &catalog.graphs[indices[probe_pos]];
        let mut best: Option<(usize, usize, usize, ScheduledPlan)> = None;
        if let Some(plan) = worker
            .scheduler
            .plan_single_prefill(kind, probe_info.token_capacity)
        {
            let work = plan.lanes[0].tokens;
            if work >= target_tokens.min(probe_info.token_capacity) {
                return Some((
                    PrefillProposal {
                        graph_index: probe_info.index,
                        lanes: 1,
                        work_tokens: work,
                        packed: false,
                    },
                    plan,
                ));
            }
            best = Some((probe_pos, probe_info.index, work, plan));
        }
        for (pos, &idx) in indices.iter().enumerate() {
            if pos == probe_pos {
                continue;
            }
            let info = &catalog.graphs[idx];
            if let Some(plan) = worker.scheduler.plan_single_prefill(kind, info.token_capacity) {
                let work = plan.lanes[0].tokens;
                if best.as_ref().is_none_or(|&(best_pos, _, best_work, _)| {
                    work > best_work || (work == best_work && pos < best_pos)
                }) {
                    best = Some((pos, info.index, work, plan));
                }
                if work >= target_tokens {
                    break;
                }
            }
        }
        if let Some((_, graph_index, work_tokens, plan)) = best {
            return Some((
                PrefillProposal {
                    graph_index,
                    lanes: 1,
                    work_tokens,
                    packed: false,
                },
                plan,
            ));
        }
    }
    None
}

fn execute_hetero_action<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    action: DpEpRankAction,
    cached_prefill_plan: Option<(usize, ScheduledPlan)>,
) -> Result<(bool, bool)> {
    let catalog = coordinator.catalog();
    match action {
        DpEpRankAction::Prefill {
            graph_index,
            packed,
        } => {
            let plan = match cached_prefill_plan {
                Some((cached_idx, plan)) if cached_idx == graph_index => Some(plan),
                _ => {
                    let info = catalog.graph(graph_index);
                    if packed {
                        worker.scheduler.plan_packed_prefill(
                            info.kind,
                            info.batch_capacity,
                            info.token_capacity,
                            info.packed_token_capacity,
                        )
                    } else {
                        worker
                            .scheduler
                            .plan_single_prefill(info.kind, info.token_capacity)
                    }
                }
            };
            if let Some(plan) = plan {
                execute_active_single_phase(worker, backend, coordinator, graph_index, &plan)?;
                Ok((true, false))
            } else {
                execute_zero_live(worker, backend, coordinator, graph_index)?;
                Ok((false, false))
            }
        }
        DpEpRankAction::SpecWidthOne { graph_index } => {
            let info = catalog.graph(graph_index);
            if let Some(plan) = worker.scheduler.plan_speculative_shape(
                info.batch_capacity,
                1,
                info.draft_tokens,
                info.packed_token_capacity,
            ) {
                execute_active_single_phase(worker, backend, coordinator, graph_index, &plan)?;
                Ok((false, true))
            } else {
                execute_zero_live(worker, backend, coordinator, graph_index)?;
                Ok((false, false))
            }
        }
        DpEpRankAction::ZeroLive { graph_index } => {
            execute_zero_live(worker, backend, coordinator, graph_index)?;
            Ok((false, false))
        }
    }
}

fn execute_homogeneous_wave<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    cached_prefill_plan: Option<(usize, ScheduledPlan)>,
) -> Result<(bool, bool)> {
    let info = coordinator.catalog().graph(graph_index);
    let plan = match cached_prefill_plan {
        Some((cached_idx, plan)) if cached_idx == graph_index => Some(plan),
        _ if info.packed_prefill => worker.scheduler.plan_packed_prefill(
            info.kind,
            info.batch_capacity,
            info.token_capacity,
            info.packed_token_capacity,
        ),
        _ if info.kind.is_prefill() => worker
            .scheduler
            .plan_single_prefill(info.kind, info.token_capacity),
        _ if info.kind == GraphKind::Speculative => worker.scheduler.plan_speculative_shape(
            info.batch_capacity,
            info.token_capacity,
            info.draft_tokens,
            info.packed_token_capacity,
        ),
        _ if info.kind == GraphKind::Decode => {
            worker.scheduler.plan_decode_shape(info.batch_capacity)
        }
        _ => None,
    };
    if let Some(plan) = plan {
        let is_prefill = info.kind.is_prefill();
        execute_active_single_phase(worker, backend, coordinator, graph_index, &plan)?;
        Ok((is_prefill, !is_prefill))
    } else {
        execute_zero_live(worker, backend, coordinator, graph_index)?;
        Ok((false, false))
    }
}

fn execute_active_single_phase<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    plan: &ScheduledPlan,
) -> Result<()> {
    worker
        .scheduler
        .advance_to(super::super::observation::monotonic_ns())?;
    validate_sampling_admissions(plan, &worker.admissions)?;
    let fence = backend.next_fence()?;
    worker.scheduler.commit(plan, fence)?;
    {
        let inputs = worker
            .inputs
            .as_mut()
            .expect("worker inputs initialized before submission");
        if plan.kind == GraphKind::Vision {
            let request = worker.active[plan.lanes[0].request.slot as usize]
                .as_mut()
                .ok_or("missing active vision request")?;
            inputs.pack_vision(
                plan,
                worker.config,
                request.request,
                worker
                    .scheduler
                    .request(request.request)?
                    .image_slot
                    .ok_or("vision request lacks an image feature slot")?,
                request
                    .prepared_image
                    .as_ref()
                    .ok_or("missing selected vision inputs")?,
                0,
                usize::try_from(
                    worker.scheduler.request(request.request)?.feature_index(
                        i32::try_from(
                            request.selected_images[request.next_image]
                                .feature_range
                                .start,
                        )
                        .map_err(|_| "conditioned feature index exceeds integer range")?,
                    )?,
                )
                .map_err(|_| "conditioned feature destination is negative")?,
            )?;
            request.prepared_image = None;
            request.next_image += 1;
            worker.preparing_image = None;
            worker
                .scheduler
                .conditioned_inputs_ready(request.request, false)?;
        } else {
            crate::model::pack_inputs_for_graph(
                inputs,
                worker.config,
                &worker.scheduler,
                plan,
                &worker.admissions,
                graph_index,
            )?;
        }
    }
    let requires_empty_queue = worker.scheduler.plan_requires_empty_queue(plan);
    let blocks_following = worker.scheduler.submitted_step(fence)?.requires_feedback;
    submit_staged_backend(
        worker,
        backend,
        coordinator,
        graph_index,
        Some(plan),
        fence,
        requires_empty_queue,
        blocks_following,
        true,
    )?;
    observe_submission(worker.metrics, &worker.scheduler, plan, backend.outstanding())?;
    worker.metrics.scheduler_trace.submitted(
        super::super::observation::monotonic_ns(),
        graph_index,
        plan,
        blocks_following,
    );
    let completion = poll_until_fence(backend, fence, coordinator, worker.metrics)?;
    let kind = backend.manifest().graphs[completion.graph_index].kind;
    worker.complete(kind, completion)
}

fn execute_zero_live<B: RankBackend>(
    worker: &mut Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
) -> Result<()> {
    let fence = backend.next_fence()?;
    {
        let inputs = worker
            .inputs
            .as_mut()
            .expect("worker inputs initialized before zero-live submission");
        inputs.pack_zero_live(graph_index, worker.config)?;
    }
    submit_staged_backend(
        worker,
        backend,
        coordinator,
        graph_index,
        None,
        fence,
        true,
        true,
        false,
    )?;
    let completion = poll_until_fence(backend, fence, coordinator, worker.metrics)?;
    worker.check_async_transfers()?;
    for record in completion.records.iter() {
        if record.status == 3 {
            return Err(ExecutionError::Device {
                code: record.error_code,
            }
            .into());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn submit_staged_backend<B: RankBackend>(
    worker: &Worker<'_>,
    backend: &mut B,
    coordinator: &DpEpCoordinator,
    graph_index: usize,
    step: Option<&ScheduledStep>,
    fence: Fence,
    requires_empty_queue: bool,
    blocks_following: bool,
    include_logprobs: bool,
) -> Result<()> {
    let mut flags = [0u8; crate::execution::REQUEST_LANES * size_of::<i32>()];
    let mut counts = [0u8; crate::execution::REQUEST_LANES * size_of::<i32>()];
    let mut selections = Vec::new();
    if include_logprobs
        && let Some(step) = step
    {
        for lane in &step.lanes {
            let slot = lane.request.slot as usize;
            if let Some(active) = &worker.active[slot] {
                let start = slot * size_of::<i32>();
                let end = start + size_of::<i32>();
                if active.incoming.prompt.logprobs {
                    flags[start..end].copy_from_slice(&1i32.to_ne_bytes());
                }
                let ids = &active.incoming.prompt.logprob_token_ids;
                counts[start..end].copy_from_slice(&(ids.len() as i32).to_ne_bytes());
                if !ids.is_empty() {
                    selections.push((
                        slot,
                        ids.iter()
                            .flat_map(|id| id.to_ne_bytes())
                            .collect::<Vec<_>>(),
                    ));
                }
            }
        }
    }
    let mut uploads = crate::model::Inputs::uploads(
        worker
            .inputs
            .as_ref()
            .expect("worker inputs initialized before submission"),
    );
    let graph_desc = &backend.manifest().graphs[graph_index];
    let binds = |name: &str| {
        graph_desc
            .input_bindings
            .iter()
            .any(|binding| binding.buffer_name == name)
    };
    if worker.config.max_top_logprobs != 0 && binds("logprob_requested") {
        uploads.push(Upload {
            buffer: "logprob_requested",
            offset: 0,
            bytes: &flags[..worker.config.limits.request_capacity() * size_of::<i32>()],
        });
    }
    if worker.config.logprob_token_id_capacity != 0 && binds("logprob_token_id_counts") {
        uploads.push(Upload {
            buffer: "logprob_token_id_counts",
            offset: 0,
            bytes: &counts[..worker.config.limits.request_capacity() * size_of::<i32>()],
        });
        if binds("logprob_token_ids") {
            for (slot, bytes) in &selections {
                uploads.push(Upload {
                    buffer: "logprob_token_ids",
                    offset: slot * crate::execution::MAX_LOGPROB_TOKEN_IDS * size_of::<i32>(),
                    bytes,
                });
            }
        }
    }
    if let Some(aborted) = coordinator.is_aborted() {
        return Err(aborted);
    }
    worker.check_async_transfers()?;
    if backend.submit_step(graph_index, &uploads, requires_empty_queue, blocks_following)?
        != Some(fence)
    {
        return Err("DP-EP executor refused a reserved submission".into());
    }
    Ok(())
}

fn poll_until_fence<B: RankBackend>(
    backend: &mut B,
    expected: Fence,
    coordinator: &DpEpCoordinator,
    metrics: &super::super::metrics::Metrics,
) -> Result<FrameCompletion> {
    loop {
        if let Some(completion) = backend.poll()? {
            if completion.fence != expected {
                return Err("DP-EP completion fence mismatch".into());
            }
            return Ok(completion);
        }
        if let Some(aborted) = coordinator.is_aborted() {
            return Err(aborted);
        }
        check_async_transfers_health(metrics)?;
        if !backend.park() {
            std::hint::spin_loop();
        }
        thread::yield_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        execution::{CollectiveClass, CompletionRecord, ExecutionTiming, TokenVector},
        frontend::{Asset, Frontend, FrontendAssets},
        grammar::GrammarCompiler,
        model::{ParallelismContract, SamplingParameters, SamplingRanges, testing},
        scheduler::SchedulerLimits,
        server::{GenerationEvent, Prompt},
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    /// Shared cross-rank collective barrier checking EP collective invariants on every
    /// collective wave across `W` real worker threads.
    struct MockEpFabric {
        world_size: usize,
        ep_hetero_recv_tokens: usize,
        barrier: Barrier,
        wave_entries: Mutex<Vec<(usize, CollectiveClass, usize, usize, bool)>>,
        observed_waves: Mutex<Vec<Vec<(usize, CollectiveClass, usize, bool)>>>,
        observed_submit_flags: Mutex<Vec<(usize, GraphKind, bool, bool, bool)>>,
        fail_rank_at_wave: Option<(usize, usize)>,
    }

    impl MockEpFabric {
        fn new(world_size: usize, ep_hetero_recv_tokens: usize) -> Self {
            Self {
                world_size,
                ep_hetero_recv_tokens,
                barrier: Barrier::new(world_size),
                wave_entries: Mutex::new(Vec::with_capacity(world_size)),
                observed_waves: Mutex::new(Vec::new()),
                observed_submit_flags: Mutex::new(Vec::new()),
                fail_rank_at_wave: None,
            }
        }

        fn with_failure(mut self, rank: usize, wave: usize) -> Self {
            self.fail_rank_at_wave = Some((rank, wave));
            self
        }

        fn collective_sync(
            &self,
            rank: usize,
            class: CollectiveClass,
            graph_index: usize,
            effective_tokens: usize,
            live: bool,
        ) -> Result<()> {
            let wave_index = {
                let mut entries = self.wave_entries.lock().unwrap();
                entries.push((rank, class, graph_index, effective_tokens, live));
                self.observed_waves.lock().unwrap().len()
            };
            let leader = self.barrier.wait();
            if leader.is_leader() {
                let mut entries = self.wave_entries.lock().unwrap();
                assert_eq!(entries.len(), self.world_size);
                let first_class = entries[0].1;
                let mut total_tokens = 0usize;
                let mut distinct_graphs = std::collections::HashSet::new();
                for &(_, c, g, t, _) in entries.iter() {
                    assert_eq!(
                        c, first_class,
                        "EP collective violation: mixed {first_class:?} and {c:?} in one wave"
                    );
                    total_tokens += t;
                    distinct_graphs.insert(g);
                }
                if distinct_graphs.len() > 1 {
                    assert!(
                        total_tokens <= self.ep_hetero_recv_tokens,
                        "hetero EP wave total tokens {total_tokens} exceeds budget {}",
                        self.ep_hetero_recv_tokens
                    );
                }
                let snapshot = entries
                    .iter()
                    .map(|&(r, c, g, _, l)| (r, c, g, l))
                    .collect();
                entries.clear();
                self.observed_waves.lock().unwrap().push(snapshot);
            }
            self.barrier.wait();
            if let Some((fail_rank, fail_wave)) = self.fail_rank_at_wave
                && rank == fail_rank
                && wave_index >= fail_wave
            {
                return Err(ExecutionError::Device { code: 7 }.into());
            }
            Ok(())
        }
    }

    struct MockRankBackend {
        rank: usize,
        manifest: ExecutionManifest,
        fabric: Arc<MockEpFabric>,
        next_fence: u64,
        pending: Option<FrameCompletion>,
        /// Simulated per-slot state: (generation, consumed, generated, max_new, eos, is_grammar)
        slots: Vec<(i64, i64, i64, i64, u32, bool)>,
        /// Target token sequence to emit for grammar-constrained lanes.
        grammar_target: Vec<u32>,
        /// Resident `sampling_grammar_mask` words (`[slots * words]`).
        slot_mask: Vec<i32>,
        words: usize,
        vocab: usize,
    }

    impl MockRankBackend {
        fn new(
            rank: usize,
            manifest: ExecutionManifest,
            config: &ModelConfig,
            fabric: Arc<MockEpFabric>,
            grammar_target: Vec<u32>,
        ) -> Self {
            let slots_cap = config.limits.request_capacity();
            let words = config.contract.vocabulary.div_ceil(32);
            let eos = config.eos_token_ids[0];
            Self {
                rank,
                manifest,
                fabric,
                next_fence: 1,
                pending: None,
                slots: vec![(0, 0, 0, 0, eos, false); slots_cap],
                grammar_target,
                slot_mask: vec![-1; slots_cap * words],
                words,
                vocab: config.contract.vocabulary,
            }
        }

        fn mask_allows(slice: &[i32], token: u32) -> bool {
            let idx = (token as usize) / 32;
            let bit = (token as usize) % 32;
            slice
                .get(idx)
                .is_some_and(|&word| ((word as u32) >> bit) & 1 != 0)
        }

        fn first_allowed(slice: &[i32], vocab: usize) -> Option<u32> {
            for t in 0..vocab {
                if Self::mask_allows(slice, t as u32) {
                    return Some(t as u32);
                }
            }
            None
        }
    }

    impl RankBackend for MockRankBackend {
        fn manifest(&self) -> &ExecutionManifest {
            &self.manifest
        }

        fn next_fence(&self) -> Result<Fence> {
            Ok(Fence(self.next_fence))
        }

        fn outstanding(&self) -> usize {
            usize::from(self.pending.is_some())
        }

        fn submit_step(
            &mut self,
            graph_index: usize,
            uploads: &[Upload<'_>],
            requires_empty_queue: bool,
            blocks_following: bool,
        ) -> Result<Option<Fence>> {
            if self.pending.is_some() {
                return Ok(None);
            }
            let fence = Fence(self.next_fence);
            self.next_fence += 1;
            let graph = self.manifest.graphs[graph_index].clone();
            let class = self.manifest.collective_class(&graph);

            let mut by_buf: HashMap<&str, &[u8]> = HashMap::new();
            let mut active_uploads: HashMap<&str, Vec<(usize, &[u8])>> = HashMap::new();
            for u in uploads {
                if u.buffer == "sampling_grammar_mask" {
                    let start_word = u.offset / 4;
                    for (i, chunk) in u.bytes.chunks_exact(4).enumerate() {
                        if start_word + i < self.slot_mask.len() {
                            self.slot_mask[start_word + i] =
                                i32::from_le_bytes(chunk.try_into().unwrap());
                        }
                    }
                } else {
                    active_uploads
                        .entry(u.buffer)
                        .or_default()
                        .push((u.offset, u.bytes));
                    if u.offset == 0 {
                        by_buf.insert(u.buffer, u.bytes);
                    }
                }
            }
            let live_flag = by_buf
                .get("live_rows")
                .and_then(|b| b.get(..4))
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()) > 0)
                .unwrap_or(false);
            self.fabric.observed_submit_flags.lock().unwrap().push((
                self.rank,
                graph.kind,
                live_flag,
                requires_empty_queue,
                blocks_following,
            ));
            let read_i32s = |name: &str| -> Vec<i32> {
                by_buf
                    .get(name)
                    .map(|b| {
                        b.chunks_exact(4)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let read_i64s = |name: &str| -> Vec<i64> {
                by_buf
                    .get(name)
                    .map(|b| {
                        b.chunks_exact(8)
                            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let read_active_i32 = |name: &str, row: usize| -> Option<i32> {
                active_uploads.get(name).and_then(|list| {
                    list.iter()
                        .find(|(off, _)| *off == row * 4)
                        .map(|(_, b)| i32::from_le_bytes(b[..4].try_into().unwrap()))
                })
            };
            let read_active_i64 = |name: &str, row: usize| -> Option<i64> {
                active_uploads.get(name).and_then(|list| {
                    list.iter()
                        .find(|(off, _)| *off == row * 8)
                        .map(|(_, b)| i64::from_le_bytes(b[..8].try_into().unwrap()))
                })
            };

            let live_rows = read_i32s("live_rows")
                .first()
                .copied()
                .or_else(|| read_i32s("admission_count").first().copied())
                .unwrap_or(0)
                .max(0) as usize;

            if class != CollectiveClass::RankLocal {
                self.fabric.collective_sync(
                    self.rank,
                    class,
                    graph_index,
                    graph.packed_tokens(),
                    live_rows > 0,
                )?;
            }

            let slots = read_i32s("row_slot_ids");
            let gens = read_i64s("row_generations");
            let qlens = read_i32s("query_lengths");
            let samples = read_i32s("sample_enabled");
            let cap = self.manifest.request_capacity();
            let mut records = vec![CompletionRecord::default(); cap];
            let mut speculative_survival = None;

            match graph.kind {
                GraphKind::Init | GraphKind::Restore => {
                    let adm_slots = read_i32s("admission_slots");
                    let adm_gens = read_i64s("admission_generations");
                    let adm_consumed = read_i64s("state_expected_consumed");
                    for row in 0..live_rows {
                        let slot = adm_slots[row] as usize;
                        let generation_id = adm_gens[row];
                        let consumed = adm_consumed.get(row).copied().unwrap_or(0).max(0);
                        let max_new = read_active_i64("admission_max_new_tokens", row).unwrap_or(32);
                        let is_gram =
                            read_active_i32("admission_grammar_enabled", row).unwrap_or(0) != 0;
                        if let Some(list) = active_uploads.get("admission_grammar_mask") {
                            let row_byte_off = row * self.words * 4;
                            if let Some((_, bytes)) = list.iter().find(|(off, _)| *off == row_byte_off)
                            {
                                for (w, chunk) in bytes.chunks_exact(4).enumerate() {
                                    self.slot_mask[slot * self.words + w] =
                                        i32::from_le_bytes(chunk.try_into().unwrap());
                                }
                            }
                        }
                        let eos = self.slots[slot].4;
                        self.slots[slot] = (generation_id, consumed, 0, max_new, eos, is_gram);
                        records[slot] = CompletionRecord {
                            generation: generation_id,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: 0,
                            token_id: -1,
                            status: 1,
                            ..Default::default()
                        };
                    }
                }
                GraphKind::Snapshot => {
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let (generation_id, consumed, generated, _, _, _) = self.slots[slot];
                        records[slot] = CompletionRecord {
                            generation: generation_id,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: generated,
                            token_id: -1,
                            status: 1,
                            ..Default::default()
                        };
                    }
                }
                GraphKind::Resume => {
                    // Device `resume` samples the first token from the restored hidden state
                    // without advancing `consumed_tokens` (`consumed_tokens == start_position`).
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let (generation_id, consumed, mut generated, max_new, eos, is_gram) =
                            self.slots[slot];
                        let smask =
                            &self.slot_mask[slot * self.words..(slot + 1) * self.words];
                        let want = if is_gram {
                            self.grammar_target
                                .get(generated as usize)
                                .copied()
                                .unwrap_or(eos)
                        } else {
                            b'R' as u32
                        };
                        let tok = if !is_gram || Self::mask_allows(smask, want) {
                            want
                        } else {
                            Self::first_allowed(smask, self.vocab).unwrap_or(eos)
                        };
                        generated += 1;
                        let finished = tok == eos || generated >= max_new;
                        self.slots[slot] = (generation_id, consumed, generated, max_new, eos, is_gram);
                        records[slot] = CompletionRecord {
                            generation: generation_id,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: generated,
                            token_id: tok as i64,
                            status: if finished { 2 } else { 1 },
                            ..Default::default()
                        };
                    }
                }
                GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => {
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let q = qlens[row] as i64;
                        let sample = samples.get(row).copied().unwrap_or(0) != 0
                            && (graph.kind != GraphKind::Prefill
                                || self.manifest.collective_class(&graph)
                                    == CollectiveClass::FullMainOnly);
                        let (generation_id, mut consumed, mut generated, max_new, eos, is_gram) =
                            self.slots[slot];
                        consumed += q;
                        let mut tok = -1i64;
                        let mut status = 1i64;
                        if sample {
                            let chosen = if is_gram {
                                let target = self
                                    .grammar_target
                                    .get(generated as usize)
                                    .copied()
                                    .unwrap_or(eos);
                                let smask =
                                    &self.slot_mask[slot * self.words..(slot + 1) * self.words];
                                if Self::mask_allows(smask, target) {
                                    target
                                } else {
                                    Self::first_allowed(smask, self.vocab).unwrap_or(eos)
                                }
                            } else {
                                b'A' as u32
                            };
                            tok = chosen as i64;
                            generated += 1;
                            if chosen == eos || generated >= max_new {
                                status = 2;
                            }
                        }
                        self.slots[slot] = (generation_id, consumed, generated, max_new, eos, is_gram);
                        records[slot] = CompletionRecord {
                            generation: gens[row],
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: generated,
                            token_id: tok,
                            status,
                            ..Default::default()
                        };
                    }
                }
                GraphKind::Speculative => {
                    let width = graph.token_capacity;
                    let mut surv = vec![
                        vec![-1.0f32; self.manifest.completion_token_capacity - 1];
                        cap
                    ];
                    for row in 0..live_rows {
                        let slot = slots[row] as usize;
                        let requested = qlens
                            .get(row)
                            .copied()
                            .unwrap_or(1)
                            .max(1)
                            .min(width as i32) as usize;
                        let (generation_id, mut consumed, mut generated, max_new, eos, is_gram) =
                            self.slots[slot];
                        let smask =
                            &self.slot_mask[slot * self.words..(slot + 1) * self.words];
                        let remaining_budget = (max_new - generated).max(1) as usize;
                        let emit_count = if is_gram {
                            1
                        } else {
                            requested.min(remaining_budget)
                        };
                        let offered = emit_count.saturating_sub(1);
                        let mut emitted = Vec::with_capacity(emit_count);
                        let mut finished = false;
                        for pos in 0..emit_count {
                            let tok = if is_gram {
                                let want = self
                                    .grammar_target
                                    .get(generated as usize + pos)
                                    .copied()
                                    .unwrap_or(eos);
                                if Self::mask_allows(smask, want) {
                                    want
                                } else {
                                    Self::first_allowed(smask, self.vocab).unwrap_or(eos)
                                }
                            } else {
                                b'A' as u32 + ((generated as u32 + pos as u32) % 26)
                            };
                            emitted.push(tok);
                            if pos < offered {
                                surv[slot][pos] = 0.9;
                            }
                            if tok == eos || (generated + emitted.len() as i64) >= max_new {
                                finished = true;
                                break;
                            }
                        }
                        let accepted = emitted.len().saturating_sub(1).min(offered);
                        consumed += emitted.len() as i64;
                        generated += emitted.len() as i64;
                        let mut tokens = vec![-1i64; self.manifest.completion_token_capacity];
                        for (i, &t) in emitted.iter().enumerate() {
                            tokens[i] = t as i64;
                        }
                        let last_tok = emitted.last().map_or(-1, |&t| t as i64);
                        self.slots[slot] = (generation_id, consumed, generated, max_new, eos, is_gram);
                        records[slot] = CompletionRecord {
                            generation: generation_id,
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: consumed,
                            generated_tokens: generated,
                            token_id: last_tok,
                            status: if finished { 2 } else { 1 },
                            vector: Some(TokenVector {
                                emitted_count: emitted.len() as i64,
                                offered_drafts: offered as i64,
                                accepted_drafts: accepted as i64,
                                copy_offered_mask: 0,
                                model_reserved: -1,
                                draft_cache_consumed: consumed - 1,
                                verification_width: width as i64,
                                tokens,
                            }),
                            ..Default::default()
                        };
                    }
                    if width > 1 {
                        speculative_survival = Some(surv);
                    }
                }
                _ => {}
            }

            let token_cap = self.manifest.completion_token_capacity;
            for record in &mut records {
                if record.vector.is_none() {
                    let mut tokens = vec![-1i64; token_cap];
                    let emitted = i64::from(record.status != 0 && record.token_id >= 0);
                    if emitted > 0 {
                        tokens[0] = record.token_id;
                    }
                    record.vector = Some(TokenVector {
                        emitted_count: emitted,
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        model_reserved: -1,
                        draft_cache_consumed: if record.status != 0 {
                            (record.consumed_tokens - 1).max(0)
                        } else {
                            0
                        },
                        verification_width: 1,
                        tokens,
                    });
                }
            }

            self.pending = Some(FrameCompletion {
                fence,
                graph_index,
                timing: ExecutionTiming {
                    gpu_ns: [
                        Some(100_000),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    ],
                    readiness: None,
                    wall_ns: 120_000,
                    queued: false,
                },
                records: records.into(),
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival,
            });
            Ok(Some(fence))
        }

        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            Ok(self.pending.take())
        }

        fn park(&self) -> bool {
            false
        }
    }

    fn dp_ep_test_config_and_manifest() -> (ModelConfig, ExecutionManifest, Frontend) {
        let mut config = ModelConfig {
            completion_token_capacity: 8,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 1024,
            contract: testing::metadata(),
            identity: [41; 32],
            model_id: "dpep-test".into(),
            limits: SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 1024,
                prefill_chunk_size: 256,
                pages: 64,
                snapshots: 8,
            },
            eos_token_ids: vec![256],
            sampling_ranges: SamplingRanges::default(),
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 64,
            speculative_widths: vec![1, 8],
            speculative_fixed_width: None,
            speculative_token_capacity: 32,
            decode_weight_bytes: 0,
            parallelism: ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 1024,
                ep_max_local_tokens: 1024,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        };
        config.contract.vocabulary = 260;

        let mut manifest = testing::manifest(&config);
        manifest.completion_token_capacity = 8;
        let words = config.contract.vocabulary.div_ceil(32);

        if let Some(comp) = manifest.buffers.iter_mut().find(|b| b.name == "completion_records") {
            comp.shape = vec![2, 4, 24];
            comp.strides = vec![96, 24, 1];
            comp.nbytes = 2 * 4 * 24 * 8;
        }
        for b in &mut manifest.buffers {
            if b.name == "sampling_grammar_mask" || b.name == "admission_grammar_mask" {
                b.shape = vec![4, words];
                b.strides = vec![words, 1];
                b.nbytes = 4 * words * 4;
            } else if b.name == "admission_prompt_histogram" {
                b.shape = vec![4, config.contract.vocabulary];
                b.strides = vec![config.contract.vocabulary, 1];
                b.nbytes = 4 * config.contract.vocabulary * 4;
            }
        }

        let base_spec = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Speculative && g.token_capacity == 1)
            .expect("testing::manifest builds speculative graphs")
            .clone();
        let base_spec_sem = config.contract.graph(&base_spec.name).unwrap().clone();

        manifest.graphs.retain(|g| {
            g.kind != GraphKind::Decode && !(g.kind == GraphKind::Prefill && g.batch_capacity > 1)
        });
        config.contract.graphs.retain(|g| {
            manifest.graphs.iter().any(|mg| mg.name == g.graph)
        });

        let prefill_256 = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Prefill && g.token_capacity == 256)
            .unwrap()
            .clone();
        let prefill_256_sem = config.contract.graph(&prefill_256.name).unwrap().clone();

        // Add prefill128 (FullMainOnly, no terminal twin) alongside prefill256 (EncoderOnly).
        let mut p128 = prefill_256.clone();
        p128.name = "prefill128".into();
        p128.token_capacity = 128;
        let mut p128_sem = prefill_256_sem.clone();
        p128_sem.graph = p128.name.clone();
        manifest.graphs.push(p128);
        config.contract.graphs.push(p128_sem);

        // Add terminal_prefill256 (makes prefill256 EncoderOnly while prefill128 stays FullMainOnly).
        let mut tp256 = prefill_256.clone();
        tp256.name = "terminal_prefill256".into();
        tp256.kind = GraphKind::TerminalPrefill;
        let mut tp256_sem = prefill_256_sem.clone();
        tp256_sem.graph = tp256.name.clone();
        tp256_sem.kind = crate::model::contract::GraphOperation::TerminalPrefill;
        manifest.graphs.push(tp256);
        config.contract.graphs.push(tp256_sem);

        // Add packed_prefill4x256 (EncoderOnly) and terminal_packed_prefill4x256 (FullMainOnly).
        for (name, kind, op) in [
            (
                "packed_prefill4x256",
                GraphKind::Prefill,
                crate::model::contract::GraphOperation::Prefill,
            ),
            (
                "terminal_packed_prefill4x256",
                GraphKind::TerminalPrefill,
                crate::model::contract::GraphOperation::TerminalPrefill,
            ),
        ] {
            let mut g = prefill_256.clone();
            g.name = name.into();
            g.kind = kind;
            g.batch_capacity = 4;
            g.token_capacity = 256;
            g.packed_token_capacity = 256;
            g.input_bindings.retain(|b| {
                b.buffer_name != "vision_token_indices" && b.buffer_name != "vision_feature_slot"
            });
            let mut sem = prefill_256_sem.clone();
            sem.graph = name.into();
            sem.kind = op;
            sem.inputs.retain(|inp| {
                inp.buffer != "vision_token_indices" && inp.buffer != "vision_feature_slot"
            });
            manifest.graphs.push(g);
            config.contract.graphs.push(sem);
        }

        manifest.graphs.retain(|g| g.kind != GraphKind::Speculative);
        config
            .contract
            .graphs
            .retain(|g| g.kind != crate::model::contract::GraphOperation::Speculative);

        // Add standard fused speculative graphs (`speculative{1,2,4}x1` and `speculative{1,2,4}x8`).
        for batch in [1usize, 2, 4] {
            for width in [1usize, 8] {
                let mut g = base_spec.clone();
                g.name = format!("speculative{batch}x{width}");
                g.batch_capacity = batch;
                g.token_capacity = width;
                g.packed_token_capacity = batch * width;
                g.draft_tokens = width - 1;
                g.confidence_width = 0;
                let mut sem = base_spec_sem.clone();
                sem.graph = g.name.clone();
                manifest.graphs.push(g);
                config.contract.graphs.push(sem);
            }
        }
        for g in &mut manifest.graphs {
            for b in &mut g.input_bindings {
                if let Some(desc) = manifest.buffers.iter().find(|d| d.name == b.buffer_name) {
                    b.nbytes = desc.nbytes;
                }
            }
        }
        let mut offsets = HashMap::new();
        let mut cursor = 16usize;
        for g in &mut manifest.graphs {
            for b in &mut g.input_bindings {
                let off = *offsets.entry(b.buffer_name.clone()).or_insert_with(|| {
                    let o = cursor;
                    cursor = (cursor + b.nbytes).next_multiple_of(16);
                    o
                });
                b.host_offset = off;
            }
        }
        manifest.input_frame_bytes = cursor;
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        crate::model::catalog::validate(&config, &manifest).unwrap();

        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "flare-dpep-test-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let tok_bytes = byte_tokenizer().to_string(false).unwrap().into_bytes();
        let tok_path = dir.join("tokenizer.json");
        std::fs::write(&tok_path, &tok_bytes).unwrap();
        let tmpl_bytes = b"{% mark %}{{ messages[0].content }}";
        let tmpl_path = dir.join("chat.jinja");
        std::fs::write(&tmpl_path, tmpl_bytes).unwrap();
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: Asset {
                    range: None,
                    path: tok_path,
                    sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
                },
                tokens: Default::default(),
                chat_template: Some(Asset {
                    range: None,
                    path: tmpl_path,
                    sha256: format!("{:x}", Sha256::digest(tmpl_bytes)),
                }),
            },
            Default::default(),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (config, manifest, frontend)
    }

    fn byte_tokenizer() -> tokenizers::Tokenizer {
        let mut vocab = serde_json::Map::new();
        for b in 0u32..256 {
            let s = if (0x20..0x7f).contains(&b) {
                char::from_u32(b).unwrap().to_string()
            } else {
                format!("<0x{b:02X}>")
            };
            vocab.insert(s, json!(b));
        }
        vocab.insert("<eos>".into(), json!(256));
        let raw = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 256, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}]},
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        tokenizers::Tokenizer::from_bytes(raw.to_string().as_bytes()).unwrap()
    }

    fn make_incoming(
        prompt: Prompt,
        metrics: Arc<super::super::super::metrics::Metrics>,
        guard: crate::execution::dp_ep::RankLoadGuard,
    ) -> (Incoming, super::super::Generation) {
        let (events, receiver) = tokio::sync::mpsc::channel(256);
        let (admission, admitted) = tokio::sync::oneshot::channel();
        let (first_token, first_token_ready) = tokio::sync::oneshot::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let failure = Arc::new(Mutex::new(None));
        let outcome = super::super::RequestOutcome::new(metrics.clone(), false);
        let incoming = Incoming {
            _capacity: None,
            _rank_load: Some(guard),
            arrival_ns: 1,
            publications: Default::default(),
            prompt_score_end: 0,
            prompt_scored: 0,
            prompt,
            events,
            admission: Mutex::new(Some(admission)),
            first_token: std::cell::Cell::new(Some(first_token)),
            cancelled: cancelled.clone(),
            failure: failure.clone(),
            outcome: outcome.clone(),
            metrics,
            observation: None,
            host_lookup: false,
            readmitted: false,
            blocked: None,
            pool_lookup: None,
            pool_lookup_started: None,
            pool_lookup_reissued: false,
            host_lookup_outcome: None,
            pool_plan: None,
            restore_wait: super::super::RestoreWait::default(),
            grammar_reasoning_mode: None,
            one_shot_mask: None,
        };
        let generation_id = super::super::Generation {
            events: receiver,
            _capacity: None,
            admission: admitted,
            first_token: Some(first_token_ready),
            cancelled,
            failure,
            outcome,
            enqueue_ns: None,
        };
        (incoming, generation_id)
    }

    fn plain_prompt(
        tokens: Vec<u32>,
        max_new_tokens: u32,
        grammar: Option<crate::grammar::RequestGrammar>,
    ) -> Prompt {
        let len = tokens.len();
        Prompt {
            tokens,
            message_boundaries: vec![],
            data: crate::model::PromptData {
                positions: (0..len as i64).map(|i| [i; 3]).collect(),
                vision_token_indices: vec![-1; len],
                ..Default::default()
            },
            conditioned_inputs: vec![],
            conditioning: vec![],
            sampling: crate::model::SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens,
            reasoning_cut: None,
            stop_sequences: vec![],
            stop_strings: vec![],
            grammar,
            grammar_reasoning: None,
            tml_guard: None,
            ignore_eos: false,
            logprobs: false,
            logprob_token_ids: vec![],
            prompt_logprobs: false,
            preserve_message_anchor: false,
        }
    }

    #[test]
    fn dp4_ep4_c1_plain_fused_speculative_and_grammar_with_blocking_barrier() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));

        let grammar_bytes = br#"{"tool":"bash"}"#;
        let grammar_target: Vec<u32> = grammar_bytes
            .iter()
            .map(|&b| u32::from(b))
            .chain(std::iter::once(256u32))
            .collect();

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            let target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = Worker::new(&cfg, &fe, &st, &m, scheduler, rx, 64);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, target);
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        // 1. Send one plain C1 request on a single rank (3 idle peers must participate zero-live).
        let p1 = plain_prompt(vec![65; 80], 12, None);
        let (r1, g1) = router.route(&p1.tokens);
        let (inc1, mut gen1) = make_incoming(p1, metrics.clone(), g1);
        senders[r1].send(vec![inc1]).unwrap();
        coordinator.wake_all();

        let mut plain_tokens = Vec::new();
        while let Some(ev) = gen1.events.blocking_recv() {
            match ev {
                GenerationEvent::Token(t) => plain_tokens.push(t),
                GenerationEvent::Finished { generated_tokens, .. } => {
                    assert_eq!(generated_tokens, 12);
                    break;
                }
                GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                    panic!("unexpected plain request error: {e}");
                }
                _ => {}
            }
        }
        assert_eq!(plain_tokens.len(), 12);
        assert!(metrics.snapshot(true).accepted_drafts > 0);

        // 2. Send one strict JSON-schema request exercising grammar-masked decode across 4 ranks.
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 260, &[256], &[]).unwrap();
        let grammar = compiler
            .compile_json_schema(&json!({"const": {"tool": "bash"}}))
            .unwrap();
        let p2 = plain_prompt(vec![66; 80], 32, Some(grammar));
        let (r2, g2) = router.route(&p2.tokens);
        let (inc2, mut gen2) = make_incoming(p2, metrics.clone(), g2);
        senders[r2].send(vec![inc2]).unwrap();
        coordinator.wake_all();

        let mut gram_tokens = Vec::new();
        while let Some(ev) = gen2.events.blocking_recv() {
            match ev {
                GenerationEvent::Token(t) => gram_tokens.push(t),
                GenerationEvent::Finished { reason, .. } => {
                    assert_eq!(reason, "stop");
                    break;
                }
                GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                    panic!("unexpected grammar request error: {e}");
                }
                _ => {}
            }
        }
        let produced: Vec<u8> = gram_tokens
            .iter()
            .filter(|&&t| t < 256)
            .map(|&t| t as u8)
            .collect();
        assert_eq!(produced.as_slice(), grammar_bytes);

        // 3. Clean shutdown drain across all 4 rank threads.
        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for handle in threads {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert!(!fabric.observed_waves.lock().unwrap().is_empty());
        let submit_flags = fabric.observed_submit_flags.lock().unwrap();
        // Zero-live submissions always set (requires_empty_queue = true, blocks_following = true).
        assert!(
            submit_flags
                .iter()
                .filter(|(_, _, live, _, _)| !live)
                .all(|(_, _, _, req_empty, blocks)| *req_empty && *blocks),
            "zero-live submissions must pass requires_empty_queue=true and blocks_following=true"
        );
        // Active grammar-constrained / terminal / init steps pass blocks_following=true.
        assert!(
            submit_flags
                .iter()
                .any(|(_, kind, live, req_empty, blocks)| {
                    *live && *kind == GraphKind::Speculative && *req_empty && *blocks
                }),
            "grammar-constrained speculative decode must pass (requires_empty_queue=true, blocks_following=true)"
        );
    }

    #[test]
    fn dp4_ep4_uneven_multi_rank_packed_prefill_hetero_overlap_and_cancel() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(64);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = Worker::new(&cfg, &fe, &st, &m, scheduler, rx, 64);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, vec![]);
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        // Submit 10 uneven requests across all 4 ranks (short prompts for packed terminal
        // prefill, long 320-token prompts triggering EncoderOnly prefill256 + terminal chunk,
        // plus one cancelled mid-flight).
        let mut gens: Vec<super::super::Generation> = Vec::new();
        for i in 0u32..10 {
            let len = if i % 3 == 0 { 320 } else { 64 };
            let mut prompt_tokens = vec![40 + (i % 20); len];
            prompt_tokens[0] = 10 + i;
            let p = plain_prompt(prompt_tokens, 10, None);
            let (r, g) = router.route(&p.tokens);
            let (inc, generation_id) = make_incoming(p, metrics.clone(), g);
            senders[r].send(vec![inc]).unwrap();
            gens.push(generation_id);
        }
        gens.remove(2).cancel();
        coordinator.wake_all();

        for mut generation_id in gens {
            let mut finished = false;
            while let Some(ev) = generation_id.events.blocking_recv() {
                match ev {
                    GenerationEvent::Finished { generated_tokens, .. } => {
                        assert_eq!(generated_tokens, 10);
                        finished = true;
                        break;
                    }
                    GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                        panic!("unexpected uneven workload error: {e}");
                    }
                    _ => {}
                }
            }
            assert!(finished);
        }

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for handle in threads {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        let waves = fabric.observed_waves.lock().unwrap();
        let active_ranks: std::collections::HashSet<usize> = waves
            .iter()
            .flatten()
            .filter(|&&(_, _, _, live)| live)
            .map(|&(r, _, _, _)| r)
            .collect();
        assert!(
            active_ranks.len() >= 3,
            "expected multi-rank activity, got {active_ranks:?}"
        );
    }

    #[test]
    fn dp4_ep4_peer_error_aborts_coordinator_without_deadlock() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        // Inject device failure on rank 2 at wave 0.
        let fabric = Arc::new(MockEpFabric::new(4, 1024).with_failure(2, 0));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = Worker::new(&cfg, &fe, &st, &m, scheduler, rx, 16);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, vec![]);
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        let p = plain_prompt(vec![65; 80], 4, None);
        let (r, g) = router.route(&p.tokens);
        let (inc, mut gen_stream) = make_incoming(p, metrics.clone(), g);
        senders[r].send(vec![inc]).unwrap();
        coordinator.wake_all();

        // Keep `senders` alive so workers process the request and hit the injected
        // rank-2 device failure on wave 0 instead of observing channel disconnect.
        let mut saw_err = 0usize;
        for handle in threads {
            if handle.join().unwrap().is_err() {
                saw_err += 1;
            }
        }
        drop(senders);
        let _ = gen_stream.events.try_recv();
        assert_eq!(saw_err, 4, "all 4 ranks must unwind cleanly on peer error abort");
    }

    #[test]
    fn dp4_ep4_exact_prompt_prefix_cache_hit_runs_restore_resume_and_fused_decode() {
        // Request 1 populates the rank's exact-prompt prefix cache; Request 2 with the same
        // prompt routes to the same rank, hits Restore -> Resume, and continues into decode
        // (covering plain multi-token, single-token, and grammar-constrained hits).
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let target_bytes = b"{\"tool\":\"ok\"}";
        let grammar_target: Vec<u32> = target_bytes
            .iter()
            .map(|&b| b as u32)
            .chain(std::iter::once(256u32))
            .collect();
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 260, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "tool": { "const": "ok" } },
            "required": ["tool"],
            "additionalProperties": false
        });

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let fab = fabric.clone();
            let man = manifest.clone();
            let target = grammar_target.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = Worker::new(&cfg, &fe, &st, &m, scheduler, rx, 16);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = MockRankBackend::new(rank, man, &cfg, fab, target);
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                res
            }));
        }

        let plain_tokens: Vec<u32> = (0..43).map(|i| 65 + (i % 26)).collect();
        for round in 0..2 {
            let p = plain_prompt(plain_tokens.clone(), 16, None);
            let (r, g) = router.route(&p.tokens);
            let (inc, mut stream) = make_incoming(p, metrics.clone(), g);
            senders[r].send(vec![inc]).unwrap();
            coordinator.wake_all();

            let mut toks = Vec::new();
            let mut finished = false;
            let mut reused = 0u64;
            while let Some(ev) = stream.events.blocking_recv() {
                match ev {
                    GenerationEvent::Token(t) => toks.push(t),
                    GenerationEvent::Finished {
                        generated_tokens,
                        reused_prompt_tokens,
                        ..
                    } => {
                        finished = true;
                        reused = reused_prompt_tokens;
                        assert_eq!(generated_tokens, 16);
                        break;
                    }
                    GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                        panic!("round {round} failed unexpectedly: {e}");
                    }
                    _ => {}
                }
            }
            if !finished || toks.len() != 16 {
                stop.store(true, Ordering::Release);
                coordinator.wake_all();
                let errs: Vec<String> = threads
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, h)| h.join().unwrap().err().map(|e| format!("rank {i}: {e}")))
                    .collect();
                panic!(
                    "round {round} did not finish cleanly (finished={finished}, toks={}): {:?}",
                    toks.len(),
                    errs
                );
            }
            if round == 1 {
                assert_eq!(
                    reused, 43,
                    "second identical-prompt request must hit exact prefix cache and exercise Restore -> Resume"
                );
            }
        }

        // Test max_new_tokens == 1 on an exact-prompt hit (Restore -> Resume finishing on token 0).
        {
            let p = plain_prompt(plain_tokens.clone(), 1, None);
            let (r, g) = router.route(&p.tokens);
            let (inc, mut stream) = make_incoming(p, metrics.clone(), g);
            senders[r].send(vec![inc]).unwrap();
            coordinator.wake_all();

            let mut toks = Vec::new();
            let mut finished = false;
            let mut reused = 0u64;
            while let Some(ev) = stream.events.blocking_recv() {
                match ev {
                    GenerationEvent::Token(t) => toks.push(t),
                    GenerationEvent::Finished {
                        generated_tokens,
                        reused_prompt_tokens,
                        ..
                    } => {
                        finished = true;
                        reused = reused_prompt_tokens;
                        assert_eq!(generated_tokens, 1);
                        break;
                    }
                    GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                        panic!("single-token resume failed unexpectedly: {e}");
                    }
                    _ => {}
                }
            }
            assert!(finished && toks.len() == 1);
            assert_eq!(reused, 43);
        }

        // Test grammar-constrained exact-prompt cache hit (Restore -> Resume -> decode).
        let tool_tokens: Vec<u32> = (0..48).map(|i| 97 + (i % 26)).collect();
        for round in 0..2 {
            let matcher = compiler.compile_json_schema(&schema).unwrap();
            let p = plain_prompt(tool_tokens.clone(), 24, Some(matcher));
            let (r, g) = router.route(&p.tokens);
            let (inc, mut stream) = make_incoming(p, metrics.clone(), g);
            senders[r].send(vec![inc]).unwrap();
            coordinator.wake_all();

            let mut toks = Vec::new();
            let mut finished = false;
            let mut reused = 0u64;
            while let Some(ev) = stream.events.blocking_recv() {
                match ev {
                    GenerationEvent::Token(t) => toks.push(t),
                    GenerationEvent::Finished {
                        reused_prompt_tokens,
                        reason,
                        ..
                    } => {
                        assert_eq!(reason, "stop");
                        finished = true;
                        reused = reused_prompt_tokens;
                        break;
                    }
                    GenerationEvent::Error(e) | GenerationEvent::AdmissionRejected(e) => {
                        panic!("grammar round {round} failed unexpectedly: {e}");
                    }
                    _ => {}
                }
            }
            assert!(finished);
            let out: String = toks
                .iter()
                .filter(|&&t| t < 256)
                .map(|&t| t as u8 as char)
                .collect();
            assert_eq!(out, "{\"tool\":\"ok\"}");
            assert_eq!(toks.last().copied(), Some(256));
            if round == 1 {
                assert_eq!(reused, 48);
            }
        }

        stop.store(true, Ordering::Release);
        coordinator.wake_all();
        for handle in threads {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    /// Blocking-barrier regression test proving that when one rank fails after `agree_wave`
    /// and before `backend.submit`, peers already launched and blocked inside `poll_until_fence`
    /// observe `coordinator.is_aborted()` and unwind with `outstanding() > 0` so
    /// `run_dp_ep_rank_thread` calls `executor.abandon(aborted)` instead of hanging forever.
    #[test]
    fn dp4_ep4_pre_submit_peer_failure_unwinds_peers_blocked_in_poll_for_abandon() {
        struct PreSubmitFailBackend {
            rank: usize,
            fail_rank: usize,
            manifest: ExecutionManifest,
            next_fence: u64,
            pending_local: Option<FrameCompletion>,
            stranded_collective: bool,
            in_poll_barrier: Arc<Barrier>,
            tripped_barrier: bool,
        }

        impl RankBackend for PreSubmitFailBackend {
            fn manifest(&self) -> &ExecutionManifest {
                &self.manifest
            }

            fn next_fence(&self) -> Result<Fence> {
                if self.rank == self.fail_rank {
                    // Fail after peers have submitted the collective and entered poll().
                    self.in_poll_barrier.wait();
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        "injected pre-submit failure on peer rank",
                    ));
                }
                Ok(Fence(self.next_fence))
            }

            fn outstanding(&self) -> usize {
                usize::from(self.pending_local.is_some() || self.stranded_collective)
            }

            fn submit_step(
                &mut self,
                graph_index: usize,
                uploads: &[Upload<'_>],
                _requires_empty_queue: bool,
                _blocks_following: bool,
            ) -> Result<Option<Fence>> {
                let fence = Fence(self.next_fence);
                self.next_fence += 1;
                let graph = &self.manifest.graphs[graph_index];
                let class = self.manifest.collective_class(graph);
                if class == CollectiveClass::RankLocal {
                    // Complete Init synchronously so the rank reaches the first collective wave.
                    let cap = self.manifest.request_capacity();
                    let mut records = vec![CompletionRecord::default(); cap];
                    let adm_slots: Vec<i32> = uploads
                        .iter()
                        .find(|u| u.buffer == "admission_slots" && u.offset == 0)
                        .map(|u| {
                            u.bytes
                                .chunks_exact(4)
                                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                                .collect()
                        })
                        .unwrap_or_default();
                    let adm_gens: Vec<i64> = uploads
                        .iter()
                        .find(|u| u.buffer == "admission_generations" && u.offset == 0)
                        .map(|u| {
                            u.bytes
                                .chunks_exact(8)
                                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                                .collect()
                        })
                        .unwrap_or_default();
                    let live_rows = uploads
                        .iter()
                        .find(|u| u.buffer == "admission_count" && u.offset == 0)
                        .map(|u| i32::from_le_bytes(u.bytes[..4].try_into().unwrap()).max(0) as usize)
                        .unwrap_or(0);
                    for row in 0..live_rows {
                        let slot = adm_slots[row] as usize;
                        records[slot] = CompletionRecord {
                            generation: adm_gens[row],
                            submission_sequence: fence.0 as i64,
                            consumed_tokens: 0,
                            generated_tokens: 0,
                            token_id: -1,
                            status: 1,
                            ..Default::default()
                        };
                    }
                    self.pending_local = Some(FrameCompletion {
                        fence,
                        graph_index,
                        timing: ExecutionTiming {
                            gpu_ns: [None; 16],
                            readiness: None,
                            wall_ns: 1_000,
                            queued: false,
                        },
                        records: records.into(),
                        logprobs: None,
                        prompt_logprobs: None,
                        proposal_confidence: None,
                        speculative_survival: None,
                    });
                } else {
                    // Collective launch never completes because `fail_rank` never submits it.
                    self.stranded_collective = true;
                }
                Ok(Some(fence))
            }

            fn poll(&mut self) -> Result<Option<FrameCompletion>> {
                if let Some(local) = self.pending_local.take() {
                    return Ok(Some(local));
                }
                if self.stranded_collective && !self.tripped_barrier {
                    self.tripped_barrier = true;
                    self.in_poll_barrier.wait();
                }
                Ok(None)
            }

            fn park(&self) -> bool {
                false
            }
        }

        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = Arc::new(AtomicBool::new(false));
        let in_poll_barrier = Arc::new(Barrier::new(4));

        // Pick a prompt whose routed rank != fail_rank (rank 2) so rank 2 fails inside
        // execute_zero_live -> next_fence() while the active rank + 2 idle peers are all
        // blocked inside poll_until_fence on the collective wave.
        let mut prompt_tokens = vec![65u32; 80];
        let fail_rank = 2usize;
        let (active_rank, guard) = loop {
            let (r, g) = router.route(&prompt_tokens);
            if r != fail_rank {
                break (r, g);
            }
            drop(g);
            prompt_tokens[0] += 1;
        };

        let mut senders = Vec::new();
        let mut threads = Vec::new();
        for rank in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(16);
            senders.push(tx);
            let cfg = config.clone();
            let fe = frontend.clone();
            let st = stop.clone();
            let m = metrics.clone();
            let fm = fleet_metrics.clone();
            let coord = coordinator.clone();
            let man = manifest.clone();
            let barrier = in_poll_barrier.clone();
            threads.push(thread::spawn(move || {
                let scheduler =
                    configure_scheduler(&cfg, &man, PolicyConfig::default()).unwrap();
                let mut worker = Worker::new(&cfg, &fe, &st, &m, scheduler, rx, 16);
                worker.inputs = Some(crate::model::Inputs::new(&cfg, &man).unwrap());
                let mut backend = PreSubmitFailBackend {
                    rank,
                    fail_rank,
                    manifest: man,
                    next_fence: 1,
                    pending_local: None,
                    stranded_collective: false,
                    in_poll_barrier: barrier,
                    tripped_barrier: false,
                };
                let res = run_dp_ep_rank(rank, &mut worker, &mut backend, &coord, &fm);
                if let Err(err) = &res {
                    coord.abort(err.clone());
                }
                (rank, res.is_err(), backend.outstanding())
            }));
        }

        let p = plain_prompt(prompt_tokens, 4, None);
        let (inc, _gen_stream) = make_incoming(p, metrics.clone(), guard);
        senders[active_rank].send(vec![inc]).unwrap();
        coordinator.wake_all();

        let mut results = Vec::new();
        for handle in threads {
            results.push(handle.join().unwrap());
        }
        drop(senders);
        assert!(coordinator.is_aborted().is_some());
        for (rank, failed, outstanding) in results {
            assert!(failed, "rank {rank} must unwind with error on peer abort");
            if rank == fail_rank {
                assert_eq!(
                    outstanding, 0,
                    "failing rank must exit before submitting the collective"
                );
            } else {
                assert_eq!(
                    outstanding, 1,
                    "peer rank {rank} blocked in poll() must preserve outstanding > 0 for abandon()"
                );
            }
        }
    }

    #[test]
    fn dp4_ep4_startup_tuning_peer_abort_abandons_and_partial_spawn_joins_threads() {
        struct MockStartup {
            tuning_graphs: Vec<usize>,
            fail_graph: Option<usize>,
            abandoned: bool,
            closed: bool,
        }

        impl StartupBackend for MockStartup {
            fn referenced_tuning_graphs(&self) -> Vec<usize> {
                self.tuning_graphs.clone()
            }

            fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
                if self.fail_graph == Some(index) {
                    return Err("injected startup tuning failure".into());
                }
                Ok(())
            }

            fn finish_startup(&mut self) -> Result<()> {
                Ok(())
            }

            fn outstanding(&self) -> usize {
                0
            }

            fn close(&mut self) -> Shutdown {
                self.closed = true;
                Shutdown {
                    drained: true,
                    error: None,
                }
            }

            fn abandon(&mut self, error: Error) -> Shutdown {
                self.abandoned = true;
                Shutdown {
                    drained: false,
                    error: Some(error),
                }
            }
        }

        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();

        // 1a. Pre-tuning abort (before barrier 0 releases, e.g. peer failed new_unstarted)
        //     must close cleanly (drained == true) because no GPU tuning work launched.
        let pre_coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        pre_coord.abort("peer failed before tuning barrier".into());
        let mut pre_exec = MockStartup {
            tuning_graphs: vec![0, 1],
            fail_graph: None,
            abandoned: false,
            closed: false,
        };
        let pre_shutdown = run_dp_ep_startup_tuning(0, &mut pre_exec, &pre_coord).unwrap_err();
        assert!(pre_shutdown.drained);
        assert!(pre_exec.closed && !pre_exec.abandoned);

        // 1b. Startup tuning failure on rank 2 after the pre-tuning barrier must cause every
        //     rank to abandon (drained == false) rather than calling close().
        let tuning_coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let mut tuning_threads = Vec::new();
        for rank in 0..4 {
            let coord = tuning_coord.clone();
            tuning_threads.push(thread::spawn(move || {
                let mut exec = MockStartup {
                    tuning_graphs: vec![0, 1],
                    fail_graph: (rank == 2).then_some(0),
                    abandoned: false,
                    closed: false,
                };
                let shutdown = run_dp_ep_startup_tuning(rank, &mut exec, &coord).unwrap_err();
                (rank, shutdown.drained, exec.abandoned, exec.closed)
            }));
        }
        for handle in tuning_threads {
            let (rank, drained, abandoned, closed) = handle.join().unwrap();
            assert!(!drained, "rank {rank} must report drained=false on tuning abort");
            assert!(abandoned, "rank {rank} must abandon on startup tuning peer abort");
            assert!(!closed, "rank {rank} must not close() on startup tuning peer abort");
        }

        // 2. Partial spawn failure at rank 2 must abort, join ranks 0..2, and aggregate
        //    drained = false when any already-spawned thread reports drained = false.
        for rank1_drained in [false, true] {
            let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let stop = Arc::new(AtomicBool::new(false));
            let joined_count = Arc::new(AtomicUsize::new(0));
            let err = spawn_rank_threads(
                vec![0usize, 1, 2, 3],
                &stop,
                &coord,
                |rank, _| {
                    if rank == 2 {
                        return Err(std::io::Error::other("simulated thread spawn exhaustion"));
                    }
                    let c = coord.clone();
                    let s = stop.clone();
                    let joined = joined_count.clone();
                    let drained = if rank == 1 { rank1_drained } else { true };
                    thread::Builder::new()
                        .name(format!("test-dpep-spawn-r{rank}"))
                        .spawn(move || {
                            let abort_err = c.startup_barrier(rank).unwrap_err();
                            assert!(s.load(Ordering::Acquire));
                            joined.fetch_add(1, Ordering::AcqRel);
                            Shutdown {
                                drained,
                                error: Some(abort_err),
                            }
                        })
                },
            )
            .unwrap_err();
            assert_eq!(
                joined_count.load(Ordering::Acquire),
                2,
                "both already-spawned rank threads must be joined before returning StartFailure"
            );
            assert!(stop.load(Ordering::Acquire));
            assert!(coord.is_aborted().is_some());
            assert_eq!(err.drained, rank1_drained);
        }
    }

    #[test]
    fn dp4_ep4_generate_many_is_atomic_on_full_and_disconnected_rank_channel() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let mut senders = Vec::new();
        let mut receivers = Vec::new();
        for _ in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(1);
            senders.push(tx);
            receivers.push(rx);
        }
        let capacity = Arc::new(tokio::sync::Semaphore::new(16));
        let runtime = ModelRuntime {
            ingress: RuntimeIngress::DpEp {
                senders,
                router: router.clone(),
                coordinator: coordinator.clone(),
            },
            stop: Arc::new(AtomicBool::new(false)),
            healthy: Arc::new(AtomicBool::new(true)),
            config: Arc::new(config),
            event_capacity: 16,
            input_store: None,
            capacity: capacity.clone(),
            threads: Mutex::new(Vec::new()),
            shutdown: Mutex::new(Some(Shutdown {
                drained: true,
                error: None,
            })),
            finished: Arc::new((Mutex::new(true), Condvar::new())),
            metrics,
        };

        // 1. Atomic multi-choice submit delivers the entire group in one message to one rank.
        let make_group = || {
            vec![
                plain_prompt(vec![65; 16], 4, None),
                plain_prompt(vec![65; 16], 4, None),
                plain_prompt(vec![65; 16], 4, None),
            ]
        };
        let gens = runtime.generate_many(make_group()).unwrap();
        assert_eq!(gens.len(), 3);
        assert_eq!(capacity.available_permits(), 13);
        let loads_after_ok = router.loads();
        let chosen = loads_after_ok
            .iter()
            .position(|&l| l == 3)
            .expect("all 3 choices route atomically to one rank");
        assert_eq!(loads_after_ok.iter().sum::<usize>(), 3);

        // 2. Fill the remaining 3 rank channels with 1 item each so every rank channel is full,
        //    then verify a 3-choice generate_many fails with Capacity and ZERO partial mutation.
        let mut fillers = Vec::new();
        for r in 0..4 {
            if r == chosen {
                continue;
            }
            let mut tok = vec![66 + r as u32; 16];
            while {
                let (cand, g) = router.route(&tok);
                drop(g);
                cand != r
            } {
                tok[0] += 1;
            }
            fillers.push(runtime.generate(plain_prompt(tok, 4, None)).unwrap());
        }
        let loads_before_full = router.loads();
        let permits_before_full = capacity.available_permits();
        let err = runtime
            .generate_many(make_group())
            .err()
            .expect("full rank channel must reject multi-choice submission");
        assert!(
            matches!(err, Error::Admission(crate::AdmissionError::Capacity(_))),
            "unexpected error kind: {err}"
        );
        assert_eq!(
            router.loads(),
            loads_before_full,
            "rejected multi-choice submission must not leak RankLoadGuard occupancy"
        );
        assert_eq!(
            capacity.available_permits(),
            permits_before_full,
            "rejected multi-choice submission must restore all semaphore permits"
        );

        // Drain the 4 queued messages and verify exact expected sizes (3 on chosen, 1 on peers).
        for (r, rx) in receivers.iter().enumerate() {
            let batch = rx.try_recv().unwrap();
            assert_eq!(batch.len(), if r == chosen { 3 } else { 1 });
            assert!(
                rx.try_recv().is_err(),
                "no partial items may leak into rank {r} channel after rejected submit"
            );
        }
        drop(gens);
        drop(fillers);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(capacity.available_permits(), 16);

        // 3. Disconnecting all rank receivers rejects multi-choice submission atomically with
        //    Unavailable and zero leaked load or permits.
        drop(receivers);
        let disc = runtime
            .generate_many(make_group())
            .err()
            .expect("disconnected rank channel must reject multi-choice submission");
        assert!(
            matches!(
                disc,
                Error::Admission(crate::AdmissionError::Unavailable(_))
            ),
            "unexpected error kind: {disc}"
        );
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(capacity.available_permits(), 16);
    }

    #[test]
    fn dp4_ep4_rejects_prompt_logprobs_at_admission_without_partial_mutation() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let mut senders = Vec::new();
        let mut receivers = Vec::new();
        for _ in 0..4 {
            let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(2);
            senders.push(tx);
            receivers.push(rx);
        }
        let capacity = Arc::new(tokio::sync::Semaphore::new(16));
        let runtime = ModelRuntime {
            ingress: RuntimeIngress::DpEp {
                senders,
                router: router.clone(),
                coordinator,
            },
            stop: Arc::new(AtomicBool::new(false)),
            healthy: Arc::new(AtomicBool::new(true)),
            config: Arc::new(config),
            event_capacity: 16,
            input_store: None,
            capacity: capacity.clone(),
            threads: Mutex::new(Vec::new()),
            shutdown: Mutex::new(Some(Shutdown {
                drained: true,
                error: None,
            })),
            finished: Arc::new((Mutex::new(true), Condvar::new())),
            metrics,
        };
        let mut scored = plain_prompt(vec![65; 16], 4, None);
        scored.prompt_logprobs = true;
        let err = runtime
            .generate_many(vec![plain_prompt(vec![65; 16], 4, None), scored])
            .err()
            .expect("DP-EP admission must reject prompt_logprobs");
        assert!(
            matches!(err, Error::Admission(crate::AdmissionError::Feature(_))),
            "expected AdmissionError::Feature, got: {err}"
        );
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(capacity.available_permits(), 16);
        for rx in &receivers {
            assert!(rx.try_recv().is_err());
        }
        // Direct validate_prompt rejects prompt_logprobs on DP-EP configs as well.
        let mut direct_scored = plain_prompt(vec![65; 16], 4, None);
        direct_scored.prompt_logprobs = true;
        assert!(matches!(
            crate::model::admission::validate_prompt(&runtime.config, &direct_scored),
            Err(Error::Admission(crate::AdmissionError::Feature(_)))
        ));
    }

    #[test]
    fn dp4_ep4_startup_readiness_preserves_false_health_on_immediate_post_ready_exit() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();

        // Case 1: Rank 0 passes the final readiness barrier (which publishes healthy = true
        // under the coordinator lock), sends Ok(()), then immediately exits and clears
        // healthy = false BEFORE collect_startup_readiness finishes reading ready_rxs.
        // healthy must remain false (never overwritten back to true).
        let coordinator = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let stop = Arc::new(AtomicBool::new(false));
        let healthy = Arc::new(AtomicBool::new(false));
        let rank0_exited = Arc::new((Mutex::new(false), Condvar::new()));
        let (ready_tx, ready_rx) = mpsc::channel::<(usize, Result<()>)>();
        let rank_inputs: Vec<_> = (0..4).map(|_| ready_tx.clone()).collect();
        drop(ready_tx);
        let threads = spawn_rank_threads(rank_inputs, &stop, &coordinator, |rank, ready_tx| {
            let c = Arc::clone(&coordinator);
            let h = Arc::clone(&healthy);
            let exited = Arc::clone(&rank0_exited);
            thread::Builder::new()
                .name(format!("test-dpep-health-r{rank}"))
                .spawn(move || {
                    c.startup_barrier_with_release(rank, || {
                        h.store(true, Ordering::Release);
                    })
                    .unwrap();
                    assert!(
                        h.load(Ordering::Acquire) || *exited.0.lock().unwrap(),
                        "healthy must be true before rank 0 exits"
                    );
                    if rank == 0 {
                        let _ = ready_tx.send((rank, Ok(())));
                        h.store(false, Ordering::Release);
                        *exited.0.lock().unwrap() = true;
                        exited.1.notify_all();
                        return Shutdown {
                            drained: true,
                            error: Some("immediate post-ready exit".into()),
                        };
                    }
                    // Delay peer ready_tx until rank 0 has already exited and cleared healthy.
                    let mut done = exited.0.lock().unwrap();
                    while !*done {
                        done = exited.1.wait(done).unwrap();
                    }
                    let _ = ready_tx.send((rank, Ok(())));
                    Shutdown {
                        drained: true,
                        error: None,
                    }
                })
        })
        .unwrap();
        let threads = collect_startup_readiness(4, ready_rx, &stop, &coordinator, threads).unwrap();
        assert!(
            !healthy.load(Ordering::Acquire),
            "collect_startup_readiness must not overwrite false health after immediate rank exit"
        );
        for t in threads {
            let _ = t.join().unwrap();
        }

        // Case 2: All 4 ranks stay alive past readiness -> healthy is true immediately when
        // collect_startup_readiness returns, and clears to false only after ranks exit.
        let coordinator2 = Arc::new(DpEpCoordinator::new(catalog));
        let stop2 = Arc::new(AtomicBool::new(false));
        let healthy2 = Arc::new(AtomicBool::new(false));
        let release_exit = Arc::new(std::sync::Barrier::new(5));
        let (ready_tx2, ready_rx2) = mpsc::channel::<(usize, Result<()>)>();
        let rank_inputs2: Vec<_> = (0..4).map(|_| ready_tx2.clone()).collect();
        drop(ready_tx2);
        let threads2 =
            spawn_rank_threads(rank_inputs2, &stop2, &coordinator2, |rank, ready_tx| {
                let c = Arc::clone(&coordinator2);
                let h = Arc::clone(&healthy2);
                let gate = Arc::clone(&release_exit);
                thread::Builder::new()
                    .name(format!("test-dpep-health-ok-r{rank}"))
                    .spawn(move || {
                        c.startup_barrier_with_release(rank, || {
                            h.store(true, Ordering::Release);
                        })
                        .unwrap();
                        let _ = ready_tx.send((rank, Ok(())));
                        gate.wait();
                        h.store(false, Ordering::Release);
                        Shutdown {
                            drained: true,
                            error: None,
                        }
                    })
            })
            .unwrap();
        let threads2 =
            collect_startup_readiness(4, ready_rx2, &stop2, &coordinator2, threads2).unwrap();
        assert!(healthy2.load(Ordering::Acquire));
        release_exit.wait();
        for t in threads2 {
            let _ = t.join().unwrap();
        }
        assert!(!healthy2.load(Ordering::Acquire));
    }

    #[test]
    fn dp4_ep4_start_rejects_host_hashed_engram_and_pre_submit_checks_abort() {
        let (config, mut manifest, frontend) = dp_ep_test_config_and_manifest();
        let host_hashed = crate::engram::Table {
            planes: crate::engram::Planes::single(crate::engram::Plane::single(0, 0, 64, 64)),
            partition: None,
            heads: 1,
            weights: "engram_w".into(),
            scales: None,
            hashes: "engram_h".into(),
            event: "engram_e".into(),
            request: None,
            prefetch: None,
        };
        let shared = crate::engram::Shared::layout_fixture(
            crate::engram::Index {
                tables: vec![host_hashed],
            },
            1,
        );
        manifest.engram = Some(crate::engram::Binding {
            shared,
            rank: 0,
            events: vec![0],
        });
        let peers = vec![manifest.clone(), manifest.clone(), manifest.clone()];
        let err = unsafe {
            start_dp_ep_runtime(
                manifest,
                config.clone(),
                8,
                8,
                Arc::new(frontend),
                Some(RankPeers::Threads(peers)),
                PolicyConfig::default(),
            )
        }
        .err()
        .expect("host-hashed Engram table must be rejected at DP-EP startup");
        assert!(
            format!("{err:?}").contains("host-hashed Engram"),
            "unexpected error: {err:?}"
        );

        // Pre-submit abort check avoids invoking backend.submit when a peer already aborted.
        let (cfg2, m2, fe2) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&m2, cfg2.parallelism).unwrap();
        let coord = DpEpCoordinator::new(catalog);
        coord.abort("peer aborted before submit".into());
        let metrics = super::super::super::metrics::Metrics::new(
            cfg2.limits.pages,
            cfg2.contract.cache.page_tokens,
            cfg2.decode_weight_bytes,
            cfg2.completion_token_capacity,
        );
        let stop = AtomicBool::new(false);
        let (_tx, rx) = mpsc::sync_channel(4);
        let scheduler = configure_scheduler(&cfg2, &m2, PolicyConfig::default()).unwrap();
        let mut worker = Worker::new(&cfg2, &fe2, &stop, &metrics, scheduler, rx, 4);
        let mut inputs = crate::model::Inputs::new(&cfg2, &m2).unwrap();
        let decode_idx = m2
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Speculative || g.kind == GraphKind::Decode)
            .unwrap();
        inputs.pack_zero_live(decode_idx, &cfg2).unwrap();
        worker.inputs = Some(inputs);
        struct CountingBackend {
            manifest: ExecutionManifest,
            submits: usize,
        }
        impl RankBackend for CountingBackend {
            fn manifest(&self) -> &ExecutionManifest {
                &self.manifest
            }
            fn next_fence(&self) -> Result<Fence> {
                Ok(Fence(1))
            }
            fn submit_step(
                &mut self,
                _graph_index: usize,
                _uploads: &[Upload<'_>],
                _requires_empty_queue: bool,
                _blocks_following: bool,
            ) -> Result<Option<Fence>> {
                self.submits += 1;
                Ok(Some(Fence(1)))
            }
            fn poll(&mut self) -> Result<Option<FrameCompletion>> {
                Ok(None)
            }
            fn outstanding(&self) -> usize {
                0
            }
            fn park(&self) -> bool {
                false
            }
        }
        let mut backend = CountingBackend {
            manifest: m2,
            submits: 0,
        };
        let sub_err = submit_staged_backend(
            &worker,
            &mut backend,
            &coord,
            decode_idx,
            None,
            Fence(1),
            true,
            true,
            false,
        )
        .unwrap_err();
        assert!(sub_err.to_string().contains("peer aborted before submit"));
        assert_eq!(backend.submits, 0);
    }

    #[test]
    fn dp4_ep4_start_rejects_mismatched_tuning_graphs_and_persistent_workers() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let frontend = Arc::new(frontend);

        let add_tuning = |m: &mut ExecutionManifest| {
            let next_addr = m
                .buffers
                .iter()
                .map(|b| b.address + b.nbytes)
                .max()
                .unwrap_or(0x10000)
                .next_multiple_of(64);
            m.buffers.push(crate::execution::BufferDescriptor {
                name: "tune_out".into(),
                address: next_addr,
                nbytes: 16,
                dtype: crate::execution::Dtype::Uint8,
                shape: vec![16],
                strides: vec![1],
            });
            m.buffers.push(crate::execution::BufferDescriptor {
                name: "tune_status".into(),
                address: next_addr + 64,
                nbytes: 4,
                dtype: crate::execution::Dtype::Int32,
                shape: vec![1],
                strides: vec![1],
            });
            m.tuning_graphs.push(crate::execution::TuningGraphDescriptor {
                name: "tune0".into(),
                handle: 0x9999,
                outputs: vec!["tune_out".into()],
                status_buffer: "tune_status".into(),
            });
        };

        // 1. Mismatched tuning_graphs across ranks must fail before thread launch.
        let mut peer_diff_tuning = manifest.clone();
        add_tuning(&mut peer_diff_tuning);
        let err = unsafe {
            start_dp_ep_runtime(
                manifest.clone(),
                config.clone(),
                8,
                8,
                frontend.clone(),
                Some(RankPeers::Threads(vec![
                    manifest.clone(),
                    peer_diff_tuning,
                    manifest.clone(),
                ])),
                PolicyConfig::default(),
            )
        }
        .err()
        .expect("mismatched tuning_graphs must be rejected");
        assert!(err.drained);
        assert!(
            err.message.to_string().contains("tuning"),
            "expected tuning parity error, got: {}",
            err.message
        );

        // 2. Mismatched tuning graph schema (`status_buffer`) across ranks must fail before thread launch.
        let mut with_tuning = manifest.clone();
        add_tuning(&mut with_tuning);
        let mut peer_diff_status = with_tuning.clone();
        peer_diff_status.buffers.last_mut().unwrap().name = "tune_status_alt".into();
        peer_diff_status.tuning_graphs[0].status_buffer = "tune_status_alt".into();
        let err = unsafe {
            start_dp_ep_runtime(
                with_tuning.clone(),
                config.clone(),
                8,
                8,
                frontend.clone(),
                Some(RankPeers::Threads(vec![
                    with_tuning.clone(),
                    peer_diff_status,
                    with_tuning,
                ])),
                PolicyConfig::default(),
            )
        }
        .err()
        .expect("mismatched tuning graph schema must be rejected");
        assert!(err.drained);
        assert!(
            err.message.to_string().contains("tuning"),
            "expected tuning parity error, got: {}",
            err.message
        );

        // 3. Persistent workers must be rejected on multi-rank DP-EP cores.
        let mut with_pw = manifest.clone();
        with_pw
            .persistent_workers
            .push(crate::execution::PersistentWorkerDescriptor {
                worker_sm_count: 1,
                graph: "pw0".into(),
                handle: 0x8888,
                stop_flag_allocation: "pw_stop".into(),
                stop_flag_offset: 0,
                stop_flag_address: 0x20000,
                metrics_allocation: None,
                metrics_offset: 0,
                metrics_address: 0,
                metrics_count: 0,
                control: None,
            });
        let err = unsafe {
            start_dp_ep_runtime(
                with_pw.clone(),
                config,
                8,
                8,
                frontend,
                Some(RankPeers::Threads(vec![
                    with_pw.clone(),
                    with_pw.clone(),
                    with_pw,
                ])),
                PolicyConfig::default(),
            )
        }
        .err()
        .expect("persistent workers must be rejected on multi-rank DP-EP cores");
        assert!(err.drained);
        assert!(
            err.message.to_string().contains("persistent worker"),
            "expected persistent worker rejection, got: {}",
            err.message
        );
    }

    #[test]
    fn dp4_ep4_startup_readiness_aborts_promptly_when_rank0_or_peer_exits_early() {
        let (config, manifest, _frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();

        // 1. Direct readiness collector test: an error from rank 0 OR peer rank 3 immediately
        //    triggers abort_and_join_startup without blocking on sibling ranks stuck in a barrier.
        for failing_rank in [0usize, 3usize] {
            let coordinator = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let stop = Arc::new(AtomicBool::new(false));
            let (ready_tx, ready_rx) = mpsc::channel::<(usize, Result<()>)>();
            let rank_inputs: Vec<_> = (0..4).map(|_| ready_tx.clone()).collect();
            drop(ready_tx);
            let threads = spawn_rank_threads(rank_inputs, &stop, &coordinator, |rank, ready_tx| {
                let c = Arc::clone(&coordinator);
                thread::Builder::new()
                    .name(format!("test-dpep-early-exit-r{rank}"))
                    .spawn(move || {
                        if rank == failing_rank {
                            let err = Error::execution(
                                ExecutionError::Worker,
                                format!("rank {rank} failed before readiness"),
                            );
                            let _ = ready_tx.send((rank, Err(err.clone())));
                            return Shutdown {
                                drained: true,
                                error: Some(err),
                            };
                        }
                        if let Err(err) = c.startup_barrier(rank) {
                            let _ = ready_tx.send((rank, Err(err.clone())));
                            return Shutdown {
                                drained: true,
                                error: Some(err),
                            };
                        }
                        let _ = ready_tx.send((rank, Ok(())));
                        Shutdown {
                            drained: true,
                            error: None,
                        }
                    })
            })
            .unwrap();

            let (done_tx, done_rx) = mpsc::channel();
            let c_wait = Arc::clone(&coordinator);
            let s_wait = Arc::clone(&stop);
            let collector = thread::spawn(move || {
                let res = collect_startup_readiness(4, ready_rx, &s_wait, &c_wait, threads);
                let _ = done_tx.send(res.err().map(|f| (f.drained, f.message.to_string())));
            });
            match done_rx.recv_timeout(Duration::from_secs(2)) {
                Ok(Some((drained, msg))) => {
                    collector.join().unwrap();
                    assert!(drained);
                    assert!(msg.contains("failed before readiness"), "{msg}");
                }
                other => {
                    stop.store(true, Ordering::Release);
                    coordinator.abort("watchdog timeout".into());
                    let _ = collector.join();
                    panic!(
                        "collect_startup_readiness deadlocked or succeeded when rank {failing_rank} failed: {other:?}"
                    );
                }
            }
        }

        // 2. Full `run_dp_ep_startup_phase` panic tests across all three pre-readiness stages:
        //    - PreCreate: panic before backend exists -> drained == true
        //    - DuringTuning: panic after tuning barrier 0 released -> drained == false (abandoned!)
        //    - DuringSetup: panic after finish_startup (simulating ImagePreparation::new panic) -> drained == true
        #[derive(Clone, Copy)]
        enum PanicStage {
            PreCreate,
            DuringTuning,
            DuringSetup,
        }
        struct PanicMockStartup {
            tuning: Vec<usize>,
            panic_in_tuning: bool,
            closed: Arc<std::sync::atomic::AtomicUsize>,
            abandoned: Arc<std::sync::atomic::AtomicUsize>,
        }
        impl StartupBackend for PanicMockStartup {
            fn referenced_tuning_graphs(&self) -> Vec<usize> {
                self.tuning.clone()
            }
            fn run_tuning_graph(&mut self, _index: usize) -> Result<()> {
                if self.panic_in_tuning {
                    panic!("injected panic during startup tuning graph");
                }
                Ok(())
            }
            fn finish_startup(&mut self) -> Result<()> {
                Ok(())
            }
            fn outstanding(&self) -> usize {
                0
            }
            fn close(&mut self) -> Shutdown {
                self.closed.fetch_add(1, Ordering::AcqRel);
                Shutdown {
                    drained: true,
                    error: None,
                }
            }
            fn abandon(&mut self, error: Error) -> Shutdown {
                self.abandoned.fetch_add(1, Ordering::AcqRel);
                Shutdown {
                    drained: false,
                    error: Some(error),
                }
            }
        }

        for stage in [
            PanicStage::PreCreate,
            PanicStage::DuringTuning,
            PanicStage::DuringSetup,
        ] {
            for panic_rank in [0usize, 3usize] {
                let coordinator = Arc::new(DpEpCoordinator::new(catalog.clone()));
                let stop = Arc::new(AtomicBool::new(false));
                let healthy = Arc::new(AtomicBool::new(false));
                let closed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let abandoned = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let (ready_tx, ready_rx) = mpsc::channel::<(usize, Result<()>)>();
                let rank_inputs: Vec<_> = (0..4).map(|_| ready_tx.clone()).collect();
                drop(ready_tx);
                let tuning = if matches!(stage, PanicStage::DuringTuning) {
                    vec![0]
                } else {
                    vec![]
                };
                let threads =
                    spawn_rank_threads(rank_inputs, &stop, &coordinator, |rank, ready_tx| {
                        let c = Arc::clone(&coordinator);
                        let h = Arc::clone(&healthy);
                        let cl = Arc::clone(&closed);
                        let ab = Arc::clone(&abandoned);
                        let t = tuning.clone();
                        thread::Builder::new()
                            .name(format!("test-dpep-panic-r{rank}"))
                            .spawn(move || {
                                let res = run_dp_ep_startup_phase(
                                    rank,
                                    &c,
                                    &h,
                                    &ready_tx,
                                    || {
                                        if rank == panic_rank
                                            && matches!(stage, PanicStage::PreCreate)
                                        {
                                            panic!("injected pre-create panic");
                                        }
                                        Ok(PanicMockStartup {
                                            tuning: t,
                                            panic_in_tuning: rank == panic_rank
                                                && matches!(stage, PanicStage::DuringTuning),
                                            closed: cl,
                                            abandoned: ab,
                                        })
                                    },
                                    |_exec| {
                                        if rank == panic_rank
                                            && matches!(stage, PanicStage::DuringSetup)
                                        {
                                            panic!("injected setup_worker panic");
                                        }
                                        Ok(())
                                    },
                                );
                                match res {
                                    Ok((mut exec, ())) => exec.close(),
                                    Err(shutdown) => shutdown,
                                }
                            })
                    })
                    .unwrap();

                let failure = collect_startup_readiness(4, ready_rx, &stop, &coordinator, threads)
                    .err()
                    .expect("startup panic must fail readiness");
                assert!(
                    coordinator.is_aborted().is_some(),
                    "coordinator must be aborted on startup panic"
                );
                assert!(
                    !healthy.load(Ordering::Acquire),
                    "healthy must never become true after pre-readiness panic"
                );
                match stage {
                    PanicStage::DuringTuning => {
                        assert!(
                            !failure.drained,
                            "panic after tuning barrier release must abandon (drained=false)"
                        );
                        assert_eq!(abandoned.load(Ordering::Acquire), 4);
                    }
                    PanicStage::PreCreate => {
                        assert!(failure.drained);
                        assert_eq!(abandoned.load(Ordering::Acquire), 0);
                    }
                    PanicStage::DuringSetup => {
                        assert!(failure.drained);
                        assert_eq!(closed.load(Ordering::Acquire), 4);
                        assert_eq!(abandoned.load(Ordering::Acquire), 0);
                    }
                }
            }
        }
    }

    #[test]
    fn dp4_ep4_cached_prefill_plan_and_fleet_metrics_serialization() {
        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        assert!(
            !catalog.single_prefill_indices.is_empty(),
            "precomputed single prefill indices must be populated"
        );
        assert!(
            !catalog.packed_prefill_indices.is_empty()
                || !catalog.packed_terminal_prefill_indices.is_empty(),
            "precomputed packed prefill indices must be populated"
        );

        // Verify build_rank_proposal returns a cached ScheduledPlan matching the proposed
        // prefill graph index using a single dp_ep_ready_summary snapshot.
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new(metrics.clone(), 4));
        let stop = AtomicBool::new(false);
        let (tx, rx) = mpsc::sync_channel(8);
        let scheduler = configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let mut worker = Worker::new(&config, &frontend, &stop, &metrics, scheduler, rx, 8);
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let p = plain_prompt(vec![65; 100], 8, None);
        let (_, guard) = router.route(&p.tokens);
        let (inc, _gen) = make_incoming(p, metrics.clone(), guard);
        tx.send(vec![inc]).unwrap();
        assert!(matches!(
            worker.admit().unwrap(),
            std::ops::ControlFlow::Continue(true)
        ));
        // Execute Init locally so request advances to Prefill.
        let init_plan = worker.scheduler.plan_rank_local().unwrap();
        let init_idx = crate::model::catalog::select_shape_with_drafts(
            worker.config,
            &manifest,
            init_plan.kind,
            init_plan.batch_capacity,
            init_plan.token_capacity,
            init_plan.prefill_capacity(),
            init_plan.packed_token_capacity,
            init_plan.draft_tokens,
            crate::execution::SamplingMode::General,
        )
        .unwrap();
        let fabric = Arc::new(MockEpFabric::new(4, 8192));
        let mut backend = MockRankBackend::new(0, manifest.clone(), &config, fabric, vec![]);
        let coordinator = DpEpCoordinator::new(catalog.clone());
        worker.inputs = Some(crate::model::Inputs::new(&config, &manifest).unwrap());
        execute_active_single_phase(&mut worker, &mut backend, &coordinator, init_idx, &init_plan)
            .unwrap();

        let summary = worker.scheduler.dp_ep_ready_summary();
        assert_eq!(summary.ready_prefill_lanes, 1);
        let (proposal, cached) = build_rank_proposal(&worker, &catalog, summary, 0, 0);
        let prefill = proposal.prefill.expect("expected prefill proposal");
        let (cached_idx, cached_plan) =
            cached.expect("expected cached prefill plan matching proposal");
        assert_eq!(cached_idx, prefill.graph_index);
        assert_eq!(cached_plan.lanes.len(), prefill.lanes);

        // Concurrent fleet_metrics updates publish final consistent totals without losing updates.
        let mut s_active = SchedulerStats::default();
        s_active.active_requests = 2;
        fleet_metrics.update(0, s_active, 3);
        fleet_metrics.update(1, s_active, 1);
        let snap = metrics.snapshot(true);
        assert_eq!(snap.active, 4);
        assert_eq!(snap.pending, 4);
        fleet_metrics.update(0, SchedulerStats::default(), 0);
        fleet_metrics.update(1, SchedulerStats::default(), 0);
        let snap_idle = metrics.snapshot(true);
        assert_eq!(snap_idle.active, 0);
        assert_eq!(snap_idle.pending, 0);
    }

    #[test]
    fn dp4_ep4_responses_match_bounded_lifecycle_invariants() {
        use std::collections::{BTreeSet, VecDeque};
        const CAPACITY: usize = 2;
        const RESPONSES: usize = 3;
        const OUTPUT_EVENTS: u64 = 2;
        const MAX_DEPTH: usize = 8;

        #[derive(Default)]
        struct Row {
            producer: Option<Incoming>,
            reader: Option<crate::server::Generation>,
            group: usize,
            sent: u64,
            received: u64,
            terminal: u64,
        }
        struct DpResponses {
            runtime: ModelRuntime,
            router: Arc<DpRouter>,
            receivers: Vec<mpsc::Receiver<Vec<Incoming>>>,
            rows: [Row; RESPONSES],
            sizes: [u64; RESPONSES],
        }
        impl DpResponses {
            fn new(config: &Arc<ModelConfig>, catalog: &DpEpCatalog) -> Self {
                let router = Arc::new(DpRouter::new(4, config.limits.max_active));
                let coordinator = Arc::new(DpEpCoordinator::new(catalog.clone()));
                let metrics = Arc::new(super::super::super::metrics::Metrics::new(
                    config.limits.pages * 4,
                    config.contract.cache.page_tokens,
                    config.decode_weight_bytes,
                    config.completion_token_capacity,
                ));
                let mut senders = Vec::new();
                let mut receivers = Vec::new();
                for _ in 0..4 {
                    let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(8);
                    senders.push(tx);
                    receivers.push(rx);
                }
                let runtime = ModelRuntime {
                    ingress: RuntimeIngress::DpEp {
                        senders,
                        router: Arc::clone(&router),
                        coordinator,
                    },
                    stop: Arc::new(AtomicBool::new(false)),
                    healthy: Arc::new(AtomicBool::new(true)),
                    config: Arc::clone(config),
                    event_capacity: 2,
                    input_store: None,
                    capacity: Arc::new(tokio::sync::Semaphore::new(CAPACITY)),
                    threads: Mutex::new(Vec::new()),
                    shutdown: Mutex::new(Some(Shutdown {
                        drained: true,
                        error: None,
                    })),
                    finished: Arc::new((Mutex::new(true), Condvar::new())),
                    metrics,
                };
                Self {
                    runtime,
                    router,
                    receivers,
                    rows: std::array::from_fn(|_| Row::default()),
                    sizes: [0; RESPONSES],
                }
            }
            fn projection(&self) -> Vec<u64> {
                let mut st = vec![
                    self.runtime.capacity.available_permits() as u64,
                    self.router.loads().iter().sum::<usize>() as u64,
                ];
                st.extend(self.sizes);
                for row in &self.rows {
                    let cancel = row
                        .producer
                        .as_ref()
                        .map(|p| &p.cancelled)
                        .or_else(|| row.reader.as_ref().map(|r| &r.cancelled));
                    st.extend([
                        row.group as u64,
                        u64::from(row.producer.is_some()),
                        u64::from(row.reader.is_some()),
                        row.sent,
                        row.received,
                        row.reader.as_ref().map_or(0, |r| r.events.len() as u64),
                        row.terminal,
                        u64::from(cancel.is_some_and(|c| c.load(Ordering::Acquire))),
                    ]);
                }
                st
            }
            fn assert_invariants(&self) {
                let held_permits: u64 = self
                    .sizes
                    .iter()
                    .enumerate()
                    .filter_map(|(g, &sz)| {
                        self.rows
                            .iter()
                            .any(|r| {
                                r.group == g + 1 && (r.producer.is_some() || r.reader.is_some())
                            })
                            .then_some(sz)
                    })
                    .sum();
                assert_eq!(
                    self.runtime.capacity.available_permits() as u64 + held_permits,
                    CAPACITY as u64
                );
                let live_producers = self.rows.iter().filter(|r| r.producer.is_some()).count();
                assert_eq!(self.router.loads().iter().sum::<usize>(), live_producers);
                for row in &self.rows {
                    if let Some(p) = &row.producer {
                        if row.reader.is_none() {
                            assert!(p.cancelled.load(Ordering::Acquire));
                        }
                    }
                    if let Some(r) = &row.reader {
                        assert_eq!(row.sent, row.received + r.events.len() as u64);
                    }
                }
            }
            fn apply(&mut self, [kind, arg, value]: [u64; 3]) {
                if kind == 1 || kind == 8 {
                    let slots: Vec<_> = (0..RESPONSES)
                        .filter(|slot| arg & (1 << slot) != 0)
                        .collect();
                    let prompts: Vec<_> = slots
                        .iter()
                        .map(|_| plain_prompt(vec![65 + value as u32; 4], OUTPUT_EVENTS as u32, None))
                        .collect();
                    let res = self.runtime.generate_many(prompts);
                    if kind == 8 {
                        assert!(matches!(
                            res,
                            Err(Error::Admission(crate::AdmissionError::Capacity(_)))
                        ));
                        return;
                    }
                    let readers = res.unwrap();
                    let mut received: Option<Vec<Incoming>> = None;
                    for rx in &self.receivers {
                        if let Ok(batch) = rx.try_recv() {
                            assert!(
                                received.is_none(),
                                "group must land atomically on exactly one rank channel"
                            );
                            received = Some(batch);
                        }
                    }
                    let producers = received.expect("accepted group missing from rank channels");
                    assert_eq!(producers.len(), slots.len());
                    self.sizes[value as usize - 1] = slots.len() as u64;
                    for ((slot, p), r) in slots.into_iter().zip(producers).zip(readers) {
                        self.rows[slot] = Row {
                            producer: Some(p),
                            reader: Some(r),
                            group: value as usize,
                            ..Default::default()
                        };
                    }
                    return;
                }
                let row = &mut self.rows[arg as usize - 1];
                match kind {
                    2 => {
                        row.producer.as_ref().unwrap().emit_token(1);
                        row.sent += 1;
                    }
                    3 => {
                        row.producer
                            .as_ref()
                            .unwrap()
                            .emit_finished(crate::server::GenerationEvent::Finished {
                                prompt_tokens: 4,
                                generated_tokens: row.sent as u32,
                                reused_prompt_tokens: 0,
                                reason: "length",
                                stop_sequence: None,
                                termination: crate::output::Termination::OutputLimit,
                            });
                        row.sent += 1;
                        row.terminal = 1;
                    }
                    4 => {
                        row.reader.as_mut().unwrap().events.try_recv().unwrap();
                        row.received += 1;
                    }
                    5 => drop(row.reader.take()),
                    6 => drop(row.producer.take()),
                    7 => {
                        row.producer.as_ref().unwrap().fail(Error::execution(
                            ExecutionError::Worker,
                            "dp-ep lifecycle fault",
                        ));
                        row.sent += 1;
                        row.terminal = 2;
                    }
                    9 => row.reader.as_ref().unwrap().cancel(),
                    _ => unreachable!(),
                }
                if row.reader.is_none() && row.producer.is_none() {
                    let group = row.group;
                    *row = Row::default();
                    if !self.rows.iter().any(|other| other.group == group) {
                        self.sizes[group - 1] = 0;
                    }
                }
            }
            fn actions(&self) -> Vec<[u64; 3]> {
                let mut acts = Vec::new();
                let free = self.rows.iter().enumerate().fold(0u64, |m, (s, r)| {
                    m | if r.group == 0 { 1 << s } else { 0 }
                });
                for mask in 1u64..(1 << RESPONSES) {
                    if mask & free != mask || mask.count_ones() as usize > CAPACITY {
                        continue;
                    }
                    if mask.count_ones() as usize <= self.runtime.capacity.available_permits() {
                        let group = self.sizes.iter().position(|&sz| sz == 0).unwrap() + 1;
                        acts.push([1, mask, group as u64]);
                    } else {
                        acts.push([8, mask, 0]);
                    }
                }
                for (slot, row) in self.rows.iter().enumerate() {
                    let id = slot as u64 + 1;
                    if row.producer.is_some() {
                        if row.reader.is_none() || row.terminal != 0 {
                            acts.push([6, id, 0]);
                        } else {
                            if row.sent < OUTPUT_EVENTS {
                                acts.push([2, id, 0]);
                            }
                            acts.extend([[3, id, 0], [7, id, 0]]);
                        }
                    }
                    if let Some(r) = &row.reader {
                        if !r.cancelled.load(Ordering::Acquire) {
                            acts.push([9, id, 0]);
                        }
                        acts.push([5, id, 0]);
                        if !r.events.is_empty() {
                            acts.push([4, id, 0]);
                        }
                    }
                }
                acts
            }
        }

        let (config, manifest, _fe) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let config = Arc::new(config);
        let mut queue = VecDeque::from([Vec::<[u64; 3]>::new()]);
        let mut visited = BTreeSet::from([DpResponses::new(&config, &catalog).projection()]);
        let mut checked_edges = 0usize;
        while let Some(path) = queue.pop_front() {
            let mut st = DpResponses::new(&config, &catalog);
            for &act in &path {
                st.apply(act);
            }
            st.assert_invariants();
            if path.len() >= MAX_DEPTH {
                continue;
            }
            for act in st.actions() {
                let mut next = DpResponses::new(&config, &catalog);
                for &p in &path {
                    next.apply(p);
                }
                next.apply(act);
                next.assert_invariants();
                checked_edges += 1;
                if visited.insert(next.projection()) {
                    let mut next_path = path.clone();
                    next_path.push(act);
                    queue.push_back(next_path);
                }
            }
        }
        assert!(visited.len() > 200, "explored states={}", visited.len());
        assert!(checked_edges > 1000, "checked_edges={checked_edges}");
    }

    #[test]
    fn dp4_ep4_build_rank_proposal_honors_speculative_fixed_width_when_want_width_is_smaller() {
        let (mut config, manifest, frontend) = dp_ep_test_config_and_manifest();
        config.speculative_fixed_width = Some(8);
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            config.decode_weight_bytes,
            config.completion_token_capacity,
        ));
        let stop = AtomicBool::new(false);
        let (_tx, rx) = mpsc::sync_channel(8);
        let scheduler = configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap();
        let worker = Worker::new(&config, &frontend, &stop, &metrics, scheduler, rx, 8);
        let summary = crate::scheduler::DpEpReadySummary {
            ready_decode_lanes: 1,
            max_decode_width: 1,
            ..Default::default()
        };
        let (proposal, _) = build_rank_proposal(&worker, &catalog, summary, 0, 0);
        let decode = proposal.decode.expect("expected speculative decode proposal");
        assert_eq!(
            catalog.graph(decode.graph_index).token_capacity,
            8,
            "fixed speculative width 8 must not downgrade to width 1 when batch 1 has width 8"
        );
        assert!(
            proposal.width_one_decode.is_none(),
            "width_one_decode must not offer width 1 at a batch where speculative_fixed_width=8 exists"
        );
    }

    #[test]
    fn dp4_ep4_validate_rank_manifests_rejects_name_confidence_and_prefill_capacity_mismatch() {
        let (mut config, mut rank0, _frontend) = dp_ep_test_config_and_manifest();
        let renamed = format!("{}_alt", rank0.graphs[0].name);
        let mut renamed_sem = config.contract.graph(&rank0.graphs[0].name).unwrap().clone();
        renamed_sem.graph = renamed.clone();
        config.contract.graphs.push(renamed_sem);

        // 1. Graph name mismatch across ranks.
        let mut peer_name = rank0.clone();
        peer_name.graphs[0].name = renamed;
        let err = validate_dp_ep_rank_manifests(
            &config,
            &[rank0.clone(), peer_name, rank0.clone(), rank0.clone()],
        )
        .expect_err("mismatched graph name must fail cross-rank parity");
        assert!(
            err.to_string().contains("differs from rank 0"),
            "unexpected name parity error: {err}"
        );

        // 2. confidence_width mismatch across ranks on a speculative graph (both ranks carry
        //    a valid `proposal_confidence` buffer so `catalog::validate` passes and cross-rank
        //    manifest parity itself rejects the mismatch).
        let spec_idx = rank0
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Speculative && g.token_capacity == 8)
            .expect("expected speculative width-8 graph");
        let draft_depth = rank0.graphs[spec_idx].draft_tokens;
        let next_addr = rank0
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10000)
            .next_multiple_of(64);
        rank0.buffers.push(crate::execution::BufferDescriptor {
            name: "proposal_confidence".into(),
            address: next_addr,
            nbytes: 2 * 4 * draft_depth * 4,
            dtype: crate::execution::Dtype::Float32,
            shape: vec![2, 4, draft_depth],
            strides: vec![4 * draft_depth, draft_depth, 1],
        });
        let mut peer_conf = rank0.clone();
        peer_conf.graphs[spec_idx].confidence_width = draft_depth;
        let err = validate_dp_ep_rank_manifests(
            &config,
            &[rank0.clone(), peer_conf, rank0.clone(), rank0.clone()],
        )
        .expect_err("mismatched confidence_width must fail cross-rank parity");
        assert!(
            err.to_string().contains("differs from rank 0"),
            "unexpected confidence_width parity error: {err}"
        );

        // 3. prefill_capacity mismatch across ranks on a Mixed graph.
        let prefill_row_addr = rank0
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap_or(0x10000)
            .next_multiple_of(64);
        rank0.buffers.push(crate::execution::BufferDescriptor {
            name: "prefill_row".into(),
            address: prefill_row_addr,
            nbytes: 4,
            dtype: crate::execution::Dtype::Int32,
            shape: vec![1],
            strides: vec![1],
        });
        let prefill_row_offset = rank0.input_frame_bytes.next_multiple_of(4);
        rank0.input_frame_bytes = prefill_row_offset + 8;
        let mut mixed0 = rank0.graphs[spec_idx].clone();
        mixed0.handle = rank0.graphs.iter().map(|g| g.handle).max().unwrap_or(0) + 1;
        mixed0.name = "mixed_b2_w8_p64".into();
        mixed0.kind = GraphKind::Mixed;
        mixed0.batch_capacity = 2;
        mixed0.token_capacity = 8;
        mixed0.prefill_capacity = 64;
        mixed0.packed_token_capacity = 0;
        mixed0.draft_tokens = 0;
        mixed0.input_bindings.push(crate::execution::InputBinding {
            buffer_name: "prefill_row".into(),
            host_offset: prefill_row_offset,
            nbytes: 4,
        });
        let mut mixed_sem = config.contract.graph(&rank0.graphs[spec_idx].name).unwrap().clone();
        mixed_sem.graph = mixed0.name.clone();
        mixed_sem.kind = crate::model::contract::GraphOperation::Mixed;
        config.contract.graphs.push(mixed_sem);
        let mut peer_prefill = rank0.clone();
        rank0.graphs.push(mixed0.clone());
        mixed0.prefill_capacity = 128;
        peer_prefill.graphs.push(mixed0);
        let err = validate_dp_ep_rank_manifests(
            &config,
            &[rank0.clone(), peer_prefill, rank0.clone(), rank0.clone()],
        )
        .expect_err("mismatched prefill_capacity must fail cross-rank parity");
        assert!(
            err.to_string().contains("differs from rank 0"),
            "unexpected prefill_capacity parity error: {err}"
        );
    }

    #[test]
    fn best_speculative_graph_filters_intermediate_and_falls_back_when_batch_lacks_fixed() {
        let make_spec = |index: usize, batch: usize, width: usize| DpEpGraphInfo {
            index,
            kind: GraphKind::Speculative,
            collective_class: if width > 1 {
                crate::execution::CollectiveClass::DraftAndMain
            } else {
                crate::execution::CollectiveClass::FullMainOnly
            },
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: batch * width,
            prefill_capacity: 0,
            confidence_width: 0,
            draft_tokens: width.saturating_sub(1),
            effective_tokens: batch * width,
            single_strip: true,
            packed_prefill: false,
            is_narrow: false,
        };
        let catalog = DpEpCatalog {
            world_size: 4,
            ep_hetero_recv_tokens: 1024,
            ep_max_local_tokens: 1024,
            dp_ep_narrow_max_fleet_concurrency: 0,
            graphs: vec![
                make_spec(0, 1, 1),
                make_spec(1, 1, 2),
                make_spec(2, 1, 4),
                make_spec(3, 8, 1),
            ],
            wide_indices: vec![0, 1, 2, 3],
            narrow_indices: vec![],
            zero_live_full_main: Some(0),
            zero_live_encoder: None,
            has_standalone_packed_prefill: false,
            single_prefill_indices: vec![],
            single_terminal_prefill_indices: vec![],
            packed_prefill_indices: vec![],
            packed_terminal_prefill_indices: vec![],
            decode_indices: vec![],
            speculative_indices: vec![0, 1, 2, 3],
            width_one_speculative_indices: vec![0, 3],
        };
        // With fixed_width = Some(4), batch 1 suppresses widths 1 and 2 in favor of width 4.
        assert_eq!(best_speculative_graph(&catalog, 1, 1, Some(4)), Some(2));
        assert_eq!(best_speculative_graph(&catalog, 1, 2, Some(4)), Some(2));
        assert_eq!(best_speculative_graph(&catalog, 1, 4, Some(4)), Some(2));
        // Batch 8 has no width-4 graph, so width 1 remains eligible (matching scheduler.rs:1250).
        assert_eq!(best_speculative_graph(&catalog, 8, 1, Some(4)), Some(3));
        assert_eq!(best_speculative_graph(&catalog, 8, 4, Some(4)), Some(3));
        // Adaptive mode (fixed_width = None) selects the tightest covering width.
        assert_eq!(best_speculative_graph(&catalog, 1, 1, None), Some(0));
        assert_eq!(best_speculative_graph(&catalog, 1, 2, None), Some(1));
    }

    #[test]
    fn dp4_ep4_fleet_metrics_delta_handles_noop_increment_decrement_and_oob() {
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(256, 64, 0, 8));
        let fleet = DpEpFleetMetrics::new(metrics.clone(), 4);
        let r0 = SchedulerStats {
            cache_lookups: 5,
            cache_hits: 3,
            reused_tokens: 120,
            active_requests: 2,
            free_pages: 40,
            ..Default::default()
        };
        let r2 = SchedulerStats {
            cache_lookups: 4,
            cache_hits: 4,
            reused_tokens: 200,
            active_requests: 1,
            free_pages: 55,
            ..Default::default()
        };
        fleet.update(0, r0, 3);
        // Repeating identical stats is a clean no-op without doubling totals.
        fleet.update(0, r0, 3);
        fleet.update(2, r2, 1);
        // Out-of-range rank updates are safely ignored.
        fleet.update(9, r2, 7);
        let snap = metrics.snapshot(true);
        assert_eq!(snap.active, 3);
        assert_eq!(snap.pending, 4);
        assert_eq!(snap.free_pages, 95);

        let r0_next = SchedulerStats {
            cache_lookups: 6,
            cache_hits: 4,
            reused_tokens: 184,
            active_requests: 1,
            free_pages: 52,
            ..Default::default()
        };
        fleet.update(0, r0_next, 0);
        let snap2 = metrics.snapshot(true);
        assert_eq!(snap2.active, 2);
        assert_eq!(snap2.pending, 1);
        assert_eq!(snap2.free_pages, 107);

        fleet.update(0, SchedulerStats::default(), 0);
        fleet.update(2, SchedulerStats::default(), 0);
        let snap3 = metrics.snapshot(true);
        assert_eq!(snap3.active, 0);
        assert_eq!(snap3.pending, 0);
        assert_eq!(snap3.free_pages, 0);
    }

    #[test]
    fn dp4_ep4_rank_fails_closed_when_async_transfer_faults() {
        let (config, mut rank0_manifest, frontend) = dp_ep_test_config_and_manifest();
        let mut peer_manifest = rank0_manifest.clone();
        let faulted = Arc::new(AtomicBool::new(true));
        let peer_faulted = faulted.clone();
        rank0_manifest.async_transfers = Some(crate::execution::AsyncTransferHealth(Arc::new(
            || Ok(()),
        )));
        peer_manifest.async_transfers = Some(crate::execution::AsyncTransferHealth(Arc::new(
            move || {
                if peer_faulted.load(Ordering::Acquire) {
                    Err(Error::execution(
                        ExecutionError::Worker,
                        "async transfer channel 'experts' on rank 1 faulted: IoFailure",
                    ))
                } else {
                    Ok(())
                }
            },
        )));
        let peers = RankPeers::Threads(vec![peer_manifest]);
        let health = collect_async_transfer_health(&rank0_manifest, Some(&peers));
        assert_eq!(health.len(), 2);

        let mut metrics = super::super::super::metrics::Metrics::new(256, 64, 0, 8);
        metrics.async_transfer_health = health;
        let metrics = Arc::new(metrics);
        let fleet = DpEpFleetMetrics::new(metrics.clone(), 4);
        let catalog = DpEpCatalog::from_manifest(&rank0_manifest, config.parallelism).unwrap();
        let coordinator = DpEpCoordinator::new(catalog);
        let scheduler =
            configure_scheduler(&config, &rank0_manifest, PolicyConfig::default()).unwrap();
        let stop = AtomicBool::new(false);
        let (_tx, rx) = mpsc::channel();
        let mut worker = Worker::new(&config, &frontend, &stop, &metrics, scheduler, rx, 4);
        let fabric = Arc::new(MockEpFabric::new(4, 0));
        let mut backend = MockRankBackend::new(0, rank0_manifest, &config, fabric, Vec::new());

        let err = run_dp_ep_rank(0, &mut worker, &mut backend, &coordinator, &fleet)
            .expect_err("DP-EP rank loop must fail closed when a peer AsyncTransfer channel faults");
        assert!(err.to_string().contains("IoFailure"), "{err}");
        assert_eq!(backend.next_fence, 1, "no graph submission may occur after a channel fault");
    }

    #[test]
    fn dp4_ep4_undrained_shutdown_clears_rank_pending_while_preserving_slot_gauges() {
        struct ShutdownBackend {
            outstanding: usize,
            abandoned: bool,
            closed: bool,
        }

        impl StartupBackend for ShutdownBackend {
            fn referenced_tuning_graphs(&self) -> Vec<usize> {
                Vec::new()
            }
            fn run_tuning_graph(&mut self, _index: usize) -> Result<()> {
                Ok(())
            }
            fn finish_startup(&mut self) -> Result<()> {
                Ok(())
            }
            fn outstanding(&self) -> usize {
                self.outstanding
            }
            fn close(&mut self) -> Shutdown {
                self.closed = true;
                Shutdown {
                    drained: true,
                    error: None,
                }
            }
            fn abandon(&mut self, error: Error) -> Shutdown {
                self.abandoned = true;
                Shutdown {
                    drained: false,
                    error: Some(error),
                }
            }
        }

        let (config, manifest, frontend) = dp_ep_test_config_and_manifest();
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = DpEpCoordinator::new(catalog);
        let abort_err = Error::execution(ExecutionError::Worker, "injected peer abort");
        coordinator.abort(abort_err.clone());

        let metrics = Arc::new(super::super::super::metrics::Metrics::new(256, 64, 0, 8));
        let fleet = DpEpFleetMetrics::new(metrics.clone(), 4);
        let r0_stats = SchedulerStats {
            active_requests: 2,
            free_pages: 40,
            ..Default::default()
        };
        let r1_stats = SchedulerStats {
            active_requests: 1,
            free_pages: 55,
            ..Default::default()
        };
        fleet.update(0, r0_stats, 3);
        fleet.update(1, r1_stats, 2);

        let stop = AtomicBool::new(false);
        let (_tx0, rx0) = mpsc::channel();
        let mut worker0 = Worker::new(
            &config,
            &frontend,
            &stop,
            &metrics,
            configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap(),
            rx0,
            4,
        );
        let mut exec0 = ShutdownBackend {
            outstanding: 1,
            abandoned: false,
            closed: false,
        };
        let shutdown0 = finalize_dp_ep_rank_shutdown(
            0,
            &mut worker0,
            &mut exec0,
            &coordinator,
            &fleet,
            Some(abort_err.clone()),
        );
        assert!(exec0.abandoned);
        assert!(!shutdown0.drained);
        let snap0 = metrics.snapshot(true);
        assert_eq!(snap0.pending, 2, "abandoned rank 0 pending count must be cleared");
        assert_eq!(
            snap0.active, 3,
            "unreleased active_requests gauge must stay intact when drained == false"
        );
        assert_eq!(
            snap0.free_pages, 95,
            "unreleased free_pages gauge must stay intact when drained == false"
        );

        let (_tx1, rx1) = mpsc::channel();
        let mut worker1 = Worker::new(
            &config,
            &frontend,
            &stop,
            &metrics,
            configure_scheduler(&config, &manifest, PolicyConfig::default()).unwrap(),
            rx1,
            4,
        );
        let mut exec1 = ShutdownBackend {
            outstanding: 0,
            abandoned: false,
            closed: false,
        };
        let shutdown1 = finalize_dp_ep_rank_shutdown(
            1,
            &mut worker1,
            &mut exec1,
            &coordinator,
            &fleet,
            None,
        );
        assert!(exec1.closed);
        assert!(shutdown1.drained);
        let snap1 = metrics.snapshot(true);
        assert_eq!(snap1.pending, 0, "drained rank 1 must clear pending without underflow");
        assert_eq!(
            snap1.active, 2,
            "rank 1's released active_requests gauge should update while rank 0 stays intact"
        );

        // Redundant and out-of-range clears remain no-ops without underflow.
        fleet.clear_pending(0);
        fleet.clear_pending(99);
        assert_eq!(metrics.snapshot(true).pending, 0);
    }
}
