/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native HTTP admission, bounded generation streams and direct graph scheduling.

mod config;
mod dashboard;
mod http;
mod inference;
mod listener;
mod latency;
pub use latency::FirstResponseSnapshot;
mod metrics;
mod models;
mod observation;
pub(crate) mod output;
mod logprobs;
mod protocol;
mod request;
pub use request::{PreparedRequest, prepare as prepare_request};
mod runtime;
mod split_speculative;
mod stops;
#[cfg(all(feature = "runtime-core", feature = "test-tools"))]
pub mod trace_sim;
mod websocket;
#[cfg(feature = "runtime-core")]
mod session;
#[cfg(feature = "runtime-core")]
pub use session::{LoadedSession, ServingSession};
pub(crate) mod token_spans;
pub use config::Bootstrap;
#[cfg(feature = "runtime-core")]
pub(crate) use config::{PreloadedFrontend, preload_frontend};
pub use dashboard::view;
pub use metrics::Snapshot;
pub use runtime::{Generation, GenerationEvent, ModelRuntime, Prompt, SleepReport, WakeReport};
pub use crate::execution::{
    CacheResetReport, PersistentWorkerSnapshot, SleepController, SleepLevel, SleepOutcome,
    SleepStatus, WakeOutcome, WorkerState,
};

/// Read-only JSON payload served by `GET /v1/worker`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WorkerTelemetryResponse {
    pub name: String,
    pub worker_sm_count: u32,
    pub state: WorkerState,
    pub counters: Vec<u64>,
    pub uptime_secs: f64,
    pub timestamp_ms: u64,
}

impl WorkerTelemetryResponse {
    pub fn from_snapshot(
        snapshot: PersistentWorkerSnapshot,
        uptime: Duration,
        now: SystemTime,
    ) -> Self {
        let timestamp_ms = now
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        Self {
            name: snapshot.name,
            worker_sm_count: snapshot.worker_sm_count,
            state: snapshot.state,
            counters: snapshot.counters,
            uptime_secs: uptime.as_secs_f64(),
            timestamp_ms,
        }
    }

    pub fn snapshot(&self) -> PersistentWorkerSnapshot {
        PersistentWorkerSnapshot {
            name: self.name.clone(),
            worker_sm_count: self.worker_sm_count,
            state: self.state,
            counters: self.counters.clone(),
        }
    }
}

pub fn restore_terminal_for_exit() {
    dashboard::restore_for_exit();
}

use crate::{
    AdmissionError, Error, ExecutionError, Failure, Result, Shutdown,
    execution::ExecutionManifest,
    frontend::{Frontend, images::ImageProcessor},
    model::ModelConfig,
};
use axum::{
    Extension, Json, Router,
    extract::{DefaultBodyLimit, Request, State},
    handler::Handler,
    http::{HeaderMap, StatusCode, Uri, header},
    middleware::{self, Next},
    response::{IntoResponse, Response, Sse, sse::KeepAlive},
    routing::{MethodRouter, get, post},
};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    convert::Infallible,
    net::SocketAddr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot, watch};

pub struct ServerConfig {
    /// Write operational diagnostics to stderr for command-line callers.
    pub log_to_stderr: bool,
    pub bind: SocketAddr,
    pub queue_capacity: usize,
    /// Minimum event capacity; each response also reserves its complete output budget.
    pub event_capacity: usize,
    pub frontend_workers: usize,
    pub max_body_bytes: usize,
    /// Serving key; Messages also accepts `x-api-key`. `/health` and `/metrics`
    /// are unauthenticated.
    pub api_key: Option<String>,
    /// Names requests may use for the model in addition to its identifier.
    pub served_names: Vec<String>,
    /// Default reasoning-token cap for conversational requests without a budget.
    pub thinking_token_budget: Option<u32>,
    /// Setting that raises the per-request context, appended to context rejections.
    pub context_hint: String,
    /// Setting that raises request or page capacity, appended to capacity rejections.
    pub capacity_hint: String,
    pub scheduling_policy: crate::scheduler::PolicyConfig,
    /// Optional directory or file path for persisted hardware step-curve caching (`--cost-cache-path`).
    pub cost_cache_path: Option<std::path::PathBuf>,
}
impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            log_to_stderr: true,
            bind: "127.0.0.1:8000".parse().unwrap(),
            queue_capacity: 16,
            event_capacity: 128,
            frontend_workers: 2,
            max_body_bytes: 32 * 1024 * 1024,
            api_key: None,
            served_names: Vec::new(),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            scheduling_policy: crate::scheduler::PolicyConfig::default(),
            cost_cache_path: None,
        }
    }
}
const GENERATED_WINDOW: Duration = Duration::from_secs(60);
const GENERATED_SAMPLE_PERIOD: Duration = Duration::from_secs(5);
struct HttpState {
    first_response: Arc<latency::FirstResponseSamples>,
    log_to_stderr: bool,
    model: Arc<ModelRuntime>,
    frontend: Arc<Frontend>,
    images: Option<Arc<ImageProcessor>>,
    grammar: Arc<crate::grammar::GrammarCompiler>,
    frontend_slots: Arc<Semaphore>,
    ingress_slots: Arc<Semaphore>,
    max_body_bytes: usize,
    frontend_capacity: usize,
    ingress_capacity: usize,
    /// Keeps request and tool-call IDs unique across restarts and hosts.
    run: u64,
    ids: AtomicU64,
    api_key: Option<String>,
    thinking_token_budget: Option<u32>,
    context_hint: String,
    capacity_hint: String,
    response_model: String,
    started: Instant,
    generated: Mutex<VecDeque<(Instant, u64)>>,
    prefix_cache: Mutex<http::RenderedPrefixCache>,
    accepting: Mutex<bool>,
    /// True only when `sleep_handler` paused admission, so `wake_up_handler` never overrides
    /// an explicit operator `Server::pause_admission()`.
    sleep_paused_admission: AtomicBool,
    shutdown_tx: watch::Sender<bool>,
    admin_lock: Arc<tokio::sync::Mutex<()>>,
}
/// Distinguishes one server start from another; the standard hasher's keys are random.
fn run_id() -> u64 {
    use std::hash::BuildHasher;
    std::collections::hash_map::RandomState::new().hash_one(0u8)
}

impl HttpState {
    /// Records the generated-token counter, retaining one sample at or before the window start.
    fn sample_generated(&self) {
        let now = Instant::now();
        let tokens = self.model.metrics().snapshot(false).generated_tokens;
        let mut samples = self.generated.lock().unwrap_or_else(|e| e.into_inner());
        samples.push_back((now, tokens));
        while samples.len() > 2 && now.duration_since(samples[1].0) >= GENERATED_WINDOW {
            samples.pop_front();
        }
    }

    fn generated_last_minute(&self) -> u64 {
        let samples = self.generated.lock().unwrap_or_else(|e| e.into_inner());
        match (samples.front(), samples.back()) {
            (Some(first), Some(last)) => last.1.saturating_sub(first.1),
            _ => 0,
        }
    }
}

pub struct Server {
    address: SocketAddr,
    model: Arc<ModelRuntime>,
    control: Mutex<HttpControl>,
    shutdown: Mutex<Option<Shutdown>>,
    dashboard: Mutex<Option<dashboard::Dashboard>>,
    state: Arc<HttpState>,
    http_alive: Arc<AtomicBool>,
}

/// Serving state and bounded HTTP metrics sampled without querying the GPU.
#[derive(Clone, Debug)]
pub struct ServerSnapshot {
    pub first_response: FirstResponseSnapshot,
    pub session_id: u64,
    pub sampled_at_ns: u64,
    pub uptime: Duration,
    pub healthy: bool,
    pub ready: bool,
    pub accepting: bool,
    pub ingress_active: usize,
    pub ingress_capacity: usize,
    pub frontend_active: usize,
    pub frontend_capacity: usize,
    pub model: Snapshot,
}
struct HttpControl {
    stop: Option<oneshot::Sender<()>>,
    thread: Option<JoinHandle<Result<()>>>,
}

/// Readiness must disappear before HTTP runtime cleanup can wait on other work.
struct HttpLifetime(Arc<AtomicBool>);
impl Drop for HttpLifetime {
    fn drop(&mut self) { self.0.store(false, Ordering::Release); }
}

#[derive(Debug)]
pub struct StartFailure {
    pub message: Error,
    pub drained: bool,
}
impl From<Error> for StartFailure {
    fn from(message: Error) -> Self {
        Self {
            message,
            drained: true,
        }
    }
}
impl From<&str> for StartFailure {
    fn from(message: &str) -> Self {
        Error::from(message).into()
    }
}
impl Server {
    /// # Safety
    /// The caller owns stable, exclusive prepared resources until close confirms
    /// both CUDA streams drained. No Python code runs on either native worker.
    pub unsafe fn start(
        manifest: ExecutionManifest,
        model: ModelConfig,
        frontend: Frontend,
        images: Option<ImageProcessor>,
        config: ServerConfig,
        peers: Option<crate::execution::RankPeers>,
    ) -> std::result::Result<Self, StartFailure> {
        if model.contract.vision.enabled() != images.is_some() {
            return Err("image processor must match prepared vision capabilities".into());
        }
        if !(1..=crate::execution::REQUEST_LANES).contains(&config.frontend_workers)
            || config.max_body_bytes == 0
            || config.max_body_bytes > 256 * 1024 * 1024
        {
            return Err("invalid HTTP admission limits".into());
        }
        let delimiters =
            crate::model::reasoning_delimiter_tokens(&frontend, &model.contract.frontend)?;
        config.validate_thinking_budget(&frontend, &model)?;
        let grammar = Arc::new(crate::grammar::GrammarCompiler::new(
            frontend.tokenizer(),
            model.contract.vocabulary,
            &model.eos_token_ids,
            &delimiters,
        )?);
        let active_fleet_slots = model
            .limits
            .max_active
            .saturating_mul(model.parallelism.world_size());
        let world_size = model.parallelism.world_size();
        let ingress_capacity = http_ingress_capacity(
            config.queue_capacity,
            model.limits.max_active,
            model.parallelism,
        )?;
        let max_encode_threads = config
            .frontend_workers
            .min(frontend.max_encode_threads());
        let frontend = Arc::new(frontend.with_max_encode_threads(max_encode_threads));
        // SAFETY: The caller grants exclusive graph/storage access and retains
        // their owners until drain. This server propagates that obligation to the
        // model worker and reports uncertain drain through StartFailure or close.
        let model = Arc::new(unsafe {
            ModelRuntime::start_retaining_drain_with_cost_cache(
                manifest,
                model,
                config.queue_capacity,
                config.event_capacity,
                frontend.clone(),
                peers,
                config.scheduling_policy,
                config.log_to_stderr,
                config.cost_cache_path.clone(),
            )?
        });
        let (shutdown_watch_tx, _) = watch::channel(false);
        let state = Arc::new(HttpState {
            first_response: Arc::new(latency::FirstResponseSamples::default()),
            log_to_stderr: config.log_to_stderr,
            model: model.clone(),
            frontend,
            images: images.map(Arc::new),
            grammar,
            frontend_slots: Arc::new(Semaphore::new(config.frontend_workers)),
            ingress_slots: Arc::new(Semaphore::new(ingress_capacity)),
            max_body_bytes: config.max_body_bytes,
            frontend_capacity: config.frontend_workers,
            ingress_capacity,
            run: run_id(),
            ids: AtomicU64::new(1),
            api_key: config.api_key.clone(),
            thinking_token_budget: config.thinking_token_budget,
            context_hint: config.context_hint.clone(),
            capacity_hint: config.capacity_hint.clone(),
            response_model: models::response_name(model.config(), &config.served_names).to_owned(),
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            prefix_cache: Mutex::new(http::RenderedPrefixCache::for_fleet_slots(
                active_fleet_slots,
            )),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
            shutdown_tx: shutdown_watch_tx,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        });
        let server_state = state.clone();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let runtime_model = model.clone();
        let http_alive = Arc::new(AtomicBool::new(false));
        let worker_alive = http_alive.clone();
        let http_workers = http_worker_threads(
            std::thread::available_parallelism().map_or(4, |n| n.get()),
            active_fleet_slots,
            world_size,
        );
        let thread = match thread::Builder::new()
            .name("flare-http".into())
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(http_workers)
                    .enable_all()
                    .build()
                    .map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(format!("cannot create HTTP runtime: {error}"), error))))?;
                runtime.block_on(async move {
                    let _lifetime = HttpLifetime(worker_alive.clone());
                    let shutdown_state = state.clone();
                    let sampler = state.clone();
                    tokio::spawn(async move {
                        let mut ticks = tokio::time::interval(GENERATED_SAMPLE_PERIOD);
                        loop {
                            ticks.tick().await;
                            sampler.sample_generated();
                        }
                    });
                    let max_connections = match preflight_http_open_files(ingress_capacity) {
                        Ok(limit) => limit,
                        Err(error) => {
                            let _ = ready_tx.send(Err(error.clone()));
                            return Err(error);
                        }
                    };
                    let desired_connections = desired_http_connections(ingress_capacity);
                    if max_connections < desired_connections && config.log_to_stderr {
                        eprintln!(
                            "flare: clamping HTTP max_connections from {desired_connections} to {max_connections} to fit process open-file limit"
                        );
                    }
                    let router = router(state, &config.served_names, config.max_body_bytes);
                    let backlog = listener::tcp_listen_backlog(ingress_capacity);
                    let listener = match listener::bind_tcp_listener(config.bind, backlog) {
                        Ok(listener) => listener,
                        Err(error) => {
                            let error = Error::Execution(ExecutionError::Worker(Failure::caused_by(format!("cannot bind HTTP listener: {error}"), error)));
                            let _ = ready_tx.send(Err(error.clone()));
                            return Err(error);
                        }
                    };
                    let address = listener.local_addr().map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error))))?;
                    let listener = listener::HttpListener::with_limits(
                        listener,
                        config.log_to_stderr,
                        max_connections,
                    );
                    worker_alive.store(true, Ordering::Release);
                    let _ = ready_tx.send(Ok(address));
                    let (drain_tx, drain_rx) = oneshot::channel();
                    let mut serving = tokio::spawn(async move {
                        axum::serve(listener, router)
                            .with_graceful_shutdown(async {
                                let _ = drain_rx.await;
                            })
                            .await
                    });
                    tokio::select! {
                        result=&mut serving=>{runtime_model.request_stop();return result.map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error))))?.map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error))));},
                        _=shutdown_rx=>{}
                    }
                    shutdown_state.frontend_slots.close();
                    shutdown_state.ingress_slots.close();
                    let _ = shutdown_state.shutdown_tx.send(true);
                    let _ = drain_tx.send(());
                    match tokio::time::timeout(Duration::from_secs(5), &mut serving).await {
                        Ok(result) => result
                            .map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error))))?
                            .map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error)))),
                        Err(_) => {
                            serving.abort();
                            let _ = serving.await;
                            Ok(())
                        }
                    }
                })
            }) {
            Ok(thread) => thread,
            Err(error) => {
                let shutdown = model.close();
                return Err(StartFailure {
                    message: Error::Execution(ExecutionError::Worker(Failure::caused_by(format!("cannot start HTTP thread: {error}"), error))),
                    drained: shutdown.drained,
                });
            }
        };
        match ready_rx.recv() {
            Ok(Ok(address)) => Ok(Self {
                address,
                model,
                control: Mutex::new(HttpControl {
                    stop: Some(shutdown_tx),
                    thread: Some(thread),
                }),
                shutdown: Mutex::new(None),
                dashboard: Mutex::new(None),
                state: server_state,
                http_alive,
            }),
            result => {
                let returned = thread.join().ok().and_then(Result::err);
                let shutdown = model.close();
                Err(StartFailure {
                    message: match result {
                        Ok(Err(error)) => error,
                        Err(disconnected) => readiness_failure(
                            "HTTP thread exited before readiness",
                            disconnected,
                            returned,
                        ),
                        Ok(Ok(_)) => unreachable!("ready success handled above"),
                    },
                    drained: shutdown.drained,
                })
            }
        }
    }
    pub fn address(&self) -> SocketAddr {
        self.address
    }
    /// Whether the authenticated routes require the serving key.
    pub fn requires_api_key(&self) -> bool {
        self.state.api_key.is_some()
    }
    /// Both the HTTP serving loop and the native model worker remain live.
    pub fn healthy(&self) -> bool {
        self.http_alive.load(Ordering::Acquire) && self.model.healthy()
    }
    /// Lock-free telemetry snapshot from the core's persistent worker, when present.
    pub fn persistent_worker_snapshot(&self) -> Option<PersistentWorkerSnapshot> {
        self.model.persistent_worker_snapshot()
    }
    /// Attach lock-free `AsyncTransfer` channel handles for Prometheus telemetry reporting.
    #[cfg(feature = "runtime-core")]
    pub fn attach_async_transfers(
        &self,
        channels: Vec<Arc<crate::async_transfer::AsyncTransferRuntime>>,
    ) {
        self.model.attach_async_transfers(channels);
    }
    /// Attach a VMM sleep/wake controller owned by the loaded model.
    pub fn attach_sleep_controller(&self, controller: Arc<dyn SleepController>) {
        self.model.attach_sleep_controller(controller);
    }
    /// Current VMM sleep state.
    pub fn sleep_status(&self) -> SleepStatus {
        self.model.sleep_status()
    }
    /// Evict all unpinned GPU prefix-cache checkpoints and notify any attached host store.
    pub fn reset_cache(&self) -> Result<CacheResetReport> {
        self.model.reset_cache()
    }
    pub fn snapshot(&self) -> ServerSnapshot {
        let accepting = *self.state.accepting.lock().unwrap_or_else(|e| e.into_inner());
        let healthy = self.healthy();
        ServerSnapshot {
            first_response: self.state.first_response.snapshot(),
            session_id: self.state.run,
            sampled_at_ns: observation::monotonic_ns(),
            uptime: self.state.started.elapsed(),
            healthy,
            ready: healthy && accepting && !self.state.ingress_slots.is_closed(),
            accepting,
            ingress_active: self.state.ingress_capacity.saturating_sub(self.state.ingress_slots.available_permits()),
            ingress_capacity: self.state.ingress_capacity,
            frontend_active: self.state.frontend_capacity.saturating_sub(self.state.frontend_slots.available_permits()),
            frontend_capacity: self.state.frontend_capacity,
            model: self.model.metrics().snapshot(self.model.config().has_learned_drafts()),
        }
    }
    /// Rejects subsequent HTTP generation requests while admitted responses finish.
    pub fn pause_admission(&self) {
        let mut accepting = self.state.accepting.lock().unwrap_or_else(|e| e.into_inner());
        self.state
            .sleep_paused_admission
            .store(false, Ordering::Release);
        *accepting = false;
    }
    pub fn resume_admission(&self) {
        let mut accepting = self.state.accepting.lock().unwrap_or_else(|e| e.into_inner());
        if !self.healthy() || self.state.ingress_slots.is_closed() {
            self.state
                .sleep_paused_admission
                .store(false, Ordering::Release);
            return;
        }
        if self.model.sleep_or_transitioning() {
            // Defer reopening HTTP admission until the sleep lifecycle returns to awake.
            self.state
                .sleep_paused_admission
                .store(true, Ordering::Release);
            return;
        }
        self.state
            .sleep_paused_admission
            .store(false, Ordering::Release);
        *accepting = true;
    }
    /// Waits for HTTP preparation and response owners after admission is paused.
    /// A timed-out wait leaves the server paused and permits resuming admission.
    pub fn wait_for_requests(&self, timeout: Duration) -> bool {
        let started = Instant::now();
        loop {
            match ingress_drain_poll(&self.state) {
                Some(true) => return true,
                None => return false,
                Some(false) => {}
            }
            if !self.healthy() || started.elapsed() >= timeout {
                return false;
            }
            thread::sleep(Duration::from_millis(10).min(timeout.saturating_sub(started.elapsed())));
        }
    }
    pub fn wait(&self, timeout: Duration) -> bool {
        self.model.wait(timeout) && self.healthy()
    }
    pub fn start_dashboard(&self) -> std::io::Result<bool> {
        let _control = self.control.lock().unwrap_or_else(|e| e.into_inner());
        let mut dashboard = self.dashboard.lock().unwrap_or_else(|e| e.into_inner());
        if dashboard.is_none() && self.healthy() {
            *dashboard = dashboard::Dashboard::start(
                self.model.metrics_handle(),
                format!("{} · {}", self.model.config().model_id, self.address),
                self.model.config().has_learned_drafts(),
            )?;
        }
        Ok(dashboard.is_some())
    }
    pub fn stop_dashboard(&self) {
        self.dashboard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
    }
    pub fn close(&self) -> Shutdown {
        let mut control = self.control.lock().unwrap_or_else(|e| e.into_inner());
        self.stop_dashboard();
        if let Some(shutdown) = self
            .shutdown
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return shutdown;
        }
        {
            let mut accepting = self.state.accepting.lock().unwrap_or_else(|e| e.into_inner());
            *accepting = false;
            // Closing retains admitted permits but permanently prevents resume,
            // before the HTTP worker can observe its shutdown signal.
            self.state.ingress_slots.close();
            let _ = self.state.shutdown_tx.send(true);
        }
        if let Some(stop) = control.stop.take() {
            let _ = stop.send(());
        }
        let mut http_error = None;
        if let Some(thread) = control.thread.take() {
            match thread.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    http_error = Some(error);
                }
                Err(_) => {
                    http_error = Some(Error::execution(
                        ExecutionError::Worker,
                        "HTTP thread panicked",
                    ));
                }
            }
        }
        let mut shutdown = self.model.close();
        if shutdown.error.is_none() { shutdown.error = http_error; }
        *self.shutdown.lock().unwrap_or_else(|e| e.into_inner()) = Some(shutdown.clone());
        shutdown
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        self.close();
    }
}

/// Routes generation and model discovery behind API-key authentication; health
/// and metrics expose no request content and stay unauthenticated.
fn router(state: Arc<HttpState>, served_names: &[String], max_body_bytes: usize) -> Router {
    Router::new()
        .merge(models::router(
            state.model.config(),
            served_names,
            state.thinking_token_budget,
        ))
        .route("/v1/chat/completions", post(http::generate).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route("/v1/completions", post(http::generate).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route("/v1/messages", post(http::generate).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route("/v1/messages/count_tokens", post(http::generate).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route(
            "/v1/responses",
            MethodRouter::new()
                .post(http::generate.layer(middleware::from_fn_with_state(state.clone(), admit_http)))
                .get(websocket::responses_websocket),
        )
        .route("/v1/systemone", post(protocol::decisions::generate).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route("/v1/decisions", post(protocol::decisions::generate).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route("/v1/sleep", get(sleep_status_handler).post(sleep_handler))
        .route("/v1/wake_up", post(wake_up_handler))
        .route("/v1/cache/reset", post(cache_reset_handler))
        .route_layer(middleware::from_fn_with_state(state.clone(), authorize))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/worker", get(worker_telemetry))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .with_state(state)
}

async fn health(State(state): State<Arc<HttpState>>) -> Response {
    if !state.model.healthy() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    let sleep = state.model.sleep_status();
    if sleep.is_sleeping {
        Json(json!({"status": "sleeping", "level": sleep.level})).into_response()
    } else {
        Json(json!({"status": "ok"})).into_response()
    }
}

const DEFAULT_SLEEP_TIMEOUT_SECS: u64 = 30;
const MAX_SLEEP_TIMEOUT_SECS: u64 = 3600;

#[derive(serde::Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct SleepRequestBody {
    level: Option<u8>,
    timeout_seconds: Option<u64>,
}

fn parse_sleep_params(
    query: Option<&str>,
    body: &[u8],
) -> std::result::Result<(SleepLevel, Duration), String> {
    let mut query_level: Option<u8> = None;
    let mut query_timeout: Option<u64> = None;
    if let Some(query) = query {
        for pair in query.split('&').filter(|s| !s.is_empty()) {
            let (key, val) = pair
                .split_once('=')
                .ok_or_else(|| format!("malformed query parameter {pair:?}"))?;
            match key {
                "level" => {
                    let parsed = val
                        .parse::<u8>()
                        .map_err(|_| format!("invalid sleep level {val:?}"))?;
                    query_level = Some(parsed);
                }
                "timeout_seconds" => {
                    let parsed = val
                        .parse::<u64>()
                        .map_err(|_| format!("invalid timeout_seconds {val:?}"))?;
                    query_timeout = Some(parsed);
                }
                other => return Err(format!("unknown query parameter {other:?}")),
            }
        }
    }
    let body_req: SleepRequestBody = if body.iter().all(u8::is_ascii_whitespace) {
        SleepRequestBody::default()
    } else {
        serde_json::from_slice(body).map_err(|e| format!("invalid JSON body: {e}"))?
    };
    if let (Some(q), Some(b)) = (query_level, body_req.level)
        && q != b
    {
        return Err(format!(
            "conflicting sleep level between query ({q}) and body ({b})"
        ));
    }
    if let (Some(q), Some(b)) = (query_timeout, body_req.timeout_seconds)
        && q != b
    {
        return Err(format!(
            "conflicting timeout_seconds between query ({q}) and body ({b})"
        ));
    }
    let raw_level = query_level.or(body_req.level).unwrap_or(1);
    let level = SleepLevel::from_u8(raw_level).map_err(|e| e.to_string())?;
    let timeout_secs = query_timeout
        .or(body_req.timeout_seconds)
        .unwrap_or(DEFAULT_SLEEP_TIMEOUT_SECS);
    if !(1..=MAX_SLEEP_TIMEOUT_SECS).contains(&timeout_secs) {
        return Err(format!(
            "timeout_seconds must be between 1 and {MAX_SLEEP_TIMEOUT_SECS}"
        ));
    }
    Ok((level, Duration::from_secs(timeout_secs)))
}

/// Poll whether paused HTTP ingress has drained:
/// - `None`: admission was resumed while waiting (abort drain).
/// - `Some(true)`: all ingress permits are free.
/// - `Some(false)`: at least one HTTP generation request is still active.
fn ingress_drain_poll(state: &HttpState) -> Option<bool> {
    let accepting = state.accepting.lock().unwrap_or_else(|e| e.into_inner());
    if *accepting {
        return None;
    }
    Some(state.ingress_slots.available_permits() == state.ingress_capacity)
}

async fn wait_for_ingress_drain(state: &HttpState, timeout: Duration) -> bool {
    let started = Instant::now();
    loop {
        match ingress_drain_poll(state) {
            Some(true) => return true,
            None => return false,
            Some(false) => {}
        }
        if !state.model.healthy() || started.elapsed() >= timeout {
            return false;
        }
        let remaining = timeout.saturating_sub(started.elapsed());
        tokio::time::sleep(Duration::from_millis(10).min(remaining)).await;
    }
}

fn restore_sleep_paused_admission(state: &HttpState) {
    let mut accepting = state.accepting.lock().unwrap_or_else(|e| e.into_inner());
    if state
        .sleep_paused_admission
        .swap(false, Ordering::AcqRel)
        && state.model.healthy()
        && !state.ingress_slots.is_closed()
        && !state.model.sleep_or_transitioning()
    {
        *accepting = true;
    }
}

async fn sleep_status_handler(State(state): State<Arc<HttpState>>) -> Response {
    if !state.model.healthy() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    Json(state.model.sleep_status()).into_response()
}

async fn sleep_handler(
    State(state): State<Arc<HttpState>>,
    uri: Uri,
    body: axum::body::Bytes,
) -> Response {
    let (level, timeout) = match parse_sleep_params(uri.query(), &body) {
        Ok(parsed) => parsed,
        Err(message) => return error(StatusCode::BAD_REQUEST, message),
    };
    let _admin = state.admin_lock.lock().await;
    if let Err(err) = state.model.validate_sleep(level) {
        return error(status(&err), err);
    }
    let started = Instant::now();
    let already_sleeping = state.model.sleep_status().is_sleeping;
    if !already_sleeping {
        let mut accepting = state.accepting.lock().unwrap_or_else(|e| e.into_inner());
        if *accepting {
            *accepting = false;
            state.sleep_paused_admission.store(true, Ordering::Release);
        }
    }
    if !already_sleeping && !wait_for_ingress_drain(&state, timeout).await {
        restore_sleep_paused_admission(&state);
        return error(
            StatusCode::CONFLICT,
            "timed out waiting for active requests to finish before sleep",
        );
    }
    let remaining = timeout.saturating_sub(started.elapsed()).max(Duration::from_secs(1));
    let model = state.model.clone();
    let result = tokio::task::spawn_blocking(move || model.sleep(level, remaining)).await;
    match result {
        Ok(Ok(report)) => Json(json!({
            "is_sleeping": true,
            "level": report.level,
            "reclaimed_bytes": report.reclaimed_bytes,
            "kept_mapped_bytes": report.kept_mapped_bytes,
            "host_backup_bytes": report.host_backup_bytes,
            "evicted_checkpoints": report.evicted_checkpoints,
            "evicted_pages": report.evicted_pages,
            "elapsed_ms": started.elapsed().as_millis() as u64,
        }))
        .into_response(),
        Ok(Err(err)) => {
            if !state.model.sleep_status().is_sleeping {
                restore_sleep_paused_admission(&state);
            }
            error(status(&err), err)
        }
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "sleep task panicked before completion",
        ),
    }
}

async fn wake_up_handler(
    State(state): State<Arc<HttpState>>,
    body: axum::body::Bytes,
) -> Response {
    if !body.iter().all(u8::is_ascii_whitespace) {
        let parsed: std::result::Result<serde_json::Map<String, Value>, _> =
            serde_json::from_slice(&body);
        if let Err(err) = parsed {
            return error(StatusCode::BAD_REQUEST, format!("invalid JSON body: {err}"));
        }
    }
    let _admin = state.admin_lock.lock().await;
    if !state.model.healthy() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    let started = Instant::now();
    let model = state.model.clone();
    let result = tokio::task::spawn_blocking(move || model.wake_up()).await;
    match result {
        Ok(Ok(report)) => {
            restore_sleep_paused_admission(&state);
            Json(json!({
                "is_sleeping": false,
                "level": Value::Null,
                "restored_bytes": report.restored_bytes,
                "elapsed_ms": started.elapsed().as_millis() as u64,
            }))
            .into_response()
        }
        Ok(Err(err)) => error(status(&err), err),
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "wake task panicked before completion",
        ),
    }
}

async fn cache_reset_handler(
    State(state): State<Arc<HttpState>>,
    body: axum::body::Bytes,
) -> Response {
    if !body.iter().all(u8::is_ascii_whitespace) {
        let parsed: std::result::Result<serde_json::Map<String, Value>, _> =
            serde_json::from_slice(&body);
        if let Err(err) = parsed {
            return error(StatusCode::BAD_REQUEST, format!("invalid JSON body: {err}"));
        }
    }
    let _admin = state.admin_lock.lock().await;
    if !state.model.healthy() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    let model = state.model.clone();
    match tokio::task::spawn_blocking(move || model.reset_cache()).await {
        Ok(Ok(report)) => Json(json!({
            "reset": true,
            "evicted_checkpoints": report.evicted_checkpoints,
            "evicted_pages": report.evicted_pages,
            "evicted_snapshots": report.evicted_snapshots,
            "remaining_checkpoints": report.remaining_checkpoints,
        }))
        .into_response(),
        Ok(Err(err)) => error(status(&err), err),
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "cache reset task panicked before completion",
        ),
    }
}
async fn worker_telemetry(State(state): State<Arc<HttpState>>) -> Response {
    worker_telemetry_response(
        state.model.persistent_worker_snapshot(),
        state.started.elapsed(),
        SystemTime::now(),
    )
}
fn worker_telemetry_response(
    snapshot: Option<PersistentWorkerSnapshot>,
    uptime: Duration,
    now: SystemTime,
) -> Response {
    match snapshot {
        Some(snapshot) => {
            Json(WorkerTelemetryResponse::from_snapshot(snapshot, uptime, now)).into_response()
        }
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "message": "no persistent worker is configured for this model",
                    "type": "not_found_error"
                }
            })),
        )
            .into_response(),
    }
}
async fn metrics(State(state): State<Arc<HttpState>>, uri: Uri, headers: HeaderMap) -> Response {
    let first_response = state.first_response.snapshot();
    let accept = headers.get(header::ACCEPT).and_then(|value| value.to_str().ok());
    let format = match metrics::Format::negotiate(uri.query(), accept) {
        Ok(format) => format,
        Err(message) => return error(StatusCode::BAD_REQUEST, message),
    };
    let input_metrics = metrics::input_metrics(
        state.model.input_store().map(|store| store.stats()).unwrap_or_default(),
        state.images.as_ref().map(|processor| processor.preparation_counts()).unwrap_or_default(),
    );
    let grammar_cache = state.grammar.cache_stats();
    if format == metrics::Format::Json {
        let learned_drafter = state.model.config().has_learned_drafts();
        let snapshot = state.model.metrics().snapshot(learned_drafter);
        let mut value = snapshot.json(learned_drafter);
        if let Some(object) = value.as_object_mut() {
            object.insert("first_response".into(), serde_json::to_value(first_response).unwrap());
            for (name, _, _, count) in input_metrics {
                object.insert(name.into(), count.into());
            }
            metrics::insert_grammar_cache_json(object, grammar_cache);
            if let Some(worker) = state.model.persistent_worker_snapshot() {
                object.insert("persistent_worker".into(), serde_json::to_value(worker).unwrap());
            }
        }
        return ([(header::VARY, "accept")], Json(value)).into_response();
    }
    let mut text = state.model.metrics().render();
    for (name, help, value) in [
        ("first_response_samples", "Retained eligible server-side first-response samples in the rolling window.", first_response.samples),
        ("first_response_window_seconds", "Retention window for first-response observations.", first_response.window_seconds),
        ("first_response_capacity", "Maximum retained first-response observations.", first_response.capacity as u64),
        ("first_response_truncated", "Eligible observations were evicted before their window expired.", u64::from(first_response.truncated)),
    ] { metrics::metric(&mut text, name, "gauge", help, value); }
    if let Some(median) = first_response.median_seconds {
        use std::fmt::Write;
        let _ = writeln!(text, "# HELP flare_first_response_median_seconds Server-side HTTP admission to first offered answer or reasoning text.\n# TYPE flare_first_response_median_seconds gauge\nflare_first_response_median_seconds {median}");
    }
    for (name, kind, help, value) in input_metrics {
        metrics::metric(&mut text, name, kind, help, value);
    }
    metrics::render_grammar_cache_metrics(&mut text, grammar_cache);
    for (name, help, value) in [
        (
            "http_inflight_requests",
            "Reserved HTTP admission slots; a batch holds one slot per generation.",
            state.ingress_capacity - state.ingress_slots.available_permits(),
        ),
        (
            "http_request_capacity",
            "Maximum simultaneous reserved HTTP generation slots.",
            state.ingress_capacity,
        ),
        (
            "frontend_active_workers",
            "CPU workers preparing tokenizer, image and grammar inputs.",
            state.frontend_capacity - state.frontend_slots.available_permits(),
        ),
        (
            "frontend_worker_capacity",
            "Maximum simultaneous CPU preparation workers.",
            state.frontend_capacity,
        ),
        (
            "uptime_seconds",
            "Seconds since the HTTP listener started.",
            state.started.elapsed().as_secs() as usize,
        ),
        (
            "generated_tokens_last_minute",
            "Committed generated tokens during the most recent minute, sampled every five seconds.",
            state.generated_last_minute() as usize,
        ),
    ] {
        metrics::metric(&mut text, name, "gauge", help, value as u64);
    }
    (
        [
            (header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8"),
            (header::VARY, "accept"),
        ],
        text,
    )
        .into_response()
}
fn readiness_failure(
    message: &'static str,
    disconnected: std::sync::mpsc::RecvError,
    returned: Option<Error>,
) -> Error {
    let cause = match returned {
        Some(error) => Failure::caused_by(message, error),
        None => Failure::caused_by(message, disconnected),
    };
    ExecutionError::Worker(cause).into()
}

fn status(failure: &Error) -> StatusCode {
    match failure {
        Error::Admission(AdmissionError::Capacity(_) | AdmissionError::Unavailable(_)) => {
            StatusCode::SERVICE_UNAVAILABLE
        }
        Error::Admission(AdmissionError::Conflict(_)) => StatusCode::CONFLICT,
        Error::Admission(_) => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn error_code(failure: &Error) -> &'static str {
    match failure {
        Error::Admission(AdmissionError::Capacity(_)) => "capacity_exhausted",
        Error::Admission(AdmissionError::Unavailable(_)) => "server_unavailable",
        Error::Admission(AdmissionError::Conflict(_)) => "conflict",
        Error::Admission(AdmissionError::Context(_)) => "context_length_exceeded",
        Error::Admission(AdmissionError::Feature(_)) => "unsupported_feature",
        Error::Admission(AdmissionError::Grammar(_)) => "invalid_grammar",
        Error::Admission(AdmissionError::Image(_)) => "invalid_image",
        Error::Admission(AdmissionError::Invalid(_)) => "invalid_request",
        Error::Execution(ExecutionError::Capacity(_)) => "execution_capacity_exceeded",
        _ => "server_error",
    }
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .fold(0u8, |difference, (a, b)| difference | (a ^ b))
            == 0
}

async fn authorize(State(state): State<Arc<HttpState>>, request: Request, next: Next) -> Response {
    let protocol = protocol::Protocol::from_path(request.uri().path());
    if let Some(key) = &state.api_key {
        let authorization = request.headers().get(axum::http::header::AUTHORIZATION);
        let bearer = authorization.and_then(|value| value.as_bytes().strip_prefix(b"Bearer "));
        let anthropic = (protocol == protocol::Protocol::Messages)
            .then(|| request.headers().get("x-api-key"))
            .flatten()
            .map(|v| v.as_bytes());
        let valid = (authorization.is_none() || bearer.is_some())
            && bearer
                .or(anthropic)
                .is_some_and(|v| constant_time_eq(v, key.as_bytes()))
            && bearer
                .into_iter()
                .chain(anthropic)
                .all(|v| constant_time_eq(v, key.as_bytes()));
        if !valid {
            return http::error(
                protocol,
                StatusCode::UNAUTHORIZED,
                "missing or invalid API key",
            );
        }
    }
    next.run(request).await
}

fn error(status: StatusCode, message: impl std::fmt::Display) -> Response {
    (
        status,
        Json(json!({"error":{"message":message.to_string(),"type":"invalid_request_error"}})),
    )
        .into_response()
}

fn admit_generation(
    state: &HttpState,
) -> std::result::Result<Arc<OwnedSemaphorePermit>, (StatusCode, String)> {
    if !state.model.healthy() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable".into(),
        ));
    }
    match acquire_ingress(&state.accepting, &state.ingress_slots) {
        Ok(permit) => Ok(Arc::new(permit)),
        Err(IngressRejection::Paused) => {
            let message = if state.model.sleep_status().is_sleeping {
                "server is sleeping"
            } else {
                "HTTP admission is paused"
            };
            Err((StatusCode::SERVICE_UNAVAILABLE, message.into()))
        }
        Err(IngressRejection::Full) => {
            let mut message = format!(
                "native HTTP admission is full: {} requests are active or queued",
                state.ingress_capacity
            );
            if !state.capacity_hint.is_empty() {
                message = format!("{message}; {}", state.capacity_hint);
            }
            Err((StatusCode::TOO_MANY_REQUESTS, message))
        }
    }
}

async fn admit_http(
    State(state): State<Arc<HttpState>>,
    mut request: Request,
    next: Next,
) -> Response {
    let protocol = protocol::Protocol::from_path(request.uri().path());
    let ingress = match admit_generation(&state) {
        Ok(permit) => permit,
        Err((status, message)) => return http::error(protocol, status, message),
    };
    request.extensions_mut().insert(ingress);
    request.extensions_mut().insert(AdmittedAt(Instant::now()));
    next.run(request).await
}

fn http_worker_threads(available: usize, active_fleet_slots: usize, world_size: usize) -> usize {
    if active_fleet_slots <= 256 {
        return available.clamp(2, 8);
    }
    let ceiling = if active_fleet_slots >= 2048 {
        32
    } else if active_fleet_slots >= 1024 {
        24
    } else {
        16
    };
    let headroom = available.saturating_sub(world_size).max(2);
    available.min(headroom).clamp(2, ceiling)
}

const MAX_HTTP_CONNECTIONS: usize = 16_384;
const HTTP_OPEN_FILE_HEADROOM: u64 = 256;

fn desired_http_connections(ingress_capacity: usize) -> usize {
    ingress_capacity
        .max(64)
        .saturating_mul(4)
        .min(MAX_HTTP_CONNECTIONS)
}

/// Compute the safe HTTP connection cap from `ingress_capacity`, currently open
/// process descriptors, and the active `RLIMIT_NOFILE` ceiling.
///
/// Refuses startup when the process cannot cover `ingress_capacity` active client
/// sockets alongside `HTTP_OPEN_FILE_HEADROOM` reserved descriptors; otherwise
/// clamps `max_connections` to the remaining descriptor headroom so `HttpListener`
/// applies semaphore back-pressure before `accept()` hits `EMFILE`.
fn resolve_http_connection_limit(
    ingress_capacity: usize,
    current_fds: u64,
    fd_limit: u64,
) -> Result<usize> {
    let desired = desired_http_connections(ingress_capacity);
    let min_connections = ingress_capacity.clamp(1, desired);
    let required_min = current_fds
        .saturating_add(min_connections as u64)
        .saturating_add(HTTP_OPEN_FILE_HEADROOM);
    if required_min > fd_limit {
        let desired_fds = current_fds
            .saturating_add(desired as u64)
            .saturating_add(HTTP_OPEN_FILE_HEADROOM);
        return Err(Error::from(format!(
            "HTTP server needs at least {required_min} open file descriptors for ingress capacity {ingress_capacity} ({current_fds} already open plus {HTTP_OPEN_FILE_HEADROOM} headroom), but the process open-file limit is {fd_limit}; raise RLIMIT_NOFILE (recommended >= {desired_fds})"
        )));
    }
    let available = fd_limit
        .saturating_sub(current_fds)
        .saturating_sub(HTTP_OPEN_FILE_HEADROOM);
    let clamped = desired
        .min(usize::try_from(available).unwrap_or(usize::MAX))
        .max(min_connections);
    Ok(clamped)
}

fn preflight_http_open_files(ingress_capacity: usize) -> Result<usize> {
    let desired = desired_http_connections(ingress_capacity);
    #[cfg(unix)]
    {
        let current = crate::os::open_descriptors().unwrap_or(0);
        let desired_fds = current
            .saturating_add(desired as u64)
            .saturating_add(HTTP_OPEN_FILE_HEADROOM);
        if let Some(limit) = crate::os::raise_open_file_limit(desired_fds) {
            return resolve_http_connection_limit(ingress_capacity, current, limit);
        }
        Ok(desired)
    }
    #[cfg(not(unix))]
    {
        Ok(desired)
    }
}

fn http_ingress_capacity(
    queue_capacity: usize,
    max_active: usize,
    parallelism: crate::model::ParallelismContract,
) -> Result<usize> {
    let active_slots = max_active
        .checked_mul(parallelism.world_size())
        .ok_or("HTTP request capacity overflows")?;
    queue_capacity
        .checked_add(active_slots)
        .ok_or_else(|| "HTTP request capacity overflows".into())
}

enum IngressRejection { Paused, Full }
#[derive(Clone, Copy)]
struct AdmittedAt(Instant);

fn acquire_ingress(accepting: &Mutex<bool>, slots: &Arc<Semaphore>) -> std::result::Result<OwnedSemaphorePermit, IngressRejection> {
    let accepting = accepting.lock().unwrap_or_else(|e| e.into_inner());
    if !*accepting { return Err(IngressRejection::Paused); }
    slots.clone().try_acquire_owned().map_err(|_| IngressRejection::Full)
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    #[test]
    fn pausing_preserves_admitted_permits_and_resuming_reopens_capacity() {
        let accepting = Mutex::new(true);
        let slots = Arc::new(Semaphore::new(2));
        let admitted = acquire_ingress(&accepting, &slots).unwrap_or_else(|_| panic!("initial admission failed"));
        *accepting.lock().unwrap() = false;
        assert!(matches!(acquire_ingress(&accepting, &slots), Err(IngressRejection::Paused)));
        assert_eq!(slots.available_permits(), 1);
        drop(admitted);
        assert_eq!(slots.available_permits(), 2);
        *accepting.lock().unwrap() = true;
        assert!(acquire_ingress(&accepting, &slots).is_ok());
    }

    #[test]
    fn pause_barrier_prevents_concurrent_admissions_until_resume() {
        let accepting = Arc::new(Mutex::new(true));
        let slots = Arc::new(Semaphore::new(128));
        let begin = Arc::new(std::sync::Barrier::new(2));
        let worker_accepting = accepting.clone();
        let worker_slots = slots.clone();
        let worker_begin = begin.clone();
        let worker = thread::spawn(move || {
            worker_begin.wait();
            for _ in 0..10_000 {
                assert!(matches!(acquire_ingress(&worker_accepting, &worker_slots), Err(IngressRejection::Paused)));
            }
        });
        *accepting.lock().unwrap() = false;
        begin.wait();
        worker.join().unwrap();
        assert_eq!(slots.available_permits(), 128);
        *accepting.lock().unwrap() = true;
        assert!(acquire_ingress(&accepting, &slots).is_ok());
    }

    #[test]
    fn server_start_accepts_frontend_workers_up_to_request_lanes_and_rejects_out_of_range() {
        use crate::{model::contract::GraphOperation, scheduler::SchedulerLimits};
        use sha2::{Digest, Sha256};

        let directory = std::env::temp_dir().join(format!(
            "flare-frontend-workers-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        struct RemoveOnDrop(std::path::PathBuf);
        impl Drop for RemoveOnDrop {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        std::fs::create_dir(&directory).unwrap();
        let _cleanup = RemoveOnDrop(directory.clone());

        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        let write_asset = |name: &str, bytes: &[u8]| {
            let path = directory.join(name);
            std::fs::write(&path, bytes).unwrap();
            json!({"path": path, "sha256": format!("{:x}", Sha256::digest(bytes))})
        };
        let tokenizer_asset = write_asset(
            "tokenizer.json",
            tokenizer.to_string(false).unwrap().as_bytes(),
        );
        let template_asset = write_asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}");

        assert_eq!(crate::execution::REQUEST_LANES, 512);
        let cases: [(usize, usize, usize, bool); 7] = [
            (64, 64, 0, false),
            (64, 64, 64, true),
            (65, 65, 65, true),
            (128, 128, 128, true),
            (128, 64, 128, true),
            (512, 512, 512, true),
            (512, 512, 513, false),
        ];
        for (manifest_max_active, max_active, frontend_workers, expect_accepted) in cases {
            let mut model =
                crate::frontend::test_support::model_config(crate::model::testing::metadata());
            model.contract.vocabulary = 128;
            model.contract.input_vocabulary = 128;
            model.prepared_sequence_tokens = 2048;
            model.limits = SchedulerLimits {
                request_slots: manifest_max_active.next_power_of_two(),
                max_active: manifest_max_active,
                max_sequence_tokens: 2048,
                prefill_chunk_size: 512,
                pages: (manifest_max_active as u32) * 32,
                snapshots: 40,
            };
            model.eos_token_ids = vec![0];
            model.contract.graphs.retain(|graph| {
                graph.kind != GraphOperation::Speculative
                    && graph.graph.split('-').nth(1) == Some("1")
            });
            let mut manifest = crate::model::testing::manifest(&model);
            manifest.max_active = manifest_max_active;
            for (index, graph) in manifest.graphs.iter_mut().enumerate() {
                graph.handle = index + 1;
            }
            let config = json!({
                "identity": "11".repeat(32),
                "model_id": "frontend-workers-bound",
                "max_active": max_active,
                "max_sequence_tokens": model.prepared_sequence_tokens,
                "prefill_chunk_size": model.limits.prefill_chunk_size,
                "pages": model.limits.pages,
                "snapshots": model.limits.snapshots,
                "queue_capacity": 0,
                "frontend_workers": frontend_workers,
                "model_contract": model.contract,
                "sampling_defaults": model.sampling_defaults,
                "frontend": {"tokenizer": {}, "eos_token_ids": [0]},
                "assets": {"tokenizer": tokenizer_asset, "chat_template": template_asset},
            });
            let bootstrap = Bootstrap::load(&config.to_string(), &manifest).unwrap_or_else(|err| {
                panic!("bootstrap failed for max_active={max_active}, frontend_workers={frontend_workers}: {err}")
            });
            assert_eq!(bootstrap.server.frontend_workers, frontend_workers);
            assert_eq!(bootstrap.model.limits.max_active, max_active);
            // SAFETY: The minimal BPE tokenizer lacks a byte decoder (and `queue_capacity = 0`
            // backs it up), so `Server::start` rejects synchronously right after HTTP admission
            // limit validation, before calling `ModelRuntime::start_retaining_drain`, spawning
            // worker threads, or dereferencing manifest handles or addresses.
            let failure = match unsafe {
                Server::start(
                    manifest,
                    bootstrap.model,
                    bootstrap.frontend,
                    bootstrap.images,
                    bootstrap.server,
                    None,
                )
            } {
                Ok(_) => panic!(
                    "expected synchronous post-admission rejection for max_active={max_active}, frontend_workers={frontend_workers}"
                ),
                Err(failure) => failure,
            };
            assert!(failure.drained);
            let expected = if expect_accepted {
                "grammar requires a ByteLevel or ByteFallback checkpoint decoder"
            } else {
                "invalid HTTP admission limits"
            };
            assert_eq!(
                failure.message.to_string(),
                expected,
                "unexpected result for max_active={max_active}, frontend_workers={frontend_workers}"
            );
        }
    }

    #[test]
    fn server_start_accepts_queue_capacity_up_to_four_times_request_lanes_and_rejects_out_of_range() {
        use crate::{
            model::{ParallelismContract, contract::GraphOperation},
            scheduler::SchedulerLimits,
        };
        use sha2::{Digest, Sha256};

        let directory = std::env::temp_dir().join(format!(
            "flare-queue-capacity-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        struct RemoveOnDrop(std::path::PathBuf);
        impl Drop for RemoveOnDrop {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        std::fs::create_dir(&directory).unwrap();
        let _cleanup = RemoveOnDrop(directory.clone());

        let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .map(|ch| ch.to_string())
            .collect();
        alphabet.sort_unstable();
        let eos_id = alphabet.len() as u32;
        let vocab: tokenizers::models::bpe::Vocab = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, text)| (text, id as u32))
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        tokenizer.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
        ));
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
            .add_special_tokens([tokenizers::AddedToken::from("<eos>", true)])
            .unwrap();
        let vocab_size = tokenizer.get_vocab_size(true);
        let write_asset = |name: &str, bytes: &[u8]| {
            let path = directory.join(name);
            std::fs::write(&path, bytes).unwrap();
            json!({"path": path, "sha256": format!("{:x}", Sha256::digest(bytes))})
        };
        let tokenizer_asset = write_asset(
            "tokenizer.json",
            tokenizer.to_string(false).unwrap().as_bytes(),
        );
        let template_asset =
            write_asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}");

        let max_queue = 4 * crate::execution::REQUEST_LANES;
        assert_eq!(max_queue, 2048);
        let cases: [(usize, usize, usize, usize, bool); 8] = [
            (256, 256, 256, 0, false),
            (256, 256, 256, 1024, true),
            (257, 257, 257, 1025, true),
            (257, 257, 257, 4 * 257, true),
            (384, 384, 384, 4 * 384, true),
            (512, 512, 512, max_queue, true),
            (512, 64, 512, max_queue, true),
            (512, 512, 512, max_queue + 1, false),
        ];
        for (manifest_max_active, max_active, frontend_workers, queue_capacity, expect_accepted) in
            cases
        {
            let mut model =
                crate::frontend::test_support::model_config(crate::model::testing::metadata());
            model.contract.vocabulary = vocab_size;
            model.contract.input_vocabulary = vocab_size;
            model.prepared_sequence_tokens = 2048;
            model.limits = SchedulerLimits {
                request_slots: manifest_max_active.next_power_of_two(),
                max_active: manifest_max_active,
                max_sequence_tokens: 2048,
                prefill_chunk_size: 512,
                pages: (manifest_max_active as u32) * 32,
                snapshots: 40,
            };
            model.eos_token_ids = vec![eos_id];
            model.parallelism = ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            };
            model.contract.graphs.retain(|graph| {
                graph.kind != GraphOperation::Speculative
                    && graph.graph.split('-').nth(1) == Some("1")
            });
            let mut manifest = crate::model::testing::manifest(&model);
            manifest.max_active = manifest_max_active;
            for (index, graph) in manifest.graphs.iter_mut().enumerate() {
                graph.handle = index + 1;
            }
            let config = json!({
                "identity": "22".repeat(32),
                "model_id": "queue-capacity-bound",
                "max_active": max_active,
                "max_sequence_tokens": model.prepared_sequence_tokens,
                "prefill_chunk_size": model.limits.prefill_chunk_size,
                "pages": model.limits.pages,
                "snapshots": model.limits.snapshots,
                "queue_capacity": queue_capacity,
                "frontend_workers": frontend_workers,
                "parallelism": model.parallelism,
                "model_contract": model.contract,
                "sampling_defaults": model.sampling_defaults,
                "frontend": {"tokenizer": {}, "eos_token_ids": [eos_id]},
                "assets": {"tokenizer": tokenizer_asset, "chat_template": template_asset},
            });
            let bootstrap = Bootstrap::load(&config.to_string(), &manifest).unwrap_or_else(|err| {
                panic!(
                    "bootstrap failed for max_active={max_active}, queue_capacity={queue_capacity}: {err}"
                )
            });
            assert_eq!(bootstrap.server.queue_capacity, queue_capacity);
            // SAFETY: The ByteLevel tokenizer clears `GrammarCompiler::new`, and passing
            // `peers = None` for a 4-rank DP-EP contract forces `ModelRuntime::start_retaining_drain`
            // to return synchronously inside `start_dp_ep_runtime` immediately after request/event
            // queue validation, without spawning worker threads or dereferencing manifest handles.
            let failure = match unsafe {
                Server::start(
                    manifest,
                    bootstrap.model,
                    bootstrap.frontend,
                    bootstrap.images,
                    bootstrap.server,
                    None,
                )
            } {
                Ok(_) => panic!(
                    "expected synchronous rejection for max_active={max_active}, queue_capacity={queue_capacity}"
                ),
                Err(failure) => failure,
            };
            assert!(failure.drained);
            let expected = if expect_accepted {
                "DP-EP core declares 4 ranks but received mismatched rank manifests"
            } else {
                "invalid native request/event queue capacity"
            };
            assert_eq!(
                failure.message.to_string(),
                expected,
                "unexpected result for max_active={max_active}, queue_capacity={queue_capacity}"
            );
        }
    }
}

fn chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish: Value,
    include_usage: bool,
) -> Value {
    let mut value = json!({"id":id,"object":"chat.completion.chunk","created":created,"model":model,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
    if include_usage {
        value["usage"] = Value::Null;
    }
    value
}

fn observed_chunk(
    id: &str,
    created: u64,
    model: &str,
    token: u32,
    timestamp_ns: Option<u64>,
    include_usage: bool,
) -> Value {
    let mut value = chunk(id, created, model, json!({}), Value::Null, include_usage);
    value["choices"][0]["token_ids"] = json!([token]);
    if let Some(timestamp) = timestamp_ns {
        value["choices"][0]["token_timestamps_ns"] = json!([timestamp]);
    }
    value
}

#[cfg(test)]
mod observation_tests {
    use super::*;

    #[test]
    fn readiness_failure_keeps_worker_cause_with_unchanged_fallback_message() {
        use std::error::Error as _;
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let joined = std::thread::spawn(move || -> Result<()> {
            drop(tx);
            Err(ExecutionError::Worker(Failure::caused_by(
                "cannot create HTTP runtime: denied",
                std::io::Error::from_raw_os_error(13),
            ))
            .into())
        });
        let disconnected = rx.recv().unwrap_err();
        let returned = joined.join().unwrap().err();
        let error = readiness_failure(
            "HTTP thread exited before readiness",
            disconnected,
            returned,
        );
        assert!(matches!(error, Error::Execution(ExecutionError::Worker(_))));
        assert_eq!(error.to_string(), "HTTP thread exited before readiness");
        let worker = error.source().unwrap().downcast_ref::<Error>().unwrap();
        assert_eq!(
            worker
                .source()
                .unwrap()
                .downcast_ref::<std::io::Error>()
                .unwrap()
                .raw_os_error(),
            Some(13)
        );
    }

    #[tokio::test]
    async fn typed_status_and_wire_messages_preserve_admission_and_execution_boundaries() {
        let cases = [
            (
                Error::admission(AdmissionError::Invalid, "invalid sampling parameters"),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(
                    AdmissionError::Feature,
                    "parallel_tool_calls=false is not implemented",
                ),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Grammar, "invalid grammar"),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Image, "invalid image base64"),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Capacity, "native request queue is full"),
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                Error::admission(AdmissionError::Context, "prompt exceeds the context"),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(
                    AdmissionError::Unavailable,
                    "prepared model runtime is unavailable",
                ),
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                Error::execution(ExecutionError::Poisoned, "executor failed"),
                StatusCode::INTERNAL_SERVER_ERROR,
            ),
        ];
        for (failure, status) in cases {
            let message = failure.to_string();
            let response = error(super::status(&failure), failure);
            assert_eq!(response.status(), status);
            let bytes = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["error"]["message"], message);
        }
    }

    #[test]
    fn raw_metadata_chunks_never_duplicate_text_or_hide_eos() {
        let ordinary = chunk(
            "x",
            1,
            "model",
            json!({"content":"answer"}),
            Value::Null,
            false,
        );
        assert!(ordinary.get("usage").is_none());
        assert!(ordinary["choices"][0].get("token_ids").is_none());
        let observed = observed_chunk("x", 1, "model", 248046, Some(42), true);
        assert_eq!(observed["choices"][0]["delta"], json!({}));
        assert_eq!(observed["choices"][0]["token_ids"], json!([248046]));
        assert_eq!(observed["choices"][0]["token_timestamps_ns"], json!([42]));
        assert!(observed["choices"][0]["finish_reason"].is_null());
        assert!(observed["usage"].is_null());
        let ids_only = observed_chunk("x", 1, "model", 7, None, false);
        assert!(ids_only["choices"][0].get("token_timestamps_ns").is_none());
    }

    #[tokio::test]
    async fn worker_telemetry_endpoint_serializes_snapshot_and_returns_not_found_when_absent() {
        let missing = worker_telemetry_response(None, Duration::from_secs(5), UNIX_EPOCH);
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        let missing_bytes = axum::body::to_bytes(missing.into_body(), 4096)
            .await
            .unwrap();
        let missing_json: Value = serde_json::from_slice(&missing_bytes).unwrap();
        assert_eq!(missing_json["error"]["type"], "not_found_error");

        let snapshot = PersistentWorkerSnapshot {
            name: "sm103_expert_mover".into(),
            worker_sm_count: 8,
            state: WorkerState::Running,
            counters: vec![42, 8_000_000_000, 2, 10, (9u64 << 32) | 123, 980, 20, 55],
        };
        let now = UNIX_EPOCH + Duration::from_millis(1_700_000_000_123);
        let present = worker_telemetry_response(
            Some(snapshot.clone()),
            Duration::from_millis(12_500),
            now,
        );
        assert_eq!(present.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(present.into_body(), 4096)
            .await
            .unwrap();
        let parsed: WorkerTelemetryResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed.snapshot(), snapshot);
        assert_eq!(parsed.state, WorkerState::Running);
        assert_eq!(parsed.timestamp_ms, 1_700_000_000_123);
        assert!((parsed.uptime_secs - 12.5).abs() < 1e-6);

        let raw: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(raw["name"], "sm103_expert_mover");
        assert_eq!(raw["worker_sm_count"], 8);
        assert_eq!(raw["state"], "running");
        assert_eq!(raw["counters"].as_array().unwrap().len(), 8);
    }

    #[test]
    fn http_ingress_capacity_scales_with_dp_ep_world_size() {
        use crate::model::ParallelismContract;
        assert_eq!(http_ingress_capacity(16, 64, ParallelismContract::Tp).unwrap(), 80);
        assert_eq!(
            http_ingress_capacity(
                16,
                128,
                ParallelismContract::DpEp {
                    world_size: 4,
                    ep_hetero_recv_tokens: 0,
                    ep_max_local_tokens: 0,
                    dp_ep_narrow_max_fleet_concurrency: 0,
                },
            )
            .unwrap(),
            528
        );
        assert_eq!(
            http_ingress_capacity(
                16,
                512,
                ParallelismContract::DpEp {
                    world_size: 4,
                    ep_hetero_recv_tokens: 0,
                    ep_max_local_tokens: 0,
                    dp_ep_narrow_max_fleet_concurrency: 0,
                },
            )
            .unwrap(),
            2064
        );
        assert_eq!(
            http_ingress_capacity(2048, 512, ParallelismContract::Tp).unwrap(),
            2560
        );
        assert_eq!(
            http_ingress_capacity(
                2048,
                512,
                ParallelismContract::DpEp {
                    world_size: 4,
                    ep_hetero_recv_tokens: 0,
                    ep_max_local_tokens: 0,
                    dp_ep_narrow_max_fleet_concurrency: 0,
                },
            )
            .unwrap(),
            4096
        );
        assert!(http_ingress_capacity(usize::MAX, 1, ParallelismContract::Tp).is_err());
        assert!(http_ingress_capacity(
            16,
            usize::MAX,
            ParallelismContract::DpEp {
                world_size: 2,
                ep_hetero_recv_tokens: 0,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .is_err());
    }

    #[test]
    fn resolve_http_connection_limit_clamps_and_fails_closed_on_low_nofile() {
        // Plenty of descriptor headroom keeps full desired_http_connections (up to 16,384).
        assert_eq!(resolve_http_connection_limit(16, 32, 4096).unwrap(), 256);
        assert_eq!(
            resolve_http_connection_limit(4096, 64, 65_536).unwrap(),
            16_384
        );
        assert_eq!(
            resolve_http_connection_limit(8192, 64, 65_536).unwrap(),
            16_384
        );

        // Intermediate RLIMIT_NOFILE covering ingress_capacity + headroom clamps max_connections
        // to the remaining descriptor budget so HttpListener back-pressures before EMFILE.
        assert_eq!(
            resolve_http_connection_limit(4096, 100, 8192).unwrap(),
            8192 - 100 - HTTP_OPEN_FILE_HEADROOM as usize
        );
        // Exact lower boundary: current + ingress_capacity + headroom == fd_limit passes at ingress_capacity.
        let exact_boundary = 64 + 4096 + HTTP_OPEN_FILE_HEADROOM;
        assert_eq!(
            resolve_http_connection_limit(4096, 64, exact_boundary).unwrap(),
            4096
        );

        // Below ingress_capacity + headroom fails closed at startup with an actionable diagnostic.
        let err = resolve_http_connection_limit(4096, 64, exact_boundary - 1).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("ingress capacity 4096"), "{msg}");
        assert!(msg.contains("RLIMIT_NOFILE"), "{msg}");
        assert!(
            resolve_http_connection_limit(2048, 50, 1024).is_err(),
            "typical 1024-fd container limit must fail closed for C1024/C2048 ingress"
        );
        // Zero ingress still requires at least 1 connection + headroom.
        assert_eq!(
            resolve_http_connection_limit(0, 10, 10 + 1 + HTTP_OPEN_FILE_HEADROOM).unwrap(),
            1
        );
        assert!(resolve_http_connection_limit(0, 10, 10 + HTTP_OPEN_FILE_HEADROOM).is_err());
        // Ingress above MAX_HTTP_CONNECTIONS never exceeds the global connection cap.
        assert_eq!(
            resolve_http_connection_limit(
                MAX_HTTP_CONNECTIONS + 4096,
                64,
                64 + MAX_HTTP_CONNECTIONS as u64 + HTTP_OPEN_FILE_HEADROOM,
            )
            .unwrap(),
            MAX_HTTP_CONNECTIONS
        );
        // Live smoke check on current process with small ingress capacity.
        let live_limit = preflight_http_open_files(16).unwrap();
        assert!(live_limit >= 16 && live_limit <= 256);
    }

    #[test]
    fn http_worker_threads_scales_for_large_dp_ep_fleets_and_preserves_small_defaults() {
        // <= 256 fleet slots preserves the existing clamp(2, 8) behavior.
        assert_eq!(http_worker_threads(1, 32, 1), 2);
        assert_eq!(http_worker_threads(4, 32, 1), 4);
        assert_eq!(http_worker_threads(64, 256, 4), 8);
        // C512 scales up to 16 while preserving core headroom for GPU rank threads.
        assert_eq!(http_worker_threads(64, 512, 4), 16);
        assert_eq!(http_worker_threads(12, 512, 4), 8);
        // C1024 scales up to 24 on multi-core hosts without starving GPU rank threads on small hosts.
        assert_eq!(http_worker_threads(64, 1024, 4), 24);
        assert_eq!(http_worker_threads(24, 1024, 4), 20);
        assert_eq!(http_worker_threads(8, 1024, 4), 4);
        assert_eq!(http_worker_threads(4, 1024, 4), 2);
        // C2048+ scales up to 32 on high-core hosts while still preserving GPU rank headroom.
        assert_eq!(http_worker_threads(64, 2048, 4), 32);
        assert_eq!(http_worker_threads(32, 2048, 4), 28);
        assert_eq!(http_worker_threads(16, 2048, 4), 12);
    }

    #[test]
    fn parse_sleep_params_rejects_conflicting_level_and_timeout_seconds() {
        let err = parse_sleep_params(Some("level=1"), br#"{"level":2}"#).unwrap_err();
        assert!(err.contains("conflicting sleep level"), "{err}");

        let err = parse_sleep_params(Some("timeout_seconds=10"), br#"{"timeout_seconds":20}"#)
            .unwrap_err();
        assert!(err.contains("conflicting timeout_seconds"), "{err}");

        let (level, timeout) = parse_sleep_params(
            Some("level=2&timeout_seconds=45"),
            br#"{"level":2,"timeout_seconds":45}"#,
        )
        .unwrap();
        assert_eq!(level, SleepLevel::Level2);
        assert_eq!(timeout, Duration::from_secs(45));
    }

    #[test]
    fn grammar_compiler_cache_stats_serialize_to_metrics_json_and_prometheus() {
        let mut vocab = serde_json::Map::with_capacity(258);
        let mut extra = 256u32;
        for byte in 0..=255_u32 {
            let mapped = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                byte
            } else {
                extra += 1;
                extra - 1
            };
            vocab.insert(char::from_u32(mapped).unwrap().to_string(), json!(byte));
        }
        let tok_json = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [
                {"id":256,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
                {"id":257,"content":"<end>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "post_processor": null,
            "decoder": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "model": {"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"vocab":vocab,"merges":[]}
        });
        let tokenizer = tokenizers::Tokenizer::from_bytes(tok_json.to_string()).unwrap();
        let compiler =
            crate::grammar::GrammarCompiler::new(&tokenizer, 320, &[256, 257], &[]).unwrap();

        let schema = json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        });
        let _ = compiler.compile_json_schema(&schema).unwrap();
        let _ = compiler.compile_json_schema(&schema).unwrap();
        let _ = compiler.compile_json_schema_text(&schema).unwrap();
        let _ = compiler.compile_json_schema_text(&schema).unwrap();

        let stats = compiler.cache_stats();
        let mut json_obj = serde_json::Map::new();
        metrics::insert_grammar_cache_json(&mut json_obj, stats);
        let json_val = &json_obj["grammar_cache"];
        assert_eq!(json_val["request"]["misses"], 1);
        assert_eq!(json_val["request"]["hits"], 1);
        assert_eq!(json_val["request"]["entries"], 1);
        assert!(json_val["request"]["resident_bytes"].as_u64().unwrap() > 0);
        assert_eq!(json_val["text"]["misses"], 1);
        assert_eq!(json_val["text"]["hits"], 1);
        assert_eq!(json_val["text"]["entries"], 1);
        assert_eq!(json_val["text"]["skipped_oversize_key"], 0);
        assert_eq!(json_val["text"]["skipped_oversize_value"], 0);

        let mut prom = String::new();
        metrics::render_grammar_cache_metrics(&mut prom, stats);
        let resident_line = format!(
            "flare_grammar_cache_resident_bytes{{pool=\"text\"}} {}\n",
            stats.text.resident_bytes
        );
        assert!(prom.contains("flare_grammar_cache_hits_total{pool=\"request\"} 1\n"));
        assert!(prom.contains("flare_grammar_cache_misses_total{pool=\"request\"} 1\n"));
        assert!(prom.contains("flare_grammar_cache_hits_total{pool=\"text\"} 1\n"));
        assert!(prom.contains("flare_grammar_cache_entries{pool=\"text\"} 1\n"));
        assert!(prom.contains(&resident_line));
        assert!(prom.contains(
            "flare_grammar_cache_skipped_oversize_total{pool=\"request\",reason=\"key\"} 0\n"
        ));
        assert!(prom.contains(
            "flare_grammar_cache_skipped_oversize_total{pool=\"request\",reason=\"value\"} 0\n"
        ));
    }
}
