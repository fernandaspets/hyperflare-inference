/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The resident agent: one per host, started by systemd as `flare agent`.
//!
//! The agent owns its node key, its authorized controller set, and a cache of executables and
//! core files. Over an authenticated session it pairs with a controller, receives files,
//! fetches files from other nodes under a grant, runs this host's rank of a group under a grant,
//! and streams the rank's output to whoever attaches. It supervises the rank for the process's
//! life: a controller going away neither stops the rank nor loses its output, and a STOP from an
//! authorized controller sends SIGTERM.
//!
//! Request bodies are JSON except PUT, whose body is a little-endian `u32` header length, the
//! JSON header, and the transferred bytes in range order.

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use flare_helios::core::cache::{self as helios_cache, Entry as CacheEntry, Root as CacheRoot};
use flare_helios::execution::roce_fabric::Selection;
use flare_helios::runtime_core::{CoreFormat, NativeResources, Publisher, VerifiedCore};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::cache::{self, Pinned, Pins};
use super::gpu::{self, Gpu};
use super::grant::{GRANT_EXPIRED, Grant, Signed};
use super::identity::{Key, PublicKey};
use super::session::{FRAME_LIMIT, Role, Session};
use super::store::AgentDir;
use super::{Failure, PROTOCOL_VERSION, frame, hex, hmac_sha256, now};

/// The first frame each side sends: who it is and what it speaks.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hello {
    pub version: u32,
    /// `controller` or `node`.
    pub kind: String,
    pub name: String,
    pub public_key: String,
    /// The controller-set revision the sender holds; 0 when unpaired or for a controller.
    pub controllers_revision: u64,
    #[serde(default)]
    pub free_bytes: u64,
    /// The node's installed Flare, used when RUN omits a cached binary name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executable: Option<PathBuf>,
    /// The sender accepts live DOWNLOAD progress frames. The field is optional
    /// so protocol-6 peers that predate it keep the previous request/response
    /// behavior instead of receiving frames they do not expect.
    #[serde(default)]
    pub download_progress: bool,
    /// The sender understands `Grant.roce_hairpin` and emits `--roce-hairpin` for hairpin ring/chain
    /// grants and `--roce-proxy` for CPU-proxy ring/chain grants. Omitted by pre-hairpin protocol-7
    /// agents so controllers reject ring/chain rank launches rather than silently inverting
    /// transport modes.
    #[serde(default)]
    pub roce_hairpin: bool,
    /// The sender handles `frame::SLEEP` and `frame::WAKE` by forwarding authenticated requests to
    /// rank zero's HTTP administration endpoints.
    #[serde(default)]
    pub sleep: bool,
}

impl Hello {
    pub fn installed_executable(&self) -> Result<&Path, Failure> {
        self.executable.as_deref().ok_or_else(|| {
            "agent does not advertise an installed Flare executable; update it with `flare agent install`, or supply a node-compatible build with --executable PATH"
                .into()
        })
    }

    pub fn require_roce_hairpin(&self) -> Result<(), Failure> {
        if self.roce_hairpin {
            Ok(())
        } else {
            Err(
                "agent does not support Grant.roce_hairpin (--roce-ring / --roce-chain); update it with `flare agent install`"
                    .into(),
            )
        }
    }

    pub fn require_sleep(&self) -> Result<(), Failure> {
        if self.sleep {
            Ok(())
        } else {
            Err(
                "agent does not support sleep/wake (`frame::SLEEP` / `frame::WAKE`); update it with `flare agent install`"
                    .into(),
            )
        }
    }
}

/// A repository download on the node, using a controller-resolved revision and access token.
#[derive(Serialize, Deserialize)]
pub struct DownloadRequest {
    pub source: String,
    pub options: crate::cli::HubOptions,
    pub access_token: Option<String>,
    /// Public publisher profiles supplied by the controller. Never private
    /// material or controller-local paths.
    #[serde(default)]
    pub profiles: Vec<flare_helios::runtime_core::Publisher>,
}

/// Advisory free bytes for an acquisition's transport parent and model cache.
/// It is reported for sizing only; acquisition never rejects on these values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
struct StorageEstimate {
    /// `None` when the node cannot query that filesystem.
    transport_free: Option<u64>,
    core_cache_free: Option<u64>,
}

/// Replace any controller-supplied cache values with this node's configured caches.
/// Both fields are host-local and never controlled by a remote caller.
fn node_download_options(
    hub_cache: Option<&Path>,
    core_cache: &Path,
    mut options: crate::cli::HubOptions,
) -> crate::cli::HubOptions {
    options.hub_cache = hub_cache.map(Path::to_owned);
    options.core_cache = Some(core_cache.to_owned());
    options
}

fn storage_estimate(options: &crate::cli::HubOptions) -> StorageEstimate {
    let Ok(model_root) = crate::cache_support::model_root(options.core_cache.as_deref()) else {
        return StorageEstimate::default();
    };
    let transport = crate::hub::transport_root(&model_root, options.cache_dir.as_deref());
    StorageEstimate {
        transport_free: crate::hub::available_bytes(&transport),
        core_cache_free: crate::hub::available_bytes(&model_root),
    }
}

fn download(
    request: DownloadRequest,
    counters: Option<flare_helios::core::progress::AcquisitionProgress>,
) -> Result<(Vec<u8>, flare_helios::core::cache::Entry), Failure> {
    if request.options.revision.is_none() || request.options.token_file.is_some() {
        return Err(
            "DOWNLOAD requires an explicit revision; token-file paths stay on the controller"
                .into(),
        );
    }
    let path = crate::hub::download_watched(
        &request.source,
        &request.options,
        0,
        request.access_token,
        &[],
        None,
        &request.profiles,
        counters,
    )
    .map_err(|e| e.to_string())?;
    // The response names a cache entry the controller will transfer from, so the
    // lease must outlive this request rather than dropping with the Entry.
    let root = crate::cache_support::model_root(request.options.core_cache.as_deref())?;
    let primary = flare_helios::core::cache::Root::open(root)?.primary(&path)?;
    let parent = primary.parent().ok_or("core primary has no directory")?;
    let file_name = primary.file_name().ok_or("core primary has no file name")?;
    let primary = fs::canonicalize(parent)?.join(file_name);
    Ok((serde_json::to_vec(&json!({"path": primary}))?, path))
}

/// How often a watched download samples its counters. Progress is advisory and
/// must never slow the acquisition it observes.
const DOWNLOAD_REPORT_INTERVAL: Duration = Duration::from_millis(250);

/// Run `work` while sampling its counters for a progress observer. A failed
/// report stops further reports but never cancels the work: the acquisition
/// owns durable cache state, not the controller connection observing it.
fn watch_download<T: Send>(
    counters: &flare_helios::core::progress::AcquisitionProgress,
    work: impl FnOnce() -> Result<T, Failure> + Send,
    mut report: impl FnMut(&flare_helios::core::progress::AcquisitionSnapshot) -> Result<(), Failure>,
) -> Result<T, Failure> {
    std::thread::scope(|scope| {
        let worker = scope.spawn(work);
        let mut previous = counters.snapshot();
        let mut reporting = true;
        while !worker.is_finished() {
            thread::sleep(DOWNLOAD_REPORT_INTERVAL);
            let snapshot = counters.snapshot();
            if reporting
                && (snapshot.network_bytes != previous.network_bytes
                    || snapshot.network_total != previous.network_total
                    || snapshot.verification_bytes != previous.verification_bytes)
            {
                previous = snapshot;
                if report(&snapshot).is_err() {
                    reporting = false;
                }
            }
        }
        worker
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

/// Exchange HELLO frames: the initiator sends first. The peer's HELLO must name the key that
/// authenticated the session and speak the same protocol.
pub fn exchange_hello(session: &mut Session, mine: &Hello) -> Result<Hello, Failure> {
    let read = |session: &mut Session| -> Result<Hello, Failure> {
        let body = session.expect(frame::HELLO)?;
        let hello: Hello = serde_json::from_slice(&body)?;
        if hello.version != PROTOCOL_VERSION {
            return Err(format!(
                "peer speaks agent protocol {}; this flare speaks {PROTOCOL_VERSION}",
                hello.version
            )
            .into());
        }
        if PublicKey::from_hex(&hello.public_key)? != session.remote() {
            return Err("peer's HELLO names a key other than the one it authenticated".into());
        }
        Ok(hello)
    };
    let body = serde_json::to_vec(mine)?;
    match session.role() {
        Role::Initiator => {
            session.write_frame(frame::HELLO, &body)?;
            read(session)
        }
        Role::Responder => {
            let theirs = read(session)?;
            session.write_frame(frame::HELLO, &body)?;
            Ok(theirs)
        }
    }
}

fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn option_value(args: &[String], name: &str) -> Option<String> {
    args.iter().enumerate().rev().find_map(|(i, argument)| {
        if argument == name {
            args.get(i + 1).cloned()
        } else {
            argument
                .strip_prefix(name)?
                .strip_prefix('=')
                .map(str::to_owned)
        }
    })
}

/// The base HTTP URL of rank zero for its last `--host` and `--port` options;
/// a wildcard bind is reached through the loopback address.
pub fn base_url(rank_zero: &[String]) -> String {
    let host = match option_value(rank_zero, "--host").as_deref() {
        None | Some("0.0.0.0") | Some("::") => "127.0.0.1".to_owned(),
        Some(host) if host.contains(':') => format!("[{host}]"),
        Some(host) => host.to_owned(),
    };
    let port = option_value(rank_zero, "--port").unwrap_or_else(|| "8000".into());
    format!("http://{host}:{port}")
}

/// The URL of rank zero's metrics endpoint for its last `--host` and `--port` options;
/// a wildcard bind is reached through the loopback address.
pub fn metrics_url(rank_zero: &[String]) -> String {
    format!("{}/metrics?format=json", base_url(rank_zero))
}

fn api_key_file(rank_zero: &[String]) -> Option<PathBuf> {
    option_value(rank_zero, "--api-key-file").map(PathBuf::from)
}

fn config_file(rank_zero: &[String]) -> Option<PathBuf> {
    option_value(rank_zero, "--config").map(PathBuf::from)
}

/// Free bytes on the filesystem holding `path`.
pub fn free_bytes(path: &Path) -> u64 {
    let Ok(path) = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()) else {
        return 0;
    };
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: path is a valid C string and stat is a valid out-pointer.
    if unsafe { libc::statvfs(path.as_ptr(), &mut stat) } != 0 {
        return 0;
    }
    stat.f_bavail as u64 * stat.f_frsize as u64
}

/// The JSON body of a frame, read within [`FRAME_LIMIT`].
fn json_body(session: &mut Session, length: u64) -> Result<Value, Failure> {
    Ok(serde_json::from_slice(
        &session.read_body(length, FRAME_LIMIT)?,
    )?)
}

fn field<'a>(request: &'a Value, name: &str) -> Result<&'a str, Failure> {
    request[name]
        .as_str()
        .ok_or_else(|| format!("request lacks {name}").into())
}

// ---- groups ------------------------------------------------------------------------------------

enum Event {
    Line(String),
    Exit(i32),
}

struct Log {
    lines: VecDeque<String>,
    bytes: usize,
    exit: Option<(i32, Instant)>,
    subscribers: Vec<mpsc::Sender<Event>>,
    /// Cache pins held while the rank runs.
    pins: Option<Pinned>,
    /// Managed `helios::core::cache::Root` lease held while the rank runs.
    core_lease: Option<CacheEntry>,
    /// Shared staging-directory lock held when a rank runs directly from `staging/orbit`.
    staging_lease: Option<cache::Lease>,
}

const RETAINED_BYTES: usize = 64 << 10;
/// Maximum concurrent unauthenticated sessions awaiting handshake or authorization.
/// Sized above a 16-rank burst of 64-stream fabric transfers (15 peers x 64 streams = 960) while
/// still bounding pre-auth OS threads against connection floods.
const MAX_PREAUTH_SESSIONS: usize = 1024;
/// Maximum total concurrent agent session threads (fabric burst plus control/attach sessions).
const MAX_SESSIONS: usize = 1152;
/// Maximum time the rank reaper waits for stdout/stderr forwarders to reach EOF after the child
/// exits before releasing GPUs, pins, leases, and notifying attached subscribers.
const FORWARDER_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Bounded slot counter released on drop.
struct SlotGuard(Arc<AtomicUsize>);

impl SlotGuard {
    fn try_acquire(counter: &Arc<AtomicUsize>, limit: usize) -> Option<Self> {
        let mut current = counter.load(Ordering::Acquire);
        loop {
            if current >= limit {
                return None;
            }
            match counter.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(Self(counter.clone())),
                Err(actual) => current = actual,
            }
        }
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A rank process this agent started and supervises.
pub struct Group {
    pub id: String,
    pub name: String,
    pub rank: usize,
    pub core: String,
    /// UUIDs of the GPUs the rank holds while it runs.
    pub gpus: Vec<String>,
    pub pid: i32,
    /// Coordinates process reaping with STOP so `kill()` never targets a reused PID.
    reap: Mutex<()>,
    /// Set under `reap` before reaping the child so STOP cannot signal a reused PID.
    exited: AtomicBool,
    /// Rank zero's metrics URL, derived from its HTTP bind options; None for a peer rank.
    pub metrics_url: Option<String>,
    /// Rank zero's base HTTP URL for administration calls; None for a peer rank.
    pub api_url: Option<String>,
    /// Optional `--api-key-file` passed to rank zero for authenticating administration calls.
    api_key_file: Option<PathBuf>,
    /// Optional `--config` passed to rank zero for resolving host-configured API keys.
    config_file: Option<PathBuf>,
    started: Instant,
    log: Mutex<Log>,
    /// The latest metrics document scraped from the rank, with the Unix millisecond it was read.
    metrics: Mutex<Option<(u64, Value)>>,
}

impl Group {
    fn push(&self, line: String) {
        let mut log = self.log.lock().unwrap();
        log.bytes += line.len();
        log.lines.push_back(line.clone());
        while log.bytes > RETAINED_BYTES && log.lines.len() > 1 {
            let dropped = log.lines.pop_front().unwrap();
            log.bytes -= dropped.len();
        }
        log.subscribers
            .retain(|s| s.send(Event::Line(line.clone())).is_ok());
    }

    fn finish(&self, code: i32) {
        let mut log = self.log.lock().unwrap();
        log.exit = Some((code, Instant::now()));
        log.subscribers
            .retain(|s| s.send(Event::Exit(code)).is_ok());
        log.subscribers.clear();
        log.pins = None;
        log.core_lease = None;
        log.staging_lease = None;
    }

    pub fn running(&self) -> bool {
        self.log.lock().unwrap().exit.is_none()
    }

    pub fn exit(&self) -> Option<i32> {
        self.log.lock().unwrap().exit.map(|(code, _)| code)
    }

    fn retained_at(&self, now: Instant) -> bool {
        let log = self.log.lock().unwrap();
        match log.exit {
            None => true,
            Some((0, finished)) => now.saturating_duration_since(finished) < SUCCESS_RETENTION,
            Some(_) => true,
        }
    }

    /// Read the rank's metrics endpoint and keep the document.
    fn scrape(&self) {
        let Some(url) = &self.metrics_url else { return };
        static CLIENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
        let client = CLIENT.get_or_init(|| {
            ureq::Agent::config_builder()
                .timeout_global(Some(Duration::from_secs(2)))
                .build()
                .into()
        });
        let document = client
            .get(url)
            .call()
            .ok()
            .and_then(|mut response| response.body_mut().read_to_string().ok())
            .and_then(|text| serde_json::from_str::<Value>(&text).ok());
        if let Some(document) = document {
            *self.metrics.lock().unwrap() = Some((now_millis(), document));
        }
    }

    /// The retained output, the exit status if finished, and a receiver of later events.
    fn subscribe(&self) -> (Vec<String>, Option<i32>, mpsc::Receiver<Event>) {
        let mut log = self.log.lock().unwrap();
        let (sender, receiver) = mpsc::channel();
        if log.exit.is_none() {
            log.subscribers.push(sender);
        }
        (
            log.lines.iter().cloned().collect(),
            log.exit.map(|(code, _)| code),
            receiver,
        )
    }
}

// ---- state -------------------------------------------------------------------------------------

/// Authenticated metadata extracted from a verified core before publication.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedCoreMeta {
    pub model_id: String,
    pub hardware: String,
    pub tensor_parallel: u32,
    pub dp_ep: bool,
    pub envelope: [u8; 32],
}

/// Verifies a core's stored data at `primary` for `rank` (None for a complete copy),
/// optional `tensor_parallel` deployment size, and optional `expected_envelope` against
/// the publisher's signing key.
pub type Verifier = Box<
    dyn Fn(
            &Path,
            Option<usize>,
            Option<u32>,
            Option<&str>,
            Option<[u8; 32]>,
            &Publisher,
        ) -> Result<Option<VerifiedCoreMeta>, Failure>
        + Send
        + Sync,
>;

/// The marker a core cache directory holds once its stored data verified.
const VERIFIED: &str = ".verified";
/// Successful runs retained for STATUS and ATTACH; failures require explicit removal.
const RETAINED_GROUPS: usize = 16;
const SUCCESS_RETENTION: Duration = Duration::from_secs(5 * 60);

/// Bound successful history by time since exit and count. Preserve running and failed ranks.
fn prune_groups(groups: &mut Vec<Arc<Group>>, now: Instant) {
    groups.retain(|group| group.retained_at(now));
    let mut excess = groups
        .iter()
        .filter(|group| group.exit() == Some(0))
        .count()
        .saturating_sub(RETAINED_GROUPS);
    groups.retain(|group| {
        if excess > 0 && group.exit() == Some(0) {
            excess -= 1;
            false
        } else {
            true
        }
    });
}

/// Enumerates the host's GPUs.
pub type Gpus = Box<dyn Fn() -> Result<Vec<Gpu>, Failure> + Send + Sync>;

fn open_verified_core(
    primary: &Path,
    publisher: &Publisher,
    rank: Option<usize>,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
) -> Result<VerifiedCore, Failure> {
    let publishers = std::slice::from_ref(publisher);
    match NativeResources::core_format(primary).map_err(|e| e.to_string())? {
        CoreFormat::Payload => {
            let rank_id = rank
                .map(|r| {
                    u32::try_from(r)
                        .map_err(|_| Failure::from("rank id exceeds the core rank domain"))
                })
                .transpose()?;
            if let Some(id) = deployment_id {
                VerifiedCore::open_deployment_id(primary, publishers, id, rank_id)
            } else if let Some(tp) = tensor_parallel {
                VerifiedCore::open_tensor_parallel(primary, publishers, tp, rank_id)
            } else {
                VerifiedCore::open(primary, publishers, rank)
            }
        }
        CoreFormat::Legacy => VerifiedCore::open(primary, publishers, rank),
    }
    .map_err(|e| Failure::from(e.to_string()))
}

fn verify_core(
    primary: &Path,
    rank: Option<usize>,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
    expected_envelope: Option<[u8; 32]>,
    publisher: &Publisher,
) -> Result<Option<VerifiedCoreMeta>, Failure> {
    let core = open_verified_core(primary, publisher, rank, tensor_parallel, deployment_id)?;
    let envelope = core.envelope_digest();
    if let Some(expected) = expected_envelope
        && envelope != expected
    {
        return Err("staged core signed envelope differs from the grant".into());
    }
    core.verify_stored_data().map_err(|e| e.to_string())?;
    let identity = core.identity().map_err(|e| e.to_string())?;
    let dp_ep = core.parallelism().map_err(|e| e.to_string())?.is_dp_ep();
    Ok(Some(VerifiedCoreMeta {
        model_id: identity.model,
        hardware: identity.hardware,
        tensor_parallel: identity.tensor_parallel,
        dp_ep,
        envelope,
    }))
}

type SpawnRequest = (Command, mpsc::SyncSender<std::io::Result<std::process::Child>>);

/// Persistent thread that forks rank processes on behalf of per-connection RPC handlers.
///
/// Linux `PR_SET_PDEATHSIG` fires when the spawning thread exits, not only when the parent
/// process exits. Spawning ranks from a dedicated thread owned by `Agent` keeps detached ranks
/// alive after the controller's `RUN` session disconnects while still delivering `SIGTERM` if
/// the agent process dies.
struct RankSpawner {
    state: Mutex<Option<(mpsc::Sender<SpawnRequest>, thread::JoinHandle<()>)>>,
}

impl RankSpawner {
    fn new() -> Self {
        Self {
            state: Mutex::new(None),
        }
    }

    fn spawn(&self, command: Command) -> std::io::Result<std::process::Child> {
        let tx = {
            let mut guard = self.state.lock().unwrap();
            if guard.is_none() {
                let (tx, rx) = mpsc::channel::<SpawnRequest>();
                let handle = thread::Builder::new()
                    .name("orbit-rank-spawner".into())
                    .spawn(move || {
                        while let Ok((mut command, reply)) = rx.recv() {
                            let _ = reply.send(command.spawn());
                        }
                    })?;
                *guard = Some((tx, handle));
            }
            guard.as_ref().unwrap().0.clone()
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send((command, reply_tx))
            .map_err(|_| std::io::Error::other("orbit rank spawner stopped"))?;
        reply_rx
            .recv()
            .map_err(|_| std::io::Error::other("orbit rank spawner exited"))?
    }
}

impl Drop for RankSpawner {
    fn drop(&mut self) {
        if let Some((tx, handle)) = self.state.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            drop(tx);
            let _ = handle.join();
        }
    }
}

pub struct Agent {
    pub dir: AgentDir,
    pub key: Key,
    /// Agent auxiliary cache (`bin/` executable overrides, `publishers/` profiles).
    pub cache: PathBuf,
    /// Managed `helios::core::cache::Root` shared with `flare run`, `flare download`, and
    /// `flare models`.
    pub core_cache: PathBuf,
    pub name: String,
    /// Host-local Hugging Face cache from this agent's configuration; never from a controller.
    hub_cache: Option<PathBuf>,
    /// The RoCE devices this agent's configuration admits for fabric transfers.
    roce: Selection,
    /// The executable running this agent, also used for serving unless RUN overrides it.
    executable: PathBuf,
    pins: Pins,
    /// Groups started by this agent, oldest first; finished ones are retained up to a limit.
    groups: Mutex<Vec<Arc<Group>>>,
    spawner: RankSpawner,
    verifier: Verifier,
    /// True for production `Agent::new`; checks metadata envelope before launching `flare run`.
    verify_envelope_on_run: bool,
    gpus: Gpus,
    /// The GPU inventory the sampler last read, with the Unix millisecond it was read.
    sampled_gpus: Mutex<Option<(u64, Vec<Gpu>)>>,
    #[cfg(test)]
    fabric_endpoints: Option<Vec<u8>>,
}

/// How often the sampler reads GPUs and scrapes running rank-zero groups.
const SAMPLE_PERIOD: Duration = Duration::from_secs(1);

/// Parse `<export>-<len>-rank<R>` into `(<export>, R)` when a directory name follows that form.
fn parse_rank_directory(directory: &str) -> Option<(&str, usize)> {
    let (prefix, rank) = parse_rank_selector(directory)?;
    let (export, len_str) = prefix.rsplit_once('-')?;
    if export.is_empty() || len_str.parse::<u64>().is_err() {
        return None;
    }
    Some((export, rank))
}

/// Parse `<export>-rank<R>` selector (written by `distribution::receive_rank`) into `(<export>, R)`.
fn parse_rank_selector(selector: &str) -> Option<(&str, usize)> {
    let (export, rank_str) = selector.rsplit_once("-rank")?;
    if export.is_empty() {
        return None;
    }
    let rank: usize = rank_str.parse().ok()?;
    Some((export, rank))
}

/// Build a valid `helios::core::cache` entry ID (`1..=128` chars in `[A-Za-z0-9._+-]`).
fn orbit_entry_id(platform: &str, tensor_parallel: u32, dp_ep: bool, directory: &str) -> String {
    let sanitized: String = directory
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '+' | '-') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = sanitized.trim_start_matches('.');
    let raw = if !platform.is_empty() && dp_ep && tensor_parallel >= 2 {
        format!("{platform}-dp{tensor_parallel}ep{tensor_parallel}-{trimmed}")
    } else if !platform.is_empty() && tensor_parallel > 0 {
        format!("{platform}-tp{tensor_parallel}-{trimmed}")
    } else if !trimmed.is_empty() {
        format!("orbit-{trimmed}")
    } else {
        "orbit-core".to_owned()
    };
    let mut id: String = raw.chars().take(112).collect();
    if id.is_empty() || id.starts_with('.') {
        id = "orbit-core".to_owned();
    }
    id
}

/// Move all non-hidden files from `source_root` into `dest_root`, renaming `primary_name` at the
/// root to `model.safetensors`, and return the sorted entry-relative filenames.
fn move_staged_tree(
    source_root: &Path,
    relative: &Path,
    dest_root: &Path,
    primary_name: &str,
    files: &mut Vec<String>,
) -> Result<(), Failure> {
    let current = if relative.as_os_str().is_empty() {
        source_root.to_path_buf()
    } else {
        source_root.join(relative)
    };
    for item in fs::read_dir(&current)? {
        let item = item?;
        let name = item.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') {
            continue;
        }
        let rel = if relative.as_os_str().is_empty() {
            PathBuf::from(&name)
        } else {
            relative.join(&name)
        };
        let src = item.path();
        if src.is_dir() {
            move_staged_tree(source_root, &rel, dest_root, primary_name, files)?;
        } else if src.is_file() {
            let dest_rel = if relative.as_os_str().is_empty() && name_str == primary_name {
                PathBuf::from("model.safetensors")
            } else {
                rel
            };
            let dst = dest_root.join(&dest_rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::rename(&src, &dst)?;
            files.push(dest_rel.to_string_lossy().into_owned());
        }
    }
    if relative.as_os_str().is_empty() {
        files.sort();
    }
    Ok(())
}

/// Collect regular non-hidden file entries and total allocated disk bytes under `root`.
fn entry_inventory(
    root: &Path,
    relative: &Path,
    files: &mut Vec<Value>,
    bytes: &mut u64,
) {
    use std::os::unix::fs::MetadataExt;
    let current = if relative.as_os_str().is_empty() {
        root.to_path_buf()
    } else {
        root.join(relative)
    };
    let Ok(entries) = fs::read_dir(&current) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for path in paths {
        let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            continue;
        };
        let Ok(metadata) = fs::metadata(&path) else {
            continue;
        };
        if metadata.is_dir() {
            if !name.starts_with('.') {
                let rel = if relative.as_os_str().is_empty() {
                    PathBuf::from(&name)
                } else {
                    relative.join(&name)
                };
                entry_inventory(root, &rel, files, bytes);
            }
            continue;
        }
        *bytes += metadata.blocks() * 512;
        if !name.starts_with('.') {
            let display = if relative.as_os_str().is_empty() {
                name
            } else {
                relative.join(&name).to_string_lossy().into_owned()
            };
            files.push(json!({"name": display, "size": metadata.len()}));
        }
    }
}

fn canonical_core_cache(path: PathBuf) -> Result<PathBuf, Failure> {
    let _ = CacheRoot::open(&path).map_err(|e| Failure::from(e.to_string()))?;
    Ok(fs::canonicalize(&path)?)
}

fn entry_file_path(entry: &CacheEntry, primary: &str, name: &str) -> PathBuf {
    if name == primary {
        entry.directory().join("model.safetensors")
    } else {
        entry.directory().join(name)
    }
}

impl Agent {
    pub fn new(dir: AgentDir, cache: PathBuf) -> Result<Self, Failure> {
        let mut agent = Self::with_fakes(dir, cache, Box::new(verify_core), Box::new(gpu::enumerate))?;
        agent.verify_envelope_on_run = true;
        Ok(agent)
    }

    /// An agent verifying fetched cores with `verifier` and enumerating GPUs with `gpus`
    /// instead of Helios and NVML.
    pub fn with_fakes(
        dir: AgentDir,
        cache: PathBuf,
        verifier: Verifier,
        gpus: Gpus,
    ) -> Result<Self, Failure> {
        let key = dir.key()?;
        for directory in ["bin", "publishers"] {
            fs::create_dir_all(cache.join(directory))?;
        }
        let core_cache = canonical_core_cache(cache::cores_directory(&cache))?;
        let agent = Self {
            dir,
            key,
            cache,
            core_cache,
            name: super::hostname(),
            hub_cache: None,
            roce: Selection::default(),
            executable: std::env::current_exe()?,
            pins: Pins::default(),
            groups: Mutex::new(Vec::new()),
            spawner: RankSpawner::new(),
            verifier,
            verify_envelope_on_run: false,
            gpus,
            sampled_gpus: Mutex::new(None),
            #[cfg(test)]
            fabric_endpoints: None,
        };
        agent.init_core_cache()?;
        Ok(agent)
    }

    /// Override the managed `helios::core::cache::Root` from `--core-cache` or `[paths].core_cache`.
    pub fn with_core_cache(mut self, core_cache: PathBuf) -> Result<Self, Failure> {
        self.core_cache = canonical_core_cache(core_cache)?;
        self.init_core_cache()?;
        Ok(self)
    }

    fn init_core_cache(&self) -> Result<(), Failure> {
        let _ = self.core_root()?;
        let staging_cores = cache::cores_directory(&self.staging_root());
        fs::create_dir_all(&staging_cores)?;
        for removed in cache::evict(&staging_cores, &self.pins)? {
            eprintln!("removed abandoned staging {}", removed.display());
        }
        Ok(())
    }

    /// Isolated staging area on the same filesystem as `core_cache` for in-flight `PUT` and
    /// `TRANSFER` assembly before verification and publication into `helios::core::cache::Root`.
    pub(crate) fn staging_root(&self) -> PathBuf {
        self.core_cache.join("staging").join("orbit")
    }

    pub(crate) fn core_root(&self) -> Result<CacheRoot, Failure> {
        CacheRoot::open(&self.core_cache).map_err(|e| Failure::from(e.to_string()))
    }

    /// Resolve a published verified Orbit or serving-bootstrap entry in `core_cache`.
    #[cfg(test)]
    pub(crate) fn resolve_orbit_entry(&self, directory: &str) -> Result<Option<CacheEntry>, Failure> {
        self.resolve_orbit_entry_matching(directory, None)
    }

    /// Resolve a published verified Orbit or serving-bootstrap entry in `core_cache`, requiring
    /// its recorded signed envelope digest to match `expected_envelope` when provided.
    pub(crate) fn resolve_orbit_entry_matching(
        &self,
        directory: &str,
        expected_envelope: Option<[u8; 32]>,
    ) -> Result<Option<CacheEntry>, Failure> {
        let root = self.core_root()?;
        let matches = |record: &helios_cache::SourceRef| -> bool {
            match expected_envelope {
                None => true,
                Some(expected) => record.expected_envelope() == Some(expected),
            }
        };
        if let Some((record, entry)) = root
            .resolve_source_ref_record(&format!("orbit:{directory}"))
            .map_err(|e| Failure::from(e.to_string()))?
            && matches(&record)
        {
            return Ok(Some(entry));
        }
        if let Some((export, rank)) = parse_rank_directory(directory)
            && let Some((record, entry)) = root
                .resolve_source_ref_record(&format!("{export}-rank{rank}"))
                .map_err(|e| Failure::from(e.to_string()))?
            && matches(&record)
        {
            return Ok(Some(entry));
        }
        Ok(None)
    }

    /// Commit a verified staged directory into `helios::core::cache::Root` and publish lookup
    /// selectors shared with `distribution::receive_rank`, `orbit cores`, and placement.
    fn publish_orbit_entry(
        &self,
        staged_dir: &Path,
        grant: &Grant,
        rank: usize,
        directory: &str,
        verified_meta: Option<VerifiedCoreMeta>,
    ) -> Result<CacheEntry, Failure> {
        let root = self.core_root()?;
        let (model_key, platform, tensor_parallel, dp_ep, envelope, real_core) =
            if let Some(verified) = verified_meta {
                let key = helios_cache::model_key(&verified.model_id)
                    .unwrap_or_else(|_| "orbit".to_owned());
                (
                    key,
                    verified.hardware,
                    verified.tensor_parallel,
                    verified.dp_ep,
                    verified.envelope,
                    true,
                )
            } else {
                let fallback_model = if grant.name.is_empty() {
                    grant.core.export.as_str()
                } else {
                    grant.name.as_str()
                };
                let key = helios_cache::model_key(fallback_model)
                    .unwrap_or_else(|_| "orbit".to_owned());
                (
                    key,
                    String::new(),
                    grant
                        .core
                        .tensor_parallel
                        .unwrap_or(grant.members.len() as u32),
                    false,
                    grant.core.envelope_digest,
                    false,
                )
            };

        let base_id = orbit_entry_id(&platform, tensor_parallel, dp_ep, directory);
        let staging = match root.stage_named(&model_key, &base_id) {
            Ok(staging) => staging,
            Err(_) => {
                let suffix = hex(&super::random(4)?);
                let unique = format!("{base_id}-{suffix}");
                root.stage_named(&model_key, &unique)
                    .map_err(|e| Failure::from(e.to_string()))?
            }
        };
        let mut entry_files = Vec::new();
        let move_result = move_staged_tree(
            staged_dir,
            Path::new(""),
            staging.directory(),
            grant.primary(),
            &mut entry_files,
        );
        if let Err(error) = move_result {
            staging.abort();
            return Err(error);
        }
        let entry = staging.commit().map_err(|e| Failure::from(e.to_string()))?;
        let _ = fs::remove_dir_all(staged_dir);
        let marker_result = (|| -> Result<(), Failure> {
            fs::write(
                entry.directory().join(VERIFIED),
                format!("{} {}\n", grant.primary(), grant.core.length),
            )?;
            if real_core {
                crate::distribution::write_verified_marker_for(
                    entry.directory(),
                    envelope,
                    &grant.core.export,
                    rank,
                    &entry_files,
                )?;
            }
            Ok(())
        })();
        if let Err(error) = marker_result {
            let model = entry.model().to_owned();
            let id = entry.id().to_owned();
            drop(entry);
            let _ = root.remove(&model, &id, false);
            return Err(error);
        }
        root.publish_source_ref(
            &format!("orbit:{directory}"),
            &grant.core.export,
            &entry,
            envelope,
        )
        .map_err(|e| Failure::from(e.to_string()))?;
        if rank > 0 {
            root.publish_source_ref(
                &format!("{}-rank{rank}", grant.core.export),
                &grant.core.export,
                &entry,
                envelope,
            )
            .map_err(|e| Failure::from(e.to_string()))?;
        } else {
            root.publish_source_ref(
                &format!("{}-complete", grant.core.export),
                &grant.core.export,
                &entry,
                envelope,
            )
            .map_err(|e| Failure::from(e.to_string()))?;
        }
        Ok(entry)
    }

    /// Select the host-local Hugging Face cache from the agent process's own configuration.
    fn with_hub_cache(mut self, hub_cache: Option<PathBuf>) -> Self {
        self.hub_cache = hub_cache;
        self
    }

    /// Select the RoCE devices for fabric transfers from the agent process's own configuration,
    /// the devices serving ranks on this host route over.
    fn with_roce(mut self, roce: Selection) -> Self {
        self.roce = roce;
        self
    }

    /// Read the GPUs and every running rank zero's metrics once.
    pub fn sample(&self) {
        if let Ok(gpus) = (self.gpus)() {
            *self.sampled_gpus.lock().unwrap() = Some((now_millis(), gpus));
        }
        for group in self.groups().iter().filter(|g| g.running()) {
            group.scrape();
        }
    }

    /// The METRICS reply: the sampled GPUs with their holders, and every group with its latest
    /// metrics document.
    fn metrics(&self) -> Value {
        let groups = self.groups();
        let (gpus_at, gpus) = self
            .sampled_gpus
            .lock()
            .unwrap()
            .clone()
            .unwrap_or((0, Vec::new()));
        json!({
            "at": now_millis(),
            "gpus_at": gpus_at,
            "gpus": gpus
                .iter()
                .map(|gpu| {
                    let holder = groups
                        .iter()
                        .find(|g| g.running() && g.gpus.contains(&gpu.uuid))
                        .map(|g| g.id.clone());
                    let mut value = serde_json::to_value(gpu).unwrap_or(Value::Null);
                    value["group"] = holder.into();
                    value
                })
                .collect::<Vec<_>>(),
            "groups": groups
                .iter()
                .map(|g| {
                    let (metrics_at, metrics) = g
                        .metrics
                        .lock()
                        .unwrap()
                        .clone()
                        .map_or((Value::Null, Value::Null), |(at, m)| (at.into(), m));
                    json!({
                        "id": g.id,
                        "name": g.name,
                        "rank": g.rank,
                        "gpus": g.gpus,
                        "running": g.running(),
                        "exit": g.exit(),
                        "uptime_seconds": g.started.elapsed().as_secs(),
                        "metrics_at": metrics_at,
                        "metrics": metrics,
                    })
                })
                .collect::<Vec<_>>(),
        })
    }

    pub fn hello(&self) -> Result<Hello, Failure> {
        Ok(Hello {
            version: PROTOCOL_VERSION,
            kind: "node".into(),
            name: self.name.clone(),
            public_key: self.key.public().to_hex(),
            controllers_revision: self.dir.controllers()?.map_or(0, |(_, set)| set.revision),
            free_bytes: free_bytes(&self.core_cache),
            executable: Some(self.executable.clone()),
            download_progress: true,
            roce_hairpin: true,
            sleep: true,
        })
    }

    fn is_controller(&self, key: &PublicKey) -> Result<bool, Failure> {
        Ok(self
            .dir
            .controllers()?
            .is_some_and(|(_, set)| set.contains(key)))
    }

    /// Verify a grant against this node's controllers and reject expired grants.
    fn grant(&self, signed: &Value) -> Result<Grant, Failure> {
        let signed: Signed = serde_json::from_value(signed.clone())?;
        let Some((_, set)) = self.dir.controllers()? else {
            return Err("this node is not paired with any controller".into());
        };
        let grant: Grant = signed.verify(|k| set.contains(k))?;
        if grant.members.is_empty() || grant.core.files.is_empty() {
            return Err("grant names no members or files".into());
        }
        if !grant.current(now()) {
            return Err(GRANT_EXPIRED.into());
        }
        Ok(grant)
    }

    fn groups(&self) -> Vec<Arc<Group>> {
        let mut groups = self.groups.lock().unwrap();
        // The sampler calls this even when no controller is connected or launching work.
        prune_groups(&mut groups, Instant::now());
        groups.clone()
    }

    /// The group a request names, or the only group when it names none.
    fn find_group(&self, id: Option<&str>) -> Result<Arc<Group>, Failure> {
        let groups = self.groups();
        match id {
            Some(id) => groups
                .iter()
                .find(|g| g.id == id)
                .cloned()
                .ok_or_else(|| format!("group {id} is not on this node").into()),
            None => match groups.as_slice() {
                [] => Err("no group has run on this node".into()),
                [only] => Ok(only.clone()),
                several => Err(format!(
                    "several groups are on this node; name one: {}",
                    several
                        .iter()
                        .map(|g| g.id.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
                .into()),
            },
        }
    }

    /// Verified Orbit and serving-bootstrap core entries in `core_cache`.
    fn cores(&self) -> Vec<Value> {
        let Ok(root) = self.core_root() else {
            return Vec::new();
        };
        let Ok(refs) = root.source_refs() else {
            return Vec::new();
        };
        let mut by_name: BTreeMap<String, CacheEntry> = BTreeMap::new();
        let mut orbit_entries: std::collections::HashSet<(String, String)> =
            std::collections::HashSet::new();
        for reference in &refs {
            let Some(name) = reference.selector().strip_prefix("orbit:") else {
                continue;
            };
            if let Ok(Some((_, entry))) = root.resolve_source_ref_record(reference.selector()) {
                orbit_entries.insert((entry.model().to_owned(), entry.id().to_owned()));
                by_name.entry(name.to_owned()).or_insert(entry);
            }
        }
        for reference in &refs {
            if reference.selector().starts_with("orbit:") {
                continue;
            }
            let Some((export, rank)) = parse_rank_selector(reference.selector()) else {
                continue;
            };
            if let Ok(Some((_, entry))) = root.resolve_source_ref_record(reference.selector()) {
                if orbit_entries.contains(&(entry.model().to_owned(), entry.id().to_owned())) {
                    continue;
                }
                let Ok(meta) = fs::metadata(entry.directory().join("model.safetensors")) else {
                    continue;
                };
                let name = format!("{export}-{}-rank{rank}", meta.len());
                by_name.entry(name).or_insert(entry);
            }
        }
        let mut cores = Vec::with_capacity(by_name.len());
        for (name, entry) in &by_name {
            let directory = entry.directory();
            let mut files = Vec::new();
            let mut bytes = 0u64;
            entry_inventory(directory, Path::new(""), &mut files, &mut bytes);
            let verified = directory.join(VERIFIED).is_file()
                || directory.join(".flare-verified.json").is_file();
            cores.push(json!({
                "name": name,
                "files": files,
                "verified": verified,
                "bytes": bytes,
            }));
        }
        // Also report unverified staged directories (e.g. after PUT, before TRANSFER verification).
        if let Ok(entries) = fs::read_dir(cache::cores_directory(&self.staging_root())) {
            let mut staged: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_dir()
                        && !p
                            .file_name()
                            .is_none_or(|n| n.to_string_lossy().starts_with('.'))
                })
                .collect();
            staged.sort();
            for directory in staged {
                let name = directory
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                if by_name.contains_key(&name) {
                    continue;
                }
                let mut files = Vec::new();
                let mut bytes = 0u64;
                entry_inventory(&directory, Path::new(""), &mut files, &mut bytes);
                cores.push(json!({
                    "name": name,
                    "files": files,
                    "verified": false,
                    "bytes": bytes,
                }));
            }
        }
        cores
    }
}

/// Serve sessions on `listen` until killed.
pub fn serve(
    listen: &str,
    dir: AgentDir,
    cache: PathBuf,
    core_cache: PathBuf,
    hub_cache: PathBuf,
    roce: Selection,
) -> Result<(), Failure> {
    let listener =
        TcpListener::bind(listen).map_err(|e| format!("cannot listen on {listen}: {e}"))?;
    let agent = Arc::new(
        Agent::new(dir, cache)?
            .with_core_cache(core_cache)?
            .with_hub_cache(Some(hub_cache))
            .with_roce(roce),
    );
    eprintln!(
        "flare agent {} ({}) listening on {}; core cache {}; {}",
        agent.name,
        agent.key.public().fingerprint(),
        listener.local_addr()?,
        agent.core_cache.display(),
        match agent.dir.controllers()? {
            Some((_, set)) => format!("controller set revision {}", set.revision),
            None => "unpaired".to_owned(),
        }
    );
    serve_on(listener, agent)
}

pub fn serve_on(listener: TcpListener, agent: Arc<Agent>) -> Result<(), Failure> {
    {
        let agent = agent.clone();
        thread::spawn(move || {
            loop {
                agent.sample();
                thread::sleep(SAMPLE_PERIOD);
            }
        });
    }
    let active_sessions = Arc::new(AtomicUsize::new(0));
    let preauth_sessions = Arc::new(AtomicUsize::new(0));
    for connection in listener.incoming() {
        let Ok(stream) = connection else { continue };
        let Some(session_guard) = SlotGuard::try_acquire(&active_sessions, MAX_SESSIONS) else {
            let peer = stream
                .peer_addr()
                .map(|a| a.to_string())
                .unwrap_or_default();
            eprintln!("shedding connection from {peer}: active session limit ({MAX_SESSIONS}) reached");
            drop(stream);
            continue;
        };
        let Some(preauth_guard) = SlotGuard::try_acquire(&preauth_sessions, MAX_PREAUTH_SESSIONS)
        else {
            let peer = stream
                .peer_addr()
                .map(|a| a.to_string())
                .unwrap_or_default();
            eprintln!(
                "shedding connection from {peer}: pre-auth session limit ({MAX_PREAUTH_SESSIONS}) reached"
            );
            drop(stream);
            continue;
        };
        let agent = agent.clone();
        thread::spawn(move || {
            let _session_guard = session_guard;
            let peer = stream
                .peer_addr()
                .map(|a| a.to_string())
                .unwrap_or_default();
            if let Err(error) = session(&agent, stream, Some(preauth_guard)) {
                eprintln!("{peer}: {error}");
            }
        });
    }
    Ok(())
}

fn session(
    agent: &Arc<Agent>,
    stream: TcpStream,
    mut preauth_guard: Option<SlotGuard>,
) -> Result<(), Failure> {
    let mut session = Session::accept(stream, &agent.key)?;
    let hello = exchange_hello(&mut session, &agent.hello()?)?;
    let mut pinned = Pinned::new(&agent.pins);
    // Downloads and staged entries stay leased for this controller session, which is the window in
    // which its transfers read those entries, and drop when the session ends.
    let mut downloads: Vec<CacheEntry> = Vec::new();
    let mut staged_leases: BTreeMap<PathBuf, cache::Lease> = BTreeMap::new();
    let mut timeouts_cleared = false;
    loop {
        if !timeouts_cleared && agent.is_controller(&session.remote())? {
            preauth_guard = None;
            session.clear_timeouts()?;
            timeouts_cleared = true;
        }
        let (tag, length) = match session.read_header() {
            Ok(header) => header,
            Err(_) => return Ok(()),
        };
        let authorized = agent.is_controller(&session.remote())?;
        if authorized && !timeouts_cleared {
            preauth_guard = None;
            session.clear_timeouts()?;
            timeouts_cleared = true;
        }
        let result = match tag {
            frame::PAIR => {
                let request = json_body(&mut session, length)?;
                pair(agent, &mut session, &hello, &request)
            }
            frame::FETCH => {
                let request = json_body(&mut session, length)?;
                match fetch(agent, &mut session, &mut pinned, &mut preauth_guard, &request) {
                    Ok(()) => continue,
                    Err(error) => Err(error),
                }
            }
            frame::FETCH_FABRIC => {
                let request = json_body(&mut session, length)?;
                match fetch_fabric(agent, &mut session, &mut pinned, &mut preauth_guard, &request) {
                    Ok(()) => continue,
                    Err(error) => Err(error),
                }
            }
            _ if !authorized => Err(format!(
                "{} is not an authorized controller of this node",
                session.remote().fingerprint()
            )
            .into()),
            frame::CONTROLLERS => {
                let record: Signed = serde_json::from_value(json_body(&mut session, length)?)?;
                agent
                    .dir
                    .apply_controllers(&record)
                    .map(|set| json!({"revision": set.revision}).to_string().into_bytes())
            }
            frame::HAVE => {
                let request = json_body(&mut session, length)?;
                have(agent, &mut pinned, &mut downloads, &request)
            }
            frame::PUT => put(agent, &mut session, &mut pinned, &mut staged_leases, length),
            frame::TRANSFER => {
                let request = json_body(&mut session, length)?;
                transfer(
                    agent,
                    &mut pinned,
                    &mut downloads,
                    &mut staged_leases,
                    &request,
                )
            }
            frame::RUN | frame::ATTACH => {
                let request = json_body(&mut session, length)?;
                let started = if tag == frame::RUN {
                    run(agent, &request)
                } else {
                    attach(agent, &request)
                };
                match started {
                    Ok(group) => {
                        session.ok(json!({"pid": group.pid, "group": group.id})
                            .to_string()
                            .as_bytes())?;
                        return stream_group(&mut session, &group);
                    }
                    Err(error) => Err(error),
                }
            }
            frame::STOP => {
                let request = json_body(&mut session, length)?;
                stop(agent, &request)
            }
            frame::SLEEP => {
                let request = json_body(&mut session, length)?;
                sleep_group(agent, &request)
            }
            frame::WAKE => {
                let request = json_body(&mut session, length)?;
                wake_group(agent, &request)
            }
            frame::REMOVE => {
                let request = json_body(&mut session, length)?;
                remove(agent, &request)
            }
            frame::STATUS => {
                let request = json_body(&mut session, length)?;
                status(agent, &request)
            }
            frame::FABRIC => {
                session.read_body(length, FRAME_LIMIT)?;
                #[cfg(test)]
                if let Some(endpoints) = &agent.fabric_endpoints {
                    session.ok(endpoints)?;
                    continue;
                }
                super::fabric::discover(&agent.roce)
            }
            frame::METRICS => {
                session.read_body(length, FRAME_LIMIT)?;
                Ok(agent.metrics().to_string().into_bytes())
            }
            frame::GET => {
                let request = json_body(&mut session, length)?;
                match get(&mut session, &request) {
                    Ok(()) => continue,
                    Err(error) => Err(error),
                }
            }
            frame::STAT => {
                let request = json_body(&mut session, length)?;
                stat(&request)
            }
            frame::DOWNLOAD => {
                let mut request: DownloadRequest =
                    serde_json::from_value(json_body(&mut session, length)?)?;
                request.options = node_download_options(
                    agent.hub_cache.as_deref(),
                    &agent.core_cache,
                    request.options,
                );
                if hello.download_progress {
                    let storage = storage_estimate(&request.options);
                    let counters = flare_helios::core::progress::AcquisitionProgress::new();
                    let observed = counters.clone();
                    let result = watch_download(
                        &observed,
                        move || download(request, Some(counters)),
                        |snapshot| {
                            let body = json!({
                                "downloaded": snapshot.network_bytes,
                                "total": snapshot.network_total,
                                "verified": snapshot.verification_bytes,
                                "storage": storage,
                            });
                            session
                                .write_frame(frame::DOWNLOAD_PROGRESS, &serde_json::to_vec(&body)?)
                        },
                    );
                    match result {
                        Ok((reply, entry)) => {
                            let mut reply: Value = serde_json::from_slice(&reply)?;
                            let snapshot = observed.snapshot();
                            reply["downloaded"] = snapshot.network_bytes.into();
                            reply["total"] = snapshot.network_total.into();
                            reply["verified"] = snapshot.verification_bytes.into();
                            reply["storage"] = serde_json::to_value(storage)?;
                            downloads.push(entry);
                            Ok(serde_json::to_vec(&reply)?)
                        }
                        Err(error) => Err(error),
                    }
                } else {
                    match download(request, None) {
                        Ok((reply, entry)) => {
                            downloads.push(entry);
                            Ok(reply)
                        }
                        Err(error) => Err(error),
                    }
                }
            }
            _ => Err(format!("unknown request {tag}").into()),
        };
        match result {
            Ok(reply) => session.ok(&reply)?,
            Err(error) => {
                session.error(&error.to_string())?;
                return Err(error);
            }
        }
    }
}

fn constant_time_equal(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

fn pair(
    agent: &Agent,
    session: &mut Session,
    hello: &Hello,
    request: &Value,
) -> Result<Vec<u8>, Failure> {
    if agent.dir.controllers()?.is_some() {
        return Err("this node is paired; add controllers with `flare orbit controllers add` or run `flare agent reset` on it".into());
    }
    let record: Signed = serde_json::from_value(request["controllers"].clone())
        .map_err(|_| "pairing needs the controller-set record")?;
    if record.signer()? != session.remote() {
        return Err("the controller-set record must be signed by the pairing controller".into());
    }
    let mut reply = json!({
        "name": agent.name,
        "public_key": agent.key.public().to_hex(),
        "fingerprint": agent.key.public().fingerprint(),
    });
    let hash = *session.handshake_hash();
    match (agent.dir.join_code()?, request["proof"].as_str()) {
        (Some(code), Some(proof)) => {
            let expected = hmac_sha256(&code.key, &[b"controller".as_slice(), &hash].concat());
            if !constant_time_equal(&super::unhex(proof)?, &expected) {
                return Err("join code proof rejected".into());
            }
            let set = agent.dir.apply_controllers(&record)?;
            agent.dir.consume_join_code()?;
            agent.dir.clear_accept_first();
            reply["proof"] = hex(&hmac_sha256(
                &code.key,
                &[b"node".as_slice(), &hash].concat(),
            ))
            .into();
            reply["revision"] = set.revision.into();
        }
        _ if agent.dir.accept_first() => {
            let set = agent.dir.apply_controllers(&record)?;
            agent.dir.clear_accept_first();
            agent.dir.consume_join_code()?;
            reply["revision"] = set.revision.into();
        }
        (Some(_), None) => return Err("this node requires its join code".into()),
        (None, _) => {
            return Err(
                "this node accepts no pairing: install it with a join code or --accept-first"
                    .into(),
            );
        }
    }
    eprintln!(
        "paired with controller {} ({})",
        hello.name,
        session.remote().fingerprint()
    );
    Ok(reply.to_string().into_bytes())
}

fn parse_expected_envelope(request: &Value) -> Result<Option<[u8; 32]>, Failure> {
    let Some(value) = request.get("envelope_digest").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let digest: [u8; 32] =
        serde_json::from_value(value.clone()).map_err(|_| "invalid envelope_digest")?;
    Ok((digest != [0u8; 32]).then_some(digest))
}

fn have(
    agent: &Agent,
    pinned: &mut Pinned,
    downloads: &mut Vec<CacheEntry>,
    request: &Value,
) -> Result<Vec<u8>, Failure> {
    let size = request["size"].as_u64().ok_or("request lacks size")?;
    let kind = field(request, "kind")?;
    let name = field(request, "name")?;
    if matches!(kind, "core" | "package") {
        let expected_envelope = parse_expected_envelope(request)?;
        if let Some((directory, file)) = name.split_once('/')
            && let Some(entry) = agent.resolve_orbit_entry_matching(directory, expected_envelope)?
        {
            let direct = entry.directory().join(file);
            let primary_alias =
                (!file.contains('/')).then(|| entry.directory().join("model.safetensors"));
            let matched = fs::metadata(&direct)
                .is_ok_and(|m| m.is_file() && m.len() == size)
                || primary_alias.as_ref().is_some_and(|path| {
                    fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == size)
                });
            if matched {
                downloads.push(entry);
                return Ok(vec![1]);
            }
        }
        // Unverified staging files carry no authenticated envelope digest; do not treat them
        // as cache hits when the caller binds the request to a specific signed envelope.
        if expected_envelope.is_some() {
            return Ok(vec![0]);
        }
        let staging = agent.staging_root();
        let held = cache::have(&staging, kind, name, size)?;
        if let Some(path) = &held {
            pinned.pin(cache::unit(&staging, path));
        }
        return Ok(vec![held.is_some() as u8]);
    }
    let held = cache::have(&agent.cache, kind, name, size)?;
    if let Some(path) = &held {
        pinned.pin(cache::unit(&agent.cache, path));
    }
    Ok(vec![held.is_some() as u8])
}

fn put(
    agent: &Agent,
    session: &mut Session,
    pinned: &mut Pinned,
    staged_leases: &mut BTreeMap<PathBuf, cache::Lease>,
    length: u64,
) -> Result<Vec<u8>, Failure> {
    let mut body = session.body();
    let mut prefix = [0u8; 4];
    body.read_exact(&mut prefix)?;
    let header_length = u32::from_le_bytes(prefix) as usize;
    if header_length as u64 + 4 > length || header_length > FRAME_LIMIT as usize {
        return Err("invalid PUT header".into());
    }
    let mut header = vec![0u8; header_length];
    body.read_exact(&mut header)?;
    let request: Value = serde_json::from_slice(&header)?;
    let kind = field(&request, "kind")?;
    let name = field(&request, "name")?;
    let size = request["size"].as_u64().ok_or("request lacks size")?;
    let ranges = cache::ranges_from_json(size, request.get("ranges"))?;
    if cache::range_bytes(&ranges) + 4 + header_length as u64 != length {
        return Err("PUT length does not match its ranges".into());
    }
    if matches!(kind, "core" | "package") {
        // Stage controller-uploaded core files in `core_cache/staging/orbit` until TRANSFER
        // verifies and publishes them into `helios::core::cache::Root`. Never run flat
        // `core_cache::evict` on `core_cache` or managed Helios directories.
        let staging = agent.staging_root();
        let entry = cache::entry(&staging, cache::kind_directory(kind)?, name)?;
        let unit = cache::unit(&staging, &entry);
        staged_leases.remove(&unit);
        let lease = cache::Lease::write(&unit)?;
        let path = cache::store(&staging, kind, name, size, &ranges, &mut body)?;
        let unit = cache::unit(&staging, &path);
        let _ = fs::remove_file(unit.join(VERIFIED));
        pinned.pin(unit.clone());
        staged_leases.insert(unit, lease.downgrade()?);
        for removed in cache::evict(&cache::cores_directory(&staging), &agent.pins)? {
            eprintln!("removed abandoned staging {}", removed.display());
        }
        return Ok(Vec::new());
    }
    let entry = cache::entry(&agent.cache, cache::kind_directory(kind)?, name)?;
    let _lease = cache::Lease::write(&cache::unit(&agent.cache, &entry))?;
    let path = cache::store(&agent.cache, kind, name, size, &ranges, &mut body)?;
    let unit = cache::unit(&agent.cache, &path);
    pinned.pin(unit.clone());
    for removed in cache::evict(unit.parent().unwrap(), &agent.pins)? {
        eprintln!("removed superseded {}", removed.display());
    }
    Ok(Vec::new())
}

/// Fetch the files of a core from another node under a grant, verify them, and publish the
/// verified entry into `helios::core::cache::Root`.
fn transfer(
    agent: &Agent,
    pinned: &mut Pinned,
    downloads: &mut Vec<CacheEntry>,
    staged_leases: &mut BTreeMap<PathBuf, cache::Lease>,
    request: &Value,
) -> Result<Vec<u8>, Failure> {
    let grant = agent.grant(&request["grant"])?;
    let rank = grant
        .member(&agent.key.public())
        .map(|m| m.rank)
        .ok_or("this node is not a member of the grant")?;
    let publisher: Publisher = serde_json::from_value(request["publisher"].clone())
        .map_err(|_| "TRANSFER lacks the publisher profile")?;
    publisher.validate().map_err(|e| e.to_string())?;
    let source_key = PublicKey::from_hex(field(&request["source"], "public_key")?)?;
    let address = field(&request["source"], "address")?;
    let directory = field(request, "directory")?;
    let files = request["files"].as_array().ok_or("request lacks files")?;
    let staging = agent.staging_root();
    let primary = cache::entry(
        &staging,
        "cores",
        &format!("{directory}/{}", grant.primary()),
    )?;
    let staged_dir = primary.parent().unwrap();
    staged_leases.remove(staged_dir);
    let _lease = cache::Lease::write(staged_dir)?;
    // If a verified entry is already published in `helios::core::cache::Root` with a matching
    // signed envelope and holds every requested file at the expected size (and no fresh
    // unverified staging overwrote it), reuse it directly with zero bytes transferred.
    let expected_envelope = grant.core.expected_envelope();
    if !staged_dir.exists()
        && let Some(entry) = agent.resolve_orbit_entry_matching(directory, expected_envelope)?
    {
        let mut all_present = true;
        for file in files {
            let name = field(file, "name")?;
            let size = file["size"].as_u64().ok_or("file lacks size")?;
            let path = entry_file_path(&entry, grant.primary(), name);
            if !fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() == size) {
                all_present = false;
                break;
            }
        }
        if all_present {
            downloads.push(entry);
            return Ok(json!({"received": 0, "verified": false})
                .to_string()
                .into_bytes());
        }
    }
    let fabric_source = if grant.transfer_fabric.is_some() {
        super::fabric::topology(&grant)?;
        if let Some(member) = grant.member(&source_key) {
            if member.rank != super::fabric::source_rank(&grant) {
                return Err("transfer source differs from the fabric core source".into());
            }
            Some(member.rank)
        } else if rank == 0
            && grant
                .core
                .source
                .as_ref()
                .is_some_and(|s| s.public_key == source_key.to_hex())
        {
            None // The one ingress transfer from a source outside the fabric membership.
        } else {
            return Err("fabric transfer source must be a member, or ingress to rank zero".into());
        }
    } else {
        None
    };
    let streams = match request.get("streams") {
        None => 1,
        Some(value) => value
            .as_u64()
            .filter(|n| (1..=64).contains(n))
            .ok_or("transfer streams must be in 1..=64")? as usize,
    };
    if streams > 1 && fabric_source.is_none() {
        return Err("parallel core transfers require fabric endpoints".into());
    }
    let mut received = 0u64;
    for (file_index, file) in files.iter().enumerate() {
        let name = field(file, "name")?;
        let size = file["size"].as_u64().ok_or("file lacks size")?;
        let ranges = cache::ranges_from_json(size, file.get("ranges"))?;
        let entry = format!("{directory}/{name}");
        if let Some(path) = cache::have(&staging, "core", &entry, size)? {
            pinned.pin(cache::unit(&staging, &path));
            continue;
        }
        if source_key == agent.key.public() {
            return Err(format!("{directory}: staged file {name} is missing before verification").into());
        }
        let started = Instant::now();
        let path = if let Some(source) = fabric_source {
            let route = super::fabric::topology(&grant)?.path(source, rank)?;
            eprintln!(
                "{name}: fabric TCP {} ({streams} streams)",
                route
                    .iter()
                    .map(|r| grant.members[*r].name.as_str())
                    .collect::<Vec<_>>()
                    .join(" -> ")
            );
            cache::store_parallel(
                &staging,
                &entry,
                size,
                &ranges,
                streams,
                |stream, part| {
                    let upstream = fabric_upstream(
                        agent,
                        &grant,
                        &json!({
                            "grant": request["grant"], "source_rank": source, "destination_rank": rank,
                            "rail": (file_index + stream) % 2,
                            "name": name, "size": size, "ranges": part,
                        }),
                        rank,
                    )?;
                    Ok(upstream.into_body())
                },
            )?
        } else {
            let mut session = Session::connect(address, &agent.key)?;
            authenticate_source(agent, &mut session, source_key)?;
            session.write_frame(
                frame::FETCH,
                &serde_json::to_vec(&json!({
                    "grant": request["grant"], "name": name, "ranges": ranges,
                }))?,
            )?;
            expect_bytes(&mut session, cache::range_bytes(&ranges))?;
            cache::store(
                &staging,
                "core",
                &entry,
                size,
                &ranges,
                &mut session.body(),
            )?
        };
        let length = cache::range_bytes(&ranges);
        pinned.pin(cache::unit(&staging, &path));
        received += length;
        eprintln!(
            "{name}: received {length} bytes in {:.2}s ({:.1} MiB/s)",
            started.elapsed().as_secs_f64(),
            length as f64 / (1 << 20) as f64 / started.elapsed().as_secs_f64()
        );
    }
    let complete = rank == 0;
    let verified_meta = match (agent.verifier)(
        &primary,
        (!complete).then_some(rank),
        grant.core.tensor_parallel,
        grant.core.deployment_id.as_deref(),
        expected_envelope,
        &publisher,
    ) {
        Ok(meta) => meta,
        Err(error) => {
            let _ = fs::remove_dir_all(staged_dir);
            return Err(format!(
                "{directory}: stored data fetched from {address} failed verification and was removed: {error}"
            )
            .into());
        }
    };
    let published = agent.publish_orbit_entry(staged_dir, &grant, rank, directory, verified_meta)?;
    downloads.push(published);
    for removed in cache::evict(&cache::cores_directory(&staging), &agent.pins)? {
        eprintln!("removed abandoned staging {}", removed.display());
    }
    eprintln!("{directory}: stored data verified");
    Ok(json!({"received": received, "verified": true})
        .to_string()
        .into_bytes())
}

fn authenticate_source(
    agent: &Agent,
    session: &mut Session,
    expected: PublicKey,
) -> Result<(), Failure> {
    exchange_hello(session, &agent.hello()?)?;
    if session.remote() != expected {
        return Err(
            "transfer connection authenticated a different node than the grant names".into(),
        );
    }
    Ok(())
}

fn expect_bytes(session: &mut Session, expected: u64) -> Result<(), Failure> {
    let (tag, length) = session.read_header()?;
    if tag == frame::ERROR {
        return Err(
            String::from_utf8_lossy(&session.read_body(length, FRAME_LIMIT)?)
                .into_owned()
                .into(),
        );
    }
    if tag != frame::OK || length != expected {
        return Err("unexpected byte count or response to core FETCH".into());
    }
    Ok(())
}

fn fabric_request(grant: &Grant, request: &Value) -> Result<(Vec<usize>, usize, u64), Failure> {
    super::fabric::topology(grant)?;
    let rank = |field: &str| -> Result<usize, Failure> {
        let value = request[field]
            .as_u64()
            .ok_or("fabric FETCH lacks rank or rail")?;
        usize::try_from(value).map_err(|_| "fabric FETCH rank overflows".into())
    };
    let source = rank("source_rank")?;
    if source != super::fabric::source_rank(grant) {
        return Err("fabric FETCH source differs from the grant's core source".into());
    }
    let path = super::fabric::topology(grant)?.path(source, rank("destination_rank")?)?;
    let rail = rank("rail")?;
    if rail >= 2 {
        return Err("fabric FETCH rail is outside the fabric capacity".into());
    }
    let name = field(request, "name")?;
    if !grant.core.files.iter().any(|file| file == name) {
        return Err("fabric FETCH file is outside the grant's core".into());
    }
    let size = request["size"]
        .as_u64()
        .ok_or("fabric FETCH lacks file size")?;
    let ranges = cache::ranges_from_json(size, request.get("ranges"))?;
    Ok((path, rail, cache::range_bytes(&ranges)))
}

/// Pull from the preceding rank on the payload path. Every connection stays on one physical link.
fn fabric_upstream(
    agent: &Agent,
    grant: &Grant,
    request: &Value,
    rank: usize,
) -> Result<Session, Failure> {
    let (path, rail, length) = fabric_request(grant, request)?;
    let index = path
        .iter()
        .position(|r| *r == rank)
        .ok_or("node is outside the transfer path")?;
    let previous = *path
        .get(index.checked_sub(1).ok_or("source has no upstream hop")?)
        .ok_or("missing upstream hop")?;
    let (local, remote) = super::fabric::topology(grant)?.hop(rank, previous, rail)?;
    let mut upstream = Session::connect_from(local, remote, &agent.key)?;
    authenticate_source(
        agent,
        &mut upstream,
        PublicKey::from_hex(&grant.members[previous].public_key)?,
    )?;
    upstream.write_frame(frame::FETCH_FABRIC, &serde_json::to_vec(request)?)?;
    expect_bytes(&mut upstream, length)?;
    Ok(upstream)
}

fn fetch_fabric(
    agent: &Agent,
    session: &mut Session,
    pinned: &mut Pinned,
    preauth_guard: &mut Option<SlotGuard>,
    request: &Value,
) -> Result<(), Failure> {
    let grant = agent.grant(&request["grant"])?;
    let (path, rail, length) = fabric_request(&grant, request)?;
    let rank = grant
        .member(&agent.key.public())
        .ok_or("this relay is outside the grant")?
        .rank;
    let index = path
        .iter()
        .position(|r| *r == rank)
        .ok_or("this relay is outside the transfer path")?;
    let downstream = *path
        .get(index + 1)
        .ok_or("destination cannot relay its own FETCH")?;
    if session.remote() != PublicKey::from_hex(&grant.members[downstream].public_key)? {
        return Err("fabric FETCH did not arrive from the next member on its path".into());
    }
    let (from, to) = super::fabric::topology(&grant)?.hop(downstream, rank, rail)?;
    let (local, remote) = session.addresses()?;
    if local != std::net::SocketAddr::V4(to) || remote.ip() != std::net::IpAddr::V4(from) {
        return Err("fabric FETCH did not use the signed fabric interfaces".into());
    }
    *preauth_guard = None;
    session.transfer_timeout()?;
    if index == 0 {
        return fetch(agent, session, pinned, preauth_guard, request);
    }
    let mut upstream = fabric_upstream(agent, &grant, request, rank)?;
    // One encrypted record at a time; TCP backpressure bounds memory at every hop.
    session.write_frame_from(frame::OK, length, &mut upstream.body())
}

/// Serve byte ranges of a core file to a member of the grant.
fn fetch(
    agent: &Agent,
    session: &mut Session,
    pinned: &mut Pinned,
    preauth_guard: &mut Option<SlotGuard>,
    request: &Value,
) -> Result<(), Failure> {
    let grant = agent.grant(&request["grant"])?;
    if grant.member(&session.remote()).is_none() {
        return Err(format!(
            "{} is not a member of the grant",
            session.remote().fingerprint()
        )
        .into());
    }
    *preauth_guard = None;
    session.transfer_timeout()?;
    let name = field(request, "name")?;
    if !grant.core.files.iter().any(|f| f == name) {
        return Err(format!("{name} is not a file of the grant's core").into());
    }
    let mine = agent.key.public().to_hex();
    let mut _lease: Option<CacheEntry> = None;
    let staging = agent.staging_root();
    let path = match &grant.core.source {
        Some(source) if source.public_key == mine => Path::new(&source.path)
            .parent()
            .ok_or("source path has no directory")?
            .join(name),
        _ => {
            let expected_envelope = grant.core.expected_envelope();
            if let Some(entry) =
                agent.resolve_orbit_entry_matching(&grant.complete_directory(), expected_envelope)?
                && entry_file_path(&entry, grant.primary(), name).is_file()
            {
                let file_path = entry_file_path(&entry, grant.primary(), name);
                _lease = Some(entry);
                file_path
            } else if let Some(rank) = grant.member(&agent.key.public()).map(|m| m.rank)
                && let Some(entry) =
                    agent.resolve_orbit_entry_matching(&grant.cache_directory(rank), expected_envelope)?
                && entry_file_path(&entry, grant.primary(), name).is_file()
            {
                let file_path = entry_file_path(&entry, grant.primary(), name);
                _lease = Some(entry);
                file_path
            } else {
                let complete = cache::entry(
                    &staging,
                    "cores",
                    &format!("{}/{name}", grant.complete_directory()),
                )?;
                if complete.is_file() {
                    complete
                } else {
                    let rank = grant
                        .member(&agent.key.public())
                        .map(|m| m.rank)
                        .ok_or("this node holds no copy of the core")?;
                    cache::entry(
                        &staging,
                        "cores",
                        &format!("{}/{name}", grant.cache_directory(rank)),
                    )?
                }
            }
        }
    };
    let _staging_lease = if _lease.is_none() && path.starts_with(&staging) {
        let unit = cache::unit(&staging, &path);
        pinned.pin(unit.clone());
        Some(cache::Lease::shared(&unit)?)
    } else {
        None
    };
    let file = File::open(&path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let size = file.metadata()?.len();
    let ranges = cache::ranges_from_json(size, request.get("ranges"))?;
    let mut reader = cache::RangeReader::new(&file, &ranges);
    let result = session.write_frame_from(frame::OK, cache::range_bytes(&ranges), &mut reader);
    for &(offset, nbytes) in &ranges {
        flare_helios::release_page_cache_range(&file, offset, nbytes);
    }
    result
}

/// Read a range of a node-local file: how a controller mirrors a core's header and index.
fn get(session: &mut Session, request: &Value) -> Result<(), Failure> {
    let path = Path::new(field(request, "path")?);
    if !path.is_absolute() {
        return Err("GET needs an absolute path".into());
    }
    let offset = request["offset"].as_u64().ok_or("request lacks offset")?;
    let nbytes = request["nbytes"].as_u64().ok_or("request lacks nbytes")?;
    if nbytes > 256 << 20 {
        return Err("GET reads at most 256 MiB".into());
    }
    let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let size = file.metadata()?.len();
    let ranges = [(offset, nbytes)];
    cache::validate_ranges(size, &ranges)?;
    let mut reader = cache::RangeReader::new(&file, &ranges);
    let result = session.write_frame_from(frame::OK, nbytes, &mut reader);
    flare_helios::release_page_cache_range(&file, offset, nbytes);
    result
}

/// A core's primary file size and its companions with their sizes.
fn stat(request: &Value) -> Result<Vec<u8>, Failure> {
    let path = Path::new(field(request, "path")?);
    if !path.is_absolute() {
        return Err("STAT needs an absolute path".into());
    }
    let size = core_file_size(path)?;
    let directory = path.parent().ok_or("path has no directory")?;
    let companions = flare_helios::runtime_core::core_companions(path)
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|name| {
            let size = core_file_size(&directory.join(&name))?;
            Ok(json!({"name": name, "size": size}))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    Ok(json!({"size": size, "companions": companions})
        .to_string()
        .into_bytes())
}

fn core_file_size(path: &Path) -> Result<u64, Failure> {
    let info =
        fs::metadata(path).map_err(|e| format!("cannot stat core file {}: {e}", path.display()))?;
    if !info.is_file() {
        return Err(format!(
            "core file must resolve to a regular file: {}",
            path.display()
        )
        .into());
    }
    Ok(info.len())
}

fn run(agent: &Arc<Agent>, request: &Value) -> Result<Arc<Group>, Failure> {
    let grant = agent.grant(&request["grant"])?;
    let rank = request["rank"].as_u64().ok_or("request lacks rank")? as usize;
    let mine = agent.key.public();
    let member = grant
        .rank(rank)
        .ok_or_else(|| format!("the grant has no rank {rank}"))?;
    if member.public_key != mine.to_hex() {
        return Err(format!("the grant names another node at rank {rank}").into());
    }
    let mut pins = Pinned::new(&agent.pins);
    let binary = if request["binary"].is_null() {
        agent.executable.clone()
    } else {
        let binary_name = field(request, "binary")?;
        let binary = cache::entry(&agent.cache, "bin", binary_name)?;
        if !binary.is_file() {
            return Err(format!("executable {binary_name} is not cached").into());
        }
        pins.pin(binary.clone());
        binary
    };
    let publisher: Publisher = serde_json::from_value(request["publisher"].clone())?;
    publisher.validate().map_err(|e| e.to_string())?;
    let local_core = rank == 0
        || grant.single_host
        || grant
            .core
            .source
            .as_ref()
            .is_some_and(|source| source.public_key == mine.to_hex());
    let mut core_lease: Option<CacheEntry> = None;
    let mut staging_lease: Option<cache::Lease> = None;
    let expected_envelope = grant.core.expected_envelope();
    let core = if local_core {
        let path = match &grant.core.source {
            Some(source) if source.public_key == mine.to_hex() => {
                let path = PathBuf::from(&source.path);
                core_lease = agent
                    .core_root()
                    .ok()
                    .and_then(|root| root.entry_for_path(&path).ok().flatten());
                path
            }
            _ => {
                let directory = if rank == 0 {
                    grant.complete_directory()
                } else {
                    grant.cache_directory(rank)
                };
                if let Some(entry) =
                    agent.resolve_orbit_entry_matching(&directory, expected_envelope)?
                {
                    let path = entry.directory().join("model.safetensors");
                    core_lease = Some(entry);
                    path
                } else {
                    let staging = agent.staging_root();
                    let path = cache::entry(
                        &staging,
                        "cores",
                        &format!("{directory}/{}", grant.primary()),
                    )?;
                    let unit = cache::unit(&staging, &path);
                    pins.pin(unit.clone());
                    staging_lease = Some(cache::Lease::shared(&unit)?);
                    path
                }
            }
        };
        if !path.is_file() {
            return Err(format!("core {} is not on this node", path.display()).into());
        }
        if agent.verify_envelope_on_run
            && let Some(expected) = expected_envelope
        {
            let complete = rank == 0 || grant.single_host;
            let verified = open_verified_core(
                &path,
                &publisher,
                (!complete).then_some(rank),
                grant.core.tensor_parallel,
                grant.core.deployment_id.as_deref(),
            )?;
            if verified.envelope_digest() != expected {
                return Err(format!(
                    "core {} signed envelope differs from the grant",
                    path.display()
                )
                .into());
            }
        }
        Some(path)
    } else {
        None
    };
    let profile = agent
        .cache
        .join("publishers")
        .join(format!("{}.json", publisher.fingerprint()));
    fs::write(&profile, serde_json::to_vec(&vec![&publisher])?)?;
    let mut command = Command::new(&binary);
    command.arg("run");
    if let Some(core_path) = &core {
        command.arg(core_path);
    }
    command.arg("--core-cache").arg(&agent.core_cache);
    if !grant.single_host {
        let port = grant
            .rendezvous
            .rsplit_once(':')
            .map(|(_, port)| port)
            .ok_or("grant rendezvous lacks a port")?;
        command
            .arg("--rank")
            .arg(rank.to_string())
            .arg("--rendezvous")
            .arg(if rank == 0 {
                format!("0.0.0.0:{port}")
            } else {
                grant.rendezvous.clone()
            });
    }
    if grant.roce_ring && grant.roce_chain {
        return Err("grant selects both ring and chain".into());
    }
    if grant.roce_hairpin && !grant.roce_ring && !grant.roce_chain {
        return Err("grant hardware hairpin requires ring or chain".into());
    }
    let strip_tp = grant.core.tensor_parallel.is_some();
    let strip_deployment = grant.core.deployment_id.is_some();
    let mut skip_next = false;
    for arg in &grant.serving {
        if skip_next {
            skip_next = false;
            continue;
        }
        if arg == "--roce-ring"
            || arg == "--roce-chain"
            || arg == "--roce-proxy"
            || arg == "--roce-hairpin"
        {
            continue;
        }
        if strip_tp {
            if arg == "--tensor-parallel" {
                skip_next = true;
                continue;
            }
            if arg.starts_with("--tensor-parallel=") {
                continue;
            }
        }
        if strip_deployment {
            if arg == "--deployment" {
                skip_next = true;
                continue;
            }
            if arg.starts_with("--deployment=") {
                continue;
            }
        }
        command.arg(arg);
    }
    if let Some(tp) = grant.core.tensor_parallel {
        command.arg("--tensor-parallel").arg(tp.to_string());
    }
    if let Some(deployment_id) = &grant.core.deployment_id {
        command.arg("--deployment").arg(deployment_id);
    }
    if rank == 0 {
        command.args(&grant.rank_zero);
    }
    if grant.roce_ring {
        command.arg("--roce-ring");
    }
    if grant.roce_chain {
        command.arg("--roce-chain");
    }
    if grant.roce_ring || grant.roce_chain {
        if grant.roce_hairpin {
            command.arg("--roce-hairpin");
        } else {
            command.arg("--roce-proxy");
        }
    }
    // The controller accepted the publisher at its own terminal; the rank still verifies the
    // core and matches the exact key and namespace before loading.
    command
        .arg("--publisher-keys")
        .arg(&profile)
        .arg("--dangerously-approve-key")
        .arg(publisher.fingerprint())
        .arg("--dangerously-accept-publisher")
        .arg(&publisher.namespace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // The rank sees only its GPUs, in the grant's order; a member naming none takes the whole
    // node, as a rank started by hand would.
    let gpus = member.gpus.clone();
    if !gpus.is_empty() {
        let present = (agent.gpus)()?;
        for uuid in &gpus {
            if !present.iter().any(|g| &g.uuid == uuid) {
                return Err(format!("this node has no GPU {uuid}").into());
            }
        }
        command.env("CUDA_VISIBLE_DEVICES", gpu::visible_devices(&gpus));
        command.arg("--gpus").arg(
            (0..gpus.len())
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    let mut groups = agent.groups.lock().unwrap();
    for current in groups.iter().filter(|g| g.running()) {
        let conflict = gpus.is_empty()
            || current.gpus.is_empty()
            || current.gpus.iter().any(|held| gpus.contains(held));
        if conflict {
            return Err(format!(
                "group {} ({}) runs on this node as rank {} and holds {}",
                current.id,
                current.name,
                current.rank,
                if current.gpus.is_empty() {
                    "every GPU".to_owned()
                } else {
                    current.gpus.join(",")
                }
            )
            .into());
        }
    }
    let parent_pid = unsafe { libc::getpid() };
    // SAFETY: `pre_exec` calls only async-signal-safe syscalls (`setpgid`, `prctl`, `getppid`,
    // `_exit`) to isolate the rank in its own process group and deliver `SIGTERM` if the agent
    // dies unexpectedly.
    unsafe {
        command.pre_exec(move || {
            let _ = libc::setpgid(0, 0);
            #[cfg(target_os = "linux")]
            {
                let _ = libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                if libc::getppid() != parent_pid {
                    libc::_exit(1);
                }
            }
            #[cfg(not(target_os = "linux"))]
            let _ = parent_pid;
            Ok(())
        });
    }
    let mut child = agent
        .spawner
        .spawn(command)
        .map_err(|e| format!("cannot start {}: {e}", binary.display()))?;
    let core_display = core
        .as_ref()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| grant.primary().to_owned());
    let group = Arc::new(Group {
        id: grant.group.clone(),
        name: grant.name.clone(),
        rank,
        core: core_display,
        gpus,
        pid: child.id() as i32,
        reap: Mutex::new(()),
        exited: AtomicBool::new(false),
        metrics_url: (rank == 0).then(|| metrics_url(&grant.rank_zero)),
        api_url: (rank == 0).then(|| base_url(&grant.rank_zero)),
        api_key_file: (rank == 0)
            .then(|| api_key_file(&grant.rank_zero))
            .flatten(),
        config_file: (rank == 0)
            .then(|| config_file(&grant.rank_zero))
            .flatten(),
        started: Instant::now(),
        metrics: Mutex::new(None),
        log: Mutex::new(Log {
            lines: VecDeque::new(),
            bytes: 0,
            exit: None,
            subscribers: Vec::new(),
            pins: Some(pins),
            core_lease,
            staging_lease,
        }),
    });
    groups.push(group.clone());
    prune_groups(&mut groups, Instant::now());
    drop(groups);
    eprintln!(
        "group {} ({}) rank {rank}: started pid {} on {}",
        group.id,
        group.name,
        group.pid,
        if group.gpus.is_empty() {
            "the node's GPUs".to_owned()
        } else {
            group.gpus.join(",")
        }
    );
    let forwarder_state = Arc::new((Mutex::new(2usize), Condvar::new()));
    let mut forwarders = Vec::new();
    for output in [
        Box::new(child.stdout.take().unwrap()) as Box<dyn Read + Send>,
        Box::new(child.stderr.take().unwrap()),
    ] {
        let group = group.clone();
        let state = forwarder_state.clone();
        forwarders.push(thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(Result::ok) {
                group.push(line);
            }
            let (lock, cvar) = &*state;
            let mut remaining = lock.lock().unwrap();
            *remaining -= 1;
            if *remaining == 0 {
                cvar.notify_all();
            }
        }));
    }
    let finished = group.clone();
    thread::spawn(move || {
        #[cfg(target_os = "linux")]
        let status = {
            // Wait for the child to exit without reaping so its PID stays reserved until `reap`
            // is locked and `exited` is published, preventing STOP from signaling a reused PID.
            let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
            loop {
                let rc = unsafe {
                    libc::waitid(
                        libc::P_PID,
                        finished.pid as libc::id_t,
                        &mut info,
                        libc::WEXITED | libc::WNOWAIT,
                    )
                };
                if rc == 0
                    || std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR)
                {
                    break;
                }
            }
            let _reap = finished.reap.lock().unwrap();
            finished.exited.store(true, Ordering::Release);
            child.wait()
        };
        #[cfg(not(target_os = "linux"))]
        let status = {
            let status = child.wait();
            let _reap = finished.reap.lock().unwrap();
            finished.exited.store(true, Ordering::Release);
            status
        };
        let code = status.ok().and_then(|s| s.code()).unwrap_or(-1);
        let (lock, cvar) = &*forwarder_state;
        let deadline = Instant::now() + FORWARDER_DRAIN_TIMEOUT;
        let mut remaining = lock.lock().unwrap();
        while *remaining > 0 {
            let Some(wait) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let (guard, result) = cvar.wait_timeout(remaining, wait).unwrap();
            remaining = guard;
            if result.timed_out() {
                break;
            }
        }
        let drained = *remaining == 0;
        drop(remaining);
        eprintln!(
            "group {} rank {}: exited with status {code}",
            finished.id, finished.rank
        );
        // Always finish the group so GPUs, pins, and cache leases release even if an orphaned
        // grandchild kept stdout/stderr open past `FORWARDER_DRAIN_TIMEOUT`.
        finished.finish(code);
        if drained {
            for forwarder in forwarders {
                let _ = forwarder.join();
            }
        }
    });
    Ok(group)
}

fn named_group(agent: &Agent, request: &Value) -> Result<Arc<Group>, Failure> {
    agent.find_group(request["group"].as_str())
}

fn attach(agent: &Agent, request: &Value) -> Result<Arc<Group>, Failure> {
    named_group(agent, request)
}

/// Send the group's retained output, then live output until it exits or the peer leaves.
fn stream_group(session: &mut Session, group: &Group) -> Result<(), Failure> {
    let (retained, exit, events) = group.subscribe();
    for line in retained {
        session.write_frame(frame::LOG, line.as_bytes())?;
    }
    if let Some(code) = exit {
        return session.write_frame(frame::EXIT, &code.to_le_bytes());
    }
    loop {
        match events.recv_timeout(Duration::from_secs(20)) {
            Ok(Event::Line(line)) => session.write_frame(frame::LOG, line.as_bytes())?,
            Ok(Event::Exit(code)) => return session.write_frame(frame::EXIT, &code.to_le_bytes()),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // An empty LOG frame keeps a silent attachment alive and detects a departed peer.
                session.write_frame(frame::LOG, b"")?;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let code = group.exit().unwrap_or(-1);
                return session.write_frame(frame::EXIT, &code.to_le_bytes());
            }
        }
    }
}

fn resolve_group_api_key(group: &Group) -> Result<Option<String>, Failure> {
    let home = super::home();
    let config_path = group
        .config_file
        .as_deref()
        .map(|path| crate::config::expand(&home, path))
        .unwrap_or_else(|| home.join(".config/flare/config.toml"));
    let config = crate::config::Configuration::load(&config_path, group.config_file.is_some())?;
    let key = config.api_key(group.api_key_file.as_deref())?;
    Ok((!key.is_empty()).then_some(key))
}

fn post_rank_zero_admin(
    group: &Group,
    path: &str,
    body: &Value,
    timeout: Duration,
) -> Result<Vec<u8>, Failure> {
    if !group.running() {
        return Err(format!("group {} rank {} is not running", group.id, group.rank).into());
    }
    let Some(base) = group.api_url.as_deref() else {
        return Err(format!(
            "group {} rank {} is not rank 0; send administration requests to rank 0",
            group.id, group.rank
        )
        .into());
    };
    let url = format!("{base}{path}");
    let api_key = resolve_group_api_key(group)?;
    let client: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .build()
        .into();
    let mut request = client.post(&url).header("Content-Type", "application/json");
    if let Some(key) = api_key {
        request = request.header("Authorization", &format!("Bearer {key}"));
    }
    let mut response = request
        .send(serde_json::to_vec(body)?)
        .map_err(|error| format!("POST {url}: {error}"))?;
    let status = response.status().as_u16();
    let bytes = response
        .body_mut()
        .read_to_vec()
        .map_err(|error| format!("POST {url} response read failed: {error}"))?;
    if (200..300).contains(&status) {
        return Ok(bytes);
    }
    let detail = serde_json::from_slice::<Value>(&bytes)
        .ok()
        .and_then(|v| {
            v.get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .unwrap_or_else(|| String::from_utf8_lossy(&bytes).trim().to_owned());
    Err(format!("POST {url} returned HTTP {status}: {detail}").into())
}

fn sleep_group(agent: &Agent, request: &Value) -> Result<Vec<u8>, Failure> {
    let group = named_group(agent, request)?;
    let level = request
        .get("level")
        .and_then(Value::as_u64)
        .unwrap_or(1);
    if level != 1 && level != 2 {
        return Err(format!("invalid sleep level {level}: expected 1 or 2").into());
    }
    let timeout_seconds = request
        .get("timeout_seconds")
        .and_then(Value::as_u64)
        .unwrap_or(30);
    if !(1..=3600).contains(&timeout_seconds) {
        return Err(
            format!("invalid timeout_seconds {timeout_seconds}: expected 1..=3600").into(),
        );
    }
    // Allow drain timeout plus time to back up weights to host RAM and unmap VMM allocations.
    let http_timeout = Duration::from_secs(timeout_seconds.saturating_add(300));
    post_rank_zero_admin(
        &group,
        "/v1/sleep",
        &json!({
            "level": level,
            "timeout_seconds": timeout_seconds,
        }),
        http_timeout,
    )
}

fn wake_group(agent: &Agent, request: &Value) -> Result<Vec<u8>, Failure> {
    let group = named_group(agent, request)?;
    // Level-2 wake reloads weights from local core files before returning.
    post_rank_zero_admin(&group, "/v1/wake_up", &json!({}), Duration::from_secs(600))
}

fn stop(agent: &Agent, request: &Value) -> Result<Vec<u8>, Failure> {
    let group = named_group(agent, request)?;
    let running = {
        let _reap = group.reap.lock().unwrap();
        let active = !group.exited.load(Ordering::Acquire) && group.running();
        if active {
            // Signal the child's process group (created via `setpgid(0, 0)`); fall back to the
            // child PID if the group leader already changed groups.
            // SAFETY: Holding `group.reap` prevents the reaper from reaping `group.pid` while
            // `exited` is false, so `group.pid` cannot have been recycled by the kernel.
            let rc = unsafe { libc::kill(-group.pid, libc::SIGTERM) };
            if rc != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                unsafe { libc::kill(group.pid, libc::SIGTERM) };
            }
            eprintln!("group {} rank {}: stop requested", group.id, group.rank);
        }
        active
    };
    Ok(json!({"stopped": running}).to_string().into_bytes())
}

/// Forget completed runs selected by exact launch identifier; never stop a live process.
fn remove(agent: &Agent, request: &Value) -> Result<Vec<u8>, Failure> {
    let id = field(request, "group")?;
    let mut groups = agent.groups.lock().unwrap();
    if groups.iter().any(|group| group.id == id && group.running()) {
        return Err(format!("group {id} is running; stop it before removing it").into());
    }
    let before = groups.len();
    groups.retain(|group| group.id != id);
    Ok(json!({"removed": before - groups.len()})
        .to_string()
        .into_bytes())
}

fn status(agent: &Agent, request: &Value) -> Result<Vec<u8>, Failure> {
    let groups = agent.groups();
    let describe = |g: &Group| {
        json!({
            "id": g.id,
            "name": g.name,
            "rank": g.rank,
            "core": g.core,
            "gpus": g.gpus,
            "pid": g.pid,
            "running": g.running(),
            "exit": g.exit(),
            "uptime_seconds": g.started.elapsed().as_secs(),
        })
    };
    let (gpus, gpus_error) = match (agent.gpus)() {
        Ok(gpus) => (
            gpus.iter()
                .map(|gpu| {
                    let holder = groups
                        .iter()
                        .find(|g| g.running() && g.gpus.contains(&gpu.uuid))
                        .map(|g| g.id.clone());
                    json!({
                        "index": gpu.index,
                        "uuid": gpu.uuid,
                        "name": gpu.name,
                        "revision": gpu.revision,
                        "memory_total": gpu.memory_total,
                        "memory_free": gpu.memory_free,
                        "integrated": gpu.integrated,
                        "group": holder,
                    })
                })
                .collect::<Vec<_>>(),
            Value::Null,
        ),
        Err(error) => (Vec::new(), error.to_string().into()),
    };
    let mut reply = json!({
        "name": agent.name,
        "public_key": agent.key.public().to_hex(),
        "fingerprint": agent.key.public().fingerprint(),
        "version": PROTOCOL_VERSION,
        "free_bytes": free_bytes(&agent.core_cache),
        "controllers_revision": agent.dir.controllers()?.map_or(0, |(_, s)| s.revision),
        "group": groups.last().map(|g| describe(g)),
        "groups": groups.iter().map(|g| describe(g)).collect::<Vec<_>>(),
        "gpus": gpus,
        "gpus_error": gpus_error,
        "cores": agent.cores(),
    });
    if let Ok(host) = gpu::host_memory() {
        reply["host_memory_total"] = host.total.into();
        reply["host_memory_free"] = host.free.into();
    }
    if let Some(toward) = request["toward"].as_str() {
        reply["address_toward"] = super::address_toward(toward)?.to_string().into();
    }
    Ok(reply.to_string().into_bytes())
}

// ---- install -----------------------------------------------------------------------------------

/// Quote one argument for a systemd `ExecStart=` line, escaping `%` specifiers and quotes.
fn systemd_quote(value: &str) -> String {
    let mut quoted = String::with_capacity(value.len() + 2);
    quoted.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => quoted.push_str("\\\\"),
            '"' => quoted.push_str("\\\""),
            '%' => quoted.push_str("%%"),
            '\n' => quoted.push_str("\\n"),
            '\r' => quoted.push_str("\\r"),
            _ => quoted.push(ch),
        }
    }
    quoted.push('"');
    quoted
}

fn systemd_unit(listen: &str, core_cache: Option<&Path>) -> String {
    let cache_flag = core_cache
        .map(|path| format!(" --core-cache {}", systemd_quote(&path.to_string_lossy())))
        .unwrap_or_default();
    format!(
        "[Unit]\nDescription=Flare agent: runs this host's rank of an orbit's serving group\nAfter=network-online.target\n\n[Service]\nExecStart=%h/.local/lib/flare-agent/flare agent --listen {listen}{cache_flag}\nRestart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n"
    )
}

/// Install this executable as the host's agent service and prepare pairing.
pub fn install(
    listen: &str,
    join_code: Option<&str>,
    accept_first: bool,
    core_cache: Option<&Path>,
) -> Result<(), Failure> {
    let dir = AgentDir::new(AgentDir::default_root());
    let key = dir.key()?;
    let home = super::home();
    let destination = home.join(".local/lib/flare-agent/flare");
    fs::create_dir_all(destination.parent().unwrap())?;
    let source = std::env::current_exe()?;
    let temporary = destination.with_extension("tmp");
    fs::copy(&source, &temporary)?;
    fs::set_permissions(&temporary, fs::Permissions::from_mode(0o755))?;
    fs::rename(&temporary, &destination)?;
    let unit_dir = home.join(".config/systemd/user");
    fs::create_dir_all(&unit_dir)?;
    fs::write(
        unit_dir.join("flare-agent.service"),
        systemd_unit(listen, core_cache),
    )?;
    let code = if accept_first {
        dir.set_accept_first()?;
        None
    } else {
        let code = match join_code {
            Some(code) => super::normalize_code(code),
            None => super::store::new_join_code()?,
        };
        if code.len() < 16 {
            return Err("a join code needs at least 16 characters".into());
        }
        dir.set_join_code(&code, 24 * 3600)?;
        Some(code)
    };
    let mut service = Vec::new();
    for arguments in [
        ["systemctl", "--user", "daemon-reload"].as_slice(),
        &["systemctl", "--user", "enable", "flare-agent"],
        &["systemctl", "--user", "restart", "flare-agent"],
    ] {
        match Command::new(arguments[0]).args(&arguments[1..]).status() {
            Ok(status) if status.success() => {}
            Ok(status) => service.push(format!("{} exited with {status}", arguments.join(" "))),
            Err(error) => service.push(format!("{}: {error}", arguments.join(" "))),
        }
    }
    if let Ok(user) = std::env::var("USER") {
        let _ = Command::new("loginctl")
            .args(["enable-linger", &user])
            .status();
    }
    let name = super::hostname();
    println!("flare agent installed at {}", destination.display());
    println!("node name:        {name}");
    println!("node fingerprint: {}", key.public().fingerprint());
    println!("listening on:     {listen}");
    match code {
        Some(code) => println!(
            "join code:        {code}\n                  (valid 24 hours; from the controller: flare orbit pair {name} --code {code})"
        ),
        None => println!("pairing:          accepts the first controller that connects"),
    }
    if service.is_empty() {
        println!(
            "service:          flare-agent enabled and running (journalctl --user -u flare-agent)"
        );
        Ok(())
    } else {
        Err(format!(
            "agent files are installed, but the service could not be started: {}",
            service.join("; ")
        )
        .into())
    }
}

pub fn reset() -> Result<(), Failure> {
    let dir = AgentDir::new(AgentDir::default_root());
    dir.reset()?;
    println!(
        "node {} is unpaired; install the agent again to accept a controller",
        super::hostname()
    );
    Ok(())
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::orbit::grant::{ControllerKey, ControllerSet, Core, Member, Source};
    use std::net::TcpListener;

    /// A real agent using an explicit identity directory, private cache, and fabric listener.
    #[test]
    #[ignore = "multi-host hardware fixture; runs until stopped"]
    fn serve_ring_transfer_fixture() {
        let root = PathBuf::from(std::env::var("FLARE_RING_TEST_ROOT").expect("fixture directory"));
        let listen = std::env::var("FLARE_RING_TEST_LISTEN").expect("fixture listen address");
        assert!(root.is_absolute());
        let identity = PathBuf::from(
            std::env::var("FLARE_RING_TEST_AGENT_DIR").expect("agent identity directory"),
        );
        assert!(identity.is_absolute() && identity.join("controllers.toml").is_file());
        let mut agent = Agent::new(AgentDir::new(identity), root.join("cache")).unwrap();
        agent.executable =
            PathBuf::from(std::env::var("FLARE_RING_TEST_EXECUTABLE").expect("serving executable"));
        assert!(agent.executable.is_absolute() && agent.executable.is_file());
        serve_on(TcpListener::bind(listen).unwrap(), Arc::new(agent)).unwrap();
    }

    #[test]
    fn repository_downloads_require_pairing_and_resolve_on_the_node() {
        let harness = harness(73);
        let cache = harness.temp.path().join("hub");
        let commit = "0123456789012345678901234567890123456789";
        let snapshot = cache.join("models--owner--model/snapshots").join(commit);
        fs::create_dir_all(&snapshot).unwrap();
        let primary = snapshot.join("model.safetensors");
        fs::write(&primary, crate::hub::tests::fixture(&[])).unwrap();
        let request = serde_json::to_value(DownloadRequest {
            source: "owner/model".into(),
            options: crate::cli::HubOptions {
                revision: Some(commit.into()),
                offline: true,
                ..Default::default()
            },
            access_token: None,
            profiles: Vec::new(),
        })
        .unwrap();
        let mut unauthorized = connect(&harness, &harness.controller);
        assert!(unauthorized.request(frame::DOWNLOAD, &request).is_err());
        let mut session = pair_accept_first(&harness);
        // Offline acquisition resolves only the Flare cache and its source
        // records; an HF snapshot alone must not satisfy the request.
        let error = session
            .request(frame::DOWNLOAD, &request)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("not available in the Flare cache"),
            "{error}"
        );
        assert_eq!(primary, snapshot.join("model.safetensors"));
        let mut invalid = request;
        invalid["options"]["token_file"] = json!("/node/secret");
        assert!(session.request(frame::DOWNLOAD, &invalid).is_err());
    }

    #[test]
    fn offline_repository_download_resolves_a_real_signed_flare_entry() {
        use flare_helios::core::cache::{self, CoreSource, Root};

        let harness = harness(74);
        let (core, _profile_path, publisher, commit) =
            crate::hub::tests::signed_payload_fixture(harness.temp.path());
        let model_root = harness.agent.core_cache.clone();
        let root = Root::open(&model_root).unwrap();
        let metadata = flare_helios::core::reader::Metadata::open(&core).unwrap();
        let selections = crate::core_cache::select_deployments(
            &metadata,
            std::slice::from_ref(&publisher),
            &[1],
        )
        .unwrap();
        let source = CoreSource::open(&core, std::slice::from_ref(&publisher), selections[0])
            .unwrap()
            .union(std::slice::from_ref(&publisher), &selections)
            .unwrap();
        let model_key = cache::model_key("owner/offline").unwrap();
        let expected_envelope = source.verified()[0].envelope_digest();
        let entry = root
            .install_core_staged(source, &model_key, "entry-tp1")
            .unwrap();
        let options = crate::cli::HubOptions {
            revision: Some(commit.clone()),
            core_cache: Some(model_root.clone()),
            cache_dir: Some(harness.temp.path().join("hub")),
            tensor_parallel: vec![1],
            offline: true,
            ..Default::default()
        };
        crate::hub::remember_download(
            &model_root,
            "owner/offline",
            &commit,
            &commit,
            "model.safetensors",
            &options,
            0,
            &entry,
            expected_envelope,
        )
        .unwrap();
        let request = serde_json::to_value(DownloadRequest {
            source: "owner/offline".into(),
            options,
            access_token: None,
            profiles: vec![publisher],
        })
        .unwrap();
        let mut session = pair_accept_first(&harness);
        let reply: Value =
            serde_json::from_slice(&session.request(frame::DOWNLOAD, &request).unwrap()).unwrap();
        let primary = root.primary(&entry).unwrap();
        assert_eq!(reply["path"], primary.to_str().unwrap());
        assert!(reply["downloaded"].is_u64());
        assert!(reply["verified"].is_u64());
        assert!(reply["total"].is_null());
        assert!(reply["storage"]["transport_free"].is_u64());
        assert!(reply["storage"]["core_cache_free"].is_u64());
        let stat: Value = serde_json::from_slice(
            &session
                .request(frame::STAT, &json!({"path": reply["path"]}))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(stat["size"], fs::metadata(&primary).unwrap().len());
        let header = session
            .request(
                frame::GET,
                &json!({"path": reply["path"], "offset": 0, "nbytes": 8}),
            )
            .unwrap();
        assert_eq!(header, fs::read(&primary).unwrap()[..8]);
        assert!(u64::from_le_bytes(header.try_into().unwrap()) > 0);

        // A controller that does not negotiate progress receives the original
        // reply shape and no progress frames.
        let mut hello = controller_hello(&harness.controller);
        hello.download_progress = false;
        let mut legacy = Session::connect(&harness.address, &harness.controller).unwrap();
        exchange_hello(&mut legacy, &hello).unwrap();
        let old: Value =
            serde_json::from_slice(&legacy.request(frame::DOWNLOAD, &request).unwrap()).unwrap();
        assert_eq!(old["path"], primary.to_str().unwrap());
        assert!(old.get("downloaded").is_none());
    }

    #[test]
    fn core_stat_rejects_a_nonregular_primary_before_reading_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let error = stat(&json!({"path": temp.path()})).unwrap_err().to_string();
        assert!(error.contains("must resolve to a regular file"), "{error}");
        assert!(
            error.contains(&temp.path().display().to_string()),
            "{error}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn core_file_sizes_follow_links_and_reject_invalid_targets() {
        use std::os::unix::fs::symlink;
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("data.safetensors");
        fs::write(&file, b"payload").unwrap();
        let hardlink = temp.path().join("hardlink.safetensors");
        fs::hard_link(&file, &hardlink).unwrap();
        let link = temp.path().join("link.safetensors");
        symlink("data.safetensors", &link).unwrap();
        for path in [&file, &hardlink, &link] {
            assert_eq!(core_file_size(path).unwrap(), 7);
        }
        fs::remove_file(&link).unwrap();
        symlink(temp.path(), &link).unwrap();
        assert!(
            core_file_size(&link)
                .unwrap_err()
                .to_string()
                .contains("regular file")
        );
        fs::remove_file(&link).unwrap();
        symlink("missing.safetensors", &link).unwrap();
        assert!(core_file_size(&link).is_err());
        fs::remove_file(&link).unwrap();
        symlink("link.safetensors", &link).unwrap();
        assert!(core_file_size(&link).is_err());
    }

    pub type Verified = Arc<Mutex<Vec<(PathBuf, Option<usize>)>>>;

    /// An agent on a free port in a temporary directory, with its controller's key.
    pub struct Harness {
        pub address: String,
        pub agent: Arc<Agent>,
        pub controller: Key,
        pub temp: tempfile::TempDir,
        /// Cores the fake verifier accepted: the primary and the rank verified.
        pub verified: Verified,
    }

    pub fn harness(seed: u8) -> Harness {
        let temp = tempfile::tempdir().unwrap();
        let dir = AgentDir::new(temp.path().join("agent"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let verified = Arc::new(Mutex::new(Vec::new()));
        let record = verified.clone();
        let mut agent = Agent::with_fakes(
            dir,
            temp.path().join("cache"),
            Box::new(move |primary, rank, _tp, _dep_id, _envelope, publisher| {
                if !primary.is_file() {
                    return Err(format!("{} is not a file", primary.display()).into());
                }
                if publisher.namespace == "reject" {
                    return Err("stored-data content verification failed".into());
                }
                record.lock().unwrap().push((primary.to_owned(), rank));
                Ok(None)
            }),
            Box::new(|| Ok(fake_gpus())),
        )
        .unwrap();
        agent.executable = temp.path().join("installed-flare");
        agent.fabric_endpoints = Some(b"loopback 127.0.0.1/8 -\n".to_vec());
        fs::write(&agent.executable, "#!/bin/sh\necho \"$0\"\necho \"$@\"\n").unwrap();
        fs::set_permissions(&agent.executable, fs::Permissions::from_mode(0o755)).unwrap();
        let agent = Arc::new(agent);
        {
            let agent = agent.clone();
            thread::spawn(move || serve_on(listener, agent));
        }
        Harness {
            address,
            agent,
            controller: Key::from_seed(&[seed; 32]).unwrap(),
            temp,
            verified,
        }
    }

    /// Like [`harness`], but backed by production [`Agent::new`] verification
    /// (`verify_envelope_on_run = true`), an optional core-cache override, and
    /// a caller-supplied rank script.
    pub(crate) fn real_harness_with_script(
        seed: u8,
        script: &str,
        core_cache: Option<PathBuf>,
    ) -> Harness {
        let temp = tempfile::tempdir().unwrap();
        let dir = AgentDir::new(temp.path().join("agent"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let mut agent = Agent::new(dir, temp.path().join("cache")).unwrap();
        if let Some(core_cache) = core_cache {
            agent = agent.with_core_cache(core_cache).unwrap();
        }
        agent.gpus = Box::new(|| Ok(fake_gpus()));
        agent.executable = temp.path().join("installed-flare");
        agent.fabric_endpoints = Some(b"loopback 127.0.0.1/8 -\n".to_vec());
        fs::write(&agent.executable, script).unwrap();
        fs::set_permissions(&agent.executable, fs::Permissions::from_mode(0o755)).unwrap();
        let agent = Arc::new(agent);
        {
            let agent = agent.clone();
            thread::spawn(move || serve_on(listener, agent));
        }
        Harness {
            address,
            agent,
            controller: Key::from_seed(&[seed; 32]).unwrap(),
            temp,
            verified: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Two GPUs every test agent reports.
    pub fn fake_gpus() -> Vec<Gpu> {
        [
            "GPU-aaaaaaaa-0000-0000-0000-000000000000",
            "GPU-bbbbbbbb-0000-0000-0000-000000000000",
        ]
        .iter()
        .enumerate()
        .map(|(index, uuid)| Gpu {
            index: index as u32,
            uuid: (*uuid).into(),
            name: "Fake GPU".into(),
            revision: "gb10".into(),
            memory_total: 128 << 30,
            memory_free: 100 << 30,
            integrated: true,
            utilization: Some(7),
            memory_utilization: Some(63),
            temperature: Some(41),
            clock_mhz: None,
        })
        .collect()
    }

    pub fn controller_hello(key: &Key) -> Hello {
        Hello {
            version: PROTOCOL_VERSION,
            kind: "controller".into(),
            name: "test-controller".into(),
            public_key: key.public().to_hex(),
            controllers_revision: 0,
            free_bytes: 0,
            executable: None,
            download_progress: true,
            roce_hairpin: true,
            sleep: true,
        }
    }

    pub fn connect(harness: &Harness, key: &Key) -> Session {
        let mut session = Session::connect(&harness.address, key).unwrap();
        exchange_hello(&mut session, &controller_hello(key)).unwrap();
        session
    }

    pub fn record(key: &Key) -> Signed {
        Signed::sign(
            key,
            &ControllerSet {
                revision: 1,
                keys: vec![ControllerKey {
                    name: "test-controller".into(),
                    public_key: key.public().to_hex(),
                }],
            },
        )
        .unwrap()
    }

    /// Pair through accept-first and return an authorized session.
    pub fn pair_accept_first(harness: &Harness) -> Session {
        harness.agent.dir.set_accept_first().unwrap();
        let mut session = connect(harness, &harness.controller);
        session
            .request(
                frame::PAIR,
                &json!({"controllers": record(&harness.controller)}),
            )
            .unwrap();
        session
    }

    pub fn put(
        session: &mut Session,
        kind: &str,
        name: &str,
        bytes: &[u8],
        ranges: Option<&[(u64, u64)]>,
    ) {
        let header =
            json!({"kind": kind, "name": name, "size": bytes.len(), "ranges": ranges}).to_string();
        let mut body = (header.len() as u32).to_le_bytes().to_vec();
        body.extend(header.as_bytes());
        for &(offset, nbytes) in ranges.unwrap_or(&[(0, bytes.len() as u64)]) {
            body.extend(&bytes[offset as usize..(offset + nbytes) as usize]);
        }
        session.write_frame(frame::PUT, &body).unwrap();
        session.expect(frame::OK).unwrap();
    }

    fn grant_for(harness: &Harness, rank: usize, source: Option<Source>) -> Signed {
        Signed::sign(
            &harness.controller,
            &Grant {
                group: "test-group".into(),
                name: "test".into(),
                core: Core {
                    export: "export".into(),
                    length: 13,
                    files: vec!["model.safetensors".into()],
                    source,
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: vec![Member {
                    rank,
                    name: harness.agent.name.clone(),
                    public_key: harness.agent.key.public().to_hex(),
                    address: harness.address.clone(),
                    gpus: vec![],
                }],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec!["--max-concurrency".into(), "2".into()],
                rank_zero: vec!["--port".into(), "8001".into()],
                roce_ring: false,
                transfer_fabric: None,
                roce_chain: false,
                roce_hairpin: false,
                single_host: false,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap()
    }

    fn publisher() -> Publisher {
        Publisher {
            name: "Test".into(),
            namespace: "test-publisher".into(),
            public_key: [1; 32],
            development: false,
        }
    }

    fn run_request(grant: &Signed, rank: usize, binary: &str) -> Value {
        json!({"grant": grant, "rank": rank, "binary": binary, "publisher": publisher()})
    }

    #[test]
    fn peer_launch_fetches_missing_shards_and_preserves_an_in_place_source() {
        for local_source in [false, true] {
            let harness = harness(84);
            let mut session = pair_accept_first(&harness);
            let path = harness.temp.path().join("model.safetensors");
            let source = local_source.then(|| {
                fs::write(&path, b"core bytes").unwrap();
                Source {
                    public_key: harness.agent.key.public().to_hex(),
                    path: path.display().to_string(),
                }
            });
            let grant = grant_for(&harness, 1, source);
            session
                .request(
                    frame::RUN,
                    &json!({"grant": grant, "rank": 1, "publisher": publisher()}),
                )
                .unwrap();
            let (lines, code) = collect(&mut session);
            assert_eq!(code, 0);
            let command = lines.iter().find(|line| line.starts_with("run ")).unwrap();
            if local_source {
                assert!(command.starts_with(&format!("run {} --core-cache ", path.display())));
            } else {
                assert!(command.starts_with("run --core-cache "));
                assert!(!path.exists());
            }
            assert!(command.contains("--rank 1 --rendezvous 127.0.0.1:29800"));
        }
    }

    pub fn collect(session: &mut Session) -> (Vec<String>, i32) {
        let mut lines = Vec::new();
        loop {
            match session.read_frame().unwrap() {
                (frame::LOG, line) if line.is_empty() => {}
                (frame::LOG, line) => lines.push(String::from_utf8(line).unwrap()),
                (frame::EXIT, code) => {
                    return (lines, i32::from_le_bytes(code.try_into().unwrap()));
                }
                (tag, body) => panic!("unexpected frame {tag}: {}", String::from_utf8_lossy(&body)),
            }
        }
    }

    #[test]
    fn hello_advertises_the_installed_executable_and_detects_agents_without_it() {
        let harness = harness(44);
        let hello = harness.agent.hello().unwrap();
        assert_eq!(
            hello.installed_executable().unwrap(),
            harness.agent.executable
        );
        let mut value = serde_json::to_value(&hello).unwrap();
        value.as_object_mut().unwrap().remove("executable");
        let without_executable: Hello = serde_json::from_value(value).unwrap();
        let error = without_executable
            .installed_executable()
            .unwrap_err()
            .to_string();
        assert!(error.contains("flare agent install"), "{error}");
        assert!(error.contains("--executable PATH"), "{error}");
    }

    #[test]
    fn download_options_use_the_nodes_hub_cache_without_wire_paths() {
        let controller = Path::new("/controller/hf");
        let node = Path::new("/node/hf");
        let node_cores = Path::new("/node/cores");
        let options = crate::cli::HubOptions {
            hub_cache: Some(controller.to_owned()),
            ..Default::default()
        };
        let options = node_download_options(Some(node), node_cores, options);
        assert_eq!(options.hub_cache.as_deref(), Some(node));
        assert_eq!(options.core_cache.as_deref(), Some(node_cores));
        let wire = serde_json::to_value(&options).unwrap();
        assert!(wire.get("hub_cache").is_none(), "{wire}");
        assert!(!wire.to_string().contains("/node/hf"), "{wire}");
        assert!(!wire.to_string().contains("/controller/hf"), "{wire}");

        let cleared = node_download_options(
            None,
            node_cores,
            crate::cli::HubOptions {
                hub_cache: Some(controller.to_owned()),
                ..Default::default()
            },
        );
        assert!(cleared.hub_cache.is_none());
        assert_eq!(cleared.core_cache.as_deref(), Some(node_cores));
    }

    #[test]
    fn storage_estimate_reports_free_space_without_creating_paths() {
        let temp = tempfile::tempdir().unwrap();
        let model_root = temp.path().join("missing/model");
        let cache_parent = temp.path().join("missing/transport");
        let options = crate::cli::HubOptions {
            core_cache: Some(model_root.clone()),
            cache_dir: Some(cache_parent.clone()),
            ..Default::default()
        };
        let estimate = storage_estimate(&options);
        assert!(
            estimate.transport_free.is_some_and(|free| free > 0),
            "{estimate:?}"
        );
        assert!(
            estimate.core_cache_free.is_some_and(|free| free > 0),
            "{estimate:?}"
        );
        assert!(!temp.path().join("missing").exists());
    }

    #[test]
    fn download_progress_is_negotiated_within_protocol_six() {
        let harness = harness(46);
        let hello = harness.agent.hello().unwrap();
        assert_eq!(hello.version, PROTOCOL_VERSION);
        assert!(hello.download_progress);
        let mut value = serde_json::to_value(&hello).unwrap();
        value.as_object_mut().unwrap().remove("download_progress");
        let old: Hello = serde_json::from_value(value).unwrap();
        assert!(!old.download_progress);
    }

    #[test]
    fn roce_hairpin_is_negotiated_within_protocol_seven() {
        let harness = harness(47);
        let hello = harness.agent.hello().unwrap();
        assert_eq!(hello.version, PROTOCOL_VERSION);
        assert!(hello.roce_hairpin);
        hello.require_roce_hairpin().unwrap();
        let mut value = serde_json::to_value(&hello).unwrap();
        value.as_object_mut().unwrap().remove("roce_hairpin");
        let old: Hello = serde_json::from_value(value).unwrap();
        assert!(!old.roce_hairpin);
        let err = old.require_roce_hairpin().unwrap_err().to_string();
        assert!(err.contains("Grant.roce_hairpin"), "{err}");
    }

    #[test]
    fn a_failed_progress_report_stops_reporting_but_not_the_download() {
        use flare_helios::core::progress::AcquisitionProgress;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let counters = AcquisitionProgress::new();
        let worker = counters.clone();
        let reports = Arc::new(AtomicUsize::new(0));
        let observed = reports.clone();
        let result = watch_download(
            &counters,
            move || {
                for _ in 0..7 {
                    worker.record_network_bytes(1 << 20);
                    thread::sleep(Duration::from_millis(60));
                }
                Ok::<_, Failure>(42)
            },
            move |_| {
                observed.fetch_add(1, Ordering::Relaxed);
                Err("controller disconnected".into())
            },
        );
        assert_eq!(result.unwrap(), 42);
        assert_eq!(counters.snapshot().network_bytes, 7 << 20);
        assert_eq!(reports.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_controller_disconnect_stops_reports_but_not_the_download() {
        use flare_helios::core::progress::AcquisitionProgress;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let peer_key = Key::from_seed(&[71; 32]).unwrap();
        let accept = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            Session::accept(stream, &peer_key).unwrap()
        });
        let mut session = Session::connect(&address, &Key::from_seed(&[72; 32]).unwrap()).unwrap();
        let _peer = accept.join().unwrap();

        let counters = AcquisitionProgress::new();
        let worker = counters.clone();
        let reports = Arc::new(AtomicUsize::new(0));
        let observed = reports.clone();
        let result = watch_download(
            &counters,
            move || {
                for _ in 0..7 {
                    worker.record_network_bytes(1 << 20);
                    thread::sleep(Duration::from_millis(60));
                }
                Ok::<_, Failure>(42)
            },
            move |_| {
                observed.fetch_add(1, Ordering::Relaxed);
                session
                    .try_clone_stream()?
                    .shutdown(std::net::Shutdown::Both)?;
                session.write_frame(frame::DOWNLOAD_PROGRESS, b"{}")
            },
        );
        assert_eq!(result.unwrap(), 42);
        assert_eq!(counters.snapshot().network_bytes, 7 << 20);
        assert_eq!(reports.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn run_defaults_to_the_installed_executable_only_when_no_override_is_named() {
        for binary in [None, Some(Value::Null)] {
            let harness = harness(45);
            let mut session = pair_accept_first(&harness);
            put(
                &mut session,
                "core",
                "export-13/model.safetensors",
                b"core bytes",
                None,
            );
            let grant = grant_for(&harness, 0, None);
            let mut request = run_request(&grant, 0, "missing-executable");
            let error = session
                .request(frame::RUN, &request)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("executable missing-executable is not cached"),
                "{error}"
            );
            let mut session = connect(&harness, &harness.controller);
            request["binary"] = json!(123);
            assert!(session.request(frame::RUN, &request).is_err());
            let mut session = connect(&harness, &harness.controller);
            if let Some(binary) = binary {
                request["binary"] = binary;
            } else {
                request.as_object_mut().unwrap().remove("binary");
            }
            session.request(frame::RUN, &request).unwrap();
            let (lines, exit) = collect(&mut session);
            assert_eq!(exit, 0);
            assert!(lines.contains(&harness.agent.executable.to_string_lossy().into_owned()));
            assert_eq!(
                fs::read_dir(harness.agent.cache.join("bin"))
                    .unwrap()
                    .count(),
                0
            );
        }
    }

    #[test]
    fn unpaired_nodes_refuse_requests_and_pair_through_their_join_code() {
        let harness = harness(1);
        let mut session = connect(&harness, &harness.controller);
        let refused = session
            .request(frame::STATUS, &json!({}))
            .err()
            .unwrap()
            .to_string();
        assert!(
            refused.contains("not an authorized controller"),
            "{refused}"
        );
        let mut session = connect(&harness, &harness.controller);
        let refused = session
            .request(
                frame::PAIR,
                &json!({"controllers": record(&harness.controller)}),
            )
            .err()
            .unwrap()
            .to_string();
        assert!(refused.contains("accepts no pairing"), "{refused}");
        let mut session = connect(&harness, &harness.controller);
        session
            .write_frame(
                frame::CONTROLLERS,
                &serde_json::to_vec(&record(&harness.controller)).unwrap(),
            )
            .unwrap();
        assert!(
            session
                .expect(frame::OK)
                .err()
                .unwrap()
                .to_string()
                .contains("not an authorized")
        );

        harness
            .agent
            .dir
            .set_join_code("ABCD-EFGH-IJKL-MNOP", 60)
            .unwrap();
        let mut session = connect(&harness, &harness.controller);
        let wrong = hmac_sha256(&[0; 32], session.handshake_hash());
        let refused = session
            .request(
                frame::PAIR,
                &json!({"proof": hex(&wrong), "controllers": record(&harness.controller)}),
            )
            .err()
            .unwrap()
            .to_string();
        assert!(refused.contains("proof rejected"), "{refused}");
        let other = Key::from_seed(&[9; 32]).unwrap();
        let mut session = connect(&harness, &harness.controller);
        assert!(
            session
                .request(frame::PAIR, &json!({"controllers": record(&other)}))
                .is_err()
        );

        let mut session = connect(&harness, &harness.controller);
        let key = crate::orbit::store::join_key("abcd efgh ijkl mnop");
        let proof = hmac_sha256(
            &key,
            &[b"controller".as_slice(), session.handshake_hash()].concat(),
        );
        let reply: Value = serde_json::from_slice(
            &session
                .request(
                    frame::PAIR,
                    &json!({"proof": hex(&proof), "controllers": record(&harness.controller)}),
                )
                .unwrap(),
        )
        .unwrap();
        let expected = hmac_sha256(
            &key,
            &[b"node".as_slice(), session.handshake_hash()].concat(),
        );
        assert_eq!(reply["proof"], hex(&expected));
        assert_eq!(reply["public_key"], harness.agent.key.public().to_hex());
        assert!(harness.agent.dir.join_code().unwrap().is_none());

        let status: Value = serde_json::from_slice(
            &session
                .request(frame::STATUS, &json!({"toward": "127.0.0.1"}))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(status["controllers_revision"], 1);
        assert_eq!(status["address_toward"], "127.0.0.1");
        assert!(status["group"].is_null());
        let mut stranger = connect(&harness, &other);
        assert!(stranger.request(frame::STATUS, &json!({})).is_err());
        let mut again = connect(&harness, &harness.controller);
        let refused = again
            .request(
                frame::PAIR,
                &json!({"controllers": record(&harness.controller)}),
            )
            .err()
            .unwrap()
            .to_string();
        assert!(refused.contains("is paired"), "{refused}");
    }

    #[test]
    fn accept_first_pairs_the_first_controller_only() {
        let harness = harness(2);
        pair_accept_first(&harness);
        assert!(!harness.agent.dir.accept_first());
        let other = Key::from_seed(&[8; 32]).unwrap();
        let mut late = connect(&harness, &other);
        assert!(
            late.request(frame::PAIR, &json!({"controllers": record(&other)}))
                .is_err()
        );
    }

    #[test]
    fn controllers_advance_through_signed_records_and_ranks_run_under_grants() {
        let harness = harness(3);
        let mut session = pair_accept_first(&harness);
        let second = Key::from_seed(&[4; 32]).unwrap();
        let revision2 = Signed::sign(
            &harness.controller,
            &ControllerSet {
                revision: 2,
                keys: vec![ControllerKey {
                    name: "second".into(),
                    public_key: second.public().to_hex(),
                }],
            },
        )
        .unwrap();
        session
            .write_frame(frame::CONTROLLERS, &serde_json::to_vec(&revision2).unwrap())
            .unwrap();
        session.expect(frame::OK).unwrap();
        assert!(session.request(frame::STATUS, &json!({})).is_err());
        let removed = Harness {
            address: harness.address.clone(),
            agent: harness.agent.clone(),
            controller: Key::from_seed(&[3; 32]).unwrap(),
            temp: tempfile::tempdir().unwrap(),
            verified: harness.verified.clone(),
        };
        let harness = Harness {
            controller: second,
            ..harness
        };
        let mut session = connect(&harness, &harness.controller);
        session.request(frame::STATUS, &json!({})).unwrap();

        let script = "#!/bin/sh\necho \"$@\"\necho err >&2\nexit 3\n";
        let name = cache::binary_name(script.as_bytes());
        put(&mut session, "binary", &name, script.as_bytes(), None);
        assert_eq!(
            session
                .request(
                    frame::HAVE,
                    &json!({"kind": "binary", "name": name, "size": script.len()})
                )
                .unwrap(),
            [1]
        );
        put(
            &mut session,
            "core",
            "export-13/model.safetensors",
            b"core bytes",
            None,
        );
        let grant = grant_for(&harness, 0, None);
        let wrong_rank = session
            .request(frame::RUN, &run_request(&grant, 1, &name))
            .err()
            .unwrap()
            .to_string();
        assert!(wrong_rank.contains("no rank 1"), "{wrong_rank}");
        let mut session = connect(&harness, &harness.controller);
        let stale = grant_for(&removed, 0, None);
        assert!(
            session
                .request(frame::RUN, &run_request(&stale, 0, &name))
                .is_err()
        );
        let mut session = connect(&harness, &harness.controller);
        let reply: Value = serde_json::from_slice(
            &session
                .request(frame::RUN, &run_request(&grant, 0, &name))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply["group"], "test-group");
        let (lines, code) = collect(&mut session);
        assert_eq!(code, 3);
        let command = lines.iter().find(|l| l.starts_with("run ")).unwrap();
        assert!(
            command.contains(
                "--rank 0 --rendezvous 0.0.0.0:29800 \
                 --max-concurrency 2 --port 8001 --publisher-keys"
            ),
            "{command}"
        );
        assert!(command.ends_with(&format!(
            "--dangerously-approve-key {} --dangerously-accept-publisher test-publisher",
            publisher().fingerprint()
        )));
        assert!(lines.contains(&"err".to_owned()));

        let mut session = connect(&harness, &harness.controller);
        session
            .request(frame::ATTACH, &json!({"group": "test-group"}))
            .unwrap();
        assert_eq!(collect(&mut session), (lines, 3));
        let mut session = connect(&harness, &harness.controller);
        let status: Value =
            serde_json::from_slice(&session.request(frame::STATUS, &json!({})).unwrap()).unwrap();
        assert_eq!(status["group"]["running"], false);
        assert_eq!(status["group"]["exit"], 3);
        assert_eq!(status["gpus"][0]["integrated"], true);
        let host_total = status["host_memory_total"]
            .as_u64()
            .expect("STATUS must report host_memory_total");
        let host_free = status["host_memory_free"]
            .as_u64()
            .expect("STATUS must report host_memory_free");
        assert!(host_total > 0 && host_free <= host_total);
        let stopped: Value = serde_json::from_slice(
            &session
                .request(frame::STOP, &json!({"group": "test-group"}))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(stopped["stopped"], false);
    }

    #[test]
    fn running_groups_are_stopped_and_outlive_their_controller_session() {
        let harness = harness(5);
        let mut session = pair_accept_first(&harness);
        let script = "#!/bin/sh\necho started\ntrap 'echo stopped; exit 7' TERM\nwhile true; do sleep 0.1; done\n";
        let name = cache::binary_name(script.as_bytes());
        put(&mut session, "binary", &name, script.as_bytes(), None);
        put(
            &mut session,
            "core",
            "export-13-rank1/model.safetensors",
            b"fixture bytes",
            Some(&[(0, 5), (8, 5)]),
        );
        let grant = grant_for(&harness, 1, None);
        session
            .request(frame::RUN, &run_request(&grant, 1, &name))
            .unwrap();
        let first = loop {
            let (tag, body) = session.read_frame().unwrap();
            if tag == frame::LOG && !body.is_empty() {
                break String::from_utf8(body).unwrap();
            }
        };
        assert_eq!(first, "started");
        drop(session);
        thread::sleep(Duration::from_millis(300));
        let mut session = connect(&harness, &harness.controller);
        let status: Value =
            serde_json::from_slice(&session.request(frame::STATUS, &json!({})).unwrap()).unwrap();
        assert_eq!(status["group"]["running"], true);
        let busy = session
            .request(
                frame::RUN,
                &run_request(&grant_for(&harness, 1, None), 1, &name),
            )
            .err()
            .unwrap()
            .to_string();
        assert!(busy.contains("runs on this node"), "{busy}");
        let mut attached = connect(&harness, &harness.controller);
        attached.request(frame::ATTACH, &json!({})).unwrap();
        let mut session = connect(&harness, &harness.controller);
        let stopped: Value =
            serde_json::from_slice(&session.request(frame::STOP, &json!({})).unwrap()).unwrap();
        assert_eq!(stopped["stopped"], true);
        let (lines, code) = collect(&mut attached);
        assert_eq!(code, 7);
        assert!(
            lines.contains(&"started".to_owned()) && lines.contains(&"stopped".to_owned()),
            "{lines:?}"
        );
        // The group's pins end with it, so a later core replaces it.
        put(
            &mut session,
            "core",
            "other-1/model.safetensors",
            b"x",
            None,
        );
        assert!(!harness.agent.cache.join("cores/export-13-rank1").exists());
    }

    fn grant_on_gpus(harness: &Harness, group: &str, gpus: &[&str]) -> Signed {
        Signed::sign(
            &harness.controller,
            &Grant {
                group: group.into(),
                name: group.into(),
                core: Core {
                    export: "export".into(),
                    length: 13,
                    files: vec!["model.safetensors".into()],
                    source: None,
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: vec![Member {
                    rank: 0,
                    name: harness.agent.name.clone(),
                    public_key: harness.agent.key.public().to_hex(),
                    address: harness.address.clone(),
                    gpus: gpus.iter().map(|g| (*g).to_owned()).collect(),
                }],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec![],
                rank_zero: vec![],
                roce_ring: false,
                transfer_fabric: None,
                roce_chain: false,
                roce_hairpin: false,
                single_host: false,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap()
    }

    #[test]
    fn groups_run_together_on_disjoint_gpus_and_status_lists_them() {
        let harness = harness(8);
        let mut session = pair_accept_first(&harness);
        let script = "#!/bin/sh\necho \"gpus=$CUDA_VISIBLE_DEVICES args=$*\"\ntrap 'exit 0' TERM\nwhile true; do sleep 0.1; done\n";
        let name = cache::binary_name(script.as_bytes());
        put(&mut session, "binary", &name, script.as_bytes(), None);
        put(
            &mut session,
            "core",
            "export-13/model.safetensors",
            b"fixture bytes",
            None,
        );
        let [a, b] = [
            "GPU-aaaaaaaa-0000-0000-0000-000000000000",
            "GPU-bbbbbbbb-0000-0000-0000-000000000000",
        ];
        let first = grant_on_gpus(&harness, "first", &[a]);
        let mut running_first = connect(&harness, &harness.controller);
        running_first
            .request(frame::RUN, &run_request(&first, 0, &name))
            .unwrap();
        let line = loop {
            let (tag, body) = running_first.read_frame().unwrap();
            if tag == frame::LOG && !body.is_empty() {
                break String::from_utf8(body).unwrap();
            }
        };
        assert!(
            line.starts_with(&format!("gpus={a} args=run ")) && line.ends_with("--gpus 0"),
            "{line}"
        );
        // A group on the held GPU, or on an unknown GPU, or on no GPU in particular, is refused.
        let mut session = connect(&harness, &harness.controller);
        let held = session
            .request(
                frame::RUN,
                &run_request(&grant_on_gpus(&harness, "clash", &[a]), 0, &name),
            )
            .err()
            .unwrap()
            .to_string();
        assert!(held.contains("holds"), "{held}");
        let mut session = connect(&harness, &harness.controller);
        let unknown = session
            .request(
                frame::RUN,
                &run_request(
                    &grant_on_gpus(&harness, "where", &["GPU-cccccccc"]),
                    0,
                    &name,
                ),
            )
            .err()
            .unwrap()
            .to_string();
        assert!(unknown.contains("no GPU"), "{unknown}");
        let mut session = connect(&harness, &harness.controller);
        assert!(
            session
                .request(
                    frame::RUN,
                    &run_request(&grant_on_gpus(&harness, "all", &[]), 0, &name)
                )
                .is_err()
        );
        // A group on the other GPU runs beside the first.
        let mut running_second = connect(&harness, &harness.controller);
        running_second
            .request(
                frame::RUN,
                &run_request(&grant_on_gpus(&harness, "second", &[b]), 0, &name),
            )
            .unwrap();
        let mut session = connect(&harness, &harness.controller);
        let status: Value =
            serde_json::from_slice(&session.request(frame::STATUS, &json!({})).unwrap()).unwrap();
        let groups = status["groups"].as_array().unwrap();
        assert_eq!(
            groups
                .iter()
                .map(|g| g["id"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["first", "second"]
        );
        assert!(groups.iter().all(|g| g["running"] == true));
        let gpus = status["gpus"].as_array().unwrap();
        assert_eq!(gpus[0]["group"], "first");
        assert_eq!(gpus[1]["group"], "second");
        assert_eq!(gpus[1]["revision"], "gb10");
        let cores = status["cores"].as_array().unwrap();
        assert_eq!(cores[0]["name"], "export-13");
        assert_eq!(cores[0]["verified"], false);
        assert_eq!(cores[0]["files"][0]["size"], 13);
        // With several groups, STOP and ATTACH must name one.
        let ambiguous = session
            .request(frame::STOP, &json!({}))
            .err()
            .unwrap()
            .to_string();
        assert!(ambiguous.contains("several groups"), "{ambiguous}");
        for group in ["first", "second"] {
            let mut session = connect(&harness, &harness.controller);
            let stopped: Value = serde_json::from_slice(
                &session
                    .request(frame::STOP, &json!({"group": group}))
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(stopped["stopped"], true);
        }
        assert_eq!(collect(&mut running_first).1, 0);
        assert_eq!(collect(&mut running_second).1, 0);
        let mut session = connect(&harness, &harness.controller);
        let status: Value =
            serde_json::from_slice(&session.request(frame::STATUS, &json!({})).unwrap()).unwrap();
        assert!(
            status["gpus"]
                .as_array()
                .unwrap()
                .iter()
                .all(|g| g["group"].is_null())
        );
    }

    fn history_group(id: &str, started: Instant) -> Arc<Group> {
        Arc::new(Group {
            id: id.into(),
            name: "history-test".into(),
            rank: 0,
            core: "model.safetensors".into(),
            gpus: Vec::new(),
            pid: 0,
            reap: Mutex::new(()),
            exited: AtomicBool::new(false),
            metrics_url: None,
            api_url: None,
            api_key_file: None,
            config_file: None,
            started,
            log: Mutex::new(Log {
                lines: VecDeque::new(),
                bytes: 0,
                exit: None,
                subscribers: Vec::new(),
                pins: None,
                core_lease: None,
                staging_lease: None,
            }),
            metrics: Mutex::new(None),
        })
    }

    #[test]
    fn history_retention_starts_at_exit_and_preserves_running_groups() {
        let started = Instant::now();
        let finished = started + SUCCESS_RETENTION * 2;
        let success = history_group("success", started);
        success.push("completed".into());
        success.log.lock().unwrap().exit = Some((0, finished));
        let failure = history_group("failure", started);
        failure.log.lock().unwrap().exit = Some((1, finished));
        let running = history_group("running", started);
        let mut groups = vec![success.clone(), failure, running];

        prune_groups(
            &mut groups,
            finished + SUCCESS_RETENTION - Duration::from_nanos(1),
        );
        assert_eq!(groups.len(), 3);
        prune_groups(&mut groups, finished + SUCCESS_RETENTION);
        assert_eq!(
            groups.iter().map(|g| g.id.as_str()).collect::<Vec<_>>(),
            ["failure", "running"]
        );
        // An attached session owns its group independently of the agent's history.
        let (lines, exit, _) = success.subscribe();
        assert_eq!(lines, ["completed"]);
        assert_eq!(exit, Some(0));
        prune_groups(&mut groups, finished + Duration::from_secs(365 * 86400));
        assert_eq!(
            groups.iter().map(|g| g.id.as_str()).collect::<Vec<_>>(),
            ["failure", "running"]
        );
    }

    #[test]
    fn completed_groups_are_count_bounded_without_another_launch() {
        let now = Instant::now();
        let mut groups = (0..RETAINED_GROUPS + 3)
            .map(|i| history_group(&format!("group-{i}"), now))
            .collect::<Vec<_>>();
        // No count limit applies while all the groups are running.
        prune_groups(&mut groups, now + SUCCESS_RETENTION);
        assert_eq!(groups.len(), RETAINED_GROUPS + 3);
        // The first launch remains active while every later launch finishes.
        for group in groups.iter().skip(1) {
            group.finish(0);
        }
        prune_groups(&mut groups, Instant::now());
        assert_eq!(groups.len(), RETAINED_GROUPS + 1);
        assert_eq!(groups[0].id, "group-0");
        assert!(groups[0].running());
        assert_eq!(groups[1].id, "group-3");
        for i in 0..RETAINED_GROUPS + 3 {
            let failure = history_group(&format!("failure-{i}"), now);
            failure.finish(1);
            groups.push(failure);
        }
        prune_groups(&mut groups, Instant::now());
        assert_eq!(
            groups
                .iter()
                .filter(|group| group.exit() == Some(1))
                .count(),
            RETAINED_GROUPS + 3
        );
        assert_eq!(
            groups
                .iter()
                .filter(|group| group.exit() == Some(0))
                .count(),
            RETAINED_GROUPS
        );
    }

    #[test]
    fn removing_history_requires_a_controller_and_preserves_live_groups() {
        let harness = harness(28);
        let now = Instant::now();
        let failed = history_group("failed", now);
        failed.push("failure detail".into());
        failed.finish(7);
        harness
            .agent
            .groups
            .lock()
            .unwrap()
            .extend([failed.clone(), history_group("live", now)]);
        // An unpaired controller cannot remove history.
        let mut stranger = connect(&harness, &harness.controller);
        assert!(
            stranger
                .request(frame::REMOVE, &json!({"group": "failed"}))
                .is_err()
        );
        let mut session = pair_accept_first(&harness);
        assert!(
            session
                .request(frame::REMOVE, &json!({"group": "live"}))
                .is_err()
        );
        assert_eq!(harness.agent.groups().len(), 2);
        let mut session = connect(&harness, &harness.controller);
        let removed: Value = serde_json::from_slice(
            &session
                .request(frame::REMOVE, &json!({"group": "failed"}))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(removed["removed"], 1);
        assert_eq!(harness.agent.groups()[0].id, "live");
        assert_eq!(failed.subscribe().0, ["failure detail"]);
        // Retrying after another controller removed the same record is harmless.
        let removed: Value = serde_json::from_slice(
            &session
                .request(frame::REMOVE, &json!({"group": "failed"}))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(removed["removed"], 0);
    }

    #[test]
    fn sampler_and_queries_remove_expired_history() {
        let harness = harness(27);
        let now = Instant::now();
        let expired = history_group("expired", now - SUCCESS_RETENTION * 2);
        expired.log.lock().unwrap().exit = Some((0, now - SUCCESS_RETENTION));
        harness.agent.groups.lock().unwrap().push(expired.clone());
        harness.agent.sample();
        assert!(harness.agent.groups.lock().unwrap().is_empty());

        harness.agent.groups.lock().unwrap().push(expired.clone());
        assert!(
            harness.agent.metrics()["groups"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        harness.agent.groups.lock().unwrap().push(expired.clone());
        let state: Value =
            serde_json::from_slice(&status(&harness.agent, &json!({})).unwrap()).unwrap();
        assert!(state["groups"].as_array().unwrap().is_empty());
        assert!(state["group"].is_null());
        harness.agent.groups.lock().unwrap().push(expired);
        assert!(harness.agent.find_group(Some("expired")).is_err());
    }

    #[test]
    fn metrics_urls_follow_rank_zero_bind_options() {
        assert_eq!(
            metrics_url(&[]),
            "http://127.0.0.1:8000/metrics?format=json"
        );
        assert_eq!(
            metrics_url(&[
                "--host".into(),
                "0.0.0.0".into(),
                "--port".into(),
                "8001".into()
            ]),
            "http://127.0.0.1:8001/metrics?format=json"
        );
        assert_eq!(
            metrics_url(&["--host".into(), "10.1.2.3".into()]),
            "http://10.1.2.3:8000/metrics?format=json"
        );
        assert_eq!(
            metrics_url(&["--host".into(), "::1".into(), "--port".into(), "9".into()]),
            "http://[::1]:9/metrics?format=json"
        );
    }

    #[test]
    fn metrics_urls_honor_bind_overrides() {
        let cases: &[(&[&str], &str)] = &[
            (
                &[
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8001",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "8000",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "8000",
                ],
                "http://127.0.0.1:8000/metrics?format=json",
            ),
            (
                &[
                    "--host",
                    "10.1.2.3",
                    "--port",
                    "8001",
                    "--host=::1",
                    "--port=9000",
                ],
                "http://[::1]:9000/metrics?format=json",
            ),
            (
                &[
                    "--host=10.1.2.3",
                    "--port=8001",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "8000",
                ],
                "http://127.0.0.1:8000/metrics?format=json",
            ),
            (
                &["--host=::", "--port=9000"],
                "http://127.0.0.1:9000/metrics?format=json",
            ),
        ];
        for (options, expected) in cases {
            let options = options.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            assert_eq!(metrics_url(&options), *expected, "{options:?}");
        }
    }

    #[test]
    fn the_sampler_scrapes_rank_zero_metrics_and_reports_gpus_with_holders() {
        let harness = harness(9);
        let mut session = pair_accept_first(&harness);
        // A stand-in for rank zero's HTTP server: every request gets one JSON document.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                let mut buffer = [0u8; 1024];
                let _ = std::io::Read::read(&mut stream, &mut buffer);
                let body = r#"{"generated_tokens":1234,"active":2}"#;
                let _ = std::io::Write::write_all(
                    &mut stream,
                    format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                );
            }
        });
        let script = "#!/bin/sh\ntrap 'exit 0' TERM\necho ready\nwhile true; do sleep 0.1; done\n";
        let name = cache::binary_name(script.as_bytes());
        put(&mut session, "binary", &name, script.as_bytes(), None);
        put(
            &mut session,
            "core",
            "export-13/model.safetensors",
            b"core bytes",
            None,
        );
        let a = "GPU-aaaaaaaa-0000-0000-0000-000000000000";
        let grant = Signed::sign(
            &harness.controller,
            &Grant {
                group: "serving".into(),
                name: "serving".into(),
                core: Core {
                    export: "export".into(),
                    length: 13,
                    files: vec!["model.safetensors".into()],
                    source: None,
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: vec![Member {
                    rank: 0,
                    name: harness.agent.name.clone(),
                    public_key: harness.agent.key.public().to_hex(),
                    address: harness.address.clone(),
                    gpus: vec![a.into()],
                }],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec![],
                rank_zero: vec![
                    "--host".into(),
                    "127.0.0.2".into(),
                    "--port".into(),
                    "0".into(),
                    "--host".into(),
                    "0.0.0.0".into(),
                    "--port".into(),
                    port.to_string(),
                ],
                roce_ring: false,
                transfer_fabric: None,
                roce_chain: false,
                roce_hairpin: false,
                single_host: false,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();
        let mut running = connect(&harness, &harness.controller);
        running
            .request(frame::RUN, &run_request(&grant, 0, &name))
            .unwrap();
        loop {
            let (tag, body) = running.read_frame().unwrap();
            assert_eq!(tag, frame::LOG);
            if body == b"ready" {
                break;
            }
            assert!(body.is_empty(), "unexpected child output: {body:?}");
        }
        harness.agent.sample();
        let mut session = connect(&harness, &harness.controller);
        let metrics: Value =
            serde_json::from_slice(&session.request(frame::METRICS, &json!({})).unwrap()).unwrap();
        assert!(metrics["at"].as_u64().unwrap() > 0);
        let gpus = metrics["gpus"].as_array().unwrap();
        assert_eq!(gpus[0]["utilization"], 7);
        assert_eq!(gpus[0]["group"], "serving");
        assert!(gpus[1]["group"].is_null());
        let group = &metrics["groups"][0];
        assert_eq!(group["name"], "serving");
        assert_eq!(group["metrics"]["generated_tokens"], 1234);
        assert!(group["metrics_at"].as_u64().unwrap() > 0);
        let mut session = connect(&harness, &harness.controller);
        session
            .request(frame::STOP, &json!({"group": "serving"}))
            .unwrap();
        assert_eq!(collect(&mut running).1, 0);
    }

    #[test]
    fn fabric_transfers_stream_ranges_directly_or_through_relays() {
        for ring in [false, true] {
            use crate::orbit::{fabric, store::Node};
            let hosts = (80..86)
                .map(|seed| Harness {
                    controller: Key::from_seed(&[80; 32]).unwrap(),
                    ..harness(seed)
                })
                .collect::<Vec<_>>();
            for host in &hosts {
                pair_accept_first(host);
            }
            let nodes = hosts
                .iter()
                .enumerate()
                .map(|(rank, h)| Node {
                    name: format!("rank{rank}"),
                    address: h.address.clone(),
                    public_key: h.agent.key.public().to_hex(),
                    fingerprint: h.agent.key.public().fingerprint(),
                })
                .collect::<Vec<_>>();
            let records = hosts
                .iter()
                .map(|h| {
                    connect(h, &h.controller)
                        .request(frame::FABRIC, &json!({}))
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let bytes = (0..4_000_019).map(|i| (i % 251) as u8).collect::<Vec<_>>();
            let core = hosts[0].temp.path().join("model.safetensors");
            fs::write(&core, &bytes).unwrap();
            let mut grant = Grant {
                group: "ring".into(),
                name: "ring".into(),
                core: Core {
                    export: "ring".into(),
                    length: bytes.len() as u64,
                    files: vec!["model.safetensors".into()],
                    source: Some(Source {
                        public_key: nodes[0].public_key.clone(),
                        path: core.display().to_string(),
                    }),
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: nodes
                    .iter()
                    .enumerate()
                    .map(|(rank, node)| Member {
                        rank,
                        name: node.name.clone(),
                        public_key: node.public_key.clone(),
                        address: node.address.clone(),
                        gpus: vec![],
                    })
                    .collect(),
                rendezvous: String::new(),
                serving: vec![],
                rank_zero: vec![],
                roce_ring: ring,
                roce_chain: false,
                roce_hairpin: false,
                transfer_fabric: Some(fabric::plan(&nodes, &records, ring, false, false, false).unwrap()),
                single_host: false,
                issued: now(),
                expires: now() + 60,
            };
            let ranges = [(0u64, 100_001u64), (1_000_000, 2_999_999)];
            let request = |grant: &Grant, rank: usize| {
                json!({
                    "grant": Signed::sign(&hosts[0].controller, grant).unwrap(), "publisher": publisher(),
                    "source": {"public_key": nodes[0].public_key, "address": "127.0.0.1:1"},
                    "directory": format!("ring-{}-rank{rank}", bytes.len()),
                    "streams": ([0, 4, 8, 16, 32, 64][rank]),
                    "files": [{"name": "model.safetensors", "size": bytes.len(), "ranges": ranges}],
                })
            };
            for count in [json!(0), json!(65), json!("8")] {
                let mut invalid = request(&grant, 1);
                invalid["streams"] = count;
                let error = connect(&hosts[1], &hosts[1].controller)
                    .request(frame::TRANSFER, &invalid)
                    .unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("transfer streams must be in 1..=64")
                );
            }
            // The unusable management address cannot carry payloads in either topology.
            thread::scope(|scope| {
                for rank in 1..hosts.len() {
                    let host = &hosts[rank];
                    let request = request(&grant, rank);
                    scope.spawn(move || {
                        let reply: Value = serde_json::from_slice(
                            &connect(host, &host.controller)
                                .request(frame::TRANSFER, &request)
                                .unwrap(),
                        )
                        .unwrap();
                        assert_eq!(reply["received"], cache::range_bytes(&ranges));
                        assert_eq!(reply["verified"], true);
                    });
                }
            });
            for rank in 1..hosts.len() {
                let dir_name = format!("ring-{}-rank{rank}", bytes.len());
                let entry = hosts[rank]
                    .agent
                    .resolve_orbit_entry(&dir_name)
                    .unwrap()
                    .expect("published entry in helios::core::cache::Root");
                let directory = entry.directory();
                let copy = fs::read(directory.join("model.safetensors")).unwrap();
                assert_eq!(copy.len(), bytes.len());
                for (offset, count) in ranges {
                    let span = offset as usize..(offset + count) as usize;
                    assert_eq!(copy[span.clone()], bytes[span]);
                }
                assert!(copy[100_001..1_000_000].iter().all(|&b| b == 0));
                assert!(directory.join(VERIFIED).exists());
                assert_eq!(hosts[rank].verified.lock().unwrap().len(), 1);
                // Verify the same entry is directly discoverable via `distribution::receive_rank`'s selector.
                let root = hosts[rank].agent.core_root().unwrap();
                let (_, via_rank_ref) = root
                    .resolve_source_ref(&format!("ring-rank{rank}"))
                    .unwrap()
                    .expect("rank source ref shared with distribution::receive_rank");
                assert_eq!(via_rank_ref.directory(), directory);
            }
            assert!(
                hosts[1]
                    .agent
                    .resolve_orbit_entry(&format!("ring-{}-rank2", bytes.len()))
                    .unwrap()
                    .is_none()
            );

            if !ring {
                continue;
            }

            // A node with the wrong identity cannot relay a member's request, even with its grant.
            let fetch = json!({"grant": Signed::sign(&hosts[0].controller, &grant).unwrap(),
            "source_rank": 0, "destination_rank": 2, "rail": 0,
            "name": "model.safetensors", "size": bytes.len(), "ranges": ranges});
            let mut stranger = connect(&hosts[1], &hosts[3].agent.key);
            assert!(
                stranger
                    .request(frame::FETCH_FABRIC, &fetch)
                    .unwrap_err()
                    .to_string()
                    .contains("next member")
            );

            // The right identity on an unsigned interface is rejected before forwarding.
            grant.transfer_fabric.as_mut().unwrap().links[1][2][0]
                .to
                .set_ip("127.0.0.2".parse().unwrap());
            grant.transfer_fabric.as_mut().unwrap().links[2][1][0]
                .from
                .set_ip("127.0.0.2".parse().unwrap());
            let mut fetch = fetch;
            fetch["grant"] =
                serde_json::to_value(Signed::sign(&hosts[0].controller, &grant).unwrap()).unwrap();
            let mut wrong_link = connect(&hosts[1], &hosts[2].agent.key);
            assert!(
                wrong_link
                    .request(frame::FETCH_FABRIC, &fetch)
                    .unwrap_err()
                    .to_string()
                    .contains("fabric interfaces")
            );

            // A dead next hop never falls back to the management address. Cache hits need no hop.
            grant.transfer_fabric =
                Some(fabric::plan(&nodes, &records, ring, false, false, false).unwrap());
            let closed = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = closed.local_addr().unwrap().port();
            drop(closed);
            grant.transfer_fabric.as_mut().unwrap().links[1][2][0]
                .from
                .set_port(port);
            grant.transfer_fabric.as_mut().unwrap().links[2][1][0]
                .to
                .set_port(port);
            let cached = request(&grant, 2);
            let reply: Value = serde_json::from_slice(
                &connect(&hosts[2], &hosts[2].controller)
                    .request(frame::TRANSFER, &cached)
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(reply["received"], 0);
            assert_eq!(reply["verified"], false);
            let mut cold = cached;
            cold["directory"] = "cold-ring-rank2".into();
            assert!(
                connect(&hosts[2], &hosts[2].controller)
                    .request(frame::TRANSFER, &cold)
                    .is_err()
            );
            assert!(
                !hosts[2]
                    .agent
                    .cache
                    .join("cores/cold-ring-rank2/.verified")
                    .exists()
            );
        }
    }

    #[test]
    fn nodes_fetch_core_ranges_from_a_source_node_under_a_grant() {
        let source = harness(6);
        let peer = Harness {
            controller: Key::from_seed(&[6; 32]).unwrap(),
            ..harness(7)
        };
        pair_accept_first(&source);
        pair_accept_first(&peer);
        let core = source.temp.path().join("held/model.safetensors");
        fs::create_dir_all(core.parent().unwrap()).unwrap();
        let bytes: Vec<u8> = (0..100_000u32).map(|i| (i % 253) as u8).collect();
        fs::write(&core, &bytes).unwrap();
        let grant = Signed::sign(
            &source.controller,
            &Grant {
                group: "g".into(),
                name: "g".into(),
                core: Core {
                    export: "export".into(),
                    length: bytes.len() as u64,
                    files: vec!["model.safetensors".into()],
                    source: Some(Source {
                        public_key: source.agent.key.public().to_hex(),
                        path: core.display().to_string(),
                    }),
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: vec![
                    Member {
                        rank: 0,
                        name: "source".into(),
                        public_key: source.agent.key.public().to_hex(),
                        address: source.address.clone(),
                        gpus: vec![],
                    },
                    Member {
                        rank: 1,
                        name: "peer".into(),
                        public_key: peer.agent.key.public().to_hex(),
                        address: peer.address.clone(),
                        gpus: vec![],
                    },
                ],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec![],
                rank_zero: vec![],
                roce_ring: false,
                transfer_fabric: None,
                roce_chain: false,
                roce_hairpin: false,
                single_host: false,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();
        let ranges = [(0u64, 4096u64), (50_000, 10_000)];
        let mut session = connect(&peer, &peer.controller);
        let reply: Value = serde_json::from_slice(
            &session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": grant,
                        "publisher": publisher(),
                        "source": {"public_key": source.agent.key.public().to_hex(), "address": source.address},
                        "directory": "export-100000-rank1",
                        "files": [{"name": "model.safetensors", "size": bytes.len(), "ranges": ranges}],
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply["received"], 14096);
        assert_eq!(reply["verified"], true);
        let entry = peer
            .agent
            .resolve_orbit_entry("export-100000-rank1")
            .unwrap()
            .expect("published entry in helios::core::cache::Root");
        let marker = entry.directory().join(VERIFIED);
        assert!(marker.is_file());
        let expected_staged = peer
            .agent
            .staging_root()
            .join("cores/export-100000-rank1/model.safetensors");
        assert_eq!(
            peer.verified.lock().unwrap().as_slice(),
            [(expected_staged, Some(1))]
        );
        // A repeated transfer of held files neither fetches nor verifies again.
        let request = json!({
            "grant": grant,
            "publisher": publisher(),
            "source": {"public_key": source.agent.key.public().to_hex(), "address": source.address},
            "directory": "export-100000-rank1",
            "files": [{"name": "model.safetensors", "size": bytes.len(), "ranges": ranges}],
        });
        let again: Value =
            serde_json::from_slice(&session.request(frame::TRANSFER, &request).unwrap()).unwrap();
        assert_eq!(
            (again["received"].as_u64(), again["verified"].as_bool()),
            (Some(0), Some(false))
        );
        assert_eq!(peer.verified.lock().unwrap().len(), 1);
        // Bytes that fail verification are removed with their directory.
        let mut rejecting = request.clone();
        rejecting["directory"] = "export-100000-rank2".into();
        rejecting["publisher"] = serde_json::to_value(Publisher {
            namespace: "reject".into(),
            ..publisher()
        })
        .unwrap();
        let mut session = connect(&peer, &peer.controller);
        let error = session
            .request(frame::TRANSFER, &rejecting)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("failed verification and was removed"),
            "{error}"
        );
        assert!(
            peer.agent
                .resolve_orbit_entry("export-100000-rank2")
                .unwrap()
                .is_none()
        );
        assert!(
            !peer
                .agent
                .staging_root()
                .join("cores/export-100000-rank2")
                .exists()
        );
        let copy = fs::read(entry.directory().join("model.safetensors")).unwrap();
        assert_eq!(copy.len(), bytes.len());
        for &(offset, nbytes) in &ranges {
            let span = offset as usize..(offset + nbytes) as usize;
            assert_eq!(copy[span.clone()], bytes[span]);
        }
        assert!(copy[4096..50_000].iter().all(|&b| b == 0));

        let stranger = Key::from_seed(&[9; 32]).unwrap();
        let mut session = Session::connect(&source.address, &stranger).unwrap();
        exchange_hello(&mut session, &controller_hello(&stranger)).unwrap();
        session
            .write_frame(
                frame::FETCH,
                &json!({"grant": grant, "name": "model.safetensors", "ranges": [[0, 10]]})
                    .to_string()
                    .into_bytes(),
            )
            .unwrap();
        assert!(
            session
                .expect(frame::OK)
                .err()
                .unwrap()
                .to_string()
                .contains("not a member")
        );
        let mut session = Session::connect(&source.address, &peer.agent.key).unwrap();
        exchange_hello(&mut session, &peer.agent.hello().unwrap()).unwrap();
        session
            .write_frame(
                frame::FETCH,
                &json!({"grant": grant, "name": "other", "ranges": [[0, 10]]})
                    .to_string()
                    .into_bytes(),
            )
            .unwrap();
        assert!(session.expect(frame::OK).is_err());

        let mut session = connect(&source, &source.controller);
        session
            .write_frame(
                frame::GET,
                &json!({"path": core, "offset": 50_000, "nbytes": 16})
                    .to_string()
                    .into_bytes(),
            )
            .unwrap();
        let (tag, length) = session.read_header().unwrap();
        assert_eq!((tag, length), (frame::OK, 16));
        assert_eq!(session.read_body(16, 16).unwrap(), bytes[50_000..50_016]);
        assert!(
            session
                .request(frame::STAT, &json!({"path": "relative"}))
                .is_err()
        );
    }

    #[test]
    fn put_and_transfer_preserve_managed_cache_and_enforce_grant_expiry() {
        let source = harness(31);
        let peer = Harness {
            controller: Key::from_seed(&[31; 32]).unwrap(),
            ..harness(32)
        };
        let _source_session = pair_accept_first(&source);
        let mut peer_session = pair_accept_first(&peer);
        // Seed a sentinel inside managed Helios cache directories in `peer.agent.core_cache`.
        let root = peer.agent.core_root().unwrap();
        let sentinel = peer.agent.core_cache.join("models/keep-sentinel");
        fs::create_dir_all(&sentinel).unwrap();
        fs::write(sentinel.join("data"), b"490gib-safe").unwrap();
        drop(root);

        let bytes = b"fixture core payload".to_vec();
        let core = source.temp.path().join("model.safetensors");
        fs::write(&core, &bytes).unwrap();
        // Controller PUT into peer must never evict managed Helios cache subdirs.
        put(
            &mut peer_session,
            "core",
            "put-check-20/model.safetensors",
            &bytes,
            None,
        );
        assert!(sentinel.join("data").is_file());

        // Expired grants must be rejected on TRANSFER, FETCH, FETCH_FABRIC, and RUN.
        let expired_grant = Signed::sign(
            &source.controller,
            &Grant {
                group: "expired".into(),
                name: "expired".into(),
                core: Core {
                    export: "exp".into(),
                    length: bytes.len() as u64,
                    files: vec!["model.safetensors".into()],
                    source: Some(Source {
                        public_key: source.agent.key.public().to_hex(),
                        path: core.display().to_string(),
                    }),
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: vec![
                    Member {
                        rank: 0,
                        name: "source".into(),
                        public_key: source.agent.key.public().to_hex(),
                        address: source.address.clone(),
                        gpus: vec![],
                    },
                    Member {
                        rank: 1,
                        name: "peer".into(),
                        public_key: peer.agent.key.public().to_hex(),
                        address: peer.address.clone(),
                        gpus: vec![],
                    },
                ],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec![],
                rank_zero: vec![],
                roce_ring: false,
                transfer_fabric: None,
                roce_chain: false,
                roce_hairpin: false,
                single_host: false,
                issued: now().saturating_sub(120),
                expires: now().saturating_sub(1),
            },
        )
        .unwrap();
        let err = connect(&peer, &peer.controller)
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": expired_grant,
                    "publisher": publisher(),
                    "source": {"public_key": source.agent.key.public().to_hex(), "address": source.address},
                    "directory": "exp-20-rank1",
                    "files": [{"name": "model.safetensors", "size": bytes.len(), "ranges": [[0, bytes.len()]]}],
                }),
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("expired"), "{err}");

        let mut fetch_session = Session::connect(&source.address, &peer.agent.key).unwrap();
        exchange_hello(&mut fetch_session, &peer.agent.hello().unwrap()).unwrap();
        fetch_session
            .write_frame(
                frame::FETCH,
                &json!({"grant": expired_grant, "name": "model.safetensors", "ranges": [[0, 10]]})
                    .to_string()
                    .into_bytes(),
            )
            .unwrap();
        let err = fetch_session.expect(frame::OK).unwrap_err().to_string();
        assert!(err.contains("expired"), "{err}");

        let mut fabric_session = Session::connect(&source.address, &peer.agent.key).unwrap();
        exchange_hello(&mut fabric_session, &peer.agent.hello().unwrap()).unwrap();
        fabric_session
            .write_frame(
                frame::FETCH_FABRIC,
                &json!({
                    "grant": expired_grant,
                    "source_rank": 0,
                    "destination_rank": 1,
                    "rail": 0,
                    "name": "model.safetensors",
                    "size": bytes.len(),
                    "ranges": [[0, 10]],
                })
                .to_string()
                .into_bytes(),
            )
            .unwrap();
        let err = fabric_session.expect(frame::OK).unwrap_err().to_string();
        assert!(err.contains("expired"), "{err}");

        let err = connect(&source, &source.controller)
            .request(frame::RUN, &run_request(&expired_grant, 0, "unused"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("expired"), "{err}");

        // Peer RUN (`local_core == false`) must accept `+` in Grant.core.files (multi-deployment
        // cache names), pass `--core-cache <agent.core_cache>`, and strip duplicate RoCE flags.
        let script = "#!/bin/sh\necho \"$*\"\n";
        let bin_name = cache::binary_name(script.as_bytes());
        put(&mut peer_session, "binary", &bin_name, script.as_bytes(), None);
        let peer_grant = Signed::sign(
            &peer.controller,
            &Grant {
                group: "peer-plus".into(),
                name: "peer-plus".into(),
                core: Core {
                    export: "exp".into(),
                    length: 4096,
                    files: vec!["gb10-tp1+tp2-20261130".into()],
                    source: None,
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: vec![
                    Member {
                        rank: 0,
                        name: "source".into(),
                        public_key: source.agent.key.public().to_hex(),
                        address: source.address.clone(),
                        gpus: vec![],
                    },
                    Member {
                        rank: 1,
                        name: "peer".into(),
                        public_key: peer.agent.key.public().to_hex(),
                        address: peer.address.clone(),
                        gpus: vec![],
                    },
                ],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec!["--roce-ring".into(), "--max-concurrency".into(), "4".into()],
                rank_zero: vec![],
                roce_ring: false,
                roce_chain: true,
                roce_hairpin: false,
                transfer_fabric: None,
                single_host: false,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();
        let mut run_sess = connect(&peer, &peer.controller);
        run_sess
            .request(frame::RUN, &run_request(&peer_grant, 1, &bin_name))
            .unwrap();
        let (lines, exit) = collect(&mut run_sess);
        assert_eq!(exit, 0);
        let joined = lines.join(" ");
        assert!(
            joined.contains(&format!("--core-cache {}", peer.agent.core_cache.display())),
            "{joined}"
        );
        assert!(!joined.contains("--roce-ring"), "{joined}");
        assert_eq!(joined.matches("--roce-chain").count(), 1, "{joined}");
        assert_eq!(joined.matches("--roce-proxy").count(), 1, "{joined}");
        assert!(!joined.contains("--roce-hairpin"), "{joined}");
    }

    #[test]
    fn hairpin_grant_passes_explicit_roce_hairpin_so_pre_hairpin_executable_fails() {
        let harness = harness(49);
        assert!(harness.agent.hello().unwrap().roce_hairpin);
        let mut session = pair_accept_first(&harness);
        // Simulate a pre-hairpin protocol-7 executable uploaded via --executable: accepts bare
        // --roce-ring/--roce-chain (interpreting them as CPU relay) but rejects --roce-hairpin
        // and --roce-proxy as unknown CLI flags.
        let pre_hairpin_bin = b"#!/bin/sh
for arg in \"$@\"; do
  case \"$arg\" in
    --roce-hairpin|--roce-proxy)
      echo \"error: unexpected argument '$arg' found\" >&2
      exit 2
      ;;
  esac
done
echo \"legacy-cpu-relay: $*\"
exit 0
";
        let bin_name = cache::binary_name(pre_hairpin_bin);
        put(&mut session, "binary", &bin_name, pre_hairpin_bin, None);
        let core_bytes = b"core";
        let core_name = format!("exp-{}/model.safetensors", core_bytes.len());
        put(&mut session, "core", &core_name, core_bytes, None);

        for (roce_ring, roce_chain) in [(true, false), (false, true)] {
            let grant = Signed::sign(
                &harness.controller,
                &Grant {
                    group: format!("hairpin-{roce_ring}-{roce_chain}"),
                    name: "hairpin".into(),
                    core: Core {
                        export: "exp".into(),
                        length: core_bytes.len() as u64,
                        files: vec!["model.safetensors".into()],
                        source: None,
                        envelope_digest: [0u8; 32],
                        tensor_parallel: None,
                        deployment_id: None,
                    },
                    members: vec![
                        Member {
                            rank: 0,
                            name: "n0".into(),
                            public_key: harness.agent.key.public().to_hex(),
                            address: harness.address.clone(),
                            gpus: vec![],
                        },
                        Member {
                            rank: 1,
                            name: "n1".into(),
                            public_key: "11".repeat(32),
                            address: "127.0.0.1:29901".into(),
                            gpus: vec![],
                        },
                    ],
                    rendezvous: "127.0.0.1:29800".into(),
                    serving: vec![],
                    rank_zero: vec![],
                    roce_ring,
                    roce_chain,
                    roce_hairpin: true,
                    transfer_fabric: None,
                    single_host: false,
                    issued: now(),
                    expires: now() + 60,
                },
            )
            .unwrap();
            let mut run_sess = connect(&harness, &harness.controller);
            run_sess
                .request(frame::RUN, &run_request(&grant, 0, &bin_name))
                .unwrap();
            let (lines, exit) = collect(&mut run_sess);
            assert_eq!(exit, 2, "pre-hairpin executable must reject --roce-hairpin: {lines:?}");
            let joined = lines.join("\n");
            assert!(
                joined.contains("unexpected argument '--roce-hairpin'"),
                "{joined}"
            );
        }
    }

    #[test]
    fn reaper_finishes_group_even_when_grandchild_holds_stdio_open() {
        let harness = harness(33);
        let mut session = pair_accept_first(&harness);
        let pid_file = harness.temp.path().join("grandchild.pid");
        // Spawn a background grandchild inheriting stdout/stderr, then exit immediately.
        let script = format!(
            "#!/bin/sh\necho started\nsleep 30 &\necho $! > {}\nexit 0\n",
            pid_file.display()
        );
        let bin_name = cache::binary_name(script.as_bytes());
        put(&mut session, "binary", &bin_name, script.as_bytes(), None);
        put(
            &mut session,
            "core",
            "export-13/model.safetensors",
            b"fixture bytes",
            None,
        );
        let grant = grant_on_gpus(
            &harness,
            "leaked-fd",
            &["GPU-aaaaaaaa-0000-0000-0000-000000000000"],
        );
        let started = Instant::now();
        let mut run_sess = connect(&harness, &harness.controller);
        run_sess
            .request(frame::RUN, &run_request(&grant, 0, &bin_name))
            .unwrap();
        let (lines, exit) = collect(&mut run_sess);
        assert_eq!(exit, 0);
        assert!(lines.iter().any(|l| l == "started"), "{lines:?}");
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "reaper blocked on grandchild stdio for {:?}",
            started.elapsed()
        );
        // GPU must be free immediately after finish.
        let status: Value = serde_json::from_slice(
            &connect(&harness, &harness.controller)
                .request(frame::STATUS, &json!({}))
                .unwrap(),
        )
        .unwrap();
        assert!(
            status["gpus"]
                .as_array()
                .unwrap()
                .iter()
                .all(|g| g["group"].is_null())
        );
        if let Ok(pid_text) = fs::read_to_string(&pid_file)
            && let Ok(pid) = pid_text.trim().parse::<i32>()
        {
            unsafe { libc::kill(pid, libc::SIGKILL) };
        }
    }

    #[test]
    fn atomic_private_writes_create_owner_only_secrets() {
        let temp = tempfile::tempdir().unwrap();
        let key_path = temp.path().join("agent/node.key");
        let _ = Key::load_or_create(&key_path).unwrap();
        assert_eq!(fs::metadata(&key_path).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(
            fs::metadata(key_path.parent().unwrap())
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        let dir = AgentDir::new(temp.path().join("agent2"));
        dir.set_join_code("ABCD-EFGH-IJKL-MNOP", 60).unwrap();
        assert_eq!(
            fs::metadata(temp.path().join("agent2/join-code"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        let orbit_path = temp.path().join("orbit.toml");
        crate::orbit::store::Orbit::default().save(&orbit_path).unwrap();
        assert_eq!(
            fs::metadata(&orbit_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[test]
    fn abandoned_orbit_staging_reclaimed_on_startup_and_put_while_live_session_preserved() {
        let harness = harness(34);
        let staging_cores = cache::cores_directory(&harness.agent.staging_root());

        // Startup (`init_core_cache`) reclaims unleased abandoned staging directories.
        let startup_abandoned = staging_cores.join("abandoned-startup");
        fs::create_dir_all(&startup_abandoned).unwrap();
        fs::write(startup_abandoned.join("model.safetensors"), b"stale").unwrap();
        harness.agent.init_core_cache().unwrap();
        assert!(!startup_abandoned.exists());

        // Live controller session A stages a core and stays connected; unleased `abandoned-put`
        // is reclaimed when session B uploads another core, while session A's staged dir stays.
        let mut session_a = pair_accept_first(&harness);
        put(
            &mut session_a,
            "core",
            "live-a/model.safetensors",
            b"live-a-bytes",
            None,
        );
        let abandoned_put = staging_cores.join("abandoned-put");
        fs::create_dir_all(&abandoned_put).unwrap();
        fs::write(abandoned_put.join("model.safetensors"), b"stale").unwrap();

        let mut session_b = connect(&harness, &harness.controller);
        put(
            &mut session_b,
            "core",
            "live-b/model.safetensors",
            b"live-b-bytes",
            None,
        );
        assert!(!abandoned_put.exists());
        assert!(staging_cores.join("live-a/model.safetensors").is_file());
        assert!(staging_cores.join("live-b/model.safetensors").is_file());

        // `Root::collect()` preserves both live-session staged directories, then reclaims `live-a`
        // once session A disconnects and drops its shared staging lease.
        let root = harness.agent.core_root().unwrap();
        assert_eq!(root.collect().unwrap().staging, 0);
        drop(session_a);
        // Wait briefly for the agent thread to observe EOF and drop `staged_leases`.
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if root.collect().unwrap().staging > 0 {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert!(!staging_cores.join("live-a").exists());
        assert!(staging_cores.join("live-b/model.safetensors").is_file());
    }

    #[test]
    fn systemd_unit_quotes_core_cache_with_spaces_and_percent() {
        let plain = systemd_unit("0.0.0.0:29900", None);
        assert!(plain.contains(
            "Description=Flare agent: runs this host's rank of an orbit's serving group\n"
        ));
        assert!(plain.contains("ExecStart=%h/.local/lib/flare-agent/flare agent --listen 0.0.0.0:29900\n"));
        assert!(!plain.contains("--core-cache"));

        let quoted = systemd_unit(
            "0.0.0.0:29900",
            Some(Path::new(r#"/data/my cores/%h/"quoted"\dir"#)),
        );
        assert!(
            quoted.contains(
                r#"ExecStart=%h/.local/lib/flare-agent/flare agent --listen 0.0.0.0:29900 --core-cache "/data/my cores/%%h/\"quoted\"\\dir""#
            ),
            "{quoted}"
        );
    }

    #[test]
    fn detached_rank_survives_controller_session_disconnect() {
        let harness = harness(35);
        let mut session = pair_accept_first(&harness);
        let script = "#!/bin/sh\necho ready\nexec sleep 30\n";
        let bin_name = cache::binary_name(script.as_bytes());
        put(&mut session, "binary", &bin_name, script.as_bytes(), None);
        put(
            &mut session,
            "core",
            "export-13/model.safetensors",
            b"fixture bytes",
            None,
        );
        let grant = grant_on_gpus(
            &harness,
            "detached-rank",
            &["GPU-aaaaaaaa-0000-0000-0000-000000000000"],
        );
        let mut run_sess = connect(&harness, &harness.controller);
        run_sess
            .request(frame::RUN, &run_request(&grant, 0, &bin_name))
            .unwrap();
        let (kind, body) = run_sess.read_frame().unwrap();
        assert_eq!(kind, frame::LOG);
        assert_eq!(String::from_utf8_lossy(&body).trim(), "ready");
        // Drop the RUN session so its per-connection agent thread exits.
        drop(run_sess);
        thread::sleep(Duration::from_millis(300));
        let mut check_sess = connect(&harness, &harness.controller);
        let status: Value =
            serde_json::from_slice(&check_sess.request(frame::STATUS, &json!({})).unwrap())
                .unwrap();
        let group = status["groups"]
            .as_array()
            .unwrap()
            .iter()
            .find(|g| g["name"] == "detached-rank")
            .expect("detached-rank group present");
        assert_eq!(group["running"], true, "{status}");
        assert!(group["exit"].is_null(), "{status}");
        check_sess
            .request(frame::STOP, &json!({"group": "detached-rank"}))
            .unwrap();
    }

    fn build_signed_payload_core(
        parent: &Path,
        name: &str,
        tensor_parallel: &[u32],
        weight_fill: u8,
        core_id_byte: u8,
        export_id: Option<&str>,
    ) -> (PathBuf, Publisher, [u8; 32], Vec<(String, u64)>) {
        use flare_helios::core::{PayloadId, container, export as publish, schema::wire};
        use ring::signature::{Ed25519KeyPair, KeyPair};

        let core_dir = parent.join(name);
        fs::create_dir_all(&core_dir).unwrap();
        let key = Ed25519KeyPair::from_seed_unchecked(&[29u8; 32]).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "OrbitTest".into(),
            namespace: "local-development".into(),
            public_key,
            development: true,
        };
        let contract = flare_helios::runtime_core::wire::ServingContract {
            model_id: "owner/orbit-test".into(),
            identity: "orbit-test-sm120".into(),
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            model_contract: Some(flare_helios::runtime_core::wire::ModelContract {
                vocabulary: 8,
                graphs: vec![flare_helios::runtime_core::wire::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let graph = parent.join(format!("{name}-graph.bin"));
        fs::write(&graph, b"graph-bytes").unwrap();
        let deployments = tensor_parallel
            .iter()
            .map(|&tp| {
                let ranks = (0..tp)
                    .map(|rank| {
                        let mut weights = vec![weight_fill; 4096];
                        weights[0] = tp as u8;
                        weights[1] = rank as u8;
                        let id = PayloadId::of(&weights);
                        let raw = parent.join(format!("{name}-w-{tp}-{rank}.bin"));
                        fs::write(&raw, &weights).unwrap();
                        publish::PublishRank {
                            body: wire::RankBody {
                                rank,
                                deployment_id: format!("sm120-tp{tp}"),
                                context: Some(Default::default()),
                                allocations: vec![wire::Allocation {
                                    name: "device-0".into(),
                                    nbytes: weights.len() as u64,
                                    alignment: 4096,
                                    ..Default::default()
                                }],
                                initializers: vec![wire::Initializer {
                                    allocation: "device-0".into(),
                                    destination_offset: 0,
                                    source: Some(wire::PayloadUse {
                                        slice: Some(wire::PayloadSlice {
                                            payload_id: id.as_bytes().to_vec(),
                                            offset: 0,
                                            nbytes: weights.len() as u64,
                                        }),
                                        role: wire::PayloadRole::Weights as i32,
                                    }),
                                }],
                                graphs: vec![wire::Graph {
                                    name: "decode".into(),
                                    resource: 0,
                                    node_count: 1,
                                    ..Default::default()
                                }],
                                ..Default::default()
                            },
                            payloads: vec![publish::PublishPayload {
                                role: wire::PayloadRole::Weights,
                                relative: format!("weights/tp{tp}/rank-{rank}.safetensors"),
                                source: container::Slice::new(
                                    Arc::new(File::open(&raw).unwrap()),
                                    0,
                                    weights.len() as u64,
                                )
                                .unwrap()
                                .into(),
                                id,
                                tensor: None,
                            }],
                            resources: vec![publish::PublishResource {
                                kind: wire::ExecutableKind::Graph,
                                path: graph.clone(),
                                nbytes: 11,
                            }],
                        }
                    })
                    .collect();
                publish::PublishDeployment {
                    body: wire::DeploymentBody {
                        deployment_id: format!("sm120-tp{tp}"),
                        architecture: vec![12, 0],
                        tensor_parallel: tp,
                        contract: Some(contract.clone()),
                        cluster: export_id.map(|id| flare_helios::runtime_core::wire::Cluster {
                            world: tp,
                            export_id: id.into(),
                        }),
                        ..Default::default()
                    },
                    ranks,
                    payloads: vec![],
                }
            })
            .collect();
        let request = publish::PublishRequest {
            core: wire::CoreBody {
                model_identity: "owner/orbit-test".into(),
                hardware_identity: "sm120".into(),
                frontend: Some(flare_helios::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    flare_helios::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "local-development".into(),
                    official_source: "local-development".into(),
                    development: true,
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments,
            core_id: [core_id_byte; 32],
            public_key,
            accepted: "local-development".into(),
            no_weights: false,
        };
        publish::publish(&request, &key, publish::Destination::Directory(&core_dir)).unwrap();
        let primary = core_dir.join("model.safetensors");
        let envelope = VerifiedCore::open_tensor_parallel(
            &primary,
            std::slice::from_ref(&publisher),
            *tensor_parallel.last().unwrap(),
            None,
        )
        .unwrap()
        .envelope_digest();
        let mut files = vec![(
            "model.safetensors".to_owned(),
            fs::metadata(&primary).unwrap().len(),
        )];
        for companion in flare_helios::runtime_core::core_companions(&primary).unwrap() {
            let size = fs::metadata(core_dir.join(&companion)).unwrap().len();
            files.push((companion, size));
        }
        (primary, publisher, envelope, files)
    }

    fn real_agent_harness(seed: u8) -> Harness {
        let temp = tempfile::tempdir().unwrap();
        let dir = AgentDir::new(temp.path().join("agent"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let mut agent = Agent::new(dir, temp.path().join("cache")).unwrap();
        agent.gpus = Box::new(|| Ok(fake_gpus()));
        agent.executable = temp.path().join("installed-flare");
        agent.fabric_endpoints = Some(b"loopback 127.0.0.1/8 -\n".to_vec());
        fs::write(&agent.executable, "#!/bin/sh\necho \"$@\"\n").unwrap();
        fs::set_permissions(&agent.executable, fs::Permissions::from_mode(0o755)).unwrap();
        let agent = Arc::new(agent);
        {
            let agent = agent.clone();
            thread::spawn(move || serve_on(listener, agent));
        }
        Harness {
            address,
            agent,
            controller: Key::from_seed(&[seed; 32]).unwrap(),
            temp,
            verified: Arc::new(Mutex::new(Vec::new())),
        }
    }

    #[test]
    fn envelope_digest_blocks_stale_single_host_cache_hits_and_wrong_weights() {
        let node = real_agent_harness(41);
        let mut session = pair_accept_first(&node);
        let (primary_a, publisher, envelope_a, files_a) =
            build_signed_payload_core(node.temp.path(), "core-a", &[1], 0x11, 1, None);
        let (primary_b, _, envelope_b, files_b) =
            build_signed_payload_core(node.temp.path(), "core-b", &[1], 0x22, 2, None);
        assert_eq!(files_a, files_b, "same-arch checkpoints share filenames and lengths");
        assert_ne!(envelope_a, envelope_b);

        // Simulate a colliding directory name (`model-<len>`) on disk.
        let dir = format!("model-{}", files_a[0].1);
        let root_a = primary_a.parent().unwrap();
        for (name, _) in &files_a {
            let bytes = fs::read(root_a.join(name)).unwrap();
            put(&mut session, "core", &format!("{dir}/{name}"), &bytes, None);
        }
        let make_grant = |envelope: [u8; 32], source: Option<Source>| {
            Signed::sign(
                &node.controller,
                &Grant {
                    group: "single".into(),
                    name: "single".into(),
                    core: Core {
                        export: "model".into(),
                        length: files_a[0].1,
                        files: files_a.iter().map(|(n, _)| n.clone()).collect(),
                        source,
                        envelope_digest: envelope,
                        tensor_parallel: Some(1),
                        deployment_id: None,
                    },
                    members: vec![Member {
                        rank: 0,
                        name: node.agent.name.clone(),
                        public_key: node.agent.key.public().to_hex(),
                        address: node.address.clone(),
                        gpus: vec![],
                    }],
                    rendezvous: String::new(),
                    serving: vec![],
                    rank_zero: vec![],
                    roce_ring: false,
                    transfer_fabric: None,
                    single_host: true,
                    roce_chain: false,
                    roce_hairpin: false,
                    issued: now(),
                    expires: now() + 60,
                },
            )
            .unwrap()
        };

        let grant_a = make_grant(envelope_a, None);
        let transfer_files: Vec<Value> = files_a
            .iter()
            .map(|(n, s)| json!({"name": n, "size": s, "ranges": [[0, s]]}))
            .collect();
        let reply: Value = serde_json::from_slice(
            &session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": grant_a,
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": transfer_files,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply["verified"], true);

        // HAVE with matching envelope hits; HAVE with core_b's envelope misses despite identical
        // directory, filename, and byte length.
        let hit = session
            .request(
                frame::HAVE,
                &json!({
                    "kind": "core",
                    "name": format!("{dir}/model.safetensors"),
                    "size": files_a[0].1,
                    "envelope_digest": envelope_a,
                }),
            )
            .unwrap();
        assert_eq!(hit, vec![1]);
        let miss = session
            .request(
                frame::HAVE,
                &json!({
                    "kind": "core",
                    "name": format!("{dir}/model.safetensors"),
                    "size": files_b[0].1,
                    "envelope_digest": envelope_b,
                }),
            )
            .unwrap();
        assert_eq!(miss, vec![0]);

        // TRANSFER with core_b's envelope must NOT reuse core_a (`received:0, verified:false`),
        // and staging core_a's bytes under core_b's grant must fail verification.
        let grant_b = make_grant(envelope_b, None);
        for (name, _) in &files_a {
            let bytes = fs::read(root_a.join(name)).unwrap();
            put(&mut session, "core", &format!("{dir}/{name}"), &bytes, None);
        }
        let err = session
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": grant_b,
                    "publisher": publisher,
                    "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                    "directory": dir,
                    "files": transfer_files,
                }),
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("signed envelope differs from the grant"), "{err}");

        // RUN with core_b's grant pointing at core_a on disk must reject before spawning.
        let mismatched_run = make_grant(
            envelope_b,
            Some(Source {
                public_key: node.agent.key.public().to_hex(),
                path: primary_a.display().to_string(),
            }),
        );
        let mut run_session = connect(&node, &node.controller);
        let err = run_session
            .request(
                frame::RUN,
                &json!({"grant": mismatched_run, "rank": 0, "binary": Value::Null, "publisher": publisher}),
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("signed envelope differs from the grant"), "{err}");
        let _ = primary_b;
    }

    #[test]
    fn multi_deployment_payload_core_verifies_publishes_and_launches_rank_zero_with_tp() {
        let zero = real_agent_harness(42);
        let peer = Harness {
            controller: Key::from_seed(&[42; 32]).unwrap(),
            ..real_agent_harness(43)
        };
        let mut zero_session = pair_accept_first(&zero);
        let mut peer_session = pair_accept_first(&peer);

        let (primary, publisher, envelope, files) = build_signed_payload_core(
            zero.temp.path(),
            "multi-tp",
            &[1, 2],
            0x33,
            3,
            Some("multi-export"),
        );
        // Confirm `VerifiedCore::open(..., None)` genuinely fails on this multi-deployment core.
        assert!(
            VerifiedCore::open(&primary, std::slice::from_ref(&publisher), None).is_err(),
            "multi-deployment core must require explicit tensor-parallel selection"
        );

        let grant = Signed::sign(
            &zero.controller,
            &Grant {
                group: "multi".into(),
                name: "multi".into(),
                core: Core {
                    export: "multi-export".into(),
                    length: files[0].1,
                    files: files.iter().map(|(n, _)| n.clone()).collect(),
                    source: Some(Source {
                        public_key: zero.agent.key.public().to_hex(),
                        path: primary.display().to_string(),
                    }),
                    envelope_digest: envelope,
                    tensor_parallel: Some(2),
                    deployment_id: None,
                },
                members: vec![
                    Member {
                        rank: 0,
                        name: "zero".into(),
                        public_key: zero.agent.key.public().to_hex(),
                        address: zero.address.clone(),
                        gpus: vec![],
                    },
                    Member {
                        rank: 1,
                        name: "peer".into(),
                        public_key: peer.agent.key.public().to_hex(),
                        address: peer.address.clone(),
                        gpus: vec![],
                    },
                ],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec!["--tensor-parallel".into(), "2".into()],
                rank_zero: vec!["--port".into(), "8011".into()],
                roce_ring: false,
                transfer_fabric: None,
                single_host: false,
                roce_chain: false,
                roce_hairpin: false,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();

        // 1. Peer TRANSFER verifies TP2 rank 1 and publishes with the real non-zero envelope.
        let peer_dir = format!("multi-export-{}-rank1", files[0].1);
        let transfer_files: Vec<Value> = files
            .iter()
            .map(|(n, s)| json!({"name": n, "size": s, "ranges": [[0, s]]}))
            .collect();
        let reply: Value = serde_json::from_slice(
            &peer_session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": grant,
                        "publisher": publisher,
                        "source": {"public_key": zero.agent.key.public().to_hex(), "address": zero.address},
                        "directory": peer_dir,
                        "files": transfer_files,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply["verified"], true);
        let entry = peer
            .agent
            .resolve_orbit_entry_matching(&peer_dir, Some(envelope))
            .unwrap()
            .expect("peer entry published with real non-zero envelope digest");
        assert!(
            entry.directory().join(".flare-verified.json").is_file(),
            "publish_orbit_entry must write .flare-verified.json for multi-deployment cores"
        );

        // 2. Rank zero RUN forwards `--tensor-parallel 2` exactly once (not missing, not doubled).
        zero_session
            .request(
                frame::RUN,
                &json!({"grant": grant, "rank": 0, "binary": Value::Null, "publisher": publisher}),
            )
            .unwrap();
        let (lines, code) = collect(&mut zero_session);
        assert_eq!(code, 0, "{lines:?}");
        let args = lines.join(" ");
        let tp_count = args.matches("--tensor-parallel").count();
        assert_eq!(tp_count, 1, "expected exactly one --tensor-parallel: {args}");
        assert!(args.contains("--tensor-parallel 2"), "{args}");
        assert!(
            !args.contains("--deployment"),
            "omitted grant.core.deployment_id must not pass --deployment: {args}"
        );

        // 3. When grant.core.deployment_id is set, RUN forwards `--deployment <ID>` exactly once
        //    and strips any stale `--deployment` / `--deployment=` values from `grant.serving`.
        let pinned_grant = Signed::sign(
            &zero.controller,
            &Grant {
                group: "multi-pinned".into(),
                name: "multi-pinned".into(),
                core: Core {
                    export: "multi-export".into(),
                    length: files[0].1,
                    files: files.iter().map(|(n, _)| n.clone()).collect(),
                    source: Some(Source {
                        public_key: zero.agent.key.public().to_hex(),
                        path: primary.display().to_string(),
                    }),
                    envelope_digest: envelope,
                    tensor_parallel: Some(2),
                    deployment_id: Some("sm120-tp2".into()),
                },
                members: vec![
                    Member {
                        rank: 0,
                        name: "zero".into(),
                        public_key: zero.agent.key.public().to_hex(),
                        address: zero.address.clone(),
                        gpus: vec![],
                    },
                    Member {
                        rank: 1,
                        name: "peer".into(),
                        public_key: peer.agent.key.public().to_hex(),
                        address: peer.address.clone(),
                        gpus: vec![],
                    },
                ],
                rendezvous: "127.0.0.1:29801".into(),
                serving: vec![
                    "--tensor-parallel=1".into(),
                    "--deployment".into(),
                    "stale-dep".into(),
                    "--deployment=other-stale".into(),
                    "--max-concurrency".into(),
                    "8".into(),
                ],
                rank_zero: vec!["--port".into(), "8012".into()],
                roce_ring: false,
                transfer_fabric: None,
                single_host: false,
                roce_chain: false,
                roce_hairpin: false,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();
        let mut pinned_session = connect(&zero, &zero.controller);
        pinned_session
            .request(
                frame::RUN,
                &json!({"grant": pinned_grant, "rank": 0, "binary": Value::Null, "publisher": publisher}),
            )
            .unwrap();
        let (lines, code) = collect(&mut pinned_session);
        assert_eq!(code, 0, "{lines:?}");
        let pinned_args = lines.join(" ");
        assert_eq!(
            pinned_args.matches("--deployment").count(),
            1,
            "expected exactly one --deployment: {pinned_args}"
        );
        assert!(
            pinned_args.contains("--deployment sm120-tp2"),
            "{pinned_args}"
        );
        assert!(
            !pinned_args.contains("stale-dep") && !pinned_args.contains("other-stale"),
            "{pinned_args}"
        );
        assert_eq!(
            pinned_args.matches("--tensor-parallel").count(),
            1,
            "expected exactly one --tensor-parallel: {pinned_args}"
        );
        assert!(pinned_args.contains("--tensor-parallel 2"), "{pinned_args}");
        assert!(pinned_args.contains("--max-concurrency 8"), "{pinned_args}");
    }

    #[test]
    fn orbit_entry_id_and_verify_core_distinguish_dp_ep_from_tp() {
        assert_eq!(
            orbit_entry_id("gb202", 4, true, "202612091200"),
            "gb202-dp4ep4-202612091200"
        );
        assert_eq!(
            orbit_entry_id("gb202", 4, false, "202612091200"),
            "gb202-tp4-202612091200"
        );
        let temp = tempfile::tempdir().unwrap();
        let (dp_core, _, dp_pub, _) =
            crate::hub::tests::signed_dp_ep_payload_fixture(temp.path(), 4);
        let dp_meta = verify_core(&dp_core, None, None, None, None, &dp_pub)
            .unwrap()
            .expect("verified metadata");
        assert!(dp_meta.dp_ep);
        assert_eq!(dp_meta.hardware, "gb202");
        assert_eq!(dp_meta.tensor_parallel, 4);

        let (tp_core, _, tp_pub, _) = crate::hub::tests::signed_payload_fixture(temp.path());
        let tp_meta = verify_core(&tp_core, None, None, None, None, &tp_pub)
            .unwrap()
            .expect("verified metadata");
        assert!(!tp_meta.dp_ep);
    }

    #[test]
    fn sleep_capability_is_negotiated_within_protocol_seven() {
        let harness = harness(97);
        let hello = harness.agent.hello().unwrap();
        assert!(hello.sleep);
        hello.require_sleep().unwrap();
        let mut value = serde_json::to_value(&hello).unwrap();
        value.as_object_mut().unwrap().remove("sleep");
        let legacy: Hello = serde_json::from_value(value).unwrap();
        assert!(!legacy.sleep);
        let err = legacy.require_sleep().unwrap_err().to_string();
        assert!(err.contains("sleep/wake"), "{err}");
    }

    #[test]
    fn agent_forwards_sleep_and_wake_to_rank_zero_with_bearer_key() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::<(String, String, String)>::new()));
        let recorded_thread = recorded.clone();
        let server = thread::spawn(move || {
            for response_body in [
                (
                    "200 OK",
                    r#"{"is_sleeping":true,"level":2,"reclaimed_bytes":1073741824,"host_backup_bytes":0,"elapsed_ms":12}"#,
                ),
                (
                    "200 OK",
                    r#"{"is_sleeping":false,"level":null,"restored_bytes":1073741824,"elapsed_ms":8}"#,
                ),
                (
                    "409 Conflict",
                    r#"{"error":{"message":"in-flight requests did not drain"}}"#,
                ),
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                reader.read_line(&mut request_line).unwrap();
                let mut auth = String::new();
                let mut content_len = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(val) = lower.strip_prefix("content-length:") {
                        content_len = val.trim().parse().unwrap_or(0);
                    }
                    if lower.starts_with("authorization:") {
                        auth = line.split_once(':').unwrap().1.trim().to_owned();
                    }
                }
                let mut body = vec![0u8; content_len];
                if content_len > 0 {
                    reader.read_exact(&mut body).unwrap();
                }
                recorded_thread.lock().unwrap().push((
                    request_line.trim().to_owned(),
                    auth,
                    String::from_utf8_lossy(&body).into_owned(),
                ));
                let reply = format!(
                    "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    response_body.0,
                    response_body.1.len(),
                    response_body.1
                );
                use std::io::Write;
                stream.write_all(reply.as_bytes()).unwrap();
            }
        });

        let harness = harness(98);
        let key_file = harness.temp.path().join("api.key");
        fs::write(&key_file, "orbit-secret-token\n").unwrap();
        let group = Arc::new(Group {
            id: "grp-sleep".into(),
            name: "sleep-test".into(),
            rank: 0,
            core: "model.safetensors".into(),
            gpus: Vec::new(),
            pid: 0,
            reap: Mutex::new(()),
            exited: AtomicBool::new(false),
            metrics_url: None,
            api_url: Some(format!("http://{addr}")),
            api_key_file: Some(key_file),
            config_file: None,
            started: Instant::now(),
            log: Mutex::new(Log {
                lines: VecDeque::new(),
                bytes: 0,
                exit: None,
                subscribers: Vec::new(),
                pins: None,
                core_lease: None,
                staging_lease: None,
            }),
            metrics: Mutex::new(None),
        });
        harness.agent.groups.lock().unwrap().push(group);

        let mut session = pair_accept_first(&harness);
        let slept: Value = serde_json::from_slice(
            &session
                .request(
                    frame::SLEEP,
                    &json!({"group": "grp-sleep", "level": 2, "timeout_seconds": 45}),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(slept["is_sleeping"], true);
        assert_eq!(slept["level"], 2);

        let woken: Value = serde_json::from_slice(
            &session
                .request(frame::WAKE, &json!({"group": "grp-sleep"}))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(woken["is_sleeping"], false);
        assert_eq!(woken["restored_bytes"], 1073741824);

        let err = session
            .request(frame::SLEEP, &json!({"group": "grp-sleep", "level": 1}))
            .unwrap_err()
            .to_string();
        assert!(err.contains("409") && err.contains("did not drain"), "{err}");

        server.join().unwrap();
        let seen = recorded.lock().unwrap();
        assert_eq!(seen.len(), 3);
        assert!(seen[0].0.starts_with("POST /v1/sleep "), "{:?}", seen[0]);
        assert_eq!(seen[0].1, "Bearer orbit-secret-token");
        let body0: Value = serde_json::from_str(&seen[0].2).unwrap();
        assert_eq!(body0["level"], 2);
        assert_eq!(body0["timeout_seconds"], 45);
        assert!(seen[1].0.starts_with("POST /v1/wake_up "), "{:?}", seen[1]);
        assert_eq!(seen[1].1, "Bearer orbit-secret-token");
    }
}
