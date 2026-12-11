//! Engine supervisor: launches and stops inference-server child processes.
//!
//! Requests don't spawn processes directly. A handler records the node's phase
//! and sends a [`SupervisorMsg`] over a channel; the supervisor thread owns the
//! child-process registry, builds the command for the chosen engine
//! ([`command`]), spawns it, polls `/health`, and writes the resulting phase
//! back into [`crate::state::AppState`]. Probing helpers (benchmarks, orphan
//! detection) live in [`telemetry`].

pub mod command;
pub mod telemetry;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::process::Child;
use std::sync::{OnceLock, mpsc};
use std::time::Duration;

use crate::state::{AppState, NodeView};

use command::{health_ok, spawn};

/// Inference engine a node runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineKind {
    /// llama.cpp `llama-server`.
    LlamaCpp,
    /// flambeau (HIP/CUDA only).
    Flambeau,
    /// vLLM (`vllm serve`).
    Vllm,
}

impl EngineKind {
    /// Display name.
    pub const fn label(self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama.cpp",
            Self::Flambeau => "flambeau",
            Self::Vllm => "vLLM",
        }
    }
}

/// Hardware an engine runs on; picks the compute backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Material {
    /// NVIDIA GPUs.
    Nvidia,
    /// AMD GPUs.
    Amd,
    /// Host CPU.
    Cpu,
}

impl Material {
    /// Display name.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Nvidia => "nvidia",
            Self::Amd => "amd",
            Self::Cpu => "cpu",
        }
    }
}

/// One dynamic flag row; an empty `value` is a bare toggle.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EngineFlag {
    pub flag: String,
    #[serde(default)]
    pub value: String,
}

/// Everything the supervisor needs to launch one engine process.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LaunchSpec {
    pub id: u64,
    pub engine: EngineKind,
    pub material: Material,
    #[serde(default)]
    pub devices: Vec<u32>,
    pub model: String,
    #[serde(default)]
    pub ctx: Option<u32>,
    pub port: u16,
    #[serde(default)]
    pub flags: Vec<EngineFlag>,
}

/// An engine process running outside this supervisor.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct OrphanProc {
    pub pid: u32,
    pub label: String,
}

/// Messages to the supervisor thread.
pub enum SupervisorMsg {
    Launch(LaunchSpec),
    Stop(u64),
    /// Kill an arbitrary engine process by PID (orphan cleanup).
    KillPid(u32),
}

/// A supervised child process and its readiness state.
struct ChildEntry {
    child: Child,
    port: u16,
    ready: bool,
}

/// How often the supervisor reconciles readiness + liveness when idle.
const RECONCILE_INTERVAL: Duration = Duration::from_secs(2);

static TX: OnceLock<mpsc::Sender<SupervisorMsg>> = OnceLock::new();

/// Start the supervisor thread and register the global sender. Call once at boot.
pub fn start(state: AppState) {
    let (tx, rx) = mpsc::channel();
    let _ = TX.set(tx);
    std::thread::spawn(move || run(&rx, &state));
}

/// Request an engine launch.
pub fn request_launch(spec: LaunchSpec) {
    if let Some(tx) = TX.get() {
        let _ = tx.send(SupervisorMsg::Launch(spec));
    }
}

/// Request stopping a supervised node.
pub fn request_stop(id: u64) {
    if let Some(tx) = TX.get() {
        let _ = tx.send(SupervisorMsg::Stop(id));
    }
}

/// Request killing an orphan engine process by PID.
pub fn request_kill(pid: u32) {
    if let Some(tx) = TX.get() {
        let _ = tx.send(SupervisorMsg::KillPid(pid));
    }
}

/// Supervisor loop: owns the child registry, handles launch/stop, and on each
/// idle tick reconciles readiness (`Starting` → `Running` once `/health` is 200)
/// and liveness (a child that exited unexpectedly → `Error`).
fn run(rx: &mpsc::Receiver<SupervisorMsg>, state: &AppState) {
    let mut children: HashMap<u64, ChildEntry> = HashMap::new();
    let mut prev_orphans: Vec<OrphanProc> = Vec::new();
    loop {
        match rx.recv_timeout(RECONCILE_INTERVAL) {
            Ok(SupervisorMsg::Launch(spec)) => {
                let id = spec.id;
                // Replace any existing child for this id (restart).
                kill_entry(children.remove(&id));
                let (engine, material, port) = (spec.engine, spec.material, spec.port);
                state.set_phase(id, NodeView::starting(engine, material, port));
                match spawn(&spec) {
                    Ok(child) => {
                        children.insert(
                            id,
                            ChildEntry {
                                child,
                                port,
                                ready: false,
                            },
                        );
                    }
                    Err(e) => state.set_error(id, e),
                }
            }
            Ok(SupervisorMsg::Stop(id)) => {
                kill_entry(children.remove(&id));
                state.set_stopped(id);
            }
            Ok(SupervisorMsg::KillPid(pid)) => {
                telemetry::kill_pid(pid);
                // Drop any owned child with this pid so it's not double-tracked.
                children.retain(|_, e| e.child.id() != pid);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                reconcile(&mut children, state);
                scan_orphans(&children, &mut prev_orphans, state);
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    // Channel closed (process shutting down): kill everything we own. (The OS
    // PR_SET_PDEATHSIG backstop also covers SIGKILL/crash of the monitor.)
    for (_, entry) in children.drain() {
        kill_entry(Some(entry));
    }
}

/// Reconcile readiness and liveness for all supervised children.
fn reconcile(children: &mut HashMap<u64, ChildEntry>, state: &AppState) {
    let mut dead = Vec::new();
    for (&id, entry) in children.iter_mut() {
        match entry.child.try_wait() {
            // Exited on its own — a user Stop removes the entry first, so this is
            // always an unexpected crash/exit. Surface the tail of the child's
            // log so the cause (bad flag, OOM, missing model…) is visible.
            Ok(Some(status)) => {
                let mut msg = format!("process exited ({status})");
                let tail = log_tail(id, 2048);
                if !tail.is_empty() {
                    msg.push_str("\n\n");
                    msg.push_str(&tail);
                }
                state.set_error(id, msg);
                dead.push(id);
            }
            // Still alive: flip to Running once /health is 200.
            Ok(None) => {
                if !entry.ready && health_ok(entry.port) {
                    entry.ready = true;
                    state.set_running(id);
                }
            }
            Err(_) => {}
        }
    }
    for id in dead {
        children.remove(&id);
    }
}

/// Publish engine processes this supervisor does not own (only when the set
/// changes, to avoid pointless lock churn).
fn scan_orphans(children: &HashMap<u64, ChildEntry>, prev: &mut Vec<OrphanProc>, state: &AppState) {
    let owned: HashSet<u32> = children.values().map(|e| e.child.id()).collect();
    let mut orphans: Vec<OrphanProc> = telemetry::scan_orphans(&owned)
        .into_iter()
        .map(|(pid, label)| OrphanProc { pid, label })
        .collect();
    orphans.sort_by_key(|o| o.pid);
    if orphans != *prev {
        prev.clone_from(&orphans);
        *state.orphans.lock().unwrap() = orphans;
    }
}

/// Kill and reap a child entry, if present.
fn kill_entry(entry: Option<ChildEntry>) {
    if let Some(mut entry) = entry {
        let _ = entry.child.kill();
        let _ = entry.child.wait();
    }
}

/// Path to a node's child log file (`NODE_LOG_DIR`, default the system temp dir).
pub fn node_log_path(id: u64) -> String {
    let dir = std::env::var("NODE_LOG_DIR")
        .unwrap_or_else(|_| std::env::temp_dir().to_string_lossy().into_owned());
    format!("{}/llm-node-{id}.log", dir.trim_end_matches('/'))
}

/// Read the tail of a node's child log (its stdout+stderr). `max` bounds the
/// number of trailing bytes. Returns an empty string if the log is unreadable.
pub fn log_tail(id: u64, max: usize) -> String {
    let path = node_log_path(id);
    let Ok(bytes) = std::fs::read(&path) else {
        return String::new();
    };
    let start = bytes.len().saturating_sub(max);
    String::from_utf8_lossy(&bytes[start..]).trim().to_string()
}

/// Snapshot of every supervised node, for the API.
pub fn nodes(state: &AppState) -> BTreeMap<u64, NodeView> {
    state.nodes.lock().unwrap().clone()
}
