use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::engine::{EngineKind, Material, OrphanProc};
use crate::gpu::GpuMetrics;
use crate::gpu::env::GpuEnv;
use crate::llama::metrics::LlamaMetrics;
use crate::llama::server::ServerConfig;
use crate::models::DiscoveredModel;
use crate::presets::ModelPreset;

const MAX_LOG_LINES: usize = 500;

/// Persisted UI control-bar settings (survives page reload).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct UiSettings {
    #[serde(default)]
    pub preset_id: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default)]
    pub llama_server_path: String,
    #[serde(default)]
    pub llama_server_cwd: String,
    #[serde(default)]
    pub models_dir: String,
}

fn default_port() -> u16 {
    8080
}

impl Default for UiSettings {
    fn default() -> Self {
        Self {
            preset_id: String::new(),
            port: 8080,
            llama_server_path: String::new(),
            llama_server_cwd: String::new(),
            models_dir: String::new(),
        }
    }
}

pub fn load_ui_settings(path: &Path) -> UiSettings {
    if path.exists()
        && let Ok(contents) = std::fs::read_to_string(path)
        && let Ok(s) = serde_json::from_str::<UiSettings>(&contents)
    {
        return s;
    }
    UiSettings::default()
}

pub fn save_ui_settings(path: &Path, settings: &UiSettings) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let json = serde_json::to_string_pretty(settings)?;
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Where a supervised engine process stands.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case", tag = "phase", content = "detail")]
pub enum NodePhase {
    /// Spawned, `/health` not answering 200 yet.
    Starting,
    /// `/health` answered 200.
    Running,
    /// Stopped on request.
    Stopped,
    /// Exited on its own, or could not start; the detail carries the log tail.
    Error(String),
}

/// What the API reports for one supervised node.
#[derive(Debug, Clone, serde::Serialize)]
pub struct NodeView {
    pub phase: NodePhase,
    pub port: u16,
    pub engine: &'static str,
    pub material: &'static str,
}

impl NodeView {
    /// A node whose child has just been spawned.
    pub fn starting(engine: EngineKind, material: Material, port: u16) -> Self {
        Self {
            phase: NodePhase::Starting,
            port,
            engine: engine.label(),
            material: material.label(),
        }
    }

    /// A node stopped on request.
    pub fn stopped() -> Self {
        Self {
            phase: NodePhase::Stopped,
            port: 0,
            engine: "",
            material: "",
        }
    }
}

#[derive(Clone)]
pub struct AppState {
    pub gpu_metrics: Arc<Mutex<BTreeMap<String, GpuMetrics>>>,
    pub nodes: Arc<Mutex<BTreeMap<u64, NodeView>>>,
    pub orphans: Arc<Mutex<Vec<OrphanProc>>>,
    pub llama_metrics: Arc<Mutex<LlamaMetrics>>,
    pub server_logs: Arc<Mutex<VecDeque<String>>>,
    pub server_child: Arc<tokio::sync::Mutex<Option<tokio::process::Child>>>,
    pub server_running: Arc<Mutex<bool>>,
    pub server_config: Arc<Mutex<Option<ServerConfig>>>,
    pub llama_poll_notify: Arc<tokio::sync::Notify>,
    pub presets: Arc<Mutex<Vec<ModelPreset>>>,
    pub presets_path: PathBuf,
    pub discovered_models: Arc<Mutex<Vec<DiscoveredModel>>>,
    pub models_dir: Option<PathBuf>,
    pub gpu_env: Arc<Mutex<GpuEnv>>,
    pub gpu_env_path: PathBuf,
    pub ui_settings: Arc<Mutex<UiSettings>>,
    pub ui_settings_path: PathBuf,
}

impl AppState {
    pub fn new(
        presets: Vec<ModelPreset>,
        presets_path: PathBuf,
        models_dir: Option<PathBuf>,
        gpu_env: GpuEnv,
        gpu_env_path: PathBuf,
        ui_settings: UiSettings,
        ui_settings_path: PathBuf,
    ) -> Self {
        let discovered = models_dir
            .as_ref()
            .and_then(|dir| crate::models::scan_models_dir(dir).ok())
            .unwrap_or_default();

        Self {
            gpu_metrics: Arc::new(Mutex::new(BTreeMap::new())),
            nodes: Arc::new(Mutex::new(BTreeMap::new())),
            orphans: Arc::new(Mutex::new(Vec::new())),
            llama_metrics: Arc::new(Mutex::new(LlamaMetrics::default())),
            server_logs: Arc::new(Mutex::new(VecDeque::new())),
            server_child: Arc::new(tokio::sync::Mutex::new(None)),
            server_running: Arc::new(Mutex::new(false)),
            server_config: Arc::new(Mutex::new(None)),
            llama_poll_notify: Arc::new(tokio::sync::Notify::new()),
            presets: Arc::new(Mutex::new(presets)),
            presets_path,
            discovered_models: Arc::new(Mutex::new(discovered)),
            models_dir,
            gpu_env: Arc::new(Mutex::new(gpu_env)),
            gpu_env_path,
            ui_settings: Arc::new(Mutex::new(ui_settings)),
            ui_settings_path,
        }
    }

    /// Record a node's phase, creating its entry if needed.
    pub fn set_phase(&self, id: u64, view: NodeView) {
        self.nodes.lock().unwrap().insert(id, view);
    }

    /// Mark a node as stopped, keeping its identity.
    pub fn set_stopped(&self, id: u64) {
        let mut nodes = self.nodes.lock().unwrap();
        match nodes.get_mut(&id) {
            Some(node) => node.phase = NodePhase::Stopped,
            None => {
                nodes.insert(id, NodeView::stopped());
            }
        }
    }

    /// Mark a started node as ready.
    pub fn set_running(&self, id: u64) {
        let mut nodes = self.nodes.lock().unwrap();
        if let Some(node) = nodes.get_mut(&id) {
            node.phase = NodePhase::Running;
        }
    }

    /// Mark a node as failed, keeping its identity for the API.
    pub fn set_error(&self, id: u64, detail: String) {
        let mut nodes = self.nodes.lock().unwrap();
        match nodes.get_mut(&id) {
            Some(node) => node.phase = NodePhase::Error(detail),
            None => {
                let mut view = NodeView::stopped();
                view.phase = NodePhase::Error(detail);
                nodes.insert(id, view);
            }
        }
    }

    pub fn push_log(&self, line: String) {
        let mut logs = self.server_logs.lock().unwrap();
        if logs.len() >= MAX_LOG_LINES {
            logs.pop_front();
        }
        logs.push_back(line);
    }
}
