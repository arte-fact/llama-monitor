use std::path::PathBuf;
use std::sync::Arc;
use warp::Filter;

use crate::config::AppConfig;
use crate::engine::{self, EngineKind, LaunchSpec};
use crate::gpu::env::{self as gpu_env, GPU_ARCHITECTURES, GpuEnv};
use crate::llama::server::{self, ServerConfig};
use crate::models::{self, meta, vram};
use crate::presets::{self, ModelPreset};
use crate::state::{self as app_state, AppState, UiSettings};

pub fn api_routes(
    state: AppState,
    app_config: Arc<AppConfig>,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    let start = api_start(state.clone(), app_config);
    let stop = api_stop(state.clone());
    let get_presets = api_get_presets(state.clone());
    let create_preset = api_create_preset(state.clone());
    let update_preset = api_update_preset(state.clone());
    let delete_preset = api_delete_preset(state.clone());
    let reset_presets = api_reset_presets(state.clone());
    let get_models = api_get_models(state.clone());
    let refresh_models = api_refresh_models(state.clone());
    let get_gpu_env = api_get_gpu_env(state.clone());
    let put_gpu_env = api_put_gpu_env(state.clone());
    let get_settings = api_get_settings(state.clone());
    let put_settings = api_put_settings(state.clone());
    let browse = api_browse();
    let chat = api_chat(state.clone());
    let engine_start = api_engine_start();
    let engine_stop = api_engine_stop();
    let engine_nodes = api_engine_nodes(state.clone());
    let engine_log = api_engine_log();
    let engine_bench = api_engine_bench();
    let engine_orphans = api_engine_orphans(state.clone());
    let engine_reap = api_engine_reap(state);
    let model_info = api_model_info();

    start
        .or(stop)
        .or(create_preset)
        .or(update_preset)
        .or(delete_preset)
        .or(reset_presets)
        .or(get_presets)
        .or(get_models)
        .or(refresh_models)
        .or(put_gpu_env)
        .or(get_gpu_env)
        .or(put_settings)
        .or(get_settings)
        .or(browse)
        .or(chat)
        .or(engine_start)
        .or(engine_stop)
        .or(engine_nodes)
        .or(engine_log)
        .or(engine_bench)
        .or(engine_orphans)
        .or(engine_reap)
        .or(model_info)
}

fn api_start(
    state: AppState,
    app_config: Arc<AppConfig>,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "start")
        .and(warp::post())
        .and(warp::body::json())
        .and_then(move |config: ServerConfig| {
            let state = state.clone();
            let app_config = app_config.clone();
            async move {
                // Build effective config: UI settings override CLI defaults
                let ui = state.ui_settings.lock().unwrap().clone();
                let mut eff_config = (*app_config).clone();
                if !ui.llama_server_path.is_empty() {
                    eff_config.llama_server_path = PathBuf::from(&ui.llama_server_path);
                }
                if !ui.llama_server_cwd.is_empty() {
                    eff_config.llama_server_cwd = PathBuf::from(&ui.llama_server_cwd);
                }
                match server::start_server(&state, config, &eff_config).await {
                    Ok(()) => Ok::<_, warp::Rejection>(warp::reply::json(
                        &serde_json::json!({"ok": true}),
                    )),
                    Err(e) => Ok(warp::reply::json(
                        &serde_json::json!({"ok": false, "error": e.to_string()}),
                    )),
                }
            }
        })
}

fn api_stop(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "stop")
        .and(warp::post())
        .and_then(move || {
            let state = state.clone();
            async move {
                match server::stop_server(&state).await {
                    Ok(()) => Ok::<_, warp::Rejection>(warp::reply::json(
                        &serde_json::json!({"ok": true}),
                    )),
                    Err(e) => Ok(warp::reply::json(
                        &serde_json::json!({"ok": false, "error": e.to_string()}),
                    )),
                }
            }
        })
}

fn api_get_presets(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "presets")
        .and(warp::get())
        .map(move || {
            let presets = state.presets.lock().unwrap().clone();
            warp::reply::json(&presets)
        })
}

fn api_create_preset(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "presets")
        .and(warp::post())
        .and(warp::body::json())
        .map(move |preset: ModelPreset| {
            let mut presets = state.presets.lock().unwrap();
            presets.push(preset.clone());
            let _ = presets::save_presets(&state.presets_path, &presets);
            warp::reply::json(&serde_json::json!({"ok": true, "preset": preset}))
        })
}

fn api_update_preset(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "presets" / String)
        .and(warp::put())
        .and(warp::body::json())
        .map(move |id: String, updated: ModelPreset| {
            let mut presets = state.presets.lock().unwrap();
            if let Some(existing) = presets.iter_mut().find(|p| p.id == id) {
                *existing = updated.clone();
                let _ = presets::save_presets(&state.presets_path, &presets);
                warp::reply::json(&serde_json::json!({"ok": true, "preset": updated}))
            } else {
                warp::reply::json(&serde_json::json!({"ok": false, "error": "preset not found"}))
            }
        })
}

fn api_delete_preset(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "presets" / String)
        .and(warp::delete())
        .map(move |id: String| {
            let mut presets = state.presets.lock().unwrap();
            let before = presets.len();
            presets.retain(|p| p.id != id);
            if presets.len() < before {
                let _ = presets::save_presets(&state.presets_path, &presets);
                warp::reply::json(&serde_json::json!({"ok": true}))
            } else {
                warp::reply::json(&serde_json::json!({"ok": false, "error": "preset not found"}))
            }
        })
}

fn api_reset_presets(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "presets" / "reset")
        .and(warp::post())
        .map(move || {
            let defaults = presets::default_presets();
            let mut presets = state.presets.lock().unwrap();
            *presets = defaults;
            let _ = presets::save_presets(&state.presets_path, &presets);
            warp::reply::json(&serde_json::json!({"ok": true}))
        })
}

fn api_get_models(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "models").and(warp::get()).map(move || {
        let models = state.discovered_models.lock().unwrap().clone();
        warp::reply::json(&models)
    })
}

fn api_refresh_models(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "models" / "refresh")
        .and(warp::post())
        .map(move || {
            if let Some(ref dir) = state.models_dir {
                match models::scan_models_dir(dir) {
                    Ok(discovered) => {
                        let count = discovered.len();
                        *state.discovered_models.lock().unwrap() = discovered;
                        warp::reply::json(&serde_json::json!({"ok": true, "count": count}))
                    }
                    Err(e) => {
                        warp::reply::json(&serde_json::json!({"ok": false, "error": e.to_string()}))
                    }
                }
            } else {
                warp::reply::json(
                    &serde_json::json!({"ok": false, "error": "no models directory configured (use --models-dir)"}),
                )
            }
        })
}

fn api_get_gpu_env(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "gpu-env")
        .and(warp::get())
        .map(move || {
            let env = state.gpu_env.lock().unwrap().clone();
            let detected = gpu_env::detect_gpus();
            warp::reply::json(&serde_json::json!({
                "env": env,
                "architectures": GPU_ARCHITECTURES,
                "detected": detected,
            }))
        })
}

fn api_put_gpu_env(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "gpu-env")
        .and(warp::put())
        .and(warp::body::json())
        .map(move |updated: GpuEnv| {
            let mut env = state.gpu_env.lock().unwrap();
            *env = updated;
            let _ = gpu_env::save_gpu_env(&state.gpu_env_path, &env);
            warp::reply::json(&serde_json::json!({"ok": true}))
        })
}

fn api_get_settings(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "settings")
        .and(warp::get())
        .map(move || {
            let settings = state.ui_settings.lock().unwrap().clone();
            warp::reply::json(&settings)
        })
}

fn api_put_settings(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "settings")
        .and(warp::put())
        .and(warp::body::json())
        .map(move |updated: UiSettings| {
            // Check if models_dir changed to rescan
            let old_dir = state.ui_settings.lock().unwrap().models_dir.clone();
            let new_dir = updated.models_dir.clone();

            let mut settings = state.ui_settings.lock().unwrap();
            *settings = updated;
            let _ = app_state::save_ui_settings(&state.ui_settings_path, &settings);
            drop(settings);

            // Rescan models if models_dir changed
            if new_dir != old_dir
                && !new_dir.is_empty()
                && let Ok(discovered) = crate::models::scan_models_dir(&PathBuf::from(&new_dir))
            {
                *state.discovered_models.lock().unwrap() = discovered;
            }

            warp::reply::json(&serde_json::json!({"ok": true}))
        })
}

fn api_browse() -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "browse")
        .and(warp::get())
        .and(warp::query::<std::collections::HashMap<String, String>>())
        .map(|query: std::collections::HashMap<String, String>| {
            let requested = query.get("path").cloned().unwrap_or_default();
            let filter = query.get("filter").cloned().unwrap_or_default();

            let dir = if requested.is_empty() {
                dirs::home_dir().unwrap_or_else(|| PathBuf::from("/"))
            } else {
                PathBuf::from(&requested)
            };

            let dir = match dir.canonicalize() {
                Ok(p) => p,
                Err(_) => {
                    return warp::reply::json(&serde_json::json!({
                        "path": requested,
                        "error": "Path not found"
                    }));
                }
            };

            if !dir.is_dir() {
                return warp::reply::json(&serde_json::json!({
                    "path": dir.display().to_string(),
                    "error": "Not a directory"
                }));
            }

            let parent = dir
                .parent()
                .map(|p| p.display().to_string())
                .unwrap_or_default();

            let mut entries: Vec<serde_json::Value> = Vec::new();
            if let Ok(read_dir) = std::fs::read_dir(&dir) {
                for entry in read_dir.flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    // Skip hidden files
                    if name.starts_with('.') {
                        continue;
                    }
                    let meta = entry.metadata().ok();
                    let is_dir = meta.as_ref().is_some_and(|m| m.is_dir());

                    // Apply filter
                    if !is_dir && !filter.is_empty() {
                        let pass = match filter.as_str() {
                            "gguf" => name.ends_with(".gguf"),
                            "executable" => {
                                #[cfg(unix)]
                                {
                                    use std::os::unix::fs::PermissionsExt;
                                    meta.as_ref()
                                        .is_some_and(|m| m.permissions().mode() & 0o111 != 0)
                                }
                                #[cfg(not(unix))]
                                {
                                    true
                                }
                            }
                            _ => true,
                        };
                        if !pass {
                            continue;
                        }
                    }

                    let size = if is_dir {
                        0
                    } else {
                        meta.as_ref().map(|m| m.len()).unwrap_or(0)
                    };
                    let size_display = if is_dir {
                        String::new()
                    } else if size >= 1_000_000_000 {
                        format!("{:.1} GB", size as f64 / 1_000_000_000.0)
                    } else if size >= 1_000_000 {
                        format!("{:.0} MB", size as f64 / 1_000_000.0)
                    } else {
                        format!("{:.0} KB", size as f64 / 1_000.0)
                    };

                    entries.push(serde_json::json!({
                        "name": name,
                        "is_dir": is_dir,
                        "size": size,
                        "size_display": size_display,
                        "path": entry.path().display().to_string(),
                    }));
                }
            }

            // Sort: directories first, then alphabetical
            entries.sort_by(|a, b| {
                let a_dir = a["is_dir"].as_bool().unwrap_or(false);
                let b_dir = b["is_dir"].as_bool().unwrap_or(false);
                b_dir.cmp(&a_dir).then_with(|| {
                    a["name"]
                        .as_str()
                        .unwrap_or("")
                        .to_lowercase()
                        .cmp(&b["name"].as_str().unwrap_or("").to_lowercase())
                })
            });

            warp::reply::json(&serde_json::json!({
                "path": dir.display().to_string(),
                "parent": parent,
                "entries": entries,
            }))
        })
}

fn api_chat(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "chat")
        .and(warp::post())
        .and(warp::query::<std::collections::HashMap<String, String>>())
        .and(warp::body::bytes())
        .and_then(
            move |query: std::collections::HashMap<String, String>, body: bytes::Bytes| {
                let state = state.clone();
                async move {
                    // Use port from query param if provided, else from server config, else 8080
                    let port = query
                        .get("port")
                        .and_then(|p| p.parse::<u16>().ok())
                        .unwrap_or_else(|| {
                            state
                                .server_config
                                .lock()
                                .unwrap()
                                .as_ref()
                                .map(|c| c.port)
                                .unwrap_or(8080)
                        });
                    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");

                    let client = reqwest::Client::new();
                    match client
                        .post(&url)
                        .header("Content-Type", "application/json")
                        .body(body.to_vec())
                        .send()
                        .await
                    {
                        Ok(resp) => {
                            let status = resp.status().as_u16();
                            let ct = resp
                                .headers()
                                .get("content-type")
                                .and_then(|v| v.to_str().ok())
                                .unwrap_or("application/json")
                                .to_string();
                            let stream = resp.bytes_stream();
                            let body = warp::hyper::Body::wrap_stream(stream);
                            Ok::<_, warp::Rejection>(
                                warp::http::Response::builder()
                                    .status(status)
                                    .header("content-type", ct)
                                    .body(body)
                                    .unwrap(),
                            )
                        }
                        Err(e) => {
                            let err = format!(
                                r#"{{"error":{{"message":"{}","type":"proxy_error"}}}}"#,
                                e.to_string().replace('"', "'")
                            );
                            Ok(warp::http::Response::builder()
                                .status(502)
                                .header("content-type", "application/json")
                                .body(warp::hyper::Body::from(err))
                                .unwrap())
                        }
                    }
                }
            },
        )
}

/// Request an engine launch: `POST /api/engine/start` with a [`LaunchSpec`].
fn api_engine_start() -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone
{
    warp::path!("api" / "engine" / "start")
        .and(warp::post())
        .and(warp::body::json())
        .map(|spec: LaunchSpec| {
            let id = spec.id;
            engine::request_launch(spec);
            warp::reply::json(&serde_json::json!({"ok": true, "id": id}))
        })
}

#[derive(serde::Deserialize)]
struct NodeId {
    id: u64,
}

/// Stop a supervised engine: `POST /api/engine/stop` with `{"id": n}`.
fn api_engine_stop() -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone
{
    warp::path!("api" / "engine" / "stop")
        .and(warp::post())
        .and(warp::body::json())
        .map(|body: NodeId| {
            engine::request_stop(body.id);
            warp::reply::json(&serde_json::json!({"ok": true, "id": body.id}))
        })
}

/// Every supervised node, by id: `GET /api/engine/nodes`.
fn api_engine_nodes(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "engine" / "nodes")
        .and(warp::get())
        .map(move || warp::reply::json(&engine::nodes(&state)))
}

/// Tail of a node's child log: `GET /api/engine/log?id=0&max=4096`.
fn api_engine_log() -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "engine" / "log")
        .and(warp::get())
        .and(warp::query::<std::collections::HashMap<String, String>>())
        .map(|query: std::collections::HashMap<String, String>| {
            let id = query
                .get("id")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let max = query
                .get("max")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(4096);
            warp::reply::json(&serde_json::json!({"id": id, "log": engine::log_tail(id, max)}))
        })
}

#[derive(serde::Deserialize)]
struct BenchRequest {
    port: u16,
}

/// Run the pp/tg benchmark suite against a running server: `POST /api/engine/bench`.
///
/// The ported monitor wrote rows into its reactive node state as they landed; an
/// HTTP caller has nothing to render, so the suite runs off the async workers and
/// the rows come back in the response.
fn api_engine_bench() -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone
{
    warp::path!("api" / "engine" / "bench")
        .and(warp::post())
        .and(warp::body::json())
        .and_then(|body: BenchRequest| async move {
            let rows =
                tokio::task::spawn_blocking(move || engine::telemetry::bench_suite(body.port))
                    .await
                    .map_err(|_| warp::reject::reject())?;
            Ok::<_, warp::Rejection>(warp::reply::json(
                &serde_json::json!({"ok": true, "rows": rows}),
            ))
        })
}

/// Engine processes this monitor does not own: `GET /api/engine/orphans`.
fn api_engine_orphans(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "engine" / "orphans")
        .and(warp::get())
        .map(move || {
            let orphans = state.orphans.lock().unwrap().clone();
            warp::reply::json(&orphans)
        })
}

#[derive(serde::Deserialize)]
struct OrphanPid {
    pid: u32,
}

/// Kill an orphan engine process: `POST /api/engine/orphans/reap` with `{"pid": n}`.
fn api_engine_reap(
    state: AppState,
) -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "engine" / "orphans" / "reap")
        .and(warp::post())
        .and(warp::body::json())
        .map(move |body: OrphanPid| {
            engine::request_kill(body.pid);
            state.orphans.lock().unwrap().retain(|o| o.pid != body.pid);
            warp::reply::json(&serde_json::json!({"ok": true, "pid": body.pid}))
        })
}

/// Model metadata + VRAM estimate + largest fitting context for one model:
/// `GET /api/model-info?path=…&ctx=8192&engine=llamacpp&cache=q8_0&budget=24000`.
///
/// This is where the ported `modelmeta` and `vram` modules are reachable from the
/// app: the web UI can ask what a model needs before a preset is started.
fn api_model_info() -> impl Filter<Extract = (impl warp::Reply,), Error = warp::Rejection> + Clone {
    warp::path!("api" / "model-info")
        .and(warp::get())
        .and(warp::query::<std::collections::HashMap<String, String>>())
        .map(|query: std::collections::HashMap<String, String>| {
            let path = query.get("path").cloned().unwrap_or_default();
            let number = |key: &str| -> Option<f64> { query.get(key)?.parse().ok() };
            let engine = match query.get("engine").map(String::as_str) {
                Some("flambeau") => EngineKind::Flambeau,
                Some("vllm") => EngineKind::Vllm,
                _ => EngineKind::LlamaCpp,
            };
            let params = vram::EngineParams {
                engine,
                cache_elt_bytes: vram::cache_elt_bytes(
                    query.get("cache").map_or("f16", String::as_str),
                ),
                capacity_mb: number("capacity").unwrap_or(0.0),
                gpu_util: number("util").unwrap_or(0.9),
                extra_mb: number("extra").unwrap_or(0.0),
            };
            let budget_mb = number("budget").unwrap_or(params.capacity_mb);
            let ctx = query
                .get("ctx")
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(0);

            match meta::read(&path, path.ends_with(".gguf")) {
                Some(found) => {
                    let usage = vram::estimate(&found, ctx, params);
                    warp::reply::json(&serde_json::json!({
                        "ok": true,
                        "meta": found,
                        "usage": usage,
                        "total_mb": usage.total_mb(),
                        "fit_ctx": vram::fit_ctx(&found, budget_mb, params),
                    }))
                }
                None => warp::reply::json(&serde_json::json!({
                    "ok": false,
                    "error": "no metadata for this path (expected a GGUF file or a HuggingFace directory)",
                })),
            }
        })
}
