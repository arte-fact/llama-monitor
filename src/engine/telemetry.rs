//! Off-thread process probing and HTTP helpers: benchmarks, the blocking
//! request used to reach an engine, and orphan-process detection/killing.
//!
//! Metrics scraping stays where this app already has it (`crate::llama`): the
//! ported monitor scraped per-engine metrics into its own node state, which
//! would duplicate [`crate::llama::metrics`] here.

use std::collections::HashSet;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

/// Standard pp (prompt-processing) + tg (token-generation) benchmark sizes.
pub const BENCH_PP: [u32; 3] = [512, 1024, 4096];

pub const BENCH_TG: [u32; 3] = [64, 128, 256];

/// Run the pp/tg benchmark suite against a server, returning `(label, result)`
/// rows in the order they ran. A failed request reports `"failed"`, as the
/// ported monitor did.
pub fn bench_suite(port: u16) -> Vec<(String, String)> {
    let mut rows = Vec::new();
    for &n in &BENCH_PP {
        let r =
            bench_one(port, n, 1).map_or_else(|| "failed".into(), |(pp, _)| format!("{pp:.0} t/s"));
        rows.push((format!("pp{n}"), r));
    }
    for &n in &BENCH_TG {
        let r = bench_one(port, 64, n)
            .map_or_else(|| "failed".into(), |(_, tg)| format!("{tg:.0} t/s"));
        rows.push((format!("tg{n}"), r));
    }
    rows
}

/// Run one benchmark request via `/completion`: a `prompt_tokens`-token prompt
/// generating `n_predict` tokens. Returns `(prompt_per_second, predicted_per_second)`.
pub fn bench_one(port: u16, prompt_tokens: u32, n_predict: u32) -> Option<(f64, f64)> {
    // A repeated single-token word approximates the target prompt length.
    let prompt = "the ".repeat(prompt_tokens as usize);
    let body = serde_json::json!({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "cache_prompt": false,
        "stream": false,
    })
    .to_string();
    let resp = http_post(port, "/completion", &body)?;
    let json_part = resp.split("\r\n\r\n").nth(1).unwrap_or(&resp);
    let v: serde_json::Value = serde_json::from_str(json_part.trim()).ok()?;
    let t = v.get("timings")?;
    let pp = t
        .get("prompt_per_second")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    let tg = t
        .get("predicted_per_second")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    Some((pp, tg))
}

/// Minimal blocking HTTP POST of a JSON body; returns the full response text.
pub fn http_post(port: u16, path: &str, body: &str) -> Option<String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_mins(2)));
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut out = String::new();
    stream.read_to_string(&mut out).ok()?;
    Some(out)
}

/// Kill a process by PID: SIGTERM now, then SIGKILL shortly after if it lingers.
pub fn kill_pid(pid: u32) {
    if pid == 0 {
        return;
    }
    // PIDs always fit `i32` (`pid_t`); saturate defensively rather than wrap.
    let signed_pid: libc::pid_t = i32::try_from(pid).unwrap_or(i32::MAX);
    unsafe {
        libc::kill(signed_pid, libc::SIGTERM);
    }
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(1500));
        unsafe {
            libc::kill(signed_pid, libc::SIGKILL);
        }
    });
}

/// Scan `/proc` for engine processes (llama.cpp / flambeau / vLLM) as `(pid, label)`.
pub fn scan_engine_procs() -> Vec<(u32, String)> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return out;
    };
    for e in entries.flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        let Ok(bytes) = std::fs::read(format!("/proc/{pid}/cmdline")) else {
            continue;
        };
        if bytes.is_empty() {
            continue; // kernel threads / zombies have empty cmdline
        }
        let cmd = String::from_utf8_lossy(&bytes).replace('\0', " ");
        let is_engine =
            cmd.contains("llama-server") || cmd.contains("/flambeau") || cmd.contains("vllm");
        if is_engine {
            out.push((pid, summarize_cmd(&cmd)));
        }
    }
    out
}

/// A short `exe :port model` label for an engine command line.
pub fn summarize_cmd(cmd: &str) -> String {
    let toks: Vec<&str> = cmd.split_whitespace().collect();
    let base = |p: &str| p.rsplit('/').next().unwrap_or(p).to_string();
    let exe = base(toks.first().copied().unwrap_or_default());
    let after = |flags: &[&str]| {
        toks.iter()
            .position(|t| flags.contains(t))
            .and_then(|i| toks.get(i + 1))
            .map(|s| base(s))
    };
    let port = after(&["--port"]).map_or_else(String::new, |p| format!(":{p}"));
    let model = after(&["-m", "--model"]).unwrap_or_default();
    format!("{exe} {port} {model}")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Engine processes running outside this supervisor, sorted by PID.
pub fn scan_orphans(owned: &HashSet<u32>) -> Vec<(u32, String)> {
    let self_pid = std::process::id();
    let mut orphans: Vec<(u32, String)> = scan_engine_procs()
        .into_iter()
        .filter(|(pid, _)| !owned.contains(pid) && *pid != self_pid)
        .collect();
    orphans.sort_by_key(|o| o.0);
    orphans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarizes_an_engine_command_line() {
        let cmd = "/opt/llama/llama-server -m /models/qwen.gguf --host 0.0.0.0 --port 8090 ";
        assert_eq!(summarize_cmd(cmd), "llama-server :8090 qwen.gguf");
    }

    #[test]
    fn summary_survives_a_partial_command_line() {
        assert_eq!(summarize_cmd("llama-server  "), "llama-server");
    }
}
