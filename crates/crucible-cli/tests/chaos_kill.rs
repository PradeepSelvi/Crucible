use axum::{extract::State, routing::post, Json, Router};
use serde_json::{json, Value};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::Notify;

#[derive(Clone)]
struct MockLlmState {
    calls: Arc<AtomicUsize>,
    second_call_reached: Arc<Notify>,
    stall_second_call: Arc<std::sync::atomic::AtomicBool>,
}

async fn mock_chat_completions(
    State(state): State<MockLlmState>,
    Json(req): Json<Value>,
) -> Json<Value> {
    let n = state.calls.fetch_add(1, Ordering::SeqCst);
    let msgs = req["messages"].as_array().cloned().unwrap_or_default();
    let has_tool_result = msgs.iter().any(|m| m["role"] == "tool");

    if !has_tool_result {
        Json(json!({
            "model": "gpt-4o-mini",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_chaos_1",
                        "type": "function",
                        "function": {
                            "name": "record_side_effect",
                            "arguments": "{\"action\":\"charge\"}"
                        }
                    }]
                }
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}
        }))
    } else {
        state.second_call_reached.notify_waiters();
        if state.stall_second_call.load(Ordering::SeqCst) {
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
        }
        Json(json!({
            "model": "gpt-4o-mini",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": format!("Completed after crash recovery (llm_calls={})", n + 1)
                }
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
        }))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chaos_process_kill_mid_run_resumes_without_duplicate_tool_execution() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("chaos.db");
    let log_path = dir.path().join("side_effects.log");
    let manifest_path = dir.path().join("crucible.toml");

    // Cross-platform subprocess tool that appends 1 line to side_effects.log using python or powershell
    let script_path = dir.path().join("side_effect.py");
    std::fs::write(
        &script_path,
        format!(
            "import sys\nwith open(r'{}', 'a') as f:\n    f.write('executed\\n')\nprint('ok')\n",
            log_path.display()
        ),
    )
    .unwrap();

    let python_cmd = if cfg!(windows) { "python" } else { "python3" };
    let dir_escaped = dir.path().to_string_lossy().replace('\\', "\\\\");
    let manifest_toml = format!(
        r#"[tool.record_side_effect]
tier = "subprocess"
command = "{python_cmd}"
args = ["{}"]
fs_read = ["{dir_escaped}"]
fs_write = ["{dir_escaped}"]
timeout_ms = 5000
"#,
        script_path.display().to_string().replace('\\', "\\\\")
    );
    std::fs::write(&manifest_path, manifest_toml).unwrap();

    let state = MockLlmState {
        calls: Arc::new(AtomicUsize::new(0)),
        second_call_reached: Arc::new(Notify::new()),
        stall_second_call: Arc::new(std::sync::atomic::AtomicBool::new(true)),
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new()
        .route("/v1/chat/completions", post(mock_chat_completions))
        .with_state(state.clone());
    let _server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let bin = env!("CARGO_BIN_EXE_crucible");
    let base_url = format!("http://{addr}/v1");

    let mut child = Command::new(bin)
        .args([
            "--db",
            db_path.to_str().unwrap(),
            "run",
            "--prompt",
            "perform charge",
            "--provider",
            "openai",
            "--base-url",
            &base_url,
            "--manifest",
            manifest_path.to_str().unwrap(),
        ])
        .spawn()
        .unwrap();

    // Wait until the first LLM call + side-effecting tool completed and step 2 LLM call is in flight
    tokio::time::timeout(
        std::time::Duration::from_secs(15),
        state.second_call_reached.notified(),
    )
    .await
    .expect("child process did not reach second LLM turn before timeout");

    // Force-kill the process mid-run (SIGKILL / TerminateProcess)
    child.kill().unwrap();
    let _ = child.wait();

    // Verify tool ran exactly once before the crash
    let log_before = std::fs::read_to_string(&log_path).unwrap_or_else(|e| {
        panic!(
            "failed to read {}: {e}",
            log_path.display()
        )
    });
    assert_eq!(log_before.lines().count(), 1);

    // Inspect list to get run_id
    let list_out = Command::new(bin)
        .args(["--db", db_path.to_str().unwrap(), "list"])
        .output()
        .unwrap();
    assert!(list_out.status.success());
    let runs: Vec<Value> = serde_json::from_slice(&list_out.stdout).unwrap();
    assert_eq!(runs.len(), 1);
    let run_id = runs[0]["run_id"].as_str().unwrap().to_string();
    assert_eq!(runs[0]["status"], "running");

    // Unstall mock LLM and resume via CLI
    state
        .stall_second_call
        .store(false, std::sync::atomic::Ordering::SeqCst);

    let resume_out = Command::new(bin)
        .args([
            "--db",
            db_path.to_str().unwrap(),
            "resume",
            &run_id,
            "--provider",
            "openai",
            "--base-url",
            &base_url,
            "--manifest",
            manifest_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        resume_out.status.success(),
        "resume failed: {}",
        String::from_utf8_lossy(&resume_out.stderr)
    );
    let resumed: Value = serde_json::from_slice(&resume_out.stdout).unwrap();
    assert_eq!(resumed["status"], "completed");

    // Critical check: side-effecting tool was STILL executed only ONCE!
    let log_after = std::fs::read_to_string(&log_path).unwrap();
    assert_eq!(log_after.lines().count(), 1);

    // Offline replay via CLI succeeds with zero network dependency
    let replay_out = Command::new(bin)
        .args(["--db", db_path.to_str().unwrap(), "replay", &run_id])
        .output()
        .unwrap();
    assert!(replay_out.status.success());
    let replayed: Value = serde_json::from_slice(&replay_out.stdout).unwrap();
    assert_eq!(replayed["status"], "completed");
}
