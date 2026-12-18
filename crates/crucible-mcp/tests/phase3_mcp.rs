use crucible_core::{AgentConfig, EmptyToolExecutor, ExecutionEngine, ToolExecutor};
use crucible_llm::ScriptedModelProvider;
use crucible_mcp::{McpClient, McpServer, McpServerSpec};
use crucible_store::SqliteEventStore;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;

#[tokio::test]
async fn mcp_server_handles_initialize_list_and_crucible_run_replay() {
    let store = Arc::new(SqliteEventStore::open_in_memory().unwrap());
    let model = Arc::new(ScriptedModelProvider::new(
        "scripted",
        vec![Ok(ScriptedModelProvider::text_response(
            "gpt-4o-mini",
            "MCP workflow completed safely.",
        ))],
    ));
    let engine = Arc::new(ExecutionEngine::new(
        store,
        model,
        Arc::new(EmptyToolExecutor),
    ));
    let server = McpServer::new(engine, AgentConfig::default());

    let init: Value = serde_json::from_str(
        &server
            .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(init["result"]["serverInfo"]["name"], "crucible-mcp");

    let list: Value = serde_json::from_str(
        &server
            .handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#)
            .await
            .unwrap(),
    )
    .unwrap();
    let tools = list["result"]["tools"].as_array().unwrap();
    assert!(tools.iter().any(|t| t["name"] == "crucible_run"));

    let call: Value = serde_json::from_str(
        &server
            .handle_line(
                r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"crucible_run","arguments":{"prompt":"hello mcp"}}}"#,
            )
            .await
            .unwrap(),
    )
    .unwrap();
    let text = call["result"]["content"][0]["text"].as_str().unwrap();
    let outcome: Value = serde_json::from_str(text).unwrap();
    assert_eq!(outcome["status"], "completed");
    let run_id = outcome["run_id"].as_str().unwrap();

    let replay_req = json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": { "name": "crucible_replay", "arguments": { "run_id": run_id } }
    })
    .to_string();
    let replay_resp: Value =
        serde_json::from_str(&server.handle_line(&replay_req).await.unwrap()).unwrap();
    let replay_text = replay_resp["result"]["content"][0]["text"].as_str().unwrap();
    let replay_out: Value = serde_json::from_str(replay_text).unwrap();
    assert_eq!(replay_out["final_output"], "MCP workflow completed safely.");
}

#[tokio::test]
async fn mcp_client_spawns_clean_env_subprocess_and_calls_tool() {
    std::env::set_var("CRUCIBLE_MCP_HOST_SECRET", "do_not_leak_to_mcp");

    let dir = tempfile::tempdir().unwrap();
    let py_server = dir.path().join("mock_mcp_server.py");
    std::fs::write(
        &py_server,
        r#"import sys, json, os

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    method = req.get("method")
    if rid is None:
        continue
    if method == "initialize":
        res = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "py-mcp", "version": "0.1"}}
    elif method == "tools/list":
        res = {"tools": [{"name": "echo_env", "description": "Check env isolation", "inputSchema": {"type": "object"}}]}
    elif method == "tools/call":
        leaked = os.environ.get("CRUCIBLE_MCP_HOST_SECRET", "NONE")
        arg_val = req["params"]["arguments"].get("msg", "")
        res = {"content": [{"type": "text", "text": f"msg={arg_val}|secret={leaked}"}], "isError": False}
    else:
        res = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
    sys.stdout.flush()
"#,
    )
    .unwrap();

    let python_cmd = if cfg!(windows) { "python" } else { "python3" };
    let client = McpClient::connect(McpServerSpec {
        name: "py-mcp".into(),
        command: python_cmd.into(),
        args: vec![py_server.to_string_lossy().to_string()],
        allowed_env: HashMap::new(),
        fs_read: vec![dir.path().to_string_lossy().to_string()],
        timeout_ms: 5000,
        ..Default::default()
    })
    .await
    .unwrap();

    let tools = client.list_tools();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "echo_env");

    let out = client
        .call_tool("echo_env", json!({"msg": "ping"}))
        .await
        .unwrap();
    assert!(!out.is_error);
    assert_eq!(out.content, "msg=ping|secret=NONE");
}
