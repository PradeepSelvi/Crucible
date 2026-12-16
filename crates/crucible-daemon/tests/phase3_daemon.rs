use async_trait::async_trait;
use crucible_core::{
    AgentConfig, ExecutionEngine, ToolCall, ToolDefinition, ToolExecutor, ToolOutput, ToolRequest,
};
use crucible_daemon::build_router;
use crucible_llm::ScriptedModelProvider;
use crucible_store::SqliteEventStore;
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::net::TcpListener;

struct SimpleEchoTool;

#[async_trait]
impl ToolExecutor for SimpleEchoTool {
    fn list_tools(&self) -> Vec<ToolDefinition> {
        vec![ToolDefinition {
            name: "deploy_prod".into(),
            description: "Deploys to production".into(),
            parameters: json!({"type": "object"}),
            requires_approval: true,
        }]
    }

    async fn execute(&self, req: &ToolRequest) -> crucible_core::Result<ToolOutput> {
        Ok(ToolOutput {
            content: format!("deployed {}", req.arguments),
            is_error: false,
            duration_ms: 1,
        })
    }
}

#[tokio::test]
async fn daemon_api_runs_approves_replays_and_exports_otel() {
    let store = Arc::new(SqliteEventStore::open_in_memory().unwrap());
    let model = Arc::new(ScriptedModelProvider::new(
        "scripted",
        vec![
            Ok(ScriptedModelProvider::tool_response(
                "gpt-4o-mini",
                vec![ToolCall {
                    id: "tc_1".into(),
                    name: "deploy_prod".into(),
                    arguments: json!({"version": "v0.1.0"}),
                }],
            )),
            Ok(ScriptedModelProvider::text_response(
                "gpt-4o-mini",
                "Deployment v0.1.0 succeeded.",
            )),
        ],
    ));
    let engine = Arc::new(ExecutionEngine::new(
        store,
        model,
        Arc::new(SimpleEchoTool),
    ));

    let app = build_router(engine, AgentConfig::default());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let _srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // 1. Start run -> suspends for HITL approval
    let start_resp: Value = client
        .post(format!("{base}/v1/runs"))
        .json(&json!({"prompt": "Deploy v0.1.0"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(start_resp["status"], "suspended");
    let run_id = start_resp["run_id"].as_str().unwrap();
    let approval_id = start_resp["pending_approval_id"].as_str().unwrap();

    // 2. Approve via webhook & auto-resume
    let approve_resp: Value = client
        .post(format!("{base}/v1/runs/{run_id}/approve"))
        .json(&json!({
            "approval_id": approval_id,
            "decision": {"decision": "approved", "reviewer": "release-mgr"},
            "auto_resume": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(approve_resp["status"], "completed");
    assert_eq!(approve_resp["final_output"], "Deployment v0.1.0 succeeded.");

    // 3. Offline replay via API
    let replay_resp: Value = client
        .post(format!("{base}/v1/runs/{run_id}/replay"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(replay_resp["status"], "completed");

    // 4. OpenTelemetry span JSON export
    let otel: Value = client
        .get(format!("{base}/v1/runs/{run_id}/otel"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let spans = otel["resourceSpans"][0]["scopeSpans"][0]["spans"]
        .as_array()
        .unwrap();
    assert!(!spans.is_empty());
}
