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

#[tokio::test]
async fn daemon_enforces_bearer_auth_async_runs_and_startup_recovery() {
    use crucible_core::{compute_idempotency_key, BudgetConfig, EventPayload, EventStore, EventType, NewEvent, RunRecord, RunStatus};
    use crucible_daemon::{build_router_with_config, recover_interrupted_runs, DaemonConfig};

    let store = Arc::new(SqliteEventStore::open_in_memory().unwrap());

    // Seed an interrupted Running run to test startup crash recovery
    let now = chrono::Utc::now().timestamp_millis();
    store
        .create_run(&RunRecord {
            run_id: "interrupted-1".into(),
            agent_name: "ops".into(),
            status: RunStatus::Running,
            created_at: now,
            updated_at: now,
            budget: BudgetConfig::default(),
        })
        .await
        .unwrap();
    store
        .append_event(NewEvent {
            run_id: "interrupted-1".into(),
            step_index: 0,
            event_type: EventType::RunStarted,
            idempotency_key: compute_idempotency_key("interrupted-1", 0, "RunStarted", "{}"),
            payload: EventPayload::RunStarted {
                agent_name: "ops".into(),
                system_prompt: "sys".into(),
                user_prompt: "recover me".into(),
                model: "gpt-4o-mini".into(),
            },
            timestamp_ms: now,
        })
        .await
        .unwrap();

    let model = Arc::new(ScriptedModelProvider::new(
        "scripted",
        vec![
            Ok(ScriptedModelProvider::text_response("gpt-4o-mini", "Recovered!")),
            Ok(ScriptedModelProvider::text_response("gpt-4o-mini", "Async done!")),
        ],
    ));
    let engine = Arc::new(ExecutionEngine::new(
        store.clone(),
        model,
        Arc::new(SimpleEchoTool),
    ));

    let recovered = recover_interrupted_runs(engine.clone(), AgentConfig::default())
        .await
        .unwrap();
    assert_eq!(recovered, vec!["interrupted-1".to_string()]);
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let rec_run = store.get_run("interrupted-1").await.unwrap().unwrap();
    assert_eq!(rec_run.status, RunStatus::Completed);

    let app = build_router_with_config(
        engine,
        AgentConfig::default(),
        DaemonConfig {
            api_token: Some("prod-secret-token".into()),
            max_concurrent_runs: 8,
            recover_on_startup: false,
            otlp_endpoint: None,
        },
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let _srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // /health stays open; /v1/runs requires Bearer token
    let h = client.get(format!("{base}/health")).send().await.unwrap();
    assert_eq!(h.status(), 200);
    let unauth = client.get(format!("{base}/v1/runs")).send().await.unwrap();
    assert_eq!(unauth.status(), 401);

    // Async enqueue returns 202 Accepted immediately
    let async_resp = client
        .post(format!("{base}/v1/runs/async"))
        .bearer_auth("prod-secret-token")
        .json(&json!({"prompt": "Run async"}))
        .send()
        .await
        .unwrap();
    assert_eq!(async_resp.status(), 202);
    let body: Value = async_resp.json().await.unwrap();
    let async_id = body["run_id"].as_str().unwrap();

    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let details: Value = client
        .get(format!("{base}/v1/runs/{async_id}"))
        .bearer_auth("prod-secret-token")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(details["run"]["status"], "completed");
}

#[tokio::test]
async fn daemon_pushes_live_otlp_traces_to_collector() {
    use axum::{routing::post, Json, Router};
    use crucible_daemon::{build_router_with_config, DaemonConfig};
    use tokio::sync::Notify;

    let received = Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
    let notify = Arc::new(Notify::new());

    type OtlpCollectorState = (Arc<tokio::sync::Mutex<Vec<Value>>>, Arc<Notify>);

    async fn mock_otlp(
        axum::extract::State((buf, notify)): axum::extract::State<OtlpCollectorState>,
        Json(body): Json<Value>,
    ) -> axum::http::StatusCode {
        buf.lock().await.push(body);
        notify.notify_waiters();
        axum::http::StatusCode::OK
    }

    let otlp_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let otlp_addr = otlp_listener.local_addr().unwrap();
    let otlp_app = Router::new()
        .route("/v1/traces", post(mock_otlp))
        .with_state((received.clone(), notify.clone()));
    let _otlp_srv = tokio::spawn(async move {
        let _ = axum::serve(otlp_listener, otlp_app).await;
    });

    let store = Arc::new(SqliteEventStore::open_in_memory().unwrap());
    let model = Arc::new(ScriptedModelProvider::new(
        "scripted",
        vec![Ok(ScriptedModelProvider::text_response("gpt-4o-mini", "traced"))],
    ));
    let engine = Arc::new(ExecutionEngine::new(store, model, Arc::new(SimpleEchoTool)));
    let app = build_router_with_config(
        engine,
        AgentConfig::default(),
        DaemonConfig {
            api_token: None,
            max_concurrent_runs: 4,
            recover_on_startup: false,
            otlp_endpoint: Some(format!("http://{otlp_addr}")),
        },
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let _srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let resp = reqwest::Client::new()
        .post(format!("http://{addr}/v1/runs"))
        .json(&json!({"prompt": "trace me"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    tokio::time::timeout(std::time::Duration::from_secs(5), notify.notified())
        .await
        .expect("OTLP collector did not receive trace payload");
    let payloads = received.lock().await;
    assert_eq!(payloads.len(), 1);
    assert!(!payloads[0]["resourceSpans"][0]["scopeSpans"][0]["spans"]
        .as_array()
        .unwrap()
        .is_empty());
}

#[tokio::test]
async fn daemon_serves_inspector_ui_and_live_sse_stream() {
    use crucible_daemon::{build_router_with_config, DaemonConfig};

    let store = Arc::new(SqliteEventStore::open_in_memory().unwrap());
    let model = Arc::new(ScriptedModelProvider::new(
        "scripted",
        vec![Ok(ScriptedModelProvider::text_response(
            "gpt-4o-mini",
            "Streamed live output!",
        ))],
    ));
    let engine = Arc::new(ExecutionEngine::new(store, model, Arc::new(SimpleEchoTool)));
    let app = build_router_with_config(
        engine,
        AgentConfig::default(),
        DaemonConfig {
            api_token: Some("ui-tok".into()),
            max_concurrent_runs: 4,
            recover_on_startup: false,
            otlp_endpoint: None,
        },
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let _srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // Embedded Web Inspector UI is served without auth so operator can enter token in browser
    let ui_res = client.get(format!("{base}/ui")).send().await.unwrap();
    assert_eq!(ui_res.status(), 200);
    let html = ui_res.text().await.unwrap();
    assert!(html.contains("Execution Kernel Inspector"));

    // Start async run and consume live SSE stream
    let start_res: Value = client
        .post(format!("{base}/v1/runs/async"))
        .bearer_auth("ui-tok")
        .json(&json!({"prompt": "stream test"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let run_id = start_res["run_id"].as_str().unwrap();

    let sse_res = client
        .get(format!("{base}/v1/runs/{run_id}/stream"))
        .bearer_auth("ui-tok")
        .send()
        .await
        .unwrap();
    assert_eq!(sse_res.status(), 200);
    let body = sse_res.text().await.unwrap();
    assert!(body.contains("event: wal"));
    assert!(body.contains("event: done"));
    assert!(body.contains("Streamed live output!"));
}
