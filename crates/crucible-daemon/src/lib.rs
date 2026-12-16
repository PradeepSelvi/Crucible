use axum::{
    extract::{Path, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use crucible_core::{
    AgentConfig, BudgetConfig, CrucibleError, EventRecord, EventStore, ExecutionEngine,
    ExportedRun, HumanApprovalDecision, ModelProvider, ReplayOutcome, RunOutcome, RunRecord,
    ToolExecutor,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::TcpListener;

/// Request body for `POST /v1/runs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StartRunRequest {
    pub prompt: String,
    #[serde(default = "default_agent")]
    pub agent_name: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub budget: Option<BudgetConfig>,
    #[serde(default)]
    pub tools_requiring_approval: HashSet<String>,
}

fn default_agent() -> String {
    "crucible-agent".to_string()
}

/// Request body for `POST /v1/runs/:run_id/approve`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApproveRunRequest {
    pub approval_id: String,
    pub decision: HumanApprovalDecision,
    #[serde(default = "default_true")]
    pub auto_resume: bool,
}

fn default_true() -> bool {
    true
}

/// Request body for `POST /v1/runs/:run_id/replay`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayRunRequest {
    #[serde(default)]
    pub fork_at: Option<u64>,
    #[serde(default)]
    pub fork_prompt: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunDetailsResponse {
    pub run: RunRecord,
    pub events: Vec<EventRecord>,
}

struct DaemonState<S, M, T>
where
    S: EventStore,
    M: ModelProvider,
    T: ToolExecutor,
{
    engine: Arc<ExecutionEngine<S, M, T>>,
    default_config: AgentConfig,
}

impl<S, M, T> Clone for DaemonState<S, M, T>
where
    S: EventStore,
    M: ModelProvider,
    T: ToolExecutor,
{
    fn clone(&self) -> Self {
        Self {
            engine: Arc::clone(&self.engine),
            default_config: self.default_config.clone(),
        }
    }
}

/// Builds the `axum::Router` for `crucibled`.
pub fn build_router<S, M, T>(
    engine: Arc<ExecutionEngine<S, M, T>>,
    default_config: AgentConfig,
) -> Router
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    let state = DaemonState {
        engine,
        default_config,
    };

    Router::new()
        .route("/health", get(health))
        .route("/v1/runs", get(list_runs::<S, M, T>).post(start_run::<S, M, T>))
        .route("/v1/runs/{run_id}", get(get_run::<S, M, T>))
        .route("/v1/runs/{run_id}/resume", post(resume_run::<S, M, T>))
        .route("/v1/runs/{run_id}/approve", post(approve_run::<S, M, T>))
        .route("/v1/runs/{run_id}/replay", post(replay_run::<S, M, T>))
        .route("/v1/runs/{run_id}/export", get(export_run::<S, M, T>))
        .route("/v1/runs/{run_id}/otel", get(export_otel::<S, M, T>))
        .with_state(state)
}

/// Binds and serves `crucibled` on `addr`.
pub async fn serve<S, M, T>(
    addr: SocketAddr,
    engine: Arc<ExecutionEngine<S, M, T>>,
    default_config: AgentConfig,
) -> crucible_core::Result<SocketAddr>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    let listener = TcpListener::bind(addr)
        .await
        .map_err(|e| CrucibleError::Config(format!("failed to bind {addr}: {e}")))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| CrucibleError::Config(format!("failed to read local addr: {e}")))?;
    let router = build_router(engine, default_config);
    axum::serve(listener, router)
        .await
        .map_err(|e| CrucibleError::Config(format!("daemon server error: {e}")))?;
    Ok(local_addr)
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok", "service": "crucibled", "version": "0.1.0"}))
}

async fn list_runs<S, M, T>(
    State(state): State<DaemonState<S, M, T>>,
) -> Result<Json<Vec<RunRecord>>, (StatusCode, String)>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    state
        .engine
        .store()
        .list_runs(100)
        .await
        .map(Json)
        .map_err(map_err)
}

async fn start_run<S, M, T>(
    State(state): State<DaemonState<S, M, T>>,
    Json(req): Json<StartRunRequest>,
) -> Result<Json<RunOutcome>, (StatusCode, String)>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    let mut cfg = state.default_config.clone();
    cfg.agent_name = req.agent_name;
    if let Some(sp) = req.system_prompt {
        cfg.system_prompt = sp;
    }
    if let Some(m) = req.model {
        cfg.model = m;
    }
    if let Some(b) = req.budget {
        cfg.budget = b;
    }
    if !req.tools_requiring_approval.is_empty() {
        cfg.tools_requiring_approval = req.tools_requiring_approval;
    }

    state
        .engine
        .start_run(&cfg, &req.prompt)
        .await
        .map(Json)
        .map_err(map_err)
}

async fn get_run<S, M, T>(
    State(state): State<DaemonState<S, M, T>>,
    Path(run_id): Path<String>,
) -> Result<Json<RunDetailsResponse>, (StatusCode, String)>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    let run = state
        .engine
        .store()
        .get_run(&run_id)
        .await
        .map_err(map_err)?
        .ok_or_else(|| (StatusCode::NOT_FOUND, format!("run not found: {run_id}")))?;
    let events = state
        .engine
        .store()
        .get_events(&run_id)
        .await
        .map_err(map_err)?;
    Ok(Json(RunDetailsResponse { run, events }))
}

async fn resume_run<S, M, T>(
    State(state): State<DaemonState<S, M, T>>,
    Path(run_id): Path<String>,
) -> Result<Json<RunOutcome>, (StatusCode, String)>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    state
        .engine
        .resume_run(&run_id, Some(&state.default_config))
        .await
        .map(Json)
        .map_err(map_err)
}

async fn approve_run<S, M, T>(
    State(state): State<DaemonState<S, M, T>>,
    Path(run_id): Path<String>,
    Json(req): Json<ApproveRunRequest>,
) -> Result<Json<Value>, (StatusCode, String)>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    state
        .engine
        .submit_approval(&run_id, &req.approval_id, req.decision)
        .await
        .map_err(map_err)?;

    if req.auto_resume {
        let outcome = state
            .engine
            .resume_run(&run_id, Some(&state.default_config))
            .await
            .map_err(map_err)?;
        Ok(Json(serde_json::to_value(outcome).unwrap()))
    } else {
        Ok(Json(json!({"status": "approval_recorded", "run_id": run_id})))
    }
}

async fn replay_run<S, M, T>(
    State(state): State<DaemonState<S, M, T>>,
    Path(run_id): Path<String>,
    Json(req): Json<ReplayRunRequest>,
) -> Result<Json<ReplayOutcome>, (StatusCode, String)>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    state
        .engine
        .replay_run(&run_id, req.fork_at, req.fork_prompt, Some(&state.default_config))
        .await
        .map(Json)
        .map_err(map_err)
}

async fn export_run<S, M, T>(
    State(state): State<DaemonState<S, M, T>>,
    Path(run_id): Path<String>,
) -> Result<Json<ExportedRun>, (StatusCode, String)>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    state
        .engine
        .store()
        .export_run(&run_id)
        .await
        .map(Json)
        .map_err(map_err)
}

async fn export_otel<S, M, T>(
    State(state): State<DaemonState<S, M, T>>,
    Path(run_id): Path<String>,
) -> Result<Json<Value>, (StatusCode, String)>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    let exported = state
        .engine
        .store()
        .export_run(&run_id)
        .await
        .map_err(map_err)?;
    Ok(Json(events_to_otel_json(&exported)))
}

/// Converts a Crucible WAL trace into OpenTelemetry OTLP-compatible span JSON.
pub fn events_to_otel_json(exported: &ExportedRun) -> Value {
    let trace_id = exported.run.run_id.replace('-', "");
    let spans: Vec<Value> = exported
        .events
        .iter()
        .map(|ev| {
            let start_ns = (ev.timestamp_ms as u64).saturating_mul(1_000_000);
            json!({
                "traceId": trace_id,
                "spanId": format!("{:016x}", ev.event_id),
                "name": format!("crucible.{}", ev.event_type.as_str()),
                "startTimeUnixNano": start_ns.to_string(),
                "endTimeUnixNano": (start_ns + 1_000_000).to_string(),
                "attributes": [
                    {"key": "crucible.run_id", "value": {"stringValue": ev.run_id}},
                    {"key": "crucible.step_index", "value": {"intValue": ev.step_index.to_string()}},
                    {"key": "crucible.idempotency_key", "value": {"stringValue": ev.idempotency_key}},
                ]
            })
        })
        .collect();

    json!({
        "resourceSpans": [{
            "resource": {
                "attributes": [
                    {"key": "service.name", "value": {"stringValue": "crucible"}},
                    {"key": "crucible.agent", "value": {"stringValue": exported.run.agent_name}},
                ]
            },
            "scopeSpans": [{
                "scope": {"name": "crucible.kernel", "version": "0.1.0"},
                "spans": spans
            }]
        }]
    })
}

fn map_err(err: CrucibleError) -> (StatusCode, String) {
    match err {
        CrucibleError::RunNotFound(_) => (StatusCode::NOT_FOUND, err.to_string()),
        CrucibleError::CapabilityDenied { .. } => (StatusCode::FORBIDDEN, err.to_string()),
        CrucibleError::InvalidState { .. } => (StatusCode::CONFLICT, err.to_string()),
        _ => (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}
