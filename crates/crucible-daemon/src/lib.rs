use axum::{
    extract::{Path, Request, State},
    http::{header, StatusCode},
    middleware::{self, Next},
    response::{
        sse::{Event, KeepAlive, Sse},
        Html, Redirect, Response,
    },
    routing::{get, post},
    Json, Router,
};
use crucible_core::{
    AgentConfig, BudgetConfig, CrucibleError, EventRecord, EventStore, EventType, ExecutionEngine,
    ExportedRun, HumanApprovalDecision, KernelStreamEvent, ModelProvider, ReplayOutcome,
    RunOutcome, RunRecord, RunStatus, ToolExecutor,
};
use futures::stream::Stream;
use std::convert::Infallible;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tracing::{error, info, warn};

/// Production configuration for `crucibled`.
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    pub api_token: Option<String>,
    pub max_concurrent_runs: usize,
    pub recover_on_startup: bool,
    pub otlp_endpoint: Option<String>,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            api_token: std::env::var("CRUCIBLE_API_TOKEN")
                .ok()
                .filter(|s| !s.is_empty()),
            max_concurrent_runs: 32,
            recover_on_startup: true,
            otlp_endpoint: std::env::var("CRUCIBLE_OTLP_ENDPOINT")
                .ok()
                .filter(|s| !s.is_empty()),
        }
    }
}

/// Request body for `POST /v1/runs` and `POST /v1/runs/async`.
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
    api_token: Option<String>,
    worker_sem: Arc<Semaphore>,
    otlp_endpoint: Option<String>,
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
            api_token: self.api_token.clone(),
            worker_sem: Arc::clone(&self.worker_sem),
            otlp_endpoint: self.otlp_endpoint.clone(),
        }
    }
}

/// Builds the `axum::Router` for `crucibled` using default `DaemonConfig`.
pub fn build_router<S, M, T>(
    engine: Arc<ExecutionEngine<S, M, T>>,
    default_config: AgentConfig,
) -> Router
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    build_router_with_config(engine, default_config, DaemonConfig::default())
}

/// Builds the `axum::Router` for `crucibled` with explicit auth & concurrency config.
pub fn build_router_with_config<S, M, T>(
    engine: Arc<ExecutionEngine<S, M, T>>,
    default_config: AgentConfig,
    daemon_cfg: DaemonConfig,
) -> Router
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    let state = DaemonState {
        engine,
        default_config,
        api_token: daemon_cfg.api_token,
        worker_sem: Arc::new(Semaphore::new(daemon_cfg.max_concurrent_runs.max(1))),
        otlp_endpoint: daemon_cfg.otlp_endpoint,
    };

    let api_routes = Router::new()
        .route("/v1/runs", get(list_runs::<S, M, T>).post(start_run::<S, M, T>))
        .route("/v1/runs/async", post(start_run_async::<S, M, T>))
        .route("/v1/runs/{run_id}", get(get_run::<S, M, T>))
        .route("/v1/runs/{run_id}/stream", get(stream_run::<S, M, T>))
        .route("/v1/runs/{run_id}/resume", post(resume_run::<S, M, T>))
        .route("/v1/runs/{run_id}/approve", post(approve_run::<S, M, T>))
        .route("/v1/runs/{run_id}/replay", post(replay_run::<S, M, T>))
        .route("/v1/runs/{run_id}/export", get(export_run::<S, M, T>))
        .route("/v1/runs/{run_id}/otel", get(export_otel::<S, M, T>))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware::<S, M, T>,
        ));

    Router::new()
        .route("/", get(|| async { Redirect::temporary("/ui") }))
        .route("/ui", get(inspector_ui))
        .route("/health", get(health))
        .merge(api_routes)
        .with_state(state)
}

async fn auth_middleware<S, M, T>(
    State(state): State<DaemonState<S, M, T>>,
    req: Request,
    next: Next,
) -> Result<Response, (StatusCode, String)>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    let Some(expected) = &state.api_token else {
        return Ok(next.run(req).await);
    };

    let provided = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "));

    match provided {
        Some(tok) if constant_time_eq(tok.as_bytes(), expected.as_bytes()) => {
            Ok(next.run(req).await)
        }
        _ => Err((StatusCode::UNAUTHORIZED, "unauthorized".to_string())),
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Resumes any `Running` runs found in SQLite WAL after a daemon crash/restart.
pub async fn recover_interrupted_runs<S, M, T>(
    engine: Arc<ExecutionEngine<S, M, T>>,
    default_config: AgentConfig,
) -> crucible_core::Result<Vec<String>>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    let interrupted = engine
        .store()
        .list_runs_by_status(RunStatus::Running, 100)
        .await?;
    let mut recovered = Vec::new();
    for run in interrupted {
        let rid = run.run_id.clone();
        recovered.push(rid.clone());
        let eng = Arc::clone(&engine);
        let cfg = default_config.clone();
        tokio::spawn(async move {
            info!(run_id = %rid, "auto-recovering interrupted run on daemon startup");
            if let Err(err) = eng.resume_run(&rid, Some(&cfg)).await {
                warn!(run_id = %rid, error = %err, "startup recovery failed for run");
            }
        });
    }
    Ok(recovered)
}

/// Binds and serves `crucibled` on `addr` using default `DaemonConfig`.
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
    serve_with_config(addr, engine, default_config, DaemonConfig::default()).await
}

/// Binds and serves `crucibled` on `addr` with explicit auth, concurrency, and startup recovery.
pub async fn serve_with_config<S, M, T>(
    addr: SocketAddr,
    engine: Arc<ExecutionEngine<S, M, T>>,
    default_config: AgentConfig,
    daemon_cfg: DaemonConfig,
) -> crucible_core::Result<SocketAddr>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    if daemon_cfg.recover_on_startup {
        let _ = recover_interrupted_runs(Arc::clone(&engine), default_config.clone()).await?;
    }
    let listener = TcpListener::bind(addr)
        .await
        .map_err(|e| CrucibleError::Config(format!("failed to bind {addr}: {e}")))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| CrucibleError::Config(format!("failed to read local addr: {e}")))?;
    let router = build_router_with_config(engine, default_config, daemon_cfg);
    axum::serve(listener, router)
        .await
        .map_err(|e| CrucibleError::Config(format!("daemon server error: {e}")))?;
    Ok(local_addr)
}

async fn inspector_ui() -> Html<&'static str> {
    Html(include_str!("ui/index.html"))
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok", "service": "crucibled", "version": "0.1.0"}))
}

fn is_stream_terminal(ev_type: EventType) -> bool {
    matches!(
        ev_type,
        EventType::RunCompleted
            | EventType::RunFailed
            | EventType::BudgetExceeded
            | EventType::HumanApprovalRequested
    )
}

async fn stream_run<S, M, T>(
    State(state): State<DaemonState<S, M, T>>,
    Path(run_id): Path<String>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, (StatusCode, String)>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    let _run = state
        .engine
        .store()
        .get_run(&run_id)
        .await
        .map_err(map_err)?
        .ok_or_else(|| (StatusCode::NOT_FOUND, format!("run not found: {run_id}")))?;

    let mut rx = state.engine.subscribe();
    let existing = state
        .engine
        .store()
        .get_events(&run_id)
        .await
        .map_err(map_err)?;

    let (tx, event_rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(128);
    let rid = run_id.clone();

    tokio::spawn(async move {
        let mut last_id = 0i64;
        let mut finished = false;

        for ev in existing {
            last_id = last_id.max(ev.event_id);
            if is_stream_terminal(ev.event_type) {
                finished = true;
            }
            if let Ok(data) = serde_json::to_string(&ev) {
                if tx.send(Ok(Event::default().event("wal").data(data))).await.is_err() {
                    return;
                }
            }
        }

        if finished {
            let _ = tx.send(Ok(Event::default().event("done").data("{}"))).await;
            return;
        }

        loop {
            match rx.recv().await {
                Ok(KernelStreamEvent::Wal { event }) => {
                    if event.run_id != rid || event.event_id <= last_id {
                        continue;
                    }
                    last_id = event.event_id;
                    let term = is_stream_terminal(event.event_type);
                    if let Ok(data) = serde_json::to_string(&event) {
                        if tx.send(Ok(Event::default().event("wal").data(data))).await.is_err() {
                            return;
                        }
                    }
                    if term {
                        let _ = tx.send(Ok(Event::default().event("done").data("{}"))).await;
                        return;
                    }
                }
                Ok(KernelStreamEvent::TokenDelta {
                    run_id: ev_rid,
                    step_index,
                    delta,
                }) => {
                    if ev_rid != rid {
                        continue;
                    }
                    let payload = json!({
                        "run_id": ev_rid,
                        "step_index": step_index,
                        "delta": delta,
                    });
                    if tx
                        .send(Ok(Event::default().event("token").data(payload.to_string())))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    let stream = futures::stream::unfold(event_rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });

    Ok(Sse::new(stream).keep_alive(KeepAlive::default()))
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

fn build_run_config(base: &AgentConfig, req: &StartRunRequest) -> AgentConfig {
    let mut cfg = base.clone();
    cfg.agent_name = req.agent_name.clone();
    if let Some(sp) = &req.system_prompt {
        cfg.system_prompt = sp.clone();
    }
    if let Some(m) = &req.model {
        cfg.model = m.clone();
    }
    if let Some(b) = &req.budget {
        cfg.budget = b.clone();
    }
    if !req.tools_requiring_approval.is_empty() {
        cfg.tools_requiring_approval = req.tools_requiring_approval.clone();
    }
    cfg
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
    let cfg = build_run_config(&state.default_config, &req);
    let _permit = state
        .worker_sem
        .acquire()
        .await
        .map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, "daemon shutting down".into()))?;
    let out = state
        .engine
        .start_run(&cfg, &req.prompt)
        .await
        .map_err(map_err)?;
    maybe_push_otel(&state.engine, state.otlp_endpoint.as_deref(), &out.run_id);
    Ok(Json(out))
}

async fn start_run_async<S, M, T>(
    State(state): State<DaemonState<S, M, T>>,
    Json(req): Json<StartRunRequest>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, String)>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    let cfg = build_run_config(&state.default_config, &req);
    let run_id = state
        .engine
        .enqueue_run(&cfg, &req.prompt)
        .await
        .map_err(map_err)?;

    let engine = Arc::clone(&state.engine);
    let sem = Arc::clone(&state.worker_sem);
    let otlp = state.otlp_endpoint.clone();
    let rid = run_id.clone();
    tokio::spawn(async move {
        let Ok(_permit) = sem.acquire_owned().await else {
            return;
        };
        match engine.resume_run(&rid, Some(&cfg)).await {
            Ok(_) => maybe_push_otel(&engine, otlp.as_deref(), &rid),
            Err(err) => error!(run_id = %rid, error = %err, "async run failed"),
        }
    });

    Ok((
        StatusCode::ACCEPTED,
        Json(json!({"run_id": run_id, "status": "running"})),
    ))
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
    let out = state
        .engine
        .resume_run(&run_id, Some(&state.default_config))
        .await
        .map_err(map_err)?;
    maybe_push_otel(&state.engine, state.otlp_endpoint.as_deref(), &run_id);
    Ok(Json(out))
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
        maybe_push_otel(&state.engine, state.otlp_endpoint.as_deref(), &run_id);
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

/// Pushes an `ExportedRun` trace as OTLP HTTP/JSON to an OpenTelemetry collector endpoint.
pub async fn push_otel_traces(endpoint: &str, exported: &ExportedRun) -> crucible_core::Result<()> {
    let trimmed = endpoint.trim_end_matches('/');
    let url = if trimmed.ends_with("/v1/traces") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/v1/traces")
    };
    let payload = events_to_otel_json(exported);
    let resp = reqwest::Client::new()
        .post(&url)
        .json(&payload)
        .send()
        .await
        .map_err(|e| CrucibleError::Config(format!("OTLP export request failed: {e}")))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(CrucibleError::Config(format!(
            "OTLP collector returned HTTP {status}: {body}"
        )));
    }
    Ok(())
}

fn maybe_push_otel<S, M, T>(
    engine: &Arc<ExecutionEngine<S, M, T>>,
    endpoint: Option<&str>,
    run_id: &str,
) where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    let Some(ep) = endpoint.map(str::to_string) else {
        return;
    };
    let eng = Arc::clone(engine);
    let rid = run_id.to_string();
    tokio::spawn(async move {
        match eng.store().export_run(&rid).await {
            Ok(exported) => {
                if let Err(err) = push_otel_traces(&ep, &exported).await {
                    warn!(run_id = %rid, error = %err, "live OTLP trace push failed");
                }
            }
            Err(err) => warn!(run_id = %rid, error = %err, "failed to load run for OTLP export"),
        }
    });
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
