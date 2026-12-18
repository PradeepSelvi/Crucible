use crate::budget::{estimate_cost_usd, BudgetGate};
use crate::error::{CrucibleError, Result};
use crate::events::{
    canonical_json, compute_idempotency_key, EventPayload, EventRecord, EventType, NewEvent,
    RunRecord,
};
use crate::traits::{EventStore, ModelProvider, ToolExecutor};
use crate::types::{
    BudgetConfig, BudgetUsage, HumanApprovalDecision, Message, ModelRequest, ModelResponse,
    RunStatus, StepTag, ToolCall, ToolRequest,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tracing::{info, instrument, warn};
use uuid::Uuid;

/// Exponential backoff retry policy for transient `ModelProvider` failures (429 / 5xx / network).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetryPolicy {
    pub max_retries: u32,
    pub initial_backoff_ms: u64,
    pub max_backoff_ms: u64,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: 3,
            initial_backoff_ms: 250,
            max_backoff_ms: 4_000,
        }
    }
}

/// Configuration for running an agent through `ExecutionEngine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentConfig {
    pub agent_name: String,
    pub system_prompt: String,
    pub model: String,
    pub budget: BudgetConfig,
    #[serde(default)]
    pub tools_requiring_approval: HashSet<String>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub step_tag: StepTag,
    #[serde(default)]
    pub retry_policy: RetryPolicy,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            agent_name: "default-agent".to_string(),
            system_prompt: "You are a helpful, deterministic AI assistant.".to_string(),
            model: "gpt-4o-mini".to_string(),
            budget: BudgetConfig::default(),
            tools_requiring_approval: HashSet::new(),
            temperature: Some(0.0),
            max_tokens: Some(1024),
            step_tag: StepTag::General,
            retry_policy: RetryPolicy::default(),
        }
    }
}

/// Terminal or suspended outcome returned by `start_run` / `resume_run`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunOutcome {
    pub run_id: String,
    pub status: RunStatus,
    pub final_output: Option<String>,
    pub pending_approval_id: Option<String>,
    pub pending_tool: Option<String>,
    pub budget_usage: BudgetUsage,
    pub steps_executed: u64,
    pub replayed_events: usize,
}

/// Result of deterministic offline replay (or forked replay).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayOutcome {
    pub source_run_id: String,
    pub executed_run_id: String,
    pub status: RunStatus,
    pub final_output: Option<String>,
    pub messages: Vec<Message>,
    pub budget_usage: BudgetUsage,
    pub replayed_steps: u64,
    pub forked_at: Option<u64>,
    pub elapsed_ms: u128,
}

/// Hydrated state reconstructed strictly from the persisted event log (or snapshot + tail).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct HydratedState {
    agent_name: String,
    system_prompt: String,
    model: String,
    messages: Vec<Message>,
    usage: BudgetUsage,
    next_step_index: u64,
    model_responses_by_key: HashMap<String, (ModelResponse, f64)>,
    tool_outputs_by_key: HashMap<String, (String, bool, u64)>,
    approvals_by_id: HashMap<String, HumanApprovalDecision>,
    active_tool_calls: Vec<(u64, ToolCall)>,
    completed_call_ids: HashSet<String>,
    pending_tool_calls: Vec<(u64, ToolCall)>,
    pending_approval: Option<(u64, String, ToolCall)>,
    terminal_status: Option<RunStatus>,
    final_output: Option<String>,
    suspended_ms: i64,
    last_suspension_started_ms: Option<i64>,
    last_event_id: i64,
    event_count: usize,
}

/// Real-time event emitted by `ExecutionEngine::subscribe()` for SSE/UI streaming.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "stream_type", rename_all = "snake_case")]
pub enum KernelStreamEvent {
    Wal { event: EventRecord },
    TokenDelta {
        run_id: String,
        step_index: u64,
        delta: String,
    },
}

/// Durable execution kernel driving agent state transitions against an `EventStore`.
pub struct ExecutionEngine<S, M, T>
where
    S: EventStore,
    M: ModelProvider,
    T: ToolExecutor,
{
    store: Arc<S>,
    model: Arc<M>,
    tools: Arc<T>,
    stream_tx: tokio::sync::broadcast::Sender<KernelStreamEvent>,
}

impl<S, M, T> ExecutionEngine<S, M, T>
where
    S: EventStore,
    M: ModelProvider,
    T: ToolExecutor,
{
    pub fn new(store: Arc<S>, model: Arc<M>, tools: Arc<T>) -> Self {
        let (stream_tx, _) = tokio::sync::broadcast::channel(512);
        Self {
            store,
            model,
            tools,
            stream_tx,
        }
    }

    pub fn store(&self) -> &Arc<S> {
        &self.store
    }

    /// Subscribes to live WAL commits and token streaming deltas across all runs.
    pub fn subscribe(&self) -> tokio::sync::broadcast::Receiver<KernelStreamEvent> {
        self.stream_tx.subscribe()
    }

    async fn emit_event(&self, event: NewEvent) -> Result<EventRecord> {
        let record = self.store.append_event(event).await?;
        let _ = self.stream_tx.send(KernelStreamEvent::Wal {
            event: record.clone(),
        });
        Ok(record)
    }

    /// Persists the initial `RunRecord` and `RunStarted` event without driving execution yet.
    /// Useful for async background workers that immediately return `run_id` to callers.
    pub async fn enqueue_run(&self, config: &AgentConfig, user_prompt: &str) -> Result<String> {
        let run_id = Uuid::new_v4().to_string();
        let now = Utc::now().timestamp_millis();

        let run = RunRecord {
            run_id: run_id.clone(),
            agent_name: config.agent_name.clone(),
            status: RunStatus::Running,
            created_at: now,
            updated_at: now,
            budget: config.budget.clone(),
        };
        self.store.create_run(&run).await?;

        let payload = EventPayload::RunStarted {
            agent_name: config.agent_name.clone(),
            system_prompt: config.system_prompt.clone(),
            user_prompt: user_prompt.to_string(),
            model: config.model.clone(),
        };
        let key = compute_idempotency_key(&run_id, 0, "RunStarted", "{}");
        self.emit_event(NewEvent {
            run_id: run_id.clone(),
            step_index: 0,
            event_type: EventType::RunStarted,
            idempotency_key: key,
            payload,
            timestamp_ms: now,
        })
        .await?;

        info!(run_id = %run_id, "enqueued durable run");
        Ok(run_id)
    }

    /// Starts a brand-new durable agent run and drives it until completion, suspension, or failure.
    #[instrument(skip(self, config, user_prompt), fields(agent = %config.agent_name))]
    pub async fn start_run(&self, config: &AgentConfig, user_prompt: &str) -> Result<RunOutcome> {
        let run_id = self.enqueue_run(config, user_prompt).await?;
        self.drive_run(&run_id, config).await
    }

    /// Resumes an existing run from its last committed WAL event without duplicating committed steps.
    #[instrument(skip(self, config))]
    pub async fn resume_run(&self, run_id: &str, config: Option<&AgentConfig>) -> Result<RunOutcome> {
        let run = self
            .store
            .get_run(run_id)
            .await?
            .ok_or_else(|| CrucibleError::RunNotFound(run_id.to_string()))?;

        let events = self.store.get_events(run_id).await?;
        let hydrated = Self::hydrate_events(&events)?;

        if let Some(status) = hydrated.terminal_status {
            return Ok(RunOutcome {
                run_id: run_id.to_string(),
                status,
                final_output: hydrated.final_output,
                pending_approval_id: None,
                pending_tool: None,
                budget_usage: hydrated.usage,
                steps_executed: hydrated.usage.steps,
                replayed_events: events.len(),
            });
        }

        let effective_config = match config {
            Some(c) => c.clone(),
            None => AgentConfig {
                agent_name: hydrated.agent_name,
                system_prompt: hydrated.system_prompt,
                model: hydrated.model,
                budget: run.budget,
                ..Default::default()
            },
        };

        if run.status == RunStatus::Suspended {
            self.store
                .update_run_status(run_id, RunStatus::Running, Utc::now().timestamp_millis())
                .await?;
        }

        self.drive_run(run_id, &effective_config).await
    }

    /// Records a Human-in-the-Loop approval or rejection event so the run can resume.
    pub async fn submit_approval(
        &self,
        run_id: &str,
        approval_id: &str,
        decision: HumanApprovalDecision,
    ) -> Result<()> {
        let run = self
            .store
            .get_run(run_id)
            .await?
            .ok_or_else(|| CrucibleError::RunNotFound(run_id.to_string()))?;

        if run.status != RunStatus::Suspended {
            return Err(CrucibleError::InvalidState {
                run_id: run_id.to_string(),
                reason: format!("expected suspended run, found {}", run.status.as_str()),
            });
        }

        let events = self.store.get_events(run_id).await?;
        let step_index = events
            .iter()
            .filter_map(|e| match &e.payload {
                EventPayload::HumanApprovalRequested {
                    approval_id: req_id,
                    ..
                } if req_id == approval_id => Some(e.step_index),
                _ => None,
            })
            .next()
            .ok_or_else(|| CrucibleError::InvalidState {
                run_id: run_id.to_string(),
                reason: format!("approval_id not found: {approval_id}"),
            })?;

        let key = compute_idempotency_key(run_id, step_index, "HumanApprovalReceived", approval_id);
        let now = Utc::now().timestamp_millis();
        self.emit_event(NewEvent {
            run_id: run_id.to_string(),
            step_index,
            event_type: EventType::HumanApprovalReceived,
            idempotency_key: key,
            payload: EventPayload::HumanApprovalReceived {
                approval_id: approval_id.to_string(),
                decision,
            },
            timestamp_ms: now,
        })
        .await?;

        Ok(())
    }

    /// Deterministically replays a recorded run offline (zero LLM/tool network calls),
    /// or forks from `fork_at` into a new live run with an optional modified prompt.
    #[instrument(skip(self, config, fork_prompt))]
    pub async fn replay_run(
        &self,
        run_id: &str,
        fork_at: Option<u64>,
        fork_prompt: Option<String>,
        config: Option<&AgentConfig>,
    ) -> Result<ReplayOutcome> {
        let start = std::time::Instant::now();
        let run = self
            .store
            .get_run(run_id)
            .await?
            .ok_or_else(|| CrucibleError::RunNotFound(run_id.to_string()))?;
        let events = self.store.get_events(run_id).await?;

        match fork_at {
            None => {
                // Pure offline deterministic replay via ReplayDriver over the WAL.
                let hydrated = Self::hydrate_events(&events)?;
                let status = hydrated.terminal_status.unwrap_or(run.status);
                let elapsed_ms = start.elapsed().as_millis();
                Ok(ReplayOutcome {
                    source_run_id: run_id.to_string(),
                    executed_run_id: run_id.to_string(),
                    status,
                    final_output: hydrated.final_output,
                    messages: hydrated.messages,
                    budget_usage: hydrated.usage,
                    replayed_steps: hydrated.next_step_index,
                    forked_at: None,
                    elapsed_ms,
                })
            }
            Some(fork_step) => {
                let prefix_events: Vec<EventRecord> = if fork_step == 0 {
                    events
                        .into_iter()
                        .filter(|e| e.event_type == EventType::RunStarted)
                        .collect()
                } else {
                    events
                        .into_iter()
                        .filter(|e| e.step_index < fork_step)
                        .collect()
                };

                if prefix_events.is_empty() {
                    return Err(CrucibleError::ReplayDivergence {
                        step: fork_step,
                        reason: "no recorded events before fork step".to_string(),
                    });
                }

                let forked_run_id = format!("{}-fork-{}", run_id, &Uuid::new_v4().to_string()[..8]);
                let now = Utc::now().timestamp_millis();
                let prefix_hydrated = Self::hydrate_events(&prefix_events)?;

                let effective_cfg = match config {
                    Some(c) => c.clone(),
                    None => AgentConfig {
                        agent_name: prefix_hydrated.agent_name.clone(),
                        system_prompt: fork_prompt
                            .clone()
                            .unwrap_or_else(|| prefix_hydrated.system_prompt.clone()),
                        model: prefix_hydrated.model.clone(),
                        budget: run.budget.clone(),
                        ..Default::default()
                    },
                };

                self.store
                    .create_run(&RunRecord {
                        run_id: forked_run_id.clone(),
                        agent_name: effective_cfg.agent_name.clone(),
                        status: RunStatus::Running,
                        created_at: now,
                        updated_at: now,
                        budget: effective_cfg.budget.clone(),
                    })
                    .await?;

                for ev in &prefix_events {
                    let mut payload = ev.payload.clone();
                    if let (EventPayload::RunStarted { system_prompt, .. }, Some(new_p)) =
                        (&mut payload, &fork_prompt)
                    {
                        *system_prompt = new_p.clone();
                    }
                    let new_key = compute_idempotency_key(
                        &forked_run_id,
                        ev.step_index,
                        ev.event_type.as_str(),
                        &canonical_json(&serde_json::to_value(&payload)?),
                    );
                    self.emit_event(NewEvent {
                        run_id: forked_run_id.clone(),
                        step_index: ev.step_index,
                        event_type: ev.event_type,
                        idempotency_key: new_key,
                        payload,
                        timestamp_ms: ev.timestamp_ms,
                    })
                    .await?;
                }

                let outcome = self.drive_run(&forked_run_id, &effective_cfg).await?;
                let final_events = self.store.get_events(&forked_run_id).await?;
                let final_hydrated = Self::hydrate_events(&final_events)?;

                Ok(ReplayOutcome {
                    source_run_id: run_id.to_string(),
                    executed_run_id: forked_run_id,
                    status: outcome.status,
                    final_output: outcome.final_output,
                    messages: final_hydrated.messages,
                    budget_usage: outcome.budget_usage,
                    replayed_steps: outcome.steps_executed,
                    forked_at: Some(fork_step),
                    elapsed_ms: start.elapsed().as_millis(),
                })
            }
        }
    }

    async fn drive_run(&self, run_id: &str, config: &AgentConfig) -> Result<RunOutcome> {
        let run = self
            .store
            .get_run(run_id)
            .await?
            .ok_or_else(|| CrucibleError::RunNotFound(run_id.to_string()))?;
        let gate = BudgetGate::new(config.budget.clone(), run.created_at);

        loop {
            let mut state = self.load_or_hydrate_state(run_id).await?;
            let replayed_count = state.event_count;

            if let Some(status) = state.terminal_status {
                return Ok(RunOutcome {
                    run_id: run_id.to_string(),
                    status,
                    final_output: state.final_output,
                    pending_approval_id: None,
                    pending_tool: None,
                    budget_usage: state.usage,
                    steps_executed: state.usage.steps,
                    replayed_events: replayed_count,
                });
            }

            // 1. Handle any pending HITL approval before continuing.
            if let Some((step_idx, approval_id, call)) = state.pending_approval.clone() {
                if let Some(decision) = state.approvals_by_id.get(&approval_id).cloned() {
                    match decision {
                        HumanApprovalDecision::Approved { .. } => {
                            self.execute_or_replay_tool(run_id, step_idx, &call, &state, &gate)
                                .await?;
                            continue;
                        }
                        HumanApprovalDecision::Modified { new_arguments, .. } => {
                            let modified_call = ToolCall {
                                id: call.id.clone(),
                                name: call.name.clone(),
                                arguments: new_arguments,
                            };
                            self.execute_or_replay_tool(
                                run_id,
                                step_idx,
                                &modified_call,
                                &state,
                                &gate,
                            )
                            .await?;
                            continue;
                        }
                        HumanApprovalDecision::Rejected { reason, .. } => {
                            let output = format!("Human rejected tool execution: {reason}");
                            self.record_tool_completed(
                                run_id,
                                step_idx,
                                &call,
                                output,
                                true,
                                0,
                            )
                            .await?;
                            continue;
                        }
                    }
                } else {
                    self.store
                        .update_run_status(
                            run_id,
                            RunStatus::Suspended,
                            Utc::now().timestamp_millis(),
                        )
                        .await?;
                    return Ok(RunOutcome {
                        run_id: run_id.to_string(),
                        status: RunStatus::Suspended,
                        final_output: None,
                        pending_approval_id: Some(approval_id),
                        pending_tool: Some(call.name),
                        budget_usage: state.usage,
                        steps_executed: state.usage.steps,
                        replayed_events: replayed_count,
                    });
                }
            }

            // 2. Drain any pending tool calls from the latest assistant turn.
            if let Some((step_idx, call)) = state.pending_tool_calls.first().cloned() {
                let requires_approval = config.tools_requiring_approval.contains(&call.name)
                    || self
                        .tools
                        .list_tools()
                        .iter()
                        .any(|t| t.name == call.name && t.requires_approval);

                if requires_approval {
                    let approval_id = format!("appr-{}-{}", step_idx, call.id);
                    if !state.approvals_by_id.contains_key(&approval_id) {
                        let key = compute_idempotency_key(
                            run_id,
                            step_idx,
                            "HumanApprovalRequested",
                            &approval_id,
                        );
                        let now = Utc::now().timestamp_millis();
                        self.emit_event(NewEvent {
                            run_id: run_id.to_string(),
                            step_index: step_idx,
                            event_type: EventType::HumanApprovalRequested,
                            idempotency_key: key,
                            payload: EventPayload::HumanApprovalRequested {
                                approval_id: approval_id.clone(),
                                call_id: call.id.clone(),
                                tool_name: call.name.clone(),
                                arguments: call.arguments.clone(),
                            },
                            timestamp_ms: now,
                        })
                        .await?;
                        self.store
                            .update_run_status(run_id, RunStatus::Suspended, now)
                            .await?;
                        return Ok(RunOutcome {
                            run_id: run_id.to_string(),
                            status: RunStatus::Suspended,
                            final_output: None,
                            pending_approval_id: Some(approval_id),
                            pending_tool: Some(call.name),
                            budget_usage: state.usage,
                            steps_executed: state.usage.steps,
                            replayed_events: replayed_count,
                        });
                    }
                }

                if let Err(reason) = gate.check_before_tool_active(
                    &state.usage,
                    Utc::now().timestamp_millis(),
                    state.suspended_ms,
                ) {
                    return self
                        .trip_budget_exceeded(run_id, step_idx, &reason, state.usage, replayed_count)
                        .await;
                }

                self.execute_or_replay_tool(run_id, step_idx, &call, &state, &gate)
                    .await?;
                continue;
            }

            // 2b. If the last persisted message is already an assistant final response
            // (crash happened between ModelResponded and RunCompleted), commit RunCompleted directly.
            if let Some(last_msg) = state.messages.last() {
                if last_msg.role == crate::types::Role::Assistant && last_msg.tool_calls.is_empty()
                {
                    let done_now = Utc::now().timestamp_millis();
                    let done_key = compute_idempotency_key(
                        run_id,
                        state.next_step_index,
                        "RunCompleted",
                        &last_msg.content,
                    );
                    self.emit_event(NewEvent {
                        run_id: run_id.to_string(),
                        step_index: state.next_step_index,
                        event_type: EventType::RunCompleted,
                        idempotency_key: done_key,
                        payload: EventPayload::RunCompleted {
                            final_output: last_msg.content.clone(),
                        },
                        timestamp_ms: done_now,
                    })
                    .await?;
                    self.store
                        .update_run_status(run_id, RunStatus::Completed, done_now)
                        .await?;
                    return Ok(RunOutcome {
                        run_id: run_id.to_string(),
                        status: RunStatus::Completed,
                        final_output: Some(last_msg.content.clone()),
                        pending_approval_id: None,
                        pending_tool: None,
                        budget_usage: state.usage,
                        steps_executed: state.usage.steps,
                        replayed_events: replayed_count,
                    });
                }
            }

            // 3. Invoke next model turn.
            let step_idx = state.next_step_index;
            let now = Utc::now().timestamp_millis();
            if let Err(reason) =
                gate.check_before_model_active(&state.usage, now, state.suspended_ms)
            {
                return self
                    .trip_budget_exceeded(run_id, step_idx, &reason, state.usage, replayed_count)
                    .await;
            }

            let model_req = ModelRequest {
                model: config.model.clone(),
                messages: state.messages.clone(),
                tools: self.tools.list_tools(),
                temperature: config.temperature,
                max_tokens: config.max_tokens,
                step_tag: config.step_tag,
                require_json: false,
            };

            let req_key = compute_idempotency_key(
                run_id,
                step_idx,
                "ModelRequested",
                &canonical_json(&serde_json::to_value(&model_req)?),
            );
            if self.store.find_by_idempotency_key(&req_key).await?.is_none() {
                self.emit_event(NewEvent {
                    run_id: run_id.to_string(),
                    step_index: step_idx,
                    event_type: EventType::ModelRequested,
                    idempotency_key: req_key,
                    payload: EventPayload::ModelRequested {
                        request: model_req.clone(),
                    },
                    timestamp_ms: now,
                })
                .await?;
            }

            let resp_key = compute_idempotency_key(run_id, step_idx, "ModelResponded", &config.model);
            let (response, cost_usd) = if let Some(cached) =
                state.model_responses_by_key.remove(&resp_key)
            {
                cached
            } else {
                match self
                    .complete_with_retry(run_id, step_idx, &model_req, &config.retry_policy)
                    .await
                {
                    Ok(resp) => {
                        let cost = resp.cost_usd.unwrap_or_else(|| {
                            estimate_cost_usd(
                                &resp.model,
                                resp.usage.prompt_tokens,
                                resp.usage.completion_tokens,
                            )
                        });
                        let resp_now = Utc::now().timestamp_millis();
                        self.emit_event(NewEvent {
                            run_id: run_id.to_string(),
                            step_index: step_idx,
                            event_type: EventType::ModelResponded,
                            idempotency_key: resp_key,
                            payload: EventPayload::ModelResponded {
                                response: resp.clone(),
                                cost_usd: cost,
                            },
                            timestamp_ms: resp_now,
                        })
                        .await?;
                        (resp, cost)
                    }
                    Err(err) => {
                        let fail_now = Utc::now().timestamp_millis();
                        let fail_key =
                            compute_idempotency_key(run_id, step_idx, "RunFailed", &err.to_string());
                        self.emit_event(NewEvent {
                            run_id: run_id.to_string(),
                            step_index: step_idx,
                            event_type: EventType::RunFailed,
                            idempotency_key: fail_key,
                            payload: EventPayload::RunFailed {
                                error: err.to_string(),
                            },
                            timestamp_ms: fail_now,
                        })
                        .await?;
                        self.store
                            .update_run_status(run_id, RunStatus::Failed, fail_now)
                            .await?;
                        return Err(err);
                    }
                }
            };

            state.usage.prompt_tokens += response.usage.prompt_tokens;
            state.usage.completion_tokens += response.usage.completion_tokens;
            state.usage.total_tokens += response.usage.total_tokens;
            state.usage.cost_usd += cost_usd;
            state.usage.steps += 1;

            if let Err(reason) = gate.check_after_model_active(
                &state.usage,
                Utc::now().timestamp_millis(),
                state.suspended_ms,
            ) {
                return self
                    .trip_budget_exceeded(run_id, step_idx + 1, &reason, state.usage, replayed_count)
                    .await;
            }

            if response.tool_calls.is_empty() {
                let done_now = Utc::now().timestamp_millis();
                let done_key = compute_idempotency_key(
                    run_id,
                    step_idx + 1,
                    "RunCompleted",
                    &response.content,
                );
                self.emit_event(NewEvent {
                    run_id: run_id.to_string(),
                    step_index: step_idx + 1,
                    event_type: EventType::RunCompleted,
                    idempotency_key: done_key,
                    payload: EventPayload::RunCompleted {
                        final_output: response.content.clone(),
                    },
                    timestamp_ms: done_now,
                })
                .await?;
                self.store
                    .update_run_status(run_id, RunStatus::Completed, done_now)
                    .await?;
                return Ok(RunOutcome {
                    run_id: run_id.to_string(),
                    status: RunStatus::Completed,
                    final_output: Some(response.content),
                    pending_approval_id: None,
                    pending_tool: None,
                    budget_usage: state.usage,
                    steps_executed: state.usage.steps,
                    replayed_events: replayed_count,
                });
            }
        }
    }

    async fn execute_or_replay_tool(
        &self,
        run_id: &str,
        step_idx: u64,
        call: &ToolCall,
        state: &HydratedState,
        _gate: &BudgetGate,
    ) -> Result<()> {
        let canon = canonical_json(&json!({
            "call_id": call.id,
            "arguments": call.arguments,
        }));
        let tool_req_key =
            compute_idempotency_key(run_id, step_idx, &format!("req:{}", call.name), &canon);
        if self
            .store
            .find_by_idempotency_key(&tool_req_key)
            .await?
            .is_none()
        {
            self.emit_event(NewEvent {
                run_id: run_id.to_string(),
                step_index: step_idx,
                event_type: EventType::ToolRequested,
                idempotency_key: tool_req_key,
                payload: EventPayload::ToolRequested {
                    call_id: call.id.clone(),
                    tool_name: call.name.clone(),
                    arguments: call.arguments.clone(),
                },
                timestamp_ms: Utc::now().timestamp_millis(),
            })
            .await?;
        }

        // Strict idempotency check per TRD:
        // SHA256(run_id || step_index || tool_name || canonical_args)
        let tool_done_key = compute_idempotency_key(
            run_id,
            step_idx,
            &call.name,
            &canonical_json(&call.arguments),
        );

        if state.tool_outputs_by_key.contains_key(&tool_done_key)
            || self
                .store
                .find_by_idempotency_key(&tool_done_key)
                .await?
                .is_some()
        {
            return Ok(());
        }

        let exec_res = self
            .tools
            .execute(&ToolRequest {
                run_id: run_id.to_string(),
                step_index: step_idx,
                call_id: call.id.clone(),
                tool_name: call.name.clone(),
                arguments: call.arguments.clone(),
            })
            .await;

        let (output, is_error, duration_ms) = match exec_res {
            Ok(out) => (out.content, out.is_error, out.duration_ms),
            Err(err) => (format!("tool error: {err}"), true, 0),
        };

        self.record_tool_completed(run_id, step_idx, call, output, is_error, duration_ms)
            .await
    }

    async fn record_tool_completed(
        &self,
        run_id: &str,
        step_idx: u64,
        call: &ToolCall,
        output: String,
        is_error: bool,
        duration_ms: u64,
    ) -> Result<()> {
        let key = compute_idempotency_key(
            run_id,
            step_idx,
            &call.name,
            &canonical_json(&call.arguments),
        );
        self.emit_event(NewEvent {
            run_id: run_id.to_string(),
            step_index: step_idx,
            event_type: EventType::ToolCompleted,
            idempotency_key: key,
            payload: EventPayload::ToolCompleted {
                call_id: call.id.clone(),
                tool_name: call.name.clone(),
                output,
                is_error,
                duration_ms,
            },
            timestamp_ms: Utc::now().timestamp_millis(),
        })
        .await?;
        Ok(())
    }

    async fn trip_budget_exceeded(
        &self,
        run_id: &str,
        step_idx: u64,
        reason: &str,
        usage: BudgetUsage,
        replayed_events: usize,
    ) -> Result<RunOutcome> {
        warn!(run_id = %run_id, reason = %reason, "budget circuit breaker tripped");
        let now = Utc::now().timestamp_millis();
        let key = compute_idempotency_key(run_id, step_idx, "BudgetExceeded", reason);
        self.emit_event(NewEvent {
            run_id: run_id.to_string(),
            step_index: step_idx,
            event_type: EventType::BudgetExceeded,
            idempotency_key: key,
            payload: EventPayload::BudgetExceeded {
                reason: reason.to_string(),
            },
            timestamp_ms: now,
        })
        .await?;
        self.store
            .update_run_status(run_id, RunStatus::BudgetExceeded, now)
            .await?;

        Ok(RunOutcome {
            run_id: run_id.to_string(),
            status: RunStatus::BudgetExceeded,
            final_output: None,
            pending_approval_id: None,
            pending_tool: None,
            budget_usage: usage,
            steps_executed: usage.steps,
            replayed_events,
        })
    }

    async fn complete_with_retry(
        &self,
        run_id: &str,
        step_idx: u64,
        request: &ModelRequest,
        policy: &RetryPolicy,
    ) -> Result<ModelResponse> {
        let mut attempt = 0u32;
        let mut backoff_ms = policy.initial_backoff_ms.max(10);
        loop {
            let (delta_tx, mut delta_rx) = tokio::sync::mpsc::unbounded_channel();
            let stream_tx = self.stream_tx.clone();
            let rid = run_id.to_string();
            let fwd = tokio::spawn(async move {
                while let Some(delta) = delta_rx.recv().await {
                    let _ = stream_tx.send(KernelStreamEvent::TokenDelta {
                        run_id: rid.clone(),
                        step_index: step_idx,
                        delta,
                    });
                }
            });

            let res = self.model.complete_stream(request, delta_tx).await;
            let _ = fwd.await;

            match res {
                Ok(resp) => return Ok(resp),
                Err(err) => {
                    let msg = err.to_string().to_ascii_lowercase();
                    let is_transient = msg.contains("http 429")
                        || msg.contains("http 500")
                        || msg.contains("http 502")
                        || msg.contains("http 503")
                        || msg.contains("http 504")
                        || msg.contains("timeout")
                        || msg.contains("request failed")
                        || msg.contains("connection");

                    if !is_transient || attempt >= policy.max_retries {
                        return Err(err);
                    }
                    attempt += 1;
                    warn!(
                        attempt,
                        backoff_ms,
                        error = %err,
                        "transient model provider error; backing off before retry"
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(backoff_ms)).await;
                    backoff_ms = (backoff_ms * 2).min(policy.max_backoff_ms.max(backoff_ms));
                }
            }
        }
    }

    async fn load_or_hydrate_state(&self, run_id: &str) -> Result<HydratedState> {
        const SNAPSHOT_INTERVAL: usize = 10;

        if let Some((snap_event_id, snap_json)) = self.store.load_snapshot(run_id).await? {
            if let Ok(mut state) = serde_json::from_str::<HydratedState>(&snap_json) {
                let tail = self.store.get_events_after(run_id, snap_event_id).await?;
                if !tail.is_empty() {
                    for ev in &tail {
                        state.apply_event(ev);
                    }
                    if tail.len() >= SNAPSHOT_INTERVAL
                        || state.terminal_status.is_some()
                        || state.pending_approval.is_some()
                    {
                        let json = serde_json::to_string(&state)?;
                        self.store
                            .save_snapshot(
                                run_id,
                                state.last_event_id,
                                &json,
                                Utc::now().timestamp_millis(),
                            )
                            .await?;
                    }
                }
                return Ok(state);
            }
        }

        let events = self.store.get_events(run_id).await?;
        let state = Self::hydrate_events(&events)?;
        if state.last_event_id > 0 {
            let json = serde_json::to_string(&state)?;
            self.store
                .save_snapshot(
                    run_id,
                    state.last_event_id,
                    &json,
                    Utc::now().timestamp_millis(),
                )
                .await?;
        }
        Ok(state)
    }

    fn hydrate_events(events: &[EventRecord]) -> Result<HydratedState> {
        let mut state = HydratedState::default();
        for ev in events {
            state.apply_event(ev);
        }
        Ok(state)
    }
}

impl HydratedState {
    fn apply_event(&mut self, ev: &EventRecord) {
        self.last_event_id = self.last_event_id.max(ev.event_id);
        self.event_count += 1;
        match &ev.payload {
            EventPayload::RunStarted {
                agent_name: a,
                system_prompt: sp,
                user_prompt: up,
                model: m,
            } => {
                self.agent_name = a.clone();
                self.system_prompt = sp.clone();
                self.model = m.clone();
                if !sp.is_empty() {
                    self.messages.push(Message::system(sp.clone()));
                }
                self.messages.push(Message::user(up.clone()));
            }
            EventPayload::ModelRequested { .. } => {}
            EventPayload::ModelResponded { response, cost_usd } => {
                self.model_responses_by_key
                    .insert(ev.idempotency_key.clone(), (response.clone(), *cost_usd));
                self.usage.prompt_tokens += response.usage.prompt_tokens;
                self.usage.completion_tokens += response.usage.completion_tokens;
                self.usage.total_tokens += response.usage.total_tokens;
                self.usage.cost_usd += *cost_usd;
                self.usage.steps += 1;

                self.messages.push(Message::assistant(
                    response.content.clone(),
                    response.tool_calls.clone(),
                ));
                let tool_step = ev.step_index + 1;
                self.next_step_index = self.next_step_index.max(tool_step);
                for tc in &response.tool_calls {
                    self.active_tool_calls.push((tool_step, tc.clone()));
                }
            }
            EventPayload::ToolRequested { .. } => {}
            EventPayload::ToolCompleted {
                call_id,
                tool_name,
                output,
                is_error,
                duration_ms,
            } => {
                self.tool_outputs_by_key.insert(
                    ev.idempotency_key.clone(),
                    (output.clone(), *is_error, *duration_ms),
                );
                self.completed_call_ids.insert(call_id.clone());
                self.usage.tool_calls += 1;
                self.next_step_index = self.next_step_index.max(ev.step_index + 1);
                self.messages
                    .push(Message::tool_result(call_id, tool_name, output));
                if let Some((_, _, tc)) = &self.pending_approval {
                    if &tc.id == call_id {
                        self.pending_approval = None;
                    }
                }
            }
            EventPayload::HumanApprovalRequested {
                approval_id,
                call_id,
                tool_name,
                arguments,
            } => {
                self.last_suspension_started_ms = Some(ev.timestamp_ms);
                self.pending_approval = Some((
                    ev.step_index,
                    approval_id.clone(),
                    ToolCall {
                        id: call_id.clone(),
                        name: tool_name.clone(),
                        arguments: arguments.clone(),
                    },
                ));
            }
            EventPayload::HumanApprovalReceived {
                approval_id,
                decision,
            } => {
                if let Some(started) = self.last_suspension_started_ms.take() {
                    self.suspended_ms += (ev.timestamp_ms - started).max(0);
                }
                self.approvals_by_id
                    .insert(approval_id.clone(), decision.clone());
            }
            EventPayload::BudgetExceeded { .. } => {
                self.terminal_status = Some(RunStatus::BudgetExceeded);
            }
            EventPayload::RunCompleted { final_output: out } => {
                self.terminal_status = Some(RunStatus::Completed);
                self.final_output = Some(out.clone());
            }
            EventPayload::RunFailed { .. } => {
                self.terminal_status = Some(RunStatus::Failed);
            }
        }

        self.pending_tool_calls = self
            .active_tool_calls
            .iter()
            .filter(|(_, tc)| !self.completed_call_ids.contains(&tc.id))
            .cloned()
            .collect();
    }
}
