use async_trait::async_trait;
use crucible_core::{
    compute_idempotency_key, AgentConfig, BudgetConfig, EventPayload, EventType,
    ExecutionEngine, NewEvent, RunRecord, RunStatus, ToolCall, ToolDefinition, ToolExecutor,
    ToolOutput, ToolRequest,
};
use crucible_llm::ScriptedModelProvider;
use crucible_store::SqliteEventStore;
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct CountingToolExecutor {
    calls: AtomicUsize,
}

impl CountingToolExecutor {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }

    fn count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl ToolExecutor for CountingToolExecutor {
    fn list_tools(&self) -> Vec<ToolDefinition> {
        vec![ToolDefinition {
            name: "charge_card".to_string(),
            description: "Non-idempotent side-effecting tool".to_string(),
            parameters: json!({"type": "object"}),
            requires_approval: false,
        }]
    }

    async fn execute(&self, request: &ToolRequest) -> crucible_core::Result<ToolOutput> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(ToolOutput {
            content: format!("charged {}", request.arguments),
            is_error: false,
            duration_ms: 1,
        })
    }
}

#[tokio::test]
async fn crash_recovery_never_duplicates_committed_llm_or_tool_steps() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("wal.db");

    // 1. Simulate a crashed run where step 0 LLM call + step 1 tool call committed,
    //    and the process was killed before step 2 LLM call.
    let run_id = "crashed-run-001";
    {
        let store = SqliteEventStore::open(&db_path).unwrap();
        let now = chrono::Utc::now().timestamp_millis();
        store
            .create_run(&RunRecord {
                run_id: run_id.to_string(),
                agent_name: "billing-agent".to_string(),
                status: RunStatus::Running,
                created_at: now,
                updated_at: now,
                budget: BudgetConfig::default(),
            })
            .await
            .unwrap();

        use crucible_core::EventStore;
        store
            .append_event(NewEvent {
                run_id: run_id.to_string(),
                step_index: 0,
                event_type: EventType::RunStarted,
                idempotency_key: compute_idempotency_key(run_id, 0, "RunStarted", "{}"),
                payload: EventPayload::RunStarted {
                    agent_name: "billing-agent".into(),
                    system_prompt: "Charge carefully".into(),
                    user_prompt: "Charge user 42".into(),
                    model: "gpt-4o-mini".into(),
                },
                timestamp_ms: 1001,
            })
            .await
            .unwrap();

        let tc = ToolCall {
            id: "call_1".into(),
            name: "charge_card".into(),
            arguments: json!({"amount": 50}),
        };
        let resp0 = ScriptedModelProvider::tool_response("gpt-4o-mini", vec![tc.clone()]);
        store
            .append_event(NewEvent {
                run_id: run_id.to_string(),
                step_index: 0,
                event_type: EventType::ModelResponded,
                idempotency_key: compute_idempotency_key(run_id, 0, "ModelResponded", "gpt-4o-mini"),
                payload: EventPayload::ModelResponded {
                    response: resp0,
                    cost_usd: 0.0002,
                },
                timestamp_ms: 1002,
            })
            .await
            .unwrap();

        // Step 1 tool already committed before crash
        store
            .append_event(NewEvent {
                run_id: run_id.to_string(),
                step_index: 1,
                event_type: EventType::ToolCompleted,
                idempotency_key: compute_idempotency_key(
                    run_id,
                    1,
                    "charge_card",
                    r#"{"amount":50}"#,
                ),
                payload: EventPayload::ToolCompleted {
                    call_id: "call_1".into(),
                    tool_name: "charge_card".into(),
                    output: "charged {\"amount\":50}".into(),
                    is_error: false,
                    duration_ms: 2,
                },
                timestamp_ms: 1003,
            })
            .await
            .unwrap();
    }

    // 2. Restart a fresh store & engine and resume. Only the final LLM step should run!
    let store = Arc::new(SqliteEventStore::open(&db_path).unwrap());
    let model = Arc::new(ScriptedModelProvider::new(
        "scripted",
        vec![Ok(ScriptedModelProvider::text_response(
            "gpt-4o-mini",
            "Successfully charged $50 once.",
        ))],
    ));
    let tools = Arc::new(CountingToolExecutor::new());
    let engine = ExecutionEngine::new(store.clone(), model.clone(), tools.clone());

    let outcome = engine.resume_run(run_id, None).await.unwrap();
    assert_eq!(outcome.status, RunStatus::Completed);
    assert_eq!(
        outcome.final_output.as_deref(),
        Some("Successfully charged $50 once.")
    );
    // Crucial assertions: prior LLM step and prior side-effecting tool were NOT re-run!
    assert_eq!(model.call_count(), 1);
    assert_eq!(tools.count(), 0);
}

#[tokio::test]
async fn offline_replay_20_steps_under_100ms_and_fork_at() {
    let store = Arc::new(SqliteEventStore::open_in_memory().unwrap());

    // Build a 20-step scripted conversation (10 tool calls + 11 model turns = 21 steps)
    let mut responses = Vec::new();
    for i in 0..10 {
        responses.push(Ok(ScriptedModelProvider::tool_response(
            "gpt-4o-mini",
            vec![ToolCall {
                id: format!("call_{i}"),
                name: "charge_card".into(),
                arguments: json!({"step": i}),
            }],
        )));
    }
    responses.push(Ok(ScriptedModelProvider::text_response(
        "gpt-4o-mini",
        "All 10 tool steps done.",
    )));

    let model = Arc::new(ScriptedModelProvider::new("scripted", responses));
    let tools = Arc::new(CountingToolExecutor::new());
    let engine = ExecutionEngine::new(store.clone(), model.clone(), tools.clone());

    let cfg = AgentConfig {
        agent_name: "replay-bench".into(),
        system_prompt: "Original system prompt".into(),
        model: "gpt-4o-mini".into(),
        budget: BudgetConfig {
            max_steps: Some(30),
            max_tool_calls: Some(30),
            ..Default::default()
        },
        ..Default::default()
    };

    let run = engine.start_run(&cfg, "Execute 10 steps").await.unwrap();
    assert_eq!(run.status, RunStatus::Completed);
    assert_eq!(tools.count(), 10);

    // Offline replay with ZERO remaining responses in provider!
    let offline_model = Arc::new(ScriptedModelProvider::new("offline", vec![]));
    let offline_tools = Arc::new(CountingToolExecutor::new());
    let replay_engine =
        ExecutionEngine::new(store.clone(), offline_model.clone(), offline_tools.clone());

    let replay = replay_engine
        .replay_run(&run.run_id, None, None, None)
        .await
        .unwrap();
    assert_eq!(replay.status, RunStatus::Completed);
    assert_eq!(replay.final_output.as_deref(), Some("All 10 tool steps done."));
    assert_eq!(offline_model.call_count(), 0);
    assert_eq!(offline_tools.count(), 0);
    assert!(
        replay.elapsed_ms < 100,
        "20-step offline replay took {}ms (target <100ms)",
        replay.elapsed_ms
    );

    // Fork at step 4 with a modified system prompt and live model continuation
    let fork_model = Arc::new(ScriptedModelProvider::new(
        "fork-live",
        vec![Ok(ScriptedModelProvider::text_response(
            "gpt-4o-mini",
            "Forked conclusion at step 4.",
        ))],
    ));
    let fork_engine = ExecutionEngine::new(store.clone(), fork_model.clone(), offline_tools);
    let forked = fork_engine
        .replay_run(
            &run.run_id,
            Some(4),
            Some("Updated forked system prompt".into()),
            None,
        )
        .await
        .unwrap();
    assert_ne!(forked.executed_run_id, run.run_id);
    assert_eq!(forked.status, RunStatus::Completed);
    assert_eq!(
        forked.final_output.as_deref(),
        Some("Forked conclusion at step 4.")
    );
    let recorded_req = &fork_model.recorded_calls()[0];
    assert_eq!(recorded_req.messages[0].content, "Updated forked system prompt");
}

#[tokio::test]
async fn budget_circuit_breaker_halts_cleanly() {
    let store = Arc::new(SqliteEventStore::open_in_memory().unwrap());
    let model = Arc::new(ScriptedModelProvider::new(
        "scripted",
        vec![
            Ok(ScriptedModelProvider::tool_response(
                "gpt-4o-mini",
                vec![ToolCall {
                    id: "c1".into(),
                    name: "charge_card".into(),
                    arguments: json!({"n": 1}),
                }],
            )),
            Ok(ScriptedModelProvider::text_response("gpt-4o-mini", "never reached")),
        ],
    ));
    let tools = Arc::new(CountingToolExecutor::new());
    let engine = ExecutionEngine::new(store, model, tools);

    let cfg = AgentConfig {
        budget: BudgetConfig {
            max_tokens: Some(35), // step 0 uses 40 tokens -> trips immediately after step 0
            ..Default::default()
        },
        ..Default::default()
    };

    let outcome = engine.start_run(&cfg, "Spend too much").await.unwrap();
    assert_eq!(outcome.status, RunStatus::BudgetExceeded);
}

#[tokio::test]
async fn transient_llm_errors_retry_with_backoff_and_persist_snapshot() {
    use crucible_core::{EventStore, RetryPolicy};

    let store = Arc::new(SqliteEventStore::open_in_memory().unwrap());
    let model = Arc::new(ScriptedModelProvider::new(
        "flaky",
        vec![
            Err("HTTP 429: rate limit exceeded".into()),
            Err("HTTP 503: upstream unavailable".into()),
            Ok(ScriptedModelProvider::text_response(
                "gpt-4o-mini",
                "Succeeded on third attempt.",
            )),
        ],
    ));
    let engine = ExecutionEngine::new(store.clone(), model.clone(), Arc::new(CountingToolExecutor::new()));

    let cfg = AgentConfig {
        retry_policy: RetryPolicy {
            max_retries: 3,
            initial_backoff_ms: 10,
            max_backoff_ms: 25,
        },
        ..Default::default()
    };

    let outcome = engine.start_run(&cfg, "Retry please").await.unwrap();
    assert_eq!(outcome.status, RunStatus::Completed);
    assert_eq!(outcome.final_output.as_deref(), Some("Succeeded on third attempt."));
    assert_eq!(model.call_count(), 3);

    // Snapshot checkpoint was persisted for the run
    let snap = store.load_snapshot(&outcome.run_id).await.unwrap();
    assert!(snap.is_some());
}

#[tokio::test]
async fn hitl_suspended_duration_does_not_trip_active_wall_clock_budget() {
    use crucible_core::{EventStore, HumanApprovalDecision};

    let store = Arc::new(SqliteEventStore::open_in_memory().unwrap());
    let run_id = "hitl-long-parked";
    let ten_hours_ago = chrono::Utc::now().timestamp_millis() - 36_000_000;

    store
        .create_run(&RunRecord {
            run_id: run_id.into(),
            agent_name: "ops-agent".into(),
            status: RunStatus::Suspended,
            created_at: ten_hours_ago,
            updated_at: ten_hours_ago,
            budget: BudgetConfig {
                max_duration_ms: Some(10_000), // 10s active limit
                ..Default::default()
            },
        })
        .await
        .unwrap();

    store
        .append_event(NewEvent {
            run_id: run_id.into(),
            step_index: 0,
            event_type: EventType::RunStarted,
            idempotency_key: compute_idempotency_key(run_id, 0, "RunStarted", "{}"),
            payload: EventPayload::RunStarted {
                agent_name: "ops-agent".into(),
                system_prompt: "sys".into(),
                user_prompt: "deploy".into(),
                model: "gpt-4o-mini".into(),
            },
            timestamp_ms: ten_hours_ago,
        })
        .await
        .unwrap();

    let tc = ToolCall {
        id: "call_1".into(),
        name: "charge_card".into(),
        arguments: json!({"amount": 10}),
    };
    store
        .append_event(NewEvent {
            run_id: run_id.into(),
            step_index: 0,
            event_type: EventType::ModelResponded,
            idempotency_key: compute_idempotency_key(run_id, 0, "ModelResponded", "gpt-4o-mini"),
            payload: EventPayload::ModelResponded {
                response: ScriptedModelProvider::tool_response("gpt-4o-mini", vec![tc.clone()]),
                cost_usd: 0.0002,
            },
            timestamp_ms: ten_hours_ago + 100,
        })
        .await
        .unwrap();

    let approval_id = "appr-1-call_1";
    store
        .append_event(NewEvent {
            run_id: run_id.into(),
            step_index: 1,
            event_type: EventType::HumanApprovalRequested,
            idempotency_key: compute_idempotency_key(
                run_id,
                1,
                "HumanApprovalRequested",
                approval_id,
            ),
            payload: EventPayload::HumanApprovalRequested {
                approval_id: approval_id.into(),
                call_id: "call_1".into(),
                tool_name: "charge_card".into(),
                arguments: json!({"amount": 10}),
            },
            timestamp_ms: ten_hours_ago + 200,
        })
        .await
        .unwrap();

    let model = Arc::new(ScriptedModelProvider::new(
        "s",
        vec![Ok(ScriptedModelProvider::text_response("gpt-4o-mini", "Resumed after 10h!"))],
    ));
    let engine = ExecutionEngine::new(store, model, Arc::new(CountingToolExecutor::new()));

    engine
        .submit_approval(
            run_id,
            approval_id,
            HumanApprovalDecision::Approved {
                reviewer: Some("oncall".into()),
                note: None,
            },
        )
        .await
        .unwrap();

    let out = engine.resume_run(run_id, None).await.unwrap();
    assert_eq!(out.status, RunStatus::Completed);
    assert_eq!(out.final_output.as_deref(), Some("Resumed after 10h!"));
}
