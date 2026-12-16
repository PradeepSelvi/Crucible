use criterion::{criterion_group, criterion_main, Criterion};
use crucible_core::{
    compute_idempotency_key, AgentConfig, BudgetConfig, EmptyToolExecutor, EventPayload,
    EventStore, EventType, ExecutionEngine, NewEvent, RunRecord, RunStatus, ToolCall,
};
use crucible_llm::ScriptedModelProvider;
use crucible_store::SqliteEventStore;
use serde_json::json;
use std::sync::Arc;

fn bench_wal_commit_and_replay(c: &mut Criterion) {
    let rt = tokio::runtime::Runtime::new().unwrap();

    c.bench_function("sqlite_wal_event_commit", |b| {
        let dir = tempfile::tempdir().unwrap();
        let store = SqliteEventStore::open(dir.path().join("bench.db")).unwrap();
        let now = chrono::Utc::now().timestamp_millis();
        rt.block_on(async {
            store
                .create_run(&RunRecord {
                    run_id: "bench-run".into(),
                    agent_name: "bench".into(),
                    status: RunStatus::Running,
                    created_at: now,
                    updated_at: now,
                    budget: BudgetConfig::default(),
                })
                .await
                .unwrap();
        });
        let mut idx = 0u64;
        b.iter(|| {
            idx += 1;
            rt.block_on(async {
                store
                    .append_event(NewEvent {
                        run_id: "bench-run".into(),
                        step_index: idx,
                        event_type: EventType::ToolRequested,
                        idempotency_key: compute_idempotency_key(
                            "bench-run",
                            idx,
                            "bench",
                            "{}",
                        ),
                        payload: EventPayload::ToolRequested {
                            call_id: format!("c_{idx}"),
                            tool_name: "bench".into(),
                            arguments: json!({}),
                        },
                        timestamp_ms: now,
                    })
                    .await
                    .unwrap();
            });
        });
    });

    c.bench_function("offline_replay_20_steps", |b| {
        let store = Arc::new(SqliteEventStore::open_in_memory().unwrap());
        let mut responses = Vec::new();
        for i in 0..10 {
            responses.push(Ok(ScriptedModelProvider::tool_response(
                "gpt-4o-mini",
                vec![ToolCall {
                    id: format!("c_{i}"),
                    name: "noop".into(),
                    arguments: json!({"step": i}),
                }],
            )));
        }
        responses.push(Ok(ScriptedModelProvider::text_response("gpt-4o-mini", "done")));
        let model = Arc::new(ScriptedModelProvider::new("s", responses));
        let engine = ExecutionEngine::new(store.clone(), model, Arc::new(EmptyToolExecutor));

        let run_id = rt.block_on(async {
            engine
                .start_run(&AgentConfig::default(), "bench")
                .await
                .unwrap()
                .run_id
        });

        let offline = Arc::new(ScriptedModelProvider::new("offline", vec![]));
        let replay_engine = ExecutionEngine::new(store, offline, Arc::new(EmptyToolExecutor));

        b.iter(|| {
            rt.block_on(async {
                let out = replay_engine.replay_run(&run_id, None, None, None).await.unwrap();
                assert_eq!(out.status, RunStatus::Completed);
            });
        });
    });
}

criterion_group!(benches, bench_wal_commit_and_replay);
criterion_main!(benches);
