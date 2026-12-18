use crate::error::{CrucibleError, Result};
use crate::events::{EventRecord, ExportedRun, NewEvent, RunRecord};
use crate::types::{ModelRequest, ModelResponse, RunStatus, ToolDefinition, ToolOutput, ToolRequest};
use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::Arc;

/// Persistent append-only event log abstraction (`crucible-store` implements SQLite WAL).
#[async_trait]
pub trait EventStore: Send + Sync {
    async fn create_run(&self, run: &RunRecord) -> Result<()>;
    async fn update_run_status(
        &self,
        run_id: &str,
        status: RunStatus,
        updated_at_ms: i64,
    ) -> Result<()>;
    async fn get_run(&self, run_id: &str) -> Result<Option<RunRecord>>;
    async fn list_runs(&self, limit: usize) -> Result<Vec<RunRecord>>;
    async fn list_runs_by_status(&self, status: RunStatus, limit: usize) -> Result<Vec<RunRecord>> {
        let runs = self.list_runs(limit * 4).await?;
        Ok(runs
            .into_iter()
            .filter(|r| r.status == status)
            .take(limit)
            .collect())
    }
    async fn append_event(&self, event: NewEvent) -> Result<EventRecord>;
    async fn get_events(&self, run_id: &str) -> Result<Vec<EventRecord>>;
    async fn get_events_after(&self, run_id: &str, after_event_id: i64) -> Result<Vec<EventRecord>> {
        let all = self.get_events(run_id).await?;
        Ok(all
            .into_iter()
            .filter(|e| e.event_id > after_event_id)
            .collect())
    }
    async fn save_snapshot(
        &self,
        _run_id: &str,
        _last_event_id: i64,
        _state_json: &str,
        _updated_at_ms: i64,
    ) -> Result<()> {
        Ok(())
    }
    async fn load_snapshot(&self, _run_id: &str) -> Result<Option<(i64, String)>> {
        Ok(None)
    }
    async fn find_by_idempotency_key(&self, idempotency_key: &str) -> Result<Option<EventRecord>>;
    async fn export_run(&self, run_id: &str) -> Result<ExportedRun>;
    async fn import_run(&self, exported: &ExportedRun) -> Result<()>;
}

/// Unified LLM inference provider interface.
#[async_trait]
pub trait ModelProvider: Send + Sync {
    fn name(&self) -> &str;
    async fn complete(&self, request: &ModelRequest) -> Result<ModelResponse>;

    /// Streams incremental text deltas as they arrive, returning the final `ModelResponse`.
    /// Providers without native streaming inherit this default fallback.
    async fn complete_stream(
        &self,
        request: &ModelRequest,
        on_delta: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Result<ModelResponse> {
        let resp = self.complete(request).await?;
        if !resp.content.is_empty() {
            let _ = on_delta.send(resp.content.clone());
        }
        Ok(resp)
    }
}

/// Sandboxed or local tool execution backend.
#[async_trait]
pub trait ToolExecutor: Send + Sync {
    fn list_tools(&self) -> Vec<ToolDefinition>;
    async fn execute(&self, request: &ToolRequest) -> Result<ToolOutput>;
}

/// Simple no-op tool executor for runs without tools.
pub struct EmptyToolExecutor;

#[async_trait]
impl ToolExecutor for EmptyToolExecutor {
    fn list_tools(&self) -> Vec<ToolDefinition> {
        Vec::new()
    }

    async fn execute(&self, request: &ToolRequest) -> Result<ToolOutput> {
        Ok(ToolOutput {
            content: format!("unknown tool: {}", request.tool_name),
            is_error: true,
            duration_ms: 0,
        })
    }
}

/// Composes multiple `ToolExecutor` backends (e.g., WASI/subprocess manifest + MCP clients)
/// with an O(1) precomputed tool-name lookup table.
pub struct CompositeToolExecutor {
    executors: Vec<Arc<dyn ToolExecutor>>,
    definitions: Vec<ToolDefinition>,
    tool_index: HashMap<String, usize>,
}

impl CompositeToolExecutor {
    pub fn new(executors: Vec<Arc<dyn ToolExecutor>>) -> Self {
        let mut definitions = Vec::new();
        let mut tool_index = HashMap::new();
        for (idx, exec) in executors.iter().enumerate() {
            for def in exec.list_tools() {
                tool_index.entry(def.name.clone()).or_insert(idx);
                definitions.push(def);
            }
        }
        Self {
            executors,
            definitions,
            tool_index,
        }
    }
}

#[async_trait]
impl ToolExecutor for CompositeToolExecutor {
    fn list_tools(&self) -> Vec<ToolDefinition> {
        self.definitions.clone()
    }

    async fn execute(&self, request: &ToolRequest) -> Result<ToolOutput> {
        if let Some(&idx) = self.tool_index.get(&request.tool_name) {
            return self.executors[idx].execute(request).await;
        }
        for exec in &self.executors {
            if exec
                .list_tools()
                .iter()
                .any(|t| t.name == request.tool_name)
            {
                return exec.execute(request).await;
            }
        }
        Err(CrucibleError::CapabilityDenied {
            tool: request.tool_name.clone(),
            reason: "tool not registered in any sandbox or MCP executor".to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct DummyExec(&'static str);

    #[async_trait]
    impl ToolExecutor for DummyExec {
        fn list_tools(&self) -> Vec<ToolDefinition> {
            vec![ToolDefinition {
                name: self.0.to_string(),
                description: "dummy".into(),
                parameters: json!({"type": "object"}),
                requires_approval: false,
            }]
        }

        async fn execute(&self, request: &ToolRequest) -> Result<ToolOutput> {
            Ok(ToolOutput {
                content: format!("{}:{}", self.0, request.tool_name),
                is_error: false,
                duration_ms: 0,
            })
        }
    }

    #[tokio::test]
    async fn composite_executor_routes_indexed_tools_and_denies_unknown() {
        let comp = CompositeToolExecutor::new(vec![
            Arc::new(DummyExec("alpha")),
            Arc::new(DummyExec("beta")),
        ]);
        assert_eq!(comp.list_tools().len(), 2);

        let out = comp
            .execute(&ToolRequest {
                run_id: "r".into(),
                step_index: 1,
                call_id: "c1".into(),
                tool_name: "beta".into(),
                arguments: json!({}),
            })
            .await
            .unwrap();
        assert_eq!(out.content, "beta:beta");

        let denied = comp
            .execute(&ToolRequest {
                run_id: "r".into(),
                step_index: 1,
                call_id: "c2".into(),
                tool_name: "unknown".into(),
                arguments: json!({}),
            })
            .await;
        assert!(matches!(denied, Err(CrucibleError::CapabilityDenied { .. })));
    }
}
