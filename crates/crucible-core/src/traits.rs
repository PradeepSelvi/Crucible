use crate::error::Result;
use crate::events::{EventRecord, ExportedRun, NewEvent, RunRecord};
use crate::types::{ModelRequest, ModelResponse, RunStatus, ToolDefinition, ToolOutput, ToolRequest};
use async_trait::async_trait;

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
    async fn append_event(&self, event: NewEvent) -> Result<EventRecord>;
    async fn get_events(&self, run_id: &str) -> Result<Vec<EventRecord>>;
    async fn find_by_idempotency_key(&self, idempotency_key: &str) -> Result<Option<EventRecord>>;
    async fn export_run(&self, run_id: &str) -> Result<ExportedRun>;
    async fn import_run(&self, exported: &ExportedRun) -> Result<()>;
}

/// Unified LLM inference provider interface.
#[async_trait]
pub trait ModelProvider: Send + Sync {
    fn name(&self) -> &str;
    async fn complete(&self, request: &ModelRequest) -> Result<ModelResponse>;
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
