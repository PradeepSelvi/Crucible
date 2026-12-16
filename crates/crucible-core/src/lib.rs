pub mod budget;
pub mod engine;
pub mod error;
pub mod events;
pub mod traits;
pub mod types;

pub use budget::{estimate_cost_usd, BudgetGate};
pub use engine::{
    AgentConfig, ExecutionEngine, KernelStreamEvent, ReplayOutcome, RetryPolicy, RunOutcome,
};
pub use error::{CrucibleError, Result};
pub use events::{
    canonical_json, compute_idempotency_key, EventPayload, EventRecord, EventType, ExportedRun,
    NewEvent, RunRecord,
};
pub use traits::{CompositeToolExecutor, EmptyToolExecutor, EventStore, ModelProvider, ToolExecutor};
pub use types::{
    BudgetConfig, BudgetUsage, HumanApprovalDecision, Message, ModelRequest, ModelResponse, Role,
    RunStatus, StepTag, TokenUsage, ToolCall, ToolDefinition, ToolOutput, ToolRequest,
};
