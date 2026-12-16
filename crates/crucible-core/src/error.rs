use thiserror::Error;

/// Unified error type for the Crucible execution kernel.
#[derive(Debug, Error)]
pub enum CrucibleError {
    #[error("run not found: {0}")]
    RunNotFound(String),

    #[error("invalid state transition for run {run_id}: {reason}")]
    InvalidState { run_id: String, reason: String },

    #[error("budget exceeded: {reason}")]
    BudgetExceeded { reason: String },

    #[error("model provider error ({provider}): {message}")]
    ModelProvider { provider: String, message: String },

    #[error("tool execution error ({tool}): {message}")]
    ToolExecution { tool: String, message: String },

    #[error("capability denied for tool {tool}: {reason}")]
    CapabilityDenied { tool: String, reason: String },

    #[error("replay divergence at step {step}: {reason}")]
    ReplayDivergence { step: u64, reason: String },

    #[error("store error: {0}")]
    Store(String),

    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("configuration error: {0}")]
    Config(String),
}

pub type Result<T> = std::result::Result<T, CrucibleError>;
