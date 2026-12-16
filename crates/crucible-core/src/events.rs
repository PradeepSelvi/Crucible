use crate::types::{
    BudgetConfig, HumanApprovalDecision, ModelRequest, ModelResponse, RunStatus,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

/// Event types persisted in the append-only WAL (`events` table).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EventType {
    RunStarted,
    ModelRequested,
    ModelResponded,
    ToolRequested,
    ToolCompleted,
    HumanApprovalRequested,
    HumanApprovalReceived,
    BudgetExceeded,
    RunCompleted,
    RunFailed,
}

impl EventType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::RunStarted => "RunStarted",
            Self::ModelRequested => "ModelRequested",
            Self::ModelResponded => "ModelResponded",
            Self::ToolRequested => "ToolRequested",
            Self::ToolCompleted => "ToolCompleted",
            Self::HumanApprovalRequested => "HumanApprovalRequested",
            Self::HumanApprovalReceived => "HumanApprovalReceived",
            Self::BudgetExceeded => "BudgetExceeded",
            Self::RunCompleted => "RunCompleted",
            Self::RunFailed => "RunFailed",
        }
    }

    pub fn from_str_value(s: &str) -> Option<Self> {
        match s {
            "RunStarted" => Some(Self::RunStarted),
            "ModelRequested" => Some(Self::ModelRequested),
            "ModelResponded" => Some(Self::ModelResponded),
            "ToolRequested" => Some(Self::ToolRequested),
            "ToolCompleted" => Some(Self::ToolCompleted),
            "HumanApprovalRequested" => Some(Self::HumanApprovalRequested),
            "HumanApprovalReceived" => Some(Self::HumanApprovalReceived),
            "BudgetExceeded" => Some(Self::BudgetExceeded),
            "RunCompleted" => Some(Self::RunCompleted),
            "RunFailed" => Some(Self::RunFailed),
            _ => None,
        }
    }
}

/// Strongly typed payload stored as `payload_json` in the `events` table.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EventPayload {
    RunStarted {
        agent_name: String,
        system_prompt: String,
        user_prompt: String,
        model: String,
    },
    ModelRequested {
        request: ModelRequest,
    },
    ModelResponded {
        response: ModelResponse,
        cost_usd: f64,
    },
    ToolRequested {
        call_id: String,
        tool_name: String,
        arguments: Value,
    },
    ToolCompleted {
        call_id: String,
        tool_name: String,
        output: String,
        is_error: bool,
        duration_ms: u64,
    },
    HumanApprovalRequested {
        approval_id: String,
        call_id: String,
        tool_name: String,
        arguments: Value,
    },
    HumanApprovalReceived {
        approval_id: String,
        decision: HumanApprovalDecision,
    },
    BudgetExceeded {
        reason: String,
    },
    RunCompleted {
        final_output: String,
    },
    RunFailed {
        error: String,
    },
}

/// Metadata row from the `runs` table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRecord {
    pub run_id: String,
    pub agent_name: String,
    pub status: RunStatus,
    pub created_at: i64,
    pub updated_at: i64,
    pub budget: BudgetConfig,
}

/// Event ready to be appended to the `events` table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewEvent {
    pub run_id: String,
    pub step_index: u64,
    pub event_type: EventType,
    pub idempotency_key: String,
    pub payload: EventPayload,
    pub timestamp_ms: i64,
}

/// Persisted row from the `events` table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventRecord {
    pub event_id: i64,
    pub run_id: String,
    pub step_index: u64,
    pub event_type: EventType,
    pub idempotency_key: String,
    pub payload: EventPayload,
    pub timestamp_ms: i64,
}

/// Self-contained portable export of a run and its full WAL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportedRun {
    pub run: RunRecord,
    pub events: Vec<EventRecord>,
}

/// Produces a deterministic JSON string with recursively sorted object keys.
pub fn canonical_json(value: &Value) -> String {
    let normalized = sort_value(value);
    serde_json::to_string(&normalized).unwrap_or_else(|_| "null".to_string())
}

fn sort_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.cmp(b));
            let mut sorted = Map::new();
            for (k, v) in entries {
                sorted.insert(k.clone(), sort_value(v));
            }
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.iter().map(sort_value).collect()),
        other => other.clone(),
    }
}

/// Computes `SHA256(run_id || step_index || name || canonical_args)`.
pub fn compute_idempotency_key(
    run_id: &str,
    step_index: u64,
    name: &str,
    canonical_args: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(run_id.as_bytes());
    hasher.update(b"|");
    hasher.update(step_index.to_string().as_bytes());
    hasher.update(b"|");
    hasher.update(name.as_bytes());
    hasher.update(b"|");
    hasher.update(canonical_args.as_bytes());
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_json_sorts_nested_keys_deterministically() {
        let a = json!({"b": 1, "a": {"z": true, "m": [3, 2, 1]}});
        let b = json!({"a": {"m": [3, 2, 1], "z": true}, "b": 1});
        assert_eq!(canonical_json(&a), canonical_json(&b));
    }

    #[test]
    fn idempotency_key_is_stable_across_key_order() {
        let k1 = compute_idempotency_key(
            "run-1",
            3,
            "write_file",
            &canonical_json(&json!({"path": "/tmp/a", "content": "hi"})),
        );
        let k2 = compute_idempotency_key(
            "run-1",
            3,
            "write_file",
            &canonical_json(&json!({"content": "hi", "path": "/tmp/a"})),
        );
        assert_eq!(k1, k2);
        assert_eq!(k1.len(), 64);
    }
}
