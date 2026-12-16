use crate::types::{BudgetConfig, BudgetUsage};

/// Synchronous circuit-breaker evaluator checked before every model and tool call.
#[derive(Debug, Clone)]
pub struct BudgetGate {
    config: BudgetConfig,
    started_at_ms: i64,
}

impl BudgetGate {
    pub fn new(config: BudgetConfig, started_at_ms: i64) -> Self {
        Self {
            config,
            started_at_ms,
        }
    }

    /// Checks whether invoking another step / model request is permitted.
    pub fn check_before_model(&self, usage: &BudgetUsage, now_ms: i64) -> Result<(), String> {
        self.check_common(usage, now_ms)
    }

    /// Checks whether invoking a tool call is permitted.
    pub fn check_before_tool(&self, usage: &BudgetUsage, now_ms: i64) -> Result<(), String> {
        self.check_common(usage, now_ms)?;
        if let Some(max_tools) = self.config.max_tool_calls {
            if usage.tool_calls >= max_tools {
                return Err(format!(
                    "tool call limit reached ({}/{})",
                    usage.tool_calls, max_tools
                ));
            }
        }
        Ok(())
    }

    /// Checks post-response consumption after recording tokens and cost.
    pub fn check_after_model(&self, usage: &BudgetUsage, now_ms: i64) -> Result<(), String> {
        if let Some(max_tokens) = self.config.max_tokens {
            if usage.total_tokens > max_tokens {
                return Err(format!(
                    "token budget exceeded ({}/{})",
                    usage.total_tokens, max_tokens
                ));
            }
        }
        if let Some(max_cost) = self.config.max_cost_usd {
            if usage.cost_usd > max_cost {
                return Err(format!(
                    "cost budget exceeded (${:.6}/${:.6})",
                    usage.cost_usd, max_cost
                ));
            }
        }
        self.check_elapsed(now_ms)
    }

    fn check_common(&self, usage: &BudgetUsage, now_ms: i64) -> Result<(), String> {
        if let Some(max_steps) = self.config.max_steps {
            if usage.steps >= max_steps {
                return Err(format!("step limit reached ({}/{})", usage.steps, max_steps));
            }
        }
        if let Some(max_tokens) = self.config.max_tokens {
            if usage.total_tokens >= max_tokens {
                return Err(format!(
                    "token budget exhausted ({}/{})",
                    usage.total_tokens, max_tokens
                ));
            }
        }
        if let Some(max_cost) = self.config.max_cost_usd {
            if usage.cost_usd >= max_cost {
                return Err(format!(
                    "cost budget exhausted (${:.6}/${:.6})",
                    usage.cost_usd, max_cost
                ));
            }
        }
        self.check_elapsed(now_ms)
    }

    fn check_elapsed(&self, now_ms: i64) -> Result<(), String> {
        if let Some(max_duration_ms) = self.config.max_duration_ms {
            let elapsed = (now_ms - self.started_at_ms).max(0) as u64;
            if elapsed >= max_duration_ms {
                return Err(format!(
                    "wall-clock duration limit reached ({}ms/{}ms)",
                    elapsed, max_duration_ms
                ));
            }
        }
        Ok(())
    }
}

/// Estimates USD cost per 1M tokens for common frontier and local models.
pub fn estimate_cost_usd(model: &str, prompt_tokens: u64, completion_tokens: u64) -> f64 {
    let lower = model.to_ascii_lowercase();
    let (in_per_m, out_per_m) = if lower.contains("gpt-4o-mini") {
        (0.15, 0.60)
    } else if lower.contains("gpt-4o") || lower.contains("gpt-4.1") {
        (2.50, 10.00)
    } else if lower.contains("o3-mini") || lower.contains("o1-mini") {
        (1.10, 4.40)
    } else if lower.contains("claude-3-5-haiku") || lower.contains("claude-haiku") {
        (0.80, 4.00)
    } else if lower.contains("claude") && lower.contains("opus") {
        (15.00, 75.00)
    } else if lower.contains("claude") {
        (3.00, 15.00)
    } else if lower.contains("ollama")
        || lower.contains("llama")
        || lower.contains("qwen")
        || lower.contains("mistral")
        || lower.contains("local")
    {
        (0.0, 0.0)
    } else {
        (1.00, 3.00)
    };

    (prompt_tokens as f64 * in_per_m + completion_tokens as f64 * out_per_m) / 1_000_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_gate_trips_on_tokens_and_cost() {
        let cfg = BudgetConfig {
            max_tokens: Some(100),
            max_cost_usd: Some(0.01),
            max_steps: Some(5),
            max_tool_calls: Some(2),
            max_duration_ms: Some(10_000),
        };
        let gate = BudgetGate::new(cfg, 1000);
        let mut usage = BudgetUsage::default();
        assert!(gate.check_before_model(&usage, 1100).is_ok());
        usage.total_tokens = 100;
        assert!(gate.check_before_model(&usage, 1100).is_err());
    }
}
