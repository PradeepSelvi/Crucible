use async_trait::async_trait;
use crucible_core::{
    estimate_cost_usd, CrucibleError, ModelProvider, ModelRequest, ModelResponse, Result, Role,
    TokenUsage, ToolCall,
};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};

/// Anthropic `/v1/messages` client.
#[derive(Clone)]
pub struct AnthropicProvider {
    base_url: String,
    api_key: String,
    client: Client,
}

impl AnthropicProvider {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::with_base_url("https://api.anthropic.com", api_key)
    }

    pub fn with_base_url(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            client: Client::new(),
        }
    }
}

#[derive(Deserialize)]
struct AnthropicResponse {
    model: Option<String>,
    content: Vec<AnthropicBlock>,
    usage: Option<AnthropicUsage>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicBlock {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct AnthropicUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
}

#[async_trait]
impl ModelProvider for AnthropicProvider {
    fn name(&self) -> &str {
        "anthropic"
    }

    async fn complete(&self, request: &ModelRequest) -> Result<ModelResponse> {
        let mut system_parts = Vec::new();
        let mut messages = Vec::new();

        for msg in &request.messages {
            match msg.role {
                Role::System => system_parts.push(msg.content.clone()),
                Role::User => messages.push(json!({"role": "user", "content": msg.content})),
                Role::Assistant => {
                    if msg.tool_calls.is_empty() {
                        messages.push(json!({"role": "assistant", "content": msg.content}));
                    } else {
                        let mut blocks = Vec::new();
                        if !msg.content.is_empty() {
                            blocks.push(json!({"type": "text", "text": msg.content}));
                        }
                        for tc in &msg.tool_calls {
                            blocks.push(json!({
                                "type": "tool_use",
                                "id": tc.id,
                                "name": tc.name,
                                "input": tc.arguments,
                            }));
                        }
                        messages.push(json!({"role": "assistant", "content": blocks}));
                    }
                }
                Role::Tool => {
                    messages.push(json!({
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": msg.tool_call_id.clone().unwrap_or_default(),
                            "content": msg.content,
                        }]
                    }));
                }
            }
        }

        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                })
            })
            .collect();

        let mut body = json!({
            "model": request.model,
            "max_tokens": request.max_tokens.unwrap_or(1024),
            "messages": messages,
        });

        if !system_parts.is_empty() {
            body["system"] = Value::String(system_parts.join("\n\n"));
        }
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools);
        }
        if let Some(temp) = request.temperature {
            body["temperature"] = json!(temp);
        }

        let url = format!("{}/v1/messages", self.base_url);
        let resp = self
            .client
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .map_err(|e| CrucibleError::ModelProvider {
                provider: "anthropic".to_string(),
                message: format!("request failed: {e}"),
            })?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(CrucibleError::ModelProvider {
                provider: "anthropic".to_string(),
                message: format!("HTTP {status}: {text}"),
            });
        }

        let parsed: AnthropicResponse =
            resp.json().await.map_err(|e| CrucibleError::ModelProvider {
                provider: "anthropic".to_string(),
                message: format!("invalid response JSON: {e}"),
            })?;

        let mut text_out = Vec::new();
        let mut tool_calls = Vec::new();
        for block in parsed.content {
            match block {
                AnthropicBlock::Text { text } => text_out.push(text),
                AnthropicBlock::ToolUse { id, name, input } => {
                    tool_calls.push(ToolCall {
                        id,
                        name,
                        arguments: input,
                    });
                }
                AnthropicBlock::Other => {}
            }
        }

        let usage = match parsed.usage {
            Some(u) => {
                let prompt = u.input_tokens.unwrap_or(0);
                let completion = u.output_tokens.unwrap_or(0);
                TokenUsage {
                    prompt_tokens: prompt,
                    completion_tokens: completion,
                    total_tokens: prompt + completion,
                }
            }
            None => TokenUsage::default(),
        };

        let model_used = parsed.model.unwrap_or_else(|| request.model.clone());
        let cost = estimate_cost_usd(&model_used, usage.prompt_tokens, usage.completion_tokens);

        Ok(ModelResponse {
            provider: "anthropic".to_string(),
            model: model_used,
            content: text_out.join("\n"),
            tool_calls,
            usage,
            cost_usd: Some(cost),
        })
    }
}
