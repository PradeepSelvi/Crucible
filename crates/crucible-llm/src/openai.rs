use async_trait::async_trait;
use crucible_core::{
    estimate_cost_usd, CrucibleError, Message, ModelProvider, ModelRequest, ModelResponse, Result,
    Role, TokenUsage, ToolCall,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// OpenAI-compatible `/v1/chat/completions` provider (also works with `mistral.rs` and vLLM).
#[derive(Clone)]
pub struct OpenAiProvider {
    provider_name: String,
    base_url: String,
    api_key: String,
    client: Client,
}

impl OpenAiProvider {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::with_base_url("openai", "https://api.openai.com/v1", api_key)
    }

    pub fn with_base_url(
        provider_name: impl Into<String>,
        base_url: impl Into<String>,
        api_key: impl Into<String>,
    ) -> Self {
        Self {
            provider_name: provider_name.into(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            client: Client::new(),
        }
    }
}

#[derive(Serialize)]
struct OpenAiChatRequest<'a> {
    model: &'a str,
    messages: Vec<Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<Value>,
}

#[derive(Deserialize)]
struct OpenAiChatResponse {
    model: Option<String>,
    choices: Vec<OpenAiChoice>,
    usage: Option<OpenAiUsage>,
}

#[derive(Deserialize)]
struct OpenAiChoice {
    message: OpenAiMessage,
}

#[derive(Deserialize)]
struct OpenAiMessage {
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<OpenAiToolCall>,
}

#[derive(Deserialize)]
struct OpenAiToolCall {
    id: String,
    function: OpenAiFunctionCall,
}

#[derive(Deserialize)]
struct OpenAiFunctionCall {
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
struct OpenAiUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    total_tokens: Option<u64>,
}

fn to_openai_messages(messages: &[Message]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| match m.role {
            Role::System => json!({"role": "system", "content": m.content}),
            Role::User => json!({"role": "user", "content": m.content}),
            Role::Assistant => {
                if m.tool_calls.is_empty() {
                    json!({"role": "assistant", "content": m.content})
                } else {
                    let tcs: Vec<Value> = m
                        .tool_calls
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_string()),
                                }
                            })
                        })
                        .collect();
                    json!({
                        "role": "assistant",
                        "content": if m.content.is_empty() { Value::Null } else { Value::String(m.content.clone()) },
                        "tool_calls": tcs,
                    })
                }
            }
            Role::Tool => json!({
                "role": "tool",
                "tool_call_id": m.tool_call_id.clone().unwrap_or_default(),
                "content": m.content,
            }),
        })
        .collect()
}

#[async_trait]
impl ModelProvider for OpenAiProvider {
    fn name(&self) -> &str {
        &self.provider_name
    }

    async fn complete(&self, request: &ModelRequest) -> Result<ModelResponse> {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                })
            })
            .collect();

        let body = OpenAiChatRequest {
            model: &request.model,
            messages: to_openai_messages(&request.messages),
            tools,
            temperature: request.temperature,
            max_tokens: request.max_tokens,
            response_format: if request.require_json {
                Some(json!({"type": "json_object"}))
            } else {
                None
            },
            stream: None,
            stream_options: None,
        };

        let url = format!("{}/chat/completions", self.base_url);
        let mut req_builder = self.client.post(&url).json(&body);
        if !self.api_key.is_empty() {
            req_builder = req_builder.bearer_auth(&self.api_key);
        }

        let resp = req_builder
            .send()
            .await
            .map_err(|e| CrucibleError::ModelProvider {
                provider: self.provider_name.clone(),
                message: format!("request failed: {e}"),
            })?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(CrucibleError::ModelProvider {
                provider: self.provider_name.clone(),
                message: format!("HTTP {status}: {text}"),
            });
        }

        let parsed: OpenAiChatResponse =
            resp.json().await.map_err(|e| CrucibleError::ModelProvider {
                provider: self.provider_name.clone(),
                message: format!("invalid response JSON: {e}"),
            })?;

        let first = parsed
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| CrucibleError::ModelProvider {
                provider: self.provider_name.clone(),
                message: "empty choices array".to_string(),
            })?;

        let tool_calls = first
            .message
            .tool_calls
            .into_iter()
            .map(|tc| {
                let args: Value =
                    serde_json::from_str(&tc.function.arguments).unwrap_or_else(|_| json!({}));
                ToolCall {
                    id: tc.id,
                    name: tc.function.name,
                    arguments: args,
                }
            })
            .collect();

        let usage = match parsed.usage {
            Some(u) => {
                let prompt = u.prompt_tokens.unwrap_or(0);
                let completion = u.completion_tokens.unwrap_or(0);
                TokenUsage {
                    prompt_tokens: prompt,
                    completion_tokens: completion,
                    total_tokens: u.total_tokens.unwrap_or(prompt + completion),
                }
            }
            None => TokenUsage::default(),
        };

        let model_used = parsed.model.unwrap_or_else(|| request.model.clone());
        let cost = estimate_cost_usd(&model_used, usage.prompt_tokens, usage.completion_tokens);

        Ok(ModelResponse {
            provider: self.provider_name.clone(),
            model: model_used,
            content: first.message.content.unwrap_or_default(),
            tool_calls,
            usage,
            cost_usd: Some(cost),
        })
    }

    async fn complete_stream(
        &self,
        request: &ModelRequest,
        on_delta: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Result<ModelResponse> {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                })
            })
            .collect();

        let body = OpenAiChatRequest {
            model: &request.model,
            messages: to_openai_messages(&request.messages),
            tools,
            temperature: request.temperature,
            max_tokens: request.max_tokens,
            response_format: if request.require_json {
                Some(json!({"type": "json_object"}))
            } else {
                None
            },
            stream: Some(true),
            stream_options: Some(json!({"include_usage": true})),
        };

        let url = format!("{}/chat/completions", self.base_url);
        let mut req_builder = self.client.post(&url).json(&body);
        if !self.api_key.is_empty() {
            req_builder = req_builder.bearer_auth(&self.api_key);
        }

        let mut resp = req_builder
            .send()
            .await
            .map_err(|e| CrucibleError::ModelProvider {
                provider: self.provider_name.clone(),
                message: format!("request failed: {e}"),
            })?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(CrucibleError::ModelProvider {
                provider: self.provider_name.clone(),
                message: format!("HTTP {status}: {text}"),
            });
        }

        let is_sse = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.contains("text/event-stream"));

        if !is_sse {
            let parsed: OpenAiChatResponse =
                resp.json().await.map_err(|e| CrucibleError::ModelProvider {
                    provider: self.provider_name.clone(),
                    message: format!("invalid response JSON: {e}"),
                })?;
            let first = parsed
                .choices
                .into_iter()
                .next()
                .ok_or_else(|| CrucibleError::ModelProvider {
                    provider: self.provider_name.clone(),
                    message: "empty choices array".to_string(),
                })?;
            let content = first.message.content.unwrap_or_default();
            if !content.is_empty() {
                let _ = on_delta.send(content.clone());
            }
            let tool_calls = first
                .message
                .tool_calls
                .into_iter()
                .map(|tc| ToolCall {
                    id: tc.id,
                    name: tc.function.name,
                    arguments: serde_json::from_str(&tc.function.arguments)
                        .unwrap_or_else(|_| json!({})),
                })
                .collect();
            let usage = match parsed.usage {
                Some(u) => {
                    let prompt = u.prompt_tokens.unwrap_or(0);
                    let completion = u.completion_tokens.unwrap_or(0);
                    TokenUsage {
                        prompt_tokens: prompt,
                        completion_tokens: completion,
                        total_tokens: u.total_tokens.unwrap_or(prompt + completion),
                    }
                }
                None => TokenUsage::default(),
            };
            let model_used = parsed.model.unwrap_or_else(|| request.model.clone());
            let cost =
                estimate_cost_usd(&model_used, usage.prompt_tokens, usage.completion_tokens);
            return Ok(ModelResponse {
                provider: self.provider_name.clone(),
                model: model_used,
                content,
                tool_calls,
                usage,
                cost_usd: Some(cost),
            });
        }

        // Parse OpenAI SSE chunks
        let mut buf = String::new();
        let mut content = String::new();
        let mut model_used = request.model.clone();
        let mut usage = TokenUsage::default();
        let mut tc_acc: Vec<(String, String, String)> = Vec::new();

        while let Some(chunk) =
            resp.chunk()
                .await
                .map_err(|e| CrucibleError::ModelProvider {
                    provider: self.provider_name.clone(),
                    message: format!("stream read failed: {e}"),
                })?
        {
            buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(nl) = buf.find('\n') {
                let line = buf[..nl].trim().to_string();
                buf.drain(..=nl);
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                if let Some(m) = val.get("model").and_then(|v| v.as_str()) {
                    model_used = m.to_string();
                }
                if let Some(u) = val.get("usage").and_then(|v| v.as_object()) {
                    let p = u.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                    let c = u
                        .get("completion_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let t = u
                        .get("total_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(p + c);
                    usage = TokenUsage {
                        prompt_tokens: p,
                        completion_tokens: c,
                        total_tokens: t,
                    };
                }
                if let Some(delta) = val
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c| c.get("delta"))
                {
                    if let Some(text) = delta.get("content").and_then(|v| v.as_str()) {
                        if !text.is_empty() {
                            content.push_str(text);
                            let _ = on_delta.send(text.to_string());
                        }
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                        for tc in tcs {
                            let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            while tc_acc.len() <= idx {
                                tc_acc.push((String::new(), String::new(), String::new()));
                            }
                            if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                                tc_acc[idx].0.push_str(id);
                            }
                            if let Some(name) = tc
                                .get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(|v| v.as_str())
                            {
                                tc_acc[idx].1.push_str(name);
                            }
                            if let Some(args) = tc
                                .get("function")
                                .and_then(|f| f.get("arguments"))
                                .and_then(|v| v.as_str())
                            {
                                tc_acc[idx].2.push_str(args);
                            }
                        }
                    }
                }
            }
        }

        let tool_calls = tc_acc
            .into_iter()
            .filter(|(_, name, _)| !name.is_empty())
            .map(|(id, name, args)| ToolCall {
                id,
                name,
                arguments: serde_json::from_str(&args).unwrap_or_else(|_| json!({})),
            })
            .collect();
        let cost = estimate_cost_usd(&model_used, usage.prompt_tokens, usage.completion_tokens);

        Ok(ModelResponse {
            provider: self.provider_name.clone(),
            model: model_used,
            content,
            tool_calls,
            usage,
            cost_usd: Some(cost),
        })
    }
}
