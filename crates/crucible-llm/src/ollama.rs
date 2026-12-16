use async_trait::async_trait;
use crucible_core::{
    CrucibleError, ModelProvider, ModelRequest, ModelResponse, Result, Role, TokenUsage,
};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};

/// Local inference client for Ollama `/api/chat` (and compatible local servers).
#[derive(Clone)]
pub struct OllamaProvider {
    base_url: String,
    client: Client,
}

impl OllamaProvider {
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            client: Client::new(),
        }
    }
}

impl Default for OllamaProvider {
    fn default() -> Self {
        Self::new("http://127.0.0.1:11434")
    }
}

#[derive(Deserialize)]
struct OllamaResponse {
    model: Option<String>,
    message: OllamaMessage,
    prompt_eval_count: Option<u64>,
    eval_count: Option<u64>,
}

#[derive(Deserialize)]
struct OllamaMessage {
    content: String,
}

#[async_trait]
impl ModelProvider for OllamaProvider {
    fn name(&self) -> &str {
        "ollama"
    }

    async fn complete(&self, request: &ModelRequest) -> Result<ModelResponse> {
        let msgs: Vec<Value> = request
            .messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "tool",
                };
                json!({"role": role, "content": m.content})
            })
            .collect();

        let mut body = json!({
            "model": request.model,
            "messages": msgs,
            "stream": false,
        });
        if request.require_json {
            body["format"] = Value::String("json".to_string());
        }

        let url = format!("{}/api/chat", self.base_url);
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| CrucibleError::ModelProvider {
                provider: "ollama".to_string(),
                message: format!("request failed: {e}"),
            })?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(CrucibleError::ModelProvider {
                provider: "ollama".to_string(),
                message: format!("HTTP {status}: {text}"),
            });
        }

        let parsed: OllamaResponse =
            resp.json().await.map_err(|e| CrucibleError::ModelProvider {
                provider: "ollama".to_string(),
                message: format!("invalid response JSON: {e}"),
            })?;

        let prompt = parsed.prompt_eval_count.unwrap_or(0);
        let completion = parsed.eval_count.unwrap_or(0);

        Ok(ModelResponse {
            provider: "ollama".to_string(),
            model: parsed.model.unwrap_or_else(|| request.model.clone()),
            content: parsed.message.content,
            tool_calls: Vec::new(),
            usage: TokenUsage {
                prompt_tokens: prompt,
                completion_tokens: completion,
                total_tokens: prompt + completion,
            },
            cost_usd: Some(0.0),
        })
    }
}
