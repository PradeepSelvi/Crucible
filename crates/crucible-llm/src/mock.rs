use async_trait::async_trait;
use crucible_core::{
    CrucibleError, ModelProvider, ModelRequest, ModelResponse, Result, TokenUsage, ToolCall,
};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Deterministic scripted provider for offline demos, chaos tests, and unit tests.
#[derive(Clone)]
pub struct ScriptedModelProvider {
    name: String,
    responses: Arc<Mutex<VecDeque<std::result::Result<ModelResponse, String>>>>,
    calls_made: Arc<Mutex<Vec<ModelRequest>>>,
}

impl ScriptedModelProvider {
    pub fn new(
        name: impl Into<String>,
        responses: Vec<std::result::Result<ModelResponse, String>>,
    ) -> Self {
        Self {
            name: name.into(),
            responses: Arc::new(Mutex::new(responses.into())),
            calls_made: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn text_response(model: &str, content: impl Into<String>) -> ModelResponse {
        ModelResponse {
            provider: "scripted".to_string(),
            model: model.to_string(),
            content: content.into(),
            tool_calls: Vec::new(),
            usage: TokenUsage {
                prompt_tokens: 20,
                completion_tokens: 10,
                total_tokens: 30,
            },
            cost_usd: Some(0.0001),
        }
    }

    pub fn tool_response(model: &str, calls: Vec<ToolCall>) -> ModelResponse {
        ModelResponse {
            provider: "scripted".to_string(),
            model: model.to_string(),
            content: String::new(),
            tool_calls: calls,
            usage: TokenUsage {
                prompt_tokens: 25,
                completion_tokens: 15,
                total_tokens: 40,
            },
            cost_usd: Some(0.0002),
        }
    }

    pub fn call_count(&self) -> usize {
        self.calls_made.lock().unwrap().len()
    }

    pub fn recorded_calls(&self) -> Vec<ModelRequest> {
        self.calls_made.lock().unwrap().clone()
    }
}

#[async_trait]
impl ModelProvider for ScriptedModelProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(&self, request: &ModelRequest) -> Result<ModelResponse> {
        self.calls_made.lock().unwrap().push(request.clone());
        let next = self.responses.lock().unwrap().pop_front();
        match next {
            Some(Ok(resp)) => Ok(resp),
            Some(Err(msg)) => Err(CrucibleError::ModelProvider {
                provider: self.name.clone(),
                message: msg,
            }),
            None => Err(CrucibleError::ModelProvider {
                provider: self.name.clone(),
                message: "no scripted responses remaining".to_string(),
            }),
        }
    }
}
