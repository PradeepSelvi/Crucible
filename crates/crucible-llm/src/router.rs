use async_trait::async_trait;
use crucible_core::{ModelProvider, ModelRequest, ModelResponse, Result, StepTag};
use serde_json::Value;
use std::sync::Arc;
use tracing::{info, warn};

/// Routing policy for the `HybridRouter`.
#[derive(Debug, Clone)]
pub struct RoutingPolicy {
    pub local_model: String,
    pub cloud_model: String,
    pub route_general_to_local: bool,
    pub escalate_on_invalid_json: bool,
}

impl Default for RoutingPolicy {
    fn default() -> Self {
        Self {
            local_model: "llama3.2".to_string(),
            cloud_model: "gpt-4o-mini".to_string(),
            route_general_to_local: false,
            escalate_on_invalid_json: true,
        }
    }
}

/// Hybrid local-to-cloud inference router with automatic schema/error escalation.
pub struct HybridRouter {
    local: Arc<dyn ModelProvider>,
    cloud: Arc<dyn ModelProvider>,
    policy: RoutingPolicy,
}

impl HybridRouter {
    pub fn new(
        local: Arc<dyn ModelProvider>,
        cloud: Arc<dyn ModelProvider>,
        policy: RoutingPolicy,
    ) -> Self {
        Self {
            local,
            cloud,
            policy,
        }
    }

    fn should_try_local(&self, req: &ModelRequest) -> bool {
        match req.step_tag {
            StepTag::Classification | StepTag::Summarization | StepTag::JsonRepair => true,
            StepTag::Critical => false,
            StepTag::General => self.policy.route_general_to_local && req.tools.is_empty(),
        }
    }
}

#[async_trait]
impl ModelProvider for HybridRouter {
    fn name(&self) -> &str {
        "hybrid-router"
    }

    async fn complete(&self, request: &ModelRequest) -> Result<ModelResponse> {
        if self.should_try_local(request) {
            let mut local_req = request.clone();
            local_req.model = self.policy.local_model.clone();
            match self.local.complete(&local_req).await {
                Ok(resp) => {
                    if request.require_json && self.policy.escalate_on_invalid_json {
                        if serde_json::from_str::<Value>(&resp.content).is_err() {
                            warn!(
                                local_model = %self.policy.local_model,
                                "local model returned invalid JSON; escalating to cloud"
                            );
                        } else {
                            info!(provider = %resp.provider, "routed step to local model");
                            return Ok(resp);
                        }
                    } else {
                        info!(provider = %resp.provider, "routed step to local model");
                        return Ok(resp);
                    }
                }
                Err(err) => {
                    warn!(error = %err, "local provider failed; escalating to cloud");
                }
            }
        }

        let mut cloud_req = request.clone();
        if cloud_req.model.is_empty() || cloud_req.model == self.policy.local_model {
            cloud_req.model = self.policy.cloud_model.clone();
        }
        self.cloud.complete(&cloud_req).await
    }

    async fn complete_stream(
        &self,
        request: &ModelRequest,
        on_delta: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Result<ModelResponse> {
        if self.should_try_local(request) {
            let mut local_req = request.clone();
            local_req.model = self.policy.local_model.clone();
            match self.local.complete(&local_req).await {
                Ok(resp) => {
                    let valid = !(request.require_json
                        && self.policy.escalate_on_invalid_json
                        && serde_json::from_str::<Value>(&resp.content).is_err());
                    if valid {
                        if !resp.content.is_empty() {
                            let _ = on_delta.send(resp.content.clone());
                        }
                        return Ok(resp);
                    }
                }
                Err(err) => {
                    warn!(error = %err, "local provider failed; escalating stream to cloud");
                }
            }
        }

        let mut cloud_req = request.clone();
        if cloud_req.model.is_empty() || cloud_req.model == self.policy.local_model {
            cloud_req.model = self.policy.cloud_model.clone();
        }
        self.cloud.complete_stream(&cloud_req, on_delta).await
    }
}
