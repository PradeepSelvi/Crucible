use async_trait::async_trait;
use clap::ValueEnum;
use crucible_core::{
    CompositeToolExecutor, ModelProvider, ModelRequest, ModelResponse, Result as CoreResult,
    ToolExecutor,
};
use crucible_llm::{
    AnthropicProvider, HybridRouter, OllamaProvider, OpenAiProvider, RoutingPolicy,
    ScriptedModelProvider,
};
use crucible_mcp::{McpClient, McpServerSpec};
use crucible_sandbox::{CapabilityManifestFile, SandboxedToolExecutor};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone, ValueEnum)]
pub enum ProviderKind {
    Openai,
    Anthropic,
    Ollama,
    Hybrid,
    Mock,
}

pub struct DynModelProvider(pub Arc<dyn ModelProvider>);

#[async_trait]
impl ModelProvider for DynModelProvider {
    fn name(&self) -> &str {
        self.0.name()
    }

    async fn complete(&self, request: &ModelRequest) -> CoreResult<ModelResponse> {
        self.0.complete(request).await
    }
}

pub fn build_provider(
    kind: &ProviderKind,
    model: &str,
    base_url: Option<&str>,
) -> Arc<DynModelProvider> {
    let inner: Arc<dyn ModelProvider> = match kind {
        ProviderKind::Openai => {
            let key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
            match base_url {
                Some(u) => Arc::new(OpenAiProvider::with_base_url("openai", u, key)),
                None => Arc::new(OpenAiProvider::new(key)),
            }
        }
        ProviderKind::Anthropic => {
            let key = std::env::var("ANTHROPIC_API_KEY").unwrap_or_default();
            match base_url {
                Some(u) => Arc::new(AnthropicProvider::with_base_url(u, key)),
                None => Arc::new(AnthropicProvider::new(key)),
            }
        }
        ProviderKind::Ollama => {
            let url = base_url.unwrap_or("http://127.0.0.1:11434");
            Arc::new(OllamaProvider::new(url))
        }
        ProviderKind::Hybrid => {
            let local = Arc::new(OllamaProvider::new(
                base_url.unwrap_or("http://127.0.0.1:11434"),
            ));
            let cloud_key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
            let cloud = Arc::new(OpenAiProvider::new(cloud_key));
            let policy = RoutingPolicy {
                local_model: std::env::var("CRUCIBLE_LOCAL_MODEL")
                    .unwrap_or_else(|_| "llama3.2".to_string()),
                cloud_model: model.to_string(),
                ..Default::default()
            };
            Arc::new(HybridRouter::new(local, cloud, policy))
        }
        ProviderKind::Mock => Arc::new(ScriptedModelProvider::new(
            "mock",
            vec![Ok(ScriptedModelProvider::text_response(
                model,
                "Mock response from Crucible offline provider.",
            ))],
        )),
    };
    Arc::new(DynModelProvider(inner))
}

pub async fn build_executor(
    manifest_path: Option<&PathBuf>,
    strict: bool,
) -> anyhow::Result<Arc<CompositeToolExecutor>> {
    let (manifest, base_dir) = match manifest_path {
        Some(p) => {
            let m = CapabilityManifestFile::from_file(p)?;
            let dir = p
                .parent()
                .map(|d| d.to_path_buf())
                .unwrap_or_else(|| PathBuf::from("."));
            (m, dir)
        }
        None => (CapabilityManifestFile::default(), PathBuf::from(".")),
    };

    let mut secrets = HashMap::new();
    for spec in manifest.tool.values() {
        for secret_name in &spec.secrets {
            if let Ok(val) = std::env::var(secret_name) {
                secrets.insert(secret_name.clone(), val);
            }
        }
    }

    let mcp_specs = manifest.mcp.clone();
    let mut exec = SandboxedToolExecutor::new(manifest, base_dir, secrets, strict)?;
    exec.start_proxy().await?;

    let mut backends: Vec<Arc<dyn ToolExecutor>> = vec![Arc::new(exec)];
    for (name, mspec) in mcp_specs {
        let mut allowed_env = HashMap::new();
        for secret_name in &mspec.secrets {
            if let Ok(val) = std::env::var(secret_name) {
                allowed_env.insert(secret_name.clone(), val);
            }
        }
        let client = McpClient::connect(McpServerSpec {
            name,
            command: mspec.command,
            args: mspec.args,
            allowed_env,
            fs_read: mspec.fs_read,
            fs_write: mspec.fs_write,
            http_allow: mspec.http_allow,
            max_memory_mb: mspec.max_memory_mb,
            timeout_ms: mspec.timeout_ms,
        })
        .await?;
        backends.push(Arc::new(client));
    }

    Ok(Arc::new(CompositeToolExecutor::new(backends)))
}
