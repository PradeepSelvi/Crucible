use async_trait::async_trait;
use clap::{Parser, ValueEnum};
use crucible_core::{
    AgentConfig, ExecutionEngine, ModelProvider, ModelRequest, ModelResponse, Result as CoreResult,
};
use crucible_daemon::DaemonConfig;
use crucible_llm::{
    AnthropicProvider, HybridRouter, OllamaProvider, OpenAiProvider, RoutingPolicy,
    ScriptedModelProvider,
};
use crucible_sandbox::{CapabilityManifestFile, SandboxedToolExecutor};
use crucible_store::SqliteEventStore;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone, ValueEnum)]
enum ProviderKind {
    Openai,
    Anthropic,
    Ollama,
    Hybrid,
    Mock,
}

#[derive(Parser)]
#[command(name = "crucibled", version, about = "Crucible HTTP/JSON daemon")]
struct DaemonArgs {
    #[arg(long, default_value = "127.0.0.1:7420")]
    bind: SocketAddr,
    #[arg(long, default_value = ".crucible/crucible.db")]
    db: PathBuf,
    #[arg(long, default_value = "gpt-4o-mini")]
    model: String,
    #[arg(long, value_enum, default_value = "openai")]
    provider: ProviderKind,
    #[arg(long)]
    base_url: Option<String>,
    #[arg(long)]
    manifest: Option<PathBuf>,
    #[arg(long)]
    strict: bool,
    #[arg(long)]
    mock: bool,
    #[arg(long)]
    api_token: Option<String>,
    #[arg(long, default_value_t = 32)]
    max_concurrent_runs: usize,
    #[arg(long)]
    no_recover: bool,
}

struct DynProvider(Arc<dyn ModelProvider>);

#[async_trait]
impl ModelProvider for DynProvider {
    fn name(&self) -> &str {
        self.0.name()
    }

    async fn complete(&self, request: &ModelRequest) -> CoreResult<ModelResponse> {
        self.0.complete(request).await
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .json()
        .init();

    let args = DaemonArgs::parse();
    let store = Arc::new(SqliteEventStore::open(&args.db)?);

    let effective_kind = if args.mock {
        ProviderKind::Mock
    } else {
        args.provider
    };

    let provider: Arc<dyn ModelProvider> = match effective_kind {
        ProviderKind::Mock => Arc::new(ScriptedModelProvider::new(
            "mock",
            vec![Ok(ScriptedModelProvider::text_response(
                &args.model,
                "crucibled mock response",
            ))],
        )),
        ProviderKind::Openai => {
            let key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
            match &args.base_url {
                Some(u) => Arc::new(OpenAiProvider::with_base_url("openai", u, key)),
                None => Arc::new(OpenAiProvider::new(key)),
            }
        }
        ProviderKind::Anthropic => {
            let key = std::env::var("ANTHROPIC_API_KEY").unwrap_or_default();
            match &args.base_url {
                Some(u) => Arc::new(AnthropicProvider::with_base_url(u, key)),
                None => Arc::new(AnthropicProvider::new(key)),
            }
        }
        ProviderKind::Ollama => {
            let url = args
                .base_url
                .as_deref()
                .unwrap_or("http://127.0.0.1:11434");
            Arc::new(OllamaProvider::new(url))
        }
        ProviderKind::Hybrid => {
            let local = Arc::new(OllamaProvider::new(
                args.base_url
                    .as_deref()
                    .unwrap_or("http://127.0.0.1:11434"),
            ));
            let cloud_key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
            let cloud = Arc::new(OpenAiProvider::new(cloud_key));
            let policy = RoutingPolicy {
                local_model: std::env::var("CRUCIBLE_LOCAL_MODEL")
                    .unwrap_or_else(|_| "llama3.2".to_string()),
                cloud_model: args.model.clone(),
                ..Default::default()
            };
            Arc::new(HybridRouter::new(local, cloud, policy))
        }
    };

    let (manifest, base_dir) = match &args.manifest {
        Some(p) => (
            CapabilityManifestFile::from_file(p)?,
            p.parent()
                .map(|d| d.to_path_buf())
                .unwrap_or_else(|| PathBuf::from(".")),
        ),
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
    let mut exec = SandboxedToolExecutor::new(manifest, base_dir, secrets, args.strict)?;
    exec.start_proxy().await?;

    let engine = Arc::new(ExecutionEngine::new(
        store,
        Arc::new(DynProvider(provider)),
        Arc::new(exec),
    ));
    let cfg = AgentConfig {
        model: args.model,
        ..Default::default()
    };
    let dcfg = DaemonConfig {
        api_token: args.api_token.or_else(|| {
            std::env::var("CRUCIBLE_API_TOKEN")
                .ok()
                .filter(|s| !s.is_empty())
        }),
        max_concurrent_runs: args.max_concurrent_runs,
        recover_on_startup: !args.no_recover,
    };

    tracing::info!(addr = %args.bind, auth_enabled = dcfg.api_token.is_some(), "crucibled listening");
    crucible_daemon::serve_with_config(args.bind, engine, cfg, dcfg).await?;
    Ok(())
}
