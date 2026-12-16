use async_trait::async_trait;
use clap::Parser;
use crucible_core::{AgentConfig, ExecutionEngine, ModelProvider, ModelRequest, ModelResponse, Result as CoreResult};
use crucible_llm::{OpenAiProvider, ScriptedModelProvider};
use crucible_sandbox::{CapabilityManifestFile, SandboxedToolExecutor};
use crucible_store::SqliteEventStore;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
#[command(name = "crucibled", version, about = "Crucible HTTP/JSON daemon")]
struct DaemonArgs {
    #[arg(long, default_value = "127.0.0.1:7420")]
    bind: SocketAddr,
    #[arg(long, default_value = ".crucible/crucible.db")]
    db: PathBuf,
    #[arg(long, default_value = "gpt-4o-mini")]
    model: String,
    #[arg(long)]
    manifest: Option<PathBuf>,
    #[arg(long)]
    strict: bool,
    #[arg(long)]
    mock: bool,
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

    let provider: Arc<dyn ModelProvider> = if args.mock {
        Arc::new(ScriptedModelProvider::new(
            "mock",
            vec![Ok(ScriptedModelProvider::text_response(
                &args.model,
                "crucibled mock response",
            ))],
        ))
    } else {
        let key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
        Arc::new(OpenAiProvider::new(key))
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
    let mut exec = SandboxedToolExecutor::new(manifest, base_dir, HashMap::new(), args.strict)?;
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

    tracing::info!(addr = %args.bind, "crucibled listening");
    crucible_daemon::serve(args.bind, engine, cfg).await?;
    Ok(())
}
