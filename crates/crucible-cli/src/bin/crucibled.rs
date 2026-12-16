#[path = "../runtime.rs"]
mod runtime;

use clap::Parser;
use crucible_core::{AgentConfig, ExecutionEngine};
use crucible_daemon::DaemonConfig;
use crucible_store::SqliteEventStore;
use runtime::{build_executor, build_provider, ProviderKind};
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
    #[arg(long)]
    otlp_endpoint: Option<String>,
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
    let provider = build_provider(&effective_kind, &args.model, args.base_url.as_deref());
    let exec = build_executor(args.manifest.as_ref(), args.strict).await?;

    let engine = Arc::new(ExecutionEngine::new(store, provider, exec));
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
        otlp_endpoint: args.otlp_endpoint.or_else(|| {
            std::env::var("CRUCIBLE_OTLP_ENDPOINT")
                .ok()
                .filter(|s| !s.is_empty())
        }),
    };

    tracing::info!(
        addr = %args.bind,
        auth_enabled = dcfg.api_token.is_some(),
        otlp_enabled = dcfg.otlp_endpoint.is_some(),
        "crucibled listening"
    );
    crucible_daemon::serve_with_config(args.bind, engine, cfg, dcfg).await?;
    Ok(())
}
