mod runtime;

use anyhow::Context;
use clap::{Parser, Subcommand, ValueEnum};
use crucible_core::{
    AgentConfig, BudgetConfig, EventStore, ExecutionEngine, ExportedRun, HumanApprovalDecision,
};
use crucible_daemon::{events_to_otel_json, push_otel_traces, DaemonConfig};
use crucible_mcp::McpServer;
use crucible_store::SqliteEventStore;
use runtime::{build_executor, build_provider, ProviderKind};
use std::collections::HashSet;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
#[command(
    name = "crucible",
    version,
    about = "Embedded, durable, capability-sandboxed AI agent runtime"
)]
struct Cli {
    /// Path to the embedded SQLite WAL database
    #[arg(long, global = true, default_value = ".crucible/crucible.db")]
    db: PathBuf,

    /// Emit structured JSON logs
    #[arg(long, global = true)]
    json_logs: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, ValueEnum)]
enum ApprovalChoice {
    Approve,
    Reject,
    Modify,
}

#[derive(Subcommand)]
enum Commands {
    /// Start a new durable agent run
    Run {
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value = "crucible-agent")]
        agent: String,
        #[arg(long, default_value = "You are a helpful, deterministic AI assistant.")]
        system: String,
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
        max_tokens: Option<u64>,
        #[arg(long)]
        max_cost_usd: Option<f64>,
        #[arg(long)]
        max_steps: Option<u64>,
        #[arg(long = "approve-tool")]
        approve_tools: Vec<String>,
        #[arg(long)]
        otlp_endpoint: Option<String>,
    },
    /// Resume an interrupted or approved run from its WAL
    Resume {
        run_id: String,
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
    },
    /// Submit a Human-in-the-Loop approval decision for a suspended run
    Approve {
        run_id: String,
        #[arg(long)]
        approval_id: String,
        #[arg(long, value_enum, default_value = "approve")]
        decision: ApprovalChoice,
        #[arg(long)]
        reason: Option<String>,
        #[arg(long)]
        args_json: Option<String>,
        #[arg(long)]
        reviewer: Option<String>,
        #[arg(long)]
        resume: bool,
        #[arg(long, value_enum, default_value = "openai")]
        provider: ProviderKind,
        #[arg(long)]
        manifest: Option<PathBuf>,
        #[arg(long)]
        strict: bool,
    },
    /// Deterministically replay a run from SQLite WAL (zero LLM calls), or fork at a step
    Replay {
        run_id: String,
        #[arg(long)]
        fork_at: Option<u64>,
        #[arg(long)]
        prompt: Option<String>,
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
    },
    /// List recent runs stored in the WAL
    List {
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Inspect a run's status and full event WAL
    Inspect { run_id: String },
    /// Export a run's WAL (or OpenTelemetry spans JSON with --otel, or push to --push)
    Export {
        run_id: String,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        otel: bool,
        #[arg(long)]
        push: Option<String>,
    },
    /// Import an exported run JSON into the local WAL store for offline replay
    Import { file: PathBuf },
    /// Run Crucible as an MCP stdio server
    Mcp {
        #[command(subcommand)]
        action: McpCommands,
    },
    /// Start the HTTP/JSON daemon API (crucibled)
    Daemon {
        #[arg(long, default_value = "127.0.0.1:7420")]
        bind: SocketAddr,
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
        api_token: Option<String>,
        #[arg(long, default_value_t = 32)]
        max_concurrent_runs: usize,
        #[arg(long)]
        no_recover: bool,
        #[arg(long)]
        otlp_endpoint: Option<String>,
    },
    /// Launch the embedded Crucible Web Inspector UI (`http://<bind>/ui`)
    Ui {
        #[arg(long, default_value = "127.0.0.1:7420")]
        bind: SocketAddr,
        #[arg(long, default_value = "gpt-4o-mini")]
        model: String,
        #[arg(long, value_enum, default_value = "mock")]
        provider: ProviderKind,
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        manifest: Option<PathBuf>,
        #[arg(long)]
        strict: bool,
        #[arg(long)]
        api_token: Option<String>,
        #[arg(long)]
        open: bool,
    },
}

#[derive(Subcommand)]
enum McpCommands {
    Serve {
        #[arg(long, default_value = "gpt-4o-mini")]
        model: String,
        #[arg(long, value_enum, default_value = "openai")]
        provider: ProviderKind,
        #[arg(long)]
        manifest: Option<PathBuf>,
        #[arg(long)]
        strict: bool,
    },
}

fn init_tracing(json_logs: bool) {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    if json_logs {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .json()
            .with_writer(std::io::stderr)
            .try_init();
    } else {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .try_init();
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    init_tracing(cli.json_logs);
    let store = Arc::new(SqliteEventStore::open(&cli.db)?);

    match cli.command {
        Commands::Run {
            prompt,
            agent,
            system,
            model,
            provider,
            base_url,
            manifest,
            strict,
            max_tokens,
            max_cost_usd,
            max_steps,
            approve_tools,
            otlp_endpoint,
        } => {
            let prov = build_provider(&provider, &model, base_url.as_deref());
            let exec = build_executor(manifest.as_ref(), strict).await?;
            let engine = ExecutionEngine::new(store.clone(), prov, exec);
            let mut budget = BudgetConfig::default();
            if let Some(t) = max_tokens {
                budget.max_tokens = Some(t);
            }
            if let Some(c) = max_cost_usd {
                budget.max_cost_usd = Some(c);
            }
            if let Some(s) = max_steps {
                budget.max_steps = Some(s);
            }
            let cfg = AgentConfig {
                agent_name: agent,
                system_prompt: system,
                model,
                budget,
                tools_requiring_approval: approve_tools.into_iter().collect::<HashSet<_>>(),
                ..Default::default()
            };
            let outcome = engine.start_run(&cfg, &prompt).await?;
            if let Some(ep) = otlp_endpoint.or_else(|| {
                std::env::var("CRUCIBLE_OTLP_ENDPOINT")
                    .ok()
                    .filter(|s| !s.is_empty())
            }) {
                let exported = store.export_run(&outcome.run_id).await?;
                push_otel_traces(&ep, &exported).await?;
            }
            println!("{}", serde_json::to_string_pretty(&outcome)?);
        }
        Commands::Resume {
            run_id,
            model,
            provider,
            base_url,
            manifest,
            strict,
        } => {
            let prov = build_provider(&provider, &model, base_url.as_deref());
            let exec = build_executor(manifest.as_ref(), strict).await?;
            let engine = ExecutionEngine::new(store, prov, exec);
            let outcome = engine.resume_run(&run_id, None).await?;
            println!("{}", serde_json::to_string_pretty(&outcome)?);
        }
        Commands::Approve {
            run_id,
            approval_id,
            decision,
            reason,
            args_json,
            reviewer,
            resume,
            provider,
            manifest,
            strict,
        } => {
            let prov = build_provider(&provider, "gpt-4o-mini", None);
            let exec = build_executor(manifest.as_ref(), strict).await?;
            let engine = ExecutionEngine::new(store, prov, exec);
            let dec = match decision {
                ApprovalChoice::Approve => HumanApprovalDecision::Approved {
                    reviewer,
                    note: reason,
                },
                ApprovalChoice::Reject => HumanApprovalDecision::Rejected {
                    reviewer,
                    reason: reason.unwrap_or_else(|| "rejected by operator".to_string()),
                },
                ApprovalChoice::Modify => {
                    let raw = args_json.context("--args-json is required for modify")?;
                    let new_arguments = serde_json::from_str(&raw)?;
                    HumanApprovalDecision::Modified {
                        reviewer,
                        new_arguments,
                    }
                }
            };
            engine.submit_approval(&run_id, &approval_id, dec).await?;
            if resume {
                let outcome = engine.resume_run(&run_id, None).await?;
                println!("{}", serde_json::to_string_pretty(&outcome)?);
            } else {
                println!(
                    "{}",
                    serde_json::json!({"status": "approval_recorded", "run_id": run_id, "approval_id": approval_id})
                );
            }
        }
        Commands::Replay {
            run_id,
            fork_at,
            prompt,
            model,
            provider,
            base_url,
            manifest,
            strict,
        } => {
            let resolved_prompt = match prompt {
                Some(p) if std::path::Path::new(&p).exists() => Some(std::fs::read_to_string(&p)?),
                other => other,
            };
            let prov = build_provider(&provider, &model, base_url.as_deref());
            let exec = build_executor(manifest.as_ref(), strict).await?;
            let engine = ExecutionEngine::new(store, prov, exec);
            let outcome = engine
                .replay_run(&run_id, fork_at, resolved_prompt, None)
                .await?;
            println!("{}", serde_json::to_string_pretty(&outcome)?);
        }
        Commands::List { limit } => {
            let runs = store.list_runs(limit).await?;
            println!("{}", serde_json::to_string_pretty(&runs)?);
        }
        Commands::Inspect { run_id } => {
            let exported = store.export_run(&run_id).await?;
            println!("{}", serde_json::to_string_pretty(&exported)?);
        }
        Commands::Export {
            run_id,
            out,
            otel,
            push,
        } => {
            let exported = store.export_run(&run_id).await?;
            if let Some(ep) = push {
                push_otel_traces(&ep, &exported).await?;
                println!("{}", serde_json::json!({"pushed_otlp": ep, "run_id": run_id}));
            } else {
                let json_str = if otel {
                    serde_json::to_string_pretty(&events_to_otel_json(&exported))?
                } else {
                    serde_json::to_string_pretty(&exported)?
                };
                match out {
                    Some(path) => std::fs::write(path, json_str)?,
                    None => println!("{json_str}"),
                }
            }
        }
        Commands::Import { file } => {
            let raw = std::fs::read_to_string(&file)?;
            let exported: ExportedRun = serde_json::from_str(&raw)?;
            let run_id = exported.run.run_id.clone();
            store.import_run(&exported).await?;
            println!("{}", serde_json::json!({"imported_run_id": run_id}));
        }
        Commands::Mcp { action } => match action {
            McpCommands::Serve {
                model,
                provider,
                manifest,
                strict,
            } => {
                let prov = build_provider(&provider, &model, None);
                let exec = build_executor(manifest.as_ref(), strict).await?;
                let engine = Arc::new(ExecutionEngine::new(store, prov, exec));
                let cfg = AgentConfig {
                    model,
                    ..Default::default()
                };
                let server = McpServer::new(engine, cfg);
                server.serve_stdio().await?;
            }
        },
        Commands::Daemon {
            bind,
            model,
            provider,
            base_url,
            manifest,
            strict,
            api_token,
            max_concurrent_runs,
            no_recover,
            otlp_endpoint,
        } => {
            let prov = build_provider(&provider, &model, base_url.as_deref());
            let exec = build_executor(manifest.as_ref(), strict).await?;
            let engine = Arc::new(ExecutionEngine::new(store, prov, exec));
            let cfg = AgentConfig {
                model,
                ..Default::default()
            };
            let dcfg = DaemonConfig {
                api_token: api_token.or_else(|| {
                    std::env::var("CRUCIBLE_API_TOKEN")
                        .ok()
                        .filter(|s| !s.is_empty())
                }),
                max_concurrent_runs,
                recover_on_startup: !no_recover,
                otlp_endpoint: otlp_endpoint.or_else(|| {
                    std::env::var("CRUCIBLE_OTLP_ENDPOINT")
                        .ok()
                        .filter(|s| !s.is_empty())
                }),
            };
            tracing::info!(addr = %bind, auth_enabled = dcfg.api_token.is_some(), "starting crucibled HTTP daemon");
            crucible_daemon::serve_with_config(bind, engine, cfg, dcfg).await?;
        }
        Commands::Ui {
            bind,
            model,
            provider,
            base_url,
            manifest,
            strict,
            api_token,
            open,
        } => {
            let prov = build_provider(&provider, &model, base_url.as_deref());
            let exec = build_executor(manifest.as_ref(), strict).await?;
            let engine = Arc::new(ExecutionEngine::new(store, prov, exec));
            let cfg = AgentConfig {
                model,
                ..Default::default()
            };
            let dcfg = DaemonConfig {
                api_token: api_token.or_else(|| {
                    std::env::var("CRUCIBLE_API_TOKEN")
                        .ok()
                        .filter(|s| !s.is_empty())
                }),
                ..Default::default()
            };
            let url = format!("http://{bind}/ui");
            println!("Crucible Inspector UI -> {url}");
            if open {
                open_browser_url(&url);
            }
            crucible_daemon::serve_with_config(bind, engine, cfg, dcfg).await?;
        }
    }

    Ok(())
}

fn open_browser_url(url: &str) {
    #[cfg(windows)]
    let _ = std::process::Command::new("cmd")
        .args(["/c", "start", "", url])
        .spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(url).spawn();
}
