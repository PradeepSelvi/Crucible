# Crucible

**Embedded, Durable, Capability-Sandboxed AI Agent Runtime**

Crucible is a single-binary, Rust-native execution kernel for autonomous AI agents. It treats AI agents as untrusted, long-running OS processes rather than fragile scripts—delivering crash-resilient SQLite WAL durability, Human-in-the-Loop (HITL) suspend/resume, WebAssembly (WASI) capability sandboxing with host-side secret injection, deterministic time-travel replay (`--fork-at`), hybrid local-to-cloud inference routing, native MCP support, and a thin Python SDK.

## Workspace Architecture

| Crate | Responsibility |
| --- | --- |
| [`crucible-core`](crates/crucible-core) | Deterministic state machine, `ExecutionEngine`, idempotency key hashing, `BudgetGate` circuit breakers, core traits (`EventStore`, `ModelProvider`, `ToolExecutor`) |
| [`crucible-store`](crates/crucible-store) | Embedded SQLite WAL (`PRAGMA journal_mode=WAL; synchronous=FULL`) event store, crash hydration, portable export/import |
| [`crucible-llm`](crates/crucible-llm) | OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, Ollama `/api/chat`, and `HybridRouter` (local-to-cloud escalation) |
| [`crucible-sandbox`](crates/crucible-sandbox) | Tier 1 `wasmtime` WASI sandbox (fuel, memory, epoch timeouts, `fs_read`/`fs_write`), `HostSecretProxy` + `SecretScrubber`, Tier 2 OS subprocess sandbox, Tier 3 dev-only closures |
| [`crucible-mcp`](crates/crucible-mcp) | Native MCP JSON-RPC 2.0 client (clean-env subprocess isolation) and MCP stdio server (`crucible mcp serve`) |
| [`crucible-daemon`](crates/crucible-daemon) | `crucibled` HTTP/JSON API, HITL approval webhooks, OpenTelemetry trace span export |
| [`crucible-cli`](crates/crucible-cli) | `crucible` CLI & `crucibled` daemon binaries |
| [`sdk/python`](sdk/python) | Zero-dependency Python SDK (`crucible-py`) for `crucibled` |
| [`sdk/typescript`](sdk/typescript) | Zero-dependency TypeScript SDK (`@crucible/sdk`) for `crucibled` |

## Quickstart

### Build & Test

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
PYTHONPATH=sdk/python python -m unittest discover -s sdk/python/tests
node --test sdk/typescript/tests/sdk.test.ts
```

### Production Hardening Features

* **WASI-to-Proxy Host Bridge:** Strict WASI modules can import `crucible::http_request` backed directly by `HostSecretProxy` (`http_allow` globs, scoped secret injection, and `SecretScrubber` covering raw/base64/URL-encoded secrets + common token patterns).
* **OS Subprocess Isolation:** Tier 2 subprocesses and `McpClient` servers run under `env_clear()`, macOS Seatbelt (`sandbox-exec`), Linux `PR_SET_NO_NEW_PRIVS` + Landlock ABI filesystem confinement, and Win32 Job Objects (`KILL_ON_JOB_CLOSE` + memory caps).
* **Resilience & Snapshots:** Transient 429/5xx LLM retries with exponential backoff, HITL suspended-time exclusion in `BudgetGate`, and incremental SQLite WAL `snapshots` hydration.
* **Daemon Security & Queueing (`crucibled`):** Optional Bearer token auth (`--api-token` / `CRUCIBLE_API_TOKEN`), bounded async queue (`POST /v1/runs/async` returning `202 Accepted`), automatic recovery of interrupted `Running` jobs on daemon startup, `[mcp.<name>]` manifest parity with `crucible`, and live OTLP trace push (`--otlp-endpoint` / `CRUCIBLE_OTLP_ENDPOINT` / `crucible export --push`).
* **Cross-OS CI:** GitHub Actions matrix ([ci.yml](.github/workflows/ci.yml)) verifying `ubuntu-latest`, `macos-latest`, and `windows-latest` builds, strict Clippy, tests, SDKs, and `< 40 MB` release binary size.

### Run a Durable Agent

```bash
cargo run --bin crucible -- run \
  --agent support-triage \
  --provider mock \
  --max-tokens 50000 \
  --max-cost-usd 0.50 \
  --prompt "Triage incoming bug report #42"
```

### Resume, Replay, and Time-Travel Forking

```bash
crucible list
crucible resume <run_id>
crucible replay <run_id>
crucible replay <run_id> --fork-at 4 --prompt "Updated system instructions"
crucible export <run_id> --otel
```

### Launch the Embedded Web Inspector UI

```bash
cargo run --bin crucible -- ui --open
# Opens http://127.0.0.1:7420/ui with live SSE token streaming, HITL approvals, and time-travel forking
```

### Start the Daemon (`crucibled`) & Use Python SDK

```bash
cargo run --bin crucibled -- --bind 127.0.0.1:7420 --mock
PYTHONPATH=sdk/python python examples/research_agent/run_with_python.py
```

## Reference Examples

* [`examples/coding_agent`](examples/coding_agent): Read-only WASI code inspector + HITL-gated patch application
* [`examples/support_triage_agent`](examples/support_triage_agent): Hybrid local-to-cloud routing + host-injected GitHub secret proxy
* [`examples/research_agent`](examples/research_agent): Python SDK workflow against `crucibled`

## License

MIT — see [LICENSE](LICENSE).
