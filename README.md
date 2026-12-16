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

## Quickstart

### Build & Test

```bash
cargo test --workspace
PYTHONPATH=sdk/python python -m unittest discover -s sdk/python/tests
```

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
