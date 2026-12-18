# Crucible

**Embedded, Durable, Capability-Sandboxed AI Agent Execution Kernel**

[![Crucible CI](https://github.com/PradeepSelvi/Crucible/actions/workflows/ci.yml/badge.svg)](https://github.com/PradeepSelvi/Crucible/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.99%2B-orange.svg)](Cargo.toml)

Crucible is a single-binary, Rust-native execution kernel for autonomous AI agents. Sitting between LLM inference providers and application tools, Crucible treats AI agents as untrusted, long-running OS processes—eliminating crash-induced state loss, ambient credential leaks, and non-deterministic debugging without external orchestration infrastructure (no Redis, Temporal, or Docker-in-Docker).

---

## Core Capabilities

* **Crash-Resilient Durability (SQLite WAL):** Every run state transition, model call, tool call, and approval is committed to an embedded SQLite write-ahead log (`PRAGMA journal_mode=WAL; synchronous=FULL`) with deterministic `SHA256(run_id || step_index || name || canonical_args)` idempotency keys and batched `snapshots` hydration.
* **Three-Tier Capability Sandboxing:**
  * **Tier 1 — Strict WASI (`wasmtime`):** Fuel metering (`max_fuel`), `StoreLimits` memory caps (`max_memory_mb`), 10 ms epoch interruption timeouts (`timeout_ms`), zero inherited host environment variables, explicit read/write preopened directories, and the `crucible::http_request` host bridge.
  * **Tier 2 — OS-Sandboxed Subprocesses:** Environment-scrubbed execution (`env_clear()`) for legacy tools and external MCP servers with macOS Seatbelt (`sandbox-exec`), Linux `PR_SET_NO_NEW_PRIVS` + Landlock ABI v1 confinement, and Win32 Job Objects (`KILL_ON_JOB_CLOSE` + memory cap).
  * **Tier 3 — In-Process Trusted Closures (Dev Only):** Disabled automatically in `--strict` mode.
* **Host-Side Secret Proxy & Scrubber:** Outbound HTTP requests pass through `HostSecretProxy`, which validates `http_allow` URL globs before injecting scoped credentials and scrubs raw, base64-encoded, URL-encoded, and common token patterns (`ghp_`, `github_pat_`, `sk-`, `sk-ant-`, `AKIA`, `xoxb-`, `xoxp-`) before returning output to the LLM context.
* **Human-in-the-Loop (HITL) Suspend / Resume:** Suspended runs park on disk with zero active CPU/memory and exclude suspended wall-clock intervals from active `max_duration_ms` budget gates.
* **Deterministic Time-Travel Replay & Forking:** Replay production runs offline with zero LLM API calls (`crucible replay <run_id>`) or fork from any historical step (`--fork-at <step> --prompt ...`).
* **Hybrid Inference Routing & Retries:** Native OpenAI `/v1/chat/completions` (with SSE token streaming), Anthropic `/v1/messages`, and Ollama `/api/chat` clients, plus `HybridRouter` local-to-cloud escalation and exponential backoff retries on transient HTTP 429/5xx errors.
* **Embedded Web Inspector UI & Live SSE:** Built-in zero-dependency web dashboard (`crucible ui`) streaming live token deltas and WAL events over Server-Sent Events (`/v1/runs/{run_id}/stream`).
* **Native MCP & Cross-Language SDKs:** Runs as both an MCP client and MCP stdio server (`crucible mcp serve`), paired with zero-dependency Python (`crucible-py`) and TypeScript (`@crucible/sdk`) SDKs.

---

## Architecture

```text
+-----------------------------------------------------------------------+
|                       Client / SDK Layer                              |
|  [ Rust API ]  [ CLI / Web UI ]  [ HTTP/SSE ]  [ Python / TypeScript ]|
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
|                      Crucible Execution Kernel                        |
|                                                                       |
|  +-----------------------+       +---------------------------------+  |
|  | Durable State Machine |<----->| Embedded Event Store (SQLite)   |  |
|  | (Tokio + Retries)     |       | Append-Only WAL + Snapshots     |  |
|  +-----------+-----------+       +---------------------------------+  |
|              |                                                        |
|  +-----------v-----------+       +---------------------------------+  |
|  | Policy & Budget Gate  |       | Deterministic Replay Engine     |  |
|  | (Tokens, $, Active ms)|       | (Offline WAL + --fork-at)       |  |
|  +-----------+-----------+       +---------------------------------+  |
|              |                                                        |
+--------------+-----------------------------------+--------------------+
               |                                   |
+--------------v--------------+     +--------------v--------------------+
|   Capability Sandbox        |     |      Hybrid Inference Router      |
|  - WASI (Fuel/Mem/Epoch)    |     |  - OpenAI (SSE) / Anthropic       |
|  - crucible::http_request   |     |  - Ollama / Local Escalation      |
|  - HostSecretProxy/Scrubber |     |  - OTLP Span Export & Push        |
|  - Tier 2 OS Subprocess/MCP |     +-----------------------------------+
+-----------------------------+
```

---

## Workspace Layout

| Component | Purpose |
| --- | --- |
| [`crucible-core`](crates/crucible-core) | State machine, `ExecutionEngine`, `KernelStreamEvent`, idempotency hashing, `BudgetGate`, `CompositeToolExecutor` |
| [`crucible-store`](crates/crucible-store) | Embedded SQLite WAL (`runs`, `events`, `snapshots`), crash recovery hydration, portable export/import |
| [`crucible-llm`](crates/crucible-llm) | OpenAI (REST + SSE), Anthropic, Ollama, `HybridRouter`, and `ScriptedModelProvider` |
| [`crucible-sandbox`](crates/crucible-sandbox) | Tier 1 `WasiSandbox` + `crucible::http_request`, `HostSecretProxy`, `SecretScrubber`, Tier 2 OS subprocesses, TOML manifests |
| [`crucible-mcp`](crates/crucible-mcp) | Native OS-sandboxed MCP stdio JSON-RPC 2.0 client and `McpServer` |
| [`crucible-daemon`](crates/crucible-daemon) | `crucibled` HTTP/SSE API, Bearer auth, bounded async queue, startup recovery, OTLP push, embedded Inspector UI |
| [`crucible-cli`](crates/crucible-cli) | `crucible` CLI (`run`, `ui`, `resume`, `approve`, `replay`, `inspect`, `export`, `import`, `mcp`, `daemon`) & `crucibled` binary |
| [`sdk/python`](sdk/python) | Zero-dependency Python SDK (`crucible-py`) |
| [`sdk/typescript`](sdk/typescript) | Zero-dependency TypeScript SDK (`@crucible/sdk`) |

---

## Measured Performance

| Metric | Target | Measured |
| --- | --- | --- |
| SQLite WAL Event Commit (`synchronous=FULL`) | `< 1.5 ms` | **`351.80 µs`** (Criterion `wal_and_replay`) |
| Offline Replay (20 steps) | `< 100 ms` | **`225.56 µs`** (Criterion `wal_and_replay`) |
| WASI Tool Cold Start | `< 5 ms` | **`< 5 ms`** (20-run average in `phase2_security`) |
| Release Binary Size (`crucible` / `crucibled`) | `< 40 MB` | **`21.68 MB` / `20.23 MB`** (Windows release build) |

---

## Quickstart

### 1. Build & Verify

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
PYTHONPATH=sdk/python python -m unittest discover -s sdk/python/tests -v
node --test sdk/typescript/tests/sdk.test.ts
```

### 2. Launch the Embedded Web Inspector UI

```bash
cargo run --bin crucible -- ui --open
```

Opens `http://127.0.0.1:7420/ui` with live SSE token streaming, WAL timeline inspection, interactive HITL Approve/Modify/Reject actions, `--fork-at` time-travel replay, and OTel span viewing.

### 3. Run, Crash-Recover, Replay & Fork via CLI

```bash
# Start a durable, budget-capped run
cargo run --bin crucible -- run \
  --agent support-triage \
  --provider mock \
  --manifest examples/coding_agent/crucible.toml \
  --max-tokens 50000 \
  --max-cost-usd 0.50 \
  --prompt "Inspect workspace safely"

# List, inspect, resume, replay offline, or fork from step 4
crucible list
crucible inspect <run_id>
crucible resume <run_id>
crucible replay <run_id>
crucible replay <run_id> --fork-at 4 --prompt "Updated system instructions"

# Export OpenTelemetry spans or push live to an OTLP collector
crucible export <run_id> --otel
crucible export <run_id> --push http://127.0.0.1:4318
```

### 4. Capability Manifest (`crucible.toml`)

```toml
[tool.github_issue_reader]
tier = "wasi"
module = "tools/github_reader.wasm"
max_fuel = 500_000_000
max_memory_mb = 64
timeout_ms = 5000
fs_read = []
fs_write = []
http_allow = ["https://api.github.com/repos/org/*"]
secrets = ["GITHUB_TOKEN"] # Host-injected only on allowlisted URLs

[mcp.filesystem]
command = "python3"
args = ["mcp_server.py"]
fs_read = ["./workspace"]
timeout_ms = 5000
```

### 5. HTTP Daemon (`crucibled`) & SDKs

Start the daemon with optional Bearer authentication, bounded concurrency, and live OTLP trace pushing:

```bash
cargo run --bin crucibled -- \
  --bind 127.0.0.1:7420 \
  --mock \
  --api-token my-secret-token \
  --otlp-endpoint http://127.0.0.1:4318
```

**Python (`sdk/python`):**

```python
from crucible_py import BudgetConfig, CrucibleClient

client = CrucibleClient("http://127.0.0.1:7420", api_token="my-secret-token")
run_id = client.start_run_async("Summarize WASI sandboxing", budget=BudgetConfig(max_tokens=20000))
for frame in client.stream_run(run_id):
    print(frame["event"], frame["data"])
```

**TypeScript (`sdk/typescript`):**

```ts
import { CrucibleClient } from "@crucible/sdk";

const client = new CrucibleClient({ baseUrl: "http://127.0.0.1:7420", apiToken: "my-secret-token" });
const runId = await client.startRunAsync("Summarize WASI sandboxing", { budget: { max_tokens: 20000 } });
await client.streamRun(runId, (ev) => console.log(ev.event, ev.data));
```

---

## Reference Examples

* [`examples/coding_agent`](examples/coding_agent) — Read-only WASI code inspector (`repo_reader.wasm`) + HITL-gated patch application
* [`examples/support_triage_agent`](examples/support_triage_agent) — Hybrid local-to-cloud routing + host-injected GitHub secret proxy (`github_reader.wasm`)
* [`examples/research_agent`](examples/research_agent) — Python SDK workflow against `crucibled` (`web_researcher.wasm`)

---

## License

MIT — see [LICENSE](LICENSE).
