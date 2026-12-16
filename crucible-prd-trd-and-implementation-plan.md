# Crucible: Embedded, Durable, Capability-Sandboxed AI Agent Runtime

**Document Type:** Product Requirements Document (PRD), Technical Requirements Document (TRD), & Implementation Plan\
**Status:** Draft v1.0\
**Date:** December 16, 2026

---

# Part 1: Product Requirements Document (PRD)

## 1. Executive Summary & Vision

**Crucible** is a single-binary, systems-native execution kernel for autonomous AI agents. Sitting between raw LLM inference engines and application code, Crucible treats AI agents as untrusted, long-running operating system processes rather than trusted scripts. It eliminates the three primary failure modes of production AI agents—crash-induced state loss, unrestricted tool execution, and non-deterministic debugging—without requiring external orchestration infrastructure (no Redis, Temporal, or Docker-in-Docker).

## 2. Problem Statement

Engineering teams deploying autonomous AI agents into production face three recurring structural failures:

1. **Fragile State & Duplicate Side Effects:** Network timeouts, rate limits, or process crashes mid-workflow force full restarts, burning tokens and risking duplicate non-idempotent actions (e.g., charging a customer twice or sending duplicate emails).
2. **Prompt-Level Security Theater:** Relying on system prompts to prevent destructive actions fails under prompt injection or model hallucination. Agents running with ambient host credentials can read secrets or mutate production systems.
3. **Opaque, Expensive Debugging:** When an agent fails on step 11 of a 15-step workflow in production, engineers cannot reproduce the exact non-deterministic model outputs and tool states locally without re-spending API credits.

## 3. Target Personas

* **AI Platform / Infrastructure Engineers:** Need a lightweight, auditable runtime to enforce cost caps, security boundaries, and crash recovery across internal agent fleets.
* **Backend & Systems Developers (Rust/Go):** Want an embeddable, high-performance agent execution kernel with zero Python runtime bloat.
* **Application Developers (Python/TypeScript):** Want to keep writing agent logic in Python or TypeScript while offloading durability, sandboxing, and replay to a fast local daemon or native binding.

## 4. Functional Requirements

| Priority | Requirement | Description |
| --- | --- | --- |
| **P0** | **Durable Execution (WAL)** | Every LLM call, tool invocation, and state transition is persisted to an embedded write-ahead log (WAL). Crashed or paused runs resume from the exact last committed step. |
| **P0** | **Human-in-the-Loop (HITL) Suspend/Resume** | Agents can pause indefinitely waiting for external approval or webhooks with zero active memory/CPU consumption, resuming cleanly when triggered. |
| **P0** | **Capability-Based Tool Sandboxing** | Tools execute inside a WebAssembly (WASI) sandbox governed by a declarative capability manifest (explicit filesystem paths, allowed HTTP domains, CPU/memory limits). |
| **P0** | **Host-Side Secret Injection** | API keys and credentials are injected at the host HTTP proxy layer; neither the LLM context nor the sandboxed tool code ever reads raw secrets. |
| **P0** | **Deterministic Time-Travel Replay** | Developers can export a production execution log and replay it locally via CLI with zero LLM API calls, including forking execution from any historical step. |
| **P1** | **Budget & Latency Circuit Breakers** | Hard runtime limits on total tokens, dollar spend, tool call count, and wall-clock duration per agent run. |
| **P1** | **Hybrid Inference Routing** | Native support for OpenAI-compatible `/v1`, Anthropic Messages, and local inference servers (`mistral.rs`, Ollama) with rule-based fallback. |
| **P1** | **Native MCP Support** | Act as both an MCP client (consuming external tools) and an MCP server (exposing sandboxed Crucible workflows). |
| **P2** | **Cross-Language SDKs** | Thin Python (`PyO3` or gRPC) and TypeScript SDKs so non-Rust teams can adopt Crucible without rewriting application logic. |

## 5. Non-Functional Requirements

* **Portability:** Single statically linked binary for Linux (`x86_64`, `aarch64`) and macOS (`arm64`), under 40 MB.
* **Zero External Dependencies:** Runs out of the box with embedded SQLite (WAL mode) for local and single-node deployments.
* **Cold Start Overhead:** Sandbox instantiation for a WASI tool must complete in $< 5\text{ ms}$.
* **Observability:** Native OpenTelemetry (OTel) trace export and structured JSON logging for every step transition.

## 6. Success Metrics (KPIs)

* **Crash Recovery Fidelity:** $100\%$ of interrupted runs resume without duplicating committed side-effecting tool calls.
* **Replay Speed:** Replaying a 20-step agent trace offline completes in $< 100\text{ ms}$.
* **Security Isolation:** $0$ unauthorized host filesystem reads, network egress calls, or secret leaks in adversarial prompt-injection test suites.
* **Developer Adoption:** Time from binary download to first durable, sandboxed agent run $< 5\text{ minutes}$.

---

# Part 2: Technical Requirements Document (TRD)

## 1. Architectural Decision: Rust Core

Crucible will be implemented in **Rust** as an embeddable core library (`crucible-core`) paired with a standalone CLI/daemon (`crucibled`).

* **Rationale:** Native integration with `wasmtime` (sub-millisecond WASI cold starts and deterministic fuel metering), direct in-process linking potential for local inference/grammar engines (`mistral.rs`), strict compile-time state-machine safety, and clean cross-language distribution via `PyO3` (Python) and C ABI/N-API (TypeScript).

## 2. High-Level System Architecture

```text
+-----------------------------------------------------------------------+
|                       Client / SDK Layer                              |
|         [ Rust API ]   [ CLI ]   [ gRPC / HTTP ]   [ Python/TS ]      |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
|                      Crucible Execution Kernel                        |
|                                                                       |
|  +-----------------------+       +---------------------------------+  |
|  | Durable State Machine |<----->| Embedded Event Store (SQLite)   |  |
|  | (Tokio Async Runtime) |       | Append-Only WAL + Snapshots     |  |
|  +-----------+-----------+       +---------------------------------+  |
|              |                                                        |
|  +-----------v-----------+       +---------------------------------+  |
|  | Policy & Budget Gate  |       | Deterministic Replay Engine     |  |
|  | (Tokens, $, Timeouts) |       | (Mocked I/O + Step Forking)     |  |
|  +-----------+-----------+       +---------------------------------+  |
|              |                                                        |
+--------------+-----------------------------------+--------------------+
               |                                   |
+--------------v--------------+     +--------------v--------------------+
|   WASI Capability Sandbox   |     |      Hybrid Inference Router      |
|  - wasmtime + Fuel Metering |     |  - OpenAI / Anthropic / Local     |
|  - Virtual FS & Net Allow   |     |  - Host-Side Secret Proxy         |
|  - Progressive OS Fallback  |     |  - Structured Output Validation   |
+-----------------------------+     +-----------------------------------+
```

## 3. Core Subsystem Specifications

### 3.1 Durable Execution Engine & WAL Schema

Every agent run is modeled as a deterministic state machine driven by an append-only event log stored in embedded SQLite (`PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;`).

**Core Tables:**

* `runs (run_id TEXT PK, agent_name TEXT, status TEXT, created_at INT, updated_at INT, budget_json TEXT)`
* `events (event_id INT PK, run_id TEXT, step_index INT, event_type TEXT, idempotency_key TEXT UNIQUE, payload_json TEXT, timestamp_ms INT)`

**Event Types:** `RunStarted`, `ModelRequested`, `ModelResponded`, `ToolRequested`, `ToolCompleted`, `HumanApprovalRequested`, `HumanApprovalReceived`, `BudgetExceeded`, `RunCompleted`, `RunFailed`.

**Idempotency Guarantee:** Before executing any side-effecting tool, the engine computes a deterministic `idempotency_key = SHA256(run_id || step_index || tool_name || canonical_args)`. If a `ToolCompleted` event exists for that key, the cached output is returned immediately without re-execution.

### 3.2 Capability-Based Tool Sandboxing

Tools are executed across three progressive isolation tiers:

1. **Tier 1 — Strict WASI (Default for Production):** Powered by `wasmtime`. Each tool declares a TOML/JSON capability manifest:

   ```toml
   [tool.github_issue_reader]
   module = "tools/github_reader.wasm"
   max_fuel = 500_000_000
   max_memory_mb = 64
   timeout_ms = 5000
   fs_read = ["/workspace/docs"]
   fs_write = []
   http_allow = ["https://api.github.com/repos/org/*"]
   secrets = ["GITHUB_TOKEN"] # Injected by host proxy into Authorization header
   ```
2. **Tier 2 — OS-Sandboxed Subprocess (MCP Servers):** Out-of-process execution constrained via Linux `landlock`/`seccomp` or macOS Seatbelt for existing non-WASM MCP servers.
3. **Tier 3 — In-Process Trusted (Dev Only):** Native Rust closures for rapid local prototyping; explicitly disabled in `--strict` production mode.

### 3.3 Deterministic Time-Travel Replay

* **Capture:** All non-deterministic inputs (LLM completions, wall-clock timestamps, random seeds, HTTP/tool responses) are recorded verbatim in the `events` table.
* **Replay Mode:** Running `crucible replay <run_id>` instantiates the state machine with a `ReplayDriver` that feeds recorded payloads from SQLite instead of hitting network endpoints.
* **Fork Mode:** Running `crucible replay <run_id> --fork-at 5 --prompt new_system.txt` replays steps 0–4 deterministically from the log, then switches to live execution at step 5 with the modified prompt or policy.

### 3.4 Hybrid Inference Router & Budget Circuit Breakers

* **Providers:** Unified trait `ModelProvider` supporting OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and local endpoints (`mistral.rs`, Ollama).
* **Routing Rules:** Configurable policy to route low-complexity steps (classification, JSON repair, summarization) to local models and escalate to frontier cloud models on schema failure or explicit step tags.
* **Circuit Breakers:** Checked synchronously before every `ModelRequested` and `ToolRequested` event. Exceeding `max_cost_usd`, `max_tokens`, or `max_steps` halts execution cleanly with a `BudgetExceeded` event.

## 4. Security & Threat Model

* **Prompt Injection:** Treated as an expected input condition. Even if the LLM is fully compromised, it can only invoke registered tools within their WASI capability manifests.
* **Secret Exfiltration:** Tools cannot read environment variables. The host HTTP proxy injects credentials only when the destination URL matches the manifest's `http_allow` pattern, and strips known secret patterns from tool outputs before returning them to the LLM context.
* **Resource Exhaustion (DoS):** Infinite loops inside WASI tools are terminated deterministically via `wasmtime` fuel exhaustion and wall-clock epoch interruption.

## 5. Benchmark & Performance Targets

| Metric | Target | Measurement Method |
| --- | --- | --- |
| WASI Tool Cold Start | $< 5\text{ ms}$ (p99) | Criterion microbenchmark on minimal WASI module |
| WAL Event Commit Latency | $< 1.5\text{ ms}$ (p99) | SQLite WAL `synchronous=FULL` on local NVMe |
| Offline Replay (20 steps) | $< 100\text{ ms}$ | End-to-end CLI replay benchmark |
| Idle Parked Agent Memory | $< 4\text{ KB}$ per agent | 10,000 suspended HITL runs stored on disk |
| Binary Size (Release) | $< 40\text{ MB}$ | `cargo build --release` stripped binary |

---

# Part 3: Implementation & Delivery Plan

## 1. 12-Week Phased Roadmap

### Phase 1: Durable Execution Core (Weeks 1–4)

**Objective:** Ship a working, crash-resilient state machine with offline deterministic replay.

* **Week 1:** Initialize Rust workspace (`crucible-core`, `crucible-store`, `crucible-cli`). Define core state-machine traits and event schema.
* **Week 2:** Implement embedded SQLite WAL store, idempotency key hashing, and crash-recovery hydration logic.
* **Week 3:** Build minimal OpenAI-compatible and Anthropic model clients with token/cost accounting and budget circuit breakers.
* **Week 4:** Implement `crucible run`, `crucible resume`, and `crucible replay` (including `--fork-at`). Write chaos tests simulating `SIGKILL` mid-run.
* **Phase 1 Exit Criteria:** An agent survives forced process termination at any step and resumes without re-calling prior LLM steps; offline replay runs in $< 100\text{ ms}$.

### Phase 2: Capability Sandbox & Security Boundary (Weeks 5–8)

**Objective:** Enforce hard OS/WASI security boundaries and host-side secret management.

* **Week 5:** Integrate `wasmtime` with fuel metering, memory caps, and epoch-based timeouts.
* **Week 6:** Implement declarative capability manifests (TOML parser) for virtual filesystem mounts (`fs_read`/`fs_write`) and network allowlists.
* **Week 7:** Build the host-side HTTP proxy with URL-scoped secret injection and output secret scrubbing.
* **Week 8:** Add Human-in-the-Loop (HITL) suspend/resume webhooks and build an adversarial prompt-injection security test suite.
* **Phase 2 Exit Criteria:** WASI tool cold start $< 5\text{ ms}$; adversarial test suite confirms zero unauthorized file access, network egress, or secret leakage.

### Phase 3: Hybrid Routing & Ecosystem Bridge (Weeks 9–12)

**Objective:** Connect Crucible to the broader AI ecosystem (MCP, local models, Python/TS).

* **Week 9:** Implement native MCP client/server support and OS-sandboxed subprocess execution (Tier 2) for legacy MCP tools.
* **Week 10:** Add hybrid local-to-cloud inference routing (`mistral.rs` / Ollama integration) with automatic fallback policies.
* **Week 11:** Expose gRPC/HTTP daemon API (`crucibled`) and build the first thin Python SDK (`crucible-py`) with OpenTelemetry trace export.
* **Week 12:** Finalize documentation, publish benchmark suite, build 3 reference examples (Coding Agent, Support Triage Agent, Research Agent), and tag `v0.1.0`.
* **Phase 3 Exit Criteria:** Python developers can define and run a durable, WASI-sandboxed agent via `crucibled` in under 5 minutes.

## 2. Risk Register & Mitigations

| Risk | Impact | Likelihood | Mitigation |
| --- | --- | --- | --- |
| **WASM Tooling Friction** (users don't want to compile tools to WASI) | High | High | Support Tier 2 OS-sandboxed MCP subprocesses so existing Python/Node MCP tools work out of the box. |
| **Provider API Churn** | Medium | High | Restrict native adapters to OpenAI `/v1`, Anthropic Messages, and MCP; delegate exotic providers to external gateways. |
| **SQLite Write Contention** (high concurrency) | Medium | Medium | Batch non-critical telemetry, use WAL mode with busy timeouts, and design `EventStore` as a trait to allow a PostgreSQL backend in `v0.2`. |
| **Scope Creep into UI/Eval Platforms** | High | Medium | Keep v0.1 strictly CLI + kernel + OTel export; rely on existing OTel viewers (Jaeger, Phoenix, Langfuse) for UI. |