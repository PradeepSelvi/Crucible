# Coding Agent Example

Demonstrates a durable, capability-sandboxed coding agent using WASI read-only repository inspection (`fs_read`), test execution, and Human-in-the-Loop (HITL) approval before applying file patches.

## Manifest (`crucible.toml`)

* `repo_reader` (WASI): Read-only access to `./src`, zero write permissions, zero network egress.
* `apply_patch` (Subprocess): Requires explicit human approval (`--approve-tool apply_patch`).

## Run

```bash
crucible run \
  --agent coding-agent \
  --manifest examples/coding_agent/crucible.toml \
  --approve-tool apply_patch \
  --max-cost-usd 0.50 \
  --prompt "Inspect the repository and propose a safe refactor"
```
