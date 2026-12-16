# Research Agent Example (Python SDK + `crucibled`)

Demonstrates driving a durable Crucible agent from Python in under 5 minutes using `crucibled` and `crucible_py`.

## Quickstart

1. Start the daemon (or pass `--mock` for offline verification):
   ```bash
   cargo run --bin crucibled -- --bind 127.0.0.1:7420 --mock
   ```
2. Run the Python script:
   ```bash
   PYTHONPATH=sdk/python python examples/research_agent/run_with_python.py
   ```
