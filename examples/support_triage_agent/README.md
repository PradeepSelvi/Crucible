# Support Triage Agent Example

Demonstrates hybrid inference routing (`--provider hybrid`: local Ollama for classification, automatic escalation to frontier cloud models for complex reasoning) paired with host-side secret injection for GitHub issues.

## Run

```bash
export GITHUB_TOKEN=ghp_example_token
export OPENAI_API_KEY=sk-example
crucible run \
  --agent support-triage \
  --provider hybrid \
  --manifest examples/support_triage_agent/crucible.toml \
  --strict \
  --prompt "Triage open customer bug reports in org/crucible"
```
