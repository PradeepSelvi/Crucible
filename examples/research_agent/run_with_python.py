from crucible_py import BudgetConfig, CrucibleClient


def main() -> None:
    client = CrucibleClient("http://127.0.0.1:7420")
    print("Daemon health:", client.health())

    outcome = client.start_run(
        "Summarize the architectural trade-offs of WASI capability sandboxing.",
        agent_name="research-agent",
        budget=BudgetConfig(max_tokens=20_000, max_cost_usd=0.25, max_steps=10),
    )
    print("Run outcome:", outcome)

    replay = client.replay_run(outcome.run_id)
    print(f"Offline replay finished in {replay.elapsed_ms} ms -> {replay.final_output}")

    otel = client.export_otel(outcome.run_id)
    span_count = len(otel["resourceSpans"][0]["scopeSpans"][0]["spans"])
    print(f"Exported {span_count} OpenTelemetry spans")


if __name__ == "__main__":
    main()
