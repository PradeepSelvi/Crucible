import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { CrucibleClient } from "../src/index.ts";

test("CrucibleClient startRun, startRunAsync, replayRun, and exportOtel", async () => {
  const server = http.createServer((req, res) => {
    const url = req.url ?? "";
    if (req.method === "GET" && url === "/health") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ status: "ok", service: "crucibled" }));
      return;
    }

    if (req.headers.authorization !== "Bearer ts-secret") {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "unauthorized" }));
      return;
    }

    if (req.method === "POST" && url === "/v1/runs") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          run_id: "ts-run-1",
          status: "completed",
          final_output: "Hello from TS SDK",
          pending_approval_id: null,
          pending_tool: null,
          budget_usage: { total_tokens: 30 },
          steps_executed: 1,
          replayed_events: 2,
        })
      );
      return;
    }

    if (req.method === "POST" && url === "/v1/runs/async") {
      res.writeHead(202, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ run_id: "ts-async-1", status: "running" }));
      return;
    }

    if (req.method === "POST" && url === "/v1/runs/ts-run-1/replay") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          source_run_id: "ts-run-1",
          executed_run_id: "ts-run-1",
          status: "completed",
          final_output: "Hello from TS SDK",
          messages: [],
          budget_usage: { total_tokens: 30 },
          replayed_steps: 1,
          forked_at: null,
          elapsed_ms: 1,
        })
      );
      return;
    }

    if (req.method === "GET" && url === "/v1/runs/ts-run-1/otel") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ resourceSpans: [{ scopeSpans: [{ spans: [{ name: "crucible.RunStarted" }] }] }] }));
      return;
    }

    if (req.method === "GET" && url === "/v1/runs/ts-run-1/stream") {
      res.writeHead(200, { "Content-Type": "text/event-stream" });
      res.end('event: token\ndata: {"delta":"Hi"}\n\nevent: done\ndata: {}\n\n');
      return;
    }

    res.writeHead(404);
    res.end();
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  assert(addr && typeof addr === "object");

  try {
    const client = new CrucibleClient({
      baseUrl: `http://127.0.0.1:${addr.port}`,
      apiToken: "ts-secret",
    });

    const health = await client.health();
    assert.equal(health.status, "ok");

    const run = await client.startRun("hello", { budget: { max_tokens: 5000 } });
    assert.equal(run.run_id, "ts-run-1");
    assert.equal(run.status, "completed");

    const asyncId = await client.startRunAsync("async hello");
    assert.equal(asyncId, "ts-async-1");

    const replay = await client.replayRun("ts-run-1");
    assert.equal(replay.final_output, "Hello from TS SDK");

    const otel = await client.exportOtel("ts-run-1");
    assert.equal((otel.resourceSpans as unknown[]).length, 1);

    const streamed: Array<{ event: string; data: Record<string, unknown> }> = [];
    await client.streamRun("ts-run-1", (ev) => streamed.push(ev));
    assert.equal(streamed[0].event, "token");
    assert.equal(streamed[0].data.delta, "Hi");
  } finally {
    server.close();
  }
});
