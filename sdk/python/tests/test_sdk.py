import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from crucible_py import BudgetConfig, CrucibleClient


class _MockDaemonHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok", "service": "crucibled"})
        elif self.path == "/v1/runs/run-1/otel":
            self._json(200, {"resourceSpans": [{"scopeSpans": [{"spans": [{"name": "crucible.RunStarted"}]}]}]})
        elif self.path == "/v1/runs/run-1/stream":
            sse = b'event: token\ndata: {"delta":"Hi"}\n\nevent: done\ndata: {}\n\n'
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/v1/runs":
            self._json(
                200,
                {
                    "run_id": "run-1",
                    "status": "completed",
                    "final_output": "Hello from crucibled",
                    "pending_approval_id": None,
                    "pending_tool": None,
                    "budget_usage": {"total_tokens": 42},
                    "steps_executed": 1,
                    "replayed_events": 2,
                },
            )
        elif self.path == "/v1/runs/async":
            if self.headers.get("Authorization") != "Bearer test-tok":
                self._json(401, {"error": "unauthorized"})
                return
            self._json(202, {"run_id": "run-async-1", "status": "running"})
        elif self.path == "/v1/runs/run-1/replay":
            self._json(
                200,
                {
                    "source_run_id": "run-1",
                    "executed_run_id": "run-1",
                    "status": "completed",
                    "final_output": "Hello from crucibled",
                    "messages": [],
                    "budget_usage": {"total_tokens": 42},
                    "replayed_steps": 1,
                    "forked_at": None,
                    "elapsed_ms": 1,
                },
            )
        else:
            self._json(404, {"error": "not found"})

    def _json(self, code: int, body: dict):
        raw = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format, *args):
        return


class TestCruciblePythonSdk(unittest.TestCase):
    def test_start_replay_and_otel(self):
        server = HTTPServer(("127.0.0.1", 0), _MockDaemonHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = CrucibleClient(
                f"http://127.0.0.1:{server.server_port}",
                api_token="test-tok",
            )
            self.assertEqual(client.health()["status"], "ok")
            outcome = client.start_run("test prompt", budget=BudgetConfig(max_tokens=1000))
            self.assertEqual(outcome.run_id, "run-1")
            self.assertEqual(outcome.status, "completed")
            async_id = client.start_run_async("async prompt")
            self.assertEqual(async_id, "run-async-1")
            replay = client.replay_run("run-1")
            self.assertEqual(replay.final_output, "Hello from crucibled")
            otel = client.export_otel("run-1")
            self.assertTrue(len(otel["resourceSpans"]) == 1)
            frames = list(client.stream_run("run-1"))
            self.assertEqual(frames[0]["event"], "token")
            self.assertEqual(frames[0]["data"]["delta"], "Hi")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
