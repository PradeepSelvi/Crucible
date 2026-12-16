from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class CrucibleClientError(RuntimeError):
    """Raised when the crucibled HTTP API returns a non-2xx response or cannot be reached."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"crucibled HTTP {status}: {message}")
        self.status = status
        self.message = message


@dataclass
class BudgetConfig:
    max_tokens: Optional[int] = 100_000
    max_cost_usd: Optional[float] = 2.0
    max_steps: Optional[int] = 32
    max_tool_calls: Optional[int] = 64
    max_duration_ms: Optional[int] = 300_000


@dataclass
class RunOutcome:
    run_id: str
    status: str
    final_output: Optional[str]
    pending_approval_id: Optional[str]
    pending_tool: Optional[str]
    budget_usage: Dict[str, Any]
    steps_executed: int
    replayed_events: int

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunOutcome":
        return cls(
            run_id=data["run_id"],
            status=data["status"],
            final_output=data.get("final_output"),
            pending_approval_id=data.get("pending_approval_id"),
            pending_tool=data.get("pending_tool"),
            budget_usage=data.get("budget_usage", {}),
            steps_executed=data.get("steps_executed", 0),
            replayed_events=data.get("replayed_events", 0),
        )


@dataclass
class ReplayOutcome:
    source_run_id: str
    executed_run_id: str
    status: str
    final_output: Optional[str]
    messages: List[Dict[str, Any]]
    budget_usage: Dict[str, Any]
    replayed_steps: int
    forked_at: Optional[int]
    elapsed_ms: int

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReplayOutcome":
        return cls(
            source_run_id=data["source_run_id"],
            executed_run_id=data["executed_run_id"],
            status=data["status"],
            final_output=data.get("final_output"),
            messages=data.get("messages", []),
            budget_usage=data.get("budget_usage", {}),
            replayed_steps=data.get("replayed_steps", 0),
            forked_at=data.get("forked_at"),
            elapsed_ms=data.get("elapsed_ms", 0),
        )


class CrucibleClient:
    """Zero-dependency HTTP client for the Crucible execution daemon (`crucibled`)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:7420",
        timeout_s: float = 30.0,
        api_token: Optional[str] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.api_token = api_token

    def _request(
        self, method: str, path: str, payload: Optional[Dict[str, Any]] = None
    ) -> Any:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers: Dict[str, str] = {}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", errors="replace")
            raise CrucibleClientError(err.code, body) from err
        except urllib.error.URLError as err:
            raise CrucibleClientError(0, str(err.reason)) from err

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health")

    def list_runs(self) -> List[Dict[str, Any]]:
        return self._request("GET", "/v1/runs")

    def start_run(
        self,
        prompt: str,
        *,
        agent_name: str = "crucible-py-agent",
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        budget: Optional[BudgetConfig] = None,
        tools_requiring_approval: Optional[List[str]] = None,
    ) -> RunOutcome:
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "agent_name": agent_name,
            "tools_requiring_approval": tools_requiring_approval or [],
        }
        if system_prompt is not None:
            payload["system_prompt"] = system_prompt
        if model is not None:
            payload["model"] = model
        if budget is not None:
            payload["budget"] = asdict(budget)
        return RunOutcome.from_dict(self._request("POST", "/v1/runs", payload))

    def start_run_async(
        self,
        prompt: str,
        *,
        agent_name: str = "crucible-py-agent",
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        budget: Optional[BudgetConfig] = None,
        tools_requiring_approval: Optional[List[str]] = None,
    ) -> str:
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "agent_name": agent_name,
            "tools_requiring_approval": tools_requiring_approval or [],
        }
        if system_prompt is not None:
            payload["system_prompt"] = system_prompt
        if model is not None:
            payload["model"] = model
        if budget is not None:
            payload["budget"] = asdict(budget)
        resp = self._request("POST", "/v1/runs/async", payload)
        return resp["run_id"]

    def get_run(self, run_id: str) -> Dict[str, Any]:
        return self._request("GET", f"/v1/runs/{run_id}")

    def resume_run(self, run_id: str) -> RunOutcome:
        return RunOutcome.from_dict(self._request("POST", f"/v1/runs/{run_id}/resume", {}))

    def approve_run(
        self,
        run_id: str,
        approval_id: str,
        *,
        decision: str = "approved",
        reviewer: Optional[str] = None,
        reason: Optional[str] = None,
        new_arguments: Optional[Dict[str, Any]] = None,
        auto_resume: bool = True,
    ) -> Any:
        dec_obj: Dict[str, Any] = {"decision": decision}
        if reviewer is not None:
            dec_obj["reviewer"] = reviewer
        if decision == "rejected":
            dec_obj["reason"] = reason or "rejected via python SDK"
        elif decision == "approved" and reason is not None:
            dec_obj["note"] = reason
        elif decision == "modified":
            dec_obj["new_arguments"] = new_arguments or {}

        return self._request(
            "POST",
            f"/v1/runs/{run_id}/approve",
            {
                "approval_id": approval_id,
                "decision": dec_obj,
                "auto_resume": auto_resume,
            },
        )

    def replay_run(
        self,
        run_id: str,
        *,
        fork_at: Optional[int] = None,
        fork_prompt: Optional[str] = None,
    ) -> ReplayOutcome:
        payload: Dict[str, Any] = {}
        if fork_at is not None:
            payload["fork_at"] = fork_at
        if fork_prompt is not None:
            payload["fork_prompt"] = fork_prompt
        return ReplayOutcome.from_dict(
            self._request("POST", f"/v1/runs/{run_id}/replay", payload)
        )

    def export_otel(self, run_id: str) -> Dict[str, Any]:
        return self._request("GET", f"/v1/runs/{run_id}/otel")

    def stream_run(self, run_id: str):
        """Yields parsed SSE frames `{event, data}` from `GET /v1/runs/{run_id}/stream`."""
        url = f"{self.base_url}/v1/runs/{run_id}/stream"
        headers: Dict[str, str] = {}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            ev_name = "message"
            data_parts: List[str] = []
            for raw_line in resp:
                line = raw_line.decode("utf-8").rstrip("\r\n")
                if not line:
                    if data_parts:
                        yield {"event": ev_name, "data": json.loads("\n".join(data_parts))}
                        ev_name = "message"
                        data_parts = []
                    continue
                if line.startswith("event:"):
                    ev_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_parts.append(line[5:].strip())
