export interface BudgetConfig {
  max_tokens?: number | null;
  max_cost_usd?: number | null;
  max_steps?: number | null;
  max_tool_calls?: number | null;
  max_duration_ms?: number | null;
}

export interface BudgetUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cost_usd: number;
  steps: number;
  tool_calls: number;
}

export type RunStatus =
  | "running"
  | "suspended"
  | "completed"
  | "failed"
  | "budget_exceeded";

export interface RunOutcome {
  run_id: string;
  status: RunStatus;
  final_output: string | null;
  pending_approval_id: string | null;
  pending_tool: string | null;
  budget_usage: BudgetUsage;
  steps_executed: number;
  replayed_events: number;
}

export interface ReplayOutcome {
  source_run_id: string;
  executed_run_id: string;
  status: RunStatus;
  final_output: string | null;
  messages: Array<Record<string, unknown>>;
  budget_usage: BudgetUsage;
  replayed_steps: number;
  forked_at: number | null;
  elapsed_ms: number;
}

export interface StartRunOptions {
  agent_name?: string;
  system_prompt?: string;
  model?: string;
  budget?: BudgetConfig;
  tools_requiring_approval?: string[];
}

export type HumanApprovalDecision =
  | { decision: "approved"; reviewer?: string; note?: string }
  | { decision: "rejected"; reviewer?: string; reason: string }
  | { decision: "modified"; reviewer?: string; new_arguments: Record<string, unknown> };

export interface CrucibleClientOptions {
  baseUrl?: string;
  apiToken?: string;
  timeoutMs?: number;
}

export class CrucibleClientError extends Error {
  status: number;
  body: string;

  constructor(status: number, body: string) {
    super(`crucibled HTTP ${status}: ${body}`);
    this.name = "CrucibleClientError";
    this.status = status;
    this.body = body;
  }
}

export class CrucibleClient {
  private readonly baseUrl: string;
  private readonly apiToken: string | undefined;
  private readonly timeoutMs: number;

  constructor(options: CrucibleClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "http://127.0.0.1:7420").replace(/\/+$/, "");
    this.apiToken = options.apiToken;
    this.timeoutMs = options.timeoutMs ?? 30_000;
  }

  private async request<T>(method: string, path: string, body?: unknown): Promise<T> {
    const headers: Record<string, string> = {};
    if (body !== undefined) {
      headers["Content-Type"] = "application/json";
    }
    if (this.apiToken) {
      headers["Authorization"] = `Bearer ${this.apiToken}`;
    }

    const resp = await fetch(`${this.baseUrl}${path}`, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: AbortSignal.timeout(this.timeoutMs),
    });

    const text = await resp.text();
    if (!resp.ok) {
      throw new CrucibleClientError(resp.status, text);
    }
    return (text ? JSON.parse(text) : undefined) as T;
  }

  async health(): Promise<{ status: string; service: string; version?: string }> {
    return this.request("GET", "/health");
  }

  async listRuns(): Promise<Array<Record<string, unknown>>> {
    return this.request("GET", "/v1/runs");
  }

  async startRun(prompt: string, options: StartRunOptions = {}): Promise<RunOutcome> {
    return this.request("POST", "/v1/runs", {
      prompt,
      agent_name: options.agent_name ?? "crucible-ts-agent",
      system_prompt: options.system_prompt,
      model: options.model,
      budget: options.budget,
      tools_requiring_approval: options.tools_requiring_approval ?? [],
    });
  }

  async startRunAsync(prompt: string, options: StartRunOptions = {}): Promise<string> {
    const res = await this.request<{ run_id: string }>("POST", "/v1/runs/async", {
      prompt,
      agent_name: options.agent_name ?? "crucible-ts-agent",
      system_prompt: options.system_prompt,
      model: options.model,
      budget: options.budget,
      tools_requiring_approval: options.tools_requiring_approval ?? [],
    });
    return res.run_id;
  }

  async getRun(runId: string): Promise<Record<string, unknown>> {
    return this.request("GET", `/v1/runs/${encodeURIComponent(runId)}`);
  }

  async resumeRun(runId: string): Promise<RunOutcome> {
    return this.request("POST", `/v1/runs/${encodeURIComponent(runId)}/resume`, {});
  }

  async approveRun(
    runId: string,
    approvalId: string,
    decision: HumanApprovalDecision,
    autoResume = true
  ): Promise<RunOutcome | { status: string; run_id: string }> {
    return this.request("POST", `/v1/runs/${encodeURIComponent(runId)}/approve`, {
      approval_id: approvalId,
      decision,
      auto_resume: autoResume,
    });
  }

  async replayRun(
    runId: string,
    options: { fork_at?: number; fork_prompt?: string } = {}
  ): Promise<ReplayOutcome> {
    return this.request("POST", `/v1/runs/${encodeURIComponent(runId)}/replay`, options);
  }

  async exportOtel(runId: string): Promise<Record<string, unknown>> {
    return this.request("GET", `/v1/runs/${encodeURIComponent(runId)}/otel`);
  }

  async streamRun(
    runId: string,
    onEvent: (event: { event: string; data: Record<string, unknown> }) => void
  ): Promise<void> {
    const headers: Record<string, string> = {};
    if (this.apiToken) {
      headers["Authorization"] = `Bearer ${this.apiToken}`;
    }
    const resp = await fetch(`${this.baseUrl}/v1/runs/${encodeURIComponent(runId)}/stream`, {
      headers,
      signal: AbortSignal.timeout(this.timeoutMs),
    });
    if (!resp.ok || !resp.body) {
      throw new CrucibleClientError(resp.status, await resp.text());
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const frames = buf.split("\n\n");
      buf = frames.pop() ?? "";
      for (const frame of frames) {
        let evName = "message";
        let dataLine = "";
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) evName = line.slice(6).trim();
          if (line.startsWith("data:")) dataLine += line.slice(5).trim();
        }
        if (dataLine) {
          onEvent({ event: evName, data: JSON.parse(dataLine) as Record<string, unknown> });
        }
      }
    }
  }
}
