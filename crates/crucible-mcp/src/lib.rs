use async_trait::async_trait;
use crucible_core::{
    AgentConfig, CrucibleError, EventStore, ExecutionEngine, ModelProvider, Result, ToolDefinition,
    ToolExecutor, ToolOutput, ToolRequest,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::process::Stdio;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use crucible_sandbox::subprocess::{attach_process_guard, configure_sandbox_command, ProcessSandboxGuard};
use tokio::sync::Mutex;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct JsonRpcRequest {
    jsonrpc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<Value>,
    method: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    params: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct JsonRpcResponse {
    jsonrpc: String,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct JsonRpcError {
    code: i64,
    message: String,
}

/// Configuration for connecting to a Tier-2 OS-sandboxed external MCP server over stdio.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpServerSpec {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub allowed_env: HashMap<String, String>,
    #[serde(default)]
    pub fs_read: Vec<String>,
    #[serde(default)]
    pub fs_write: Vec<String>,
    #[serde(default)]
    pub http_allow: Vec<String>,
    #[serde(default = "default_memory_mb")]
    pub max_memory_mb: usize,
    #[serde(default = "default_timeout")]
    pub timeout_ms: u64,
}

fn default_memory_mb() -> usize {
    256
}

fn default_timeout() -> u64 {
    10_000
}

/// Native MCP stdio JSON-RPC 2.0 client running external MCP servers inside a clean-env subprocess.
pub struct McpClient {
    name: String,
    timeout_ms: u64,
    next_id: AtomicI64,
    io: Mutex<McpProcessIo>,
    tools: Vec<ToolDefinition>,
}

struct McpProcessIo {
    _guard: Option<ProcessSandboxGuard>,
    _child: tokio::process::Child,
    stdin: tokio::process::ChildStdin,
    stdout: BufReader<tokio::process::ChildStdout>,
}

impl McpClient {
    /// Spawns the MCP server inside the Tier 2 OS-sandboxed subprocess container and completes the MCP handshake.
    pub async fn connect(spec: McpServerSpec) -> Result<Self> {
        let mut cmd = configure_sandbox_command(
            &spec.command,
            &spec.args,
            &spec.fs_read,
            &spec.fs_write,
            &spec.http_allow,
        );
        for (k, v) in &spec.allowed_env {
            cmd.env(k, v);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        let mut child = cmd.spawn().map_err(|e| CrucibleError::ToolExecution {
            tool: spec.name.clone(),
            message: format!("failed to spawn MCP server '{}': {e}", spec.command),
        })?;
        let guard = attach_process_guard(&child, spec.max_memory_mb);

        let stdin = child.stdin.take().ok_or_else(|| CrucibleError::ToolExecution {
            tool: spec.name.clone(),
            message: "failed to capture MCP stdin".to_string(),
        })?;
        let stdout = child.stdout.take().ok_or_else(|| CrucibleError::ToolExecution {
            tool: spec.name.clone(),
            message: "failed to capture MCP stdout".to_string(),
        })?;

        let mut client = Self {
            name: spec.name,
            timeout_ms: spec.timeout_ms,
            next_id: AtomicI64::new(1),
            io: Mutex::new(McpProcessIo {
                _guard: guard,
                _child: child,
                stdin,
                stdout: BufReader::new(stdout),
            }),
            tools: Vec::new(),
        };

        // MCP initialize handshake
        let _init = client
            .rpc_call(
                "initialize",
                Some(json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": { "name": "crucible", "version": "0.1.0" }
                })),
            )
            .await?;
        client.rpc_notify("notifications/initialized", None).await?;

        let list_res = client.rpc_call("tools/list", Some(json!({}))).await?;
        if let Some(arr) = list_res.get("tools").and_then(|v| v.as_array()) {
            client.tools = arr
                .iter()
                .filter_map(|item| {
                    let name = item.get("name")?.as_str()?.to_string();
                    let description = item
                        .get("description")
                        .and_then(|d| d.as_str())
                        .unwrap_or("")
                        .to_string();
                    let parameters = item
                        .get("inputSchema")
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object"}));
                    Some(ToolDefinition {
                        name,
                        description,
                        parameters,
                        requires_approval: false,
                    })
                })
                .collect();
        }

        Ok(client)
    }

    async fn rpc_notify(&self, method: &str, params: Option<Value>) -> Result<()> {
        let msg = JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: None,
            method: method.to_string(),
            params,
        };
        let line = format!("{}\n", serde_json::to_string(&msg)?);
        let mut io = self.io.lock().await;
        io.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| CrucibleError::ToolExecution {
                tool: self.name.clone(),
                message: format!("MCP write failed: {e}"),
            })?;
        io.stdin
            .flush()
            .await
            .map_err(|e| CrucibleError::ToolExecution {
                tool: self.name.clone(),
                message: format!("MCP flush failed: {e}"),
            })?;
        Ok(())
    }

    async fn rpc_call(&self, method: &str, params: Option<Value>) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let msg = JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(json!(id)),
            method: method.to_string(),
            params,
        };
        let line = format!("{}\n", serde_json::to_string(&msg)?);

        let mut io = self.io.lock().await;
        io.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| CrucibleError::ToolExecution {
                tool: self.name.clone(),
                message: format!("MCP write failed: {e}"),
            })?;
        io.stdin
            .flush()
            .await
            .map_err(|e| CrucibleError::ToolExecution {
                tool: self.name.clone(),
                message: format!("MCP flush failed: {e}"),
            })?;

        let mut resp_line = String::new();
        let read_fut = io.stdout.read_line(&mut resp_line);
        let bytes = tokio::time::timeout(Duration::from_millis(self.timeout_ms), read_fut)
            .await
            .map_err(|_| CrucibleError::ToolExecution {
                tool: self.name.clone(),
                message: format!("MCP call '{method}' timed out after {}ms", self.timeout_ms),
            })?
            .map_err(|e| CrucibleError::ToolExecution {
                tool: self.name.clone(),
                message: format!("MCP read failed: {e}"),
            })?;

        if bytes == 0 {
            return Err(CrucibleError::ToolExecution {
                tool: self.name.clone(),
                message: "MCP server closed stdout unexpectedly".to_string(),
            });
        }

        let parsed: JsonRpcResponse = serde_json::from_str(resp_line.trim())?;
        if let Some(err) = parsed.error {
            return Err(CrucibleError::ToolExecution {
                tool: self.name.clone(),
                message: format!("MCP error {}: {}", err.code, err.message),
            });
        }
        Ok(parsed.result.unwrap_or(Value::Null))
    }

    pub async fn call_tool(&self, tool_name: &str, arguments: Value) -> Result<ToolOutput> {
        let start = Instant::now();
        let res = self
            .rpc_call(
                "tools/call",
                Some(json!({
                    "name": tool_name,
                    "arguments": arguments,
                })),
            )
            .await?;

        let is_error = res
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let content = if let Some(blocks) = res.get("content").and_then(|v| v.as_array()) {
            blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            res.to_string()
        };

        Ok(ToolOutput {
            content,
            is_error,
            duration_ms: start.elapsed().as_millis() as u64,
        })
    }
}

#[async_trait]
impl ToolExecutor for McpClient {
    fn list_tools(&self) -> Vec<ToolDefinition> {
        self.tools.clone()
    }

    async fn execute(&self, request: &ToolRequest) -> Result<ToolOutput> {
        self.call_tool(&request.tool_name, request.arguments.clone())
            .await
    }
}

/// Native MCP Server exposing Crucible's durable agent workflows over JSON-RPC 2.0 lines.
pub struct McpServer<S, M, T>
where
    S: EventStore,
    M: ModelProvider,
    T: ToolExecutor,
{
    engine: Arc<ExecutionEngine<S, M, T>>,
    default_config: AgentConfig,
}

impl<S, M, T> McpServer<S, M, T>
where
    S: EventStore + 'static,
    M: ModelProvider + 'static,
    T: ToolExecutor + 'static,
{
    pub fn new(engine: Arc<ExecutionEngine<S, M, T>>, default_config: AgentConfig) -> Self {
        Self {
            engine,
            default_config,
        }
    }

    /// Processes a single JSON-RPC 2.0 request line and returns an optional JSON-RPC response line.
    pub async fn handle_line(&self, line: &str) -> Option<String> {
        let req: JsonRpcRequest = match serde_json::from_str(line) {
            Ok(r) => r,
            Err(e) => {
                let err = JsonRpcResponse {
                    jsonrpc: "2.0".to_string(),
                    id: Value::Null,
                    result: None,
                    error: Some(JsonRpcError {
                        code: -32700,
                        message: format!("parse error: {e}"),
                    }),
                };
                return serde_json::to_string(&err).ok();
            }
        };

        let id = match req.id {
            Some(id) => id,
            None => return None, // notification
        };

        let result: std::result::Result<Value, (i64, String)> = match req.method.as_str() {
            "initialize" => Ok(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "crucible-mcp", "version": "0.1.0" }
            })),
            "tools/list" => Ok(json!({
                "tools": [
                    {
                        "name": "crucible_run",
                        "description": "Start a durable, capability-sandboxed Crucible agent run",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "prompt": { "type": "string" },
                                "agent_name": { "type": "string" }
                            },
                            "required": ["prompt"]
                        }
                    },
                    {
                        "name": "crucible_resume",
                        "description": "Resume a crashed or suspended Crucible run by run_id",
                        "inputSchema": {
                            "type": "object",
                            "properties": { "run_id": { "type": "string" } },
                            "required": ["run_id"]
                        }
                    },
                    {
                        "name": "crucible_replay",
                        "description": "Deterministically replay a Crucible run offline from its WAL",
                        "inputSchema": {
                            "type": "object",
                            "properties": { "run_id": { "type": "string" } },
                            "required": ["run_id"]
                        }
                    }
                ]
            })),
            "tools/call" => self.handle_tool_call(req.params.unwrap_or(json!({}))).await,
            other => Err((-32601, format!("method not found: {other}"))),
        };

        let resp = match result {
            Ok(val) => JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id,
                result: Some(val),
                error: None,
            },
            Err((code, message)) => JsonRpcResponse {
                jsonrpc: "2.0".to_string(),
                id,
                result: None,
                error: Some(JsonRpcError { code, message }),
            },
        };

        serde_json::to_string(&resp).ok()
    }

    async fn handle_tool_call(&self, params: Value) -> std::result::Result<Value, (i64, String)> {
        let name = params
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or((-32602, "missing tool name".to_string()))?;
        let args = params.get("arguments").cloned().unwrap_or(json!({}));

        match name {
            "crucible_run" => {
                let prompt = args
                    .get("prompt")
                    .and_then(|v| v.as_str())
                    .ok_or((-32602, "missing prompt".to_string()))?;
                let mut cfg = self.default_config.clone();
                if let Some(a) = args.get("agent_name").and_then(|v| v.as_str()) {
                    cfg.agent_name = a.to_string();
                }
                let out = self
                    .engine
                    .start_run(&cfg, prompt)
                    .await
                    .map_err(|e| (-32000, e.to_string()))?;
                Ok(json!({
                    "content": [{ "type": "text", "text": serde_json::to_string_pretty(&out).unwrap_or_default() }],
                    "isError": false
                }))
            }
            "crucible_resume" => {
                let run_id = args
                    .get("run_id")
                    .and_then(|v| v.as_str())
                    .ok_or((-32602, "missing run_id".to_string()))?;
                let out = self
                    .engine
                    .resume_run(run_id, Some(&self.default_config))
                    .await
                    .map_err(|e| (-32000, e.to_string()))?;
                Ok(json!({
                    "content": [{ "type": "text", "text": serde_json::to_string_pretty(&out).unwrap_or_default() }],
                    "isError": false
                }))
            }
            "crucible_replay" => {
                let run_id = args
                    .get("run_id")
                    .and_then(|v| v.as_str())
                    .ok_or((-32602, "missing run_id".to_string()))?;
                let out = self
                    .engine
                    .replay_run(run_id, None, None, None)
                    .await
                    .map_err(|e| (-32000, e.to_string()))?;
                Ok(json!({
                    "content": [{ "type": "text", "text": serde_json::to_string_pretty(&out).unwrap_or_default() }],
                    "isError": false
                }))
            }
            other => Err((-32602, format!("unknown tool: {other}"))),
        }
    }

    /// Runs the MCP server reading JSON-RPC lines from stdin and writing responses to stdout.
    pub async fn serve_stdio(&self) -> Result<()> {
        let stdin = tokio::io::stdin();
        let mut stdout = tokio::io::stdout();
        let mut reader = BufReader::new(stdin).lines();
        while let Some(line) = reader
            .next_line()
            .await
            .map_err(|e| CrucibleError::Config(format!("stdin read failed: {e}")))?
        {
            if line.trim().is_empty() {
                continue;
            }
            if let Some(resp) = self.handle_line(&line).await {
                stdout
                    .write_all(format!("{resp}\n").as_bytes())
                    .await
                    .map_err(|e| CrucibleError::Config(format!("stdout write failed: {e}")))?;
                stdout
                    .flush()
                    .await
                    .map_err(|e| CrucibleError::Config(format!("stdout flush failed: {e}")))?;
            }
        }
        Ok(())
    }
}
