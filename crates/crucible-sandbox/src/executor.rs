use crate::manifest::{CapabilityManifestFile, IsolationTier, ToolCapabilitySpec};
use crate::proxy::{HostSecretProxy, ToolNetworkPolicy};
use crate::subprocess::run_sandboxed_subprocess;
use crate::wasi::WasiSandbox;
use async_trait::async_trait;
use crucible_core::{CrucibleError, Result, ToolDefinition, ToolExecutor, ToolOutput, ToolRequest};
use serde_json::Value;
use std::collections::HashMap;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

pub type TrustedToolFn =
    Arc<dyn Fn(Value) -> Pin<Box<dyn Future<Output = Result<ToolOutput>> + Send>> + Send + Sync>;

/// Unified capability-enforcing `ToolExecutor` spanning Tier 1 (WASI), Tier 2 (OS Subprocess),
/// and Tier 3 (In-Process Trusted closures, disabled in `--strict` mode).
pub struct SandboxedToolExecutor {
    manifest: CapabilityManifestFile,
    manifest_base_dir: PathBuf,
    wasi: Arc<WasiSandbox>,
    proxy: HostSecretProxy,
    proxy_url: Option<String>,
    trusted_handlers: HashMap<String, TrustedToolFn>,
    strict_mode: bool,
}

impl SandboxedToolExecutor {
    pub fn new(
        manifest: CapabilityManifestFile,
        manifest_base_dir: impl Into<PathBuf>,
        secrets: HashMap<String, String>,
        strict_mode: bool,
    ) -> Result<Self> {
        let mut policies = HashMap::new();
        for (name, spec) in &manifest.tool {
            policies.insert(
                name.clone(),
                ToolNetworkPolicy::new(&spec.http_allow, &spec.secrets)?,
            );
        }
        let proxy = HostSecretProxy::new(policies, secrets);
        let wasi = Arc::new(WasiSandbox::new()?);

        Ok(Self {
            manifest,
            manifest_base_dir: manifest_base_dir.into(),
            wasi,
            proxy,
            proxy_url: None,
            trusted_handlers: HashMap::new(),
            strict_mode,
        })
    }

    /// Starts the local host secret-injecting HTTP proxy so WASI modules can reach allowlisted URLs.
    pub async fn start_proxy(&mut self) -> Result<String> {
        let (addr, _handle) = self.proxy.clone().spawn_local_server().await?;
        let url = format!("http://{addr}/proxy");
        self.proxy_url = Some(url.clone());
        Ok(url)
    }

    pub fn proxy(&self) -> &HostSecretProxy {
        &self.proxy
    }

    pub fn wasi(&self) -> &Arc<WasiSandbox> {
        &self.wasi
    }

    /// Registers a Tier 3 in-process trusted closure (dev only; blocked when `strict_mode = true`).
    pub fn register_trusted_tool(
        &mut self,
        name: impl Into<String>,
        spec: ToolCapabilitySpec,
        handler: TrustedToolFn,
    ) {
        let name = name.into();
        let mut s = spec;
        s.tier = IsolationTier::Trusted;
        self.manifest.tool.insert(name.clone(), s);
        self.trusted_handlers.insert(name, handler);
    }

    fn resolve_module_path(&self, raw: &str) -> PathBuf {
        let p = PathBuf::from(raw);
        if p.is_absolute() {
            p
        } else {
            self.manifest_base_dir.join(p)
        }
    }
}

#[async_trait]
impl ToolExecutor for SandboxedToolExecutor {
    fn list_tools(&self) -> Vec<ToolDefinition> {
        self.manifest
            .tool
            .iter()
            .filter(|(_, spec)| !(self.strict_mode && spec.tier == IsolationTier::Trusted))
            .map(|(name, spec)| ToolDefinition {
                name: name.clone(),
                description: if spec.description.is_empty() {
                    format!("Sandboxed tool {name}")
                } else {
                    spec.description.clone()
                },
                parameters: spec.parameters.clone().unwrap_or_else(|| {
                    serde_json::json!({"type": "object", "additionalProperties": true})
                }),
                requires_approval: spec.requires_approval,
            })
            .collect()
    }

    async fn execute(&self, request: &ToolRequest) -> Result<ToolOutput> {
        let spec = self.manifest.tool.get(&request.tool_name).ok_or_else(|| {
            CrucibleError::CapabilityDenied {
                tool: request.tool_name.clone(),
                reason: "tool is not declared in capability manifest".to_string(),
            }
        })?;

        let raw_output = match spec.tier {
            IsolationTier::Wasi => {
                let mod_rel = spec.module.as_deref().ok_or_else(|| {
                    CrucibleError::Config(format!(
                        "WASI tool '{}' missing 'module' path",
                        request.tool_name
                    ))
                })?;
                let module_path = self.resolve_module_path(mod_rel);
                let module = self.wasi.load_module(&module_path)?;
                let input_json = serde_json::to_string(&request.arguments)?;
                self.wasi
                    .execute_module_with_proxy(
                        &request.tool_name,
                        &module,
                        spec,
                        &input_json,
                        self.proxy_url.as_deref(),
                        Some(self.proxy.clone()),
                    )
                    .await?
            }
            IsolationTier::Subprocess => {
                let input_json = serde_json::to_string(&request.arguments)?;
                run_sandboxed_subprocess(&request.tool_name, spec, &input_json).await?
            }
            IsolationTier::Trusted => {
                if self.strict_mode {
                    return Err(CrucibleError::CapabilityDenied {
                        tool: request.tool_name.clone(),
                        reason: "Tier 3 in-process trusted tools are disabled in --strict mode"
                            .to_string(),
                    });
                }
                let handler = self.trusted_handlers.get(&request.tool_name).ok_or_else(|| {
                    CrucibleError::ToolExecution {
                        tool: request.tool_name.clone(),
                        message: "trusted tool handler not registered".to_string(),
                    }
                })?;
                handler(request.arguments.clone()).await?
            }
        };

        // Always scrub secrets before returning tool output to the LLM context.
        Ok(ToolOutput {
            content: self.proxy.scrubber().scrub(&raw_output.content),
            is_error: raw_output.is_error,
            duration_ms: raw_output.duration_ms,
        })
    }
}
