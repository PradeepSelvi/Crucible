use crucible_core::{CrucibleError, Result, ToolDefinition};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

/// Isolation tier for a registered tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum IsolationTier {
    #[default]
    Wasi,
    Subprocess,
    Trusted,
}

/// Top-level TOML manifest file (`[tool.<name>]` and optional `[mcp.<name>]`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CapabilityManifestFile {
    #[serde(default)]
    pub tool: HashMap<String, ToolCapabilitySpec>,
    #[serde(default)]
    pub mcp: HashMap<String, McpToolManifestSpec>,
}

/// Declarative external MCP server entry inside `crucible.toml`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpToolManifestSpec {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub fs_read: Vec<String>,
    #[serde(default)]
    pub fs_write: Vec<String>,
    #[serde(default)]
    pub http_allow: Vec<String>,
    #[serde(default)]
    pub secrets: Vec<String>,
    #[serde(default = "default_max_memory_mb")]
    pub max_memory_mb: usize,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

/// Declarative capability manifest for a single tool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCapabilitySpec {
    #[serde(default)]
    pub tier: IsolationTier,
    #[serde(default)]
    pub module: Option<String>,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub parameters: Option<Value>,
    #[serde(default = "default_max_fuel")]
    pub max_fuel: u64,
    #[serde(default = "default_max_memory_mb")]
    pub max_memory_mb: usize,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default)]
    pub fs_read: Vec<String>,
    #[serde(default)]
    pub fs_write: Vec<String>,
    #[serde(default)]
    pub http_allow: Vec<String>,
    #[serde(default)]
    pub secrets: Vec<String>,
    #[serde(default)]
    pub requires_approval: bool,
}

fn default_max_fuel() -> u64 {
    500_000_000
}

fn default_max_memory_mb() -> usize {
    64
}

fn default_timeout_ms() -> u64 {
    5_000
}

impl Default for ToolCapabilitySpec {
    fn default() -> Self {
        Self {
            tier: IsolationTier::Wasi,
            module: None,
            command: None,
            args: Vec::new(),
            description: String::new(),
            parameters: None,
            max_fuel: default_max_fuel(),
            max_memory_mb: default_max_memory_mb(),
            timeout_ms: default_timeout_ms(),
            fs_read: Vec::new(),
            fs_write: Vec::new(),
            http_allow: Vec::new(),
            secrets: Vec::new(),
            requires_approval: false,
        }
    }
}

impl CapabilityManifestFile {
    pub fn from_toml_str(input: &str) -> Result<Self> {
        toml::from_str(input)
            .map_err(|e| CrucibleError::Config(format!("invalid capability manifest TOML: {e}")))
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            CrucibleError::Config(format!(
                "failed to read manifest {}: {e}",
                path.as_ref().display()
            ))
        })?;
        Self::from_toml_str(&raw)
    }

    pub fn tool_definitions(&self) -> Vec<ToolDefinition> {
        self.tool
            .iter()
            .map(|(name, spec)| ToolDefinition {
                name: name.clone(),
                description: if spec.description.is_empty() {
                    format!("Sandboxed tool {name}")
                } else {
                    spec.description.clone()
                },
                parameters: spec.parameters.clone().unwrap_or_else(|| {
                    json!({
                        "type": "object",
                        "properties": {},
                        "additionalProperties": true
                    })
                }),
                requires_approval: spec.requires_approval,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_trd_example_manifest() {
        let toml_src = r#"
[tool.github_issue_reader]
module = "tools/github_reader.wasm"
max_fuel = 500_000_000
max_memory_mb = 64
timeout_ms = 5000
fs_read = ["/workspace/docs"]
fs_write = []
http_allow = ["https://api.github.com/repos/org/*"]
secrets = ["GITHUB_TOKEN"]
"#;
        let parsed = CapabilityManifestFile::from_toml_str(toml_src).unwrap();
        let spec = parsed.tool.get("github_issue_reader").unwrap();
        assert_eq!(spec.module.as_deref(), Some("tools/github_reader.wasm"));
        assert_eq!(spec.max_fuel, 500_000_000);
        assert_eq!(spec.max_memory_mb, 64);
        assert_eq!(spec.timeout_ms, 5000);
        assert_eq!(spec.fs_read, vec!["/workspace/docs"]);
        assert!(spec.fs_write.is_empty());
        assert_eq!(spec.http_allow, vec!["https://api.github.com/repos/org/*"]);
        assert_eq!(spec.secrets, vec!["GITHUB_TOKEN"]);
    }
}
