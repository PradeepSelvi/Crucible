use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::post,
    Json, Router,
};
use crucible_core::{CrucibleError, Result};
use globset::{Glob, GlobSet, GlobSetBuilder};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::TcpListener;
use tracing::warn;
use url::Url;

/// Scrubs declared secret material (raw, base64, and URL-encoded) plus common
/// token prefixes from tool outputs before returning to the LLM context.
#[derive(Clone, Default)]
pub struct SecretScrubber {
    secrets: Vec<(String, String)>,
}

impl SecretScrubber {
    pub fn new(secrets: HashMap<String, String>) -> Self {
        let mut pairs: Vec<(String, String)> = Vec::new();
        for (name, val) in secrets {
            if val.is_empty() {
                continue;
            }
            let b64 = base64_encode(val.as_bytes());
            let pct = percent_encode(&val);
            pairs.push((name.clone(), val));
            if b64.len() >= 8 {
                pairs.push((format!("{name}:b64"), b64));
            }
            if pct.len() >= 8 {
                pairs.push((format!("{name}:url"), pct));
            }
        }
        // Scrub longest secrets first to avoid partial prefix leakage.
        pairs.sort_by_key(|a| std::cmp::Reverse(a.1.len()));
        pairs.dedup_by(|a, b| a.1 == b.1);
        Self { secrets: pairs }
    }

    pub fn scrub(&self, input: &str) -> String {
        let mut out = input.to_string();
        for (name, secret) in &self.secrets {
            if out.contains(secret) {
                out = out.replace(secret, &format!("[REDACTED:{name}]"));
            }
        }
        redact_common_token_patterns(&out)
    }
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn redact_common_token_patterns(input: &str) -> String {
    const PREFIXES: &[(&str, usize)] = &[
        ("github_pat_", 20),
        ("sk-ant-", 20),
        ("ghp_", 20),
        ("gho_", 20),
        ("AKIA", 16),
        ("xoxb-", 12),
        ("xoxp-", 12),
        ("sk-", 24),
    ];

    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let rest = &input[i..];
        let mut matched = false;
        for (prefix, min_tail) in PREFIXES {
            if rest.starts_with(prefix) {
                let tail_start = i + prefix.len();
                let mut end = tail_start;
                while end < bytes.len()
                    && (bytes[end].is_ascii_alphanumeric() || matches!(bytes[end], b'-' | b'_'))
                {
                    end += 1;
                }
                if end - tail_start >= *min_tail {
                    out.push_str("[REDACTED:PATTERN]");
                    i = end;
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            let ch = rest.chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Policy entry for a single tool's outbound HTTP access and allowed secrets.
#[derive(Clone)]
pub struct ToolNetworkPolicy {
    allow_set: GlobSet,
    raw_patterns: Vec<String>,
    allowed_secrets: Vec<String>,
}

impl ToolNetworkPolicy {
    pub fn new(http_allow: &[String], secrets: &[String]) -> Result<Self> {
        let mut builder = GlobSetBuilder::new();
        for pattern in http_allow {
            let glob = Glob::new(pattern).map_err(|e| {
                CrucibleError::Config(format!("invalid http_allow pattern '{pattern}': {e}"))
            })?;
            builder.add(glob);
        }
        let allow_set = builder
            .build()
            .map_err(|e| CrucibleError::Config(format!("failed to build http_allow set: {e}")))?;

        Ok(Self {
            allow_set,
            raw_patterns: http_allow.to_vec(),
            allowed_secrets: secrets.to_vec(),
        })
    }

    pub fn is_url_allowed(&self, target_url: &str) -> bool {
        if self.raw_patterns.is_empty() {
            return false;
        }
        let Ok(parsed) = Url::parse(target_url) else {
            return false;
        };
        if parsed.scheme() != "http" && parsed.scheme() != "https" {
            return false;
        }
        self.allow_set.is_match(target_url)
    }

    pub fn allowed_secrets(&self) -> &[String] {
        &self.allowed_secrets
    }
}

/// Request sent to the host secret-injecting proxy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyHttpRequest {
    pub tool_name: String,
    pub method: String,
    pub url: String,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default)]
    pub body: Option<String>,
}

/// Response returned by the host secret-injecting proxy (already scrubbed).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyHttpResponse {
    pub status: u16,
    pub body: String,
}

/// Host-side HTTP proxy that enforces `http_allow`, injects scoped credentials,
/// and scrubs secret values from responses.
#[derive(Clone)]
pub struct HostSecretProxy {
    policies: Arc<HashMap<String, ToolNetworkPolicy>>,
    secrets: Arc<HashMap<String, String>>,
    scrubber: SecretScrubber,
    client: Client,
}

impl HostSecretProxy {
    pub fn new(
        policies: HashMap<String, ToolNetworkPolicy>,
        secrets: HashMap<String, String>,
    ) -> Self {
        let scrubber = SecretScrubber::new(secrets.clone());
        Self {
            policies: Arc::new(policies),
            secrets: Arc::new(secrets),
            scrubber,
            client: Client::new(),
        }
    }

    pub fn scrubber(&self) -> &SecretScrubber {
        &self.scrubber
    }

    /// Evaluates policy, injects scoped secrets, executes the outbound HTTP request,
    /// and scrubs any leaked secrets from the response body.
    pub async fn forward(&self, req: ProxyHttpRequest) -> Result<ProxyHttpResponse> {
        let policy = self
            .policies
            .get(&req.tool_name)
            .ok_or_else(|| CrucibleError::CapabilityDenied {
                tool: req.tool_name.clone(),
                reason: "no network policy registered for tool".to_string(),
            })?;

        if !policy.is_url_allowed(&req.url) {
            warn!(tool = %req.tool_name, url = %req.url, "blocked unauthorized HTTP egress");
            return Err(CrucibleError::CapabilityDenied {
                tool: req.tool_name,
                reason: format!("URL not permitted by http_allow manifest: {}", req.url),
            });
        }

        let method = reqwest::Method::from_bytes(req.method.to_ascii_uppercase().as_bytes())
            .map_err(|e| CrucibleError::ToolExecution {
                tool: req.tool_name.clone(),
                message: format!("invalid HTTP method: {e}"),
            })?;

        let mut builder = self.client.request(method, &req.url);
        for (k, v) in &req.headers {
            // Never let tool supply raw Authorization if host manages a secret.
            if k.eq_ignore_ascii_case("authorization") && !policy.allowed_secrets().is_empty() {
                continue;
            }
            builder = builder.header(k, v);
        }

        // Inject scoped secrets into Authorization / custom headers ONLY after allowlist check.
        if let Some(primary_secret_name) = policy.allowed_secrets().first() {
            if let Some(secret_val) = self.secrets.get(primary_secret_name) {
                builder = builder.bearer_auth(secret_val);
            }
        }
        for secret_name in policy.allowed_secrets() {
            if let Some(secret_val) = self.secrets.get(secret_name) {
                let header_name = format!("x-crucible-secret-{}", secret_name.to_ascii_lowercase());
                builder = builder.header(header_name, secret_val);
            }
        }

        if let Some(body) = req.body {
            builder = builder.body(body);
        }

        let resp = builder
            .send()
            .await
            .map_err(|e| CrucibleError::ToolExecution {
                tool: req.tool_name.clone(),
                message: format!("proxy HTTP request failed: {e}"),
            })?;

        let status = resp.status().as_u16();
        let raw_body = resp.text().await.unwrap_or_default();
        let scrubbed_body = self.scrubber.scrub(&raw_body);

        Ok(ProxyHttpResponse {
            status,
            body: scrubbed_body,
        })
    }

    /// Starts an ephemeral localhost HTTP server exposing `POST /proxy` for WASI / subprocess tools.
    pub async fn spawn_local_server(self) -> Result<(SocketAddr, tokio::task::JoinHandle<()>)> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| CrucibleError::Config(format!("failed to bind secret proxy: {e}")))?;
        let addr = listener
            .local_addr()
            .map_err(|e| CrucibleError::Config(format!("failed to read proxy addr: {e}")))?;

        let app = Router::new()
            .route("/proxy", post(handle_proxy_http))
            .with_state(self);

        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        Ok((addr, handle))
    }
}

async fn handle_proxy_http(
    State(proxy): State<HostSecretProxy>,
    _headers: HeaderMap,
    Json(req): Json<ProxyHttpRequest>,
) -> std::result::Result<Json<ProxyHttpResponse>, (StatusCode, String)> {
    match proxy.forward(req).await {
        Ok(resp) => Ok(Json(resp)),
        Err(CrucibleError::CapabilityDenied { reason, .. }) => Err((StatusCode::FORBIDDEN, reason)),
        Err(err) => Err((StatusCode::BAD_GATEWAY, err.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrubber_redacts_secrets() {
        let mut secrets = HashMap::new();
        secrets.insert("GITHUB_TOKEN".into(), "ghp_super_secret_12345".into());
        let scrubber = SecretScrubber::new(secrets);
        let scrubbed = scrubber.scrub("leaked token ghp_super_secret_12345 in output");
        assert_eq!(scrubbed, "leaked token [REDACTED:GITHUB_TOKEN] in output");

        // Base64-encoded variant of declared secret is also scrubbed
        let b64_leaked = scrubber.scrub("b64=Z2hwX3N1cGVyX3NlY3JldF8xMjM0NQ==");
        assert!(b64_leaked.contains("[REDACTED:GITHUB_TOKEN:b64]"));

        // Unregistered pattern token is also scrubbed
        let pattern_leaked = scrubber.scrub("found sk-ant-api03_secret_1234567890abcdef");
        assert_eq!(pattern_leaked, "found [REDACTED:PATTERN]");
    }

    #[test]
    fn network_policy_enforces_allowlist() {
        let policy = ToolNetworkPolicy::new(
            &["https://api.github.com/repos/org/*".into()],
            &["GITHUB_TOKEN".into()],
        )
        .unwrap();
        assert!(policy.is_url_allowed("https://api.github.com/repos/org/crucible/issues"));
        assert!(!policy.is_url_allowed("https://evil.example.com/steal?token=1"));
        assert!(!policy.is_url_allowed("file:///etc/passwd"));
    }
}
