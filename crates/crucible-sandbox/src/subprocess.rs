use crate::manifest::ToolCapabilitySpec;
use crucible_core::{CrucibleError, Result, ToolOutput};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

/// Tier 2 OS-Sandboxed Subprocess runner for legacy / MCP tools.
/// Strips environment variables (never leaks host secrets), enforces wall-clock
/// timeouts, and applies platform-native isolation where available.
pub async fn run_sandboxed_subprocess(
    tool_name: &str,
    spec: &ToolCapabilitySpec,
    stdin_payload: &str,
) -> Result<ToolOutput> {
    let program = spec.command.as_deref().ok_or_else(|| CrucibleError::Config {
        0: format!("subprocess tool '{tool_name}' missing 'command'"),
    })?;

    let start = Instant::now();
    let mut cmd = build_os_command(program, &spec.args, spec);
    cmd.env_clear();

    // Provide minimal non-secret OS environment so Python/Node runtimes locate stdlib/binaries.
    if let Ok(path) = std::env::var("PATH") {
        cmd.env("PATH", path);
    }
    #[cfg(windows)]
    {
        if let Ok(sysroot) = std::env::var("SystemRoot") {
            cmd.env("SystemRoot", sysroot);
        }
    }

    if let Some(first_dir) = spec.fs_write.first().or_else(|| spec.fs_read.first()) {
        cmd.current_dir(first_dir);
    }

    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd.spawn().map_err(|e| CrucibleError::ToolExecution {
        tool: tool_name.to_string(),
        message: format!("failed to spawn subprocess '{program}': {e}"),
    })?;

    if let Some(mut child_stdin) = child.stdin.take() {
        let _ = child_stdin.write_all(stdin_payload.as_bytes()).await;
        let _ = child_stdin.shutdown().await;
    }

    let timeout = Duration::from_millis(spec.timeout_ms.max(50));
    let output = match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(res) => res.map_err(|e| CrucibleError::ToolExecution {
            tool: tool_name.to_string(),
            message: format!("subprocess wait failed: {e}"),
        })?,
        Err(_) => {
            return Ok(ToolOutput {
                content: format!(
                    "subprocess tool '{tool_name}' timed out after {}ms",
                    spec.timeout_ms
                ),
                is_error: true,
                duration_ms: start.elapsed().as_millis() as u64,
            });
        }
    };

    let duration_ms = start.elapsed().as_millis() as u64;
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    if output.status.success() {
        Ok(ToolOutput {
            content: stdout,
            is_error: false,
            duration_ms,
        })
    } else {
        Ok(ToolOutput {
            content: format!(
                "subprocess exited with {}: {}",
                output.status,
                if stderr.is_empty() { stdout } else { stderr }
            ),
            is_error: true,
            duration_ms,
        })
    }
}

#[cfg(target_os = "macos")]
fn build_os_command(program: &str, args: &[String], spec: &ToolCapabilitySpec) -> Command {
    // Wrap with macOS Seatbelt sandbox-exec restricting writes and network unless explicitly listed.
    let mut profile = String::from("(version 1)\n(deny default)\n(allow process-exec)\n(allow process-fork)\n(allow sysctl-read)\n(allow file-read-metadata)\n");
    for r in &spec.fs_read {
        profile.push_str(&format!("(allow file-read* (subpath \"{r}\"))\n"));
    }
    for w in &spec.fs_write {
        profile.push_str(&format!("(allow file-read* file-write* (subpath \"{w}\"))\n"));
    }
    if !spec.http_allow.is_empty() {
        profile.push_str("(allow network-outbound)\n");
    }
    let mut cmd = Command::new("sandbox-exec");
    cmd.arg("-p").arg(profile).arg(program).args(args);
    cmd
}

#[cfg(not(target_os = "macos"))]
fn build_os_command(program: &str, args: &[String], _spec: &ToolCapabilitySpec) -> Command {
    let mut cmd = Command::new(program);
    cmd.args(args);
    #[cfg(target_os = "linux")]
    unsafe {
        // Prevent privilege escalation inside child processes on Linux.
        cmd.pre_exec(|| {
            // PR_SET_NO_NEW_PRIVS = 38
            if libc::prctl(38, 1, 0, 0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    cmd
}
