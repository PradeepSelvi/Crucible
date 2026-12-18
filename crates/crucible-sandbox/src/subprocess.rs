use crate::manifest::ToolCapabilitySpec;
use crucible_core::{CrucibleError, Result, ToolOutput};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

/// Configures a `tokio::process::Command` with environment scrubbing and
/// platform-native Tier 2 OS sandboxing (macOS Seatbelt, Linux NO_NEW_PRIVS + Landlock,
/// Windows clean environment + Job Object attachment on spawn).
pub fn configure_sandbox_command(
    program: &str,
    args: &[String],
    fs_read: &[String],
    fs_write: &[String],
    http_allow: &[String],
) -> Command {
    let mut cmd = build_os_command(program, args, fs_read, fs_write, http_allow);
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

    if let Some(first_dir) = fs_write.first().or_else(|| fs_read.first()) {
        cmd.current_dir(first_dir);
    }

    cmd.kill_on_drop(true);
    cmd
}

/// Attaches OS-level post-spawn resource/tree controls (e.g. Win32 Job Object).
pub struct ProcessSandboxGuard {
    #[cfg(windows)]
    job_handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for ProcessSandboxGuard {}
#[cfg(windows)]
unsafe impl Sync for ProcessSandboxGuard {}

impl Drop for ProcessSandboxGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            if !self.job_handle.is_null() {
                windows_sys::Win32::Foundation::CloseHandle(self.job_handle);
            }
        }
    }
}

/// Applies post-spawn OS containment (Windows Job Objects with kill-on-close & memory cap).
pub fn attach_process_guard(
    #[allow(unused_variables)] child: &tokio::process::Child,
    #[allow(unused_variables)] max_memory_mb: usize,
) -> Option<ProcessSandboxGuard> {
    #[cfg(windows)]
    {
        use std::ptr::null_mut;
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
            SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
        };
        use windows_sys::Win32::System::Threading::{
            OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE,
        };

        let pid = child.id()?;
        unsafe {
            let job = CreateJobObjectW(null_mut(), null_mut());
            if job.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags =
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
            info.ProcessMemoryLimit = max_memory_mb.max(16) * 1024 * 1024;

            let ok_info = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const _,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            let proc_handle = OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid);
            if ok_info == 0 || proc_handle.is_null() {
                if !proc_handle.is_null() {
                    windows_sys::Win32::Foundation::CloseHandle(proc_handle);
                }
                windows_sys::Win32::Foundation::CloseHandle(job);
                return None;
            }
            let assigned = AssignProcessToJobObject(job, proc_handle);
            windows_sys::Win32::Foundation::CloseHandle(proc_handle);
            if assigned == 0 {
                windows_sys::Win32::Foundation::CloseHandle(job);
                return None;
            }
            Some(ProcessSandboxGuard { job_handle: job })
        }
    }
    #[cfg(not(windows))]
    {
        Some(ProcessSandboxGuard {})
    }
}

/// Tier 2 OS-Sandboxed Subprocess runner for legacy / MCP tools.
pub async fn run_sandboxed_subprocess(
    tool_name: &str,
    spec: &ToolCapabilitySpec,
    stdin_payload: &str,
) -> Result<ToolOutput> {
    let program = spec
        .command
        .as_deref()
        .ok_or_else(|| CrucibleError::Config(format!("subprocess tool '{tool_name}' missing 'command'")))?;

    let start = Instant::now();
    let mut cmd = configure_sandbox_command(
        program,
        &spec.args,
        &spec.fs_read,
        &spec.fs_write,
        &spec.http_allow,
    );
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| CrucibleError::ToolExecution {
        tool: tool_name.to_string(),
        message: format!("failed to spawn subprocess '{program}': {e}"),
    })?;

    let _guard = attach_process_guard(&child, spec.max_memory_mb);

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
fn build_os_command(
    program: &str,
    args: &[String],
    fs_read: &[String],
    fs_write: &[String],
    http_allow: &[String],
) -> Command {
    let escape_sbpl = |p: &str| -> String {
        let canon = std::fs::canonicalize(p)
            .map(|c| c.to_string_lossy().to_string())
            .unwrap_or_else(|_| p.to_string());
        canon.replace('\\', "\\\\").replace('"', "\\\"")
    };

    // Allow Apple dyld/Mach runtime initialization while denying user/temp FS and writes by default.
    let mut profile = String::from(
        "(version 1)\n(allow default)\n(deny file-write*)\n(allow file-write* (literal \"/dev/null\"))\n(deny file-read* (subpath \"/Users\") (subpath \"/private/tmp\") (subpath \"/private/var/folders\"))\n",
    );
    for r in fs_read {
        let esc = escape_sbpl(r);
        profile.push_str(&format!("(allow file-read* (subpath \"{esc}\"))\n"));
    }
    for w in fs_write {
        let esc = escape_sbpl(w);
        profile.push_str(&format!("(allow file-read* file-write* (subpath \"{esc}\"))\n"));
    }
    if http_allow.is_empty() {
        profile.push_str("(deny network-outbound)\n");
    }
    let mut cmd = Command::new("sandbox-exec");
    cmd.arg("-p").arg(profile).arg(program).args(args);
    cmd
}

#[cfg(not(target_os = "macos"))]
fn build_os_command(
    program: &str,
    args: &[String],
    fs_read: &[String],
    fs_write: &[String],
    _http_allow: &[String],
) -> Command {
    let mut cmd = Command::new(program);
    cmd.args(args);

    #[cfg(target_os = "linux")]
    {
        let read_paths = fs_read.to_vec();
        let write_paths = fs_write.to_vec();
        unsafe {
            cmd.pre_exec(move || {
                // 1. Disallow privilege escalation (required by Landlock & seccomp).
                if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                // 2. Enforce Landlock ABI v1 filesystem restrictions when paths are declared.
                if !read_paths.is_empty() || !write_paths.is_empty() {
                    apply_linux_landlock(&read_paths, &write_paths)?;
                }
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (fs_read, fs_write);
    }

    cmd
}

#[cfg(target_os = "linux")]
unsafe fn apply_linux_landlock(
    fs_read: &[String],
    fs_write: &[String],
) -> std::io::Result<()> {
    use std::ffi::CString;

    #[repr(C)]
    struct LandlockRulesetAttr {
        handled_access_fs: u64,
    }

    #[repr(C)]
    struct LandlockPathBeneathAttr {
        allowed_access: u64,
        parent_fd: i32,
    }

    const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;
    // Landlock ABI v1 access flags (bits 0..12)
    const ACCESS_FS_READ: u64 = (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 0);
    const ACCESS_FS_ALL_V1: u64 = (1 << 13) - 1;

    let attr = LandlockRulesetAttr {
        handled_access_fs: ACCESS_FS_ALL_V1,
    };
    let ruleset_fd = libc::syscall(
        libc::SYS_landlock_create_ruleset,
        &attr as *const _,
        std::mem::size_of::<LandlockRulesetAttr>(),
        0usize,
    );
    if ruleset_fd < 0 {
        let err = std::io::Error::last_os_error();
        // Gracefully skip only if host kernel < 5.13 lacks Landlock (ENOSYS/EOPNOTSUPP).
        if matches!(err.raw_os_error(), Some(libc::ENOSYS) | Some(libc::EOPNOTSUPP)) {
            return Ok(());
        }
        return Err(err);
    }
    let ruleset_fd = ruleset_fd as i32;

    let add_path_rule = |path: &str, access: u64| {
        let Ok(cpath) = CString::new(path) else {
            return;
        };
        let fd = libc::open(cpath.as_ptr(), libc::O_PATH | libc::O_CLOEXEC);
        if fd >= 0 {
            let rule = LandlockPathBeneathAttr {
                allowed_access: access,
                parent_fd: fd,
            };
            let _ = libc::syscall(
                libc::SYS_landlock_add_rule,
                ruleset_fd,
                LANDLOCK_RULE_PATH_BENEATH,
                &rule as *const _,
                0usize,
            );
            libc::close(fd);
        }
    };

    // Allow read/exec of standard system runtime dirs so dynamic binaries can start
    for sys_dir in ["/usr", "/lib", "/lib64", "/bin", "/etc/ssl"] {
        add_path_rule(sys_dir, ACCESS_FS_READ);
    }
    for r in fs_read {
        add_path_rule(r, ACCESS_FS_READ);
    }
    for w in fs_write {
        add_path_rule(w, ACCESS_FS_ALL_V1);
    }

    let res = libc::syscall(libc::SYS_landlock_restrict_self, ruleset_fd, 0usize);
    libc::close(ruleset_fd);
    if res < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}
