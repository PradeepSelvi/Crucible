use crate::manifest::ToolCapabilitySpec;
use crate::proxy::{HostSecretProxy, ProxyHttpRequest};
use crucible_core::{CrucibleError, Result, ToolOutput};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use wasmtime::{Caller, Config, Engine, Module, Store, StoreLimits, StoreLimitsBuilder};
use wasmtime_wasi::pipe::{MemoryInputPipe, MemoryOutputPipe};
use wasmtime_wasi::preview1::{self, WasiP1Ctx};
use wasmtime_wasi::{DirPerms, FilePerms, WasiCtx, WasiCtxBuilder, WasiView};

struct SandboxState {
    wasi: WasiP1Ctx,
    limits: StoreLimits,
    tool_name: String,
    proxy: Option<HostSecretProxy>,
    rt_handle: tokio::runtime::Handle,
}

impl WasiView for SandboxState {
    fn ctx(&mut self) -> &mut WasiCtx {
        self.wasi.ctx()
    }
    fn table(&mut self) -> &mut wasmtime::component::ResourceTable {
        self.wasi.table()
    }
}

/// Tier 1 Strict WASI runtime powered by `wasmtime` with fuel metering,
/// memory caps, epoch interruption timeouts, capability-scoped filesystem mounts,
/// and a `crucible::http_request` host bridge backed by `HostSecretProxy`.
pub struct WasiSandbox {
    engine: Engine,
    module_cache: Mutex<HashMap<PathBuf, Module>>,
    _epoch_ticker: tokio::task::JoinHandle<()>,
}

impl WasiSandbox {
    pub fn new() -> Result<Self> {
        let mut config = Config::new();
        config.consume_fuel(true);
        config.epoch_interruption(true);

        let engine = Engine::new(&config)
            .map_err(|e| CrucibleError::Config(format!("wasmtime engine init failed: {e}")))?;

        // Background 10ms epoch ticker enables deterministic wall-clock timeout enforcement.
        let ticker_engine = engine.clone();
        let epoch_ticker = tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(10));
            loop {
                interval.tick().await;
                ticker_engine.increment_epoch();
            }
        });

        Ok(Self {
            engine,
            module_cache: Mutex::new(HashMap::new()),
            _epoch_ticker: epoch_ticker,
        })
    }

    /// Pre-compiles and caches a WASM module from bytes (used by tests & prewarming).
    pub fn compile_bytes(&self, bytes: &[u8]) -> Result<Module> {
        Module::from_binary(&self.engine, bytes).map_err(|e| CrucibleError::ToolExecution {
            tool: "wasi".to_string(),
            message: format!("failed to compile wasm module: {e}"),
        })
    }

    /// Loads (or retrieves from cache) a compiled `wasmtime::Module` from disk.
    pub fn load_module(&self, path: &Path) -> Result<Module> {
        let canonical = path.to_path_buf();
        {
            let cache = self.module_cache.lock().unwrap();
            if let Some(m) = cache.get(&canonical) {
                return Ok(m.clone());
            }
        }
        let bytes = std::fs::read(path).map_err(|e| CrucibleError::ToolExecution {
            tool: path.display().to_string(),
            message: format!("failed to read wasm module: {e}"),
        })?;
        let module = self.compile_bytes(&bytes)?;
        self.module_cache
            .lock()
            .unwrap()
            .insert(canonical, module.clone());
        Ok(module)
    }

    /// Executes a pre-compiled WASI module under strict capability limits.
    pub async fn execute_module(
        &self,
        tool_name: &str,
        module: &Module,
        spec: &ToolCapabilitySpec,
        input_json: &str,
        proxy_url: Option<&str>,
    ) -> Result<ToolOutput> {
        self.execute_module_with_proxy(tool_name, module, spec, input_json, proxy_url, None)
            .await
    }

    /// Executes a pre-compiled WASI module with an attached `HostSecretProxy` for
    /// in-sandbox `crucible::http_request` calls.
    pub async fn execute_module_with_proxy(
        &self,
        tool_name: &str,
        module: &Module,
        spec: &ToolCapabilitySpec,
        input_json: &str,
        proxy_url: Option<&str>,
        proxy: Option<HostSecretProxy>,
    ) -> Result<ToolOutput> {
        let start = Instant::now();
        let engine = self.engine.clone();
        let module = module.clone();
        let spec = spec.clone();
        let input_bytes = input_json.as_bytes().to_vec();
        let tool_name_owned = tool_name.to_string();
        let proxy_url_owned = proxy_url.map(|s| s.to_string());
        let rt_handle = tokio::runtime::Handle::current();

        tokio::task::spawn_blocking(move || {
            let stdin = MemoryInputPipe::new(input_bytes);
            let stdout = MemoryOutputPipe::new(1024 * 1024);
            let stderr = MemoryOutputPipe::new(256 * 1024);

            let mut wasi_builder = WasiCtxBuilder::new();
            wasi_builder
                .stdin(stdin)
                .stdout(stdout.clone())
                .stderr(stderr.clone());

            // Never inherit host env vars! Only expose proxy address if network allowlist is set.
            if let (Some(url), false) = (proxy_url_owned, spec.http_allow.is_empty()) {
                wasi_builder.env("CRUCIBLE_PROXY_URL", &url);
                wasi_builder.env("CRUCIBLE_TOOL_NAME", &tool_name_owned);
            }

            for read_dir in &spec.fs_read {
                let p = Path::new(read_dir);
                if !p.exists() {
                    return Err(CrucibleError::CapabilityDenied {
                        tool: tool_name_owned.clone(),
                        reason: format!("fs_read path does not exist: {read_dir}"),
                    });
                }
                wasi_builder
                    .preopened_dir(p, read_dir, DirPerms::READ, FilePerms::READ)
                    .map_err(|e| CrucibleError::CapabilityDenied {
                        tool: tool_name_owned.clone(),
                        reason: format!("failed to mount fs_read '{read_dir}': {e}"),
                    })?;
            }

            for write_dir in &spec.fs_write {
                let p = Path::new(write_dir);
                if !p.exists() {
                    return Err(CrucibleError::CapabilityDenied {
                        tool: tool_name_owned.clone(),
                        reason: format!("fs_write path does not exist: {write_dir}"),
                    });
                }
                wasi_builder
                    .preopened_dir(p, write_dir, DirPerms::all(), FilePerms::all())
                    .map_err(|e| CrucibleError::CapabilityDenied {
                        tool: tool_name_owned.clone(),
                        reason: format!("failed to mount fs_write '{write_dir}': {e}"),
                    })?;
            }

            let max_bytes = spec.max_memory_mb.saturating_mul(1024 * 1024);
            let limits = StoreLimitsBuilder::new().memory_size(max_bytes).build();
            let wasi = wasi_builder.build_p1();
            let mut store = Store::new(
                &engine,
                SandboxState {
                    wasi,
                    limits,
                    tool_name: tool_name_owned.clone(),
                    proxy,
                    rt_handle,
                },
            );
            store.limiter(|s| &mut s.limits);
            store
                .set_fuel(spec.max_fuel)
                .map_err(|e| CrucibleError::ToolExecution {
                    tool: tool_name_owned.clone(),
                    message: format!("failed to set fuel: {e}"),
                })?;

            // Epoch ticks every 10ms.
            let deadline_ticks = (spec.timeout_ms / 10).max(1);
            store.set_epoch_deadline(deadline_ticks);

            let mut linker = wasmtime::Linker::<SandboxState>::new(&engine);
            preview1::add_to_linker_sync(&mut linker, |s| &mut s.wasi).map_err(|e| {
                CrucibleError::ToolExecution {
                    tool: tool_name_owned.clone(),
                    message: format!("failed to link WASI p1: {e}"),
                }
            })?;
            link_crucible_http(&mut linker)?;

            let instance = linker.instantiate(&mut store, &module).map_err(|e| {
                CrucibleError::ToolExecution {
                    tool: tool_name_owned.clone(),
                    message: format!("WASI instantiation failed: {e}"),
                }
            })?;

            let start_fn = instance
                .get_typed_func::<(), ()>(&mut store, "_start")
                .map_err(|e| CrucibleError::ToolExecution {
                    tool: tool_name_owned.clone(),
                    message: format!("missing _start entrypoint: {e}"),
                })?;

            let exec_res = start_fn.call(&mut store, ());
            let duration_ms = start.elapsed().as_millis() as u64;

            let out_str = String::from_utf8_lossy(&stdout.contents()).to_string();
            let err_str = String::from_utf8_lossy(&stderr.contents()).to_string();

            match exec_res {
                Ok(()) => Ok(ToolOutput {
                    content: if out_str.is_empty() && !err_str.is_empty() {
                        err_str
                    } else {
                        out_str
                    },
                    is_error: false,
                    duration_ms,
                }),
                Err(trap) => {
                    let msg = format!("{trap:#}");
                    let is_wasi_exit_zero = msg.contains("Exited with i32 exit status 0");
                    if is_wasi_exit_zero {
                        return Ok(ToolOutput {
                            content: out_str,
                            is_error: false,
                            duration_ms,
                        });
                    }
                    Ok(ToolOutput {
                        content: format!(
                            "WASI sandbox terminated tool '{tool_name_owned}': {msg}{}",
                            if err_str.is_empty() {
                                String::new()
                            } else {
                                format!(" (stderr: {err_str})")
                            }
                        ),
                        is_error: true,
                        duration_ms,
                    })
                }
            }
        })
        .await
        .map_err(|e| CrucibleError::ToolExecution {
            tool: tool_name.to_string(),
            message: format!("sandbox worker panicked: {e}"),
        })?
    }
}

/// Links `crucible::http_request(method_ptr, method_len, url_ptr, url_len, body_ptr, body_len, resp_ptr, resp_cap) -> i32`
/// so WASI modules can issue HTTP requests strictly through `HostSecretProxy`.
/// Return codes:
/// * `>= 0`: number of bytes of JSON `{"status":u16,"body":string}` written to `resp_ptr`
/// * `-1`: denied by capability manifest (`http_allow` / missing proxy)
/// * `-2`: upstream HTTP or guest memory error
/// * `-3`: response exceeded `resp_cap`
fn link_crucible_http(linker: &mut wasmtime::Linker<SandboxState>) -> Result<()> {
    linker
        .func_wrap(
            "crucible",
            "http_request",
            |mut caller: Caller<'_, SandboxState>,
             method_ptr: i32,
             method_len: i32,
             url_ptr: i32,
             url_len: i32,
             body_ptr: i32,
             body_len: i32,
             resp_ptr: i32,
             resp_cap: i32|
             -> i32 {
                let Some(wasmtime::Extern::Memory(mem)) = caller.get_export("memory") else {
                    return -2;
                };

                let read_str = |ptr: i32, len: i32| -> Option<String> {
                    if ptr < 0 || len < 0 {
                        return None;
                    }
                    let mut buf = vec![0u8; len as usize];
                    mem.read(&caller, ptr as usize, &mut buf).ok()?;
                    String::from_utf8(buf).ok()
                };

                let Some(method) = read_str(method_ptr, method_len) else {
                    return -2;
                };
                let Some(url) = read_str(url_ptr, url_len) else {
                    return -2;
                };
                let body = if body_len > 0 {
                    read_str(body_ptr, body_len)
                } else {
                    None
                };

                let (proxy, tool_name, rt) = {
                    let st = caller.data();
                    (st.proxy.clone(), st.tool_name.clone(), st.rt_handle.clone())
                };

                let Some(proxy) = proxy else {
                    return -1;
                };

                let result = rt.block_on(proxy.forward(ProxyHttpRequest {
                    tool_name,
                    method,
                    url,
                    headers: HashMap::new(),
                    body,
                }));

                match result {
                    Ok(resp) => {
                        let Ok(encoded) = serde_json::to_vec(&resp) else {
                            return -2;
                        };
                        if resp_cap < 0 || encoded.len() > resp_cap as usize {
                            return -3;
                        }
                        if mem.write(&mut caller, resp_ptr as usize, &encoded).is_err() {
                            return -2;
                        }
                        encoded.len() as i32
                    }
                    Err(CrucibleError::CapabilityDenied { .. }) => -1,
                    Err(_) => -2,
                }
            },
        )
        .map_err(|e| CrucibleError::Config(format!("failed to link crucible::http_request: {e}")))?;
    Ok(())
}

/// Helper to create a shared `Arc<WasiSandbox>`.
pub fn shared_wasi_sandbox() -> Result<Arc<WasiSandbox>> {
    Ok(Arc::new(WasiSandbox::new()?))
}
