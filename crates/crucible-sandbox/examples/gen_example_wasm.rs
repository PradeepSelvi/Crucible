use std::path::Path;

const REPO_READER_WAT: &str = r#"
(module
  (import "wasi_snapshot_preview1" "fd_write"
    (func $fd_write (param i32 i32 i32 i32) (result i32)))
  (memory (export "memory") 1)
  (data (i32.const 16) "{\"status\":\"ok\",\"tool\":\"repo_reader\",\"note\":\"read-only WASI module\"}")
  (func (export "_start")
    (i32.store (i32.const 0) (i32.const 16))
    (i32.store (i32.const 4) (i32.const 68))
    (drop (call $fd_write (i32.const 1) (i32.const 0) (i32.const 1) (i32.const 8)))
  )
)
"#;

const GITHUB_READER_WAT: &str = r#"
(module
  (import "crucible" "http_request"
    (func $http_req (param i32 i32 i32 i32 i32 i32 i32 i32) (result i32)))
  (import "wasi_snapshot_preview1" "fd_write"
    (func $fd_write (param i32 i32 i32 i32) (result i32)))
  (memory (export "memory") 1)
  (data (i32.const 16) "GET")
  (data (i32.const 32) "https://api.github.com/repos/org/crucible/issues")
  (data (i32.const 128) "{\"status\":\"blocked_or_offline\"}")
  (func (export "_start")
    (local $n i32)
    (local.set $n (call $http_req
      (i32.const 16) (i32.const 3)
      (i32.const 32) (i32.const 48)
      (i32.const 0) (i32.const 0)
      (i32.const 512) (i32.const 4096)))
    (if (i32.gt_s (local.get $n) (i32.const 0))
      (then
        (i32.store (i32.const 0) (i32.const 512))
        (i32.store (i32.const 4) (local.get $n))
      )
      (else
        (i32.store (i32.const 0) (i32.const 128))
        (i32.store (i32.const 4) (i32.const 31))
      )
    )
    (drop (call $fd_write (i32.const 1) (i32.const 0) (i32.const 1) (i32.const 8)))
  )
)
"#;

const WEB_RESEARCHER_WAT: &str = r#"
(module
  (import "crucible" "http_request"
    (func $http_req (param i32 i32 i32 i32 i32 i32 i32 i32) (result i32)))
  (import "wasi_snapshot_preview1" "fd_write"
    (func $fd_write (param i32 i32 i32 i32) (result i32)))
  (memory (export "memory") 1)
  (data (i32.const 16) "GET")
  (data (i32.const 32) "https://docs.rs/wasmtime")
  (data (i32.const 128) "{\"status\":\"blocked_or_offline\"}")
  (func (export "_start")
    (local $n i32)
    (local.set $n (call $http_req
      (i32.const 16) (i32.const 3)
      (i32.const 32) (i32.const 24)
      (i32.const 0) (i32.const 0)
      (i32.const 512) (i32.const 4096)))
    (if (i32.gt_s (local.get $n) (i32.const 0))
      (then
        (i32.store (i32.const 0) (i32.const 512))
        (i32.store (i32.const 4) (local.get $n))
      )
      (else
        (i32.store (i32.const 0) (i32.const 128))
        (i32.store (i32.const 4) (i32.const 31))
      )
    )
    (drop (call $fd_write (i32.const 1) (i32.const 0) (i32.const 1) (i32.const 8)))
  )
)
"#;

fn write_wasm(out_path: &str, wat_src: &str) {
    let p = Path::new(out_path);
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let bytes = wat::parse_str(wat_src).unwrap();
    std::fs::write(p, bytes).unwrap();
    println!("wrote {} ({} bytes)", p.display(), std::fs::metadata(p).unwrap().len());
}

fn main() {
    write_wasm("examples/coding_agent/tools/repo_reader.wasm", REPO_READER_WAT);
    write_wasm(
        "examples/support_triage_agent/tools/github_reader.wasm",
        GITHUB_READER_WAT,
    );
    write_wasm(
        "examples/research_agent/tools/web_researcher.wasm",
        WEB_RESEARCHER_WAT,
    );
}
