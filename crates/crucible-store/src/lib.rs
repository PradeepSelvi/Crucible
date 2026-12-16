use async_trait::async_trait;
use crucible_core::{
    CrucibleError, EventPayload, EventRecord, EventStore, EventType, ExportedRun, NewEvent,
    Result, RunRecord, RunStatus,
};
use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Embedded SQLite write-ahead log (`WAL`) implementation of `EventStore`.
#[derive(Clone)]
pub struct SqliteEventStore {
    conn: Arc<Mutex<Connection>>,
}

impl SqliteEventStore {
    /// Opens (or creates) a SQLite WAL database at `path` and ensures the schema exists.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| CrucibleError::Store(format!("failed to create db dir: {e}")))?;
            }
        }
        let conn = Connection::open(path)
            .map_err(|e| CrucibleError::Store(format!("failed to open sqlite db: {e}")))?;
        Self::init_connection(conn)
    }

    /// Opens an in-memory SQLite store (useful for fast unit tests and offline replay).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()
            .map_err(|e| CrucibleError::Store(format!("failed to open memory db: {e}")))?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            r#"
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            PRAGMA busy_timeout=5000;
            PRAGMA foreign_keys=ON;

            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                agent_name TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                budget_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                payload_json TEXT NOT NULL,
                timestamp_ms INTEGER NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS snapshots (
                run_id TEXT PRIMARY KEY,
                last_event_id INTEGER NOT NULL,
                state_json TEXT NOT NULL,
                updated_at INTEGER NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_events_run_id ON events (run_id, event_id);
            CREATE INDEX IF NOT EXISTS idx_events_step ON events (run_id, step_index);
            CREATE INDEX IF NOT EXISTS idx_runs_status ON runs (status, updated_at);
            "#,
        )
        .map_err(|e| CrucibleError::Store(format!("failed to initialize sqlite schema: {e}")))?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Returns the active SQLite journal mode (e.g., `"wal"` or `"memory"`).
    pub fn journal_mode(&self) -> Result<String> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| CrucibleError::Store(format!("db lock poisoned: {e}")))?;
        let mode: String = conn
            .query_row("PRAGMA journal_mode;", [], |row| row.get(0))
            .map_err(|e| CrucibleError::Store(format!("pragma query failed: {e}")))?;
        Ok(mode)
    }

    async fn run_blocking<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce(&Connection) -> Result<T> + Send + 'static,
        T: Send + 'static,
    {
        let conn = Arc::clone(&self.conn);
        tokio::task::spawn_blocking(move || {
            let guard = conn
                .lock()
                .map_err(|e| CrucibleError::Store(format!("db lock poisoned: {e}")))?;
            f(&guard)
        })
        .await
        .map_err(|e| CrucibleError::Store(format!("blocking db task failed: {e}")))?
    }
}

fn map_event_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<EventRecord> {
    let event_id: i64 = row.get(0)?;
    let run_id: String = row.get(1)?;
    let step_index: i64 = row.get(2)?;
    let event_type_str: String = row.get(3)?;
    let idempotency_key: String = row.get(4)?;
    let payload_json: String = row.get(5)?;
    let timestamp_ms: i64 = row.get(6)?;

    let event_type = EventType::from_str_value(&event_type_str).ok_or_else(|| {
        rusqlite::Error::FromSqlConversionFailure(
            3,
            rusqlite::types::Type::Text,
            format!("unknown event type: {event_type_str}").into(),
        )
    })?;
    let payload: EventPayload = serde_json::from_str(&payload_json).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(5, rusqlite::types::Type::Text, Box::new(e))
    })?;

    Ok(EventRecord {
        event_id,
        run_id,
        step_index: step_index.max(0) as u64,
        event_type,
        idempotency_key,
        payload,
        timestamp_ms,
    })
}

fn map_run_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<RunRecord> {
    let run_id: String = row.get(0)?;
    let agent_name: String = row.get(1)?;
    let status_str: String = row.get(2)?;
    let created_at: i64 = row.get(3)?;
    let updated_at: i64 = row.get(4)?;
    let budget_json: String = row.get(5)?;

    let status = RunStatus::from_str_value(&status_str).ok_or_else(|| {
        rusqlite::Error::FromSqlConversionFailure(
            2,
            rusqlite::types::Type::Text,
            format!("unknown run status: {status_str}").into(),
        )
    })?;
    let budget = serde_json::from_str(&budget_json).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(5, rusqlite::types::Type::Text, Box::new(e))
    })?;

    Ok(RunRecord {
        run_id,
        agent_name,
        status,
        created_at,
        updated_at,
        budget,
    })
}

#[async_trait]
impl EventStore for SqliteEventStore {
    async fn create_run(&self, run: &RunRecord) -> Result<()> {
        let run = run.clone();
        self.run_blocking(move |conn| {
            let budget_json = serde_json::to_string(&run.budget)?;
            conn.execute(
                "INSERT INTO runs (run_id, agent_name, status, created_at, updated_at, budget_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    run.run_id,
                    run.agent_name,
                    run.status.as_str(),
                    run.created_at,
                    run.updated_at,
                    budget_json
                ],
            )
            .map_err(|e| CrucibleError::Store(format!("create_run failed: {e}")))?;
            Ok(())
        })
        .await
    }

    async fn update_run_status(
        &self,
        run_id: &str,
        status: RunStatus,
        updated_at_ms: i64,
    ) -> Result<()> {
        let run_id = run_id.to_string();
        self.run_blocking(move |conn| {
            conn.execute(
                "UPDATE runs SET status = ?1, updated_at = ?2 WHERE run_id = ?3",
                params![status.as_str(), updated_at_ms, run_id],
            )
            .map_err(|e| CrucibleError::Store(format!("update_run_status failed: {e}")))?;
            Ok(())
        })
        .await
    }

    async fn get_run(&self, run_id: &str) -> Result<Option<RunRecord>> {
        let run_id = run_id.to_string();
        self.run_blocking(move |conn| {
            conn.query_row(
                "SELECT run_id, agent_name, status, created_at, updated_at, budget_json
                 FROM runs WHERE run_id = ?1",
                params![run_id],
                map_run_row,
            )
            .optional()
            .map_err(|e| CrucibleError::Store(format!("get_run failed: {e}")))
        })
        .await
    }

    async fn list_runs(&self, limit: usize) -> Result<Vec<RunRecord>> {
        self.run_blocking(move |conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT run_id, agent_name, status, created_at, updated_at, budget_json
                     FROM runs ORDER BY updated_at DESC LIMIT ?1",
                )
                .map_err(|e| CrucibleError::Store(format!("list_runs prepare failed: {e}")))?;
            let rows = stmt
                .query_map(params![limit as i64], map_run_row)
                .map_err(|e| CrucibleError::Store(format!("list_runs query failed: {e}")))?;
            let mut runs = Vec::new();
            for row in rows {
                runs.push(row.map_err(|e| CrucibleError::Store(e.to_string()))?);
            }
            Ok(runs)
        })
        .await
    }

    async fn list_runs_by_status(&self, status: RunStatus, limit: usize) -> Result<Vec<RunRecord>> {
        self.run_blocking(move |conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT run_id, agent_name, status, created_at, updated_at, budget_json
                     FROM runs WHERE status = ?1 ORDER BY updated_at ASC LIMIT ?2",
                )
                .map_err(|e| CrucibleError::Store(format!("list_runs_by_status prepare failed: {e}")))?;
            let rows = stmt
                .query_map(params![status.as_str(), limit as i64], map_run_row)
                .map_err(|e| CrucibleError::Store(format!("list_runs_by_status query failed: {e}")))?;
            let mut runs = Vec::new();
            for row in rows {
                runs.push(row.map_err(|e| CrucibleError::Store(e.to_string()))?);
            }
            Ok(runs)
        })
        .await
    }

    async fn append_event(&self, event: NewEvent) -> Result<EventRecord> {
        self.run_blocking(move |conn| {
            let payload_json = serde_json::to_string(&event.payload)?;
            conn.execute(
                "INSERT OR IGNORE INTO events
                 (run_id, step_index, event_type, idempotency_key, payload_json, timestamp_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    event.run_id,
                    event.step_index as i64,
                    event.event_type.as_str(),
                    event.idempotency_key,
                    payload_json,
                    event.timestamp_ms,
                ],
            )
            .map_err(|e| CrucibleError::Store(format!("append_event failed: {e}")))?;

            conn.query_row(
                "SELECT event_id, run_id, step_index, event_type, idempotency_key, payload_json, timestamp_ms
                 FROM events WHERE idempotency_key = ?1",
                params![event.idempotency_key],
                map_event_row,
            )
            .map_err(|e| CrucibleError::Store(format!("fetch appended event failed: {e}")))
        })
        .await
    }

    async fn get_events(&self, run_id: &str) -> Result<Vec<EventRecord>> {
        let run_id = run_id.to_string();
        self.run_blocking(move |conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT event_id, run_id, step_index, event_type, idempotency_key, payload_json, timestamp_ms
                     FROM events WHERE run_id = ?1 ORDER BY event_id ASC",
                )
                .map_err(|e| CrucibleError::Store(format!("get_events prepare failed: {e}")))?;
            let rows = stmt
                .query_map(params![run_id], map_event_row)
                .map_err(|e| CrucibleError::Store(format!("get_events query failed: {e}")))?;
            let mut events = Vec::new();
            for row in rows {
                events.push(row.map_err(|e| CrucibleError::Store(e.to_string()))?);
            }
            Ok(events)
        })
        .await
    }

    async fn get_events_after(&self, run_id: &str, after_event_id: i64) -> Result<Vec<EventRecord>> {
        let run_id = run_id.to_string();
        self.run_blocking(move |conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT event_id, run_id, step_index, event_type, idempotency_key, payload_json, timestamp_ms
                     FROM events WHERE run_id = ?1 AND event_id > ?2 ORDER BY event_id ASC",
                )
                .map_err(|e| CrucibleError::Store(format!("get_events_after prepare failed: {e}")))?;
            let rows = stmt
                .query_map(params![run_id, after_event_id], map_event_row)
                .map_err(|e| CrucibleError::Store(format!("get_events_after query failed: {e}")))?;
            let mut events = Vec::new();
            for row in rows {
                events.push(row.map_err(|e| CrucibleError::Store(e.to_string()))?);
            }
            Ok(events)
        })
        .await
    }

    async fn save_snapshot(
        &self,
        run_id: &str,
        last_event_id: i64,
        state_json: &str,
        updated_at_ms: i64,
    ) -> Result<()> {
        let run_id = run_id.to_string();
        let state_json = state_json.to_string();
        self.run_blocking(move |conn| {
            conn.execute(
                "INSERT OR REPLACE INTO snapshots (run_id, last_event_id, state_json, updated_at)
                 VALUES (?1, ?2, ?3, ?4)",
                params![run_id, last_event_id, state_json, updated_at_ms],
            )
            .map_err(|e| CrucibleError::Store(format!("save_snapshot failed: {e}")))?;
            Ok(())
        })
        .await
    }

    async fn load_snapshot(&self, run_id: &str) -> Result<Option<(i64, String)>> {
        let run_id = run_id.to_string();
        self.run_blocking(move |conn| {
            conn.query_row(
                "SELECT last_event_id, state_json FROM snapshots WHERE run_id = ?1",
                params![run_id],
                |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
            )
            .optional()
            .map_err(|e| CrucibleError::Store(format!("load_snapshot failed: {e}")))
        })
        .await
    }

    async fn find_by_idempotency_key(&self, idempotency_key: &str) -> Result<Option<EventRecord>> {
        let key = idempotency_key.to_string();
        self.run_blocking(move |conn| {
            conn.query_row(
                "SELECT event_id, run_id, step_index, event_type, idempotency_key, payload_json, timestamp_ms
                 FROM events WHERE idempotency_key = ?1",
                params![key],
                map_event_row,
            )
            .optional()
            .map_err(|e| CrucibleError::Store(format!("find_by_idempotency_key failed: {e}")))
        })
        .await
    }

    async fn export_run(&self, run_id: &str) -> Result<ExportedRun> {
        let run = self
            .get_run(run_id)
            .await?
            .ok_or_else(|| CrucibleError::RunNotFound(run_id.to_string()))?;
        let events = self.get_events(run_id).await?;
        Ok(ExportedRun { run, events })
    }

    async fn import_run(&self, exported: &ExportedRun) -> Result<()> {
        let exported = exported.clone();
        self.run_blocking(move |conn| {
            let budget_json = serde_json::to_string(&exported.run.budget)?;
            conn.execute(
                "INSERT OR REPLACE INTO runs (run_id, agent_name, status, created_at, updated_at, budget_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    exported.run.run_id,
                    exported.run.agent_name,
                    exported.run.status.as_str(),
                    exported.run.created_at,
                    exported.run.updated_at,
                    budget_json
                ],
            )
            .map_err(|e| CrucibleError::Store(format!("import_run run insert failed: {e}")))?;

            for ev in &exported.events {
                let payload_json = serde_json::to_string(&ev.payload)?;
                conn.execute(
                    "INSERT OR IGNORE INTO events
                     (run_id, step_index, event_type, idempotency_key, payload_json, timestamp_ms)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![
                        ev.run_id,
                        ev.step_index as i64,
                        ev.event_type.as_str(),
                        ev.idempotency_key,
                        payload_json,
                        ev.timestamp_ms,
                    ],
                )
                .map_err(|e| CrucibleError::Store(format!("import_run event insert failed: {e}")))?;
            }
            Ok(())
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_core::{compute_idempotency_key, BudgetConfig};

    #[tokio::test]
    async fn wal_mode_and_idempotent_append() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("crucible.db");
        let store = SqliteEventStore::open(&db_path).unwrap();
        assert_eq!(store.journal_mode().unwrap().to_lowercase(), "wal");

        let run = RunRecord {
            run_id: "run-wal-1".to_string(),
            agent_name: "test-agent".to_string(),
            status: RunStatus::Running,
            created_at: 1000,
            updated_at: 1000,
            budget: BudgetConfig::default(),
        };
        store.create_run(&run).await.unwrap();

        let key = compute_idempotency_key("run-wal-1", 0, "RunStarted", "{}");
        let ev = NewEvent {
            run_id: "run-wal-1".to_string(),
            step_index: 0,
            event_type: EventType::RunStarted,
            idempotency_key: key.clone(),
            payload: EventPayload::RunStarted {
                agent_name: "test-agent".into(),
                system_prompt: "sys".into(),
                user_prompt: "hi".into(),
                model: "gpt-4o-mini".into(),
            },
            timestamp_ms: 1001,
        };

        let first = store.append_event(ev.clone()).await.unwrap();
        let second = store.append_event(ev).await.unwrap();
        assert_eq!(first.event_id, second.event_id);

        let all = store.get_events("run-wal-1").await.unwrap();
        assert_eq!(all.len(), 1);
    }
}
