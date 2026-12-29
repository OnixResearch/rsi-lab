//! One SQLite database every agent in the run can read and write.
//!
//! The swarm's durable state is per agent (`agents/<id>/events.log`) and per shard
//! (documents); neither is a place agents can leave something for *each other* to find. This
//! module is that place: one file the runtime opens (`--shared-db`), seeds, and hands to every
//! agent, so a task environment's shell agents can `sqlite3` it and a proposing environment
//! can offer `sql` candidates the runtime executes here.
//!
//! Correctness rules, in the order they matter:
//!
//! - **One writer connection**, behind one mutex, calls off the async thread: agents'
//!   statements serialize, and SQLite never sees two writers on one connection.
//! - **WAL + a busy timeout** so a shell `sqlite3` writer in the same file waits instead of
//!   failing; the DB is shared with the sandbox, not owned exclusively.
//! - **A statement whitelist** ([`classify`]): one statement, no `ATTACH`, no writing
//!   `PRAGMA`, no `LOAD_EXTENSION`. A rejected statement never reaches SQLite.
//! - **No agent-held transactions**: `BEGIN`/`COMMIT`/`ROLLBACK` (and savepoints) are refused,
//!   and each accepted statement commits together with its attribution row. One connection
//!   serves every agent, so an agent-held transaction would span the writes in between: one
//!   agent could roll back another's accepted work, attribution included.
//! - **Bounded results** (`max_db_rows`, `max_db_bytes`): a `SELECT *` on a big table cannot
//!   hold the runtime, and the bound is visible in the observation (`truncated`).
//! - **Attribution in the database itself**: every statement the runtime executes appends to
//!   `swarm_log` (agent, task, step, statement, rows, elapsed). With many agents writing, the
//!   file says who wrote what, independent of the runtime's trace.
//! - **Ownership of the seeded tables** for statements the runtime runs for an agent: `notes`
//!   rows belong to their writer, `swarm_log` is the runtime's, and neither table nor the guard
//!   can be dropped or altered (`GUARD`, `authorize`). The guard lives on this connection only,
//!   so a shell `sqlite3` writer in the same file is not subject to it.
//!
//! Replay: the *record* of a statement (its result and its effect on the DB) is journaled like
//! a shell command's, and a recorded step is never executed twice. The database's contents are
//! external state, so they are not part of replay-exactness — two runs with identical traces
//! can differ only if an *outside* writer (a shell `sqlite3`) touched the file. That is the same
//! contract as the task environment.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// Bound on one spawned SQLite call's wall time, waiting for the connection included. A
/// statement still running at the deadline is interrupted (and its transaction rolled back), so
/// the call reports a timeout and the connection is free for the next caller (issue #109).
pub const DEFAULT_DB_TIMEOUT: Duration = Duration::from_secs(10);

/// Max rows one statement's result may carry back into the runtime.
pub const DEFAULT_MAX_DB_ROWS: usize = 128;

/// Max bytes of one rendered result cell and of the whole rendered result.
pub const DEFAULT_MAX_DB_CELL_BYTES: usize = 512;
pub const DEFAULT_MAX_DB_RESULT_BYTES: usize = 8 * 1024;

/// Max bytes of one statement.
pub const DEFAULT_MAX_DB_STATEMENT_BYTES: usize = 4 * 1024;

/// The tables the runtime seeds. Agents may add their own through `CREATE TABLE IF NOT EXISTS`.
const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS notes (
    agent      TEXT NOT NULL,
    task       TEXT NOT NULL DEFAULT '',
    key        TEXT NOT NULL,
    value      TEXT NOT NULL,
    step       INTEGER NOT NULL DEFAULT 0,
    at_ms      INTEGER NOT NULL,
    PRIMARY KEY (agent, task, key)
);
CREATE INDEX IF NOT EXISTS notes_key ON notes (key);
CREATE TABLE IF NOT EXISTS swarm_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    agent      TEXT NOT NULL,
    task       TEXT NOT NULL,
    step       INTEGER NOT NULL,
    statement  TEXT NOT NULL,
    rows       INTEGER NOT NULL,
    elapsed_us INTEGER NOT NULL,
    at_ms      INTEGER NOT NULL
);
";

/// Why the guard refuses a write to another agent's `notes` row.
const NOT_YOURS: &str = "notes rows belong to their writer";

/// The row-ownership half of the guard: TEMP triggers on this connection that abort an agent's
/// statement which would insert, change or delete a `notes` row under another agent's name
/// (`swarm_agent()` is the executing agent, NULL for the runtime's own statements). The other
/// half is [`authorize`].
const GUARD: &str = "
CREATE TEMP TRIGGER swarm_notes_insert BEFORE INSERT ON main.notes
WHEN swarm_agent() IS NOT NULL AND NEW.agent IS NOT swarm_agent()
BEGIN SELECT RAISE(ABORT, 'notes rows belong to their writer'); END;
CREATE TEMP TRIGGER swarm_notes_update BEFORE UPDATE ON main.notes
WHEN swarm_agent() IS NOT NULL AND (OLD.agent IS NOT swarm_agent() OR NEW.agent IS NOT swarm_agent())
BEGIN SELECT RAISE(ABORT, 'notes rows belong to their writer'); END;
CREATE TEMP TRIGGER swarm_notes_delete BEFORE DELETE ON main.notes
WHEN swarm_agent() IS NOT NULL AND OLD.agent IS NOT swarm_agent()
BEGIN SELECT RAISE(ABORT, 'notes rows belong to their writer'); END;
";

/// The agent whose statement is running (none for the runtime's own), why the authorizer
/// refused it, if it did, and which call holds the connection until when.
#[derive(Debug, Default)]
struct Executing {
    agent: Option<String>,
    kind: &'static str,
    denied: Option<&'static str>,
    /// The call (`SharedDb::next_call`) that holds the connection, 0 for none. A timed-out
    /// caller interrupts SQLite only while its own call is the one running (issue #109).
    call: u64,
    /// When the running call's statement must stop; the progress handler interrupts SQLite past
    /// it, so a runaway statement cannot hold the connection after its caller gave up.
    deadline: Option<Instant>,
}

/// Holds [`Executing`] for one call and resets it on every exit path, early `?` and panic
/// included (issue #108): a leaked `agent` would subject the runtime's own statements to an
/// agent's authorizer, a leaked `call` would let a later timeout interrupt someone else.
struct ExecutingGuard<'a> {
    executing: &'a Mutex<Executing>,
}

impl<'a> ExecutingGuard<'a> {
    fn begin(executing: &'a Mutex<Executing>, call: u64, deadline: Option<Instant>) -> Self {
        *lock(executing) = Executing {
            agent: None,
            kind: "",
            denied: None,
            call,
            deadline,
        };
        Self { executing }
    }

    /// From here until [`Self::end_agent`], statements are `agent`'s: the authorizer and the
    /// `notes` triggers apply.
    fn begin_agent(&self, agent: String, kind: &'static str) {
        let mut e = lock(self.executing);
        e.agent = Some(agent);
        e.kind = kind;
        e.denied = None;
    }

    /// Ends the agent's part of the call: from here on statements are the runtime's own (the
    /// attribution row, the commit), which the agent authorizer must not see. The call and its
    /// deadline stay until the guard drops. Returns the authorizer's refusal, if any.
    fn end_agent(&self) -> Option<&'static str> {
        let mut e = lock(self.executing);
        e.agent = None;
        e.kind = "";
        e.denied.take()
    }
}

impl Drop for ExecutingGuard<'_> {
    fn drop(&mut self) {
        *lock(self.executing) = Executing::default();
    }
}

fn seeded(table: &str) -> bool {
    table.eq_ignore_ascii_case("notes") || table.eq_ignore_ascii_case("swarm_log")
}

/// SQLite's own tables (`sqlite_master`, `sqlite_sequence`, `sqlite_stat1`, ...).
fn internal(table: &str) -> bool {
    table
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("sqlite_"))
}

/// The schema table, which SQLite itself writes while running an allowed CREATE/DROP/ALTER of an
/// agent's own table. A direct agent write to it is refused by SQLite (no `writable_schema`:
/// `PRAGMA` never reaches the connection).
fn schema_table(table: &str) -> bool {
    table.eq_ignore_ascii_case("sqlite_master") || table.eq_ignore_ascii_case("sqlite_schema")
}

/// A table an agent may create, drop, alter and write: neither the runtime's nor SQLite's.
fn agents_table(table: &str) -> bool {
    !seeded(table) && !internal(table)
}

const RUNTIME_TABLES: &str = "the runtime's tables cannot be dropped or altered";
const NOT_ALLOWED: &str = "the statement needs an action agents are not allowed";

fn stat_table(table: &str) -> bool {
    table.eq_ignore_ascii_case("sqlite_stat1") || table.eq_ignore_ascii_case("sqlite_stat4")
}

fn temp_schema_table(table: &str) -> bool {
    table.eq_ignore_ascii_case("sqlite_temp_master")
        || table.eq_ignore_ascii_case("sqlite_temp_schema")
}

/// Internal bookkeeping writes SQLite itself performs while running an already-authorized DDL or
/// `ANALYZE` statement (never direct agent DML, where `kind` is `"insert"`/`"update"`/`"delete"`).
fn internal_bookkeeping(table: &str, kind: &str) -> bool {
    match kind {
        "create" | "alter" | "drop" => {
            schema_table(table)
                || table.eq_ignore_ascii_case("sqlite_sequence")
                || stat_table(table)
        }
        "analyze" => schema_table(table) || stat_table(table),
        _ => false,
    }
}

/// The authorizer half of the guard, for an agent's statement. Deny by default (issue #108):
/// only reads, functions, recursive CTEs, row writes and the DDL of the agent's own tables are
/// allowed. Everything else — `CREATE INDEX` (a unique index on `swarm_log` would fail every
/// later attribution write), views, triggers, virtual tables, `PRAGMA`, `ATTACH`, transaction
/// control, the TEMP schema (where the guard's triggers live and where a TEMP `notes` would
/// shadow the real one), and any write to `swarm_log` or SQLite's internal tables — is refused,
/// including actions added by future SQLite versions (`Unknown`).
fn authorize(ctx: &rusqlite::hooks::AuthContext<'_>, kind: &str) -> Option<&'static str> {
    use rusqlite::hooks::AuthAction as A;
    // Agents write only the main database; TEMP is the runtime's and nothing else is attached.
    let main = ctx
        .database_name
        .is_none_or(|db| db.eq_ignore_ascii_case("main"));
    match ctx.action {
        A::Select | A::Recursive | A::Read { .. } => None,
        A::Function { function_name } => function_name
            .eq_ignore_ascii_case("load_extension")
            .then_some("load_extension is not allowed"),
        A::Insert { table_name } | A::Delete { table_name } | A::Update { table_name, .. } => {
            if table_name.eq_ignore_ascii_case("swarm_log") {
                Some("swarm_log is written by the runtime only")
            } else if !main {
                // During `ALTER TABLE <agent_table> RENAME ...`, SQLite prepares an internal
                // `UPDATE temp.sqlite_temp_master` to check temp trigger references; `AlterTable`
                // already verified the target is an agent table in `main` (not `notes`).
                if kind == "alter" && temp_schema_table(table_name) {
                    None
                } else {
                    Some("the TEMP schema is the runtime's")
                }
            } else if !internal(table_name) || internal_bookkeeping(table_name, kind) {
                // `notes` rows are guarded per writer by the TEMP triggers.
                None
            } else {
                Some("SQLite's internal tables are not writable")
            }
        }
        A::CreateTable { table_name } if kind == "analyze" && main && stat_table(table_name) => {
            None
        }
        A::CreateTable { table_name }
        | A::DropTable { table_name }
        | A::AlterTable { table_name, .. } => {
            if !main {
                Some("the TEMP schema is the runtime's")
            } else if agents_table(table_name) {
                None
            } else {
                Some(RUNTIME_TABLES)
            }
        }
        // The implicit index behind a PRIMARY KEY / UNIQUE constraint of an agent's own table
        // (SQLite reserves the `sqlite_` prefix, so an agent cannot name its own index so).
        A::CreateIndex {
            index_name,
            table_name,
        } if main && agents_table(table_name) && index_name.starts_with("sqlite_autoindex_") => {
            None
        }
        A::CreateIndex { table_name, .. } | A::DropIndex { table_name, .. }
            if !agents_table(table_name) =>
        {
            Some(RUNTIME_TABLES)
        }
        A::CreateIndex { .. } | A::DropIndex { .. } => Some("CREATE/DROP INDEX is not allowed"),
        A::Analyze { .. } if main => None,
        A::CreateView { .. } | A::DropView { .. } => Some("views are not allowed"),
        A::CreateTrigger { .. } | A::DropTrigger { .. } => Some("triggers are not allowed"),
        A::CreateTempTable { .. }
        | A::CreateTempIndex { .. }
        | A::CreateTempTrigger { .. }
        | A::CreateTempView { .. }
        | A::DropTempTable { .. }
        | A::DropTempIndex { .. }
        | A::DropTempTrigger { .. }
        | A::DropTempView { .. } => Some("the TEMP schema is the runtime's"),
        A::Pragma { .. } => Some("PRAGMA is not allowed"),
        A::Attach { .. } | A::Detach { .. } => Some("ATTACH/DETACH is not allowed"),
        _ => Some(NOT_ALLOWED),
    }
}

fn install_guard(
    conn: &rusqlite::Connection,
    executing: &Arc<Mutex<Executing>>,
) -> rusqlite::Result<()> {
    use rusqlite::functions::FunctionFlags;
    let who = executing.clone();
    conn.create_scalar_function(
        "swarm_agent",
        0,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_INNOCUOUS,
        move |_| Ok(lock(&who).agent.clone()),
    )?;
    conn.execute_batch(GUARD)?;
    let who = executing.clone();
    conn.authorizer(Some(move |ctx: rusqlite::hooks::AuthContext<'_>| {
        let mut e = lock(&who);
        let kind = e.kind;
        match e.agent.is_some().then(|| authorize(&ctx, kind)).flatten() {
            Some(reason) => {
                e.denied = Some(reason);
                rusqlite::hooks::Authorization::Deny
            }
            None => rusqlite::hooks::Authorization::Allow,
        }
    }))?;
    // Issue #109: a statement past its call's deadline is interrupted (SQLITE_INTERRUPT), so a
    // runaway `WITH RECURSIVE` or cartesian join cannot keep the connection after its caller
    // timed out. Checked every few thousand VM steps.
    let who = executing.clone();
    conn.progress_handler(
        PROGRESS_OPS,
        Some(move || lock(&who).deadline.is_some_and(|d| Instant::now() >= d)),
    )?;
    Ok(())
}

/// VM instructions between two deadline checks.
const PROGRESS_OPS: std::ffi::c_int = 4096;

fn lock(executing: &Mutex<Executing>) -> std::sync::MutexGuard<'_, Executing> {
    executing.lock().unwrap_or_else(|e| e.into_inner())
}

/// SQLite's error, except an interruption, which is this module's deadline firing.
fn sql_err(e: rusqlite::Error) -> DbError {
    match e.sqlite_error_code() {
        Some(rusqlite::ErrorCode::OperationInterrupted) => DbError::Timeout,
        _ => DbError::Sqlite(e.to_string()),
    }
}

/// What a statement did, as the runtime records it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SqlResult {
    /// Column names, in order (`[]` for a statement that returns no rows).
    #[serde(default)]
    pub columns: Vec<String>,
    /// Rendered cells, row-major; every cell is text (SQLite's own affinity rendering).
    #[serde(default)]
    pub rows: Vec<Vec<String>>,
    /// Rows read from the statement. For a truncated query this is `rows.len() + 1` (the scan
    /// stops at the first row past the bound), so it is a lower bound on the result's size.
    #[serde(default)]
    pub rows_returned: u32,
    /// Rows the statement changed (INSERT/UPDATE/DELETE); 0 for a query.
    #[serde(default)]
    pub rows_changed: u64,
    #[serde(default)]
    pub truncated: bool,
    #[serde(default)]
    pub elapsed_us: u64,
}

impl SqlResult {
    /// Text the runtime ingests and shows the scorer: the statement and its result, bounded by
    /// the caller. A statement that changed rows says how many; a query renders a table.
    pub fn describe(&self, statement: &str) -> String {
        let mut out = format!("$ sql: {statement}");
        if self.rows_changed > 0 {
            out.push_str(&format!(" ({})", plural(self.rows_changed, "row changed")));
        }
        if !self.columns.is_empty() {
            out.push('\n');
            out.push_str(&self.columns.join(" | "));
            for row in &self.rows {
                out.push('\n');
                out.push_str(&row.join(" | "));
            }
            if self.rows_returned as usize > self.rows.len() {
                out.push_str(&format!(
                    "\n[first {} rows shown; result has more]",
                    self.rows.len()
                ));
            } else if self.truncated {
                out.push_str("\n[result truncated]");
            }
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.columns.is_empty() && self.rows.is_empty() && self.rows_changed == 0
    }
}

fn plural(n: u64, what: &str) -> String {
    if n == 1 {
        format!("1 {what}")
    } else {
        format!("{n} {what}s")
    }
}

#[derive(Debug, thiserror::Error)]
pub enum DbError {
    #[error("statement is empty")]
    Empty,
    #[error("statement is {0} bytes, limit {1}")]
    TooLong(usize, usize),
    #[error("statement rejected: {0}")]
    Rejected(String),
    #[error("sqlite failed: {0}")]
    Sqlite(String),
    #[error("statement exceeded its deadline")]
    Timeout,
}

/// The first keyword of a statement, uppercased, when the statement is one this runtime will
/// run. Rejections are deliberate: an `ATTACH` can reach outside the shared file, a writing
/// `PRAGMA` changes the file's behaviour for every agent, and a second statement (after `;`)
/// would defeat "one proposal = one statement".
pub fn classify(statement: &str) -> Result<&'static str, DbError> {
    let body = statement.trim_start();
    if body.is_empty() {
        return Err(DbError::Empty);
    }
    // Comments before the keyword are tolerated; a `;` anywhere but the end is not.
    let mut rest = body;
    loop {
        let t = rest.trim_start();
        if let Some(stripped) = t.strip_prefix("--") {
            rest = stripped.split_once('\n').map_or("", |(_, after)| after);
        } else if let Some(stripped) = t.strip_prefix("/*") {
            rest = stripped.split_once("*/").map_or("", |(_, after)| after);
        } else {
            rest = t;
            break;
        }
    }
    let trimmed = rest.trim_end().trim_end_matches(';').trim_end();
    if trimmed.contains(';') {
        return Err(DbError::Rejected("more than one statement".into()));
    }
    let tokens = leading_sql_words(trimmed, 2);
    let keyword = tokens.first().map_or("", String::as_str);
    let second = tokens.get(1).map_or("", String::as_str);
    let kind = match keyword {
        "SELECT" => "select",
        "WITH" => "with",
        "INSERT" => "insert",
        "REPLACE" => "replace",
        "UPDATE" => "update",
        "DELETE" => "delete",
        "CREATE" if second == "TABLE" => "create",
        "CREATE" => {
            return Err(DbError::Rejected(
                "only CREATE TABLE is allowed for agents".into(),
            ));
        }
        "DROP" if second == "TABLE" => "drop",
        "DROP" => {
            return Err(DbError::Rejected(
                "only DROP TABLE is allowed for agents".into(),
            ));
        }
        "ALTER" => "alter",
        // One connection serves every agent: a transaction an agent held open would also cover the
        // statements other agents run in between, letting it commit or roll them back (issue #39).
        "BEGIN" | "COMMIT" | "ROLLBACK" | "END" | "SAVEPOINT" | "RELEASE" => {
            return Err(DbError::Rejected(format!(
                "{keyword} is explicit transaction control: each statement commits on its own, so \
                 no agent can hold or undo another's transaction"
            )));
        }
        "EXPLAIN" => "explain",
        "ANALYZE" => "analyze",
        _ => {
            return Err(DbError::Rejected(format!(
                "keyword {keyword:?} is not one of SELECT/WITH/INSERT/REPLACE/UPDATE/DELETE/\
                 CREATE/DROP/ALTER/EXPLAIN/ANALYZE"
            )));
        }
    };
    let upper = trimmed.to_ascii_uppercase();
    for forbidden in [
        "ATTACH",
        "DETACH",
        "LOAD_EXTENSION",
        "VACUUM INTO",
        "PRAGMA",
    ] {
        if upper.contains(forbidden) {
            return Err(DbError::Rejected(format!("{forbidden} is not allowed")));
        }
    }
    Ok(kind)
}

/// Extracts up to `limit` leading SQL alphabetic words, skipping whitespace and `--` / `/* */`
/// comments between words.
fn leading_sql_words(mut s: &str, limit: usize) -> Vec<String> {
    let mut words = Vec::with_capacity(limit);
    while words.len() < limit {
        s = s.trim_start();
        if let Some(after) = s.strip_prefix("--") {
            s = after.split_once('\n').map_or("", |(_, rest)| rest);
            continue;
        }
        if let Some(after) = s.strip_prefix("/*") {
            s = after.split_once("*/").map_or("", |(_, rest)| rest);
            continue;
        }
        let end = s
            .find(|c: char| !c.is_ascii_alphabetic() && c != '_')
            .unwrap_or(s.len());
        if end == 0 {
            break;
        }
        words.push(s[..end].to_ascii_uppercase());
        s = &s[end..];
    }
    words
}

/// [`rusqlite::InterruptHandle`], which has no `Debug`.
struct Interrupt(rusqlite::InterruptHandle);

impl std::fmt::Debug for Interrupt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InterruptHandle")
    }
}

/// One shared SQLite database, owned by a node.
#[derive(Debug)]
pub struct SharedDb {
    path: PathBuf,
    conn: std::sync::Mutex<rusqlite::Connection>,
    executing: Arc<Mutex<Executing>>,
    /// Interrupts the statement running on `conn` without taking `conn`'s mutex.
    interrupt: Interrupt,
    next_call: AtomicU64,
    max_rows: usize,
    max_cell_bytes: usize,
    max_result_bytes: usize,
    max_statement_bytes: usize,
    timeout: Duration,
}

impl SharedDb {
    /// Opens (creating and seeding if needed) the shared database at `path`.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, DbError> {
        let path = path.into();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| DbError::Sqlite(e.to_string()))?;
        }
        let conn = rusqlite::Connection::open(&path).map_err(|e| DbError::Sqlite(e.to_string()))?;
        // WAL: a sandbox `sqlite3` writer in the same file coexists with this one. A busy
        // timeout turns a lock into a wait; 5 s is longer than any single statement here.
        conn.pragma_update(None, "journal_mode", "WAL")
            .map_err(|e| DbError::Sqlite(e.to_string()))?;
        conn.pragma_update(None, "synchronous", "NORMAL")
            .map_err(|e| DbError::Sqlite(e.to_string()))?;
        conn.busy_timeout(Duration::from_secs(5))
            .map_err(|e| DbError::Sqlite(e.to_string()))?;
        conn.execute_batch(SCHEMA)
            .map_err(|e| DbError::Sqlite(e.to_string()))?;
        let executing = Arc::new(Mutex::new(Executing::default()));
        install_guard(&conn, &executing).map_err(|e| DbError::Sqlite(e.to_string()))?;
        let interrupt = Interrupt(conn.get_interrupt_handle());
        Ok(Self {
            path,
            conn: std::sync::Mutex::new(conn),
            executing,
            interrupt,
            next_call: AtomicU64::new(1),
            max_rows: DEFAULT_MAX_DB_ROWS,
            max_cell_bytes: DEFAULT_MAX_DB_CELL_BYTES,
            max_result_bytes: DEFAULT_MAX_DB_RESULT_BYTES,
            max_statement_bytes: DEFAULT_MAX_DB_STATEMENT_BYTES,
            timeout: DEFAULT_DB_TIMEOUT,
        })
    }

    pub fn with_max_rows(mut self, rows: usize) -> Self {
        self.max_rows = rows.max(1);
        self
    }

    pub fn with_max_statement_bytes(mut self, bytes: usize) -> Self {
        self.max_statement_bytes = bytes.max(1);
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// Runs one statement for `agent`/`task`/`step` and returns its bounded result. `at_ms` is
    /// the node's clock, recorded in `swarm_log` beside the statement.
    pub async fn execute(
        self: &std::sync::Arc<Self>,
        agent: &str,
        task: &str,
        step: u32,
        statement: &str,
        at_ms: u64,
    ) -> Result<SqlResult, DbError> {
        if statement.len() > self.max_statement_bytes {
            return Err(DbError::TooLong(statement.len(), self.max_statement_bytes));
        }
        let kind = classify(statement)?;
        let raw_sql = statement.trim().trim_end_matches(';').trim_end();
        let sql = if kind == "analyze" && raw_sql.eq_ignore_ascii_case("analyze") {
            "ANALYZE main".to_owned()
        } else {
            raw_sql.to_owned()
        };
        let agent = agent.to_owned();
        let task = task.to_owned();
        let logged_statement = statement.to_owned();
        let (max_rows, max_cell, max_bytes) =
            (self.max_rows, self.max_cell_bytes, self.max_result_bytes);
        self.call(move |conn, guard| {
            let started = Instant::now();
            // The statement and its attribution row commit together (or not at all): a caller can
            // never extend this transaction, and a failed log write rolls the statement back, so
            // no change is ever left unattributed (issue #108). The transaction opens before the
            // agent is set, so `BEGIN` is the runtime's statement, not the agent's.
            let tx = conn.unchecked_transaction().map_err(sql_err)?;
            guard.begin_agent(agent.clone(), kind);
            let result = match kind {
                "select" | "with" | "explain" | "analyze" => {
                    query(&tx, &sql, max_rows, max_cell, max_bytes)
                }
                "create" | "drop" | "alter" => ddl(&tx, &sql),
                _ => changed(&tx, &sql),
            };
            let denied = guard.end_agent();
            // The guard's refusals are rejections (the agent sees why); other failures stay
            // SQLite's.
            let mut result = result.map_err(|e| match (e, denied) {
                (DbError::Sqlite(_), Some(reason)) => DbError::Rejected(reason.into()),
                (DbError::Sqlite(m), None) if m.contains(NOT_YOURS) => {
                    DbError::Rejected(NOT_YOURS.into())
                }
                (e, _) => e,
            })?;
            result.elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            // Attribution, in the file itself, inside the statement's own transaction. Its
            // failure is the statement's: `tx` drops uncommitted and rolls the change back.
            tx.execute(
                "INSERT INTO swarm_log (agent, task, step, statement, rows, elapsed_us, at_ms) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                rusqlite::params![
                    agent,
                    task,
                    step,
                    logged_statement,
                    i64::from(result.rows_returned),
                    i64::try_from(result.elapsed_us).unwrap_or(i64::MAX),
                    i64::try_from(at_ms).unwrap_or(i64::MAX)
                ],
            )
            .map_err(|e| {
                tracing::warn!(error = %e, "shared db attribution log write failed; rolled back");
                match sql_err(e) {
                    DbError::Sqlite(m) => {
                        DbError::Sqlite(format!("attribution log write failed: {m}"))
                    }
                    e => e,
                }
            })?;
            tx.commit().map_err(sql_err)?;
            Ok(result)
        })
        .await
    }

    /// Every row of `notes` whose `key` matches, newest per agent first. `None`: all rows.
    pub async fn notes(
        self: &std::sync::Arc<Self>,
        key: Option<String>,
    ) -> Result<SqlResult, DbError> {
        let sql = match key {
            Some(_) => {
                "SELECT agent, task, key, value, step, at_ms FROM notes \
                        WHERE key = ?1 ORDER BY at_ms DESC"
            }
            None => "SELECT agent, task, key, value, step, at_ms FROM notes ORDER BY at_ms DESC",
        };
        let (max_rows, max_cell, max_bytes) =
            (self.max_rows, self.max_cell_bytes, self.max_result_bytes);
        self.call(move |conn, _| match key {
            Some(k) => query_params(
                conn,
                sql,
                rusqlite::params![k],
                max_rows,
                max_cell,
                max_bytes,
            ),
            None => query(conn, sql, max_rows, max_cell, max_bytes),
        })
        .await
    }

    /// Runs `work` on the connection off the async thread, bounded by `self.timeout` measured
    /// from now (waiting for the connection included). Issue #109: past the deadline the
    /// statement is interrupted — by the progress handler on the connection's thread, and by
    /// [`rusqlite::InterruptHandle::interrupt`] from here when the caller's timeout fires while
    /// this call holds the connection — so the connection mutex is released promptly instead of
    /// being held by a runaway query nobody waits for. A call whose deadline passed while it
    /// waited for the connection never runs.
    async fn call<T, F>(self: &Arc<Self>, work: F) -> Result<T, DbError>
    where
        T: Send + 'static,
        F: FnOnce(&rusqlite::Connection, &ExecutingGuard<'_>) -> Result<T, DbError>
            + Send
            + 'static,
    {
        let id = self.next_call.fetch_add(1, Ordering::Relaxed);
        let deadline = Instant::now().checked_add(self.timeout);
        let this = self.clone();
        let task = tokio::task::spawn_blocking(move || {
            let conn = this.conn.lock().unwrap_or_else(|e| e.into_inner());
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Err(DbError::Timeout);
            }
            let guard = ExecutingGuard::begin(&this.executing, id, deadline);
            let out = work(&conn, &guard);
            // The guard (and with it `call`) is cleared before `conn` is released.
            drop(guard);
            drop(conn);
            out
        });
        match tokio::time::timeout(self.timeout, task).await {
            Ok(joined) => joined.map_err(|e| DbError::Sqlite(e.to_string()))?,
            Err(_) => {
                // Interrupt only our own statement: `executing` is held across the check and the
                // interrupt, and a call clears `call` (under the same lock) before it releases
                // the connection, so a later call can never be hit by this interrupt.
                let e = lock(&self.executing);
                if e.call == id {
                    self.interrupt.0.interrupt();
                }
                Err(DbError::Timeout)
            }
        }
    }
}

fn cell(value: &rusqlite::types::ValueRef<'_>, max_cell_bytes: usize) -> (String, bool) {
    use rusqlite::types::ValueRef;
    let (text, cut) = match value {
        ValueRef::Null => ("NULL".to_owned(), false),
        ValueRef::Integer(i) => (i.to_string(), false),
        ValueRef::Real(f) => (format!("{f}"), false),
        ValueRef::Text(t) | ValueRef::Blob(t) => {
            let text = String::from_utf8_lossy(t);
            if text.len() <= max_cell_bytes {
                (text.into_owned(), false)
            } else {
                let mut end = max_cell_bytes;
                while end > 0 && !text.is_char_boundary(end) {
                    end -= 1;
                }
                (text[..end].to_owned(), true)
            }
        }
    };
    (text, cut)
}

fn query(
    conn: &rusqlite::Connection,
    sql: &str,
    max_rows: usize,
    max_cell_bytes: usize,
    max_result_bytes: usize,
) -> Result<SqlResult, DbError> {
    query_params(conn, sql, [], max_rows, max_cell_bytes, max_result_bytes)
}

/// Runs a query and keeps at most `max_rows` rows / about `max_result_bytes` bytes of it.
/// Issue #109: the scan stops at the first row past either bound (it is read only to learn that
/// the result was truncated), so a huge or unbounded result (`WITH RECURSIVE` without a limit, a
/// cartesian join) costs at most the bound, never a full scan; counters saturate.
fn query_params<P: rusqlite::Params>(
    conn: &rusqlite::Connection,
    sql: &str,
    params: P,
    max_rows: usize,
    max_cell_bytes: usize,
    max_result_bytes: usize,
) -> Result<SqlResult, DbError> {
    let mut stmt = conn.prepare(sql).map_err(sql_err)?;
    let columns: Vec<String> = stmt.column_names().iter().map(|c| c.to_string()).collect();
    let ncols = columns.len();
    let mut rows = stmt.query(params).map_err(sql_err)?;
    let mut out = SqlResult {
        columns,
        ..Default::default()
    };
    let mut bytes = 0usize;
    let mut returned: u32 = 0;
    while let Some(row) = rows.next().map_err(sql_err)? {
        returned = returned.saturating_add(1);
        if out.rows.len() >= max_rows || bytes >= max_result_bytes {
            // One row past the bound proves truncation; reading further only costs time.
            out.truncated = true;
            break;
        }
        let mut cells = Vec::with_capacity(ncols);
        for i in 0..ncols {
            let v = row.get_ref(i).map_err(sql_err)?;
            let (text, cut) = cell(&v, max_cell_bytes);
            out.truncated |= cut;
            bytes = bytes.saturating_add(text.len());
            cells.push(text);
        }
        out.rows.push(cells);
    }
    out.rows_returned = returned;
    Ok(out)
}

fn ddl(conn: &rusqlite::Connection, sql: &str) -> Result<SqlResult, DbError> {
    let mut stmt = conn.prepare(sql).map_err(sql_err)?;
    stmt.execute([]).map_err(sql_err)?;
    Ok(SqlResult::default())
}

fn changed(conn: &rusqlite::Connection, sql: &str) -> Result<SqlResult, DbError> {
    let n = conn.execute(sql, []).map_err(sql_err)?;
    Ok(SqlResult {
        rows_returned: u32::try_from(n).unwrap_or(u32::MAX),
        rows_changed: u64::try_from(n).unwrap_or(u64::MAX),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rwkv-clm-shared-db-unit-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("swarm.sqlite")
    }

    #[test]
    fn the_whitelist_refuses_what_reaches_outside_the_file_or_past_one_statement() {
        for (statement, want) in [
            ("SELECT 1", "select"),
            ("  -- a note\nselect 2", "select"),
            ("/* x */ WITH a AS (SELECT 1) SELECT * FROM a", "with"),
            (
                "insert into notes (agent, task, key, value, step, at_ms) values ('a','t','k','v',1,0)",
                "insert",
            ),
            ("CREATE TABLE IF NOT EXISTS t (a)", "create"),
            ("", "empty"),
            ("ATTACH DATABASE 'x' AS y", "rejected"),
            ("PRAGMA journal_mode = DELETE", "rejected"),
            ("SELECT 1; DROP TABLE notes", "rejected"),
            ("VACUUM INTO 'copy.sqlite'", "rejected"),
            ("BEGIN", "rejected"),
            ("begin immediate", "rejected"),
            ("COMMIT", "rejected"),
            ("ROLLBACK", "rejected"),
            ("END", "rejected"),
            ("SAVEPOINT s", "rejected"),
            ("RELEASE s", "rejected"),
            ("SELECT load_extension('x')", "rejected"),
            ("REINDEX", "rejected"),
        ] {
            match classify(statement) {
                Ok(kind) => assert_eq!(kind, want, "{statement:?}"),
                Err(DbError::Empty) => assert_eq!(want, "empty", "{statement:?}"),
                Err(DbError::Rejected(_)) => assert_eq!(want, "rejected", "{statement:?}"),
                Err(e) => panic!("{statement:?}: {e}"),
            }
        }
    }

    #[tokio::test]
    async fn a_query_result_is_bounded_and_says_how_many_rows_it_had() {
        let db = std::sync::Arc::new(SharedDb::open(tmp("bounded")).unwrap().with_max_rows(3));
        db.execute("a0", "t1", 1, "CREATE TABLE big (n INTEGER)", 0)
            .await
            .unwrap();
        db.execute(
            "a0",
            "t1",
            2,
            "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c WHERE n < 100) \
             INSERT INTO big SELECT n FROM c",
            0,
        )
        .await
        .unwrap();
        let r = db
            .execute("a0", "t1", 3, "SELECT n FROM big ORDER BY n", 0)
            .await
            .unwrap();
        assert_eq!(r.rows_returned, 4, "the scan stops one row past the bound");
        assert_eq!(r.rows.len(), 3, "max_rows keeps three");
        assert!(r.truncated);
        assert_eq!(r.columns, vec!["n"]);
        let described = r.describe("SELECT n FROM big");
        assert!(
            described.contains("[first 3 rows shown; result has more]"),
            "{described}"
        );
    }

    #[tokio::test]
    async fn concurrent_writers_from_many_agents_all_land() {
        let db = std::sync::Arc::new(SharedDb::open(tmp("concurrent")).unwrap());
        let mut jobs = Vec::new();
        for i in 0..24 {
            let db = db.clone();
            jobs.push(tokio::spawn(async move {
                db.execute(
                    &format!("a{}", i % 4),
                    "t1",
                    i,
                    &format!(
                        "INSERT INTO notes (agent, task, key, value, step, at_ms) VALUES \
                         ('a{0}', 't1', 'k{i}', 'v{i}', {i}, 0)",
                        i % 4
                    ),
                    0,
                )
                .await
                .map(|r| r.rows_changed)
            }));
        }
        let mut changed = 0;
        for j in jobs {
            changed += j.await.unwrap().expect("no writer was refused");
        }
        assert_eq!(changed, 24);
        let notes = db.notes(None).await.unwrap();
        assert_eq!(notes.rows_returned, 24);
        // Every statement is attributed in the file, and one agent's rows are readable alone.
        let conn = rusqlite::Connection::open(db.path()).unwrap();
        let logged: i64 = conn
            .query_row("SELECT COUNT(*) FROM swarm_log", [], |r| r.get(0))
            .unwrap();
        assert_eq!(logged, 24);
        let one = db.notes(Some("k7".into())).await.unwrap();
        assert_eq!(one.rows_returned, 1);
        assert_eq!(one.rows[0][0], "a3");
    }

    #[tokio::test]
    async fn a_shell_writer_in_the_same_file_is_seen_by_the_runtime() {
        // The task environment may `sqlite3` the same file; the runtime's next read sees it.
        let db = std::sync::Arc::new(SharedDb::open(tmp("outside")).unwrap());
        let conn = rusqlite::Connection::open(db.path()).unwrap();
        conn.execute_batch(
            "INSERT INTO notes (agent, task, key, value, step, at_ms) \
             VALUES ('sandbox', 't9', 'k', 'written by sqlite3', 1, 0)",
        )
        .unwrap();
        drop(conn);
        let notes = db.notes(None).await.unwrap();
        assert_eq!(notes.rows_returned, 1);
        assert_eq!(notes.rows[0][3], "written by sqlite3");
    }

    #[tokio::test]
    async fn a_rejected_statement_leaves_the_database_untouched() {
        let db = std::sync::Arc::new(SharedDb::open(tmp("rejected")).unwrap());
        let err = db
            .execute("a0", "t1", 1, "ATTACH DATABASE 'x' AS y", 0)
            .await
            .unwrap_err();
        assert!(matches!(err, DbError::Rejected(_)), "{err}");
        let notes = db.notes(None).await.unwrap();
        assert_eq!(notes.rows_returned, 0, "no row was read");
        let conn = rusqlite::Connection::open(db.path()).unwrap();
        let logged: i64 = conn
            .query_row("SELECT COUNT(*) FROM swarm_log", [], |r| r.get(0))
            .unwrap();
        assert_eq!(logged, 0, "a rejected statement is not in the log either");
    }

    /// Issue #39: one connection serves every agent, so an agent-held transaction would also cover
    /// the statements other agents run in between. Transaction control is refused, and each accepted
    /// statement commits with its attribution row, so no agent can undo another's accepted write.
    #[tokio::test]
    async fn an_agent_cannot_hold_or_undo_another_agents_transaction() {
        let db = std::sync::Arc::new(SharedDb::open(tmp("txn")).unwrap());
        for statement in [
            "BEGIN",
            "begin immediate",
            "COMMIT",
            "ROLLBACK",
            "END",
            "SAVEPOINT s",
            "RELEASE s",
        ] {
            match run(&db, "a", statement).await.unwrap_err() {
                DbError::Rejected(m) => assert!(
                    m.contains("explicit transaction control"),
                    "{statement}: {m}"
                ),
                e => panic!("{statement}: {e}"),
            }
        }
        // The issue's sequence, as far as this API allows it: B's authorized write lands on its own,
        // and no later call by A can remove it or its attribution.
        let insert = |agent: &str, key: &str| {
            format!(
                "INSERT INTO notes (agent, task, key, value, step, at_ms) \
                 VALUES ('{agent}', 'task-{agent}', '{key}', 'completed', 1, 1)"
            )
        };
        assert_eq!(
            run(&db, "b", &insert("b", "result"))
                .await
                .unwrap()
                .rows_changed,
            1
        );
        assert!(run(&db, "a", "ROLLBACK").await.is_err());
        assert!(run(&db, "a", "COMMIT").await.is_err());
        let notes = db.notes(None).await.unwrap();
        assert_eq!(
            notes.rows_returned, 1,
            "B's write survived A's transaction statements"
        );
        assert_eq!(notes.rows[0][2], "result");
        let conn = rusqlite::Connection::open(db.path()).unwrap();
        let logged: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM swarm_log WHERE agent = 'b'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(logged, 1, "B's write keeps its attribution");
        // Independent writes from different agents still both land.
        assert_eq!(
            run(&db, "a", &insert("a", "mine"))
                .await
                .unwrap()
                .rows_changed,
            1
        );
        assert_eq!(db.notes(None).await.unwrap().rows_returned, 2);
    }

    async fn run(
        db: &std::sync::Arc<SharedDb>,
        agent: &str,
        sql: &str,
    ) -> Result<SqlResult, DbError> {
        db.execute(agent, "t1", 1, sql, 0).await
    }

    async fn rows(db: &std::sync::Arc<SharedDb>, sql: &str) -> Vec<Vec<String>> {
        db.execute("reader", "t0", 0, sql, 0).await.unwrap().rows
    }

    /// Issue #13: through the runtime an agent writes, changes and deletes its own `notes` rows,
    /// never another agent's (forging a claim included); a refused statement changes nothing,
    /// not even the agent's own rows it also touched, and is not logged.
    #[tokio::test]
    async fn an_agent_writes_only_its_own_notes_rows() {
        let db = std::sync::Arc::new(SharedDb::open(tmp("ownership")).unwrap());
        let insert = |agent: &str, key: &str, value: &str| {
            format!(
                "INSERT INTO notes (agent, task, key, value, step, at_ms) \
                 VALUES ('{agent}', 't1', '{key}', '{value}', 1, 0)"
            )
        };
        assert_eq!(
            run(&db, "a1", &insert("a1", "k", "mine"))
                .await
                .unwrap()
                .rows_changed,
            1
        );
        assert_eq!(
            run(&db, "a2", &insert("a2", "k", "theirs"))
                .await
                .unwrap()
                .rows_changed,
            1
        );
        let before = rows(
            &db,
            "SELECT agent, key, value FROM notes ORDER BY agent, key",
        )
        .await;
        for forged in [
            insert("a2", "k2", "forged"),
            insert("a2", "claim:fuel", "a2:0"),
            "UPDATE notes SET value = 'changed' WHERE agent = 'a2'".to_owned(),
            "UPDATE notes SET agent = 'a1', key = 'stolen' WHERE agent = 'a2'".to_owned(),
            "UPDATE notes SET agent = 'a2', key = 'moved' WHERE agent = 'a1'".to_owned(),
            "DELETE FROM notes WHERE agent = 'a2'".to_owned(),
            "DELETE FROM notes".to_owned(),
        ] {
            let err = run(&db, "a1", &forged).await.unwrap_err();
            assert!(
                matches!(&err, DbError::Rejected(r) if r == NOT_YOURS),
                "{forged}: {err}"
            );
        }
        assert_eq!(
            rows(
                &db,
                "SELECT agent, key, value FROM notes ORDER BY agent, key"
            )
            .await,
            before
        );
        run(
            &db,
            "a1",
            "UPDATE notes SET value = 'mine, edited' WHERE agent = 'a1'",
        )
        .await
        .unwrap();
        assert_eq!(
            run(&db, "a1", "DELETE FROM notes WHERE agent = 'a1'")
                .await
                .unwrap()
                .rows_changed,
            1
        );
        assert_eq!(
            rows(&db, "SELECT agent, value FROM notes").await,
            vec![vec!["a2".to_owned(), "theirs".to_owned()]]
        );
        let logged = rows(
            &db,
            "SELECT COUNT(*) FROM swarm_log WHERE agent IN ('a1', 'a2')",
        )
        .await;
        assert_eq!(
            logged,
            vec![vec!["4".to_owned()]],
            "only the statements that ran are logged"
        );
    }

    /// Issue #13: an agent cannot drop or alter the runtime's tables, write `swarm_log`, or
    /// touch the TEMP schema that holds the guard (or shadow `notes` there); its own tables
    /// stay its own to create and write.
    #[tokio::test]
    async fn the_runtime_tables_and_the_guard_are_out_of_an_agents_reach() {
        let db = std::sync::Arc::new(SharedDb::open(tmp("guard")).unwrap());
        for statement in [
            "DROP TABLE notes",
            "ALTER TABLE notes RENAME TO gone",
            "DROP INDEX notes_key",
            "DROP TABLE swarm_log",
            "ALTER TABLE swarm_log ADD COLUMN forged TEXT",
            "INSERT INTO swarm_log (agent, task, step, statement, rows, elapsed_us, at_ms) \
             VALUES ('a2', 't', 1, 'never ran', 0, 0, 0)",
            "UPDATE swarm_log SET agent = 'a2'",
            "DELETE FROM swarm_log",
            "DROP TRIGGER temp.swarm_notes_delete",
            "CREATE TEMP TABLE notes (agent, task, key, value, step, at_ms)",
            "CREATE TEMP VIEW peek AS SELECT 1",
        ] {
            let err = run(&db, "a1", statement).await.unwrap_err();
            assert!(matches!(err, DbError::Rejected(_)), "{statement}: {err}");
        }
        // The guard still holds: another agent's row is still refused.
        let forged = "INSERT INTO notes (agent, task, key, value, step, at_ms) \
                      VALUES ('a2', 't1', 'k', 'forged', 1, 0)";
        assert!(matches!(
            run(&db, "a1", forged).await.unwrap_err(),
            DbError::Rejected(_)
        ));
        run(&db, "a1", "CREATE TABLE mine (n INTEGER)")
            .await
            .unwrap();
        assert_eq!(
            run(&db, "a1", "INSERT INTO mine VALUES (7)")
                .await
                .unwrap()
                .rows_changed,
            1
        );
        let logged = rows(&db, "SELECT statement FROM swarm_log WHERE agent = 'a1'").await;
        assert_eq!(logged.len(), 2, "{logged:?}");
    }

    fn count(db: &SharedDb, sql: &str) -> i64 {
        let conn = rusqlite::Connection::open(db.path()).unwrap();
        conn.query_row(sql, [], |r| r.get(0)).unwrap()
    }

    /// Issue #108: the authorizer is deny-by-default. A unique index over a constant on
    /// `swarm_log` (which would make every later attribution write fail), indexes, views and
    /// triggers anywhere, and writes to SQLite's internal tables are refused; an agent's own
    /// tables — constraints, AUTOINCREMENT, ALTER and DROP included — still work.
    #[tokio::test]
    async fn the_authorizer_denies_by_default() {
        let db = std::sync::Arc::new(SharedDb::open(tmp("allowlist")).unwrap());
        run(
            &db,
            "a1",
            "CREATE TABLE mine (id INTEGER PRIMARY KEY AUTOINCREMENT, k TEXT UNIQUE)",
        )
        .await
        .unwrap();
        run(&db, "a1", "INSERT INTO mine (k) VALUES ('x')")
            .await
            .unwrap();
        for statement in [
            "CREATE UNIQUE INDEX jam ON swarm_log ((1))",
            "CREATE UNIQUE INDEX jam ON notes ((1))",
            "CREATE INDEX IF NOT EXISTS jam ON swarm_log (agent)",
            "CREATE INDEX mine_k ON mine (k)",
            "DROP INDEX notes_key",
            "CREATE VIEW peek AS SELECT * FROM swarm_log",
            "DROP VIEW IF EXISTS peek",
            "CREATE TRIGGER jam AFTER INSERT ON mine BEGIN SELECT 1; END",
            "CREATE TRIGGER jam BEFORE INSERT ON swarm_log BEGIN SELECT RAISE(ABORT, 'x'); END",
            "DROP TRIGGER IF EXISTS swarm_notes_insert",
            "UPDATE sqlite_sequence SET seq = 9223372036854775807 WHERE name = 'swarm_log'",
            "DELETE FROM sqlite_sequence",
            "CREATE TEMP TABLE shadow (a)",
            "CREATE TABLE temp.shadow (a)",
            "CREATE VIRTUAL TABLE v USING fts5(a)",
            "SELECT load_extension('x')",
        ] {
            let err = run(&db, "a1", statement).await.unwrap_err();
            assert!(matches!(err, DbError::Rejected(_)), "{statement}: {err}");
        }
        assert!(
            run(&db, "a1", "CREATE TABLE sqlite_mine (a)")
                .await
                .is_err()
        );
        assert!(
            authorize(
                &rusqlite::hooks::AuthContext {
                    action: rusqlite::hooks::AuthAction::CreateTable {
                        table_name: "sqlite_mine"
                    },
                    database_name: Some("main"),
                    accessor: None,
                },
                "create",
            )
            .is_some()
        );
        assert_eq!(
            count(
                &db,
                "SELECT COUNT(*) FROM sqlite_master WHERE type IN ('index', 'view', 'trigger') \
                 AND name NOT LIKE 'sqlite_autoindex_%'"
            ),
            1,
            "only the runtime's notes_key index exists"
        );
        // Also verify the SQLite authorizer callback directly on `db.conn` (bypassing
        // `classify()`) against real objects so every AuthAction branch is exercised directly.
        let outside = rusqlite::Connection::open(db.path()).unwrap();
        outside
            .execute_batch(
                "CREATE VIEW ext_view AS SELECT 1; \
                 CREATE INDEX ext_idx ON mine (k); \
                 CREATE TRIGGER ext_trg AFTER INSERT ON mine BEGIN SELECT 1; END;",
            )
            .unwrap();
        drop(outside);
        {
            let conn = db.conn.lock().unwrap();
            for raw_sql in [
                "CREATE UNIQUE INDEX jam ON swarm_log ((1))",
                "CREATE INDEX mine_k ON mine (k)",
                "DROP INDEX ext_idx",
                "DROP INDEX notes_key",
                "CREATE VIEW peek AS SELECT * FROM swarm_log",
                "DROP VIEW ext_view",
                "CREATE TRIGGER jam AFTER INSERT ON mine BEGIN SELECT 1; END",
                "DROP TRIGGER ext_trg",
                "CREATE TEMP TABLE shadow (a)",
                "CREATE VIRTUAL TABLE v USING fts5(a)",
                "PRAGMA writable_schema = ON",
                "ATTACH DATABASE ':memory:' AS aux",
                "REINDEX",
                "SAVEPOINT sp",
            ] {
                let guard = ExecutingGuard::begin(&db.executing, 99, None);
                guard.begin_agent("a1".into(), "");
                let res = conn.execute_batch(raw_sql);
                let reason = guard.end_agent();
                assert!(res.is_err(), "authorizer must reject raw SQL: {raw_sql}");
                assert!(
                    reason.is_some(),
                    "authorizer must set denied reason for: {raw_sql}"
                );
            }
        }
        let outside = rusqlite::Connection::open(db.path()).unwrap();
        outside
            .execute_batch("DROP VIEW ext_view; DROP INDEX ext_idx; DROP TRIGGER ext_trg;")
            .unwrap();
        drop(outside);
        // The agent's own table stays its own: ALTER, more rows, DROP.
        run(&db, "a1", "ALTER TABLE mine ADD COLUMN v TEXT")
            .await
            .unwrap();
        run(&db, "a1", "ALTER TABLE mine RENAME TO mine2")
            .await
            .unwrap();
        run(&db, "a1", "INSERT INTO mine2 (k, v) VALUES ('y', 'z')")
            .await
            .unwrap();
        run(&db, "a1", "ANALYZE").await.unwrap();
        run(&db, "a1", "DROP TABLE mine2").await.unwrap();
        // Attribution still works after every refusal.
        let ok = run(&db, "a1", "CREATE TABLE after (a)").await.unwrap();
        assert!(ok.is_empty());
        assert_eq!(
            count(
                &db,
                "SELECT COUNT(*) FROM swarm_log WHERE statement = 'CREATE TABLE after (a)'"
            ),
            1
        );
    }

    /// Issue #108: a failed attribution write rolls the statement back — no unattributed change.
    #[tokio::test]
    async fn a_failed_attribution_write_rolls_the_statement_back() {
        let db = std::sync::Arc::new(SharedDb::open(tmp("audit-fail")).unwrap());
        run(&db, "a1", "CREATE TABLE mine (n INTEGER)")
            .await
            .unwrap();
        // An outside writer (not subject to the guard) breaks swarm_log inserts.
        let outside = rusqlite::Connection::open(db.path()).unwrap();
        outside
            .execute_batch(
                "CREATE TRIGGER jam BEFORE INSERT ON swarm_log \
                 BEGIN SELECT RAISE(ABORT, 'audit jammed'); END;",
            )
            .unwrap();
        let err = run(&db, "a1", "INSERT INTO mine VALUES (1)")
            .await
            .unwrap_err();
        assert!(
            matches!(&err, DbError::Sqlite(m) if m.contains("attribution log write failed")),
            "{err}"
        );
        assert_eq!(count(&db, "SELECT COUNT(*) FROM mine"), 0, "rolled back");
        outside.execute_batch("DROP TRIGGER jam").unwrap();
        run(&db, "a1", "INSERT INTO mine VALUES (2)").await.unwrap();
        assert_eq!(count(&db, "SELECT COUNT(*) FROM mine"), 1);
        assert_eq!(
            count(
                &db,
                "SELECT COUNT(*) FROM swarm_log WHERE statement LIKE 'INSERT INTO mine%'"
            ),
            1
        );
    }

    /// Issue #108: the executing agent cannot outlive its call on any exit path — early error
    /// and panic included — so the runtime's own statements never run under an agent's guard.
    #[test]
    fn the_executing_agent_is_reset_on_every_exit_path() {
        let executing = Mutex::new(Executing::default());
        let early = |fail: bool| -> Result<(), DbError> {
            let guard = ExecutingGuard::begin(&executing, 7, None);
            guard.begin_agent("a1".into(), "select");
            if fail {
                return Err(DbError::Sqlite("early".into()));
            }
            guard.end_agent();
            Ok(())
        };
        assert!(early(true).is_err());
        assert!(lock(&executing).agent.is_none());
        assert_eq!(lock(&executing).call, 0);
        early(false).unwrap();
        assert!(lock(&executing).agent.is_none());
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let guard = ExecutingGuard::begin(&executing, 8, None);
            guard.begin_agent("a2".into(), "insert");
            panic!("mid-statement");
        }));
        assert!(caught.is_err());
        let e = lock(&executing);
        assert!(e.agent.is_none() && e.call == 0 && e.deadline.is_none());
    }

    /// Issue #108 end to end: after an agent's refused statement, the runtime's own read is not
    /// subject to the agent authorizer.
    #[tokio::test]
    async fn a_refused_statement_does_not_leak_its_agent() {
        let db = std::sync::Arc::new(SharedDb::open(tmp("leak")).unwrap());
        assert!(run(&db, "a1", "DROP TABLE notes").await.is_err());
        assert!(lock(&db.executing).agent.is_none());
        db.notes(None).await.unwrap();
    }

    const RUNAWAY: &str =
        "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) SELECT count(*) FROM c";

    /// Issue #109: a runaway query is interrupted at its deadline, the connection is free for
    /// the next caller right away, and nothing is attributed.
    #[tokio::test]
    async fn a_runaway_query_is_interrupted_and_releases_the_connection() {
        let db = std::sync::Arc::new(
            SharedDb::open(tmp("runaway"))
                .unwrap()
                .with_timeout(Duration::from_millis(300)),
        );
        let started = Instant::now();
        let err = run(&db, "a1", RUNAWAY).await.unwrap_err();
        assert!(matches!(err, DbError::Timeout), "{err}");
        // The next statement runs immediately: the blocking worker no longer holds `conn`.
        let next = Instant::now();
        let r = run(&db, "a1", "SELECT 41 + 1").await.unwrap();
        assert_eq!(r.rows, vec![vec!["42".to_owned()]]);
        assert!(
            next.elapsed() < Duration::from_millis(250),
            "{:?}",
            next.elapsed()
        );
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(
            count(
                &db,
                "SELECT COUNT(*) FROM swarm_log WHERE statement LIKE 'WITH%'"
            ),
            0
        );
        assert_eq!(lock(&db.executing).call, 0);
    }

    /// Issue #109: an interrupted write leaves nothing behind (its transaction rolls back).
    #[tokio::test]
    async fn a_runaway_write_is_interrupted_and_rolled_back() {
        let db = std::sync::Arc::new(
            SharedDb::open(tmp("runaway-write"))
                .unwrap()
                .with_timeout(Duration::from_millis(300)),
        );
        run(&db, "a1", "CREATE TABLE big (n INTEGER)")
            .await
            .unwrap();
        let err = run(
            &db,
            "a1",
            "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) \
             INSERT INTO big SELECT n FROM c",
        )
        .await
        .unwrap_err();
        assert!(matches!(err, DbError::Timeout), "{err}");
        assert_eq!(count(&db, "SELECT COUNT(*) FROM big"), 0);
        assert_eq!(
            count(&db, "SELECT COUNT(*) FROM swarm_log"),
            1,
            "only the CREATE"
        );
    }

    /// Issue #109: when the caller's timeout fires while the call holds the connection, the
    /// caller interrupts SQLite through the interrupt handle (here the progress-handler deadline
    /// is disabled, so only that interrupt can stop the statement).
    #[tokio::test]
    async fn the_callers_timeout_interrupts_its_own_statement() {
        let db = std::sync::Arc::new(
            SharedDb::open(tmp("interrupt-handle"))
                .unwrap()
                .with_timeout(Duration::from_millis(300)),
        );
        {
            let conn = db.conn.lock().unwrap();
            conn.progress_handler(0, None::<fn() -> bool>).unwrap();
        }
        let err = run(&db, "a1", RUNAWAY).await.unwrap_err();
        assert!(matches!(err, DbError::Timeout), "{err}");
        // The interrupted worker releases the connection promptly.
        let waited = Instant::now();
        let conn = tokio::task::spawn_blocking({
            let db = db.clone();
            move || db.conn.lock().is_ok()
        });
        assert!(
            tokio::time::timeout(Duration::from_secs(2), conn)
                .await
                .unwrap()
                .unwrap()
        );
        assert!(waited.elapsed() < Duration::from_secs(2));
    }

    /// Issue #109: a call whose deadline passed while it waited for the connection never runs.
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn a_call_that_timed_out_waiting_never_runs() {
        let db = std::sync::Arc::new(
            SharedDb::open(tmp("queued"))
                .unwrap()
                .with_timeout(Duration::from_millis(150)),
        );
        run(&db, "a1", "CREATE TABLE q (n INTEGER)").await.unwrap();
        let held = db.conn.lock().unwrap();
        let err = run(&db, "a1", "INSERT INTO q VALUES (1)")
            .await
            .unwrap_err();
        assert!(matches!(err, DbError::Timeout), "{err}");
        drop(held);
        // Let the queued worker take the connection and give up.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(count(&db, "SELECT COUNT(*) FROM q"), 0);
        run(&db, "a1", "INSERT INTO q VALUES (2)").await.unwrap();
        assert_eq!(count(&db, "SELECT COUNT(*) FROM q"), 1);
    }

    /// Issue #109: an unbounded result stops at the row cap instead of being scanned to the end
    /// (this query never ends), and the byte cap stops the scan the same way.
    #[tokio::test]
    async fn an_unbounded_result_stops_at_the_row_and_byte_caps() {
        let db = std::sync::Arc::new(SharedDb::open(tmp("caps")).unwrap());
        let started = Instant::now();
        let r = run(
            &db,
            "a1",
            "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) SELECT n FROM c",
        )
        .await
        .unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(r.rows.len(), DEFAULT_MAX_DB_ROWS);
        assert_eq!(r.rows_returned as usize, DEFAULT_MAX_DB_ROWS + 1);
        assert!(r.truncated);
        let r = run(
            &db,
            "a1",
            "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) \
             SELECT printf('%.500c', 'x') FROM c",
        )
        .await
        .unwrap();
        let shown: usize = r.rows.iter().flatten().map(String::len).sum();
        assert!(r.truncated);
        assert!((DEFAULT_MAX_DB_RESULT_BYTES..DEFAULT_MAX_DB_RESULT_BYTES + 512).contains(&shown));
        assert_eq!(r.rows_returned as usize, r.rows.len() + 1);
        assert!(r.rows.len() < DEFAULT_MAX_DB_ROWS);
    }
}
