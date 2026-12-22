//! Deterministic in-memory mock for [`DoraCtl`].
//!
//! Used by FSM unit tests (`state_machine.rs`) and Phase 02 integration tests.
//!
//! # API Summary
//! - Call recording: `calls()`, `clear_calls()`, [`MockCall`] + [`MockCall::op`].
//! - Shared event log: [`MockDoraCtl::with_log`] (`Arc<Mutex<Vec<String>>>`) emits
//!   `ctl:up`, `ctl:start <name> [env=K=V ...]`, `ctl:stop <name>`,
//!   `ctl:param_set <df> <node> <key> <val>`, `ctl:list`, and `ctl:clean` to assert
//!   ordering against `OutPruner` (`pruner:prune ...`).
//! - Failure injection: `fail_next(op, kind)` (one-shot), `fail_sticky(op, kind)`
//!   (persistent), `clear_sticky_failure(op)`, `clear_failures()` with [`MockFailureKind`].
//! - Delay injection: `set_delay(op, duration)`, `clear_delay(op)`.
//! - Running state: `set_entries(entries)`, `set_running(names)`, `entries()`;
//!   successful `start` adds `name` as `"Running"` and successful `stop` removes `name`.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use eyre::Result;
use uuid::Uuid;

use super::{validate_env_pair, DataflowEntry, DoraCtl, DoraCtlError};

/// Operation discriminant used for failure and delay injection in [`MockDoraCtl`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MockOp {
    Up,
    Start,
    Stop,
    List,
    ParamSet,
    Clean,
}

/// Recorded invocation captured by [`MockDoraCtl`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MockCall {
    Up,
    Start {
        yaml: PathBuf,
        name: String,
        extra_env: Vec<(String, String)>,
    },
    Stop {
        name: String,
        grace: Duration,
    },
    List,
    ParamSet {
        dataflow: String,
        node: String,
        key: String,
        json_value: String,
    },
    Clean,
}

impl MockCall {
    /// Returns the operation kind of this recorded call.
    pub fn op(&self) -> MockOp {
        match self {
            Self::Up => MockOp::Up,
            Self::Start { .. } => MockOp::Start,
            Self::Stop { .. } => MockOp::Stop,
            Self::List => MockOp::List,
            Self::ParamSet { .. } => MockOp::ParamSet,
            Self::Clean => MockOp::Clean,
        }
    }
}

/// Injected error flavor produced by [`MockDoraCtl`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MockFailureKind {
    Cli(String),
    Timeout(String),
}

impl MockFailureKind {
    fn into_error(self) -> DoraCtlError {
        match self {
            Self::Cli(msg) => DoraCtlError::Cli(msg),
            Self::Timeout(msg) => DoraCtlError::Timeout(msg),
        }
    }
}

#[derive(Debug, Default)]
struct MockState {
    calls: Vec<MockCall>,
    entries: Vec<DataflowEntry>,
    one_shot_failures: HashMap<MockOp, VecDeque<MockFailureKind>>,
    sticky_failures: HashMap<MockOp, MockFailureKind>,
    delays: HashMap<MockOp, Duration>,
    event_log: Option<Arc<Mutex<Vec<String>>>>,
}

/// Thread-safe mock implementation of [`DoraCtl`] for deterministic tests.
#[derive(Debug, Clone, Default)]
pub struct MockDoraCtl {
    state: Arc<Mutex<MockState>>,
}

impl MockDoraCtl {
    /// Create a fresh mock with empty call history and no running dataflows.
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a shared event log receiving `ctl:...` lines on every invocation.
    pub fn with_log(self, log: Arc<Mutex<Vec<String>>>) -> Self {
        self.attach_log(log);
        self
    }

    /// Attach or replace the shared event log on an existing handle.
    pub fn attach_log(&self, log: Arc<Mutex<Vec<String>>>) {
        self.state.lock().expect("mock lock poisoned").event_log = Some(log);
    }

    /// Queue a one-shot failure returned on the next call to `op`.
    pub fn fail_next(&self, op: MockOp, failure: MockFailureKind) {
        self.state
            .lock()
            .expect("mock lock poisoned")
            .one_shot_failures
            .entry(op)
            .or_default()
            .push_back(failure);
    }

    /// Set a sticky failure returned on every call to `op` until cleared.
    pub fn fail_sticky(&self, op: MockOp, failure: MockFailureKind) {
        self.state
            .lock()
            .expect("mock lock poisoned")
            .sticky_failures
            .insert(op, failure);
    }

    /// Clear a sticky failure for `op`.
    pub fn clear_sticky_failure(&self, op: MockOp) {
        self.state
            .lock()
            .expect("mock lock poisoned")
            .sticky_failures
            .remove(&op);
    }

    /// Clear all queued one-shot and sticky failures.
    pub fn clear_failures(&self) {
        let mut guard = self.state.lock().expect("mock lock poisoned");
        guard.one_shot_failures.clear();
        guard.sticky_failures.clear();
    }

    /// Configure an async sleep duration applied to `op` before completion.
    pub fn set_delay(&self, op: MockOp, delay: Duration) {
        self.state
            .lock()
            .expect("mock lock poisoned")
            .delays
            .insert(op, delay);
    }

    /// Remove any configured delay for `op`.
    pub fn clear_delay(&self, op: MockOp) {
        self.state
            .lock()
            .expect("mock lock poisoned")
            .delays
            .remove(&op);
    }

    /// Replace the full dataflow table returned by `list()`.
    pub fn set_entries(&self, entries: Vec<DataflowEntry>) {
        self.state.lock().expect("mock lock poisoned").entries = entries;
    }

    /// Replace the dataflow table with `"Running"` entries for `names`.
    pub fn set_running(&self, names: &[&str]) {
        let entries = names
            .iter()
            .map(|name| DataflowEntry {
                uuid: Uuid::new_v4().to_string(),
                name: (*name).to_string(),
                status: "Running".to_string(),
            })
            .collect();
        self.set_entries(entries);
    }

    /// Snapshot the current dataflow table held by the mock.
    pub fn entries(&self) -> Vec<DataflowEntry> {
        self.state
            .lock()
            .expect("mock lock poisoned")
            .entries
            .clone()
    }

    /// Snapshot all recorded [`MockCall`] entries in invocation order.
    pub fn calls(&self) -> Vec<MockCall> {
        self.state.lock().expect("mock lock poisoned").calls.clone()
    }

    /// Clear recorded calls without altering running entries or failure rules.
    pub fn clear_calls(&self) {
        self.state.lock().expect("mock lock poisoned").calls.clear();
    }

    async fn run_op<T>(
        &self,
        op: MockOp,
        call: MockCall,
        log_line: String,
        on_ok: impl FnOnce(&mut MockState) -> T,
    ) -> Result<T> {
        let (delay, log_handle) = {
            let mut guard = self.state.lock().expect("mock lock poisoned");
            guard.calls.push(call);
            (guard.delays.get(&op).copied(), guard.event_log.clone())
        };
        if let Some(log) = log_handle {
            log.lock().expect("event log lock poisoned").push(log_line);
        }
        if let Some(d) = delay {
            tokio::time::sleep(d).await;
        }
        let mut guard = self.state.lock().expect("mock lock poisoned");
        if let Some(failure) = guard
            .one_shot_failures
            .get_mut(&op)
            .and_then(VecDeque::pop_front)
            .or_else(|| guard.sticky_failures.get(&op).cloned())
        {
            return Err(eyre::Report::new(failure.into_error()));
        }
        Ok(on_ok(&mut guard))
    }
}

#[async_trait]
impl DoraCtl for MockDoraCtl {
    async fn up(&self) -> Result<()> {
        self.run_op(MockOp::Up, MockCall::Up, "ctl:up".into(), |_| ())
            .await
    }

    async fn start(&self, yaml: &Path, name: &str, extra_env: &[(&str, &str)]) -> Result<()> {
        let owned_env: Vec<(String, String)> = extra_env
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        let log_line = if owned_env.is_empty() {
            format!("ctl:start {name}")
        } else {
            let env_str = owned_env
                .iter()
                .map(|(k, v)| format!("env={k}={v}"))
                .collect::<Vec<_>>()
                .join(" ");
            format!("ctl:start {name} {env_str}")
        };
        let call = MockCall::Start {
            yaml: yaml.to_path_buf(),
            name: name.to_string(),
            extra_env: owned_env,
        };
        for (k, v) in extra_env {
            validate_env_pair(k, v)?;
        }
        self.run_op(MockOp::Start, call, log_line, |state| {
            state.entries.retain(|entry| entry.name != name);
            state.entries.push(DataflowEntry {
                uuid: Uuid::new_v4().to_string(),
                name: name.to_string(),
                status: "Running".to_string(),
            });
        })
        .await
    }

    async fn stop(&self, name: &str, grace: Duration) -> Result<()> {
        let call = MockCall::Stop {
            name: name.to_string(),
            grace,
        };
        self.run_op(MockOp::Stop, call, format!("ctl:stop {name}"), |state| {
            state.entries.retain(|entry| entry.name != name);
        })
        .await
    }

    async fn list(&self) -> Result<Vec<DataflowEntry>> {
        self.run_op(MockOp::List, MockCall::List, "ctl:list".into(), |state| {
            state.entries.clone()
        })
        .await
    }

    async fn param_set(
        &self,
        dataflow: &str,
        node: &str,
        key: &str,
        json_value: &str,
    ) -> Result<()> {
        let call = MockCall::ParamSet {
            dataflow: dataflow.to_string(),
            node: node.to_string(),
            key: key.to_string(),
            json_value: json_value.to_string(),
        };
        self.run_op(
            MockOp::ParamSet,
            call,
            format!("ctl:param_set {dataflow} {node} {key} {json_value}"),
            |_| (),
        )
        .await
    }

    async fn clean(&self) -> Result<()> {
        self.run_op(MockOp::Clean, MockCall::Clean, "ctl:clean".into(), |_| ())
            .await
    }
}
