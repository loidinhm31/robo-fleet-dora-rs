use std::ffi::OsString;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use eyre::Result;
use tokio::process::Command;
use tokio::time::{sleep, timeout, Instant};
use tracing::warn;

use crate::config::PowerConfig;

use super::{
    build_param_set_args, build_start_args, build_stop_args, is_not_connected, parse_list_ndjson,
    DataflowEntry, DoraCtl, DoraCtlError,
};

pub const DEFAULT_UP_TIMEOUT: Duration = Duration::from_secs(15);
pub const DEFAULT_START_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_STOP_EXTRA_TIMEOUT: Duration = Duration::from_secs(25);
pub const DEFAULT_LIST_TIMEOUT: Duration = Duration::from_secs(10);
pub const DEFAULT_PARAM_SET_TIMEOUT: Duration = Duration::from_secs(10);
pub const DEFAULT_CLEAN_TIMEOUT: Duration = Duration::from_secs(10);
pub const DEFAULT_PARAM_RETRY_BACKOFF: Duration = Duration::from_millis(250);
pub const DEFAULT_PARAM_RETRY_TOTAL: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CommandSpec {
    pub(super) program: PathBuf,
    pub(super) args: Vec<OsString>,
    pub(super) env: Vec<(String, String)>,
    pub(super) timeout: Duration,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CommandOutput {
    pub(super) success: bool,
    pub(super) exit_code: Option<i32>,
    pub(super) stdout: String,
    pub(super) stderr: String,
}

#[async_trait]
pub(super) trait CommandRunner: Send + Sync {
    async fn run(&self, spec: CommandSpec) -> Result<CommandOutput>;
}

struct TokioCommandRunner;

#[async_trait]
impl CommandRunner for TokioCommandRunner {
    async fn run(&self, spec: CommandSpec) -> Result<CommandOutput> {
        let mut cmd = Command::new(&spec.program);
        cmd.args(&spec.args);
        cmd.kill_on_drop(true);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        for (key, value) in &spec.env {
            cmd.env(key, value);
        }

        let child = cmd.spawn().map_err(|err| {
            DoraCtlError::Cli(format!("failed to spawn {}: {err}", spec.program.display()))
        })?;

        let output = match timeout(spec.timeout, child.wait_with_output()).await {
            Ok(Ok(out)) => out,
            Ok(Err(err)) => {
                return Err(eyre::Report::new(DoraCtlError::Cli(format!(
                    "failed awaiting {}: {err}",
                    spec.program.display()
                ))));
            }
            Err(_) => {
                return Err(eyre::Report::new(DoraCtlError::Timeout(format!(
                    "{} timed out after {:?}",
                    spec.program.display(),
                    spec.timeout
                ))));
            }
        };

        Ok(CommandOutput {
            success: output.status.success(),
            exit_code: output.status.code(),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        })
    }
}

/// Hardened CLI adapter driving `dora` exclusively via direct subprocess arguments.
#[derive(Clone)]
pub struct DoraCliCtl {
    pub(super) dora_bin: PathBuf,
    pub(super) coordinator_port: Option<u16>,
    pub(super) up_timeout: Duration,
    pub(super) start_timeout: Duration,
    pub(super) stop_extra_timeout: Duration,
    pub(super) list_timeout: Duration,
    pub(super) param_set_timeout: Duration,
    pub(super) clean_timeout: Duration,
    pub(super) param_retry_backoff: Duration,
    pub(super) param_retry_total: Duration,
    pub(super) runner: Arc<dyn CommandRunner>,
}

impl fmt::Debug for DoraCliCtl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DoraCliCtl")
            .field("dora_bin", &self.dora_bin)
            .field("coordinator_port", &self.coordinator_port)
            .field("up_timeout", &self.up_timeout)
            .field("start_timeout", &self.start_timeout)
            .field("stop_extra_timeout", &self.stop_extra_timeout)
            .field("list_timeout", &self.list_timeout)
            .field("param_set_timeout", &self.param_set_timeout)
            .field("clean_timeout", &self.clean_timeout)
            .field("param_retry_backoff", &self.param_retry_backoff)
            .field("param_retry_total", &self.param_retry_total)
            .finish()
    }
}

impl DoraCliCtl {
    /// Construct a CLI adapter with standard timeouts and `param_set` retry policy.
    pub fn new(dora_bin: impl Into<PathBuf>, coordinator_port: Option<u16>) -> Self {
        Self {
            dora_bin: dora_bin.into(),
            coordinator_port,
            up_timeout: DEFAULT_UP_TIMEOUT,
            start_timeout: DEFAULT_START_TIMEOUT,
            stop_extra_timeout: DEFAULT_STOP_EXTRA_TIMEOUT,
            list_timeout: DEFAULT_LIST_TIMEOUT,
            param_set_timeout: DEFAULT_PARAM_SET_TIMEOUT,
            clean_timeout: DEFAULT_CLEAN_TIMEOUT,
            param_retry_backoff: DEFAULT_PARAM_RETRY_BACKOFF,
            param_retry_total: DEFAULT_PARAM_RETRY_TOTAL,
            runner: Arc::new(TokioCommandRunner),
        }
    }

    /// Construct from validated [`PowerConfig`].
    pub fn from_config(config: &PowerConfig) -> Self {
        Self::new(config.dora_bin.clone(), config.dora_coordinator_port)
    }

    /// Override the `param_set` `"not connected"` retry backoff and total window.
    pub fn with_param_retry(mut self, backoff: Duration, total: Duration) -> Self {
        self.param_retry_backoff = backoff.max(Duration::from_millis(1));
        self.param_retry_total = total;
        self
    }

    pub fn dora_bin(&self) -> &Path {
        &self.dora_bin
    }

    pub fn coordinator_port(&self) -> Option<u16> {
        self.coordinator_port
    }

    pub fn up_timeout(&self) -> Duration {
        self.up_timeout
    }

    pub fn start_timeout(&self) -> Duration {
        self.start_timeout
    }

    pub fn stop_extra_timeout(&self) -> Duration {
        self.stop_extra_timeout
    }

    pub fn list_timeout(&self) -> Duration {
        self.list_timeout
    }

    pub fn param_set_timeout(&self) -> Duration {
        self.param_set_timeout
    }

    pub fn clean_timeout(&self) -> Duration {
        self.clean_timeout
    }

    pub fn param_retry_total(&self) -> Duration {
        self.param_retry_total
    }

    fn base_env(&self) -> Vec<(String, String)> {
        let mut env = Vec::new();
        if let Some(port) = self.coordinator_port {
            env.push(("DORA_COORDINATOR_PORT".to_string(), port.to_string()));
        }
        env
    }

    async fn run_checked(
        &self,
        args: Vec<OsString>,
        env: Vec<(String, String)>,
        wait: Duration,
        op: &str,
    ) -> Result<CommandOutput> {
        let spec = CommandSpec {
            program: self.dora_bin.clone(),
            args,
            env,
            timeout: wait,
        };
        let output = self.runner.run(spec).await?;
        if !output.success {
            return Err(eyre::Report::new(DoraCtlError::Cli(format!(
                "dora {op} failed (exit={:?}): {}",
                output.exit_code,
                output.stderr.trim()
            ))));
        }
        Ok(output)
    }
}

#[async_trait]
impl DoraCtl for DoraCliCtl {
    async fn up(&self) -> Result<()> {
        let mut env = self.base_env();
        env.push(("DORA_ZENOH_MULTICAST".to_string(), "off".to_string()));
        self.run_checked(vec![OsString::from("up")], env, self.up_timeout, "up")
            .await?;
        Ok(())
    }

    async fn start(&self, yaml: &Path, name: &str, extra_env: &[(&str, &str)]) -> Result<()> {
        let args = build_start_args(yaml, name, extra_env)?;
        // extra_env passes strictly via `--env KEY=VALUE` args (F2), never via Command::env.
        self.run_checked(args, self.base_env(), self.start_timeout, "start")
            .await?;
        Ok(())
    }

    async fn stop(&self, name: &str, grace: Duration) -> Result<()> {
        let args = build_stop_args(name, grace)?;
        let spec = CommandSpec {
            program: self.dora_bin.clone(),
            args,
            env: self.base_env(),
            timeout: grace.saturating_add(self.stop_extra_timeout),
        };
        let output = self.runner.run(spec).await?;
        if output.success {
            return Ok(());
        }

        let stop_stderr = output.stderr.trim().to_string();
        match self.list().await {
            Ok(entries) => {
                let still_running = entries
                    .iter()
                    .any(|entry| entry.name == name && entry.is_running());
                if !still_running {
                    warn!(
                        dataflow = name,
                        exit_code = ?output.exit_code,
                        stderr = %stop_stderr,
                        "dora stop exited non-zero but dataflow is no longer Running; treating stop as succeeded"
                    );
                    return Ok(());
                }
                Err(eyre::Report::new(DoraCtlError::Cli(format!(
                    "dora stop failed for {name} (exit={:?}) and dataflow is still Running: {stop_stderr}",
                    output.exit_code
                ))))
            }
            Err(list_err) => {
                let msg = format!(
                    "dora stop failed for {name} (exit={:?}: {stop_stderr}); fallback list() also failed: {list_err}",
                    output.exit_code
                );
                let err = match list_err.downcast_ref::<DoraCtlError>() {
                    Some(DoraCtlError::Timeout(_)) => DoraCtlError::Timeout(msg),
                    _ => DoraCtlError::Cli(msg),
                };
                Err(eyre::Report::new(err))
            }
        }
    }

    async fn list(&self) -> Result<Vec<DataflowEntry>> {
        let args = vec![
            OsString::from("list"),
            OsString::from("--format"),
            OsString::from("json"),
        ];
        let output = self
            .run_checked(args, self.base_env(), self.list_timeout, "list")
            .await?;
        parse_list_ndjson(&output.stdout)
    }

    async fn param_set(
        &self,
        dataflow: &str,
        node: &str,
        key: &str,
        json_value: &str,
    ) -> Result<()> {
        let args = build_param_set_args(dataflow, node, key, json_value)?;
        let started = Instant::now();
        let mut attempt: u32 = 0;

        loop {
            attempt += 1;
            let spec = CommandSpec {
                program: self.dora_bin.clone(),
                args: args.clone(),
                env: self.base_env(),
                timeout: self.param_set_timeout,
            };
            let output = self.runner.run(spec).await?;
            if output.success {
                return Ok(());
            }

            let stderr_trimmed = output.stderr.trim();
            if !is_not_connected(stderr_trimmed) {
                return Err(eyre::Report::new(DoraCtlError::Cli(format!(
                    "dora param set failed for {dataflow}/{node}.{key} (exit={:?}): {stderr_trimmed}",
                    output.exit_code
                ))));
            }

            let elapsed = started.elapsed();
            if elapsed >= self.param_retry_total {
                return Err(eyre::Report::new(DoraCtlError::Cli(format!(
                    "dora param set failed for {dataflow}/{node}.{key} after {attempt} attempt(s) ({elapsed:?}): {stderr_trimmed}"
                ))));
            }

            let remaining = self.param_retry_total.saturating_sub(elapsed);
            sleep(self.param_retry_backoff.min(remaining)).await;
        }
    }

    async fn clean(&self) -> Result<()> {
        self.run_checked(
            vec![OsString::from("clean")],
            self.base_env(),
            self.clean_timeout,
            "clean",
        )
        .await?;
        Ok(())
    }
}
