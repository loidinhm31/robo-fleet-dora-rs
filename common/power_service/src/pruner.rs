use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use eyre::WrapErr;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tracing::warn;

use crate::config::PowerConfig;

/// Default timeout for [`ScriptOutPruner::prune`].
pub const DEFAULT_PRUNE_TIMEOUT: Duration = Duration::from_secs(15);

const MAX_STDERR_CHARS: usize = 500;

/// Abstraction for pruning old Dora `out/<uuid>/` log directories before `dora start`.
#[async_trait]
pub trait OutPruner: Send + Sync {
    async fn prune(&self) -> eyre::Result<()>;
}

/// Invoke [`OutPruner::prune`] as best-effort, logging `warn!` on error so wake is never blocked.
///
/// Returns `true` when pruning succeeded and `false` when an error was logged and swallowed.
pub async fn prune_best_effort(pruner: &dyn OutPruner) -> bool {
    match pruner.prune().await {
        Ok(()) => true,
        Err(err) => {
            warn!(error = %err, "out directory pruning failed; continuing");
            false
        }
    }
}

/// [`OutPruner`] implementation that executes `prune-dora-out.sh --keep <N> [OUT_DIR ...]`.
#[derive(Debug, Clone)]
pub struct ScriptOutPruner {
    pub script: PathBuf,
    pub keep: usize,
    pub out_dirs: Vec<PathBuf>,
    pub timeout: Duration,
}

impl ScriptOutPruner {
    /// Construct a pruner running `script --keep <keep> <out_dirs...>` with [`DEFAULT_PRUNE_TIMEOUT`].
    pub fn new(script: impl Into<PathBuf>, keep: usize, out_dirs: Vec<PathBuf>) -> Self {
        Self {
            script: script.into(),
            keep,
            out_dirs,
            timeout: DEFAULT_PRUNE_TIMEOUT,
        }
    }

    /// Construct from validated [`PowerConfig`].
    pub fn from_config(config: &PowerConfig) -> Self {
        Self::new(
            config.prune_script.clone(),
            config.prune_keep,
            vec![config.dora_out_dir.clone()],
        )
    }

    /// Override the subprocess execution timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

#[async_trait]
impl OutPruner for ScriptOutPruner {
    async fn prune(&self) -> eyre::Result<()> {
        let mut cmd = Command::new(&self.script);
        cmd.arg("--keep")
            .arg(self.keep.to_string())
            .args(&self.out_dirs)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = spawn_with_busy_retry(&mut cmd, &self.script).await?;

        let stderr = child.stderr.take();

        let waited = tokio::time::timeout(self.timeout, async {
            tokio::join!(child.wait(), read_stream(stderr))
        })
        .await;

        let (wait_res, stderr_bytes) = match waited {
            Ok(parts) => parts,
            Err(_) => {
                let _ = child.kill().await;
                return Err(eyre::eyre!(
                    "out pruner {} timed out after {:?}",
                    self.script.display(),
                    self.timeout
                ));
            }
        };

        let status = wait_res
            .wrap_err_with(|| format!("failed waiting for out pruner {}", self.script.display()))?;

        if !status.success() {
            let code = status
                .code()
                .map(|c| c.to_string())
                .unwrap_or_else(|| "signal".to_string());
            let summary = summarize_stderr(&stderr_bytes);
            if summary.is_empty() {
                return Err(eyre::eyre!(
                    "out pruner {} exited with status {code}",
                    self.script.display()
                ));
            }
            return Err(eyre::eyre!(
                "out pruner {} exited with status {code}: {summary}",
                self.script.display()
            ));
        }

        Ok(())
    }
}

async fn spawn_with_busy_retry(cmd: &mut Command, script: &Path) -> eyre::Result<Child> {
    // Guard against transient ETXTBSY when concurrent threads/tests fork while writing scripts.
    const MAX_ATTEMPTS: usize = 5;
    for attempt in 0..MAX_ATTEMPTS {
        match cmd.spawn() {
            Ok(child) => return Ok(child),
            Err(err)
                if err.kind() == std::io::ErrorKind::ExecutableFileBusy
                    && attempt + 1 < MAX_ATTEMPTS =>
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            Err(err) => {
                return Err(err)
                    .wrap_err_with(|| format!("failed to spawn out pruner {}", script.display()));
            }
        }
    }
    unreachable!("loop returns on final attempt")
}

async fn read_stream(stream: Option<impl AsyncRead + Unpin>) -> Vec<u8> {
    let Some(mut reader) = stream else {
        return Vec::new();
    };
    let mut buf = Vec::new();
    let _ = reader.read_to_end(&mut buf).await;
    buf
}

fn summarize_stderr(stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut chars = trimmed.chars();
    let truncated: String = chars.by_ref().take(MAX_STDERR_CHARS).collect();
    if chars.next().is_some() {
        format!("{truncated}...")
    } else {
        truncated
    }
}

/// Test-friendly [`OutPruner`] recording calls, shared event ordering, and injectable failures.
#[derive(Debug, Default)]
pub struct RecordingOutPruner {
    calls: AtomicUsize,
    fail_next: Mutex<Option<String>>,
    always_fail: Mutex<Option<String>>,
    log: Option<Arc<Mutex<Vec<String>>>>,
}

impl RecordingOutPruner {
    /// Create a pruner with zero calls and no shared event log.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a pruner that appends `"pruner:prune"` to `log` on each [`OutPruner::prune`] call.
    pub fn with_log(log: Arc<Mutex<Vec<String>>>) -> Self {
        Self {
            log: Some(log),
            ..Self::default()
        }
    }

    /// Inject a one-shot error message for the next [`OutPruner::prune`] invocation.
    pub fn fail_next(&self, message: impl Into<String>) {
        *self.fail_next.lock().unwrap_or_else(|e| e.into_inner()) = Some(message.into());
    }

    /// Configure a persistent failure (`Some`) or clear it (`None`).
    pub fn set_always_fail(&self, message: Option<String>) {
        *self.always_fail.lock().unwrap_or_else(|e| e.into_inner()) = message;
    }

    /// Total number of [`OutPruner::prune`] calls observed so far.
    pub fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    /// Reset recorded call count and any injected errors.
    pub fn reset(&self) {
        self.calls.store(0, Ordering::SeqCst);
        *self.fail_next.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.always_fail.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

#[async_trait]
impl OutPruner for RecordingOutPruner {
    async fn prune(&self) -> eyre::Result<()> {
        self.calls.fetch_add(1, Ordering::SeqCst);

        if let Some(log) = &self.log {
            log.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push("pruner:prune".to_string());
        }

        if let Some(msg) = self
            .fail_next
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            return Err(eyre::eyre!("{msg}"));
        }

        if let Some(msg) = self
            .always_fail
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return Err(eyre::eyre!("{msg}"));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    static SCRIPT_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[cfg(unix)]
    fn write_executable_script(dir: &tempfile::TempDir, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;

        let path = dir.path().join(name);
        std::fs::write(&path, body).unwrap();
        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms).unwrap();
        path
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn script_out_pruner_passes_argv_and_succeeds() {
        let _guard = SCRIPT_TEST_LOCK.lock().await;
        let dir = tempfile::TempDir::new().unwrap();
        let args_file = dir.path().join("argv.txt");
        let script = write_executable_script(
            &dir,
            "prune.sh",
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"{}\"\n",
                args_file.display()
            ),
        );

        let out_a = dir.path().join("out-a");
        let out_b = dir.path().join("out-b");
        let pruner = ScriptOutPruner::new(&script, 10, vec![out_a.clone(), out_b.clone()]);
        pruner.prune().await.unwrap();

        let recorded = std::fs::read_to_string(&args_file).unwrap();
        let lines: Vec<&str> = recorded.lines().collect();
        assert_eq!(
            lines,
            vec![
                "--keep",
                "10",
                out_a.to_str().unwrap(),
                out_b.to_str().unwrap(),
            ]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn script_out_pruner_returns_err_with_truncated_stderr_on_nonzero_exit() {
        let _guard = SCRIPT_TEST_LOCK.lock().await;
        let dir = tempfile::TempDir::new().unwrap();
        let long_err = "x".repeat(650);
        let script = write_executable_script(
            &dir,
            "fail.sh",
            &format!("#!/bin/sh\nprintf '  %s  \\n' \"{long_err}\" >&2\nexit 3\n"),
        );

        let pruner = ScriptOutPruner::new(&script, 10, vec![]);
        let err = pruner.prune().await.unwrap_err().to_string();

        assert!(err.contains("status 3"), "unexpected err: {err}");
        assert!(err.ends_with("..."), "expected truncation suffix: {err}");
        assert!(
            err.len() < 600,
            "stderr was not truncated: len={}",
            err.len()
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn script_out_pruner_times_out_and_kills_process() {
        let _guard = SCRIPT_TEST_LOCK.lock().await;
        let dir = tempfile::TempDir::new().unwrap();
        let pid_file = dir.path().join("child.pid");
        let script = write_executable_script(
            &dir,
            "slow.sh",
            &format!(
                "#!/bin/sh\nprintf '%s' \"$$\" > \"{}\"\nexec sleep 30\n",
                pid_file.display()
            ),
        );

        let pruner =
            ScriptOutPruner::new(&script, 10, vec![]).with_timeout(Duration::from_millis(200));
        let err = pruner.prune().await.unwrap_err().to_string();
        assert!(err.contains("timed out"), "unexpected err: {err}");

        let pid_str =
            std::fs::read_to_string(&pid_file).expect("script should write pid before timeout");
        let pid = pid_str.trim();
        assert!(!pid.is_empty());

        let mut still_alive = true;
        for _ in 0..20 {
            if !PathBuf::from(format!("/proc/{pid}")).exists() {
                still_alive = false;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!still_alive, "timed out child pid {pid} still alive");
    }

    #[tokio::test]
    async fn script_out_pruner_missing_script_returns_err() {
        let dir = tempfile::TempDir::new().unwrap();
        let pruner = ScriptOutPruner::new(dir.path().join("does-not-exist.sh"), 10, vec![]);
        let err = pruner.prune().await.unwrap_err().to_string();
        assert!(err.contains("failed to spawn"), "unexpected err: {err}");
    }

    #[tokio::test]
    async fn prune_best_effort_swallows_errors_and_returns_bool() {
        let pruner = RecordingOutPruner::new();
        assert!(prune_best_effort(&pruner).await);

        pruner.fail_next("simulated disk error");
        assert!(!prune_best_effort(&pruner).await);
        assert!(prune_best_effort(&pruner).await);
    }

    #[tokio::test]
    async fn recording_out_pruner_logs_and_injects_failures() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let pruner = RecordingOutPruner::with_log(Arc::clone(&log));

        pruner.prune().await.unwrap();
        pruner.fail_next("one-shot failure");
        assert!(pruner.prune().await.is_err());
        pruner.prune().await.unwrap();

        pruner.set_always_fail(Some("persistent failure".into()));
        assert!(pruner.prune().await.is_err());
        pruner.set_always_fail(None);
        pruner.prune().await.unwrap();

        assert_eq!(pruner.call_count(), 5);
        assert_eq!(
            *log.lock().unwrap(),
            vec![
                "pruner:prune",
                "pruner:prune",
                "pruner:prune",
                "pruner:prune",
                "pruner:prune",
            ]
        );

        pruner.reset();
        assert_eq!(pruner.call_count(), 0);
    }

    #[test]
    fn script_out_pruner_from_config_populates_fields() {
        let cfg = PowerConfig::from_lookup(|k| match k {
            "POWER_ROLE" => Some("rover".into()),
            "ENTITY_ID" => Some("rover-kiwi".into()),
            "POWER_PRUNE_SCRIPT" => Some("/opt/scripts/prune.sh".into()),
            "POWER_DORA_OUT_DIR" => Some("/var/lib/dora/out".into()),
            "POWER_PRUNE_KEEP" => Some("7".into()),
            _ => None,
        })
        .unwrap();

        let pruner = ScriptOutPruner::from_config(&cfg);
        assert_eq!(pruner.script, PathBuf::from("/opt/scripts/prune.sh"));
        assert_eq!(pruner.keep, 7);
        assert_eq!(pruner.out_dirs, vec![PathBuf::from("/var/lib/dora/out")]);
        assert_eq!(pruner.timeout, DEFAULT_PRUNE_TIMEOUT);
    }
}
