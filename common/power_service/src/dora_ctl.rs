use std::ffi::OsString;
use std::fmt;
use std::path::Path;
use std::time::Duration;

use async_trait::async_trait;
use eyre::Result;
use serde::{Deserialize, Deserializer, Serialize};

mod cli;
pub mod mock;

pub use cli::{
    DoraCliCtl, DEFAULT_CLEAN_TIMEOUT, DEFAULT_LIST_TIMEOUT, DEFAULT_PARAM_RETRY_BACKOFF,
    DEFAULT_PARAM_RETRY_TOTAL, DEFAULT_PARAM_SET_TIMEOUT, DEFAULT_START_TIMEOUT,
    DEFAULT_STOP_EXTRA_TIMEOUT, DEFAULT_UP_TIMEOUT,
};

/// Single row emitted by `dora list --format json` (NDJSON).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataflowEntry {
    pub uuid: String,
    #[serde(default, deserialize_with = "deserialize_null_as_empty")]
    pub name: String,
    pub status: String,
}

impl DataflowEntry {
    /// Returns `true` when `status` matches Dora CLI's PascalCase `"Running"`.
    pub fn is_running(&self) -> bool {
        self.status == "Running"
    }
}

fn deserialize_null_as_empty<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_default())
}

/// Typed errors returned inside [`eyre::Report`] by [`DoraCtl`] implementations.
///
/// Downstream callers (such as `PowerFsm`) inspect `err.downcast_ref::<DoraCtlError>()`
/// to distinguish `PowerReasonCode::Timeout` from `PowerReasonCode::DoraCliError`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DoraCtlError {
    Timeout(String),
    Cli(String),
}

impl fmt::Display for DoraCtlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout(msg) => write!(f, "dora command timed out: {msg}"),
            Self::Cli(msg) => write!(f, "dora command failed: {msg}"),
        }
    }
}

impl std::error::Error for DoraCtlError {}

/// Abstraction over Dora CLI lifecycle and parameter operations.
#[async_trait]
pub trait DoraCtl: Send + Sync {
    async fn up(&self) -> Result<()>;
    async fn start(&self, yaml: &Path, name: &str, extra_env: &[(&str, &str)]) -> Result<()>;
    async fn stop(&self, name: &str, grace: Duration) -> Result<()>;
    async fn list(&self) -> Result<Vec<DataflowEntry>>;
    async fn param_set(
        &self,
        dataflow: &str,
        node: &str,
        key: &str,
        json_value: &str,
    ) -> Result<()>;
    async fn clean(&self) -> Result<()>;
}

fn is_valid_env_key(key: &str) -> bool {
    let mut bytes = key.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn validate_dora_arg(label: &str, value: &str) -> Result<()> {
    if value.trim().is_empty() || value.starts_with('-') || value.contains('\0') {
        return Err(eyre::Report::new(DoraCtlError::Cli(format!(
            "invalid dora {label}: {value:?}"
        ))));
    }
    Ok(())
}

/// Validate a `--env KEY=VALUE` pair against Dora CLI `env_overrides` constraints (F2).
///
/// Rejects keys outside `[A-Za-z_][A-Za-z0-9_]*`, values containing `$` or NUL, and
/// numeric-looking values (`i64` / `f64`) that pre-fix `dora` peers coerce.
/// Note: `dora-cli` 1.2.0 `env_overrides::legacy_coercion` leaves `"true"`, `"false"`,
/// and `"null"` unchanged on the wire, so those string values remain accepted.
pub fn validate_env_pair(key: &str, value: &str) -> Result<()> {
    if !is_valid_env_key(key) {
        return Err(eyre::Report::new(DoraCtlError::Cli(format!(
            "invalid --env key: {key:?}"
        ))));
    }
    if value.contains('$') || value.contains('\0') {
        return Err(eyre::Report::new(DoraCtlError::Cli(format!(
            "invalid --env value for {key}: contains forbidden character"
        ))));
    }
    let trimmed = value.trim();
    if !trimmed.is_empty() && (trimmed.parse::<i64>().is_ok() || trimmed.parse::<f64>().is_ok()) {
        return Err(eyre::Report::new(DoraCtlError::Cli(format!(
            "invalid --env value for {key}: numeric-looking values are rejected for dora start --env"
        ))));
    }
    Ok(())
}

/// Build direct `dora start` argument array with repeated `--env KEY=VALUE` flags.
pub fn build_start_args(
    yaml: &Path,
    name: &str,
    extra_env: &[(&str, &str)],
) -> Result<Vec<OsString>> {
    validate_dora_arg("yaml path", &yaml.to_string_lossy())?;
    validate_dora_arg("dataflow name", name)?;
    let mut args = vec![
        OsString::from("start"),
        yaml.as_os_str().to_os_string(),
        OsString::from("--name"),
        OsString::from(name),
        OsString::from("--detach"),
    ];
    for (key, value) in extra_env {
        validate_env_pair(key, value)?;
        args.push(OsString::from("--env"));
        args.push(OsString::from(format!("{key}={value}")));
    }
    Ok(args)
}

/// Build direct `dora stop` argument array.
pub fn build_stop_args(name: &str, grace: Duration) -> Result<Vec<OsString>> {
    validate_dora_arg("dataflow name", name)?;
    Ok(vec![
        OsString::from("stop"),
        OsString::from("--name"),
        OsString::from(name),
        OsString::from("--grace-duration"),
        OsString::from(format!("{}s", grace.as_secs())),
    ])
}

/// Build direct `dora param set` argument array.
pub fn build_param_set_args(
    dataflow: &str,
    node: &str,
    key: &str,
    json_value: &str,
) -> Result<Vec<OsString>> {
    validate_dora_arg("dataflow name", dataflow)?;
    validate_dora_arg("node", node)?;
    validate_dora_arg("key", key)?;
    Ok(vec![
        OsString::from("param"),
        OsString::from("set"),
        OsString::from(node),
        OsString::from(key),
        OsString::from(json_value),
        OsString::from("-d"),
        OsString::from(dataflow),
    ])
}

/// Parse NDJSON lines emitted by `dora list --format json` (skipping blank lines).
pub fn parse_list_ndjson(stdout: &str) -> Result<Vec<DataflowEntry>> {
    let mut entries = Vec::new();
    for (idx, raw_line) in stdout.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let entry: DataflowEntry = serde_json::from_str(line).map_err(|err| {
            DoraCtlError::Cli(format!(
                "invalid NDJSON from `dora list --format json` on line {}: {err}",
                idx + 1
            ))
        })?;
        entries.push(entry);
    }
    Ok(entries)
}

/// Returns `true` when `dora param set` stderr indicates a transient unconnected node (F7).
pub fn is_not_connected(stderr: &str) -> bool {
    stderr.to_ascii_lowercase().contains("not connected")
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    use robo_rover_lib::PowerBootMode;

    use super::*;
    use cli::{
        CommandOutput, CommandRunner, CommandSpec, DEFAULT_CLEAN_TIMEOUT, DEFAULT_LIST_TIMEOUT,
        DEFAULT_PARAM_SET_TIMEOUT, DEFAULT_START_TIMEOUT, DEFAULT_STOP_EXTRA_TIMEOUT,
        DEFAULT_UP_TIMEOUT,
    };
    use mock::{MockCall, MockDoraCtl, MockFailureKind, MockOp};

    #[derive(Default)]
    struct FakeRunner {
        specs: Mutex<Vec<CommandSpec>>,
        responses: Mutex<VecDeque<Result<CommandOutput>>>,
    }

    impl FakeRunner {
        fn push_ok(&self, stdout: &str) {
            self.responses.lock().unwrap().push_back(Ok(CommandOutput {
                success: true,
                exit_code: Some(0),
                stdout: stdout.to_string(),
                stderr: String::new(),
            }));
        }

        fn push_err_exit(&self, code: i32, stderr: &str) {
            self.responses.lock().unwrap().push_back(Ok(CommandOutput {
                success: false,
                exit_code: Some(code),
                stdout: String::new(),
                stderr: stderr.to_string(),
            }));
        }

        fn push_timeout(&self, msg: &str) {
            self.responses
                .lock()
                .unwrap()
                .push_back(Err(eyre::Report::new(DoraCtlError::Timeout(
                    msg.to_string(),
                ))));
        }

        fn specs(&self) -> Vec<CommandSpec> {
            self.specs.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl CommandRunner for FakeRunner {
        async fn run(&self, spec: CommandSpec) -> Result<CommandOutput> {
            self.specs.lock().unwrap().push(spec);
            self.responses
                .lock()
                .unwrap()
                .pop_front()
                .expect("fake runner missing queued response")
        }
    }

    fn ctl_with_fake_runner(runner: Arc<FakeRunner>, coordinator_port: Option<u16>) -> DoraCliCtl {
        DoraCliCtl {
            dora_bin: PathBuf::from("dora"),
            coordinator_port,
            up_timeout: DEFAULT_UP_TIMEOUT,
            start_timeout: DEFAULT_START_TIMEOUT,
            stop_extra_timeout: DEFAULT_STOP_EXTRA_TIMEOUT,
            list_timeout: DEFAULT_LIST_TIMEOUT,
            param_set_timeout: DEFAULT_PARAM_SET_TIMEOUT,
            clean_timeout: DEFAULT_CLEAN_TIMEOUT,
            param_retry_backoff: Duration::from_millis(5),
            param_retry_total: Duration::from_millis(200),
            runner,
        }
    }

    #[test]
    fn parse_list_ndjson_handles_pascal_case_statuses_and_blank_lines() {
        let fixture = "\n\
            {\"uuid\":\"11111111-1111-1111-1111-111111111111\",\"name\":\"orchestra\",\"status\":\"Running\",\"nodes\":5}\n\
            \n\
            {\"uuid\":\"22222222-2222-2222-2222-222222222222\",\"name\":\"rover-kiwi\",\"status\":\"Finished\"}\n\
            {\"uuid\":\"33333333-3333-3333-3333-333333333333\",\"name\":\"rover-old\",\"status\":\"Failed\"}\n";

        let entries = parse_list_ndjson(fixture).expect("fixture NDJSON parses");
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].name, "orchestra");
        assert!(entries[0].is_running());
        assert_eq!(entries[1].status, "Finished");
        assert!(!entries[1].is_running());
        assert_eq!(entries[2].status, "Failed");
        assert!(!entries[2].is_running());

        let bad = parse_list_ndjson("{not-json}\n").expect_err("invalid JSON fails");
        assert!(matches!(
            bad.downcast_ref::<DoraCtlError>(),
            Some(DoraCtlError::Cli(_))
        ));
    }

    #[test]
    fn build_start_args_validates_env_pairs_and_rejects_dollar_or_numeric() {
        for mode in [
            PowerBootMode::Awake,
            PowerBootMode::CycleClip,
            PowerBootMode::Standby,
        ] {
            let args = build_start_args(
                Path::new("rover-kiwi/rover-kiwi-dataflow.yml"),
                "rover-kiwi",
                &[("POWER_BOOT_MODE", mode.as_env_str())],
            )
            .expect("boot mode env string accepted");
            assert_eq!(
                args,
                vec![
                    OsString::from("start"),
                    OsString::from("rover-kiwi/rover-kiwi-dataflow.yml"),
                    OsString::from("--name"),
                    OsString::from("rover-kiwi"),
                    OsString::from("--detach"),
                    OsString::from("--env"),
                    OsString::from(format!("POWER_BOOT_MODE={}", mode.as_env_str())),
                ]
            );
        }

        for (bad_k, bad_v) in [
            ("", "awake"),
            ("  ", "awake"),
            (" FOO", "awake"),
            ("FOO ", "awake"),
            ("FOO BAR", "awake"),
            ("1ABC", "awake"),
            ("-FOO", "awake"),
            ("BAD=KEY", "awake"),
            ("FOO\0", "awake"),
            ("POWER_BOOT_MODE", "$VAR"),
            ("POWER_BOOT_MODE", "foo$bar"),
            ("POWER_BOOT_MODE", "foo\0bar"),
            ("POWER_BOOT_MODE", "123"),
            ("POWER_BOOT_MODE", "-42"),
            ("POWER_BOOT_MODE", "3.14"),
        ] {
            let err = build_start_args(Path::new("df.yml"), "rover-kiwi", &[(bad_k, bad_v)])
                .expect_err("invalid env pair rejected");
            assert!(
                matches!(
                    err.downcast_ref::<DoraCtlError>(),
                    Some(DoraCtlError::Cli(_))
                ),
                "expected Cli error for ({bad_k:?}, {bad_v:?})"
            );
        }

        for (ok_k, ok_v) in [
            ("_FOO_1", "awake"),
            ("POWER_BOOT_MODE", "true"),
            ("POWER_BOOT_MODE", "false"),
            ("POWER_BOOT_MODE", "null"),
        ] {
            build_start_args(Path::new("df.yml"), "rover-kiwi", &[(ok_k, ok_v)])
                .unwrap_or_else(|e| panic!("expected ({ok_k:?}, {ok_v:?}) accepted: {e}"));
        }
    }

    #[test]
    fn cli_arg_builders_reject_empty_whitespace_and_leading_dash() {
        for bad in ["", "   ", "-", "-x", "--help", "bad\0arg"] {
            assert!(
                matches!(
                    build_start_args(Path::new(bad), "rover-kiwi", &[])
                        .unwrap_err()
                        .downcast_ref::<DoraCtlError>(),
                    Some(DoraCtlError::Cli(_))
                ),
                "expected Cli error for start yaml={bad:?}"
            );
            assert!(
                matches!(
                    build_start_args(Path::new("df.yml"), bad, &[])
                        .unwrap_err()
                        .downcast_ref::<DoraCtlError>(),
                    Some(DoraCtlError::Cli(_))
                ),
                "expected Cli error for start name={bad:?}"
            );
            assert!(
                matches!(
                    build_stop_args(bad, Duration::from_secs(5))
                        .unwrap_err()
                        .downcast_ref::<DoraCtlError>(),
                    Some(DoraCtlError::Cli(_))
                ),
                "expected Cli error for stop name={bad:?}"
            );
            assert!(
                matches!(
                    build_param_set_args(bad, "gst-camera", "power_mode", "\"light\"")
                        .unwrap_err()
                        .downcast_ref::<DoraCtlError>(),
                    Some(DoraCtlError::Cli(_))
                ),
                "expected Cli error for param_set dataflow={bad:?}"
            );
            assert!(
                matches!(
                    build_param_set_args("rover-kiwi", bad, "power_mode", "\"light\"")
                        .unwrap_err()
                        .downcast_ref::<DoraCtlError>(),
                    Some(DoraCtlError::Cli(_))
                ),
                "expected Cli error for param_set node={bad:?}"
            );
            assert!(
                matches!(
                    build_param_set_args("rover-kiwi", "gst-camera", bad, "\"light\"")
                        .unwrap_err()
                        .downcast_ref::<DoraCtlError>(),
                    Some(DoraCtlError::Cli(_))
                ),
                "expected Cli error for param_set key={bad:?}"
            );
        }
    }

    #[tokio::test]
    async fn up_sets_multicast_off_and_start_uses_env_flag_not_process_env() {
        let runner = Arc::new(FakeRunner::default());
        runner.push_ok("");
        runner.push_ok("");
        let ctl = ctl_with_fake_runner(runner.clone(), Some(6014));

        ctl.up().await.unwrap();
        ctl.start(
            Path::new("rover.yml"),
            "rover-kiwi",
            &[("POWER_BOOT_MODE", "cycle_clip")],
        )
        .await
        .unwrap();

        let specs = runner.specs();
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].args, vec![OsString::from("up")]);
        assert!(specs[0]
            .env
            .contains(&("DORA_ZENOH_MULTICAST".into(), "off".into())));
        assert!(specs[0]
            .env
            .contains(&("DORA_COORDINATOR_PORT".into(), "6014".into())));

        assert!(specs[1]
            .args
            .contains(&OsString::from("POWER_BOOT_MODE=cycle_clip")));
        assert!(!specs[1].env.iter().any(|(k, _)| k == "POWER_BOOT_MODE"));
        assert!(specs[1]
            .env
            .contains(&("DORA_COORDINATOR_PORT".into(), "6014".into())));
    }

    #[tokio::test]
    async fn param_set_retries_not_connected_and_succeeds() {
        let runner = Arc::new(FakeRunner::default());
        runner.push_err_exit(1, "Error: node gst-camera not connected");
        runner.push_err_exit(1, "node gst-camera Not Connected yet");
        runner.push_ok("");

        let ctl = ctl_with_fake_runner(runner.clone(), None);
        ctl.param_set("rover-kiwi", "gst-camera", "power_mode", "\"light\"")
            .await
            .expect("third attempt succeeds");

        let specs = runner.specs();
        assert_eq!(specs.len(), 3);
        assert_eq!(
            specs[0].args,
            vec![
                OsString::from("param"),
                OsString::from("set"),
                OsString::from("gst-camera"),
                OsString::from("power_mode"),
                OsString::from("\"light\""),
                OsString::from("-d"),
                OsString::from("rover-kiwi"),
            ]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn param_set_fails_fast_on_non_transient_error_and_exhaustion() {
        let runner = Arc::new(FakeRunner::default());
        runner.push_err_exit(1, "unknown node foo");
        let ctl = ctl_with_fake_runner(runner.clone(), None);
        let err = ctl
            .param_set("rover-kiwi", "foo", "power_mode", "\"light\"")
            .await
            .unwrap_err();
        assert!(matches!(
            err.downcast_ref::<DoraCtlError>(),
            Some(DoraCtlError::Cli(_))
        ));
        assert_eq!(runner.specs().len(), 1);

        let runner2 = Arc::new(FakeRunner::default());
        for _ in 0..100 {
            runner2.push_err_exit(1, "node not connected");
        }
        let ctl2 = ctl_with_fake_runner(runner2.clone(), None)
            .with_param_retry(Duration::from_millis(5), Duration::from_millis(25));
        let err2 = ctl2
            .param_set("rover-kiwi", "gst-camera", "power_mode", "\"light\"")
            .await
            .unwrap_err();
        assert!(matches!(
            err2.downcast_ref::<DoraCtlError>(),
            Some(DoraCtlError::Cli(_))
        ));
        assert!(runner2.specs().len() >= 2);
    }

    #[tokio::test]
    async fn stop_non_zero_checks_list_and_accepts_when_not_running() {
        let runner = Arc::new(FakeRunner::default());
        runner.push_err_exit(1, "node exited via SIGTERM");
        runner.push_ok(
            "{\"uuid\":\"1\",\"name\":\"rover-kiwi\",\"status\":\"Finished\"}\n\
             {\"uuid\":\"2\",\"name\":\"orchestra\",\"status\":\"Running\"}\n",
        );

        let ctl = ctl_with_fake_runner(runner.clone(), None);
        ctl.stop("rover-kiwi", Duration::from_secs(20))
            .await
            .expect("stop treated as Ok when list shows Finished");

        let specs = runner.specs();
        assert_eq!(specs.len(), 2);
        assert_eq!(
            specs[0].args,
            vec![
                OsString::from("stop"),
                OsString::from("--name"),
                OsString::from("rover-kiwi"),
                OsString::from("--grace-duration"),
                OsString::from("20s"),
            ]
        );
        assert_eq!(
            specs[1].args,
            vec![
                OsString::from("list"),
                OsString::from("--format"),
                OsString::from("json"),
            ]
        );

        let runner_still_running = Arc::new(FakeRunner::default());
        runner_still_running.push_err_exit(1, "stop failed");
        runner_still_running
            .push_ok("{\"uuid\":\"1\",\"name\":\"rover-kiwi\",\"status\":\"Running\"}\n");
        let ctl2 = ctl_with_fake_runner(runner_still_running, None);
        let err = ctl2
            .stop("rover-kiwi", Duration::from_secs(20))
            .await
            .unwrap_err();
        assert!(matches!(
            err.downcast_ref::<DoraCtlError>(),
            Some(DoraCtlError::Cli(_))
        ));

        let runner_list_fails = Arc::new(FakeRunner::default());
        runner_list_fails.push_err_exit(1, "stop failed");
        runner_list_fails.push_err_exit(1, "coordinator down");
        let ctl3 = ctl_with_fake_runner(runner_list_fails, None);
        let err3 = ctl3
            .stop("rover-kiwi", Duration::from_secs(20))
            .await
            .unwrap_err();
        assert!(matches!(
            err3.downcast_ref::<DoraCtlError>(),
            Some(DoraCtlError::Cli(_))
        ));
    }

    #[tokio::test]
    async fn stop_preserves_timeout_when_fallback_list_times_out() {
        let runner = Arc::new(FakeRunner::default());
        runner.push_err_exit(1, "stop failed");
        runner.push_timeout("list timed out");
        let ctl = ctl_with_fake_runner(runner, None);
        let err = ctl
            .stop("rover-kiwi", Duration::from_secs(20))
            .await
            .unwrap_err();
        assert!(matches!(
            err.downcast_ref::<DoraCtlError>(),
            Some(DoraCtlError::Timeout(msg)) if msg.contains("list timed out")
        ));
    }

    #[tokio::test]
    async fn timeout_maps_to_dora_ctl_error_timeout() {
        let runner = Arc::new(FakeRunner::default());
        runner.push_timeout("timed out");
        let ctl = ctl_with_fake_runner(runner, None);
        let err = ctl.up().await.unwrap_err();
        assert!(matches!(
            err.downcast_ref::<DoraCtlError>(),
            Some(DoraCtlError::Timeout(_))
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tokio_command_runner_enforces_timeout_on_real_subprocess() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("child.pid");
        let script = dir.path().join("fake-dora.sh");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\nprintf '%s' \"$$\" > \"{}\"\nexec sleep 30\n",
                pid_file.display()
            ),
        )
        .unwrap();
        let mut perms = std::fs::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script, perms).unwrap();

        let mut ctl = DoraCliCtl::new(&script, None);
        ctl.up_timeout = Duration::from_millis(200);
        let err = ctl.up().await.unwrap_err();
        assert!(matches!(
            err.downcast_ref::<DoraCtlError>(),
            Some(DoraCtlError::Timeout(_))
        ));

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
    async fn mock_dora_ctl_records_calls_logs_failures_and_running_list() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mock = MockDoraCtl::new().with_log(log.clone());

        mock.up().await.unwrap();
        mock.start(
            Path::new("rover-kiwi/rover-kiwi-dataflow.yml"),
            "rover-kiwi",
            &[("POWER_BOOT_MODE", "awake")],
        )
        .await
        .unwrap();

        let running = mock.list().await.unwrap();
        assert_eq!(running.len(), 1);
        assert_eq!(running[0].name, "rover-kiwi");
        assert!(running[0].is_running());

        mock.param_set(
            "orchestra",
            "central-speech-recognizer",
            "power_mode",
            "\"standby\"",
        )
        .await
        .unwrap();
        mock.stop("rover-kiwi", Duration::from_secs(20))
            .await
            .unwrap();
        assert!(mock.list().await.unwrap().is_empty());
        mock.clean().await.unwrap();

        mock.fail_next(
            MockOp::Start,
            MockFailureKind::Timeout("start timeout".into()),
        );
        let err = mock
            .start(Path::new("rover.yml"), "rover-kiwi", &[])
            .await
            .unwrap_err();
        assert!(matches!(
            err.downcast_ref::<DoraCtlError>(),
            Some(DoraCtlError::Timeout(_))
        ));
        assert!(mock.entries().is_empty());

        mock.fail_sticky(MockOp::Clean, MockFailureKind::Cli("sticky".into()));
        assert!(mock.clean().await.is_err());
        mock.clear_sticky_failure(MockOp::Clean);
        mock.clean().await.unwrap();

        mock.set_running(&["orchestra"]);
        assert_eq!(mock.entries()[0].name, "orchestra");

        let calls = mock.calls();
        assert_eq!(calls[0].op(), MockOp::Up);
        assert!(matches!(
            &calls[1],
            MockCall::Start { name, extra_env, .. }
            if name == "rover-kiwi" && extra_env == &[("POWER_BOOT_MODE".into(), "awake".into())]
        ));

        let logged = log.lock().unwrap().clone();
        assert_eq!(
            logged[..8],
            [
                "ctl:up",
                "ctl:start rover-kiwi env=POWER_BOOT_MODE=awake",
                "ctl:list",
                "ctl:param_set orchestra central-speech-recognizer power_mode \"standby\"",
                "ctl:stop rover-kiwi",
                "ctl:list",
                "ctl:clean",
                "ctl:start rover-kiwi",
            ]
        );
    }
}
