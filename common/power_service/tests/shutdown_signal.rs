mod common;

use std::fs::{self, File};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use common::{get_health, http_client, pick_ephemeral_port, run_bounded};
use power_service::persistence::{PersistedPowerState, PowerStateStore};
use robo_rover_lib::types::{
    PowerMode, PowerReason, PowerRole, PowerStateSnapshot, POWER_PROTOCOL_VERSION,
};
use tempfile::TempDir;
use tokio::process::Command as TokioCommand;

const SHUTDOWN_TEST_TIMEOUT: Duration = Duration::from_secs(20);
const READY_TIMEOUT: Duration = Duration::from_secs(10);
const SIGNAL_EXIT_TIMEOUT: Duration = Duration::from_secs(8);

fn now_ms() -> u64 {
    u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_millis(),
    )
    .unwrap_or(u64::MAX)
}

fn seed_standby_state(state_path: &Path, role: PowerRole) -> PowerStateSnapshot {
    let now = now_ms();
    let snapshot = PowerStateSnapshot {
        protocol_version: POWER_PROTOCOL_VERSION,
        entity_id: "rover-kiwi".to_string(),
        role,
        mode: PowerMode::Standby,
        reason: PowerReason::Manual,
        cycle_interval_s: 3_600,
        next_cycle_at_ms: Some(now + 3_600_000),
        active_cycle_id: None,
        last_error: None,
        updated_at_ms: now,
        boot_id: None,
    };
    let mut persisted = PersistedPowerState::new();
    persisted.set(snapshot.clone());
    PowerStateStore::new(state_path)
        .save(&persisted)
        .expect("seed power-state.json");
    snapshot
}

fn write_fake_dora(dir: &Path, dataflow_name: &str) -> (PathBuf, PathBuf) {
    let script_path = dir.join("fake-dora.sh");
    let log_path = dir.join("dora-calls.log");
    let running_marker = dir.join("running");
    let script = format!(
        r#"#!/bin/sh
set -eu
echo "$*" >> "{log}"
case "${{1:-}}" in
  list)
    if [ -f "{running}" ]; then
      printf '{{"uuid":"11111111-1111-1111-1111-111111111111","name":"{df}","status":"Running"}}\n'
    fi
    ;;
  start)
    : > "{running}"
    ;;
  stop)
    rm -f "{running}"
    ;;
esac
exit 0
"#,
        log = log_path.display(),
        running = running_marker.display(),
        df = dataflow_name,
    );
    fs::write(&script_path, script).expect("write fake-dora.sh");
    fs::set_permissions(&script_path, fs::Permissions::from_mode(0o755))
        .expect("chmod fake-dora.sh");
    (script_path, log_path)
}

async fn wait_for_health_200(
    child: &mut tokio::process::Child,
    http_port: u16,
    stderr_path: &Path,
) {
    let client = http_client();
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], http_port));
    let deadline = Instant::now() + READY_TIMEOUT;
    loop {
        if let Some(status) = child.try_wait().expect("poll child") {
            let stderr = fs::read_to_string(stderr_path).unwrap_or_default();
            panic!("power_service exited prematurely with {status}: {stderr}");
        }
        if let Ok(resp) = client.get(format!("http://{addr}/health")).send().await {
            if resp.status().as_u16() == 200 {
                let (_, health) = get_health(&client, addr).await;
                assert!(health.ok);
                return;
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for power_service /health on port {http_port}: {}",
            fs::read_to_string(stderr_path).unwrap_or_default()
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

fn send_unix_signal(pid: u32, signal: &str) {
    let status = StdCommand::new("kill")
        .args([signal, &pid.to_string()])
        .status()
        .expect("invoke kill");
    assert!(status.success(), "kill {signal} {pid} failed: {status}");
}

async fn run_signal_shutdown_test(role: PowerRole, signal: &str, stop_on_exit: bool) {
    let dir = TempDir::new().expect("create tempdir");
    let state_path = dir.path().join("power-state.json");
    let seeded = seed_standby_state(&state_path, role);

    let (role_str, dataflow_name) = match role {
        PowerRole::Orchestra => ("orchestra", "orchestra"),
        PowerRole::Rover => ("rover", "rover-kiwi"),
    };
    let (fake_dora, dora_log) = write_fake_dora(dir.path(), dataflow_name);
    let http_port = pick_ephemeral_port();
    let zenoh_port = pick_ephemeral_port();
    let stdout_path = dir.path().join("stdout.log");
    let stderr_path = dir.path().join("stderr.log");

    let mut cmd = TokioCommand::new(env!("CARGO_BIN_EXE_power_service"));
    cmd.kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::from(File::create(&stdout_path).unwrap()))
        .stderr(Stdio::from(File::create(&stderr_path).unwrap()))
        .env("POWER_ROLE", role_str)
        .env("ENTITY_ID", "rover-kiwi")
        .env("POWER_MANAGED_ROVERS", "rover-kiwi")
        .env("POWER_DATAFLOW_NAME", dataflow_name)
        .env("POWER_DATAFLOW_YAML", dir.path().join("dataflow.yml"))
        .env("POWER_STATE_FILE", &state_path)
        .env("POWER_HTTP_PORT", http_port.to_string())
        .env("POWER_MANAGE_DAEMON", "false")
        .env("POWER_PRUNE_SCRIPT", "/bin/true")
        .env("POWER_DORA_OUT_DIR", dir.path().join("out"))
        .env(
            "POWER_STOP_ON_EXIT",
            if stop_on_exit { "true" } else { "false" },
        )
        .env("DORA_BIN", &fake_dora);

    match role {
        PowerRole::Orchestra => {
            cmd.env("POWER_ZENOH_LISTEN", format!("tcp/127.0.0.1:{zenoh_port}"));
        }
        PowerRole::Rover => {
            cmd.env("POWER_ZENOH_CONNECT", format!("tcp/127.0.0.1:{zenoh_port}"));
        }
    }

    let mut child = cmd.spawn().expect("spawn power_service binary");
    wait_for_health_200(&mut child, http_port, &stderr_path).await;

    let pid = child.id().expect("child pid");
    let started_wait = Instant::now();
    send_unix_signal(pid, signal);

    let exit_status = tokio::time::timeout(SIGNAL_EXIT_TIMEOUT, child.wait())
        .await
        .unwrap_or_else(|_| {
            panic!(
                "power_service did not exit within {SIGNAL_EXIT_TIMEOUT:?} after {signal}: {}",
                fs::read_to_string(&stderr_path).unwrap_or_default()
            )
        })
        .expect("wait on child");
    assert!(
        exit_status.success(),
        "expected clean exit after {signal}, got {exit_status:?} (elapsed={:?}): {}",
        started_wait.elapsed(),
        fs::read_to_string(&stderr_path).unwrap_or_default()
    );

    let reloaded = PowerStateStore::new(&state_path).load();
    let persisted = reloaded
        .get("rover-kiwi")
        .expect("power-state.json must preserve rover-kiwi entry");
    assert_eq!(persisted.mode, PowerMode::Standby);
    assert_eq!(persisted.cycle_interval_s, seeded.cycle_interval_s);
    assert_eq!(persisted.next_cycle_at_ms, seeded.next_cycle_at_ms);

    let log = fs::read_to_string(&dora_log).expect("dora-calls.log should exist");
    if stop_on_exit {
        assert!(
            log.contains("stop --name orchestra"),
            "expected graceful shutdown to invoke dora stop, log={log:?}"
        );
    } else {
        assert!(
            !log.lines().any(|line| line.starts_with("stop ")),
            "expected graceful shutdown with stop_on_exit=false not to invoke dora stop, log={log:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn orchestra_sigterm_shuts_down_boundedly_and_preserves_standby_state() {
    run_bounded("orchestra_sigterm", SHUTDOWN_TEST_TIMEOUT, async {
        run_signal_shutdown_test(PowerRole::Orchestra, "-TERM", true).await;
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rover_sigint_shuts_down_boundedly_and_preserves_standby_state() {
    run_bounded("rover_sigint", SHUTDOWN_TEST_TIMEOUT, async {
        run_signal_shutdown_test(PowerRole::Rover, "-INT", false).await;
    })
    .await;
}
