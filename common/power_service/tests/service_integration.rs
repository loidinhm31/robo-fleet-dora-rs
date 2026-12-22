mod common;

use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use common::{
    get_health, get_states, http_client, orchestra_config, pick_ephemeral_port, post_cmd,
    post_cycle_done, rover_config, run_bounded, start_pair, wait_zenoh_ready, GateNextStartDoraCtl,
    SseReader,
};
use power_service::dora_ctl::mock::{MockCall, MockDoraCtl, MockFailureKind, MockOp};
use power_service::orchestra_runner::{OrchestraRunnerOptions, OrchestraService};
use power_service::persistence::{PersistedPowerState, PowerStateStore};
use power_service::pruner::RecordingOutPruner;
use power_service::rover_runner::{RoverRunnerOptions, RoverService};
use power_service::state_machine::{
    Clock, SystemClock, ORCHESTRA_STT_NODE_ID, POWER_MODE_ACTIVE_JSON, POWER_MODE_LIGHT_JSON,
    POWER_MODE_STANDBY_JSON, ROVER_HEAVY_NODE_IDS,
};
use robo_rover_lib::types::{
    PowerAction, PowerCommandReply, PowerCommandRequest, PowerMode, PowerReason, PowerReasonCode,
    PowerRole, PowerStateSnapshot, POWER_PROTOCOL_VERSION,
};
use tempfile::TempDir;
use uuid::Uuid;

const SCENARIO_TIMEOUT: Duration = Duration::from_secs(30);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scenario_1_health_ok_in_active_and_standby_and_loopback_bound() {
    run_bounded("scenario_1", SCENARIO_TIMEOUT, async {
        let orch_dir = TempDir::new().unwrap();
        let rover_dir = TempDir::new().unwrap();
        let zenoh_port = pick_ephemeral_port();
        let orch_ctl = Arc::new(MockDoraCtl::new());
        let rover_ctl = Arc::new(MockDoraCtl::new());

        let (orch, rover) = start_pair(
            &orch_dir,
            &rover_dir,
            zenoh_port,
            1800,
            orch_ctl.clone(),
            rover_ctl.clone(),
        )
        .await;

        assert_eq!(orch.http_addr().ip(), IpAddr::from([127, 0, 0, 1]));
        assert_eq!(rover.http_addr().ip(), IpAddr::from([127, 0, 0, 1]));

        let client = http_client();
        wait_zenoh_ready(&client, orch.http_addr()).await;

        let (code, h_orch) = get_health(&client, orch.http_addr()).await;
        assert_eq!(code, 200);
        assert!(h_orch.ok);
        assert_eq!(h_orch.role, PowerRole::Orchestra);
        assert!(h_orch.dataflow_running);

        let (code, h_rover) = get_health(&client, rover.http_addr()).await;
        assert_eq!(code, 200);
        assert!(h_rover.ok);
        assert_eq!(h_rover.role, PowerRole::Rover);
        assert_eq!(h_rover.mode, PowerMode::Active);
        assert!(h_rover.dataflow_running);

        let (status, reply) = post_cmd(
            &client,
            orch.http_addr(),
            PowerAction::SetStandby {
                cycle_interval_s: None,
            },
        )
        .await;
        assert_eq!(status, 200, "SetStandby HTTP status: {reply:?}");
        assert!(reply.accepted, "SetStandby rejected: {reply:?}");

        let (code, h_orch_sb) = get_health(&client, orch.http_addr()).await;
        assert_eq!(code, 200, "orch health in Standby: {h_orch_sb:?}");
        assert!(h_orch_sb.ok, "orch health not ok: {h_orch_sb:?}");
        assert_eq!(
            h_orch_sb.mode,
            PowerMode::Standby,
            "orch health mode mismatch: {h_orch_sb:?}"
        );
        assert!(h_orch_sb.dataflow_running);

        let (code, h_rover_sb) = get_health(&client, rover.http_addr()).await;
        assert_eq!(code, 200, "rover health in Standby: {h_rover_sb:?}");
        assert!(h_rover_sb.ok, "rover health not ok: {h_rover_sb:?}");
        assert_eq!(
            h_rover_sb.mode,
            PowerMode::Standby,
            "rover health mode mismatch: {h_rover_sb:?}"
        );
        assert!(!h_rover_sb.dataflow_running);

        // Verify 5 s cache avoids storming dora.list() on repeated /health calls.
        orch_ctl.clear_calls();
        for _ in 0..5 {
            let (code, _) = get_health(&client, orch.http_addr()).await;
            assert_eq!(code, 200);
        }
        assert_eq!(orch_ctl.calls().len(), 0);

        // Verify /health returns 503 when dataflow status mismatches or dora.list() fails.
        orch_ctl.set_entries(vec![]);
        let orch_short = OrchestraService::start(
            orchestra_config(&TempDir::new().unwrap(), pick_ephemeral_port()),
            orch_ctl.clone(),
            Arc::new(RecordingOutPruner::new()),
            Arc::new(SystemClock),
            OrchestraRunnerOptions {
                health_cache_ttl: Duration::from_millis(50),
                ..OrchestraRunnerOptions::default()
            },
        )
        .await
        .unwrap();
        orch_ctl.set_entries(vec![]);
        tokio::time::sleep(Duration::from_millis(70)).await;
        let (code_503, h_err) = get_health(&client, orch_short.http_addr()).await;
        assert_eq!(code_503, 503);
        assert!(!h_err.ok);
        assert!(!h_err.dataflow_running);

        orch_short.shutdown().await.unwrap();
        orch.shutdown().await.unwrap();
        rover.shutdown().await.unwrap();
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scenario_2_light_sleep_wake_standby_calls_and_sse_updates() {
    run_bounded("scenario_2", SCENARIO_TIMEOUT, async {
    let orch_dir = TempDir::new().unwrap();
    let rover_dir = TempDir::new().unwrap();
    let zenoh_port = pick_ephemeral_port();
    let orch_ctl = Arc::new(MockDoraCtl::new());
    let rover_ctl = Arc::new(MockDoraCtl::new());

    let (orch, rover) = start_pair(
        &orch_dir,
        &rover_dir,
        zenoh_port,
        1800,
        orch_ctl.clone(),
        rover_ctl.clone(),
    )
    .await;

    let client = http_client();
    wait_zenoh_ready(&client, orch.http_addr()).await;

    let mut sse = SseReader::connect(orch.http_addr()).await;
    let init = sse.next_snapshot(Duration::from_secs(2)).await.unwrap();
    assert_eq!(init.mode, PowerMode::Active);

    orch_ctl.clear_calls();
    rover_ctl.clear_calls();

    // SetLightSleep
    let (_, r1) = post_cmd(&client, orch.http_addr(), PowerAction::SetLightSleep).await;
    assert!(r1.accepted, "SetLightSleep rejected: {r1:?}");
    assert_eq!(
        sse.wait_for_mode(PowerMode::LightSleep, Duration::from_secs(3))
            .await
            .mode,
        PowerMode::LightSleep
    );

    // Wake
    let (_, r2) = post_cmd(&client, orch.http_addr(), PowerAction::Wake).await;
    assert!(r2.accepted, "Wake rejected: {r2:?}");
    assert_eq!(
        sse.wait_for_mode(PowerMode::Active, Duration::from_secs(3))
            .await
            .mode,
        PowerMode::Active
    );

    // SetStandby
    let (_, r3) = post_cmd(
        &client,
        orch.http_addr(),
        PowerAction::SetStandby {
            cycle_interval_s: Some(300),
        },
    )
    .await;
    assert!(r3.accepted, "SetStandby rejected: {r3:?}");
    assert_eq!(
        sse.wait_for_mode(PowerMode::Standby, Duration::from_secs(3))
            .await
            .mode,
        PowerMode::Standby
    );

    let rover_calls = rover_ctl.calls();
    for node in ROVER_HEAVY_NODE_IDS {
        assert!(
            rover_calls.iter().any(|c| matches!(
                c,
                MockCall::ParamSet { dataflow, node: n, key, json_value }
                if dataflow == "rover-kiwi" && n == node && key == "power_mode" && json_value == POWER_MODE_LIGHT_JSON
            )),
            "missing light param_set for {node}; r1={r1:?} r2={r2:?} r3={r3:?} calls={rover_calls:?}"
        );
        assert!(
            rover_calls.iter().any(|c| matches!(
                c,
                MockCall::ParamSet { dataflow, node: n, key, json_value }
                if dataflow == "rover-kiwi" && n == node && key == "power_mode" && json_value == POWER_MODE_ACTIVE_JSON
            )),
            "missing active param_set for {node}; r1={r1:?} r2={r2:?} r3={r3:?} calls={rover_calls:?}"
        );
    }
    assert!(rover_calls
        .iter()
        .any(|c| matches!(c, MockCall::Stop { name, .. } if name == "rover-kiwi")));

    assert!(orch_ctl.calls().iter().any(|c| matches!(
        c,
        MockCall::ParamSet { dataflow, node, key, json_value }
        if dataflow == "orchestra"
            && node == ORCHESTRA_STT_NODE_ID
            && key == "power_mode"
            && json_value == POWER_MODE_STANDBY_JSON
    )));

    orch.shutdown().await.unwrap();
    rover.shutdown().await.unwrap();
    }).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scenario_3_cycle_clip_sse_after_rover_accept_boot_mode_done_and_failure() {
    run_bounded("scenario_3", SCENARIO_TIMEOUT, async {
        let orch_dir = TempDir::new().unwrap();
        let rover_dir = TempDir::new().unwrap();
        let zenoh_port = pick_ephemeral_port();
        let orch_ctl = Arc::new(MockDoraCtl::new());
        let rover_mock = Arc::new(MockDoraCtl::new());
        let rover_gate = Arc::new(GateNextStartDoraCtl::new(rover_mock.clone()));

        let (orch, rover) = start_pair(
            &orch_dir,
            &rover_dir,
            zenoh_port,
            1800,
            orch_ctl.clone(),
            rover_gate.clone(),
        )
        .await;

        let client = http_client();
        wait_zenoh_ready(&client, orch.http_addr()).await;

        let (_, sb) = post_cmd(
            &client,
            orch.http_addr(),
            PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            },
        )
        .await;
        assert!(sb.accepted, "SetStandby rejected: {sb:?}");

        let mut sse = SseReader::connect(orch.http_addr()).await;
        let sse_init = sse.next_snapshot(Duration::from_secs(2)).await.unwrap();
        assert_eq!(
            sse_init.mode,
            PowerMode::Standby,
            "initial SSE after SetStandby was not Standby: {sse_init:?}"
        );

        rover_mock.clear_calls();
        let (entered_rx, release_tx) = rover_gate.arm_gate().await;

        let orch_addr = orch.http_addr();
        let client_c = client.clone();
        let start_task = tokio::spawn(async move {
            post_cmd(
                &client_c,
                orch_addr,
                PowerAction::StartCycleClip {
                    cycle_id: "cyc-f6-1".to_string(),
                    clip_seconds: 10,
                },
            )
            .await
        });

        // Rover is mid-dora-start: F6 forbids emitting SSE CycleClip before Rover accepts.
        entered_rx.await.unwrap();
        assert!(
            sse.next_snapshot(Duration::from_millis(80)).await.is_none(),
            "SSE CycleClip must NOT emit before Rover accepts StartCycleClip"
        );
        assert_eq!(
            get_states(&client, orch.http_addr()).await[0].mode,
            PowerMode::Standby
        );

        let _ = release_tx.send(());
        let (_, cycle_reply) = start_task.await.unwrap();
        assert!(
            cycle_reply.accepted,
            "StartCycleClip rejected: {cycle_reply:?}"
        );

        let sse_clip = sse
            .wait_for_mode(PowerMode::CycleClip, Duration::from_secs(3))
            .await;
        assert_eq!(sse_clip.active_cycle_id.as_deref(), Some("cyc-f6-1"));

        // F2: Rover MockDoraCtl::start received ("POWER_BOOT_MODE", "cycle_clip")
        assert!(rover_mock.calls().iter().any(|c| matches!(
            c,
            MockCall::Start { name, extra_env, .. }
            if name == "rover-kiwi"
                && extra_env.iter().any(|(k, v)| k == "POWER_BOOT_MODE" && v == "cycle_clip")
        )));

        // /v1/power/cycle-done stops Rover back to Standby
        let (done_status, done_reply) =
            post_cycle_done(&client, orch.http_addr(), "cyc-f6-1", true, None).await;
        assert_eq!(done_status, 200);
        assert!(done_reply.accepted);
        assert_eq!(
            sse.wait_for_mode(PowerMode::Standby, Duration::from_secs(3))
                .await
                .mode,
            PowerMode::Standby
        );
        assert!(rover_mock
            .calls()
            .iter()
            .any(|c| matches!(c, MockCall::Stop { name, .. } if name == "rover-kiwi")));

        // Failed cycle re-arms timer and surfaces last_error
        rover_mock.fail_next(
            MockOp::Start,
            MockFailureKind::Cli("cam init failed".into()),
        );
        let (_, fail_reply) = post_cmd(
            &client,
            orch.http_addr(),
            PowerAction::StartCycleClip {
                cycle_id: "cyc-fail-1".to_string(),
                clip_seconds: 10,
            },
        )
        .await;
        assert!(!fail_reply.accepted);
        let err_snap = sse
            .next_snapshot(Duration::from_secs(3))
            .await
            .expect("failed cycle snapshot");
        assert_eq!(err_snap.mode, PowerMode::Standby);
        assert!(err_snap.next_cycle_at_ms.is_some());
        assert!(err_snap
            .last_error
            .as_deref()
            .is_some_and(|e| e.contains("cam init failed")));

        orch.shutdown().await.unwrap();
        rover.shutdown().await.unwrap();
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scenario_4_wake_mid_cycle_waits_for_cycle_done_before_awake_restart() {
    run_bounded("scenario_4", SCENARIO_TIMEOUT, async {
        let orch_dir = TempDir::new().unwrap();
        let rover_dir = TempDir::new().unwrap();
        let zenoh_port = pick_ephemeral_port();
        let orch_ctl = Arc::new(MockDoraCtl::new());
        let rover_ctl = Arc::new(MockDoraCtl::new());

        let (orch, rover) = start_pair(
            &orch_dir,
            &rover_dir,
            zenoh_port,
            1800,
            orch_ctl.clone(),
            rover_ctl.clone(),
        )
        .await;

        let client = http_client();
        wait_zenoh_ready(&client, orch.http_addr()).await;

        let (_, sb_reply) = post_cmd(
            &client,
            orch.http_addr(),
            PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            },
        )
        .await;
        assert!(sb_reply.accepted, "SetStandby rejected: {sb_reply:?}");

        let (_, clip_reply) = post_cmd(
            &client,
            orch.http_addr(),
            PowerAction::StartCycleClip {
                cycle_id: "cyc-wake-1".to_string(),
                clip_seconds: 10,
            },
        )
        .await;
        assert!(
            clip_reply.accepted,
            "StartCycleClip rejected after SetStandby: {clip_reply:?}"
        );

        let mut sse = SseReader::connect(orch.http_addr()).await;
        assert_eq!(
            sse.next_snapshot(Duration::from_secs(2))
                .await
                .unwrap()
                .mode,
            PowerMode::CycleClip
        );

        rover_ctl.clear_calls();
        orch_ctl.clear_calls();

        // Send Wake mid-cycle; must emit Waking and block on F1 drain waiter until /cycle-done arrives.
        let orch_addr = orch.http_addr();
        let client_w = client.clone();
        let wake_task =
            tokio::spawn(async move { post_cmd(&client_w, orch_addr, PowerAction::Wake).await });

        assert_eq!(
            sse.wait_for_mode(PowerMode::Waking, Duration::from_secs(3))
                .await
                .mode,
            PowerMode::Waking
        );

        // If W1 .with_notify_cycle_drain(...) were missing, Wake would have already finished and called Rover!
        assert!(
            !wake_task.is_finished(),
            "Wake must wait for /v1/power/cycle-done before finishing (F1/W1)"
        );
        assert!(
            rover_ctl.calls().is_empty(),
            "Rover stop/start must NOT run before /v1/power/cycle-done: {:?}",
            rover_ctl.calls()
        );

        let (done_status, done_reply) =
            post_cycle_done(&client, orch.http_addr(), "cyc-wake-1", true, None).await;
        assert_eq!(done_status, 200);
        assert!(done_reply.accepted);

        let (wake_status, wake_reply) = wake_task.await.unwrap();
        assert_eq!(wake_status, 200);
        assert!(wake_reply.accepted);
        assert_eq!(
            sse.wait_for_mode(PowerMode::Active, Duration::from_secs(3))
                .await
                .mode,
            PowerMode::Active
        );

        let calls = rover_ctl.calls();
        assert!(calls
            .iter()
            .any(|c| matches!(c, MockCall::Stop { name, .. } if name == "rover-kiwi")));
        assert!(calls.iter().any(|c| matches!(
            c,
            MockCall::Start { name, extra_env, .. }
            if name == "rover-kiwi"
                && extra_env.iter().any(|(k, v)| k == "POWER_BOOT_MODE" && v == "awake")
        )));
        assert!(orch_ctl.calls().iter().any(|c| matches!(
            c,
            MockCall::ParamSet { node, json_value, .. }
            if node == ORCHESTRA_STT_NODE_ID && json_value == POWER_MODE_ACTIVE_JSON
        )));

        orch.shutdown().await.unwrap();
        rover.shutdown().await.unwrap();
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scenario_5_partition_auto_wake_and_orchestra_f5_reconcile_on_reconnect() {
    run_bounded("scenario_5", SCENARIO_TIMEOUT, async {
        let orch_dir = TempDir::new().unwrap();
        let rover_dir = TempDir::new().unwrap();
        let zenoh_port = pick_ephemeral_port();
        let orch_ctl = Arc::new(MockDoraCtl::new());
        let rover_ctl = Arc::new(MockDoraCtl::new());

        let (orch, rover) = start_pair(
            &orch_dir,
            &rover_dir,
            zenoh_port,
            2,
            orch_ctl.clone(),
            rover_ctl.clone(),
        )
        .await;

        let client = http_client();
        wait_zenoh_ready(&client, orch.http_addr()).await;

        let (_, sb_reply) = post_cmd(
            &client,
            orch.http_addr(),
            PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            },
        )
        .await;
        assert!(sb_reply.accepted, "SetStandby rejected: {sb_reply:?}");

        rover_ctl.clear_calls();
        let mut rover_snap_rx = rover.actor().subscribe_snapshot();

        // Stop Orchestra -> simulate network partition.
        orch.shutdown().await.unwrap();

        // Rover locally auto-wakes after ~2 s partition timeout.
        tokio::time::timeout(Duration::from_secs(8), async {
            loop {
                let snap = rover_snap_rx.borrow_and_update().clone();
                if snap.mode == PowerMode::Active && snap.reason == PowerReason::PartitionAutoWake {
                    break;
                }
                rover_snap_rx.changed().await.unwrap();
            }
        })
        .await
        .expect("rover partition auto-wake did not fire");

        assert!(rover_ctl.calls().iter().any(|c| matches!(
            c,
            MockCall::Start { name, extra_env, .. }
            if name == "rover-kiwi"
                && extra_env.iter().any(|(k, v)| k == "POWER_BOOT_MODE" && v == "awake")
        )));

        // Restart Orchestra (still holding persisted Standby on disk).
        let orch_ctl2 = Arc::new(MockDoraCtl::new());
        orch_ctl2.set_running(&["orchestra"]);
        let orch2 = OrchestraService::start(
            orchestra_config(&orch_dir, zenoh_port),
            orch_ctl2.clone(),
            Arc::new(RecordingOutPruner::new()),
            Arc::new(SystemClock),
            OrchestraRunnerOptions::default(),
        )
        .await
        .expect("restart orchestra");

        let mut sse2 = SseReader::connect(orch2.http_addr()).await;
        let reconciled = sse2
            .wait_for_mode(PowerMode::Active, Duration::from_secs(10))
            .await;
        assert_eq!(
            reconciled.next_cycle_at_ms, None,
            "reconciled={reconciled:?}"
        );
        assert_eq!(
            reconciled.reason,
            PowerReason::PartitionAutoWake,
            "reconciled={reconciled:?}"
        );

        assert!(orch_ctl2.calls().iter().any(|c| matches!(
            c,
            MockCall::ParamSet { dataflow, node, key, json_value }
            if dataflow == "orchestra"
                && node == ORCHESTRA_STT_NODE_ID
                && key == "power_mode"
                && json_value == POWER_MODE_ACTIVE_JSON
        )));

        let persisted = PowerStateStore::new(orch_dir.path().join("orch-state.json")).load();
        assert_eq!(
            persisted.get("rover-kiwi").map(|s| s.mode),
            Some(PowerMode::Active)
        );

        orch2.shutdown().await.unwrap();
        rover.shutdown().await.unwrap();
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scenario_6_restart_with_persisted_standby_oq2_and_rover_no_start() {
    run_bounded("scenario_6", SCENARIO_TIMEOUT, async {
        let orch_dir = TempDir::new().unwrap();
        let rover_dir = TempDir::new().unwrap();
        let zenoh_port = pick_ephemeral_port();
        let orch_ctl1 = Arc::new(MockDoraCtl::new());
        let rover_ctl1 = Arc::new(MockDoraCtl::new());

        let (orch1, rover1) = start_pair(
            &orch_dir, &rover_dir, zenoh_port, 1800, orch_ctl1, rover_ctl1,
        )
        .await;

        let client = http_client();
        wait_zenoh_ready(&client, orch1.http_addr()).await;

        let (_, sb_reply) = post_cmd(
            &client,
            orch1.http_addr(),
            PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            },
        )
        .await;
        assert!(sb_reply.accepted, "SetStandby rejected: {sb_reply:?}");

        orch1.shutdown().await.unwrap();
        rover1.shutdown().await.unwrap();

        // Restart both against fresh MockDoraCtl instances (no dataflows running).
        let orch_ctl2 = Arc::new(MockDoraCtl::new());
        let rover_ctl2 = Arc::new(MockDoraCtl::new());
        let (orch2, rover2) = start_pair(
            &orch_dir,
            &rover_dir,
            zenoh_port,
            1800,
            orch_ctl2.clone(),
            rover_ctl2.clone(),
        )
        .await;

        // OQ2: Orchestra passes ("POWER_BOOT_MODE", "standby") to dora start.
        let orch2_calls = orch_ctl2.calls();
        assert!(
            orch2_calls.iter().any(|c| matches!(
                c,
                MockCall::Start { name, extra_env, .. }
                if name == "orchestra"
                    && extra_env.iter().any(|(k, v)| k == "POWER_BOOT_MODE" && v == "standby")
            )),
            "expected POWER_BOOT_MODE=standby in orch_ctl2 calls={orch2_calls:?}; persisted={:?}",
            PowerStateStore::new(orch_dir.path().join("orch-state.json")).load()
        );

        // Rover persisted Standby MUST NOT call dora start and stays 200 OK on /health.
        assert!(!rover_ctl2
            .calls()
            .iter()
            .any(|c| matches!(c, MockCall::Start { .. })));
        let (code, h_rover) = get_health(&client, rover2.http_addr()).await;
        assert_eq!(code, 200);
        assert!(h_rover.ok);
        assert_eq!(h_rover.mode, PowerMode::Standby);
        assert!(!h_rover.dataflow_running);

        // Also verify Rover with stale Running dataflow stops it instead of starting.
        rover2.shutdown().await.unwrap();
        let rover_ctl3 = Arc::new(MockDoraCtl::new());
        rover_ctl3.set_running(&["rover-kiwi"]);
        let rover3 = RoverService::start(
            rover_config(&rover_dir, zenoh_port, 1800),
            rover_ctl3.clone(),
            Arc::new(RecordingOutPruner::new()),
            Arc::new(SystemClock),
            RoverRunnerOptions::default(),
        )
        .await
        .unwrap();
        assert!(!rover_ctl3
            .calls()
            .iter()
            .any(|c| matches!(c, MockCall::Start { .. })));
        assert!(rover_ctl3
            .calls()
            .iter()
            .any(|c| matches!(c, MockCall::Stop { name, .. } if name == "rover-kiwi")));

        orch2.shutdown().await.unwrap();
        rover3.shutdown().await.unwrap();
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scenario_7_cycle_scheduler_overdue_grace_hard_guard_and_sse_lag_resync() {
    run_bounded("scenario_7", SCENARIO_TIMEOUT, async {
        let orch_dir = TempDir::new().unwrap();
        let rover_dir = TempDir::new().unwrap();
        let zenoh_port = pick_ephemeral_port();
        let orch_ctl = Arc::new(MockDoraCtl::new());
        let rover_ctl = Arc::new(MockDoraCtl::new());

        // Pre-seed persisted Standby with overdue next_cycle_at_ms on both Orchestra and Rover.
        let now_ms = SystemClock.now_ms();
        let mut orch_persisted = PersistedPowerState::new();
        orch_persisted.set(PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".to_string(),
            role: PowerRole::Orchestra,
            mode: PowerMode::Standby,
            reason: PowerReason::Manual,
            cycle_interval_s: 300,
            next_cycle_at_ms: Some(now_ms.saturating_sub(1_000)),
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: now_ms.saturating_sub(5_000),
            boot_id: None,
        });
        PowerStateStore::new(orch_dir.path().join("orch-state.json"))
            .save(&orch_persisted)
            .unwrap();

        let mut rover_persisted = PersistedPowerState::new();
        rover_persisted.set(PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".to_string(),
            role: PowerRole::Rover,
            mode: PowerMode::Standby,
            reason: PowerReason::Manual,
            cycle_interval_s: 300,
            next_cycle_at_ms: Some(now_ms.saturating_sub(1_000)),
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: now_ms.saturating_sub(5_000),
            boot_id: None,
        });
        PowerStateStore::new(rover_dir.path().join("rover-state.json"))
            .save(&rover_persisted)
            .unwrap();

        // Start Rover first as Zenoh listener so its power/rover-kiwi/cmd queryable is
        // declared before Orchestra connects (zenoh::open exchanges declares) and arms
        // the 800 ms overdue_cycle_grace timer.
        let mut rover_cfg = rover_config(&rover_dir, zenoh_port, 1800);
        rover_cfg.zenoh_listen = Some(format!("tcp/127.0.0.1:{zenoh_port}"));
        rover_cfg.zenoh_connect = None;
        let rover = RoverService::start(
            rover_cfg,
            rover_ctl.clone(),
            Arc::new(RecordingOutPruner::new()),
            Arc::new(SystemClock),
            RoverRunnerOptions::default(),
        )
        .await
        .unwrap();

        let mut orch_cfg = orchestra_config(&orch_dir, zenoh_port);
        orch_cfg.zenoh_listen = None;
        orch_cfg.zenoh_connect = Some(format!("tcp/127.0.0.1:{zenoh_port}"));
        let orch = OrchestraService::start(
            orch_cfg,
            orch_ctl,
            Arc::new(RecordingOutPruner::new()),
            Arc::new(SystemClock),
            OrchestraRunnerOptions {
                overdue_cycle_grace: Duration::from_millis(800),
                cycle_guard_timeout: Duration::from_millis(250),
                ..OrchestraRunnerOptions::default()
            },
        )
        .await
        .unwrap();

        let mut sse = SseReader::connect(orch.http_addr()).await;
        let init = sse.next_snapshot(Duration::from_secs(2)).await.unwrap();
        assert_eq!(init.mode, PowerMode::Standby);

        // Overdue grace triggers automatic cycle_tick -> CycleClip, then guard timeout returns to Standby.
        let clip = sse
            .wait_for_mode(PowerMode::CycleClip, Duration::from_secs(5))
            .await;
        assert!(clip.active_cycle_id.is_some());

        let after_guard = sse
            .wait_for_mode(PowerMode::Standby, Duration::from_secs(5))
            .await;
        assert!(after_guard
            .last_error
            .as_deref()
            .is_some_and(|e| e.contains("guard timeout")));

        // SSE RecvError::Lagged resync: connect slow SSE reader, overflow broadcast (cap 64), read latest.
        let client = http_client();
        let mut lagged_sse = SseReader::connect(orch.http_addr()).await;
        let _ = lagged_sse
            .next_snapshot(Duration::from_secs(2))
            .await
            .unwrap();

        for i in 0..70u64 {
            let interval = 300 + i;
            let (_, r) = post_cmd(
                &client,
                orch.http_addr(),
                PowerAction::SetCycleInterval {
                    cycle_interval_s: interval,
                },
            )
            .await;
            assert!(r.accepted);
        }

        // Drain until we see the latest cycle_interval_s = 369 from resync.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
            let snap = lagged_sse
                .next_snapshot(rem)
                .await
                .expect("lagged SSE client should resync to latest snapshot");
            if snap.cycle_interval_s == 369 {
                break;
            }
        }

        orch.shutdown().await.unwrap();
        rover.shutdown().await.unwrap();
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scenario_8_http_validation_rover_404_light_sleep_restore_and_stop_on_exit() {
    run_bounded("scenario_8", SCENARIO_TIMEOUT, async {
        let orch_dir = TempDir::new().unwrap();
        let rover_dir = TempDir::new().unwrap();
        let zenoh_port = pick_ephemeral_port();
        let orch_ctl = Arc::new(MockDoraCtl::new());
        let rover_ctl = Arc::new(MockDoraCtl::new());

        // Pre-seed LightSleep on Rover and Standby on Orchestra (already running Orchestra).
        let now_ms = SystemClock.now_ms();
        let mut rover_persisted = PersistedPowerState::new();
        rover_persisted.set(PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".to_string(),
            role: PowerRole::Rover,
            mode: PowerMode::LightSleep,
            reason: PowerReason::Manual,
            cycle_interval_s: 300,
            next_cycle_at_ms: None,
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: now_ms,
            boot_id: None,
        });
        PowerStateStore::new(rover_dir.path().join("rover-state.json"))
            .save(&rover_persisted)
            .unwrap();

        let mut orch_persisted = PersistedPowerState::new();
        orch_persisted.set(PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".to_string(),
            role: PowerRole::Orchestra,
            mode: PowerMode::Standby,
            reason: PowerReason::Manual,
            cycle_interval_s: 300,
            next_cycle_at_ms: Some(now_ms + 300_000),
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: now_ms,
            boot_id: None,
        });
        PowerStateStore::new(orch_dir.path().join("orch-state.json"))
            .save(&orch_persisted)
            .unwrap();

        orch_ctl.set_running(&["orchestra"]);
        let orch = OrchestraService::start(
            orchestra_config(&orch_dir, zenoh_port),
            orch_ctl.clone(),
            Arc::new(RecordingOutPruner::new()),
            Arc::new(SystemClock),
            OrchestraRunnerOptions {
                stop_on_exit: true,
                ..OrchestraRunnerOptions::default()
            },
        )
        .await
        .unwrap();

        // Orchestra was already Running and all rovers Standby -> STT set to standby without dora start.
        assert!(!orch_ctl
            .calls()
            .iter()
            .any(|c| matches!(c, MockCall::Start { .. })));
        assert!(orch_ctl.calls().iter().any(|c| matches!(
            c,
            MockCall::ParamSet { dataflow, node, key, json_value }
            if dataflow == "orchestra"
                && node == ORCHESTRA_STT_NODE_ID
                && key == "power_mode"
                && json_value == POWER_MODE_STANDBY_JSON
        )));

        let rover = RoverService::start(
            rover_config(&rover_dir, zenoh_port, 1800),
            rover_ctl.clone(),
            Arc::new(RecordingOutPruner::new()),
            Arc::new(SystemClock),
            RoverRunnerOptions {
                stop_on_exit: true,
                ..RoverRunnerOptions::default()
            },
        )
        .await
        .unwrap();

        // Rover persisted LightSleep -> started awake + param_set("light") on 4 heavy nodes.
        assert!(rover_ctl.calls().iter().any(|c| matches!(
            c,
            MockCall::Start { name, extra_env, .. }
            if name == "rover-kiwi"
                && extra_env.iter().any(|(k, v)| k == "POWER_BOOT_MODE" && v == "awake")
        )));
        for node in ROVER_HEAVY_NODE_IDS {
            assert!(rover_ctl.calls().iter().any(|c| matches!(
                c,
                MockCall::ParamSet { dataflow, node: n, key, json_value }
                if dataflow == "rover-kiwi"
                    && n == node
                    && key == "power_mode"
                    && json_value == POWER_MODE_LIGHT_JSON
            )));
        }

        let client = http_client();
        // Rover HTTP server does NOT expose Orchestra /v1/power/* routes.
        let rover_state_resp = client
            .get(format!("http://{}/v1/power/state", rover.http_addr()))
            .send()
            .await
            .unwrap();
        assert_eq!(rover_state_resp.status().as_u16(), 404);

        // Orchestra rejects invalid interval with 400 + PowerReasonCode::InvalidInterval.
        let bad_req = PowerCommandRequest {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: Uuid::new_v4().to_string(),
            entity_id: "rover-kiwi".to_string(),
            reason: None,
            action: PowerAction::SetCycleInterval {
                cycle_interval_s: 10,
            },
        };
        let bad_resp = client
            .post(format!("http://{}/v1/power/cmd", orch.http_addr()))
            .json(&bad_req)
            .send()
            .await
            .unwrap();
        assert_eq!(bad_resp.status().as_u16(), 400);
        let bad_reply = bad_resp.json::<PowerCommandReply>().await.unwrap();
        assert!(!bad_reply.accepted);
        assert_eq!(
            bad_reply.reason_code,
            Some(PowerReasonCode::InvalidInterval)
        );

        let bad_entity_req = PowerCommandRequest {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: Uuid::new_v4().to_string(),
            entity_id: "-bad".to_string(),
            reason: None,
            action: PowerAction::Wake,
        };
        let bad_entity_resp = client
            .post(format!("http://{}/v1/power/cmd", orch.http_addr()))
            .json(&bad_entity_req)
            .send()
            .await
            .unwrap();
        assert_eq!(bad_entity_resp.status().as_u16(), 400);
        assert_eq!(
            bad_entity_resp
                .json::<PowerCommandReply>()
                .await
                .unwrap()
                .reason_code,
            Some(PowerReasonCode::InvalidEntity)
        );

        let bad_done_resp = client
            .post(format!("http://{}/v1/power/cycle-done", orch.http_addr()))
            .json(&serde_json::json!({
                "protocol_version": POWER_PROTOCOL_VERSION,
                "request_id": Uuid::new_v4().to_string(),
                "entity_id": "../bad",
                "cycle_id": "cyc-1",
                "succeeded": true
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_done_resp.status().as_u16(), 400);
        assert_eq!(
            bad_done_resp
                .json::<PowerCommandReply>()
                .await
                .unwrap()
                .reason_code,
            Some(PowerReasonCode::InvalidEntity)
        );

        // stop_on_exit=true stops running dataflows on shutdown while preserving state files.
        orch_ctl.clear_calls();
        rover_ctl.clear_calls();
        orch.shutdown().await.unwrap();
        rover.shutdown().await.unwrap();

        assert!(orch_ctl
            .calls()
            .iter()
            .any(|c| matches!(c, MockCall::Stop { name, .. } if name == "orchestra")));
        assert!(rover_ctl
            .calls()
            .iter()
            .any(|c| matches!(c, MockCall::Stop { name, .. } if name == "rover-kiwi")));
        assert!(orch_dir.path().join("orch-state.json").exists());
        assert!(rover_dir.path().join("rover-state.json").exists());
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scenario_9_cycle_done_during_mid_cycle_wake_returns_promptly_accepted() {
    run_bounded("scenario_9", SCENARIO_TIMEOUT, async {
        let orch_dir = TempDir::new().unwrap();
        let rover_dir = TempDir::new().unwrap();
        let zenoh_port = pick_ephemeral_port();
        let orch_ctl = Arc::new(MockDoraCtl::new());
        let rover_mock = Arc::new(MockDoraCtl::new());
        let rover_gate = Arc::new(GateNextStartDoraCtl::new(rover_mock.clone()));

        let (orch, rover) = start_pair(
            &orch_dir,
            &rover_dir,
            zenoh_port,
            1800,
            orch_ctl,
            rover_gate.clone(),
        )
        .await;

        let client = http_client();
        wait_zenoh_ready(&client, orch.http_addr()).await;

        let (_, sb_reply) = post_cmd(
            &client,
            orch.http_addr(),
            PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            },
        )
        .await;
        assert!(sb_reply.accepted, "SetStandby rejected: {sb_reply:?}");
        let (_, clip_reply) = post_cmd(
            &client,
            orch.http_addr(),
            PowerAction::StartCycleClip {
                cycle_id: "cyc-prompt-1".to_string(),
                clip_seconds: 10,
            },
        )
        .await;
        assert!(
            clip_reply.accepted,
            "StartCycleClip rejected after SetStandby: {clip_reply:?}"
        );

        let mut sse = SseReader::connect(orch.http_addr()).await;
        assert_eq!(
            sse.next_snapshot(Duration::from_secs(2))
                .await
                .unwrap()
                .mode,
            PowerMode::CycleClip
        );

        // Hold Rover dora.start during Wake so Wake remains in progress after drain unblocks.
        let (entered_rx, release_tx) = rover_gate.arm_gate().await;
        let orch_addr = orch.http_addr();
        let client_w = client.clone();
        let wake_task =
            tokio::spawn(async move { post_cmd(&client_w, orch_addr, PowerAction::Wake).await });

        assert_eq!(
            sse.wait_for_mode(PowerMode::Waking, Duration::from_secs(3))
                .await
                .mode,
            PowerMode::Waking
        );

        // cycle-done must return promptly with accepted=true without queueing behind Wake's Rover restart.
        let (done_status, done_reply) = tokio::time::timeout(
            Duration::from_millis(300),
            post_cycle_done(&client, orch.http_addr(), "cyc-prompt-1", true, None),
        )
        .await
        .expect("cycle-done during Waking must return promptly");
        assert_eq!(done_status, 200);
        assert!(done_reply.accepted);

        entered_rx.await.unwrap();
        assert!(!wake_task.is_finished());
        let _ = release_tx.send(());

        let (wake_status, wake_reply) = wake_task.await.unwrap();
        assert_eq!(wake_status, 200);
        assert!(wake_reply.accepted);
        assert_eq!(
            sse.wait_for_mode(PowerMode::Active, Duration::from_secs(3))
                .await
                .mode,
            PowerMode::Active
        );

        orch.shutdown().await.unwrap();
        rover.shutdown().await.unwrap();
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scenario_10_startup_param_set_failure_serves_503_and_recovers_on_wake() {
    run_bounded("scenario_10", SCENARIO_TIMEOUT, async {
        let client = http_client();
        let now_ms = SystemClock.now_ms();

        // 1. Rover startup with persisted LightSleep and failing param_set stays alive with /health 503 and recovers via Wake.
        let rover_dir = TempDir::new().unwrap();
        let mut rover_persisted = PersistedPowerState::new();
        rover_persisted.set(PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".to_string(),
            role: PowerRole::Rover,
            mode: PowerMode::LightSleep,
            reason: PowerReason::Manual,
            cycle_interval_s: 300,
            next_cycle_at_ms: None,
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: now_ms,
            boot_id: None,
        });
        PowerStateStore::new(rover_dir.path().join("rover-state.json"))
            .save(&rover_persisted)
            .unwrap();

        let rover_ctl = Arc::new(MockDoraCtl::new());
        rover_ctl.fail_sticky(
            MockOp::ParamSet,
            MockFailureKind::Cli("node not connected".into()),
        );
        let rover = RoverService::start(
            rover_config(&rover_dir, pick_ephemeral_port(), 1800),
            rover_ctl.clone(),
            Arc::new(RecordingOutPruner::new()),
            Arc::new(SystemClock),
            RoverRunnerOptions::default(),
        )
        .await
        .expect("rover must continue serving when startup param_set fails");

        let (code, h_rover) = get_health(&client, rover.http_addr()).await;
        assert_eq!(code, 503);
        assert!(!h_rover.ok);
        assert_eq!(h_rover.mode, PowerMode::Error);

        rover_ctl.clear_sticky_failure(MockOp::ParamSet);
        let wake_outcome = rover
            .actor()
            .command(PowerCommandRequest {
                protocol_version: POWER_PROTOCOL_VERSION,
                request_id: Uuid::new_v4().to_string(),
                entity_id: "rover-kiwi".to_string(),
                reason: None,
                action: PowerAction::Wake,
            })
            .await
            .unwrap();
        assert!(wake_outcome.accepted);
        let (code_ok, h_rover_ok) = get_health(&client, rover.http_addr()).await;
        assert_eq!(code_ok, 200);
        assert!(h_rover_ok.ok);
        assert_eq!(h_rover_ok.mode, PowerMode::Active);
        rover.shutdown().await.unwrap();

        // 2. Orchestra startup with running dataflow, persisted Standby, and failing STT param_set serves /health 503 and recovers via Wake.
        let orch_dir = TempDir::new().unwrap();
        let rover_dir2 = TempDir::new().unwrap();
        let zenoh_port = pick_ephemeral_port();

        let mut orch_persisted = PersistedPowerState::new();
        orch_persisted.set(PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".to_string(),
            role: PowerRole::Orchestra,
            mode: PowerMode::Standby,
            reason: PowerReason::Manual,
            cycle_interval_s: 300,
            next_cycle_at_ms: Some(now_ms + 300_000),
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: now_ms,
            boot_id: None,
        });
        PowerStateStore::new(orch_dir.path().join("orch-state.json"))
            .save(&orch_persisted)
            .unwrap();

        let mut rover_persisted2 = PersistedPowerState::new();
        rover_persisted2.set(PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".to_string(),
            role: PowerRole::Rover,
            mode: PowerMode::Standby,
            reason: PowerReason::Manual,
            cycle_interval_s: 300,
            next_cycle_at_ms: Some(now_ms + 300_000),
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: now_ms,
            boot_id: None,
        });
        PowerStateStore::new(rover_dir2.path().join("rover-state.json"))
            .save(&rover_persisted2)
            .unwrap();

        let orch_ctl = Arc::new(MockDoraCtl::new());
        orch_ctl.set_running(&["orchestra"]);
        orch_ctl.fail_next(
            MockOp::ParamSet,
            MockFailureKind::Cli("stt not connected".into()),
        );
        let orch = OrchestraService::start(
            orchestra_config(&orch_dir, zenoh_port),
            orch_ctl,
            Arc::new(RecordingOutPruner::new()),
            Arc::new(SystemClock),
            OrchestraRunnerOptions::default(),
        )
        .await
        .expect("orchestra must continue serving when startup param_set fails");

        let (code_orch, h_orch) = get_health(&client, orch.http_addr()).await;
        assert_eq!(code_orch, 503);
        assert!(!h_orch.ok);
        assert_eq!(h_orch.mode, PowerMode::Error);

        let rover2 = RoverService::start(
            rover_config(&rover_dir2, zenoh_port, 1800),
            Arc::new(MockDoraCtl::new()),
            Arc::new(RecordingOutPruner::new()),
            Arc::new(SystemClock),
            RoverRunnerOptions::default(),
        )
        .await
        .unwrap();

        // Wait for Zenoh peer link while sending Wake to recover Orchestra from Error to Active.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let (status, reply) = post_cmd(&client, orch.http_addr(), PowerAction::Wake).await;
            if status == 200 && reply.accepted {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "orchestra Wake recovery did not succeed over Zenoh: {reply:?}"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        let (code_orch_ok, h_orch_ok) = get_health(&client, orch.http_addr()).await;
        assert_eq!(code_orch_ok, 200);
        assert!(h_orch_ok.ok);
        assert_eq!(h_orch_ok.mode, PowerMode::Active);

        orch.shutdown().await.unwrap();
        rover2.shutdown().await.unwrap();
    })
    .await;
}
