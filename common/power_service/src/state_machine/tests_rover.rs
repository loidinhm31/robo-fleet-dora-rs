use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use robo_rover_lib::types::{
    PowerAction, PowerCommandRequest, PowerMode, PowerReason, PowerReasonCode, PowerRole,
    PowerStateSnapshot, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS, POWER_PROTOCOL_VERSION,
};
use tempfile::TempDir;
use uuid::Uuid;

use crate::config::PowerConfig;
use crate::dora_ctl::mock::{MockCall, MockDoraCtl, MockFailureKind, MockOp};
use crate::persistence::{PersistedPowerState, PowerStateStore, PERSISTED_POWER_STATE_VERSION};
use crate::pruner::RecordingOutPruner;

use super::rover::RoverPowerController;
use super::types::{ManualClock, PowerEvent, ROVER_HEAVY_NODE_IDS};

fn req(action: PowerAction) -> PowerCommandRequest {
    PowerCommandRequest {
        protocol_version: POWER_PROTOCOL_VERSION,
        request_id: Uuid::new_v4().to_string(),
        entity_id: "rover-kiwi".into(),
        reason: None,
        action,
    }
}

struct RoverHarness {
    _dir: TempDir,
    state_path: PathBuf,
    ctl: Arc<MockDoraCtl>,
    pruner: Arc<RecordingOutPruner>,
    clock: Arc<ManualClock>,
    log: Arc<Mutex<Vec<String>>>,
    ctrl: RoverPowerController,
}

impl RoverHarness {
    fn new() -> Self {
        let dir = TempDir::new().unwrap();
        let state_path = dir.path().join("power-state.json");
        let log = Arc::new(Mutex::new(Vec::new()));
        let ctl = Arc::new(MockDoraCtl::new().with_log(Arc::clone(&log)));
        let pruner = Arc::new(RecordingOutPruner::with_log(Arc::clone(&log)));
        let clock = Arc::new(ManualClock::new(1_700_000_000_000));
        let ctrl = RoverPowerController::new(
            "rover-kiwi",
            "rover-kiwi",
            "rover-kiwi/rover-kiwi-dataflow.yml",
            ctl.clone(),
            pruner.clone(),
            PowerStateStore::new(&state_path),
            clock.clone(),
        );
        Self {
            _dir: dir,
            state_path,
            ctl,
            pruner,
            clock,
            log,
            ctrl,
        }
    }

    fn restart(&self) -> RoverPowerController {
        RoverPowerController::new(
            "rover-kiwi",
            "rover-kiwi",
            "rover-kiwi/rover-kiwi-dataflow.yml",
            self.ctl.clone(),
            self.pruner.clone(),
            PowerStateStore::new(&self.state_path),
            self.clock.clone(),
        )
    }
}

#[tokio::test]
async fn active_light_sleep_standby_wake_transitions_and_idempotency() {
    let mut h = RoverHarness::new();
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Active);

    // Active + Wake -> AlreadyInState, no-op
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::Wake)))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(out.reply.reason_code, Some(PowerReasonCode::AlreadyInState));
    assert!(!out.state_changed);
    assert!(h.ctl.calls().is_empty());

    // Active -> LightSleep (4 heavy nodes param_set "\"light\"")
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetLightSleep)))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::LightSleep);
    let calls = h.ctl.calls();
    assert_eq!(calls.len(), 4);
    for (call, expected_node) in calls.iter().zip(ROVER_HEAVY_NODE_IDS.iter()) {
        assert!(matches!(
            call,
            MockCall::ParamSet { dataflow, node, key, json_value }
            if dataflow == "rover-kiwi" && node == expected_node && key == "power_mode" && json_value == "\"light\""
        ));
    }

    // LightSleep + SetLightSleep -> AlreadyInState, no-op
    h.ctl.clear_calls();
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetLightSleep)))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(out.reply.reason_code, Some(PowerReasonCode::AlreadyInState));
    assert!(h.ctl.calls().is_empty());

    // LightSleep -> Wake -> Active (4 heavy nodes param_set "\"active\"")
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::Wake)))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Active);
    for (call, expected_node) in h.ctl.calls().iter().zip(ROVER_HEAVY_NODE_IDS.iter()) {
        assert!(matches!(
            call,
            MockCall::ParamSet { node, json_value, .. }
            if node == expected_node && json_value == "\"active\""
        ));
    }

    // Active -> Standby -> stop(20s) + clean
    h.ctl.clear_calls();
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
            cycle_interval_s: None,
        })))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Standby);
    assert_eq!(
        h.ctrl.snapshot().next_cycle_at_ms,
        Some(1_700_000_000_000 + DEFAULT_STANDBY_CYCLE_INTERVAL_SECS * 1_000)
    );
    assert_eq!(
        h.ctl.calls(),
        vec![
            MockCall::Stop {
                name: "rover-kiwi".into(),
                grace: Duration::from_secs(20),
            },
            MockCall::Clean,
        ]
    );

    // Standby + SetStandby(None) -> AlreadyInState, no-op
    h.ctl.clear_calls();
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
            cycle_interval_s: None,
        })))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(out.reply.reason_code, Some(PowerReasonCode::AlreadyInState));
    assert!(!out.state_changed);
    assert!(h.ctl.calls().is_empty());

    // Standby + SetStandby(Some(600)) -> AlreadyInState, reschedules next_cycle_at_ms
    h.clock.advance_secs(10);
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
            cycle_interval_s: Some(600),
        })))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(out.reply.reason_code, Some(PowerReasonCode::AlreadyInState));
    assert!(out.state_changed);
    assert_eq!(h.ctrl.snapshot().cycle_interval_s, 600);
    assert_eq!(
        h.ctrl.snapshot().next_cycle_at_ms,
        Some(1_700_000_010_000 + 600_000)
    );
}

#[tokio::test]
async fn light_sleep_to_standby_and_set_cycle_interval_f9_carryover() {
    let mut h = RoverHarness::new();

    // Invalid intervals 299 and 86401 rejected
    for bad in [299, 86_401] {
        let out = h
            .ctrl
            .handle_event_direct(PowerEvent::Command(req(PowerAction::SetCycleInterval {
                cycle_interval_s: bad,
            })))
            .await;
        assert!(!out.reply.accepted);
        assert_eq!(
            out.reply.reason_code,
            Some(PowerReasonCode::InvalidInterval)
        );

        let out2 = h
            .ctrl
            .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(bad),
            })))
            .await;
        assert!(!out2.reply.accepted);
        assert_eq!(
            out2.reply.reason_code,
            Some(PowerReasonCode::InvalidInterval)
        );
    }

    // F9: SetCycleInterval in Active stored for next Standby
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetCycleInterval {
            cycle_interval_s: 360,
        })))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().cycle_interval_s, 360);
    assert_eq!(h.ctrl.snapshot().next_cycle_at_ms, None);

    // LightSleep -> SetCycleInterval(480) -> SetStandby(None) carries 480s
    h.ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetLightSleep)))
        .await;
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetCycleInterval {
            cycle_interval_s: 480,
        })))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::LightSleep);
    assert_eq!(h.ctrl.snapshot().cycle_interval_s, 480);

    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
            cycle_interval_s: None,
        })))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Standby);
    assert_eq!(
        h.ctrl.snapshot().next_cycle_at_ms,
        Some(1_700_000_000_000 + 480_000)
    );

    // Standby -> SetCycleInterval(720) updates next_cycle_at_ms immediately
    h.clock.advance_secs(5);
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetCycleInterval {
            cycle_interval_s: 720,
        })))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(
        h.ctrl.snapshot().next_cycle_at_ms,
        Some(1_700_000_005_000 + 720_000)
    );
}

#[tokio::test]
async fn cycle_clip_done_timeout_wake_and_busy_rejections() {
    let mut h = RoverHarness::new();
    h.ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
            cycle_interval_s: Some(300),
        })))
        .await;
    h.log.lock().unwrap().clear();

    // Standby -> CycleTick -> CycleClip (prune before start POWER_BOOT_MODE=cycle_clip)
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-1".into(),
            clip_seconds: 10,
        })
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::CycleClip);
    assert_eq!(h.ctrl.snapshot().active_cycle_id.as_deref(), Some("cyc-1"));
    assert_eq!(out.cycle_guard_deadline_ms, Some(1_700_000_060_000));
    assert_eq!(
        *h.log.lock().unwrap(),
        vec![
            "pruner:prune",
            "ctl:start rover-kiwi env=POWER_BOOT_MODE=cycle_clip",
        ]
    );

    // BusyTransition rejections in CycleClip
    for action in [
        PowerAction::SetLightSleep,
        PowerAction::SetStandby {
            cycle_interval_s: None,
        },
    ] {
        let out = h
            .ctrl
            .handle_event_direct(PowerEvent::Command(req(action)))
            .await;
        assert!(!out.reply.accepted);
        assert_eq!(out.reply.reason_code, Some(PowerReasonCode::BusyTransition));
    }

    // CycleDone -> Standby, advances next_cycle_at_ms
    h.clock.advance_secs(12);
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::CycleDone {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-1".into(),
            succeeded: true,
            detail: None,
        })
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Standby);
    assert_eq!(
        h.ctrl.snapshot().next_cycle_at_ms,
        Some(1_700_000_012_000 + 300_000)
    );
    assert_eq!(h.ctrl.snapshot().last_error, None);

    // StartCycleClip -> CycleTimeout -> Standby with last_error
    h.ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::StartCycleClip {
            cycle_id: "cyc-2".into(),
            clip_seconds: 10,
        })))
        .await;
    h.clock.advance_secs(60);
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::CycleTimeout {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-2".into(),
        })
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Standby);
    assert!(h
        .ctrl
        .snapshot()
        .last_error
        .as_deref()
        .unwrap()
        .contains("60s"));

    // CycleClip + Wake -> stop -> prune -> start awake
    h.ctrl
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-3".into(),
            clip_seconds: 10,
        })
        .await;
    h.log.lock().unwrap().clear();
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::Wake)))
        .await;
    assert!(out.reply.accepted);
    assert!(out.cancel_cycle_timer);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Active);
    assert_eq!(
        *h.log.lock().unwrap(),
        vec![
            "ctl:stop rover-kiwi",
            "pruner:prune",
            "ctl:start rover-kiwi env=POWER_BOOT_MODE=awake",
        ]
    );
}

#[tokio::test]
async fn prune_failure_does_not_block_wake_and_log_order_checked() {
    let mut h = RoverHarness::new();
    h.ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
            cycle_interval_s: None,
        })))
        .await;
    h.log.lock().unwrap().clear();
    h.pruner.fail_next("disk full");

    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::Wake)))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Active);
    assert_eq!(
        *h.log.lock().unwrap(),
        vec![
            "pruner:prune",
            "ctl:start rover-kiwi env=POWER_BOOT_MODE=awake",
        ]
    );
}

#[tokio::test]
async fn cli_error_timeout_and_recovery_via_wake_and_standby() {
    let mut h = RoverHarness::new();

    // Timeout on param_set -> Error + PowerReasonCode::Timeout
    h.ctl.fail_next(
        MockOp::ParamSet,
        MockFailureKind::Timeout("rpc timeout".into()),
    );
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetLightSleep)))
        .await;
    assert!(!out.reply.accepted);
    assert_eq!(out.reply.reason_code, Some(PowerReasonCode::Timeout));
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Error);
    assert!(h.ctrl.snapshot().last_error.is_some());

    // Recover via Wake (default manage_daemon=false -> list -> prune -> start awake)
    h.log.lock().unwrap().clear();
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::Wake)))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Active);
    assert_eq!(h.ctrl.snapshot().last_error, None);
    assert_eq!(
        *h.log.lock().unwrap(),
        vec![
            "ctl:list",
            "pruner:prune",
            "ctl:start rover-kiwi env=POWER_BOOT_MODE=awake",
        ]
    );

    // Cli failure on start -> Error + PowerReasonCode::DoraCliError -> recover via SetStandby
    h.ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
            cycle_interval_s: None,
        })))
        .await;
    h.ctl
        .fail_next(MockOp::Start, MockFailureKind::Cli("bad yaml".into()));
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::Wake)))
        .await;
    assert!(!out.reply.accepted);
    assert_eq!(out.reply.reason_code, Some(PowerReasonCode::DoraCliError));
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Error);

    h.ctl.clear_calls();
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
            cycle_interval_s: None,
        })))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Standby);
    assert_eq!(h.ctrl.snapshot().reason, PowerReason::ErrorRecovery);
    assert_eq!(
        h.ctl.calls()[0],
        MockCall::Stop {
            name: "rover-kiwi".into(),
            grace: Duration::from_secs(20),
        }
    );
}

#[tokio::test]
async fn waking_rejects_busy_and_partition_auto_wake_works() {
    let mut h = RoverHarness::new();
    h.ctrl.state.mode = PowerMode::Waking;
    for action in [
        PowerAction::SetLightSleep,
        PowerAction::SetStandby {
            cycle_interval_s: None,
        },
        PowerAction::Wake,
    ] {
        let out = h
            .ctrl
            .handle_event_direct(PowerEvent::Command(req(action)))
            .await;
        assert!(!out.reply.accepted);
        assert_eq!(out.reply.reason_code, Some(PowerReasonCode::BusyTransition));
    }

    h.ctrl.state.mode = PowerMode::Standby;
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::PartitionAutoWake {
            entity_id: "rover-kiwi".into(),
        })
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Active);
    assert_eq!(h.ctrl.snapshot().reason, PowerReason::PartitionAutoWake);

    // Unreachable -> Wake & Unreachable -> SetStandby + CycleClip -> StopToStandby
    h.ctrl.state.mode = PowerMode::Unreachable;
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::Wake)))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Active);

    h.ctrl.state.mode = PowerMode::Unreachable;
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
            cycle_interval_s: None,
        })))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Standby);

    h.ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::StartCycleClip {
            cycle_id: "cyc-stop".into(),
            clip_seconds: 10,
        })))
        .await;
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::StopToStandby)))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Standby);
}

#[tokio::test]
async fn persistence_restart_preserves_standby_and_save_error_is_non_fatal() {
    let mut h = RoverHarness::new();
    // Missing persisted entity defaults to Active
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Active);

    h.ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
            cycle_interval_s: Some(420),
        })))
        .await;
    let restarted = h.restart();
    assert_eq!(restarted.snapshot().mode, PowerMode::Standby);
    assert_eq!(restarted.snapshot().cycle_interval_s, 420);

    // Save error (parent path is a regular file) warns and does not fail reply
    let dir = TempDir::new().unwrap();
    let blocker = dir.path().join("not_a_dir");
    std::fs::write(&blocker, b"file").unwrap();
    let bad_store = PowerStateStore::new(blocker.join("power-state.json"));
    let mut ctrl = RoverPowerController::new(
        "rover-kiwi",
        "rover-kiwi",
        "rover-kiwi/rover-kiwi-dataflow.yml",
        h.ctl.clone(),
        h.pruner.clone(),
        bad_store,
        h.clock.clone(),
    );
    let out = ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
            cycle_interval_s: None,
        })))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(ctrl.snapshot().mode, PowerMode::Standby);
}

#[tokio::test]
async fn w2_manage_daemon_gates_up_and_error_recovery_stops_running_dataflow() {
    let mut h = RoverHarness::new();
    h.ctrl = h.ctrl.with_manage_daemon(true);

    // Standby -> Wake NEVER calls dora.up even when manage_daemon = true
    h.ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
            cycle_interval_s: None,
        })))
        .await;
    h.log.lock().unwrap().clear();
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::Wake)))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(
        *h.log.lock().unwrap(),
        vec![
            "pruner:prune",
            "ctl:start rover-kiwi env=POWER_BOOT_MODE=awake",
        ]
    );

    // Error -> Wake with manage_daemon=false & dataflow still Running: list -> stop -> prune -> start (no up)
    let mut h_no_daemon = RoverHarness::new();
    h_no_daemon.ctl.set_running(&["rover-kiwi"]);
    h_no_daemon.ctrl.state.mode = PowerMode::Error;
    h_no_daemon.log.lock().unwrap().clear();
    let out = h_no_daemon
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::Wake)))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(
        *h_no_daemon.log.lock().unwrap(),
        vec![
            "ctl:list",
            "ctl:stop rover-kiwi",
            "pruner:prune",
            "ctl:start rover-kiwi env=POWER_BOOT_MODE=awake",
        ]
    );

    // Error -> Wake with manage_daemon=true & dataflow still Running: up -> list -> stop -> prune -> start
    h.ctl.set_running(&["rover-kiwi"]);
    h.ctrl.state.mode = PowerMode::Error;
    h.log.lock().unwrap().clear();
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::Wake)))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(
        *h.log.lock().unwrap(),
        vec![
            "ctl:up",
            "ctl:list",
            "ctl:stop rover-kiwi",
            "pruner:prune",
            "ctl:start rover-kiwi env=POWER_BOOT_MODE=awake",
        ]
    );

    // Unreachable -> Wake with manage_daemon=true & Running: up -> list -> stop -> prune -> start
    h.ctl.set_running(&["rover-kiwi"]);
    h.ctrl.state.mode = PowerMode::Unreachable;
    h.log.lock().unwrap().clear();
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::Wake)))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(
        *h.log.lock().unwrap(),
        vec![
            "ctl:up",
            "ctl:list",
            "ctl:stop rover-kiwi",
            "pruner:prune",
            "ctl:start rover-kiwi env=POWER_BOOT_MODE=awake",
        ]
    );

    // from_config propagates manage_daemon=true
    let cfg = PowerConfig::from_lookup(|k| match k {
        "POWER_ROLE" => Some("rover".into()),
        "ENTITY_ID" => Some("rover-kiwi".into()),
        "POWER_MANAGE_DAEMON" => Some("true".into()),
        _ => None,
    })
    .unwrap();
    let from_cfg =
        RoverPowerController::from_config(&cfg, h.ctl.clone(), h.pruner.clone(), h.clock.clone());
    assert!(from_cfg.manage_daemon);
}

#[tokio::test]
async fn w5_start_cycle_clip_failure_keeps_standby_and_allows_retry() {
    let mut h = RoverHarness::new();
    h.ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
            cycle_interval_s: Some(300),
        })))
        .await;

    // CLI error on dora start keeps Rover Standby, records last_error, re-arms timer
    h.ctl
        .fail_next(MockOp::Start, MockFailureKind::Cli("spawn failed".into()));
    h.clock.advance_secs(300);
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-fail-1".into(),
            clip_seconds: 10,
        })
        .await;
    assert!(!out.reply.accepted);
    assert_eq!(out.reply.reason_code, Some(PowerReasonCode::DoraCliError));
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Standby);
    assert_eq!(h.ctrl.snapshot().active_cycle_id, None);
    assert!(h
        .ctrl
        .snapshot()
        .last_error
        .as_deref()
        .unwrap()
        .contains("spawn failed"));
    assert_eq!(
        h.ctrl.snapshot().next_cycle_at_ms,
        Some(1_700_000_300_000 + 300_000)
    );

    // Timeout error on dora start also keeps Standby with Timeout reason code
    h.ctl.fail_next(
        MockOp::Start,
        MockFailureKind::Timeout("start timed out".into()),
    );
    h.clock.advance_secs(300);
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::Command(req(PowerAction::StartCycleClip {
            cycle_id: "cyc-fail-2".into(),
            clip_seconds: 10,
        })))
        .await;
    assert!(!out.reply.accepted);
    assert_eq!(out.reply.reason_code, Some(PowerReasonCode::Timeout));
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Standby);
    assert_eq!(
        h.ctrl.snapshot().next_cycle_at_ms,
        Some(1_700_000_600_000 + 300_000)
    );

    // Following CycleTick retries cleanly and succeeds
    let out = h
        .ctrl
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-retry".into(),
            clip_seconds: 10,
        })
        .await;
    assert!(out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::CycleClip);
    assert_eq!(h.ctrl.snapshot().last_error, None);

    // Overlong cycle_id (> 128 bytes) rejected on CycleTick
    let mut h2 = RoverHarness::new();
    let bad_tick = h2
        .ctrl
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "x".repeat(129),
            clip_seconds: 10,
        })
        .await;
    assert!(!bad_tick.reply.accepted);
    assert_eq!(
        bad_tick.reply.reason_code,
        Some(PowerReasonCode::InvalidRequest)
    );
}

#[tokio::test]
async fn w6_restore_snapshot_normalizes_tampered_disk_state() {
    let dir = TempDir::new().unwrap();
    let state_path = dir.path().join("tampered-state.json");
    let mut persisted = PersistedPowerState {
        version: PERSISTED_POWER_STATE_VERSION,
        rovers: Default::default(),
    };
    persisted.rovers.insert(
        "rover-kiwi".into(),
        PowerStateSnapshot {
            protocol_version: 99,
            entity_id: "wrong-entity".into(),
            role: PowerRole::Orchestra,
            mode: PowerMode::Standby,
            reason: PowerReason::Manual,
            cycle_interval_s: 12,
            next_cycle_at_ms: None,
            active_cycle_id: Some("stale-cyc".into()),
            last_error: None,
            updated_at_ms: 123,
            boot_id: None,
        },
    );
    let store = PowerStateStore::new(&state_path);
    store.save(&persisted).unwrap();

    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let ctrl = RoverPowerController::new(
        "rover-kiwi",
        "rover-kiwi",
        "rover-kiwi/rover-kiwi-dataflow.yml",
        Arc::new(MockDoraCtl::new()),
        Arc::new(RecordingOutPruner::default()),
        store,
        clock,
    );
    let snap = ctrl.snapshot();
    assert_eq!(snap.protocol_version, POWER_PROTOCOL_VERSION);
    assert_eq!(snap.entity_id, "rover-kiwi");
    assert_eq!(snap.role, PowerRole::Rover);
    assert_eq!(snap.cycle_interval_s, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS);
    assert_eq!(snap.active_cycle_id, None);
    assert_eq!(
        snap.next_cycle_at_ms,
        Some(1_700_000_000_000 + DEFAULT_STANDBY_CYCLE_INTERVAL_SECS * 1_000)
    );
    snap.validate().unwrap();
}

#[tokio::test]
async fn heavy_nodes_param_set_runs_concurrently() {
    let mut h = RoverHarness::new();
    h.ctl.set_delay(MockOp::ParamSet, Duration::from_millis(80));

    let sleep_out = tokio::time::timeout(
        Duration::from_millis(220),
        h.ctrl
            .handle_event_direct(PowerEvent::Command(req(PowerAction::SetLightSleep))),
    )
    .await
    .expect("concurrent SetLightSleep param_set across 4 nodes must finish in ~1 delay");
    assert!(sleep_out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::LightSleep);

    let wake_out = tokio::time::timeout(
        Duration::from_millis(220),
        h.ctrl
            .handle_event_direct(PowerEvent::Command(req(PowerAction::Wake))),
    )
    .await
    .expect("concurrent LightSleep->Wake param_set across 4 nodes must finish in ~1 delay");
    assert!(wake_out.reply.accepted);
    assert_eq!(h.ctrl.snapshot().mode, PowerMode::Active);
}

#[tokio::test]
async fn s2_clock_rollback_on_rover_restart_clamps_updated_at_and_next_cycle_at_ms() {
    let dir = TempDir::new().unwrap();
    let state_path = dir.path().join("rover-rollback.json");
    let start_ms = 1_700_000_000_000_u64;
    let far_future_clock = Arc::new(ManualClock::new(start_ms + 30 * 86_400_000));

    let mut rover = RoverPowerController::new(
        "rover-kiwi",
        "rover-kiwi",
        "rover-kiwi/rover-kiwi-dataflow.yml",
        Arc::new(MockDoraCtl::new()),
        Arc::new(RecordingOutPruner::new()),
        PowerStateStore::new(&state_path),
        far_future_clock.clone(),
    );
    let old_boot = rover.snapshot().boot_id.clone().unwrap();
    assert!(
        rover
            .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            })))
            .await
            .reply
            .accepted
    );
    assert!(rover.snapshot().next_cycle_at_ms.unwrap() > start_ms + 30 * 86_400_000);

    // Clock rolls back 30 days to start_ms and Rover restarts.
    far_future_clock.set_ms(start_ms);
    let restarted = RoverPowerController::new(
        "rover-kiwi",
        "rover-kiwi",
        "rover-kiwi/rover-kiwi-dataflow.yml",
        Arc::new(MockDoraCtl::new()),
        Arc::new(RecordingOutPruner::new()),
        PowerStateStore::new(&state_path),
        far_future_clock.clone(),
    );
    let snap = restarted.snapshot();
    assert_eq!(snap.mode, PowerMode::Standby);
    assert_eq!(snap.updated_at_ms, start_ms);
    assert_eq!(snap.next_cycle_at_ms, Some(start_ms + 300_000));
    assert_ne!(snap.boot_id.as_deref(), Some(old_boot.as_str()));
    snap.validate().unwrap();

    // Small 1-hour rollback also clamps next_cycle_at_ms; normal forward restart preserves it.
    far_future_clock.set_ms(start_ms + 3_600_000);
    let mut small_skew = RoverPowerController::new(
        "rover-kiwi",
        "rover-kiwi",
        "rover-kiwi/rover-kiwi-dataflow.yml",
        Arc::new(MockDoraCtl::new()),
        Arc::new(RecordingOutPruner::new()),
        PowerStateStore::new(&state_path),
        far_future_clock.clone(),
    );
    assert!(
        small_skew
            .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(600),
            })))
            .await
            .reply
            .accepted
    );
    far_future_clock.set_ms(start_ms);
    let rolled_back = RoverPowerController::new(
        "rover-kiwi",
        "rover-kiwi",
        "rover-kiwi/rover-kiwi-dataflow.yml",
        Arc::new(MockDoraCtl::new()),
        Arc::new(RecordingOutPruner::new()),
        PowerStateStore::new(&state_path),
        far_future_clock.clone(),
    );
    assert_eq!(rolled_back.snapshot().updated_at_ms, start_ms);
    assert_eq!(
        rolled_back.snapshot().next_cycle_at_ms,
        Some(start_ms + 600_000)
    );

    // Normal forward restart after 10 s preserves original persisted next_cycle_at_ms.
    let mut forward_rover = RoverPowerController::new(
        "rover-kiwi",
        "rover-kiwi",
        "rover-kiwi/rover-kiwi-dataflow.yml",
        Arc::new(MockDoraCtl::new()),
        Arc::new(RecordingOutPruner::new()),
        PowerStateStore::new(&state_path),
        far_future_clock.clone(),
    );
    assert!(
        forward_rover
            .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(600),
            })))
            .await
            .reply
            .accepted
    );
    let expected_next = forward_rover.snapshot().next_cycle_at_ms;
    far_future_clock.advance_secs(10);
    let normal_restart = RoverPowerController::new(
        "rover-kiwi",
        "rover-kiwi",
        "rover-kiwi/rover-kiwi-dataflow.yml",
        Arc::new(MockDoraCtl::new()),
        Arc::new(RecordingOutPruner::new()),
        PowerStateStore::new(&state_path),
        far_future_clock,
    );
    assert_eq!(normal_restart.snapshot().next_cycle_at_ms, expected_next);
}
