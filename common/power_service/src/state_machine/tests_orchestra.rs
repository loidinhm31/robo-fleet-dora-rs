use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use robo_rover_lib::types::{
    PowerAction, PowerBootMode, PowerCommandRequest, PowerMode, PowerReason, PowerReasonCode,
    PowerRole, PowerStateSnapshot, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS, POWER_PROTOCOL_VERSION,
};
use tempfile::TempDir;
use uuid::Uuid;

use crate::dora_ctl::mock::{MockCall, MockDoraCtl, MockFailureKind, MockOp};
use crate::persistence::{PersistedPowerState, PowerStateStore, PERSISTED_POWER_STATE_VERSION};

use super::mock_sink::MockRoverCommandSink;
use super::orchestra::OrchestraPowerCoordinator;
use super::types::{
    Clock, ManualClock, PowerEvent, RoverTransportError, ORCHESTRA_STT_NODE_ID,
    POWER_MODE_ACTIVE_JSON, POWER_MODE_STANDBY_JSON,
};

fn req_for(entity: &str, action: PowerAction) -> PowerCommandRequest {
    PowerCommandRequest {
        protocol_version: POWER_PROTOCOL_VERSION,
        request_id: Uuid::new_v4().to_string(),
        entity_id: entity.into(),
        reason: None,
        action,
    }
}

struct OrchHarness {
    _dir: TempDir,
    state_path: PathBuf,
    rovers: Vec<String>,
    ctl: Arc<MockDoraCtl>,
    sink: Arc<MockRoverCommandSink>,
    clock: Arc<ManualClock>,
    log: Arc<Mutex<Vec<String>>>,
    coord: OrchestraPowerCoordinator,
}

impl OrchHarness {
    fn new(rovers: &[&str]) -> Self {
        let dir = TempDir::new().unwrap();
        let state_path = dir.path().join("power-state.json");
        let log = Arc::new(Mutex::new(Vec::new()));
        let ctl = Arc::new(MockDoraCtl::new().with_log(Arc::clone(&log)));
        let sink = Arc::new(MockRoverCommandSink::new().with_log(Arc::clone(&log)));
        let clock = Arc::new(ManualClock::new(1_700_000_000_000));
        let managed: Vec<String> = rovers.iter().map(|s| (*s).to_string()).collect();
        let coord = OrchestraPowerCoordinator::new(
            "orchestra",
            managed.clone(),
            ctl.clone(),
            sink.clone(),
            PowerStateStore::new(&state_path),
            clock.clone(),
        );
        Self {
            _dir: dir,
            state_path,
            rovers: managed,
            ctl,
            sink,
            clock,
            log,
            coord,
        }
    }

    fn restart(&self) -> OrchestraPowerCoordinator {
        OrchestraPowerCoordinator::new(
            "orchestra",
            self.rovers.clone(),
            self.ctl.clone(),
            self.sink.clone(),
            PowerStateStore::new(&self.state_path),
            self.clock.clone(),
        )
    }
}

#[tokio::test]
async fn multi_rover_standby_stt_and_oq2_startup_boot_mode() {
    let mut h = OrchHarness::new(&["rover-kiwi", "rover-2"]);
    assert!(!h.coord.all_rovers_in_standby());
    assert_eq!(h.coord.startup_boot_mode(), PowerBootMode::Awake);
    assert!(h.coord.startup_dora_env().is_empty());

    // Put rover-kiwi into Standby -> rover-2 still Active, so STT MUST NOT sleep
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetStandby {
                cycle_interval_s: None,
            },
        )))
        .await;
    assert!(out.reply.accepted);
    assert!(!h.coord.all_rovers_in_standby());
    assert!(h.ctl.calls().is_empty());
    assert!(h.coord.startup_dora_env().is_empty());

    // Put rover-2 into Standby -> now ALL rovers Standby -> STT param_set "\"standby\""
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-2",
            PowerAction::SetStandby {
                cycle_interval_s: None,
            },
        )))
        .await;
    assert!(out.reply.accepted);
    assert!(h.coord.all_rovers_in_standby());
    assert_eq!(
        h.ctl.calls(),
        vec![MockCall::ParamSet {
            dataflow: "orchestra".into(),
            node: ORCHESTRA_STT_NODE_ID.into(),
            key: "power_mode".into(),
            json_value: POWER_MODE_STANDBY_JSON.into(),
        }]
    );

    // OQ2: Restart Orchestra with all rovers persisted Standby -> POWER_BOOT_MODE=standby
    let restarted = h.restart();
    assert!(restarted.all_rovers_in_standby());
    assert_eq!(restarted.startup_boot_mode(), PowerBootMode::Standby);
    assert_eq!(
        restarted.startup_dora_env(),
        vec![("POWER_BOOT_MODE", "standby")]
    );
    h.ctl.clear_calls();
    restarted.reconcile_running_orchestra_stt().await.unwrap();
    assert_eq!(h.ctl.calls().len(), 1);

    // Wake rover-kiwi -> STT param_set "\"active\"" and startup env becomes empty
    h.ctl.clear_calls();
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::Wake,
        )))
        .await;
    assert!(out.reply.accepted);
    assert!(out.cancel_cycle_timer);
    assert!(!h.coord.all_rovers_in_standby());
    assert!(h.coord.startup_dora_env().is_empty());
    assert_eq!(
        h.ctl.calls(),
        vec![MockCall::ParamSet {
            dataflow: "orchestra".into(),
            node: ORCHESTRA_STT_NODE_ID.into(),
            key: "power_mode".into(),
            json_value: POWER_MODE_ACTIVE_JSON.into(),
        }]
    );
}

#[tokio::test]
async fn f5_rover_state_reported_active_reconciles_from_all_source_modes() {
    for source_mode in [
        PowerMode::Standby,
        PowerMode::LightSleep,
        PowerMode::Unreachable,
        PowerMode::Error,
    ] {
        let mut h = OrchHarness::new(&["rover-kiwi"]);
        match source_mode {
            PowerMode::Standby => {
                h.coord
                    .handle_event_direct(PowerEvent::Command(req_for(
                        "rover-kiwi",
                        PowerAction::SetStandby {
                            cycle_interval_s: None,
                        },
                    )))
                    .await;
                assert!(h
                    .coord
                    .snapshot("rover-kiwi")
                    .unwrap()
                    .next_cycle_at_ms
                    .is_some());
            }
            PowerMode::LightSleep => {
                h.coord
                    .handle_event_direct(PowerEvent::Command(req_for(
                        "rover-kiwi",
                        PowerAction::SetLightSleep,
                    )))
                    .await;
            }
            PowerMode::Unreachable => {
                h.coord
                    .handle_event_direct(PowerEvent::RoverUnreachable {
                        entity_id: "rover-kiwi".into(),
                        detail: Some("lost zenoh".into()),
                    })
                    .await;
            }
            PowerMode::Error => {
                h.ctl
                    .fail_next(MockOp::ParamSet, MockFailureKind::Cli("stt fail".into()));
                h.coord
                    .handle_event_direct(PowerEvent::Command(req_for(
                        "rover-kiwi",
                        PowerAction::SetStandby {
                            cycle_interval_s: None,
                        },
                    )))
                    .await;
                assert_eq!(
                    h.coord.snapshot("rover-kiwi").unwrap().mode,
                    PowerMode::Error
                );
            }
            _ => unreachable!(),
        }

        h.ctl.clear_calls();
        h.clock.advance_secs(5);
        let out = h
            .coord
            .handle_event_direct(PowerEvent::RoverStateReported {
                snapshot: PowerStateSnapshot {
                    protocol_version: POWER_PROTOCOL_VERSION,
                    entity_id: "rover-kiwi".into(),
                    role: PowerRole::Rover,
                    mode: PowerMode::Active,
                    reason: PowerReason::PartitionAutoWake,
                    cycle_interval_s: 900,
                    next_cycle_at_ms: None,
                    active_cycle_id: None,
                    last_error: None,
                    updated_at_ms: h.clock.now_ms(),
                    boot_id: None,
                },
            })
            .await;

        assert!(out.reply.accepted, "failed for source_mode={source_mode:?}");
        assert!(out.state_changed);
        assert!(out.cancel_cycle_timer);
        let snap = h.coord.snapshot("rover-kiwi").unwrap();
        assert_eq!(snap.mode, PowerMode::Active);
        assert_eq!(snap.reason, PowerReason::PartitionAutoWake);
        assert_eq!(snap.next_cycle_at_ms, None);
        assert_eq!(snap.last_error, None);
        assert_eq!(
            h.ctl.calls(),
            vec![MockCall::ParamSet {
                dataflow: "orchestra".into(),
                node: ORCHESTRA_STT_NODE_ID.into(),
                key: "power_mode".into(),
                json_value: POWER_MODE_ACTIVE_JSON.into(),
            }]
        );
        assert_eq!(
            h.restart().snapshot("rover-kiwi").unwrap().mode,
            PowerMode::Active
        );
    }
}

#[tokio::test]
async fn cycle_tick_f6_reject_stays_standby_and_success_cycles_cleanly() {
    let mut h = OrchHarness::new(&["rover-kiwi"]);
    h.coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            },
        )))
        .await;

    // F6: Rover rejects StartCycleClip -> Orchestra stays Standby, records last_error, re-arms timer
    h.sink.reject_next(
        PowerReasonCode::DoraCliError,
        "start failed",
        Some(PowerMode::Standby),
    );
    h.clock.advance_secs(300);
    let out = h
        .coord
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-fail".into(),
            clip_seconds: 10,
        })
        .await;
    assert!(!out.reply.accepted);
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Standby
    );
    assert_eq!(
        h.coord
            .snapshot("rover-kiwi")
            .unwrap()
            .last_error
            .as_deref(),
        Some("start failed")
    );
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().next_cycle_at_ms,
        Some(1_700_000_300_000 + 300_000)
    );

    // F6: Transport timeout also keeps Standby and re-arms timer
    h.sink
        .fail_next(RoverTransportError::Timeout("zenoh timeout".into()));
    h.clock.advance_secs(300);
    let out = h
        .coord
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-to".into(),
            clip_seconds: 10,
        })
        .await;
    assert!(!out.reply.accepted);
    assert_eq!(out.reply.reason_code, Some(PowerReasonCode::Timeout));
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Standby
    );

    // Accepted CycleTick -> CycleClip -> CycleDone -> Standby
    let out = h
        .coord
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-ok".into(),
            clip_seconds: 10,
        })
        .await;
    assert!(out.reply.accepted);
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::CycleClip
    );
    assert_eq!(
        out.cycle_guard_deadline_ms,
        Some(1_700_000_600_000 + 60_000)
    );

    h.clock.advance_secs(10);
    let out = h
        .coord
        .handle_event_direct(PowerEvent::CycleDone {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-ok".into(),
            succeeded: true,
            detail: None,
        })
        .await;
    assert!(out.reply.accepted);
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Standby
    );
    assert_eq!(h.coord.snapshot("rover-kiwi").unwrap().last_error, None);

    // CycleClip + Wake -> Active + STT active
    h.coord
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-wake".into(),
            clip_seconds: 10,
        })
        .await;
    h.ctl.clear_calls();
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::Wake,
        )))
        .await;
    assert!(out.reply.accepted);
    assert!(out.cancel_cycle_timer);
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Active
    );
    assert_eq!(
        h.ctl.calls(),
        vec![MockCall::ParamSet {
            dataflow: "orchestra".into(),
            node: ORCHESTRA_STT_NODE_ID.into(),
            key: "power_mode".into(),
            json_value: POWER_MODE_ACTIVE_JSON.into(),
        }]
    );
}

#[tokio::test]
async fn interval_carryover_unreachable_and_rejection_restore() {
    let mut h = OrchHarness::new(&["rover-kiwi"]);

    // F9: SetCycleInterval in Active carried to Standby
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetCycleInterval {
                cycle_interval_s: 600,
            },
        )))
        .await;
    assert!(out.reply.accepted);
    h.coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetStandby {
                cycle_interval_s: None,
            },
        )))
        .await;
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().next_cycle_at_ms,
        Some(1_700_000_000_000 + 600_000)
    );

    // If Wake fails with non-Error rejection (BusyTransition), Orchestra restores Standby (not stuck Waking)
    h.sink.reject_next(
        PowerReasonCode::BusyTransition,
        "rover busy",
        Some(PowerMode::Standby),
    );
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::Wake,
        )))
        .await;
    assert!(!out.reply.accepted);
    assert_eq!(out.reply.reason_code, Some(PowerReasonCode::BusyTransition));
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Standby
    );

    // Transport failure -> Unreachable, recoverable via Wake
    h.sink
        .fail_next(RoverTransportError::Unreachable("zenoh down".into()));
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::Wake,
        )))
        .await;
    assert!(!out.reply.accepted);
    assert_eq!(
        out.reply.reason_code,
        Some(PowerReasonCode::RoverUnreachable)
    );
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Unreachable
    );

    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::Wake,
        )))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Active
    );

    // LightSleep -> Wake & LightSleep -> SetStandby & Standby -> SetCycleInterval & CycleTimeout
    assert!(
        h.coord
            .handle_event_direct(PowerEvent::Command(req_for(
                "rover-kiwi",
                PowerAction::SetLightSleep
            )))
            .await
            .reply
            .accepted
    );
    assert!(
        h.coord
            .handle_event_direct(PowerEvent::Command(req_for(
                "rover-kiwi",
                PowerAction::Wake
            )))
            .await
            .reply
            .accepted
    );
    assert!(
        h.coord
            .handle_event_direct(PowerEvent::Command(req_for(
                "rover-kiwi",
                PowerAction::SetLightSleep
            )))
            .await
            .reply
            .accepted
    );
    h.log.lock().unwrap().clear();
    assert!(
        h.coord
            .handle_event_direct(PowerEvent::Command(req_for(
                "rover-kiwi",
                PowerAction::SetStandby {
                    cycle_interval_s: None,
                },
            )))
            .await
            .reply
            .accepted
    );
    assert_eq!(
        *h.log.lock().unwrap(),
        vec![
            "zenoh:cmd rover-kiwi SetStandby { cycle_interval_s: None }",
            "ctl:param_set orchestra central-speech-recognizer power_mode \"standby\"",
        ]
    );
    assert!(
        h.coord
            .handle_event_direct(PowerEvent::Command(req_for(
                "rover-kiwi",
                PowerAction::SetCycleInterval {
                    cycle_interval_s: 500,
                },
            )))
            .await
            .reply
            .accepted
    );
    assert!(
        h.coord
            .handle_event_direct(PowerEvent::CycleTick {
                entity_id: "rover-kiwi".into(),
                cycle_id: "cyc-orch-to".into(),
                clip_seconds: 10,
            })
            .await
            .reply
            .accepted
    );
    let to_out = h
        .coord
        .handle_event_direct(PowerEvent::CycleTimeout {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-orch-to".into(),
        })
        .await;
    assert!(to_out.reply.accepted);
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Standby
    );

    // Invalid intervals rejected on Orchestra too
    for bad in [299, 86_401] {
        let out = h
            .coord
            .handle_event_direct(PowerEvent::Command(req_for(
                "rover-kiwi",
                PowerAction::SetCycleInterval {
                    cycle_interval_s: bad,
                },
            )))
            .await;
        assert!(!out.reply.accepted);
        assert_eq!(
            out.reply.reason_code,
            Some(PowerReasonCode::InvalidInterval)
        );
    }
}

#[tokio::test]
async fn w1_standby_set_standby_interval_honors_rover_rejection_and_preserves_last_error() {
    let mut h = OrchHarness::new(&["rover-kiwi"]);
    h.coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            },
        )))
        .await;

    // Seed a non-fatal cycle failure last_error in Standby
    h.sink.reject_next(
        PowerReasonCode::DoraCliError,
        "prev cycle err",
        Some(PowerMode::Standby),
    );
    h.coord
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-err".into(),
            clip_seconds: 10,
        })
        .await;
    let prev_next = h.coord.snapshot("rover-kiwi").unwrap().next_cycle_at_ms;

    // Non-Error rejection on SetStandby{Some(600)} must NOT mutate interval or next_cycle_at_ms
    h.sink.reject_next(
        PowerReasonCode::BusyTransition,
        "rover busy",
        Some(PowerMode::Standby),
    );
    let rej = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetStandby {
                cycle_interval_s: Some(600),
            },
        )))
        .await;
    assert!(!rej.reply.accepted);
    assert_eq!(rej.reply.reason_code, Some(PowerReasonCode::BusyTransition));
    assert!(!rej.state_changed);
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().cycle_interval_s,
        300
    );
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().next_cycle_at_ms,
        prev_next
    );

    // Accepted SetStandby{Some(600)} updates interval & next_cycle_at_ms while preserving last_error
    h.clock.advance_secs(10);
    let ok = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetStandby {
                cycle_interval_s: Some(600),
            },
        )))
        .await;
    assert!(ok.reply.accepted);
    assert_eq!(ok.reply.reason_code, Some(PowerReasonCode::AlreadyInState));
    assert!(ok.state_changed);
    let snap = h.coord.snapshot("rover-kiwi").unwrap();
    assert_eq!(snap.cycle_interval_s, 600);
    assert_eq!(snap.next_cycle_at_ms, Some(1_700_000_010_000 + 600_000));
    assert_eq!(snap.last_error.as_deref(), Some("prev cycle err"));

    // Error rejection on SetStandby{Some(720)} mirrors Rover Error state
    h.sink.reject_next(
        PowerReasonCode::DoraCliError,
        "rover exploded",
        Some(PowerMode::Error),
    );
    let err_out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetStandby {
                cycle_interval_s: Some(720),
            },
        )))
        .await;
    assert!(!err_out.reply.accepted);
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Error
    );
    assert!(err_out.cancel_cycle_timer);
}

#[tokio::test]
async fn w4_stop_to_standby_echoes_caller_request_id() {
    let mut h = OrchHarness::new(&["rover-kiwi"]);
    h.coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            },
        )))
        .await;
    h.coord
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-stop-id".into(),
            clip_seconds: 10,
        })
        .await;

    let mut stop_req = req_for("rover-kiwi", PowerAction::StopToStandby);
    let expected_id = stop_req.request_id.clone();
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(stop_req.clone()))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(out.reply.request_id, expected_id);
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Standby
    );

    // Already in Standby -> echoes new caller request_id
    stop_req.request_id = Uuid::new_v4().to_string();
    let expected_id2 = stop_req.request_id.clone();
    let out2 = h
        .coord
        .handle_event_direct(PowerEvent::Command(stop_req))
        .await;
    assert!(out2.reply.accepted);
    assert_eq!(out2.reply.request_id, expected_id2);
}

#[tokio::test]
async fn w7_error_and_unreachable_recovery_paths() {
    let mut h = OrchHarness::new(&["rover-kiwi"]);

    // Error -> Wake -> Active (with ErrorRecovery reason & STT active)
    h.sink.reject_next(
        PowerReasonCode::DoraCliError,
        "boom",
        Some(PowerMode::Error),
    );
    h.coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetLightSleep,
        )))
        .await;
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Error
    );

    h.ctl.clear_calls();
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::Wake,
        )))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Active
    );
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().reason,
        PowerReason::ErrorRecovery
    );
    assert_eq!(h.coord.snapshot("rover-kiwi").unwrap().last_error, None);
    assert_eq!(
        h.ctl.calls(),
        vec![MockCall::ParamSet {
            dataflow: "orchestra".into(),
            node: ORCHESTRA_STT_NODE_ID.into(),
            key: "power_mode".into(),
            json_value: POWER_MODE_ACTIVE_JSON.into(),
        }]
    );

    // Error -> SetStandby -> Standby (with ErrorRecovery reason & STT standby)
    h.sink.reject_next(
        PowerReasonCode::DoraCliError,
        "boom2",
        Some(PowerMode::Error),
    );
    h.coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetLightSleep,
        )))
        .await;
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Error
    );
    h.ctl.clear_calls();
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetStandby {
                cycle_interval_s: Some(450),
            },
        )))
        .await;
    assert!(out.reply.accepted);
    let snap = h.coord.snapshot("rover-kiwi").unwrap();
    assert_eq!(snap.mode, PowerMode::Standby);
    assert_eq!(snap.reason, PowerReason::ErrorRecovery);
    assert_eq!(snap.cycle_interval_s, 450);
    assert_eq!(snap.last_error, None);
    assert_eq!(
        h.ctl.calls(),
        vec![MockCall::ParamSet {
            dataflow: "orchestra".into(),
            node: ORCHESTRA_STT_NODE_ID.into(),
            key: "power_mode".into(),
            json_value: POWER_MODE_STANDBY_JSON.into(),
        }]
    );

    // Unreachable -> SetStandby -> Standby
    h.coord
        .handle_event_direct(PowerEvent::RoverUnreachable {
            entity_id: "rover-kiwi".into(),
            detail: Some("lost".into()),
        })
        .await;
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Unreachable
    );
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetStandby {
                cycle_interval_s: None,
            },
        )))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::Standby
    );
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().reason,
        PowerReason::ErrorRecovery
    );
}

#[tokio::test]
async fn w7_idempotency_busy_rejections_and_light_sleep_interval() {
    let mut h = OrchHarness::new(&["rover-kiwi"]);

    // Active + Wake -> AlreadyInState, no-op
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::Wake,
        )))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(out.reply.reason_code, Some(PowerReasonCode::AlreadyInState));
    assert!(!out.state_changed);
    assert!(h.sink.calls().is_empty());

    // LightSleep + SetLightSleep -> AlreadyInState, no-op
    h.coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetLightSleep,
        )))
        .await;
    h.sink.clear_calls();
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetLightSleep,
        )))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(out.reply.reason_code, Some(PowerReasonCode::AlreadyInState));
    assert!(!out.state_changed);
    assert!(h.sink.calls().is_empty());

    // LightSleep + SetCycleInterval(540) carried into next Standby
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetCycleInterval {
                cycle_interval_s: 540,
            },
        )))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().mode,
        PowerMode::LightSleep
    );
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().cycle_interval_s,
        540
    );
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().next_cycle_at_ms,
        None
    );

    h.coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetStandby {
                cycle_interval_s: None,
            },
        )))
        .await;
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().next_cycle_at_ms,
        Some(1_700_000_000_000 + 540_000)
    );

    // Standby + SetStandby(None) -> AlreadyInState, no-op
    h.sink.clear_calls();
    let out = h
        .coord
        .handle_event_direct(PowerEvent::Command(req_for(
            "rover-kiwi",
            PowerAction::SetStandby {
                cycle_interval_s: None,
            },
        )))
        .await;
    assert!(out.reply.accepted);
    assert_eq!(out.reply.reason_code, Some(PowerReasonCode::AlreadyInState));
    assert!(!out.state_changed);
    assert!(h.sink.calls().is_empty());

    // CycleClip BusyTransition rejections & duplicate CycleTick idempotency
    h.coord
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-busy".into(),
            clip_seconds: 10,
        })
        .await;
    let dup = h
        .coord
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-busy".into(),
            clip_seconds: 10,
        })
        .await;
    assert!(dup.reply.accepted);
    assert_eq!(dup.reply.reason_code, Some(PowerReasonCode::AlreadyInState));

    for action in [
        PowerAction::SetLightSleep,
        PowerAction::SetStandby {
            cycle_interval_s: None,
        },
        PowerAction::SetCycleInterval {
            cycle_interval_s: 600,
        },
        PowerAction::StartCycleClip {
            cycle_id: "cyc-other".into(),
            clip_seconds: 10,
        },
    ] {
        let out = h
            .coord
            .handle_event_direct(PowerEvent::Command(req_for("rover-kiwi", action)))
            .await;
        assert!(!out.reply.accepted);
        assert_eq!(out.reply.reason_code, Some(PowerReasonCode::BusyTransition));
    }

    // Waking BusyTransition rejections
    h.coord
        .mutate_rover_for_test("rover-kiwi", |s| s.mode = PowerMode::Waking);
    for action in [
        PowerAction::SetLightSleep,
        PowerAction::SetStandby {
            cycle_interval_s: None,
        },
        PowerAction::Wake,
        PowerAction::SetCycleInterval {
            cycle_interval_s: 600,
        },
        PowerAction::StartCycleClip {
            cycle_id: "cyc-w".into(),
            clip_seconds: 10,
        },
        PowerAction::StopToStandby,
    ] {
        let out = h
            .coord
            .handle_event_direct(PowerEvent::Command(req_for("rover-kiwi", action)))
            .await;
        assert!(!out.reply.accepted);
        assert_eq!(out.reply.reason_code, Some(PowerReasonCode::BusyTransition));
    }
}

#[tokio::test]
async fn w6_and_clock_skew_reconcile_and_cycle_id_cap() {
    // Suggestion 3: Unreachable + RoverStateReported(Standby) uses Orchestra clock, not rover's skewed next_cycle_at_ms
    let mut h = OrchHarness::new(&["rover-kiwi"]);
    h.coord
        .handle_event_direct(PowerEvent::RoverUnreachable {
            entity_id: "rover-kiwi".into(),
            detail: Some("lost".into()),
        })
        .await;
    h.clock.set_ms(1_700_000_050_000);
    let out = h
        .coord
        .handle_event_direct(PowerEvent::RoverStateReported {
            snapshot: PowerStateSnapshot {
                protocol_version: POWER_PROTOCOL_VERSION,
                entity_id: "rover-kiwi".into(),
                role: PowerRole::Rover,
                mode: PowerMode::Standby,
                reason: PowerReason::Manual,
                cycle_interval_s: 900,
                next_cycle_at_ms: Some(9_999_999_999_999),
                active_cycle_id: None,
                last_error: None,
                updated_at_ms: 1_700_000_050_000 + 3_600_000,
                boot_id: None,
            },
        })
        .await;
    assert!(out.reply.accepted);
    assert_eq!(
        h.coord.snapshot("rover-kiwi").unwrap().next_cycle_at_ms,
        Some(1_700_000_050_000 + 900_000)
    );

    // Overlong CycleTick cycle_id rejected
    let bad = h
        .coord
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "c".repeat(129),
            clip_seconds: 10,
        })
        .await;
    assert!(!bad.reply.accepted);
    assert_eq!(bad.reply.reason_code, Some(PowerReasonCode::InvalidRequest));

    // W6: tampered disk snapshot normalized on Orchestra startup
    let dir = TempDir::new().unwrap();
    let state_path = dir.path().join("orch-tampered.json");
    let mut persisted = PersistedPowerState {
        version: PERSISTED_POWER_STATE_VERSION,
        rovers: Default::default(),
    };
    persisted.rovers.insert(
        "rover-kiwi".into(),
        PowerStateSnapshot {
            protocol_version: 7,
            entity_id: "spoofed".into(),
            role: PowerRole::Rover,
            mode: PowerMode::Standby,
            reason: PowerReason::Manual,
            cycle_interval_s: 999_999,
            next_cycle_at_ms: None,
            active_cycle_id: Some("bad".into()),
            last_error: None,
            updated_at_ms: 10,
            boot_id: None,
        },
    );
    let store = PowerStateStore::new(&state_path);
    store.save(&persisted).unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_100_000));
    let coord = OrchestraPowerCoordinator::new(
        "orchestra",
        vec!["rover-kiwi".into()],
        Arc::new(MockDoraCtl::new()),
        Arc::new(MockRoverCommandSink::new()),
        store,
        clock,
    );
    let snap = coord.snapshot("rover-kiwi").unwrap();
    assert_eq!(snap.protocol_version, POWER_PROTOCOL_VERSION);
    assert_eq!(snap.entity_id, "rover-kiwi");
    assert_eq!(snap.role, PowerRole::Orchestra);
    assert_eq!(snap.cycle_interval_s, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS);
    assert_eq!(snap.active_cycle_id, None);
    assert_eq!(
        snap.next_cycle_at_ms,
        Some(1_700_000_100_000 + DEFAULT_STANDBY_CYCLE_INTERVAL_SECS * 1_000)
    );
    snap.validate().unwrap();
}
