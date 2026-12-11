//! Orchestra reconciliation of Rover-reported state: lost replies and Rover clock faults.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use robo_rover_lib::types::{
    PowerAction, PowerCommandReply, PowerCommandRequest, PowerMode, PowerReason, PowerReasonCode,
    PowerRole, PowerStateSnapshot, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS, POWER_PROTOCOL_VERSION,
};
use tempfile::TempDir;
use uuid::Uuid;

use crate::dora_ctl::mock::{MockCall, MockDoraCtl, MockFailureKind, MockOp};
use crate::persistence::{PersistedPowerState, PowerStateStore, PERSISTED_POWER_STATE_VERSION};
use crate::pruner::RecordingOutPruner;

use super::actor::{PowerActor, PowerActorHandle};
use super::mock_sink::MockRoverCommandSink;
use super::orchestra::OrchestraPowerCoordinator;
use super::rover::RoverPowerController;
use super::types::{
    Clock, ManualClock, PowerEvent, RoverCommandSink, RoverTransportError, ORCHESTRA_STT_NODE_ID,
    POWER_MODE_STANDBY_JSON,
};

const START_MS: u64 = 1_700_000_000_000;

fn req(action: PowerAction) -> PowerCommandRequest {
    PowerCommandRequest {
        protocol_version: POWER_PROTOCOL_VERSION,
        request_id: Uuid::new_v4().to_string(),
        entity_id: "rover-kiwi".into(),
        reason: None,
        action,
    }
}

fn new_rover(state_file: &Path, clock: Arc<ManualClock>) -> RoverPowerController {
    RoverPowerController::new(
        "rover-kiwi",
        "rover-kiwi",
        "rover-kiwi/rover-kiwi-dataflow.yml",
        Arc::new(MockDoraCtl::new()),
        Arc::new(RecordingOutPruner::new()),
        PowerStateStore::new(state_file),
        clock,
    )
}

/// Delivers commands to a real Rover actor but can lose the reply on the way back.
struct LostReplySink {
    rover: PowerActorHandle,
    lose_next: AtomicBool,
}

#[async_trait]
impl RoverCommandSink for LostReplySink {
    async fn send_command(&self, req: &PowerCommandRequest) -> eyre::Result<PowerCommandReply> {
        let reply = self.rover.command(req.clone()).await?;
        if self.lose_next.swap(false, Ordering::SeqCst) {
            return Err(RoverTransportError::Timeout("reply lost".into()).into());
        }
        Ok(reply)
    }
}

fn spawn_orchestra(
    state_file: &Path,
    sink: Arc<dyn RoverCommandSink>,
    clock: Arc<ManualClock>,
) -> PowerActorHandle {
    spawn_orchestra_with_ctl(state_file, sink, clock, Arc::new(MockDoraCtl::new()))
}

fn spawn_orchestra_with_ctl(
    state_file: &Path,
    sink: Arc<dyn RoverCommandSink>,
    clock: Arc<ManualClock>,
    ctl: Arc<MockDoraCtl>,
) -> PowerActorHandle {
    PowerActor::spawn(OrchestraPowerCoordinator::new(
        "orchestra",
        vec!["rover-kiwi".into()],
        ctl,
        sink,
        PowerStateStore::new(state_file),
        clock,
    ))
}

#[tokio::test]
async fn lost_reply_followed_by_older_heartbeat_still_converges_on_rover_low_power_mode() {
    let standby = || PowerAction::SetStandby {
        cycle_interval_s: Some(300),
    };
    // (earlier successful command, command whose reply is lost, mode the rover really ends in)
    let cases = [
        (None, standby(), PowerMode::Standby),
        (None, PowerAction::SetLightSleep, PowerMode::LightSleep),
        (
            Some(PowerAction::SetLightSleep),
            standby(),
            PowerMode::Standby,
        ),
    ];
    for (earlier, lost, rover_mode) in cases {
        let dir = TempDir::new().unwrap();
        let clock = Arc::new(ManualClock::new(START_MS));
        let rover = PowerActor::spawn(new_rover(&dir.path().join("rover.json"), clock.clone()));
        let sink = Arc::new(LostReplySink {
            rover: rover.clone(),
            lose_next: AtomicBool::new(false),
        });
        let ctl = Arc::new(MockDoraCtl::new());
        let orch = spawn_orchestra_with_ctl(
            &dir.path().join("orch.json"),
            sink.clone(),
            clock,
            ctl.clone(),
        );

        if let Some(action) = earlier {
            assert!(orch.command(req(action)).await.unwrap().accepted);
        }
        let older_heartbeat = rover.latest_snapshot();

        sink.lose_next.store(true, Ordering::SeqCst);
        assert!(!orch.command(req(lost)).await.unwrap().accepted);
        assert_eq!(orch.latest_snapshot().mode, PowerMode::Unreachable);
        assert_eq!(rover.latest_snapshot().mode, rover_mode);

        // Heartbeat sent before the command but processed after it timed out.
        orch.report_rover_state(older_heartbeat).await.unwrap();
        // Next heartbeat carries what the rover actually did.
        orch.report_rover_state(rover.latest_snapshot())
            .await
            .unwrap();
        let adopted = orch.latest_snapshot();
        assert_eq!(adopted.mode, rover_mode);

        let in_standby = rover_mode == PowerMode::Standby;
        let stt_put_to_standby = ctl.calls().iter().any(|call| {
            matches!(call, MockCall::ParamSet { json_value, .. } if json_value == POWER_MODE_STANDBY_JSON)
        });
        assert_eq!(stt_put_to_standby, in_standby);
        if in_standby {
            assert_eq!(adopted.cycle_interval_s, 300);
            assert_eq!(adopted.next_cycle_at_ms, Some(START_MS + 300_000));
        }
    }
}

#[tokio::test]
async fn lost_interval_change_in_standby_is_adopted_from_the_next_rover_report() {
    let dir = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(START_MS));
    let rover = PowerActor::spawn(new_rover(&dir.path().join("rover.json"), clock.clone()));
    let sink = direct_sink(&rover);
    let orch = spawn_orchestra(&dir.path().join("orch.json"), sink.clone(), clock);
    let standby = PowerAction::SetStandby {
        cycle_interval_s: Some(300),
    };
    assert!(orch.command(req(standby)).await.unwrap().accepted);
    let older_heartbeat = rover.latest_snapshot();

    sink.lose_next.store(true, Ordering::SeqCst);
    let change = PowerAction::SetCycleInterval {
        cycle_interval_s: 600,
    };
    assert!(!orch.command(req(change)).await.unwrap().accepted);
    orch.report_rover_state(older_heartbeat).await.unwrap();
    assert_eq!(orch.latest_snapshot().cycle_interval_s, 300);

    let outcome = orch
        .report_rover_state(rover.latest_snapshot())
        .await
        .unwrap();

    assert!(outcome.state_changed);
    let adopted = orch.latest_snapshot();
    assert_eq!(adopted.mode, PowerMode::Standby);
    assert_eq!(adopted.cycle_interval_s, 600);
    assert_eq!(adopted.next_cycle_at_ms, Some(START_MS + 600_000));
}

fn direct_sink(rover: &PowerActorHandle) -> Arc<LostReplySink> {
    Arc::new(LostReplySink {
        rover: rover.clone(),
        lose_next: AtomicBool::new(false),
    })
}

#[tokio::test]
async fn rover_restarted_without_saved_state_and_with_clock_behind_is_still_heard() {
    let dir = TempDir::new().unwrap();
    let mut clock = Arc::new(ManualClock::new(START_MS));
    let rover = PowerActor::spawn(new_rover(&dir.path().join("rover.json"), clock.clone()));
    let orch = spawn_orchestra(
        &dir.path().join("orch.json"),
        direct_sink(&rover),
        clock.clone(),
    );
    let standby = PowerAction::SetStandby {
        cycle_interval_s: Some(300),
    };
    assert!(orch.command(req(standby)).await.unwrap().accepted);

    // Advance Orchestra past ACTIVE_BOOT_STALE_MS (65 s) so the old boot is stale, while the
    // restarted Rover's clock is 1 hour behind.
    clock.advance_secs(70);
    let _ = &mut clock;
    let behind = Arc::new(ManualClock::new(START_MS - 3_600_000));
    let restarted = new_rover(&dir.path().join("fresh-rover.json"), behind);
    let outcome = orch
        .report_rover_state(restarted.snapshot().clone())
        .await
        .unwrap();

    assert!(outcome.state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Active);
}

#[tokio::test]
async fn rover_restarted_after_correcting_a_far_ahead_clock_is_heard() {
    let dir = TempDir::new().unwrap();
    let rover_file = dir.path().join("rover.json");
    let rover_clock = Arc::new(ManualClock::new(START_MS + 30 * 86_400_000));
    let rover = PowerActor::spawn(new_rover(&rover_file, rover_clock.clone()));
    let standby = PowerAction::SetStandby {
        cycle_interval_s: Some(300),
    };
    assert!(rover.command(req(standby)).await.unwrap().accepted);

    rover_clock.set_ms(START_MS);
    let restarted = new_rover(&rover_file, rover_clock);
    let orch = spawn_orchestra(
        &dir.path().join("orch.json"),
        direct_sink(&rover),
        Arc::new(ManualClock::new(START_MS)),
    );
    let outcome = orch
        .report_rover_state(restarted.snapshot().clone())
        .await
        .unwrap();

    assert!(outcome.state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Standby);
}

fn rover_report(
    entity_id: &str,
    mode: PowerMode,
    cycle_interval_s: u64,
    updated_at_ms: u64,
    boot_id: Option<String>,
) -> PowerStateSnapshot {
    PowerStateSnapshot {
        protocol_version: POWER_PROTOCOL_VERSION,
        entity_id: entity_id.into(),
        role: PowerRole::Rover,
        mode,
        reason: PowerReason::Manual,
        cycle_interval_s,
        next_cycle_at_ms: None,
        active_cycle_id: None,
        last_error: None,
        updated_at_ms,
        boot_id,
    }
}

#[tokio::test]
async fn lost_interval_change_in_active_and_light_sleep_converges_and_carries_to_standby() {
    for (initial_action, expected_mode) in [
        (None, PowerMode::Active),
        (Some(PowerAction::SetLightSleep), PowerMode::LightSleep),
    ] {
        // Case A: older heartbeat arrives first (recovering Unreachable -> expected_mode with old 900s),
        // then same-mode report carries new 300s interval -> Orchestra must adopt 300s.
        let dir = TempDir::new().unwrap();
        let clock = Arc::new(ManualClock::new(START_MS));
        let rover = PowerActor::spawn(new_rover(&dir.path().join("rover.json"), clock.clone()));
        let sink = direct_sink(&rover);
        let orch = spawn_orchestra(&dir.path().join("orch.json"), sink.clone(), clock.clone());

        if let Some(action) = initial_action.clone() {
            assert!(orch.command(req(action)).await.unwrap().accepted);
        }
        let older_heartbeat = rover.latest_snapshot();

        clock.advance_secs(5);
        sink.lose_next.store(true, Ordering::SeqCst);
        let lost = orch
            .command(req(PowerAction::SetCycleInterval {
                cycle_interval_s: 300,
            }))
            .await
            .unwrap();
        assert!(!lost.accepted);
        assert_eq!(orch.latest_snapshot().mode, PowerMode::Unreachable);
        assert_eq!(rover.latest_snapshot().cycle_interval_s, 300);

        orch.report_rover_state(older_heartbeat).await.unwrap();
        assert_eq!(orch.latest_snapshot().mode, expected_mode);
        assert_eq!(orch.latest_snapshot().cycle_interval_s, 900);

        let converged = orch
            .report_rover_state(rover.latest_snapshot())
            .await
            .unwrap();
        assert!(
            converged.state_changed,
            "interval-only report in {expected_mode:?} must commit state change"
        );
        assert_eq!(orch.latest_snapshot().mode, expected_mode);
        assert_eq!(orch.latest_snapshot().cycle_interval_s, 300);

        let standby = orch
            .command(req(PowerAction::SetStandby {
                cycle_interval_s: None,
            }))
            .await
            .unwrap();
        assert!(standby.accepted);
        let snap = orch.latest_snapshot();
        assert_eq!(snap.mode, PowerMode::Standby);
        assert_eq!(snap.cycle_interval_s, 300);
        assert_eq!(snap.next_cycle_at_ms, Some(clock.now_ms() + 300_000));

        // Case B: direct recovery from Unreachable into Active/LightSleep also adopts interval.
        let dir_b = TempDir::new().unwrap();
        let clock_b = Arc::new(ManualClock::new(START_MS));
        let rover_b =
            PowerActor::spawn(new_rover(&dir_b.path().join("rover.json"), clock_b.clone()));
        let sink_b = direct_sink(&rover_b);
        let orch_b = spawn_orchestra(
            &dir_b.path().join("orch.json"),
            sink_b.clone(),
            clock_b.clone(),
        );
        if let Some(action) = initial_action {
            assert!(orch_b.command(req(action)).await.unwrap().accepted);
        }
        clock_b.advance_secs(5);
        sink_b.lose_next.store(true, Ordering::SeqCst);
        assert!(
            !orch_b
                .command(req(PowerAction::SetCycleInterval {
                    cycle_interval_s: 360,
                }))
                .await
                .unwrap()
                .accepted
        );
        assert_eq!(orch_b.latest_snapshot().mode, PowerMode::Unreachable);
        let recovered = orch_b
            .report_rover_state(rover_b.latest_snapshot())
            .await
            .unwrap();
        assert!(recovered.state_changed);
        assert_eq!(orch_b.latest_snapshot().mode, expected_mode);
        assert_eq!(orch_b.latest_snapshot().cycle_interval_s, 360);
    }
}

#[tokio::test]
async fn interval_only_update_in_active_and_light_sleep_preserves_last_error() {
    for mode in [PowerMode::Active, PowerMode::LightSleep] {
        let dir = TempDir::new().unwrap();
        let clock = Arc::new(ManualClock::new(START_MS));
        let mut coord = OrchestraPowerCoordinator::new(
            "orchestra",
            vec!["rover-kiwi".into()],
            Arc::new(MockDoraCtl::new()),
            Arc::new(MockRoverCommandSink::new()),
            PowerStateStore::new(dir.path().join("orch.json")),
            clock.clone(),
        );
        if mode == PowerMode::LightSleep {
            assert!(
                coord
                    .handle_event_direct(PowerEvent::Command(req(PowerAction::SetLightSleep)))
                    .await
                    .reply
                    .accepted
            );
        }
        coord.mutate_rover_for_test("rover-kiwi", |s| {
            s.last_error = Some("standing err".into());
        });

        clock.advance_secs(5);
        let out = coord
            .handle_event_direct(PowerEvent::RoverStateReported {
                snapshot: rover_report("rover-kiwi", mode, 420, clock.now_ms(), None),
            })
            .await;
        assert!(out.state_changed);
        let snap = coord.snapshot("rover-kiwi").unwrap();
        assert_eq!(snap.mode, mode);
        assert_eq!(snap.cycle_interval_s, 420);
        assert_eq!(snap.last_error.as_deref(), Some("standing err"));
    }
}

#[tokio::test]
async fn set_standby_without_interval_and_cycle_finish_adopt_interval_from_rover_reply() {
    // Part 1: cmd_standby without interval adopts reply.snapshot.cycle_interval_s.
    let dir = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(START_MS));
    let rover = PowerActor::spawn(new_rover(&dir.path().join("rover.json"), clock.clone()));
    let orch = spawn_orchestra(
        &dir.path().join("orch.json"),
        direct_sink(&rover),
        clock.clone(),
    );

    assert!(
        rover
            .command(req(PowerAction::SetCycleInterval {
                cycle_interval_s: 360,
            }))
            .await
            .unwrap()
            .accepted
    );
    assert_eq!(orch.latest_snapshot().cycle_interval_s, 900);

    let standby_reply = orch
        .command(req(PowerAction::SetStandby {
            cycle_interval_s: None,
        }))
        .await
        .unwrap();
    assert!(standby_reply.accepted);
    let snap = orch.latest_snapshot();
    assert_eq!(snap.mode, PowerMode::Standby);
    assert_eq!(snap.cycle_interval_s, 360);
    assert_eq!(snap.next_cycle_at_ms, Some(clock.now_ms() + 360_000));

    // Part 2: finish_cycle adopts reply.snapshot.cycle_interval_s on StopToStandby.
    let dir2 = TempDir::new().unwrap();
    let clock2 = Arc::new(ManualClock::new(START_MS));
    let rover2 = PowerActor::spawn(new_rover(&dir2.path().join("rover.json"), clock2.clone()));
    assert!(
        rover2
            .command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(480),
            }))
            .await
            .unwrap()
            .accepted
    );

    // Orchestra restored with stale interval 900 while Rover really has 480.
    let orch_path = dir2.path().join("orch.json");
    let mut persisted = PersistedPowerState {
        version: PERSISTED_POWER_STATE_VERSION,
        rovers: Default::default(),
    };
    persisted.rovers.insert(
        "rover-kiwi".into(),
        PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".into(),
            role: PowerRole::Orchestra,
            mode: PowerMode::Standby,
            reason: PowerReason::Manual,
            cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: Some(START_MS + 900_000),
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: START_MS,
            boot_id: None,
        },
    );
    PowerStateStore::new(&orch_path).save(&persisted).unwrap();
    let orch2 = spawn_orchestra(&orch_path, direct_sink(&rover2), clock2.clone());
    assert_eq!(orch2.latest_snapshot().cycle_interval_s, 900);

    assert!(
        orch2
            .cycle_tick("rover-kiwi", "cyc-adopt", 10)
            .await
            .unwrap()
            .reply
            .accepted
    );
    clock2.advance_secs(10);
    let done = orch2
        .cycle_done("rover-kiwi", "cyc-adopt", true, None)
        .await
        .unwrap();
    assert!(done.reply.accepted);
    let snap2 = orch2.latest_snapshot();
    assert_eq!(snap2.mode, PowerMode::Standby);
    assert_eq!(snap2.cycle_interval_s, 480);
    assert_eq!(snap2.next_cycle_at_ms, Some(clock2.now_ms() + 480_000));
}

#[tokio::test]
async fn late_report_from_retired_boot_id_is_ignored_in_both_directions() {
    // Direction 1: old Standby report (boot B1) arrives after new Active boot (B2, even with older clock).
    {
        let dir = TempDir::new().unwrap();
        let clock = Arc::new(ManualClock::new(START_MS));
        let rover1 = PowerActor::spawn(new_rover(&dir.path().join("rover1.json"), clock.clone()));
        let ctl = Arc::new(MockDoraCtl::new());
        let orch = spawn_orchestra_with_ctl(
            &dir.path().join("orch.json"),
            direct_sink(&rover1),
            clock.clone(),
            ctl.clone(),
        );

        assert!(
            orch.command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            }))
            .await
            .unwrap()
            .accepted
        );
        let old_standby = rover1.latest_snapshot();
        let b1 = old_standby.boot_id.clone().expect("rover1 boot_id");

        // Rover restarts fresh as B2 in Active with an older timestamp after B1 goes silent;
        // Orchestra accepts B2 and retires B1.
        clock.advance_secs(70);
        let behind_clock = Arc::new(ManualClock::new(START_MS - 60_000));
        let rover2 = new_rover(&dir.path().join("rover2.json"), behind_clock);
        let b2_snap = rover2.snapshot().clone();
        let b2 = b2_snap.boot_id.clone().expect("rover2 boot_id");
        assert_ne!(b1, b2);

        let wake_out = orch.report_rover_state(b2_snap.clone()).await.unwrap();
        assert!(wake_out.state_changed);
        assert_eq!(orch.latest_snapshot().mode, PowerMode::Active);

        ctl.clear_calls();
        let late_out = orch.report_rover_state(old_standby).await.unwrap();
        assert!(!late_out.state_changed);
        assert_eq!(orch.latest_snapshot().mode, PowerMode::Active);
        assert!(
            ctl.calls().is_empty(),
            "retired boot_id must not trigger STT call"
        );

        // Watermark remains on B2: a strictly older B2 timestamp is still dropped as stale.
        let mut older_b2 = b2_snap;
        older_b2.mode = PowerMode::Standby;
        older_b2.updated_at_ms -= 1_000;
        let stale_b2 = orch.report_rover_state(older_b2).await.unwrap();
        assert!(!stale_b2.state_changed);
        assert_eq!(orch.latest_snapshot().mode, PowerMode::Active);
    }

    // Direction 2: old Active report (boot B1) arrives after new Standby boot (B2).
    {
        let dir = TempDir::new().unwrap();
        let clock = Arc::new(ManualClock::new(START_MS));
        let rover1 = PowerActor::spawn(new_rover(&dir.path().join("rover1.json"), clock.clone()));
        let ctl = Arc::new(MockDoraCtl::new());
        let orch = spawn_orchestra_with_ctl(
            &dir.path().join("orch.json"),
            direct_sink(&rover1),
            clock.clone(),
            ctl.clone(),
        );
        let old_active = rover1.latest_snapshot();
        orch.report_rover_state(old_active.clone()).await.unwrap();

        clock.advance_secs(70);
        let behind_clock = Arc::new(ManualClock::new(START_MS - 60_000));
        let rover2 = PowerActor::spawn(new_rover(&dir.path().join("rover2.json"), behind_clock));
        assert!(
            rover2
                .command(req(PowerAction::SetStandby {
                    cycle_interval_s: Some(300),
                }))
                .await
                .unwrap()
                .accepted
        );
        let b2_standby = rover2.latest_snapshot();
        assert_ne!(old_active.boot_id, b2_standby.boot_id);

        let sb_out = orch.report_rover_state(b2_standby).await.unwrap();
        assert!(sb_out.state_changed);
        assert_eq!(orch.latest_snapshot().mode, PowerMode::Standby);

        ctl.clear_calls();
        let late_out = orch.report_rover_state(old_active).await.unwrap();
        assert!(!late_out.state_changed);
        assert_eq!(orch.latest_snapshot().mode, PowerMode::Standby);
        assert!(
            ctl.calls().is_empty(),
            "retired boot_id must not trigger STT call"
        );
    }
}

#[tokio::test]
async fn retired_boot_ids_are_bounded_at_16_per_rover() {
    let dir = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(START_MS));
    let orch = spawn_orchestra(
        &dir.path().join("orch.json"),
        Arc::new(MockRoverCommandSink::new()),
        clock,
    );
    let boots: Vec<String> = (0..18).map(|_| Uuid::new_v4().to_string()).collect();

    // Rotate through B0..=B17 (17 transitions): B1..=B16 stay retired, B0 is dropped as oldest.
    for (idx, boot) in boots.iter().enumerate() {
        let mode = if idx % 2 == 0 {
            PowerMode::Standby
        } else {
            PowerMode::Active
        };
        let out = orch
            .report_rover_state(rover_report(
                "rover-kiwi",
                mode,
                900,
                START_MS + (idx as u64) * 1_000,
                Some(boot.clone()),
            ))
            .await
            .unwrap();
        assert!(out.state_changed);
    }
    // B17 ended in Active; B1..=B16 with Standby must all be ignored.
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Active);
    for boot in &boots[1..=16] {
        let out = orch
            .report_rover_state(rover_report(
                "rover-kiwi",
                PowerMode::Standby,
                900,
                START_MS + 99_000,
                Some(boot.clone()),
            ))
            .await
            .unwrap();
        assert!(
            !out.state_changed,
            "boot {boot} should still be in retired cap-16 set"
        );
    }
    // B0 was evicted when B17 retired B16, so it is no longer in the retired set.
    let evicted = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Standby,
            900,
            START_MS + 18_000,
            Some(boots[0].clone()),
        ))
        .await
        .unwrap();
    assert!(evicted.state_changed);
}

#[tokio::test]
async fn reports_without_boot_id_still_order_by_timestamp() {
    let dir = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(START_MS));
    let orch = spawn_orchestra(
        &dir.path().join("orch.json"),
        Arc::new(MockRoverCommandSink::new()),
        clock,
    );

    let r_t2 = rover_report(
        "rover-kiwi",
        PowerMode::Standby,
        300,
        START_MS + 2_000,
        None,
    );
    assert!(orch.report_rover_state(r_t2).await.unwrap().state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Standby);

    // Strictly older and equal timestamps without boot_id are ignored.
    let r_t1 = rover_report("rover-kiwi", PowerMode::Active, 900, START_MS + 1_000, None);
    assert!(!orch.report_rover_state(r_t1).await.unwrap().state_changed);
    let r_eq = rover_report("rover-kiwi", PowerMode::Active, 900, START_MS + 2_000, None);
    assert!(!orch.report_rover_state(r_eq).await.unwrap().state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Standby);

    // Newer timestamp without boot_id is adopted; None is never retired even after Some(boot_id).
    let r_t3 = rover_report("rover-kiwi", PowerMode::Active, 450, START_MS + 3_000, None);
    assert!(orch.report_rover_state(r_t3).await.unwrap().state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Active);
    assert_eq!(orch.latest_snapshot().cycle_interval_s, 450);

    let b1 = Uuid::new_v4().to_string();
    let r_b1 = rover_report(
        "rover-kiwi",
        PowerMode::Standby,
        300,
        START_MS + 4_000,
        Some(b1),
    );
    assert!(orch.report_rover_state(r_b1).await.unwrap().state_changed);

    let r_none_newer = rover_report("rover-kiwi", PowerMode::Active, 600, START_MS + 5_000, None);
    assert!(
        orch.report_rover_state(r_none_newer)
            .await
            .unwrap()
            .state_changed
    );
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Active);
}

#[tokio::test]
async fn interval_only_update_in_standby_skips_stt_avoids_error_and_preserves_last_error() {
    let dir = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(START_MS));
    let rover = PowerActor::spawn(new_rover(&dir.path().join("rover.json"), clock.clone()));
    let ctl = Arc::new(MockDoraCtl::new());
    let sink = Arc::new(MockRoverCommandSink::new());
    let mut coord = OrchestraPowerCoordinator::new(
        "orchestra",
        vec!["rover-kiwi".into()],
        ctl.clone(),
        sink.clone(),
        PowerStateStore::new(dir.path().join("orch.json")),
        clock.clone(),
    );

    assert!(
        coord
            .handle_event_direct(PowerEvent::Command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            })))
            .await
            .reply
            .accepted
    );
    // Sync rover to Standby(300) too so we can drive a real interval change report.
    assert!(
        rover
            .command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            }))
            .await
            .unwrap()
            .accepted
    );

    // Seed a standing last_error in Standby via rejected CycleTick.
    sink.reject_next(
        PowerReasonCode::DoraCliError,
        "cycle err",
        Some(PowerMode::Standby),
    );
    coord
        .handle_event_direct(PowerEvent::CycleTick {
            entity_id: "rover-kiwi".into(),
            cycle_id: "cyc-err".into(),
            clip_seconds: 10,
        })
        .await;
    assert_eq!(
        coord.snapshot("rover-kiwi").unwrap().last_error.as_deref(),
        Some("cycle err")
    );

    // Make every STT ParamSet fail, and advance Rover to interval=600.
    ctl.clear_calls();
    ctl.fail_sticky(MockOp::ParamSet, MockFailureKind::Cli("stt fail".into()));
    clock.advance_secs(5);
    assert!(
        rover
            .command(req(PowerAction::SetCycleInterval {
                cycle_interval_s: 600,
            }))
            .await
            .unwrap()
            .accepted
    );

    let out = coord
        .handle_event_direct(PowerEvent::RoverStateReported {
            snapshot: rover.latest_snapshot(),
        })
        .await;
    assert!(out.reply.accepted);
    assert!(out.state_changed);
    assert!(
        ctl.calls().is_empty(),
        "Standby interval-only update must not call STT"
    );
    let snap = coord.snapshot("rover-kiwi").unwrap();
    assert_eq!(snap.mode, PowerMode::Standby);
    assert_eq!(snap.cycle_interval_s, 600);
    assert_eq!(snap.next_cycle_at_ms, Some(clock.now_ms() + 600_000));
    assert_eq!(snap.last_error.as_deref(), Some("cycle err"));
}

#[tokio::test]
async fn multi_rover_reconcile_to_standby_calls_stt_only_when_both_are_standby() {
    let dir = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(START_MS));
    let ctl = Arc::new(MockDoraCtl::new());
    let mut coord = OrchestraPowerCoordinator::new(
        "orchestra",
        vec!["rover-kiwi".into(), "rover-2".into()],
        ctl.clone(),
        Arc::new(MockRoverCommandSink::new()),
        PowerStateStore::new(dir.path().join("orch.json")),
        clock.clone(),
    );

    // Reconcile only rover-kiwi into Standby -> rover-2 still Active -> NO STT standby call.
    let out1 = coord
        .handle_event_direct(PowerEvent::RoverStateReported {
            snapshot: rover_report(
                "rover-kiwi",
                PowerMode::Standby,
                300,
                clock.now_ms() + 1_000,
                None,
            ),
        })
        .await;
    assert!(out1.state_changed);
    assert!(!coord.all_rovers_in_standby());
    assert!(ctl.calls().is_empty());

    // Reconcile rover-2 into Standby -> BOTH are Standby -> STT put into standby.
    let out2 = coord
        .handle_event_direct(PowerEvent::RoverStateReported {
            snapshot: rover_report(
                "rover-2",
                PowerMode::Standby,
                300,
                clock.now_ms() + 1_000,
                None,
            ),
        })
        .await;
    assert!(out2.state_changed);
    assert!(coord.all_rovers_in_standby());
    assert_eq!(
        ctl.calls(),
        vec![MockCall::ParamSet {
            dataflow: "orchestra".into(),
            node: ORCHESTRA_STT_NODE_ID.into(),
            key: "power_mode".into(),
            json_value: POWER_MODE_STANDBY_JSON.into(),
        }]
    );
}

#[tokio::test]
async fn command_reply_unretires_live_boot_id_after_boot_takeover() {
    let dir = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(START_MS));
    let sink = Arc::new(MockRoverCommandSink::new());
    let orch = spawn_orchestra(&dir.path().join("orch.json"), sink.clone(), clock.clone());

    let b1 = Uuid::new_v4().to_string();
    let b0 = Uuid::new_v4().to_string();

    // 1. Report from live boot B1 establishes B1 as the watermark.
    let out_b1 = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Standby,
            300,
            START_MS + 10_000,
            Some(b1.clone()),
        ))
        .await
        .unwrap();
    assert!(out_b1.state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Standby);

    // 2. Delayed report from an older unseen boot B0 while B1 is live is REJECTED (does not retire B1).
    let delayed_b0 = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Active,
            900,
            START_MS + 1_000,
            Some(b0.clone()),
        ))
        .await
        .unwrap();
    assert!(!delayed_b0.state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Standby);

    // 3. Once B1 goes stale (> ACTIVE_BOOT_STALE_MS), B0 takes over and retires B1.
    clock.advance_secs(70);
    let out_b0 = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Active,
            900,
            START_MS + 1_000,
            Some(b0.clone()),
        ))
        .await
        .unwrap();
    assert!(out_b0.state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Active);

    // 4. Direct command reply carries B1, moving watermark back to B1 and un-retiring B1.
    sink.set_boot_id(Some(b1.clone()));
    sink.set_updated_at_ms(START_MS + 20_000);
    let reply = orch.command(req(PowerAction::SetLightSleep)).await.unwrap();
    assert!(reply.accepted);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::LightSleep);

    // 5. Newer B1 report must be applied, not dropped as retired.
    let newer_b1 = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Standby,
            450,
            START_MS + 30_000,
            Some(b1.clone()),
        ))
        .await
        .unwrap();
    assert!(
        newer_b1.state_changed,
        "newer report from live boot B1 must be applied after command reply"
    );
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Standby);
    assert_eq!(orch.latest_snapshot().cycle_interval_s, 450);

    // B0 stays retired and stale B1 timestamps remain ignored.
    let late_b0 = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Active,
            900,
            START_MS + 40_000,
            Some(b0),
        ))
        .await
        .unwrap();
    assert!(!late_b0.state_changed);
    let stale_b1 = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Active,
            900,
            START_MS + 20_000,
            Some(b1),
        ))
        .await
        .unwrap();
    assert!(!stale_b1.state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Standby);
}

#[tokio::test]
async fn rejected_non_error_command_reply_unretires_live_boot_without_advancing_watermark() {
    let dir = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(START_MS));
    let sink = Arc::new(MockRoverCommandSink::new());
    let orch = spawn_orchestra(&dir.path().join("orch.json"), sink.clone(), clock.clone());

    let b1 = Uuid::new_v4().to_string();
    let b0 = Uuid::new_v4().to_string();

    // 1. Live report from boot B1 establishes B1 as the watermark.
    orch.report_rover_state(rover_report(
        "rover-kiwi",
        PowerMode::Active,
        900,
        START_MS + 10_000,
        Some(b1.clone()),
    ))
    .await
    .unwrap();

    // 2. Delayed report from older boot B0 while B1 is fresh is rejected.
    let delayed_b0 = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Standby,
            300,
            START_MS + 1_000,
            Some(b0.clone()),
        ))
        .await
        .unwrap();
    assert!(!delayed_b0.state_changed);

    // 3. After B1 goes stale, B0 takes over and retires B1.
    clock.advance_secs(70);
    let out_b0 = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Standby,
            300,
            START_MS + 1_000,
            Some(b0.clone()),
        ))
        .await
        .unwrap();
    assert!(out_b0.state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Standby);

    // 4. B1 rejects a command with a non-Error snapshot carrying B1.
    sink.set_boot_id(Some(b1.clone()));
    sink.set_updated_at_ms(START_MS + 20_000);
    sink.reject_next(
        PowerReasonCode::InvalidRequest,
        "rover is active",
        Some(PowerMode::Active),
    );
    let tick = orch.cycle_tick("rover-kiwi", "cyc-1", 10).await.unwrap();
    assert!(!tick.reply.accepted);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Standby);

    // 5. B1 heartbeat with the same updated_at_ms as the rejected reply must be applied.
    let hb_b1 = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Active,
            450,
            START_MS + 20_000,
            Some(b1.clone()),
        ))
        .await
        .unwrap();
    assert!(
        hb_b1.state_changed,
        "B1 heartbeat with same updated_at_ms as rejected reply must be applied"
    );
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Active);
    assert_eq!(orch.latest_snapshot().cycle_interval_s, 450);

    // B0 is now retired, and same/older B1 timestamps are stale after reconciliation.
    let late_b0 = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Standby,
            300,
            START_MS + 30_000,
            Some(b0),
        ))
        .await
        .unwrap();
    assert!(!late_b0.state_changed);
    let stale_b1 = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Standby,
            300,
            START_MS + 20_000,
            Some(b1),
        ))
        .await
        .unwrap();
    assert!(!stale_b1.state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Active);
}

#[tokio::test]
async fn w3_error_mode_recovers_on_healthy_standby_report_and_handles_stt_failure() {
    // Part 1: Single-rover Error -> healthy Standby report sets STT standby, adopts interval, persists, broadcasts.
    {
        let dir = TempDir::new().unwrap();
        let orch_path = dir.path().join("orch.json");
        let clock = Arc::new(ManualClock::new(START_MS));
        let ctl = Arc::new(MockDoraCtl::new());
        let sink = Arc::new(MockRoverCommandSink::new());
        let orch = spawn_orchestra_with_ctl(&orch_path, sink.clone(), clock.clone(), ctl.clone());
        let mut events_rx = orch.subscribe_events();

        // Seed Orchestra Error via rejected command.
        sink.reject_next(
            PowerReasonCode::DoraCliError,
            "rover fault",
            Some(PowerMode::Error),
        );
        assert!(
            !orch
                .command(req(PowerAction::SetLightSleep))
                .await
                .unwrap()
                .accepted
        );
        assert_eq!(orch.latest_snapshot().mode, PowerMode::Error);
        assert_eq!(events_rx.recv().await.unwrap().mode, PowerMode::Error);

        // First Standby report fails STT param_set -> stays safely in Error without emitting Standby.
        ctl.fail_next(MockOp::ParamSet, MockFailureKind::Cli("stt offline".into()));
        let report_ts = START_MS + 5_000;
        let failed = orch
            .report_rover_state(rover_report(
                "rover-kiwi",
                PowerMode::Standby,
                450,
                report_ts,
                None,
            ))
            .await
            .unwrap();
        assert!(!failed.reply.accepted);
        assert_eq!(orch.latest_snapshot().mode, PowerMode::Error);
        assert!(orch
            .latest_snapshot()
            .last_error
            .as_deref()
            .is_some_and(|e| e.contains("stt offline")));
        let evt_err = events_rx.recv().await.unwrap();
        assert_eq!(evt_err.mode, PowerMode::Error);

        // Next healthy Standby report (even with equal timestamp) retries STT standby and recovers cleanly.
        ctl.clear_calls();
        clock.advance_secs(5);
        let recovered = orch
            .report_rover_state(rover_report(
                "rover-kiwi",
                PowerMode::Standby,
                450,
                report_ts,
                None,
            ))
            .await
            .unwrap();
        assert!(recovered.reply.accepted);
        assert!(recovered.state_changed);
        let snap = orch.latest_snapshot();
        assert_eq!(snap.mode, PowerMode::Standby);
        assert_eq!(snap.cycle_interval_s, 450);
        assert_eq!(snap.next_cycle_at_ms, Some(clock.now_ms() + 450_000));
        assert_eq!(snap.last_error, None);
        assert_eq!(events_rx.recv().await.unwrap().mode, PowerMode::Standby);
        assert_eq!(
            ctl.calls(),
            vec![MockCall::ParamSet {
                dataflow: "orchestra".into(),
                node: ORCHESTRA_STT_NODE_ID.into(),
                key: "power_mode".into(),
                json_value: POWER_MODE_STANDBY_JSON.into(),
            }]
        );

        let persisted = PowerStateStore::new(&orch_path).load();
        assert_eq!(
            persisted.get("rover-kiwi").unwrap().mode,
            PowerMode::Standby
        );
        assert_eq!(persisted.get("rover-kiwi").unwrap().cycle_interval_s, 450);
    }

    // Part 2: Multi-rover Error -> Standby recovery skips STT standby when another rover is Active.
    {
        let dir = TempDir::new().unwrap();
        let clock = Arc::new(ManualClock::new(START_MS));
        let ctl = Arc::new(MockDoraCtl::new());
        let mut coord = OrchestraPowerCoordinator::new(
            "orchestra",
            vec!["rover-kiwi".into(), "rover-2".into()],
            ctl.clone(),
            Arc::new(MockRoverCommandSink::new()),
            PowerStateStore::new(dir.path().join("orch.json")),
            clock.clone(),
        );
        coord.mutate_rover_for_test("rover-kiwi", |s| s.mode = PowerMode::Error);
        ctl.clear_calls();

        let out = coord
            .handle_event_direct(PowerEvent::RoverStateReported {
                snapshot: rover_report(
                    "rover-kiwi",
                    PowerMode::Standby,
                    360,
                    START_MS + 1_000,
                    None,
                ),
            })
            .await;
        assert!(out.reply.accepted);
        assert!(out.state_changed);
        assert_eq!(
            coord.snapshot("rover-kiwi").unwrap().mode,
            PowerMode::Standby
        );
        assert!(
            ctl.calls().is_empty(),
            "STT must stay active while rover-2 is Active"
        );
    }
}

#[tokio::test]
async fn s1_stale_standby_adopts_rover_light_sleep_cancels_timer_and_restores_stt() {
    let dir = TempDir::new().unwrap();
    let orch_path = dir.path().join("orch.json");
    let clock = Arc::new(ManualClock::new(START_MS));
    let ctl = Arc::new(MockDoraCtl::new());
    let sink = Arc::new(MockRoverCommandSink::new());
    let orch = spawn_orchestra_with_ctl(&orch_path, sink, clock.clone(), ctl.clone());
    let mut events_rx = orch.subscribe_events();

    assert!(
        orch.command(req(PowerAction::SetStandby {
            cycle_interval_s: Some(300),
        }))
        .await
        .unwrap()
        .accepted
    );
    assert!(orch.latest_snapshot().next_cycle_at_ms.is_some());
    assert_eq!(events_rx.recv().await.unwrap().mode, PowerMode::Standby);

    // STT failure during Standby -> LightSleep transitions safely to Error and recovers on retry.
    ctl.clear_calls();
    ctl.fail_next(MockOp::ParamSet, MockFailureKind::Cli("stt busy".into()));
    let light_ts = START_MS + 5_000;
    let err_out = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::LightSleep,
            420,
            light_ts,
            None,
        ))
        .await
        .unwrap();
    assert!(!err_out.reply.accepted);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Error);
    assert_eq!(events_rx.recv().await.unwrap().mode, PowerMode::Error);

    // Next LightSleep report (re-seeded Standby first to test direct Standby -> LightSleep path).
    assert!(
        orch.command(req(PowerAction::SetStandby {
            cycle_interval_s: Some(300),
        }))
        .await
        .unwrap()
        .accepted
    );
    assert_eq!(events_rx.recv().await.unwrap().mode, PowerMode::Standby);

    ctl.clear_calls();
    let adopted = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::LightSleep,
            420,
            START_MS + 10_000,
            None,
        ))
        .await
        .unwrap();
    assert!(adopted.reply.accepted);
    assert!(adopted.state_changed);
    assert!(adopted.cancel_cycle_timer);
    let snap = orch.latest_snapshot();
    assert_eq!(snap.mode, PowerMode::LightSleep);
    assert_eq!(snap.next_cycle_at_ms, None);
    assert_eq!(snap.cycle_interval_s, 420);
    assert_eq!(snap.last_error, None);
    assert_eq!(events_rx.recv().await.unwrap().mode, PowerMode::LightSleep);
    assert_eq!(
        ctl.calls(),
        vec![MockCall::ParamSet {
            dataflow: "orchestra".into(),
            node: ORCHESTRA_STT_NODE_ID.into(),
            key: "power_mode".into(),
            json_value: super::types::POWER_MODE_ACTIVE_JSON.into(),
        }]
    );

    let persisted = PowerStateStore::new(&orch_path).load();
    let saved = persisted.get("rover-kiwi").unwrap();
    assert_eq!(saved.mode, PowerMode::LightSleep);
    assert_eq!(saved.next_cycle_at_ms, None);
    assert_eq!(saved.cycle_interval_s, 420);
}

#[tokio::test]
async fn w2_delayed_unknown_boot_rejected_while_steady_state_heartbeats_keep_live_boot_fresh() {
    let dir = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(START_MS));
    let orch = spawn_orchestra(
        &dir.path().join("orch.json"),
        Arc::new(MockRoverCommandSink::new()),
        clock.clone(),
    );

    let live_b1 = Uuid::new_v4().to_string();
    let delayed_b0 = Uuid::new_v4().to_string();

    // B1 enters Standby at START_MS + 10_000.
    let b1_snap = rover_report(
        "rover-kiwi",
        PowerMode::Standby,
        300,
        START_MS + 10_000,
        Some(live_b1.clone()),
    );
    assert!(
        orch.report_rover_state(b1_snap.clone())
            .await
            .unwrap()
            .state_changed
    );

    // Steady-state equal-timestamp B1 heartbeats every 40 s keep B1 fresh beyond 65 s total elapsed.
    clock.advance_secs(40);
    assert!(
        !orch
            .report_rover_state(b1_snap.clone())
            .await
            .unwrap()
            .state_changed
    );
    clock.advance_secs(40);

    // Now 80 s total elapsed since first report, but only 40 s (< 65 s) since last B1 heartbeat:
    // delayed report from unseen older boot B0 MUST be rejected and MUST NOT retire B1.
    let hijack = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Active,
            900,
            START_MS + 1_000,
            Some(delayed_b0.clone()),
        ))
        .await
        .unwrap();
    assert!(!hijack.state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Standby);

    // B1 continues reporting normally without being retired.
    let b1_wake = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Active,
            300,
            START_MS + 20_000,
            Some(live_b1),
        ))
        .await
        .unwrap();
    assert!(b1_wake.state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Active);

    // Genuine restart B2 with strictly newer timestamp is adopted immediately without waiting 65 s.
    let genuine_b2 = Uuid::new_v4().to_string();
    let b2_out = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Standby,
            600,
            START_MS + 25_000,
            Some(genuine_b2),
        ))
        .await
        .unwrap();
    assert!(b2_out.state_changed);
    assert_eq!(orch.latest_snapshot().mode, PowerMode::Standby);
    assert_eq!(orch.latest_snapshot().cycle_interval_s, 600);

    // Invalid non-UUID boot_id is rejected cleanly (W4).
    let invalid_out = orch
        .report_rover_state(rover_report(
            "rover-kiwi",
            PowerMode::Active,
            300,
            START_MS + 30_000,
            Some("not-a-uuid".into()),
        ))
        .await
        .unwrap();
    assert!(!invalid_out.reply.accepted);
    assert_eq!(
        invalid_out.reply.reason_code,
        Some(PowerReasonCode::InvalidRequest)
    );
}
