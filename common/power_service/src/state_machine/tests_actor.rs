use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use robo_rover_lib::types::{
    PowerAction, PowerCommandReply, PowerCommandRequest, PowerMode, PowerReason, PowerReasonCode,
    POWER_PROTOCOL_VERSION,
};
use tempfile::TempDir;
use tokio::sync::{oneshot, Mutex as AsyncMutex};
use uuid::Uuid;

use crate::dora_ctl::mock::{MockDoraCtl, MockFailureKind, MockOp};
use crate::dora_ctl::{DataflowEntry, DoraCtl};
use crate::persistence::PowerStateStore;
use crate::pruner::RecordingOutPruner;

use super::actor::{PowerActor, PowerActorHandle};
use super::drain::NotifyCycleDrainWaiter;
use super::mock_sink::MockRoverCommandSink;
use super::orchestra::OrchestraPowerCoordinator;
use super::rover::RoverPowerController;
use super::types::{Clock, ManualClock, RoverCommandSink, SystemClock};

fn req(action: PowerAction) -> PowerCommandRequest {
    PowerCommandRequest {
        protocol_version: POWER_PROTOCOL_VERSION,
        request_id: Uuid::new_v4().to_string(),
        entity_id: "rover-kiwi".into(),
        reason: None,
        action,
    }
}

/// `DoraCtl` wrapper that notifies when `start()` begins and awaits a release signal
/// so actor mailbox race tests synchronize deterministically without sleeps.
struct GateStartDoraCtl {
    inner: Arc<MockDoraCtl>,
    entered_tx: AsyncMutex<Option<oneshot::Sender<()>>>,
    release_rx: AsyncMutex<Option<oneshot::Receiver<()>>>,
}

impl GateStartDoraCtl {
    fn new(inner: Arc<MockDoraCtl>) -> (Self, oneshot::Receiver<()>, oneshot::Sender<()>) {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        (
            Self {
                inner,
                entered_tx: AsyncMutex::new(Some(entered_tx)),
                release_rx: AsyncMutex::new(Some(release_rx)),
            },
            entered_rx,
            release_tx,
        )
    }
}

#[async_trait]
impl DoraCtl for GateStartDoraCtl {
    async fn up(&self) -> eyre::Result<()> {
        self.inner.up().await
    }

    async fn start(&self, yaml: &Path, name: &str, extra_env: &[(&str, &str)]) -> eyre::Result<()> {
        if let Some(tx) = self.entered_tx.lock().await.take() {
            let _ = tx.send(());
        }
        if let Some(rx) = self.release_rx.lock().await.take() {
            let _ = rx.await;
        }
        self.inner.start(yaml, name, extra_env).await
    }

    async fn stop(&self, name: &str, grace: Duration) -> eyre::Result<()> {
        self.inner.stop(name, grace).await
    }

    async fn list(&self) -> eyre::Result<Vec<DataflowEntry>> {
        self.inner.list().await
    }

    async fn param_set(
        &self,
        dataflow: &str,
        node: &str,
        key: &str,
        json_value: &str,
    ) -> eyre::Result<()> {
        self.inner.param_set(dataflow, node, key, json_value).await
    }

    async fn clean(&self) -> eyre::Result<()> {
        self.inner.clean().await
    }
}

fn spawn_rover_actor(
    delay_ms: u64,
) -> (
    TempDir,
    PowerActorHandle,
    Arc<MockDoraCtl>,
    Arc<Mutex<Vec<String>>>,
) {
    let dir = TempDir::new().unwrap();
    let log = Arc::new(Mutex::new(Vec::new()));
    let ctl = Arc::new(MockDoraCtl::new().with_log(Arc::clone(&log)));
    if delay_ms > 0 {
        ctl.set_delay(MockOp::Start, Duration::from_millis(delay_ms));
        ctl.set_delay(MockOp::Stop, Duration::from_millis(delay_ms));
        ctl.set_delay(MockOp::ParamSet, Duration::from_millis(delay_ms / 2));
    }
    let pruner = Arc::new(RecordingOutPruner::with_log(Arc::clone(&log)));
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let ctrl = RoverPowerController::new(
        "rover-kiwi",
        "rover-kiwi",
        "rover-kiwi/rover-kiwi-dataflow.yml",
        ctl.clone(),
        pruner,
        PowerStateStore::new(dir.path().join("rover-state.json")),
        clock,
    );
    let handle = PowerActor::spawn(ctrl);
    (dir, handle, ctl, log)
}

#[tokio::test]
async fn actor_serializes_cycle_tick_vs_wake_vs_partition_auto_wake_races() {
    // Race 1: CycleTick enters mailbox first (gated in dora.start), then Wake & PartitionAutoWake arrive
    let dir1 = TempDir::new().unwrap();
    let log = Arc::new(Mutex::new(Vec::new()));
    let inner_ctl = Arc::new(MockDoraCtl::new().with_log(Arc::clone(&log)));
    let (gate_ctl, entered_rx, release_tx) = GateStartDoraCtl::new(inner_ctl);
    let pruner = Arc::new(RecordingOutPruner::with_log(Arc::clone(&log)));
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let ctrl = RoverPowerController::new(
        "rover-kiwi",
        "rover-kiwi",
        "rover-kiwi/rover-kiwi-dataflow.yml",
        Arc::new(gate_ctl),
        pruner,
        PowerStateStore::new(dir1.path().join("rover-state.json")),
        clock,
    );
    let actor = PowerActor::spawn(ctrl);
    assert!(
        actor
            .command(req(PowerAction::SetStandby {
                cycle_interval_s: None,
            }))
            .await
            .unwrap()
            .accepted
    );
    log.lock().unwrap().clear();

    let h1 = actor.clone();
    let h2 = actor.clone();
    let h3 = actor.clone();
    let t1 = tokio::spawn(async move { h1.cycle_tick("rover-kiwi", "race-1", 10).await.unwrap() });
    // Deterministic sync: CycleTick is now executing inside PowerActor.
    entered_rx.await.unwrap();
    let t2 = tokio::spawn(async move { h2.command(req(PowerAction::Wake)).await.unwrap() });
    let t3 = tokio::spawn(async move { h3.partition_auto_wake("rover-kiwi").await.unwrap() });
    let _ = release_tx.send(());

    let (o1, o2, o3) = tokio::join!(t1, t2, t3);
    let o1 = o1.unwrap();
    let o2 = o2.unwrap();
    let o3 = o3.unwrap();

    // CycleTick ran first -> CycleClip; then unordered {Wake, PartitionAutoWake}: one wakes -> Active, other -> AlreadyInState
    assert!(o1.reply.accepted);
    assert_eq!(o1.snapshot.unwrap().mode, PowerMode::CycleClip);
    assert!(o2.accepted);
    assert!(o3.reply.accepted);
    assert_eq!(o2.snapshot.as_ref().unwrap().mode, PowerMode::Active);
    assert_eq!(o3.snapshot.as_ref().unwrap().mode, PowerMode::Active);
    let mut codes = [o2.reason_code, o3.reply.reason_code];
    codes.sort_by_key(|c| c.is_some());
    assert_eq!(codes, [None, Some(PowerReasonCode::AlreadyInState)]);
    assert_eq!(actor.latest_snapshot().mode, PowerMode::Active);

    // Log must show contiguous CycleTick sequence followed by contiguous Wake sequence (zero interleaving)
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            "pruner:prune",
            "ctl:start rover-kiwi env=POWER_BOOT_MODE=cycle_clip",
            "ctl:stop rover-kiwi",
            "pruner:prune",
            "ctl:start rover-kiwi env=POWER_BOOT_MODE=awake",
        ]
    );

    // Race 2: Wake enters mailbox first (gated in dora.start), CycleTick arrives second -> Wake wins, CycleTick rejected
    let dir2 = TempDir::new().unwrap();
    let log2 = Arc::new(Mutex::new(Vec::new()));
    let inner_ctl2 = Arc::new(MockDoraCtl::new().with_log(Arc::clone(&log2)));
    let (gate_ctl2, entered_rx2, release_tx2) = GateStartDoraCtl::new(inner_ctl2);
    let pruner2 = Arc::new(RecordingOutPruner::with_log(Arc::clone(&log2)));
    let clock2 = Arc::new(ManualClock::new(1_700_000_000_000));
    let ctrl2 = RoverPowerController::new(
        "rover-kiwi",
        "rover-kiwi",
        "rover-kiwi/rover-kiwi-dataflow.yml",
        Arc::new(gate_ctl2),
        pruner2,
        PowerStateStore::new(dir2.path().join("rover-state.json")),
        clock2,
    );
    let actor2 = PowerActor::spawn(ctrl2);
    actor2
        .command(req(PowerAction::SetStandby {
            cycle_interval_s: None,
        }))
        .await
        .unwrap();
    log2.lock().unwrap().clear();

    let a1 = actor2.clone();
    let a2 = actor2.clone();
    let w = tokio::spawn(async move { a1.command(req(PowerAction::Wake)).await.unwrap() });
    entered_rx2.await.unwrap();
    let c = tokio::spawn(async move { a2.cycle_tick("rover-kiwi", "race-2", 10).await.unwrap() });
    let _ = release_tx2.send(());
    let (wo, co) = tokio::join!(w, c);
    let wo = wo.unwrap();
    let co = co.unwrap();
    assert!(wo.accepted);
    assert_eq!(wo.snapshot.unwrap().mode, PowerMode::Active);
    assert!(!co.reply.accepted);
    assert_eq!(co.reply.reason_code, Some(PowerReasonCode::InvalidRequest));
    assert_eq!(
        *log2.lock().unwrap(),
        vec![
            "pruner:prune",
            "ctl:start rover-kiwi env=POWER_BOOT_MODE=awake",
        ]
    );
}

#[tokio::test]
async fn actor_serializes_n_concurrent_commands_without_interleaving() {
    let (_dir, actor, _ctl, log) = spawn_rover_actor(2);
    let mut watch_rx = actor.subscribe_snapshot();

    let actions = vec![
        PowerAction::SetLightSleep,
        PowerAction::SetStandby {
            cycle_interval_s: Some(360),
        },
        PowerAction::Wake,
        PowerAction::SetCycleInterval {
            cycle_interval_s: 420,
        },
        PowerAction::SetLightSleep,
        PowerAction::GetState,
        PowerAction::SetStandby {
            cycle_interval_s: None,
        },
        PowerAction::Wake,
        PowerAction::GetState,
        PowerAction::SetLightSleep,
    ];

    let mut handles = Vec::new();
    for action in actions {
        let h = actor.clone();
        handles.push(tokio::spawn(async move {
            h.command(req(action)).await.unwrap()
        }));
    }

    for h in handles {
        let reply: PowerCommandReply = h.await.unwrap();
        reply.validate().unwrap();
    }

    // Non-tautological check: watch receiver strictly observed state mutations
    assert!(watch_rx.has_changed().unwrap());
    assert_eq!(
        watch_rx.borrow_and_update().mode,
        actor.latest_snapshot().mode
    );
    let final_mode = actor.latest_snapshot().mode;
    assert!(matches!(
        final_mode,
        PowerMode::Active | PowerMode::LightSleep | PowerMode::Standby
    ));

    // Verify no ctl sequence in log was interleaved with another transition
    let entries = log.lock().unwrap().clone();
    let mut i = 0;
    while i < entries.len() {
        let line = &entries[i];
        if line == "pruner:prune" {
            assert!(entries
                .get(i + 1)
                .is_some_and(|s| s.starts_with("ctl:start rover-kiwi")));
            i += 2;
        } else if line == "ctl:stop rover-kiwi" {
            assert_eq!(entries.get(i + 1).map(String::as_str), Some("ctl:clean"));
            i += 2;
        } else if line.starts_with("ctl:param_set rover-kiwi gst-camera") {
            assert!(entries
                .get(i + 1)
                .is_some_and(|s| s.contains("audio-capture")));
            assert!(entries
                .get(i + 2)
                .is_some_and(|s| s.contains("audio-playback")));
            assert!(entries.get(i + 3).is_some_and(|s| s.contains("edge-voice")));
            i += 4;
        } else {
            panic!("unexpected or interleaved log line at {i}: {line:?} in {entries:?}");
        }
    }
}

struct RoverActorSink(PowerActorHandle);

#[async_trait]
impl RoverCommandSink for RoverActorSink {
    async fn send_command(&self, req: &PowerCommandRequest) -> eyre::Result<PowerCommandReply> {
        self.0.command(req.clone()).await
    }
}

#[tokio::test]
async fn orchestra_and_rover_actors_compose_end_to_end() {
    let (_r_dir, rover_actor, rover_ctl, _) = spawn_rover_actor(0);
    let o_dir = TempDir::new().unwrap();
    let orch_ctl = Arc::new(MockDoraCtl::new());
    let clock = Arc::new(SystemClock);
    let orch = OrchestraPowerCoordinator::new(
        "orchestra",
        vec!["rover-kiwi".into()],
        orch_ctl.clone(),
        Arc::new(RoverActorSink(rover_actor.clone())),
        PowerStateStore::new(o_dir.path().join("orch-state.json")),
        clock,
    );
    let orch_actor = PowerActor::spawn(orch);

    // Standby -> CycleTick -> CycleDone -> PartitionAutoWake -> RoverStateReported(Active)
    assert!(
        orch_actor
            .command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            }))
            .await
            .unwrap()
            .accepted
    );
    assert_eq!(rover_actor.latest_snapshot().mode, PowerMode::Standby);
    assert!(rover_ctl.entries().is_empty());

    assert!(
        orch_actor
            .cycle_tick("rover-kiwi", "e2e-1", 10)
            .await
            .unwrap()
            .reply
            .accepted
    );
    assert_eq!(rover_actor.latest_snapshot().mode, PowerMode::CycleClip);
    assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::CycleClip);
    assert_eq!(rover_ctl.entries()[0].name, "rover-kiwi");

    assert!(
        orch_actor
            .cycle_done("rover-kiwi", "e2e-1", true, None)
            .await
            .unwrap()
            .reply
            .accepted
    );
    assert_eq!(rover_actor.latest_snapshot().mode, PowerMode::Standby);
    assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Standby);

    // Partition wake on rover -> reported to orchestra -> reconciled
    let wake_snap = rover_actor
        .partition_auto_wake("rover-kiwi")
        .await
        .unwrap()
        .snapshot
        .unwrap();
    assert_eq!(wake_snap.mode, PowerMode::Active);
    assert_eq!(wake_snap.reason, PowerReason::PartitionAutoWake);

    let reconciled = orch_actor.report_rover_state(wake_snap).await.unwrap();
    assert!(reconciled.cancel_cycle_timer);
    assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Active);

    // W5 end-to-end: failed dora start on CycleTick leaves BOTH Rover and Orchestra in Standby and allows retry
    assert!(
        orch_actor
            .command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            }))
            .await
            .unwrap()
            .accepted
    );
    rover_ctl.fail_next(MockOp::Start, MockFailureKind::Cli("start boom".into()));
    let failed_tick = orch_actor
        .cycle_tick("rover-kiwi", "e2e-fail", 10)
        .await
        .unwrap();
    assert!(!failed_tick.reply.accepted);
    assert_eq!(
        failed_tick.reply.reason_code,
        Some(PowerReasonCode::DoraCliError)
    );
    assert_eq!(rover_actor.latest_snapshot().mode, PowerMode::Standby);
    assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Standby);
    assert!(rover_actor.latest_snapshot().last_error.is_some());
    assert!(orch_actor.latest_snapshot().last_error.is_some());

    let retry_tick = orch_actor
        .cycle_tick("rover-kiwi", "e2e-retry", 10)
        .await
        .unwrap();
    assert!(retry_tick.reply.accepted);
    assert_eq!(rover_actor.latest_snapshot().mode, PowerMode::CycleClip);
    assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::CycleClip);
}

#[tokio::test]
async fn c1_mid_cycle_wake_drains_out_of_band_without_deadlock_and_emits_waking() {
    let dir = TempDir::new().unwrap();
    let ctl = Arc::new(MockDoraCtl::new());
    let sink = Arc::new(MockRoverCommandSink::new());
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let drain = Arc::new(NotifyCycleDrainWaiter::new());
    let orch = OrchestraPowerCoordinator::new(
        "orchestra",
        vec!["rover-kiwi".into()],
        ctl.clone(),
        sink.clone(),
        PowerStateStore::new(dir.path().join("orch-state.json")),
        clock,
    )
    .with_notify_cycle_drain(drain)
    .with_cycle_drain_timeout(Duration::from_secs(5));
    let actor = PowerActor::spawn(orch);
    let mut events_rx = actor.subscribe_events();
    let mut all_rx = actor.subscribe_all();

    assert!(
        actor
            .command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            }))
            .await
            .unwrap()
            .accepted
    );
    assert!(
        actor
            .cycle_tick("rover-kiwi", "cyc-drain", 10)
            .await
            .unwrap()
            .reply
            .accepted
    );
    // Drain prior broadcast events and mark all_rx seen before Wake.
    assert_eq!(events_rx.recv().await.unwrap().mode, PowerMode::Standby);
    assert_eq!(events_rx.recv().await.unwrap().mode, PowerMode::CycleClip);
    let _ = all_rx.borrow_and_update();
    sink.clear_calls();

    let actor_w = actor.clone();
    let wake_task =
        tokio::spawn(async move { actor_w.command(req(PowerAction::Wake)).await.unwrap() });

    // Waking MUST be emitted immediately to both broadcast and all_rx BEFORE drain completes.
    let waking_evt = events_rx.recv().await.unwrap();
    assert_eq!(waking_evt.mode, PowerMode::Waking);
    assert_eq!(waking_evt.active_cycle_id, None);
    all_rx.changed().await.unwrap();
    assert_eq!(all_rx.borrow_and_update()[0].mode, PowerMode::Waking);

    // Rover Wake command MUST NOT have been sent while awaiting drain.
    assert!(sink.calls().is_empty());

    // Out-of-band cycle-done notification unblocks Wake without mailbox deadlock.
    actor.notify_cycle_done("rover-kiwi", "cyc-drain");
    let wake_reply = wake_task.await.unwrap();
    assert!(wake_reply.accepted);
    assert_eq!(sink.calls().len(), 1);
    assert!(matches!(sink.calls()[0].action, PowerAction::Wake));
    assert_eq!(events_rx.recv().await.unwrap().mode, PowerMode::Active);
    assert_eq!(actor.latest_snapshot().mode, PowerMode::Active);
}

#[tokio::test]
async fn c1_mid_cycle_wake_via_actor_cycle_done_and_drain_timeout_fallback() {
    let dir = TempDir::new().unwrap();
    let ctl = Arc::new(MockDoraCtl::new());
    let sink = Arc::new(MockRoverCommandSink::new());
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let drain = Arc::new(NotifyCycleDrainWaiter::new());
    let orch = OrchestraPowerCoordinator::new(
        "orchestra",
        vec!["rover-kiwi".into()],
        ctl.clone(),
        sink.clone(),
        PowerStateStore::new(dir.path().join("orch-state.json")),
        clock,
    )
    .with_notify_cycle_drain(drain)
    .with_cycle_drain_timeout(Duration::from_millis(25));
    let actor = PowerActor::spawn(orch);
    let mut events_rx = actor.subscribe_events();

    assert!(
        actor
            .command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            }))
            .await
            .unwrap()
            .accepted
    );
    assert!(
        actor
            .cycle_tick("rover-kiwi", "cyc-cd", 10)
            .await
            .unwrap()
            .reply
            .accepted
    );
    let _ = events_rx.recv().await.unwrap();
    let _ = events_rx.recv().await.unwrap();
    sink.clear_calls();

    // Case A: calling actor.cycle_done() while Wake awaits drain does NOT deadlock.
    let a1 = actor.clone();
    let wake_task = tokio::spawn(async move { a1.command(req(PowerAction::Wake)).await.unwrap() });
    assert_eq!(events_rx.recv().await.unwrap().mode, PowerMode::Waking);
    assert!(sink.calls().is_empty());

    let a2 = actor.clone();
    let done_task = tokio::spawn(async move {
        a2.cycle_done("rover-kiwi", "cyc-cd", true, None)
            .await
            .unwrap()
    });
    let (wake_reply, done_outcome) = tokio::join!(wake_task, done_task);
    assert!(wake_reply.unwrap().accepted);
    assert!(done_outcome.unwrap().reply.accepted);
    assert_eq!(sink.calls().len(), 1);
    assert_eq!(events_rx.recv().await.unwrap().mode, PowerMode::Active);

    // Case B: if cycle-done never arrives, Wake proceeds after bounded drain timeout.
    assert!(
        actor
            .command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            }))
            .await
            .unwrap()
            .accepted
    );
    assert!(
        actor
            .cycle_tick("rover-kiwi", "cyc-to", 10)
            .await
            .unwrap()
            .reply
            .accepted
    );
    let _ = events_rx.recv().await.unwrap();
    let _ = events_rx.recv().await.unwrap();
    sink.clear_calls();

    let wake_reply = actor.command(req(PowerAction::Wake)).await.unwrap();
    assert!(wake_reply.accepted);
    assert_eq!(sink.calls().len(), 1);
    assert_eq!(events_rx.recv().await.unwrap().mode, PowerMode::Waking);
    assert_eq!(events_rx.recv().await.unwrap().mode, PowerMode::Active);

    // Case C: StopToStandby command in CycleClip also awaits drain before sending StopToStandby to rover
    assert!(
        actor
            .command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            }))
            .await
            .unwrap()
            .accepted
    );
    assert!(
        actor
            .cycle_tick("rover-kiwi", "cyc-stop-drain", 10)
            .await
            .unwrap()
            .reply
            .accepted
    );
    sink.clear_calls();
    let a3 = actor.clone();
    let stop_task =
        tokio::spawn(async move { a3.command(req(PowerAction::StopToStandby)).await.unwrap() });
    tokio::task::yield_now().await;
    assert!(sink.calls().is_empty());
    actor.notify_cycle_done("rover-kiwi", "cyc-stop-drain");
    let stop_reply = stop_task.await.unwrap();
    assert!(stop_reply.accepted);
    assert_eq!(sink.calls().len(), 1);
    assert!(matches!(sink.calls()[0].action, PowerAction::StopToStandby));
    assert_eq!(actor.latest_snapshot().mode, PowerMode::Standby);
}

#[tokio::test]
async fn stale_rover_state_snapshots_are_ignored_without_blocking_f5_reconciliation() {
    let r_dir = TempDir::new().unwrap();
    let o_dir = TempDir::new().unwrap();
    let rover_ctl = Arc::new(MockDoraCtl::new());
    let orch_ctl = Arc::new(MockDoraCtl::new());
    // Frozen ManualClock proves same-millisecond Rover transitions remain strictly ordered.
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));

    let rover = RoverPowerController::new(
        "rover-kiwi",
        "rover-kiwi",
        "rover-kiwi/rover-kiwi-dataflow.yml",
        rover_ctl.clone(),
        Arc::new(RecordingOutPruner::new()),
        PowerStateStore::new(r_dir.path().join("rover-state.json")),
        clock.clone(),
    );
    let rover_actor = PowerActor::spawn(rover);

    let orch = OrchestraPowerCoordinator::new(
        "orchestra",
        vec!["rover-kiwi".into()],
        orch_ctl.clone(),
        Arc::new(RoverActorSink(rover_actor.clone())),
        PowerStateStore::new(o_dir.path().join("orch-state.json")),
        clock.clone(),
    );
    let orch_actor = PowerActor::spawn(orch);

    // 1. Capture pre-Standby Active snapshots (initial + SetCycleInterval, matching wait_zenoh_ready).
    let stale_initial_active = rover_actor.latest_snapshot();
    assert!(
        orch_actor
            .command(req(PowerAction::SetCycleInterval {
                cycle_interval_s: 900,
            }))
            .await
            .unwrap()
            .accepted
    );
    let stale_interval_active = rover_actor.latest_snapshot();

    // Transition to Standby, then deliver both stale Active snapshots -> must be ignored.
    assert!(
        orch_actor
            .command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            }))
            .await
            .unwrap()
            .accepted
    );
    let r_stale_1 = orch_actor
        .report_rover_state(stale_initial_active)
        .await
        .unwrap();
    assert!(!r_stale_1.state_changed);
    let r_stale_2 = orch_actor
        .report_rover_state(stale_interval_active)
        .await
        .unwrap();
    assert!(!r_stale_2.state_changed);
    assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Standby);

    // Immediate StartCycleClip after SetStandby must succeed, not fail with "cycle clip requires standby".
    let clip_reply = orch_actor
        .command(req(PowerAction::StartCycleClip {
            cycle_id: "cyc-no-stale-flip".into(),
            clip_seconds: 10,
        }))
        .await
        .unwrap();
    assert!(
        clip_reply.accepted,
        "StartCycleClip rejected: {clip_reply:?}"
    );
    assert!(
        orch_actor
            .cycle_done("rover-kiwi", "cyc-no-stale-flip", true, None)
            .await
            .unwrap()
            .reply
            .accepted
    );
    assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Standby);

    // 2. PartitionAutoWake followed by a rejected StartCycleClip must STILL reconcile via F5.
    let wake_snap = rover_actor
        .partition_auto_wake("rover-kiwi")
        .await
        .unwrap()
        .snapshot
        .unwrap();
    assert_eq!(wake_snap.mode, PowerMode::Active);
    assert_eq!(wake_snap.reason, PowerReason::PartitionAutoWake);

    let rejected_clip = orch_actor
        .command(req(PowerAction::StartCycleClip {
            cycle_id: "cyc-after-autowake".into(),
            clip_seconds: 10,
        }))
        .await
        .unwrap();
    assert!(!rejected_clip.accepted);
    assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Standby);

    let reconciled = orch_actor.report_rover_state(wake_snap).await.unwrap();
    assert!(reconciled.state_changed);
    assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Active);
    assert_eq!(
        orch_actor.latest_snapshot().reason,
        PowerReason::PartitionAutoWake
    );

    // 3. Stale Active snapshot delivered after SetLightSleep must NOT flip Orchestra back to Active.
    let stale_before_light = rover_actor.latest_snapshot();
    assert!(
        orch_actor
            .command(req(PowerAction::SetLightSleep))
            .await
            .unwrap()
            .accepted
    );
    assert!(
        !orch_actor
            .report_rover_state(stale_before_light)
            .await
            .unwrap()
            .state_changed
    );
    assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::LightSleep);

    // 4. Stale Error snapshot delivered after Wake error recovery must NOT flip Orchestra back to Error.
    rover_ctl.fail_next(MockOp::ParamSet, MockFailureKind::Cli("boom".into()));
    assert!(
        !orch_actor
            .command(req(PowerAction::Wake))
            .await
            .unwrap()
            .accepted
    );
    assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Error);
    let stale_error = rover_actor.latest_snapshot();
    assert_eq!(stale_error.mode, PowerMode::Error);

    assert!(
        orch_actor
            .command(req(PowerAction::Wake))
            .await
            .unwrap()
            .accepted
    );
    assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Active);
    assert!(
        !orch_actor
            .report_rover_state(stale_error)
            .await
            .unwrap()
            .state_changed
    );
    assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Active);
}

#[tokio::test]
async fn c1_equal_watermark_heartbeat_recovers_unreachable_and_local_error_and_newer_snapshots_pass(
) {
    struct FlakyTransportSink {
        inner: RoverActorSink,
        fail_next: std::sync::atomic::AtomicBool,
    }

    #[async_trait]
    impl RoverCommandSink for FlakyTransportSink {
        async fn send_command(&self, req: &PowerCommandRequest) -> eyre::Result<PowerCommandReply> {
            if self
                .fail_next
                .swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                return Err(eyre::Report::new(
                    super::types::RoverTransportError::Unreachable("transient blip".into()),
                ));
            }
            self.inner.send_command(req).await
        }
    }

    // Part 1: command(T1) -> transport failure -> heartbeat(T1) recovers for Standby, LightSleep, Active;
    // strictly older (< T1) stays rejected.
    for target_mode in [PowerMode::Standby, PowerMode::LightSleep, PowerMode::Active] {
        let r_dir = TempDir::new().unwrap();
        let o_dir = TempDir::new().unwrap();
        let rover_ctl = Arc::new(MockDoraCtl::new());
        let orch_ctl = Arc::new(MockDoraCtl::new());
        let clock = Arc::new(ManualClock::new(1_700_000_000_000));

        let rover = RoverPowerController::new(
            "rover-kiwi",
            "rover-kiwi",
            "rover-kiwi/rover-kiwi-dataflow.yml",
            rover_ctl,
            Arc::new(RecordingOutPruner::new()),
            PowerStateStore::new(r_dir.path().join("rover-state.json")),
            clock.clone(),
        );
        let rover_actor = PowerActor::spawn(rover);
        let sink = Arc::new(FlakyTransportSink {
            inner: RoverActorSink(rover_actor.clone()),
            fail_next: std::sync::atomic::AtomicBool::new(false),
        });
        let orch = OrchestraPowerCoordinator::new(
            "orchestra",
            vec!["rover-kiwi".into()],
            orch_ctl,
            sink.clone(),
            PowerStateStore::new(o_dir.path().join("orch-state.json")),
            clock.clone(),
        );
        let orch_actor = PowerActor::spawn(orch);

        // Capture a strictly older snapshot (< T1) from Rover before transitioning to target_mode @ T1.
        let older_snap = rover_actor.latest_snapshot();
        match target_mode {
            PowerMode::Standby => {
                assert!(
                    orch_actor
                        .command(req(PowerAction::SetStandby {
                            cycle_interval_s: Some(300),
                        }))
                        .await
                        .unwrap()
                        .accepted
                );
            }
            PowerMode::LightSleep => {
                assert!(
                    orch_actor
                        .command(req(PowerAction::SetLightSleep))
                        .await
                        .unwrap()
                        .accepted
                );
            }
            PowerMode::Active => {
                // Transition Standby -> Wake so last_rover_snapshot_ms = T1 is recorded on Active.
                assert!(
                    orch_actor
                        .command(req(PowerAction::SetStandby {
                            cycle_interval_s: Some(300),
                        }))
                        .await
                        .unwrap()
                        .accepted
                );
                assert!(
                    orch_actor
                        .command(req(PowerAction::Wake))
                        .await
                        .unwrap()
                        .accepted
                );
            }
            _ => unreachable!(),
        }
        let hb_t1 = rover_actor.latest_snapshot();
        assert_eq!(hb_t1.mode, target_mode);
        assert!(older_snap.updated_at_ms < hb_t1.updated_at_ms);

        // Next command fails transport -> Orchestra enters Unreachable while Rover remains at T1.
        sink.fail_next
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let next_cmd = match target_mode {
            PowerMode::Standby => PowerAction::Wake,
            PowerMode::LightSleep | PowerMode::Active => PowerAction::SetStandby {
                cycle_interval_s: None,
            },
            _ => unreachable!(),
        };
        let failed = orch_actor.command(req(next_cmd)).await.unwrap();
        assert!(!failed.accepted);
        assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Unreachable);

        // Strictly older snapshot (< T1) must stay rejected even while Unreachable.
        let old_outcome = orch_actor.report_rover_state(older_snap).await.unwrap();
        assert!(!old_outcome.state_changed);
        assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Unreachable);

        // Equal-timestamp heartbeat (T1 == watermark) must recover Orchestra to target_mode.
        let recovered = orch_actor.report_rover_state(hb_t1).await.unwrap();
        assert!(
            recovered.state_changed,
            "heartbeat(T1) failed to recover Unreachable -> {target_mode:?}"
        );
        assert_eq!(orch_actor.latest_snapshot().mode, target_mode);
    }

    // Part 2: Orchestra local Error (STT param_set fails after Wake succeeded on Rover @ T1)
    // retries reconciliation on the next Rover Active @ T1 heartbeat.
    {
        let r_dir = TempDir::new().unwrap();
        let o_dir = TempDir::new().unwrap();
        let rover_ctl = Arc::new(MockDoraCtl::new());
        let orch_ctl = Arc::new(MockDoraCtl::new());
        let clock = Arc::new(ManualClock::new(1_700_000_000_000));
        let rover = RoverPowerController::new(
            "rover-kiwi",
            "rover-kiwi",
            "rover-kiwi/rover-kiwi-dataflow.yml",
            rover_ctl,
            Arc::new(RecordingOutPruner::new()),
            PowerStateStore::new(r_dir.path().join("rover-state.json")),
            clock.clone(),
        );
        let rover_actor = PowerActor::spawn(rover);
        let orch = OrchestraPowerCoordinator::new(
            "orchestra",
            vec!["rover-kiwi".into()],
            orch_ctl.clone(),
            Arc::new(RoverActorSink(rover_actor.clone())),
            PowerStateStore::new(o_dir.path().join("orch-state.json")),
            clock,
        );
        let orch_actor = PowerActor::spawn(orch);

        assert!(
            orch_actor
                .command(req(PowerAction::SetStandby {
                    cycle_interval_s: Some(300),
                }))
                .await
                .unwrap()
                .accepted
        );
        // Fail STT param_set locally on Orchestra after Rover Wake succeeds at T1.
        orch_ctl.fail_next(
            MockOp::ParamSet,
            MockFailureKind::Cli("stt transient".into()),
        );
        let wake_fail = orch_actor.command(req(PowerAction::Wake)).await.unwrap();
        assert!(!wake_fail.accepted);
        assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Error);
        let rover_active_t1 = rover_actor.latest_snapshot();
        assert_eq!(rover_active_t1.mode, PowerMode::Active);

        // Next unchanged Active @ T1 heartbeat retries STT param_set and recovers Orchestra.
        let recovered = orch_actor
            .report_rover_state(rover_active_t1)
            .await
            .unwrap();
        assert!(recovered.state_changed);
        assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Active);
    }

    // Part 3: Newer (> T1) Rover Error, Standby, and LightSleep snapshots pass the watermark.
    {
        let o_dir = TempDir::new().unwrap();
        let orch_ctl = Arc::new(MockDoraCtl::new());
        let sink = Arc::new(MockRoverCommandSink::new());
        let clock = Arc::new(ManualClock::new(1_700_000_000_000));
        let orch = OrchestraPowerCoordinator::new(
            "orchestra",
            vec!["rover-kiwi".into()],
            orch_ctl,
            sink.clone(),
            PowerStateStore::new(o_dir.path().join("orch-state.json")),
            clock.clone(),
        );
        let orch_actor = PowerActor::spawn(orch);

        // Seed watermark via an Error snapshot at T1.
        let mut t = clock.now_ms();
        let mk_snap = |mode: PowerMode, ts: u64, err: Option<&str>| {
            robo_rover_lib::types::PowerStateSnapshot {
                protocol_version: POWER_PROTOCOL_VERSION,
                entity_id: "rover-kiwi".into(),
                role: robo_rover_lib::types::PowerRole::Rover,
                mode,
                reason: PowerReason::Manual,
                cycle_interval_s: 300,
                next_cycle_at_ms: None,
                active_cycle_id: None,
                last_error: err.map(str::to_string),
                updated_at_ms: ts,
                boot_id: None,
            }
        };

        t += 100;
        let err_out = orch_actor
            .report_rover_state(mk_snap(PowerMode::Error, t, Some("rover boom")))
            .await
            .unwrap();
        assert!(err_out.state_changed);
        assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Error);

        // Unreachable -> newer Standby (> T) passes watermark and recovers.
        assert!(
            orch_actor
                .command(req(PowerAction::Wake))
                .await
                .unwrap()
                .accepted
        );
        sink.fail_next(super::types::RoverTransportError::Unreachable(
            "blip".into(),
        ));
        assert!(
            !orch_actor
                .command(req(PowerAction::SetLightSleep))
                .await
                .unwrap()
                .accepted
        );
        assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Unreachable);

        t += 100;
        let standby_out = orch_actor
            .report_rover_state(mk_snap(PowerMode::Standby, t, None))
            .await
            .unwrap();
        assert!(standby_out.state_changed);
        assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Standby);

        // Unreachable -> newer LightSleep (> T) passes watermark and recovers.
        sink.fail_next(super::types::RoverTransportError::Unreachable(
            "blip".into(),
        ));
        assert!(
            !orch_actor
                .command(req(PowerAction::Wake))
                .await
                .unwrap()
                .accepted
        );
        assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Unreachable);

        t += 100;
        let light_out = orch_actor
            .report_rover_state(mk_snap(PowerMode::LightSleep, t, None))
            .await
            .unwrap();
        assert!(light_out.state_changed);
        assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::LightSleep);
    }

    // Part 4: CycleClip crash-restore starts a new Rover report sequence (new boot_id) so
    // Orchestra in Unreachable reconciles to Standby even under a frozen clock.
    {
        let r_dir = TempDir::new().unwrap();
        let o_dir = TempDir::new().unwrap();
        let rover_state_path = r_dir.path().join("rover-state.json");
        let rover_ctl = Arc::new(MockDoraCtl::new());
        let orch_ctl = Arc::new(MockDoraCtl::new());
        let clock = Arc::new(ManualClock::new(1_700_000_000_000));

        let rover = RoverPowerController::new(
            "rover-kiwi",
            "rover-kiwi",
            "rover-kiwi/rover-kiwi-dataflow.yml",
            rover_ctl.clone(),
            Arc::new(RecordingOutPruner::new()),
            PowerStateStore::new(&rover_state_path),
            clock.clone(),
        );
        let rover_actor = PowerActor::spawn(rover);
        let sink = Arc::new(FlakyTransportSink {
            inner: RoverActorSink(rover_actor.clone()),
            fail_next: std::sync::atomic::AtomicBool::new(false),
        });
        let orch = OrchestraPowerCoordinator::new(
            "orchestra",
            vec!["rover-kiwi".into()],
            orch_ctl,
            sink.clone(),
            PowerStateStore::new(o_dir.path().join("orch-state.json")),
            clock.clone(),
        );
        let orch_actor = PowerActor::spawn(orch);

        assert!(
            orch_actor
                .command(req(PowerAction::SetStandby {
                    cycle_interval_s: Some(300),
                }))
                .await
                .unwrap()
                .accepted
        );
        assert!(
            orch_actor
                .cycle_tick("rover-kiwi", "cyc-crash", 10)
                .await
                .unwrap()
                .reply
                .accepted
        );
        // Transport fails on StopToStandby -> Orchestra becomes Unreachable while Rover persisted CycleClip @ T2.
        sink.fail_next
            .store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(
            !orch_actor
                .command(req(PowerAction::StopToStandby))
                .await
                .unwrap()
                .accepted
        );
        assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Unreachable);

        // Rover reboots under frozen clock; restore_snapshot rewrites CycleClip -> Standby.
        let restarted_rover = RoverPowerController::new(
            "rover-kiwi",
            "rover-kiwi",
            "rover-kiwi/rover-kiwi-dataflow.yml",
            rover_ctl,
            Arc::new(RecordingOutPruner::new()),
            PowerStateStore::new(&rover_state_path),
            clock,
        );
        let restored_snap = restarted_rover.snapshot().clone();
        assert_eq!(restored_snap.mode, PowerMode::Standby);
        let recovered = orch_actor.report_rover_state(restored_snap).await.unwrap();
        assert!(recovered.state_changed);
        assert_eq!(orch_actor.latest_snapshot().mode, PowerMode::Standby);
    }
}

#[tokio::test]
async fn w1_far_future_timestamps_neither_change_state_nor_latch_watermark() {
    struct FutureReplySink {
        reply_ts_ms: u64,
    }

    #[async_trait]
    impl RoverCommandSink for FutureReplySink {
        async fn send_command(&self, req: &PowerCommandRequest) -> eyre::Result<PowerCommandReply> {
            Ok(PowerCommandReply {
                protocol_version: POWER_PROTOCOL_VERSION,
                request_id: req.request_id.clone(),
                accepted: true,
                reason_code: None,
                detail: None,
                snapshot: Some(robo_rover_lib::types::PowerStateSnapshot {
                    protocol_version: POWER_PROTOCOL_VERSION,
                    entity_id: req.entity_id.clone(),
                    role: robo_rover_lib::types::PowerRole::Rover,
                    mode: PowerMode::Standby,
                    reason: PowerReason::Manual,
                    cycle_interval_s: 300,
                    next_cycle_at_ms: None,
                    active_cycle_id: None,
                    last_error: None,
                    updated_at_ms: self.reply_ts_ms,
                    boot_id: None,
                }),
            })
        }
    }

    let dir = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let far_future_ts = clock.now_ms() + super::types::MAX_ROVER_CLOCK_FUTURE_SKEW_MS + 1;
    let orch = OrchestraPowerCoordinator::new(
        "orchestra",
        vec!["rover-kiwi".into()],
        Arc::new(MockDoraCtl::new()),
        Arc::new(FutureReplySink {
            reply_ts_ms: far_future_ts,
        }),
        PowerStateStore::new(dir.path().join("orch-state.json")),
        clock.clone(),
    );
    let actor = PowerActor::spawn(orch);

    // 1. Command reply with far-future updated_at_ms succeeds, but must NOT latch watermark.
    assert!(
        actor
            .command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            }))
            .await
            .unwrap()
            .accepted
    );
    assert_eq!(actor.latest_snapshot().mode, PowerMode::Standby);

    let mk_snap = |mode: PowerMode, ts: u64| robo_rover_lib::types::PowerStateSnapshot {
        protocol_version: POWER_PROTOCOL_VERSION,
        entity_id: "rover-kiwi".into(),
        role: robo_rover_lib::types::PowerRole::Rover,
        mode,
        reason: PowerReason::PartitionAutoWake,
        cycle_interval_s: 300,
        next_cycle_at_ms: None,
        active_cycle_id: None,
        last_error: None,
        updated_at_ms: ts,
        boot_id: None,
    };

    // 2. Pubsub snapshots beyond MAX_ROVER_CLOCK_FUTURE_SKEW_MS (including u64::MAX) must NOT change
    // state or latch watermark.
    for bogus_ts in [far_future_ts, u64::MAX] {
        let out = actor
            .report_rover_state(mk_snap(PowerMode::Active, bogus_ts))
            .await
            .unwrap();
        assert!(!out.state_changed);
        assert_eq!(actor.latest_snapshot().mode, PowerMode::Standby);
    }

    // 3. Normal PartitionAutoWake at now + 1 still reconciles (proving watermark was not latched).
    let valid_out = actor
        .report_rover_state(mk_snap(PowerMode::Active, clock.now_ms() + 1))
        .await
        .unwrap();
    assert!(valid_out.state_changed);
    assert_eq!(actor.latest_snapshot().mode, PowerMode::Active);

    // 4. Legitimate clock skew up to MAX_ROVER_CLOCK_FUTURE_SKEW_MS is accepted.
    assert!(
        actor
            .command(req(PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            }))
            .await
            .unwrap()
            .accepted
    );
    let max_skew_ts = clock.now_ms() + super::types::MAX_ROVER_CLOCK_FUTURE_SKEW_MS;
    let skew_out = actor
        .report_rover_state(mk_snap(PowerMode::Active, max_skew_ts))
        .await
        .unwrap();
    assert!(skew_out.state_changed);
    assert_eq!(actor.latest_snapshot().mode, PowerMode::Active);
}

#[tokio::test]
async fn hung_rover_a_command_does_not_block_rover_b_commands_or_reconciliation() {
    struct GatedEntitySink {
        gated_entity: String,
        gated_action_wake: bool,
        entered_tx: AsyncMutex<Option<oneshot::Sender<()>>>,
        release_rx: AsyncMutex<Option<oneshot::Receiver<()>>>,
        inner: MockRoverCommandSink,
    }

    #[async_trait]
    impl RoverCommandSink for GatedEntitySink {
        async fn send_command(&self, req: &PowerCommandRequest) -> eyre::Result<PowerCommandReply> {
            if req.entity_id == self.gated_entity
                && (!self.gated_action_wake || matches!(req.action, PowerAction::Wake))
            {
                if let Some(tx) = self.entered_tx.lock().await.take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.release_rx.lock().await.take() {
                    let _ = rx.await;
                }
            }
            self.inner.send_command(req).await
        }
    }

    let req_for = |entity_id: &str, action: PowerAction| PowerCommandRequest {
        protocol_version: POWER_PROTOCOL_VERSION,
        request_id: Uuid::new_v4().to_string(),
        entity_id: entity_id.into(),
        reason: None,
        action,
    };

    let dir = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(1_700_000_000_000));
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    let sink = Arc::new(GatedEntitySink {
        gated_entity: "rover-a".into(),
        gated_action_wake: true,
        entered_tx: AsyncMutex::new(Some(entered_tx)),
        release_rx: AsyncMutex::new(Some(release_rx)),
        inner: MockRoverCommandSink::new(),
    });
    let orch = OrchestraPowerCoordinator::new(
        "orchestra",
        vec!["rover-a".into(), "rover-b".into()],
        Arc::new(MockDoraCtl::new()),
        sink,
        PowerStateStore::new(dir.path().join("orch-state.json")),
        clock.clone(),
    );
    let actor = PowerActor::spawn(orch);

    assert!(
        actor
            .command(req_for(
                "rover-a",
                PowerAction::SetStandby {
                    cycle_interval_s: Some(300),
                }
            ))
            .await
            .unwrap()
            .accepted
    );
    assert!(
        actor
            .command(req_for(
                "rover-b",
                PowerAction::SetStandby {
                    cycle_interval_s: Some(300),
                }
            ))
            .await
            .unwrap()
            .accepted
    );

    // Launch hung Wake on rover-a and wait until rover-a's sink call is in-flight.
    let a_actor = actor.clone();
    let a_wake_task = tokio::spawn(async move {
        a_actor
            .command(req_for("rover-a", PowerAction::Wake))
            .await
            .unwrap()
    });
    tokio::time::timeout(Duration::from_secs(2), entered_rx)
        .await
        .expect("rover-a Wake did not enter sink")
        .unwrap();

    // Also queue a second command on rover-a to prove per-rover serialization still holds.
    let a_actor2 = actor.clone();
    let a_standby_task = tokio::spawn(async move {
        a_actor2
            .command(req_for(
                "rover-a",
                PowerAction::SetStandby {
                    cycle_interval_s: None,
                },
            ))
            .await
            .unwrap()
    });
    tokio::task::yield_now().await;
    assert!(!a_standby_task.is_finished());

    // While rover-a's Wake is hung, rover-b's commands and state reports MUST complete promptly.
    tokio::time::timeout(Duration::from_millis(500), async {
        let wake_b = actor
            .command(req_for("rover-b", PowerAction::Wake))
            .await
            .unwrap();
        assert!(wake_b.accepted);
        assert_eq!(wake_b.snapshot.unwrap().mode, PowerMode::Active);

        let sleep_b = actor
            .command(req_for("rover-b", PowerAction::SetLightSleep))
            .await
            .unwrap();
        assert!(sleep_b.accepted);
        assert_eq!(sleep_b.snapshot.unwrap().mode, PowerMode::LightSleep);

        clock.advance_secs(5);
        let rep_b = actor
            .report_rover_state(robo_rover_lib::types::PowerStateSnapshot {
                protocol_version: POWER_PROTOCOL_VERSION,
                entity_id: "rover-b".into(),
                role: robo_rover_lib::types::PowerRole::Rover,
                mode: PowerMode::Standby,
                reason: PowerReason::Manual,
                cycle_interval_s: 450,
                next_cycle_at_ms: None,
                active_cycle_id: None,
                last_error: None,
                updated_at_ms: clock.now_ms(),
                boot_id: None,
            })
            .await
            .unwrap();
        assert!(rep_b.state_changed);
        assert_eq!(rep_b.snapshot.unwrap().mode, PowerMode::Standby);
    })
    .await
    .expect("rover-b commands/reports must not block behind hung rover-a command");

    // Unknown entity rejection also returns promptly without waiting on rover-a.
    let bad = tokio::time::timeout(
        Duration::from_millis(250),
        actor.command(req_for("rover-unknown", PowerAction::GetState)),
    )
    .await
    .expect("unknown entity must not block behind rover-a")
    .unwrap();
    assert!(!bad.accepted);
    assert_eq!(bad.reason_code, Some(PowerReasonCode::InvalidEntity));

    // Releasing rover-a lets Wake finish first, then serialized SetStandby runs right after.
    let _ = release_tx.send(());
    let (a_wake_reply, a_standby_reply) = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::join!(a_wake_task, a_standby_task)
    })
    .await
    .expect("rover-a tasks did not finish after release");
    let a_wake_reply = a_wake_reply.unwrap();
    let a_standby_reply = a_standby_reply.unwrap();
    assert!(a_wake_reply.accepted);
    assert_eq!(a_wake_reply.snapshot.unwrap().mode, PowerMode::Active);
    assert!(a_standby_reply.accepted);
    assert_eq!(a_standby_reply.snapshot.unwrap().mode, PowerMode::Standby);
}
