use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use robo_rover_lib::types::{PowerMode, PowerStateSnapshot};
use tokio::sync::watch;
use tokio::task::JoinSet;
use tracing::{debug, warn};
use uuid::Uuid;

use crate::state_machine::{Clock, PowerActorHandle, TransitionOutcome};

enum ScheduledAction {
    CycleTick,
    GuardTimeout(String),
}

enum InFlightCall {
    CycleTick {
        entity_id: String,
        cycle_id: String,
        res: eyre::Result<TransitionOutcome>,
    },
    GuardTimeout {
        entity_id: String,
        cycle_id: String,
        res: eyre::Result<TransitionOutcome>,
    },
}

/// Drive per-rover standby cycle clip timers and 60 s hard guard timeouts on Orchestra.
pub async fn run_cycle_scheduler(
    actor: PowerActorHandle,
    clock: Arc<dyn Clock>,
    clip_seconds: u64,
    guard_duration: Duration,
    guard_retry_backoff: Duration,
    overdue_grace: Duration,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut all_rx = actor.subscribe_all();
    let guard_ms = u64::try_from(guard_duration.as_millis()).unwrap_or(u64::MAX);
    let retry_backoff_ms = u64::try_from(guard_retry_backoff.as_millis())
        .unwrap_or(u64::MAX)
        .max(1);
    let grace_ms = u64::try_from(overdue_grace.as_millis()).unwrap_or(u64::MAX);

    let mut active_guards: HashMap<String, (String, u64)> = HashMap::new();
    let mut overdue_grace_deadlines: HashMap<String, (u64, u64)> = HashMap::new();
    let mut in_flight_entities: HashSet<String> = HashSet::new();
    let mut in_flight_calls: JoinSet<InFlightCall> = JoinSet::new();

    // Arm 5 s startup grace for any persisted Standby rovers whose next_cycle_at_ms is already overdue.
    {
        let now_ms = clock.now_ms();
        let initial = all_rx.borrow_and_update().clone();
        for snap in &initial {
            if snap.mode == PowerMode::Standby {
                if let Some(next_at) = snap.next_cycle_at_ms {
                    if next_at <= now_ms {
                        overdue_grace_deadlines.insert(
                            snap.entity_id.clone(),
                            (next_at, now_ms.saturating_add(grace_ms)),
                        );
                    }
                }
            }
        }
    }

    loop {
        if *shutdown_rx.borrow() {
            break;
        }

        let snapshots = all_rx.borrow_and_update().clone();
        let now_ms = clock.now_ms();

        reconcile_guards(&snapshots, guard_ms, &mut active_guards);
        prune_overdue_grace(&snapshots, &mut overdue_grace_deadlines);

        let next_event = next_scheduled_action(
            &snapshots,
            &active_guards,
            &overdue_grace_deadlines,
            &in_flight_entities,
        );

        let sleep_dur = next_event
            .as_ref()
            .map(|(deadline_ms, _, _)| Duration::from_millis(deadline_ms.saturating_sub(now_ms)));

        tokio::select! {
            res = shutdown_rx.changed() => {
                if res.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            res = all_rx.changed() => {
                if res.is_err() {
                    break;
                }
            }
            Some(joined) = in_flight_calls.join_next(), if !in_flight_calls.is_empty() => {
                match joined {
                    Ok(InFlightCall::CycleTick { entity_id, cycle_id, res }) => {
                        in_flight_entities.remove(&entity_id);
                        match res {
                            Ok(outcome) => {
                                if let Some(fsm_guard) = outcome.cycle_guard_deadline_ms {
                                    let effective_guard = clock
                                        .now_ms()
                                        .saturating_add(guard_ms)
                                        .min(fsm_guard);
                                    active_guards.insert(entity_id, (cycle_id, effective_guard));
                                }
                            }
                            Err(err) => {
                                warn!(entity_id = %entity_id, error = %err, "cycle_tick actor call failed; exiting cycle scheduler");
                                break;
                            }
                        }
                    }
                    Ok(InFlightCall::GuardTimeout { entity_id, cycle_id, res }) => {
                        in_flight_entities.remove(&entity_id);
                        match res {
                            Ok(outcome) => {
                                let still_in_clip = outcome.snapshot.as_ref().is_some_and(|s| {
                                    s.entity_id == entity_id
                                        && s.mode == PowerMode::CycleClip
                                        && s.active_cycle_id.as_deref()
                                            == Some(cycle_id.as_str())
                                });
                                if still_in_clip {
                                    active_guards.insert(
                                        entity_id,
                                        (
                                            cycle_id,
                                            clock.now_ms().saturating_add(retry_backoff_ms),
                                        ),
                                    );
                                } else {
                                    active_guards.remove(&entity_id);
                                }
                            }
                            Err(err) => {
                                warn!(entity_id = %entity_id, error = %err, "cycle_timeout actor call failed; exiting cycle scheduler");
                                break;
                            }
                        }
                    }
                    Err(err) => {
                        warn!(error = %err, "cycle scheduler worker panicked; exiting");
                        break;
                    }
                }
            }
            _ = async {
                match sleep_dur {
                    Some(dur) => tokio::time::sleep(dur).await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                if let Some((_, entity_id, action)) = next_event {
                    in_flight_entities.insert(entity_id.clone());
                    let actor_clone = actor.clone();
                    match action {
                        ScheduledAction::CycleTick => {
                            overdue_grace_deadlines.remove(&entity_id);
                            let cycle_id = format!("cycle-{}", Uuid::new_v4());
                            debug!(entity_id = %entity_id, cycle_id = %cycle_id, clip_seconds, "firing standby cycle_tick");
                            in_flight_calls.spawn(async move {
                                let res = actor_clone.cycle_tick(&entity_id, &cycle_id, clip_seconds).await;
                                InFlightCall::CycleTick { entity_id, cycle_id, res }
                            });
                        }
                        ScheduledAction::GuardTimeout(cycle_id) => {
                            warn!(
                                entity_id = %entity_id,
                                cycle_id = %cycle_id,
                                "cycle clip hard guard timed out; stopping rover"
                            );
                            in_flight_calls.spawn(async move {
                                let res = actor_clone.cycle_timeout(&entity_id, &cycle_id).await;
                                InFlightCall::GuardTimeout { entity_id, cycle_id, res }
                            });
                        }
                    }
                }
            }
        }
    }

    in_flight_calls.shutdown().await;
}

fn reconcile_guards(
    snapshots: &[PowerStateSnapshot],
    guard_ms: u64,
    active_guards: &mut HashMap<String, (String, u64)>,
) {
    active_guards.retain(|entity_id, (cid, _)| {
        snapshots.iter().any(|s| {
            s.entity_id == *entity_id
                && s.mode == PowerMode::CycleClip
                && s.active_cycle_id.as_deref() == Some(cid.as_str())
        })
    });
    for snap in snapshots {
        if snap.mode == PowerMode::CycleClip {
            if let Some(cid) = &snap.active_cycle_id {
                let needs_insert = active_guards
                    .get(&snap.entity_id)
                    .is_none_or(|(existing, _)| existing != cid);
                if needs_insert {
                    active_guards.insert(
                        snap.entity_id.clone(),
                        (cid.clone(), snap.updated_at_ms.saturating_add(guard_ms)),
                    );
                }
            }
        }
    }
}

fn prune_overdue_grace(
    snapshots: &[PowerStateSnapshot],
    overdue_grace_deadlines: &mut HashMap<String, (u64, u64)>,
) {
    overdue_grace_deadlines.retain(|entity_id, (recorded_next, _)| {
        snapshots.iter().any(|s| {
            s.entity_id == *entity_id
                && s.mode == PowerMode::Standby
                && s.next_cycle_at_ms == Some(*recorded_next)
        })
    });
}

fn next_scheduled_action(
    snapshots: &[PowerStateSnapshot],
    active_guards: &HashMap<String, (String, u64)>,
    overdue_grace_deadlines: &HashMap<String, (u64, u64)>,
    in_flight_entities: &HashSet<String>,
) -> Option<(u64, String, ScheduledAction)> {
    let mut best: Option<(u64, String, ScheduledAction)> = None;
    for snap in snapshots {
        if in_flight_entities.contains(&snap.entity_id) {
            continue;
        }
        let candidate = match snap.mode {
            PowerMode::Standby => snap.next_cycle_at_ms.map(|next_at| {
                let deadline = overdue_grace_deadlines
                    .get(&snap.entity_id)
                    .map_or(next_at, |(_, grace)| *grace);
                (deadline, snap.entity_id.clone(), ScheduledAction::CycleTick)
            }),
            PowerMode::CycleClip => active_guards.get(&snap.entity_id).map(|(cid, deadline)| {
                (
                    *deadline,
                    snap.entity_id.clone(),
                    ScheduledAction::GuardTimeout(cid.clone()),
                )
            }),
            _ => None,
        };
        if let Some(cand) = candidate {
            let replace = best.as_ref().is_none_or(|cur| cand.0 < cur.0);
            if replace {
                best = Some(cand);
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dora_ctl::mock::MockDoraCtl;
    use crate::persistence::PowerStateStore;
    use crate::state_machine::{
        MockRoverCommandSink, OrchestraPowerCoordinator, PowerActor, SystemClock,
    };
    use robo_rover_lib::types::{
        PowerAction, PowerCommandRequest, PowerReasonCode, POWER_PROTOCOL_VERSION,
    };
    use tempfile::TempDir;

    fn standby_req() -> PowerCommandRequest {
        PowerCommandRequest {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: Uuid::new_v4().to_string(),
            entity_id: "rover-kiwi".to_string(),
            reason: None,
            action: PowerAction::SetStandby {
                cycle_interval_s: Some(300),
            },
        }
    }

    #[tokio::test]
    async fn rejected_guard_timeout_retries_with_backoff_without_spinning() {
        tokio::time::timeout(Duration::from_secs(5), async {
            let dir = TempDir::new().unwrap();
            let ctl = Arc::new(MockDoraCtl::new());
            let sink = Arc::new(MockRoverCommandSink::new());
            let clock = Arc::new(SystemClock);
            let coord = OrchestraPowerCoordinator::new(
                "orchestra",
                vec!["rover-kiwi".into()],
                ctl,
                sink.clone(),
                PowerStateStore::new(dir.path().join("orch-state.json")),
                clock.clone(),
            );
            let actor = PowerActor::spawn(coord);
            assert!(actor.command(standby_req()).await.unwrap().accepted);
            assert!(
                actor
                    .cycle_tick("rover-kiwi", "cyc-backoff", 10)
                    .await
                    .unwrap()
                    .reply
                    .accepted
            );
            sink.clear_calls();

            // Two consecutive BusyTransition rejections leave Orchestra in CycleClip.
            sink.reject_next(
                PowerReasonCode::BusyTransition,
                "rover busy 1",
                Some(PowerMode::CycleClip),
            );
            sink.reject_next(
                PowerReasonCode::BusyTransition,
                "rover busy 2",
                Some(PowerMode::CycleClip),
            );

            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let sched = tokio::spawn(run_cycle_scheduler(
                actor.clone(),
                clock,
                10,
                Duration::from_millis(40),
                Duration::from_millis(120),
                Duration::from_millis(50),
                shutdown_rx,
            ));

            // Wait for the initial guard timeout to fire and be rejected once.
            let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
            loop {
                if !sink.calls().is_empty() {
                    break;
                }
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "initial guard timeout did not fire"
                );
                tokio::time::sleep(Duration::from_millis(10)).await;
            }

            // During the 120ms backoff window, scheduler must not hot-spin StopToStandby.
            tokio::time::sleep(Duration::from_millis(60)).await;
            assert_eq!(
                sink.calls().len(),
                1,
                "expected backoff instead of zero-delay retry loop: {:?}",
                sink.calls()
            );

            // Subsequent backoff retries exhaust the second rejection and transition to Standby.
            let standby_deadline = tokio::time::Instant::now() + Duration::from_secs(2);
            loop {
                if actor.latest_snapshot().mode == PowerMode::Standby {
                    break;
                }
                assert!(
                    tokio::time::Instant::now() < standby_deadline,
                    "scheduler did not recover to Standby after backoff retries"
                );
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
            assert_eq!(sink.calls().len(), 3);

            let _ = shutdown_tx.send(true);
            sched.await.unwrap();
        })
        .await
        .expect("backoff test timed out");
    }

    #[tokio::test]
    async fn scheduler_exits_when_actor_mailbox_closes() {
        tokio::time::timeout(Duration::from_secs(5), async {
            let dir = TempDir::new().unwrap();
            let ctl = Arc::new(MockDoraCtl::new());
            let sink = Arc::new(MockRoverCommandSink::new());
            let clock = Arc::new(SystemClock);
            let coord = OrchestraPowerCoordinator::new(
                "orchestra",
                vec!["rover-kiwi".into()],
                ctl,
                sink,
                PowerStateStore::new(dir.path().join("orch-state.json")),
                clock.clone(),
            );
            let (actor, actor_join) = PowerActor::spawn_with_capacity(coord, 8);
            assert!(actor.command(standby_req()).await.unwrap().accepted);
            assert!(
                actor
                    .cycle_tick("rover-kiwi", "cyc-close", 10)
                    .await
                    .unwrap()
                    .reply
                    .accepted
            );

            let (_shutdown_tx, shutdown_rx) = watch::channel(false);
            let sched = tokio::spawn(run_cycle_scheduler(
                actor,
                clock,
                10,
                Duration::from_millis(40),
                Duration::from_millis(80),
                Duration::from_millis(50),
                shutdown_rx,
            ));

            actor_join.abort();
            let _ = actor_join.await;
            tokio::time::timeout(Duration::from_millis(500), sched)
                .await
                .expect("scheduler must exit promptly when actor mailbox closes")
                .unwrap();
        })
        .await
        .expect("closed mailbox test timed out");
    }

    #[tokio::test]
    async fn scheduler_exits_when_shutdown_sender_drops() {
        tokio::time::timeout(Duration::from_secs(5), async {
            let dir = TempDir::new().unwrap();
            let coord = OrchestraPowerCoordinator::new(
                "orchestra",
                vec!["rover-kiwi".into()],
                Arc::new(MockDoraCtl::new()),
                Arc::new(MockRoverCommandSink::new()),
                PowerStateStore::new(dir.path().join("orch-state.json")),
                Arc::new(SystemClock),
            );
            let actor = PowerActor::spawn(coord);
            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let sched = tokio::spawn(run_cycle_scheduler(
                actor,
                Arc::new(SystemClock),
                10,
                Duration::from_millis(40),
                Duration::from_millis(80),
                Duration::from_millis(50),
                shutdown_rx,
            ));

            tokio::task::yield_now().await;
            drop(shutdown_tx);
            tokio::time::timeout(Duration::from_millis(500), sched)
                .await
                .expect("scheduler must exit promptly when shutdown_tx is dropped")
                .unwrap();
        })
        .await
        .expect("dropped shutdown_tx test timed out");
    }

    #[tokio::test]
    async fn hung_rover_a_cycle_tick_does_not_block_rover_b_cycle_tick() {
        use crate::state_machine::{ManualClock, RoverCommandSink};
        use robo_rover_lib::types::{PowerCommandReply, PowerReason, PowerRole};
        use tokio::sync::{oneshot, Mutex as AsyncMutex};

        struct GatedCycleSink {
            entered_tx: AsyncMutex<Option<oneshot::Sender<()>>>,
            release_rx: AsyncMutex<Option<oneshot::Receiver<()>>>,
            inner: MockRoverCommandSink,
        }

        #[async_trait::async_trait]
        impl RoverCommandSink for GatedCycleSink {
            async fn send_command(
                &self,
                req: &PowerCommandRequest,
            ) -> eyre::Result<PowerCommandReply> {
                if req.entity_id == "rover-a"
                    && matches!(req.action, PowerAction::StartCycleClip { .. })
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

        tokio::time::timeout(Duration::from_secs(5), async {
            let dir = TempDir::new().unwrap();
            let clock = Arc::new(ManualClock::new(1_700_000_000_000));
            let (entered_tx, entered_rx) = oneshot::channel();
            let (release_tx, release_rx) = oneshot::channel();
            let sink = Arc::new(GatedCycleSink {
                entered_tx: AsyncMutex::new(Some(entered_tx)),
                release_rx: AsyncMutex::new(Some(release_rx)),
                inner: MockRoverCommandSink::new(),
            });
            let coord = OrchestraPowerCoordinator::new(
                "orchestra",
                vec!["rover-a".into(), "rover-b".into()],
                Arc::new(MockDoraCtl::new()),
                sink,
                PowerStateStore::new(dir.path().join("orch-state.json")),
                clock.clone(),
            );
            let actor = PowerActor::spawn(coord);

            for entity in ["rover-a", "rover-b"] {
                let r = PowerCommandRequest {
                    protocol_version: POWER_PROTOCOL_VERSION,
                    request_id: Uuid::new_v4().to_string(),
                    entity_id: entity.into(),
                    reason: Some(PowerReason::Manual),
                    action: PowerAction::SetStandby {
                        cycle_interval_s: Some(300),
                    },
                };
                assert!(actor.command(r).await.unwrap().accepted);
            }

            // Advance clock so rover-a & rover-b are both overdue; scheduler arms 20ms grace.
            clock.advance_secs(305);
            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let sched = tokio::spawn(run_cycle_scheduler(
                actor.clone(),
                clock.clone(),
                10,
                Duration::from_secs(60),
                Duration::from_secs(5),
                Duration::from_millis(20),
                shutdown_rx,
            ));

            // Wait until rover-a's StartCycleClip is hung inside sink.
            entered_rx.await.unwrap();

            // Even while rover-a's CycleTick is hung, rover-b's CycleTick MUST reach CycleClip promptly.
            let b_deadline = tokio::time::Instant::now() + Duration::from_secs(1);
            loop {
                let snaps = actor.latest_snapshots();
                let b_mode = snaps
                    .iter()
                    .find(|s| s.entity_id == "rover-b")
                    .map(|s| s.mode);
                if b_mode == Some(PowerMode::CycleClip) {
                    break;
                }
                assert!(
                    tokio::time::Instant::now() < b_deadline,
                    "rover-b CycleTick blocked by hung rover-a CycleTick: {snaps:?}"
                );
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            let a_mode = actor
                .latest_snapshots()
                .into_iter()
                .find(|s| s.entity_id == "rover-a")
                .map(|s| s.mode);
            assert_eq!(a_mode, Some(PowerMode::Standby));
            let _ = PowerRole::Orchestra;

            let _ = release_tx.send(());
            let _ = shutdown_tx.send(true);
            sched.await.unwrap();
        })
        .await
        .expect("cycle_scheduler multi-rover isolation test timed out");
    }
}
