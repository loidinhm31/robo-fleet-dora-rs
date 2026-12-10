use robo_rover_lib::types::{
    PowerCommandReply, PowerMode, PowerReason, PowerReasonCode, PowerStateSnapshot,
};
use tracing::{debug, warn};
use uuid::Uuid;

use super::actor::SnapshotPublisher;
use super::helpers::{deadline_after_secs, reject_outcome, unchanged_ok_outcome, EntityUpdate};
use super::orchestra::OrchestraPowerCoordinator;
use super::types::{
    TransitionOutcome, MAX_ROVER_CLOCK_FUTURE_SKEW_MS, POWER_MODE_ACTIVE_JSON,
    POWER_MODE_STANDBY_JSON,
};

impl OrchestraPowerCoordinator {
    pub(super) async fn handle_rover_state_reported(
        &mut self,
        reported: PowerStateSnapshot,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let req_id = Uuid::new_v4().to_string();
        let Some(current) = self.rovers.get(&reported.entity_id).cloned() else {
            return reject_outcome(
                req_id,
                PowerReasonCode::InvalidEntity,
                "unknown rover entity_id",
                None,
            );
        };
        // Reject implausibly far-future timestamps so they neither change state nor latch the watermark.
        if self.is_implausible_future_timestamp(reported.updated_at_ms) {
            warn!(
                entity_id = %reported.entity_id,
                reported_mode = ?reported.mode,
                reported_updated_at_ms = reported.updated_at_ms,
                orchestra_now_ms = self.clock.now_ms(),
                max_future_skew_ms = MAX_ROVER_CLOCK_FUTURE_SKEW_MS,
                "ignoring rover state snapshot with implausibly far-future timestamp"
            );
            return unchanged_ok_outcome(req_id, None, current);
        }
        // Ignore stale asynchronous pubsub snapshots older than the latest Rover-originated
        // snapshot. While Orchestra is Unreachable or in Error, allow equal timestamps (`==`)
        // so unchanged Rover heartbeats recover transient transport or local STT faults.
        if reported.updated_at_ms > 0 {
            if let Some(&last_rover_ms) = self.last_rover_snapshot_ms.get(&reported.entity_id) {
                let is_stale = if matches!(current.mode, PowerMode::Unreachable | PowerMode::Error)
                {
                    reported.updated_at_ms < last_rover_ms
                } else {
                    reported.updated_at_ms <= last_rover_ms
                };
                if is_stale {
                    debug!(
                        entity_id = %reported.entity_id,
                        reported_mode = ?reported.mode,
                        reported_updated_at_ms = reported.updated_at_ms,
                        last_rover_ms,
                        "ignoring stale rover state snapshot"
                    );
                    return unchanged_ok_outcome(req_id, None, current);
                }
            }
        }
        // F5: Partition auto-wake reconciliation on Orchestra.
        if matches!(
            current.mode,
            PowerMode::Standby | PowerMode::LightSleep | PowerMode::Unreachable | PowerMode::Error
        ) && reported.mode == PowerMode::Active
        {
            if let Err(err) = self.set_stt_power_mode(POWER_MODE_ACTIVE_JSON).await {
                return self
                    .fail_ctl_to_error(&reported.entity_id, req_id, reported.reason, err, tx)
                    .await;
            }
            self.record_rover_watermark(&reported.entity_id, reported.updated_at_ms);
            let snap = self
                .commit_entity(
                    &reported.entity_id,
                    EntityUpdate {
                        mode: PowerMode::Active,
                        reason: reported.reason,
                        next_cycle_at_ms: None,
                        active_cycle_id: None,
                        last_error: None,
                    },
                    tx,
                )
                .await;
            return self.ok_changed(req_id, snap, None, true);
        }
        if current.mode == PowerMode::Unreachable && reported.mode == PowerMode::Standby {
            // Recompute next_cycle_at_ms from Orchestra's clock to avoid rover clock skew.
            self.record_rover_watermark(&reported.entity_id, reported.updated_at_ms);
            let next_at = Some(deadline_after_secs(
                self.clock.now_ms(),
                current.cycle_interval_s,
            ));
            let snap = self
                .commit_entity(
                    &reported.entity_id,
                    EntityUpdate {
                        mode: PowerMode::Standby,
                        reason: reported.reason,
                        next_cycle_at_ms: next_at,
                        active_cycle_id: None,
                        last_error: None,
                    },
                    tx,
                )
                .await;
            if self.all_rovers_in_standby() {
                if let Err(err) = self.set_stt_power_mode(POWER_MODE_STANDBY_JSON).await {
                    return self
                        .fail_ctl_to_error(&reported.entity_id, req_id, reported.reason, err, tx)
                        .await;
                }
            }
            return self.ok_changed(req_id, snap, None, false);
        }
        if current.mode == PowerMode::Unreachable && reported.mode == PowerMode::LightSleep {
            self.record_rover_watermark(&reported.entity_id, reported.updated_at_ms);
            let snap = self
                .commit_entity(
                    &reported.entity_id,
                    EntityUpdate {
                        mode: PowerMode::LightSleep,
                        reason: reported.reason,
                        next_cycle_at_ms: None,
                        active_cycle_id: None,
                        last_error: None,
                    },
                    tx,
                )
                .await;
            return self.ok_changed(req_id, snap, None, false);
        }
        if reported.mode == PowerMode::Error && current.mode != PowerMode::Error {
            self.record_rover_watermark(&reported.entity_id, reported.updated_at_ms);
            let snap = self
                .commit_entity(
                    &reported.entity_id,
                    EntityUpdate {
                        mode: PowerMode::Error,
                        reason: reported.reason,
                        next_cycle_at_ms: None,
                        active_cycle_id: None,
                        last_error: reported.last_error,
                    },
                    tx,
                )
                .await;
            return self.ok_changed(req_id, snap, None, true);
        }
        if current.mode == reported.mode {
            self.record_rover_watermark(&reported.entity_id, reported.updated_at_ms);
        }
        unchanged_ok_outcome(req_id, None, current)
    }

    pub(super) async fn handle_rover_unreachable(
        &mut self,
        entity_id: &str,
        detail: Option<String>,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let req_id = Uuid::new_v4().to_string();
        let Some(current) = self.rovers.get(entity_id).cloned() else {
            return reject_outcome(
                req_id,
                PowerReasonCode::InvalidEntity,
                "unknown entity_id",
                None,
            );
        };
        if current.mode == PowerMode::Unreachable {
            return unchanged_ok_outcome(req_id, Some(PowerReasonCode::AlreadyInState), current);
        }
        let msg = detail.unwrap_or_else(|| "rover heartbeat timed out".into());
        let snap = self
            .commit_entity(
                entity_id,
                EntityUpdate {
                    mode: PowerMode::Unreachable,
                    reason: current.reason,
                    next_cycle_at_ms: None,
                    active_cycle_id: None,
                    last_error: Some(msg),
                },
                tx,
            )
            .await;
        self.ok_changed(req_id, snap, None, true)
    }

    pub(super) async fn mirror_rover_rejection(
        &mut self,
        entity_id: &str,
        prev_snapshot: PowerStateSnapshot,
        reason: PowerReason,
        mut reply: PowerCommandReply,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let rover_errored = reply
            .snapshot
            .as_ref()
            .is_some_and(|s| s.mode == PowerMode::Error);
        if rover_errored {
            let msg = reply
                .detail
                .clone()
                .or_else(|| reply.snapshot.as_ref().and_then(|s| s.last_error.clone()));
            let snap = self
                .commit_entity(
                    entity_id,
                    EntityUpdate {
                        mode: PowerMode::Error,
                        reason,
                        next_cycle_at_ms: None,
                        active_cycle_id: None,
                        last_error: msg,
                    },
                    tx,
                )
                .await;
            reply.snapshot = Some(snap.clone());
            return TransitionOutcome {
                reply,
                snapshot: Some(snap),
                state_changed: true,
                cycle_guard_deadline_ms: None,
                cancel_cycle_timer: true,
            };
        }
        let reverted_from_transient = self
            .rovers
            .get(entity_id)
            .is_some_and(|s| s != &prev_snapshot);
        self.rovers
            .insert(entity_id.to_string(), prev_snapshot.clone());
        if reverted_from_transient {
            if let Some(tx) = tx {
                tx.publish(prev_snapshot.clone(), self.all_snapshots());
            }
        }
        reply.snapshot = Some(prev_snapshot.clone());
        TransitionOutcome {
            reply,
            snapshot: Some(prev_snapshot),
            state_changed: false,
            cycle_guard_deadline_ms: None,
            cancel_cycle_timer: false,
        }
    }
}
