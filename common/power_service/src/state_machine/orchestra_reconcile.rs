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
        if self.is_retired_boot_id(&reported.entity_id, reported.boot_id.as_deref()) {
            debug!(
                entity_id = %reported.entity_id,
                boot_id = ?reported.boot_id,
                "ignoring rover state snapshot from retired boot_id"
            );
            return unchanged_ok_outcome(req_id, None, current);
        }
        // Ignore stale asynchronous pubsub snapshots older than the latest one from the same Rover
        // process; a restarted Rover starts a new sequence. While Orchestra is Unreachable or in
        // Error, allow equal timestamps (`==`) so unchanged Rover heartbeats recover transient
        // transport or local STT faults.
        if reported.updated_at_ms > 0 {
            if let Some(last_rover_ms) = self
                .rover_watermarks
                .get(&reported.entity_id)
                .filter(|mark| mark.boot_id == reported.boot_id)
                .map(|mark| mark.updated_at_ms)
            {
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
        // F5: Partition auto-wake reconciliation on Orchestra, plus interval sync in Active.
        let active_interval_changed = current.mode == PowerMode::Active
            && reported.cycle_interval_s != current.cycle_interval_s;
        if reported.mode == PowerMode::Active
            && (active_interval_changed
                || matches!(
                    current.mode,
                    PowerMode::Standby
                        | PowerMode::LightSleep
                        | PowerMode::Unreachable
                        | PowerMode::Error
                ))
        {
            if !active_interval_changed {
                if let Err(err) = self.set_stt_power_mode(POWER_MODE_ACTIVE_JSON).await {
                    return self
                        .fail_ctl_to_error(&reported.entity_id, req_id, reported.reason, err, tx)
                        .await;
                }
            }
            let snap = self
                .commit_reconciled_state(
                    &reported,
                    PowerMode::Active,
                    None,
                    current.last_error.filter(|_| active_interval_changed),
                    tx,
                )
                .await;
            return self.ok_changed(req_id, snap, None, !active_interval_changed);
        }
        // The report passed the staleness check, so the rover is authoritative. Adopting it from
        // settled modes too recovers a command whose reply was lost after an older heartbeat had
        // already moved Orchestra back to the previous mode.
        // The same applies to a lost interval change while both sides are already in Standby.
        let interval_changed = current.mode == PowerMode::Standby
            && reported.cycle_interval_s != current.cycle_interval_s;
        if reported.mode == PowerMode::Standby
            && (interval_changed
                || matches!(
                    current.mode,
                    PowerMode::Active | PowerMode::LightSleep | PowerMode::Unreachable
                ))
        {
            // Recompute next_cycle_at_ms from Orchestra's clock to avoid rover clock skew.
            let next_at = Some(deadline_after_secs(
                self.clock.now_ms(),
                reported.cycle_interval_s,
            ));
            let snap = self
                .commit_reconciled_state(
                    &reported,
                    PowerMode::Standby,
                    next_at,
                    current.last_error.filter(|_| interval_changed),
                    tx,
                )
                .await;
            if !interval_changed && self.all_rovers_in_standby() {
                if let Err(err) = self.set_stt_power_mode(POWER_MODE_STANDBY_JSON).await {
                    return self
                        .fail_ctl_to_error(&reported.entity_id, req_id, reported.reason, err, tx)
                        .await;
                }
            }
            return self.ok_changed(req_id, snap, None, false);
        }
        let light_sleep_interval_changed = current.mode == PowerMode::LightSleep
            && reported.cycle_interval_s != current.cycle_interval_s;
        if reported.mode == PowerMode::LightSleep
            && (light_sleep_interval_changed
                || matches!(current.mode, PowerMode::Active | PowerMode::Unreachable))
        {
            let snap = self
                .commit_reconciled_state(
                    &reported,
                    PowerMode::LightSleep,
                    None,
                    current.last_error.filter(|_| light_sleep_interval_changed),
                    tx,
                )
                .await;
            return self.ok_changed(req_id, snap, None, false);
        }
        if reported.mode == PowerMode::Error && current.mode != PowerMode::Error {
            self.record_rover_watermark(&reported);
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
            self.record_rover_watermark(&reported);
        }
        unchanged_ok_outcome(req_id, None, current)
    }

    async fn commit_reconciled_state(
        &mut self,
        reported: &PowerStateSnapshot,
        mode: PowerMode,
        next_cycle_at_ms: Option<u64>,
        last_error: Option<String>,
        tx: Option<&SnapshotPublisher>,
    ) -> PowerStateSnapshot {
        self.record_rover_watermark(reported);
        // Orchestra schedules the cycle clips, so it must adopt the interval the rover saved.
        if let Some(rover) = self.rovers.get_mut(&reported.entity_id) {
            rover.cycle_interval_s = reported.cycle_interval_s;
        }
        self.commit_entity(
            &reported.entity_id,
            EntityUpdate {
                mode,
                reason: reported.reason,
                next_cycle_at_ms,
                active_cycle_id: None,
                last_error,
            },
            tx,
        )
        .await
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
