use robo_rover_lib::types::{
    PowerCommandReply, PowerMode, PowerReason, PowerReasonCode, PowerStateSnapshot,
};
use tracing::{debug, warn};
use uuid::Uuid;

use super::actor::SnapshotPublisher;
use super::helpers::{deadline_after_secs, reject_outcome, unchanged_ok_outcome, EntityUpdate};
use super::orchestra::OrchestraShared;
use super::types::{
    TransitionOutcome, ACTIVE_BOOT_STALE_MS, MAX_ROVER_CLOCK_FUTURE_SKEW_MS,
    POWER_MODE_ACTIVE_JSON, POWER_MODE_STANDBY_JSON,
};

impl OrchestraShared {
    pub(super) async fn handle_rover_state_reported(
        &self,
        reported: PowerStateSnapshot,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let req_id = Uuid::new_v4().to_string();
        let Some(current) = self.rover_snapshot(&reported.entity_id) else {
            return reject_outcome(
                req_id,
                PowerReasonCode::InvalidEntity,
                "unknown rover entity_id",
                None,
            );
        };
        if let Err(err) = reported.validate() {
            warn!(
                entity_id = %reported.entity_id,
                error = %err,
                "ignoring invalid rover state snapshot"
            );
            return reject_outcome(req_id, PowerReasonCode::InvalidRequest, err, Some(current));
        }
        // Reject implausibly far-future timestamps (> 24 h ahead of Orchestra) so they neither
        // change state nor latch the watermark.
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
        // W2 boot_id & watermark gating:
        // - Same boot_id: timestamps are strictly monotonic (`<=` is stale), except `==` is
        //   accepted in Unreachable/Error to recover transient transport or STT faults.
        //   Equal-timestamp steady-state heartbeats refresh `last_seen_orchestra_ms` so a live
        //   boot never looks stale.
        // - Different unretired boot_id when active watermark has a boot_id: allow retiring the
        //   active boot only if incoming `updated_at_ms` is strictly newer, OR Orchestra is already
        //   Unreachable, OR the active boot has been silent for >= ACTIVE_BOOT_STALE_MS (65 s,
        //   e.g. genuine restart after clock rollback). Otherwise reject the delayed unknown-boot
        //   report without retiring the live active boot.
        if let Some(mark) = self.current_watermark(&reported.entity_id) {
            if mark.boot_id == reported.boot_id {
                if reported.updated_at_ms > 0 {
                    let is_stale =
                        if matches!(current.mode, PowerMode::Unreachable | PowerMode::Error) {
                            reported.updated_at_ms < mark.updated_at_ms
                        } else {
                            reported.updated_at_ms <= mark.updated_at_ms
                        };
                    if is_stale {
                        if reported.updated_at_ms == mark.updated_at_ms {
                            self.touch_watermark_last_seen(
                                &reported.entity_id,
                                reported.boot_id.as_deref(),
                            );
                        }
                        debug!(
                            entity_id = %reported.entity_id,
                            reported_mode = ?reported.mode,
                            reported_updated_at_ms = reported.updated_at_ms,
                            last_rover_ms = mark.updated_at_ms,
                            "ignoring stale rover state snapshot"
                        );
                        return unchanged_ok_outcome(req_id, None, current);
                    }
                }
            } else if mark.boot_id.is_some() {
                let newer_ts = reported.updated_at_ms > mark.updated_at_ms;
                let active_unreachable = current.mode == PowerMode::Unreachable;
                let active_stale = self
                    .clock
                    .now_ms()
                    .saturating_sub(mark.last_seen_orchestra_ms)
                    >= ACTIVE_BOOT_STALE_MS;
                if !(newer_ts || active_unreachable || active_stale) {
                    debug!(
                        entity_id = %reported.entity_id,
                        active_boot_id = ?mark.boot_id,
                        incoming_boot_id = ?reported.boot_id,
                        active_updated_at_ms = mark.updated_at_ms,
                        incoming_updated_at_ms = reported.updated_at_ms,
                        "ignoring delayed/older report from unknown boot_id while active boot is live"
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
            let _stt_guard = self.stt_mu.lock().await;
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
        // The report passed staleness/boot checks, so the rover is authoritative. Adopting Standby
        // from settled/Error/Unreachable modes recovers lost replies and transient STT faults (W3).
        let interval_changed = current.mode == PowerMode::Standby
            && reported.cycle_interval_s != current.cycle_interval_s;
        if reported.mode == PowerMode::Standby
            && (interval_changed
                || matches!(
                    current.mode,
                    PowerMode::Active
                        | PowerMode::LightSleep
                        | PowerMode::Unreachable
                        | PowerMode::Error
                ))
        {
            let _stt_guard = self.stt_mu.lock().await;
            if !interval_changed && self.all_other_rovers_in_standby(&reported.entity_id) {
                if let Err(err) = self.set_stt_power_mode(POWER_MODE_STANDBY_JSON).await {
                    return self
                        .fail_ctl_to_error(&reported.entity_id, req_id, reported.reason, err, tx)
                        .await;
                }
            }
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
            return self.ok_changed(req_id, snap, None, false);
        }
        // S1: Adopt Rover LightSleep from stale Standby/Unreachable/Error (restoring STT active and
        // cancelling any standby cycle deadline) as well as Active and LightSleep interval sync.
        let light_sleep_interval_changed = current.mode == PowerMode::LightSleep
            && reported.cycle_interval_s != current.cycle_interval_s;
        if reported.mode == PowerMode::LightSleep
            && (light_sleep_interval_changed
                || matches!(
                    current.mode,
                    PowerMode::Active
                        | PowerMode::Standby
                        | PowerMode::Unreachable
                        | PowerMode::Error
                ))
        {
            let _stt_guard = self.stt_mu.lock().await;
            if matches!(
                current.mode,
                PowerMode::Standby | PowerMode::Unreachable | PowerMode::Error
            ) {
                if let Err(err) = self.set_stt_power_mode(POWER_MODE_ACTIVE_JSON).await {
                    return self
                        .fail_ctl_to_error(&reported.entity_id, req_id, reported.reason, err, tx)
                        .await;
                }
            }
            let snap = self
                .commit_reconciled_state(
                    &reported,
                    PowerMode::LightSleep,
                    None,
                    current.last_error.filter(|_| light_sleep_interval_changed),
                    tx,
                )
                .await;
            return self.ok_changed(req_id, snap, None, !light_sleep_interval_changed);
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
        &self,
        reported: &PowerStateSnapshot,
        mode: PowerMode,
        next_cycle_at_ms: Option<u64>,
        last_error: Option<String>,
        tx: Option<&SnapshotPublisher>,
    ) -> PowerStateSnapshot {
        self.record_rover_watermark(reported);
        // Orchestra schedules the cycle clips, so it must adopt the interval the rover saved.
        self.commit_entity_with_interval(
            &reported.entity_id,
            EntityUpdate {
                mode,
                reason: reported.reason,
                next_cycle_at_ms,
                active_cycle_id: None,
                last_error,
            },
            Some(reported.cycle_interval_s),
            tx,
        )
        .await
    }

    pub(super) async fn handle_rover_unreachable(
        &self,
        entity_id: &str,
        detail: Option<String>,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let req_id = Uuid::new_v4().to_string();
        let Some(current) = self.rover_snapshot(entity_id) else {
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
        &self,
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
        {
            let mut st = self.state.lock().expect("orchestra state lock");
            let reverted_from_transient = st
                .rovers
                .get(entity_id)
                .is_some_and(|s| s != &prev_snapshot);
            st.rovers
                .insert(entity_id.to_string(), prev_snapshot.clone());
            if reverted_from_transient {
                if let Some(tx) = tx {
                    let all: Vec<PowerStateSnapshot> = self
                        .managed_rovers
                        .iter()
                        .filter_map(|id| st.rovers.get(id).cloned())
                        .collect();
                    tx.publish(prev_snapshot.clone(), all);
                }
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
