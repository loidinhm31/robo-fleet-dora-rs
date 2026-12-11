use robo_rover_lib::types::{
    PowerCommandReply, PowerCommandRequest, PowerMode, PowerReason, PowerReasonCode, PowerRole,
    PowerStateSnapshot,
};
use tracing::warn;

use super::actor::SnapshotPublisher;
use super::helpers::{
    make_reply, persist_snapshots_best_effort, reason_code_from_ctl_err,
    reason_code_from_transport_err, reject_outcome, EntityUpdate,
};
use super::orchestra::{OrchestraShared, OrchestraState, RoverWatermark};
use super::types::{
    TransitionOutcome, MAX_ROVER_CLOCK_FUTURE_SKEW_MS, ORCHESTRA_STT_NODE_ID, POWER_MODE_PARAM_KEY,
};

const MAX_RETIRED_BOOT_IDS: usize = 16;

impl OrchestraShared {
    pub(super) async fn send_rover_command(
        &self,
        req: &PowerCommandRequest,
    ) -> eyre::Result<PowerCommandReply> {
        let reply = self.rover_sink.send_command(req).await?;
        if let Some(snap) = reply.snapshot.as_ref() {
            if snap.role == PowerRole::Rover && snap.entity_id == req.entity_id {
                if reply.accepted || snap.mode == PowerMode::Error {
                    self.record_rover_watermark(snap);
                } else {
                    // A direct rejection still proves this boot is live, without advancing the
                    // watermark so the next heartbeat reconciles Orchestra.
                    self.unretire_boot_id(&snap.entity_id, snap.boot_id.as_deref());
                }
            }
        }
        Ok(reply)
    }

    pub(super) fn is_implausible_future_timestamp(&self, rover_updated_at_ms: u64) -> bool {
        rover_updated_at_ms
            > self
                .clock
                .now_ms()
                .saturating_add(MAX_ROVER_CLOCK_FUTURE_SKEW_MS)
    }

    fn unretire_boot_id_locked(st: &mut OrchestraState, entity_id: &str, boot_id: Option<&str>) {
        let Some(boot_id) = boot_id else {
            return;
        };
        if let Some(retired) = st.retired_boot_ids.get_mut(entity_id) {
            retired.retain(|id| id != boot_id);
        }
    }

    fn unretire_boot_id(&self, entity_id: &str, boot_id: Option<&str>) {
        let mut st = self.state.lock().expect("orchestra state lock");
        Self::unretire_boot_id_locked(&mut st, entity_id, boot_id);
    }

    pub(super) fn is_retired_boot_id(&self, entity_id: &str, boot_id: Option<&str>) -> bool {
        let Some(boot_id) = boot_id else {
            return false;
        };
        let st = self.state.lock().expect("orchestra state lock");
        st.retired_boot_ids
            .get(entity_id)
            .is_some_and(|retired| retired.iter().any(|id| id == boot_id))
    }

    pub(super) fn current_watermark(&self, entity_id: &str) -> Option<RoverWatermark> {
        self.state
            .lock()
            .expect("orchestra state lock")
            .rover_watermarks
            .get(entity_id)
            .cloned()
    }

    pub(super) fn touch_watermark_last_seen(&self, entity_id: &str, boot_id: Option<&str>) {
        let now_ms = self.clock.now_ms();
        let mut st = self.state.lock().expect("orchestra state lock");
        if let Some(mark) = st.rover_watermarks.get_mut(entity_id) {
            if mark.boot_id.as_deref() == boot_id {
                mark.last_seen_orchestra_ms = now_ms;
            }
        }
    }

    pub(super) fn record_rover_watermark(&self, report: &PowerStateSnapshot) {
        if report.updated_at_ms == 0 {
            return;
        }
        let now_ms = self.clock.now_ms();
        if self.is_implausible_future_timestamp(report.updated_at_ms) {
            warn!(
                entity_id = %report.entity_id,
                rover_updated_at_ms = report.updated_at_ms,
                orchestra_now_ms = now_ms,
                max_future_skew_ms = MAX_ROVER_CLOCK_FUTURE_SKEW_MS,
                "ignoring implausibly far-future rover timestamp for watermark"
            );
            return;
        }
        let mut st = self.state.lock().expect("orchestra state lock");
        if let Some(new_boot) = report.boot_id.as_deref() {
            // A direct command reply or valid boot takeover reclaims a retired boot_id.
            Self::unretire_boot_id_locked(&mut st, &report.entity_id, Some(new_boot));
            if let Some(old_boot) = st
                .rover_watermarks
                .get(&report.entity_id)
                .and_then(|mark| mark.boot_id.as_deref())
                .filter(|old| *old != new_boot)
                .map(str::to_string)
            {
                let retired = st
                    .retired_boot_ids
                    .entry(report.entity_id.clone())
                    .or_default();
                if !retired.iter().any(|id| id == &old_boot) {
                    if retired.len() >= MAX_RETIRED_BOOT_IDS {
                        retired.pop_front();
                    }
                    retired.push_back(old_boot);
                }
            }
        }
        let updated_at_ms = match st.rover_watermarks.get(&report.entity_id) {
            Some(mark) if mark.boot_id == report.boot_id => {
                mark.updated_at_ms.max(report.updated_at_ms)
            }
            _ => report.updated_at_ms,
        };
        st.rover_watermarks.insert(
            report.entity_id.clone(),
            RoverWatermark {
                boot_id: report.boot_id.clone(),
                updated_at_ms,
                last_seen_orchestra_ms: now_ms,
            },
        );
    }

    pub(super) async fn set_stt_power_mode(&self, json_value: &str) -> eyre::Result<()> {
        self.dora
            .param_set(
                &self.dataflow_name,
                ORCHESTRA_STT_NODE_ID,
                POWER_MODE_PARAM_KEY,
                json_value,
            )
            .await
    }

    pub(super) fn publish_waking(
        &self,
        entity_id: &str,
        reason: PowerReason,
        tx: Option<&SnapshotPublisher>,
    ) {
        let mut st = self.state.lock().expect("orchestra state lock");
        let Some(s) = st.rovers.get_mut(entity_id) else {
            return;
        };
        s.mode = PowerMode::Waking;
        s.reason = reason;
        s.next_cycle_at_ms = None;
        s.active_cycle_id = None;
        s.updated_at_ms = self.clock.now_ms();
        let snap = s.clone();
        let all = self
            .managed_rovers
            .iter()
            .filter_map(|id| st.rovers.get(id).cloned())
            .collect();
        if let Some(tx) = tx {
            tx.publish(snap, all);
        }
    }

    pub(super) async fn commit_entity(
        &self,
        entity_id: &str,
        update: EntityUpdate,
        tx: Option<&SnapshotPublisher>,
    ) -> PowerStateSnapshot {
        self.commit_entity_with_interval(entity_id, update, None, tx)
            .await
    }

    pub(super) async fn commit_entity_with_interval(
        &self,
        entity_id: &str,
        update: EntityUpdate,
        cycle_interval_s: Option<u64>,
        tx: Option<&SnapshotPublisher>,
    ) -> PowerStateSnapshot {
        let _persist_guard = self.persist_mu.lock().await;
        let now_ms = self.clock.now_ms();
        let (snap, all): (PowerStateSnapshot, Vec<PowerStateSnapshot>) = {
            let mut st = self.state.lock().expect("orchestra state lock");
            let snap = {
                let s = st.rovers.get_mut(entity_id).expect("validated entity_id");
                s.mode = update.mode;
                s.reason = update.reason;
                if let Some(secs) = cycle_interval_s {
                    s.cycle_interval_s = secs;
                }
                s.next_cycle_at_ms = update.next_cycle_at_ms;
                s.active_cycle_id = update.active_cycle_id;
                s.last_error = update.last_error;
                s.updated_at_ms = now_ms;
                s.clone()
            };
            let all: Vec<PowerStateSnapshot> = self
                .managed_rovers
                .iter()
                .filter_map(|id| st.rovers.get(id).cloned())
                .collect();
            if let Some(tx) = tx {
                tx.publish(snap.clone(), all.clone());
            }
            (snap, all)
        };
        persist_snapshots_best_effort(&self.store, all.into_iter()).await;
        snap
    }

    pub(super) async fn fail_ctl_to_error(
        &self,
        entity_id: &str,
        req_id: String,
        reason: PowerReason,
        err: eyre::Report,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let code = reason_code_from_ctl_err(&err);
        let msg = err.to_string();
        let snap = self
            .commit_entity(
                entity_id,
                EntityUpdate {
                    mode: PowerMode::Error,
                    reason,
                    next_cycle_at_ms: None,
                    active_cycle_id: None,
                    last_error: Some(msg.clone()),
                },
                tx,
            )
            .await;
        TransitionOutcome {
            reply: make_reply(req_id, false, Some(code), Some(msg), Some(snap.clone())),
            snapshot: Some(snap),
            state_changed: true,
            cycle_guard_deadline_ms: None,
            cancel_cycle_timer: true,
        }
    }

    pub(super) async fn fail_transport(
        &self,
        entity_id: &str,
        req_id: String,
        reason: PowerReason,
        err: eyre::Report,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let code = reason_code_from_transport_err(&err);
        let msg = err.to_string();
        let snap = self
            .commit_entity(
                entity_id,
                EntityUpdate {
                    mode: PowerMode::Unreachable,
                    reason,
                    next_cycle_at_ms: None,
                    active_cycle_id: None,
                    last_error: Some(msg.clone()),
                },
                tx,
            )
            .await;
        TransitionOutcome {
            reply: make_reply(req_id, false, Some(code), Some(msg), Some(snap.clone())),
            snapshot: Some(snap),
            state_changed: true,
            cycle_guard_deadline_ms: None,
            cancel_cycle_timer: true,
        }
    }

    pub(super) fn reject_for(
        &self,
        entity_id: &str,
        req_id: String,
        code: PowerReasonCode,
        detail: impl Into<String>,
    ) -> TransitionOutcome {
        reject_outcome(req_id, code, detail, self.rover_snapshot(entity_id))
    }
}
