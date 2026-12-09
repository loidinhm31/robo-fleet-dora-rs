use robo_rover_lib::types::{PowerMode, PowerReason, PowerReasonCode, PowerStateSnapshot};

use super::actor::SnapshotPublisher;
use super::helpers::{
    make_reply, persist_snapshots_best_effort, reason_code_from_ctl_err,
    reason_code_from_transport_err, reject_outcome, EntityUpdate,
};
use super::orchestra::OrchestraPowerCoordinator;
use super::types::{TransitionOutcome, ORCHESTRA_STT_NODE_ID, POWER_MODE_PARAM_KEY};

impl OrchestraPowerCoordinator {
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
        &mut self,
        entity_id: &str,
        reason: PowerReason,
        tx: Option<&SnapshotPublisher>,
    ) {
        let snap = {
            let Some(s) = self.rovers.get_mut(entity_id) else {
                return;
            };
            s.mode = PowerMode::Waking;
            s.reason = reason;
            s.next_cycle_at_ms = None;
            s.active_cycle_id = None;
            s.updated_at_ms = self.clock.now_ms();
            s.clone()
        };
        if let Some(tx) = tx {
            tx.publish(snap, self.all_snapshots());
        }
    }

    pub(super) async fn commit_entity(
        &mut self,
        entity_id: &str,
        update: EntityUpdate,
        tx: Option<&SnapshotPublisher>,
    ) -> PowerStateSnapshot {
        let now_ms = self.clock.now_ms();
        let snap = {
            let s = self.rovers.get_mut(entity_id).expect("validated entity_id");
            s.mode = update.mode;
            s.reason = update.reason;
            s.next_cycle_at_ms = update.next_cycle_at_ms;
            s.active_cycle_id = update.active_cycle_id;
            s.last_error = update.last_error;
            s.updated_at_ms = now_ms;
            s.clone()
        };
        persist_snapshots_best_effort(&self.store, self.all_snapshots().into_iter()).await;
        if let Some(tx) = tx {
            tx.publish(snap.clone(), self.all_snapshots());
        }
        snap
    }

    pub(super) async fn fail_ctl_to_error(
        &mut self,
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
        &mut self,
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
        reject_outcome(req_id, code, detail, self.rovers.get(entity_id).cloned())
    }
}
