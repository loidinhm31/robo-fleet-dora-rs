use robo_rover_lib::types::{
    PowerCommandRequest, PowerMode, PowerReason, PowerReasonCode, PowerStateSnapshot,
};
use tracing::warn;

use super::actor::SnapshotPublisher;
use super::helpers::{make_reply, unchanged_ok_outcome, EntityUpdate};
use super::orchestra::OrchestraShared;
use super::types::{TransitionOutcome, POWER_MODE_ACTIVE_JSON};

impl OrchestraShared {
    pub(super) async fn cmd_wake(
        &self,
        req: PowerCommandRequest,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let current = self
            .rover_snapshot(&req.entity_id)
            .expect("validated entity_id");
        match current.mode {
            PowerMode::Active => unchanged_ok_outcome(
                req.request_id,
                Some(PowerReasonCode::AlreadyInState),
                current,
            ),
            PowerMode::Waking => self.reject_for(
                &req.entity_id,
                req.request_id,
                PowerReasonCode::BusyTransition,
                "already waking",
            ),
            PowerMode::LightSleep => {
                let reason = req.reason.unwrap_or(PowerReason::Manual);
                match self.send_rover_command(&req).await {
                    Ok(reply) if reply.accepted => {
                        let snap = self
                            .commit_entity(
                                &req.entity_id,
                                EntityUpdate {
                                    mode: PowerMode::Active,
                                    reason,
                                    next_cycle_at_ms: None,
                                    active_cycle_id: None,
                                    last_error: None,
                                },
                                tx,
                            )
                            .await;
                        self.ok_changed(req.request_id, snap, None, true)
                    }
                    Ok(reply) => {
                        self.mirror_rover_rejection(&req.entity_id, current, reason, reply, tx)
                            .await
                    }
                    Err(err) => {
                        self.fail_transport(&req.entity_id, req.request_id, reason, err, tx)
                            .await
                    }
                }
            }
            PowerMode::Standby
            | PowerMode::CycleClip
            | PowerMode::Error
            | PowerMode::Unreachable => {
                let default_r = if matches!(current.mode, PowerMode::Error | PowerMode::Unreachable)
                {
                    PowerReason::ErrorRecovery
                } else {
                    PowerReason::Manual
                };
                let reason = req.reason.unwrap_or(default_r);
                let active_cycle_id = current.active_cycle_id.clone();
                self.publish_waking(&req.entity_id, reason, tx);
                if current.mode == PowerMode::CycleClip {
                    let cycle_id = active_cycle_id.as_deref().unwrap_or("");
                    let drained = self
                        .drain_waiter
                        .wait_cycle_drained(&req.entity_id, cycle_id, self.cycle_drain_timeout)
                        .await;
                    if !drained {
                        warn!(
                            entity_id = %req.entity_id,
                            cycle_id = %cycle_id,
                            timeout_ms = self.cycle_drain_timeout.as_millis(),
                            "mid-cycle wake drain timed out; proceeding to wake rover"
                        );
                    }
                }
                match self.send_rover_command(&req).await {
                    Ok(reply) if reply.accepted => {
                        let _stt_guard = self.stt_mu.lock().await;
                        if let Err(err) = self.set_stt_power_mode(POWER_MODE_ACTIVE_JSON).await {
                            return self
                                .fail_ctl_to_error(&req.entity_id, req.request_id, reason, err, tx)
                                .await;
                        }
                        let snap = self
                            .commit_entity(
                                &req.entity_id,
                                EntityUpdate {
                                    mode: PowerMode::Active,
                                    reason,
                                    next_cycle_at_ms: None,
                                    active_cycle_id: None,
                                    last_error: None,
                                },
                                tx,
                            )
                            .await;
                        self.ok_changed(req.request_id, snap, None, true)
                    }
                    Ok(reply) => {
                        self.mirror_rover_rejection(&req.entity_id, current, reason, reply, tx)
                            .await
                    }
                    Err(err) => {
                        self.fail_transport(&req.entity_id, req.request_id, reason, err, tx)
                            .await
                    }
                }
            }
        }
    }

    pub(super) fn ok_changed(
        &self,
        req_id: String,
        snap: PowerStateSnapshot,
        guard: Option<u64>,
        cancel_timer: bool,
    ) -> TransitionOutcome {
        TransitionOutcome {
            reply: make_reply(req_id, true, None, None, Some(snap.clone())),
            snapshot: Some(snap),
            state_changed: true,
            cycle_guard_deadline_ms: guard,
            cancel_cycle_timer: cancel_timer,
        }
    }
}
