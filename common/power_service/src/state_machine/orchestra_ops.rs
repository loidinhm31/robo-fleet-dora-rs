use robo_rover_lib::types::{
    PowerAction, PowerCommandRequest, PowerMode, PowerReason, PowerReasonCode,
};

use super::actor::SnapshotPublisher;
use super::helpers::{deadline_after_secs, make_reply, unchanged_ok_outcome, EntityUpdate};
use super::orchestra::OrchestraPowerCoordinator;
use super::types::{TransitionOutcome, POWER_MODE_STANDBY_JSON};

impl OrchestraPowerCoordinator {
    pub(super) async fn cmd_light_sleep(
        &mut self,
        req: PowerCommandRequest,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let current = self.rovers[&req.entity_id].clone();
        match current.mode {
            PowerMode::Active => {
                let reason = req.reason.unwrap_or(PowerReason::Manual);
                match self.send_rover_command(&req).await {
                    Ok(reply) if reply.accepted => {
                        let snap = self
                            .commit_entity(
                                &req.entity_id,
                                EntityUpdate {
                                    mode: PowerMode::LightSleep,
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
            PowerMode::LightSleep => unchanged_ok_outcome(
                req.request_id,
                Some(PowerReasonCode::AlreadyInState),
                current,
            ),
            PowerMode::CycleClip | PowerMode::Waking => self.reject_for(
                &req.entity_id,
                req.request_id,
                PowerReasonCode::BusyTransition,
                "transition in progress",
            ),
            PowerMode::Standby => self.reject_for(
                &req.entity_id,
                req.request_id,
                PowerReasonCode::RoverInStandby,
                "rover is in standby",
            ),
            PowerMode::Unreachable => self.reject_for(
                &req.entity_id,
                req.request_id,
                PowerReasonCode::RoverUnreachable,
                "rover unreachable",
            ),
            PowerMode::Error => self.reject_for(
                &req.entity_id,
                req.request_id,
                PowerReasonCode::InvalidRequest,
                "use wake or set_standby to recover from error",
            ),
        }
    }

    pub(super) async fn cmd_standby(
        &mut self,
        req: PowerCommandRequest,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let current = self.rovers[&req.entity_id].clone();
        let interval = match req.action {
            PowerAction::SetStandby { cycle_interval_s } => cycle_interval_s,
            _ => None,
        };
        match current.mode {
            PowerMode::Active
            | PowerMode::LightSleep
            | PowerMode::Error
            | PowerMode::Unreachable => {
                let default_r = if matches!(current.mode, PowerMode::Error | PowerMode::Unreachable)
                {
                    PowerReason::ErrorRecovery
                } else {
                    PowerReason::Manual
                };
                let reason = req.reason.unwrap_or(default_r);
                match self.send_rover_command(&req).await {
                    Ok(reply) if reply.accepted => {
                        let secs = interval
                            .or_else(|| reply.snapshot.as_ref().map(|s| s.cycle_interval_s))
                            .unwrap_or(current.cycle_interval_s);
                        self.rovers
                            .get_mut(&req.entity_id)
                            .unwrap()
                            .cycle_interval_s = secs;
                        let next_at = deadline_after_secs(self.clock.now_ms(), secs);
                        let snap = self
                            .commit_entity(
                                &req.entity_id,
                                EntityUpdate {
                                    mode: PowerMode::Standby,
                                    reason,
                                    next_cycle_at_ms: Some(next_at),
                                    active_cycle_id: None,
                                    last_error: None,
                                },
                                tx,
                            )
                            .await;
                        if self.all_rovers_in_standby() {
                            if let Err(err) = self.set_stt_power_mode(POWER_MODE_STANDBY_JSON).await
                            {
                                return self
                                    .fail_ctl_to_error(
                                        &req.entity_id,
                                        req.request_id,
                                        reason,
                                        err,
                                        tx,
                                    )
                                    .await;
                            }
                        }
                        self.ok_changed(req.request_id, snap, None, false)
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
            PowerMode::Standby => {
                if let Some(secs) = interval {
                    let prev_reason = current.reason;
                    let prev_error = current.last_error.clone();
                    return match self.send_rover_command(&req).await {
                        Ok(reply) if reply.accepted => {
                            self.rovers
                                .get_mut(&req.entity_id)
                                .unwrap()
                                .cycle_interval_s = secs;
                            let next_at = deadline_after_secs(self.clock.now_ms(), secs);
                            let snap = self
                                .commit_entity(
                                    &req.entity_id,
                                    EntityUpdate {
                                        mode: PowerMode::Standby,
                                        reason: prev_reason,
                                        next_cycle_at_ms: Some(next_at),
                                        active_cycle_id: None,
                                        last_error: prev_error,
                                    },
                                    tx,
                                )
                                .await;
                            TransitionOutcome {
                                reply: make_reply(
                                    req.request_id,
                                    true,
                                    Some(PowerReasonCode::AlreadyInState),
                                    None,
                                    Some(snap.clone()),
                                ),
                                snapshot: Some(snap),
                                state_changed: true,
                                cycle_guard_deadline_ms: None,
                                cancel_cycle_timer: false,
                            }
                        }
                        Ok(reply) => {
                            self.mirror_rover_rejection(
                                &req.entity_id,
                                current,
                                prev_reason,
                                reply,
                                tx,
                            )
                            .await
                        }
                        Err(err) => {
                            self.fail_transport(
                                &req.entity_id,
                                req.request_id,
                                prev_reason,
                                err,
                                tx,
                            )
                            .await
                        }
                    };
                }
                unchanged_ok_outcome(
                    req.request_id,
                    Some(PowerReasonCode::AlreadyInState),
                    current,
                )
            }
            PowerMode::CycleClip | PowerMode::Waking => self.reject_for(
                &req.entity_id,
                req.request_id,
                PowerReasonCode::BusyTransition,
                "transition in progress",
            ),
        }
    }
}
