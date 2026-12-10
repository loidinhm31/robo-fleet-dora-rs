use robo_rover_lib::types::{
    PowerAction, PowerCommandRequest, PowerMode, PowerReason, PowerReasonCode,
    POWER_PROTOCOL_VERSION,
};
use tracing::warn;

use super::actor::SnapshotPublisher;
use super::helpers::{
    deadline_after_secs, make_reply, reason_code_from_transport_err, reject_outcome,
    unchanged_ok_outcome, EntityUpdate,
};
use super::orchestra::OrchestraPowerCoordinator;
use super::types::{TransitionOutcome, CYCLE_CLIP_GUARD_SECS};

impl OrchestraPowerCoordinator {
    pub(super) async fn start_cycle_clip(
        &mut self,
        entity_id: &str,
        req_id: String,
        cycle_id: String,
        clip_seconds: u64,
        reason: PowerReason,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let current = self.rovers[entity_id].clone();
        match current.mode {
            PowerMode::Standby => {
                let cmd = PowerCommandRequest {
                    protocol_version: POWER_PROTOCOL_VERSION,
                    request_id: req_id.clone(),
                    entity_id: entity_id.to_string(),
                    reason: Some(reason),
                    action: PowerAction::StartCycleClip {
                        cycle_id: cycle_id.clone(),
                        clip_seconds,
                    },
                };
                // F6: Emit CycleClip ONLY AFTER Rover accepts StartCycleClip.
                match self.send_rover_command(&cmd).await {
                    Ok(reply) if reply.accepted => {
                        if let Some(handle) = &self.drain_handle {
                            handle.clear_cycle(entity_id, &cycle_id);
                        }
                        let guard = deadline_after_secs(self.clock.now_ms(), CYCLE_CLIP_GUARD_SECS);
                        let snap = self
                            .commit_entity(
                                entity_id,
                                EntityUpdate {
                                    mode: PowerMode::CycleClip,
                                    reason,
                                    next_cycle_at_ms: None,
                                    active_cycle_id: Some(cycle_id),
                                    last_error: None,
                                },
                                tx,
                            )
                            .await;
                        self.ok_changed(req_id, snap, Some(guard), false)
                    }
                    Ok(reply) => {
                        let code = reply.reason_code.unwrap_or(PowerReasonCode::DoraCliError);
                        let msg = reply
                            .detail
                            .unwrap_or_else(|| "rover rejected cycle clip".into());
                        self.fail_cycle_start_in_standby(
                            entity_id,
                            req_id,
                            reason,
                            current.cycle_interval_s,
                            code,
                            msg,
                            tx,
                        )
                        .await
                    }
                    Err(err) => {
                        let code = reason_code_from_transport_err(&err);
                        self.fail_cycle_start_in_standby(
                            entity_id,
                            req_id,
                            reason,
                            current.cycle_interval_s,
                            code,
                            err.to_string(),
                            tx,
                        )
                        .await
                    }
                }
            }
            PowerMode::CycleClip
                if current.active_cycle_id.as_deref() == Some(cycle_id.as_str()) =>
            {
                unchanged_ok_outcome(req_id, Some(PowerReasonCode::AlreadyInState), current)
            }
            PowerMode::CycleClip | PowerMode::Waking => self.reject_for(
                entity_id,
                req_id,
                PowerReasonCode::BusyTransition,
                "transition in progress",
            ),
            PowerMode::Unreachable => self.reject_for(
                entity_id,
                req_id,
                PowerReasonCode::RoverUnreachable,
                "rover unreachable",
            ),
            _ => self.reject_for(
                entity_id,
                req_id,
                PowerReasonCode::InvalidRequest,
                "cycle clip requires standby",
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn fail_cycle_start_in_standby(
        &mut self,
        entity_id: &str,
        req_id: String,
        reason: PowerReason,
        cycle_interval_s: u64,
        code: PowerReasonCode,
        msg: String,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let next_at = deadline_after_secs(self.clock.now_ms(), cycle_interval_s);
        let snap = self
            .commit_entity(
                entity_id,
                EntityUpdate {
                    mode: PowerMode::Standby,
                    reason,
                    next_cycle_at_ms: Some(next_at),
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
            cancel_cycle_timer: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn finish_cycle(
        &mut self,
        req_id: String,
        entity_id: &str,
        cycle_id: &str,
        succeeded: bool,
        detail: Option<String>,
        wait_drain: bool,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let Some(current) = self.rovers.get(entity_id).cloned() else {
            return reject_outcome(
                req_id,
                PowerReasonCode::InvalidEntity,
                "unknown entity_id",
                None,
            );
        };
        match current.mode {
            PowerMode::CycleClip => {
                if !cycle_id.is_empty() && current.active_cycle_id.as_deref() != Some(cycle_id) {
                    return self.reject_for(
                        entity_id,
                        req_id,
                        PowerReasonCode::InvalidRequest,
                        "cycle_id mismatch",
                    );
                }
                if wait_drain {
                    let target_cycle = current.active_cycle_id.as_deref().unwrap_or(cycle_id);
                    let drained = self
                        .drain_waiter
                        .wait_cycle_drained(entity_id, target_cycle, self.cycle_drain_timeout)
                        .await;
                    if !drained {
                        warn!(
                            entity_id = %entity_id,
                            cycle_id = %target_cycle,
                            timeout_ms = self.cycle_drain_timeout.as_millis(),
                            "stop_to_standby drain timed out; proceeding to stop rover"
                        );
                    }
                }
                let stop_cmd = PowerCommandRequest {
                    protocol_version: POWER_PROTOCOL_VERSION,
                    request_id: req_id.clone(),
                    entity_id: entity_id.to_string(),
                    reason: Some(PowerReason::StandbyCycle),
                    action: PowerAction::StopToStandby,
                };
                match self.send_rover_command(&stop_cmd).await {
                    Ok(reply) if reply.accepted => {
                        if let Some(handle) = &self.drain_handle {
                            if let Some(active_id) = current.active_cycle_id.as_deref() {
                                handle.clear_cycle(entity_id, active_id);
                            }
                        }
                        let err_msg = if succeeded {
                            None
                        } else {
                            Some(detail.unwrap_or_else(|| "cycle clip failed".into()))
                        };
                        let secs = reply
                            .snapshot
                            .as_ref()
                            .map(|s| s.cycle_interval_s)
                            .unwrap_or(current.cycle_interval_s);
                        if let Some(rover) = self.rovers.get_mut(entity_id) {
                            rover.cycle_interval_s = secs;
                        }
                        let next_at = deadline_after_secs(self.clock.now_ms(), secs);
                        let snap = self
                            .commit_entity(
                                entity_id,
                                EntityUpdate {
                                    mode: PowerMode::Standby,
                                    reason: PowerReason::StandbyCycle,
                                    next_cycle_at_ms: Some(next_at),
                                    active_cycle_id: None,
                                    last_error: err_msg,
                                },
                                tx,
                            )
                            .await;
                        self.ok_changed(req_id, snap, None, false)
                    }
                    Ok(reply) => {
                        self.mirror_rover_rejection(
                            entity_id,
                            current,
                            PowerReason::StandbyCycle,
                            reply,
                            tx,
                        )
                        .await
                    }
                    Err(err) => {
                        self.fail_transport(entity_id, req_id, PowerReason::StandbyCycle, err, tx)
                            .await
                    }
                }
            }
            PowerMode::Standby => {
                unchanged_ok_outcome(req_id, Some(PowerReasonCode::AlreadyInState), current)
            }
            PowerMode::Waking => self.reject_for(
                entity_id,
                req_id,
                PowerReasonCode::BusyTransition,
                "waking in progress",
            ),
            _ => self.reject_for(
                entity_id,
                req_id,
                PowerReasonCode::InvalidRequest,
                "not in cycle_clip",
            ),
        }
    }
}
