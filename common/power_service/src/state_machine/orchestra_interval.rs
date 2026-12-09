use robo_rover_lib::types::{PowerAction, PowerCommandRequest, PowerMode, PowerReasonCode};

use super::actor::SnapshotPublisher;
use super::helpers::{deadline_after_secs, EntityUpdate};
use super::orchestra::OrchestraPowerCoordinator;
use super::types::TransitionOutcome;

impl OrchestraPowerCoordinator {
    pub(super) async fn cmd_set_interval(
        &mut self,
        req: PowerCommandRequest,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let current = self.rovers[&req.entity_id].clone();
        let secs = match req.action {
            PowerAction::SetCycleInterval { cycle_interval_s } => cycle_interval_s,
            _ => current.cycle_interval_s,
        };
        match current.mode {
            PowerMode::Active | PowerMode::LightSleep | PowerMode::Standby => {
                match self.rover_sink.send_command(&req).await {
                    Ok(reply) if reply.accepted => {
                        self.rovers
                            .get_mut(&req.entity_id)
                            .unwrap()
                            .cycle_interval_s = secs;
                        let next_at = (current.mode == PowerMode::Standby)
                            .then(|| deadline_after_secs(self.clock.now_ms(), secs));
                        let snap = self
                            .commit_entity(
                                &req.entity_id,
                                EntityUpdate {
                                    mode: current.mode,
                                    reason: current.reason,
                                    next_cycle_at_ms: next_at,
                                    active_cycle_id: None,
                                    last_error: current.last_error,
                                },
                                tx,
                            )
                            .await;
                        self.ok_changed(req.request_id, snap, None, false)
                    }
                    Ok(reply) => {
                        let reason = current.reason;
                        self.mirror_rover_rejection(&req.entity_id, current, reason, reply, tx)
                            .await
                    }
                    Err(err) => {
                        self.fail_transport(&req.entity_id, req.request_id, current.reason, err, tx)
                            .await
                    }
                }
            }
            PowerMode::CycleClip | PowerMode::Waking => self.reject_for(
                &req.entity_id,
                req.request_id,
                PowerReasonCode::BusyTransition,
                "busy",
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
                "error state",
            ),
        }
    }
}
