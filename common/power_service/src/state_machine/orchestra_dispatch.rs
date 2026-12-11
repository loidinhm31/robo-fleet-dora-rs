use robo_rover_lib::types::{
    validate_cycle_clip_seconds, PowerAction, PowerCommandRequest, PowerReason, PowerReasonCode,
};
use uuid::Uuid;

use super::actor::SnapshotPublisher;
use super::helpers::{
    reject_outcome, unchanged_ok_outcome, validate_command_request, validate_cycle_id_str,
};
use super::orchestra::OrchestraShared;
use super::types::{PowerEvent, TransitionOutcome};

impl OrchestraShared {
    pub(super) async fn handle_event_with_tx(
        &self,
        event: PowerEvent,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        match event {
            PowerEvent::Command(req) => self.handle_command(req, tx).await,
            PowerEvent::CycleTick {
                entity_id,
                cycle_id,
                clip_seconds,
            } => {
                let req_id = Uuid::new_v4().to_string();
                if !self.has_rover(&entity_id) {
                    return reject_outcome(
                        req_id,
                        PowerReasonCode::InvalidEntity,
                        "unknown entity_id",
                        None,
                    );
                }
                if validate_cycle_id_str(&cycle_id).is_err()
                    || validate_cycle_clip_seconds(clip_seconds).is_err()
                {
                    return self.reject_for(
                        &entity_id,
                        req_id,
                        PowerReasonCode::InvalidRequest,
                        "invalid cycle_tick args",
                    );
                }
                self.start_cycle_clip(
                    &entity_id,
                    req_id,
                    cycle_id,
                    clip_seconds,
                    PowerReason::StandbyCycle,
                    tx,
                )
                .await
            }
            PowerEvent::CycleDone {
                entity_id,
                cycle_id,
                succeeded,
                detail,
            } => {
                self.finish_cycle(
                    Uuid::new_v4().to_string(),
                    &entity_id,
                    &cycle_id,
                    succeeded,
                    detail,
                    false,
                    tx,
                )
                .await
            }
            PowerEvent::CycleTimeout {
                entity_id,
                cycle_id,
            } => {
                self.finish_cycle(
                    Uuid::new_v4().to_string(),
                    &entity_id,
                    &cycle_id,
                    false,
                    Some("cycle clip guard timeout (60s)".into()),
                    false,
                    tx,
                )
                .await
            }
            PowerEvent::RoverStateReported { snapshot } => {
                self.handle_rover_state_reported(snapshot, tx).await
            }
            PowerEvent::RoverUnreachable { entity_id, detail } => {
                self.handle_rover_unreachable(&entity_id, detail, tx).await
            }
            PowerEvent::PartitionAutoWake { entity_id } => {
                let snap = self.rover_snapshot(&entity_id);
                reject_outcome(
                    Uuid::new_v4().to_string(),
                    PowerReasonCode::InvalidRequest,
                    "partition auto-wake is only executed by rover",
                    snap,
                )
            }
        }
    }

    async fn handle_command(
        &self,
        req: PowerCommandRequest,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        if let Err((code, msg)) = validate_command_request(&req, |id| self.has_rover(id)) {
            return reject_outcome(
                req.request_id,
                code,
                msg,
                self.rover_snapshot(&req.entity_id),
            );
        }
        match &req.action {
            PowerAction::GetState => {
                let snap = self
                    .rover_snapshot(&req.entity_id)
                    .expect("validated entity_id");
                unchanged_ok_outcome(req.request_id, None, snap)
            }
            PowerAction::SetLightSleep => self.cmd_light_sleep(req, tx).await,
            PowerAction::SetStandby { .. } => self.cmd_standby(req, tx).await,
            PowerAction::SetCycleInterval { .. } => self.cmd_set_interval(req, tx).await,
            PowerAction::Wake => self.cmd_wake(req, tx).await,
            PowerAction::StartCycleClip {
                cycle_id,
                clip_seconds,
            } => {
                self.start_cycle_clip(
                    &req.entity_id,
                    req.request_id,
                    cycle_id.clone(),
                    *clip_seconds,
                    req.reason.unwrap_or(PowerReason::StandbyCycle),
                    tx,
                )
                .await
            }
            PowerAction::StopToStandby => {
                let active_id = self
                    .rover_snapshot(&req.entity_id)
                    .expect("validated entity_id")
                    .active_cycle_id
                    .unwrap_or_default();
                self.finish_cycle(
                    req.request_id,
                    &req.entity_id,
                    &active_id,
                    true,
                    None,
                    true,
                    tx,
                )
                .await
            }
        }
    }
}
