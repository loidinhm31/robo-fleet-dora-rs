use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use robo_rover_lib::types::{
    validate_cycle_clip_seconds, PowerAction, PowerCommandRequest, PowerMode, PowerReason,
    PowerReasonCode, PowerRole, PowerStateSnapshot,
};
use uuid::Uuid;

use crate::config::PowerConfig;
use crate::dora_ctl::DoraCtl;
use crate::persistence::PowerStateStore;
use crate::pruner::OutPruner;

use super::actor::{PowerFsm, SnapshotPublisher};
use super::helpers::{
    restore_snapshot, unchanged_ok_outcome, validate_command_request, validate_cycle_id_str,
};
use super::types::{Clock, PowerEvent, TransitionOutcome};

/// Single-rover FSM driving the local `rover-kiwi` dataflow via [`DoraCtl`].
pub struct RoverPowerController {
    pub(super) entity_id: String,
    pub(super) dataflow_name: String,
    pub(super) dataflow_yaml: PathBuf,
    pub(super) manage_daemon: bool,
    pub(super) dora: Arc<dyn DoraCtl>,
    pub(super) pruner: Arc<dyn OutPruner>,
    pub(super) store: PowerStateStore,
    pub(super) clock: Arc<dyn Clock>,
    pub(super) state: PowerStateSnapshot,
}

impl RoverPowerController {
    pub fn new(
        entity_id: impl Into<String>,
        dataflow_name: impl Into<String>,
        dataflow_yaml: impl Into<PathBuf>,
        dora: Arc<dyn DoraCtl>,
        pruner: Arc<dyn OutPruner>,
        store: PowerStateStore,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let entity_id = entity_id.into();
        let persisted = store.load();
        let now_ms = clock.now_ms();
        let mut state = restore_snapshot(&persisted, &entity_id, PowerRole::Rover, now_ms);
        // A new boot_id starts a new report sequence, so a saved timestamp (and Standby
        // next_cycle_at_ms, clamped in restore_snapshot) left in the future by a since-corrected
        // clock can safely be pulled back to now.
        state.boot_id = Some(Uuid::new_v4().to_string());
        state.updated_at_ms = state.updated_at_ms.min(now_ms);
        Self {
            entity_id,
            dataflow_name: dataflow_name.into(),
            dataflow_yaml: dataflow_yaml.into(),
            manage_daemon: false,
            dora,
            pruner,
            store,
            clock,
            state,
        }
    }

    pub fn from_config(
        config: &PowerConfig,
        dora: Arc<dyn DoraCtl>,
        pruner: Arc<dyn OutPruner>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        Self::new(
            config.entity_id.clone(),
            config.dataflow_name.clone(),
            config.dataflow_yaml.clone(),
            dora,
            pruner,
            PowerStateStore::new(&config.state_file),
            clock,
        )
        .with_manage_daemon(config.manage_daemon)
    }

    /// Configure whether `dora up` is invoked during `Error | Unreachable -> Wake` recovery.
    pub fn with_manage_daemon(mut self, manage_daemon: bool) -> Self {
        self.manage_daemon = manage_daemon;
        self
    }

    pub fn snapshot(&self) -> &PowerStateSnapshot {
        &self.state
    }

    /// Transition the rover to [`PowerMode::Error`] after a non-fatal startup fault.
    pub async fn mark_startup_error(&mut self, detail: String) {
        self.commit(
            PowerMode::Error,
            PowerReason::StartupRestore,
            None,
            None,
            Some(detail),
            None,
        )
        .await;
    }

    pub async fn handle_event_direct(&mut self, event: PowerEvent) -> TransitionOutcome {
        self.handle_event_with_tx(event, None).await
    }

    async fn handle_event_with_tx(
        &mut self,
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
                if entity_id != self.entity_id {
                    return self.reject(
                        req_id,
                        PowerReasonCode::InvalidEntity,
                        "unknown entity_id",
                    );
                }
                if validate_cycle_id_str(&cycle_id).is_err()
                    || validate_cycle_clip_seconds(clip_seconds).is_err()
                {
                    return self.reject(
                        req_id,
                        PowerReasonCode::InvalidRequest,
                        "invalid cycle_tick args",
                    );
                }
                self.cmd_start_cycle_clip(req_id, cycle_id, PowerReason::StandbyCycle, tx)
                    .await
            }
            PowerEvent::CycleDone {
                entity_id,
                cycle_id,
                succeeded,
                detail,
            } => {
                self.handle_cycle_done(&entity_id, &cycle_id, succeeded, detail, tx)
                    .await
            }
            PowerEvent::CycleTimeout {
                entity_id,
                cycle_id,
            } => {
                self.handle_cycle_done(
                    &entity_id,
                    &cycle_id,
                    false,
                    Some("cycle clip guard timeout (60s)".into()),
                    tx,
                )
                .await
            }
            PowerEvent::PartitionAutoWake { entity_id } => {
                let req_id = Uuid::new_v4().to_string();
                if entity_id != self.entity_id {
                    return self.reject(
                        req_id,
                        PowerReasonCode::InvalidEntity,
                        "unknown entity_id",
                    );
                }
                self.cmd_wake(req_id, Some(PowerReason::PartitionAutoWake), tx)
                    .await
            }
            PowerEvent::RoverStateReported { .. } | PowerEvent::RoverUnreachable { .. } => self
                .reject(
                    Uuid::new_v4().to_string(),
                    PowerReasonCode::InvalidRequest,
                    "event only valid on orchestra",
                ),
        }
    }

    async fn handle_command(
        &mut self,
        req: PowerCommandRequest,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        if let Err((code, msg)) = validate_command_request(&req, |id| id == self.entity_id) {
            return self.reject(req.request_id, code, msg);
        }
        let req_id = req.request_id;
        let reason = req.reason;
        match req.action {
            PowerAction::GetState => unchanged_ok_outcome(req_id, None, self.state.clone()),
            PowerAction::SetLightSleep => self.cmd_light_sleep(req_id, reason, tx).await,
            PowerAction::SetStandby { cycle_interval_s } => {
                self.cmd_standby(req_id, reason, cycle_interval_s, tx).await
            }
            PowerAction::SetCycleInterval { cycle_interval_s } => {
                self.cmd_set_interval(req_id, cycle_interval_s, tx).await
            }
            PowerAction::Wake => self.cmd_wake(req_id, reason, tx).await,
            PowerAction::StartCycleClip { cycle_id, .. } => {
                self.cmd_start_cycle_clip(
                    req_id,
                    cycle_id,
                    reason.unwrap_or(PowerReason::StandbyCycle),
                    tx,
                )
                .await
            }
            PowerAction::StopToStandby => self.cmd_stop_to_standby(req_id, tx).await,
        }
    }
}

#[async_trait]
impl PowerFsm for RoverPowerController {
    fn role(&self) -> PowerRole {
        PowerRole::Rover
    }

    fn snapshots(&self) -> Vec<PowerStateSnapshot> {
        vec![self.state.clone()]
    }

    fn primary_snapshot(&self) -> PowerStateSnapshot {
        self.state.clone()
    }

    async fn handle_event(
        &mut self,
        event: PowerEvent,
        publisher: &SnapshotPublisher,
    ) -> TransitionOutcome {
        self.handle_event_with_tx(event, Some(publisher)).await
    }
}
