use robo_rover_lib::types::{PowerMode, PowerReason, PowerReasonCode};
use tracing::warn;

use super::actor::SnapshotPublisher;
use super::helpers::{deadline_after_secs, make_reply, unchanged_ok_outcome};
use super::rover::RoverPowerController;
use super::types::{TransitionOutcome, DEFAULT_STOP_GRACE_DURATION, POWER_MODE_LIGHT_JSON};

impl RoverPowerController {
    pub(super) async fn cmd_light_sleep(
        &mut self,
        req_id: String,
        reason: Option<PowerReason>,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        match self.state.mode {
            PowerMode::Active => {
                if let Err(err) = self.set_heavy_nodes_power(POWER_MODE_LIGHT_JSON).await {
                    return self
                        .fail_to_error(req_id, reason.unwrap_or(PowerReason::Manual), err, tx)
                        .await;
                }
                self.commit(
                    PowerMode::LightSleep,
                    reason.unwrap_or(PowerReason::Manual),
                    None,
                    None,
                    None,
                    tx,
                )
                .await;
                self.ok_changed(req_id, None, true)
            }
            PowerMode::LightSleep => unchanged_ok_outcome(
                req_id,
                Some(PowerReasonCode::AlreadyInState),
                self.state.clone(),
            ),
            PowerMode::CycleClip | PowerMode::Waking => self.reject(
                req_id,
                PowerReasonCode::BusyTransition,
                "transition in progress",
            ),
            PowerMode::Standby => self.reject(
                req_id,
                PowerReasonCode::RoverInStandby,
                "rover is in standby",
            ),
            PowerMode::Unreachable => self.reject(
                req_id,
                PowerReasonCode::RoverUnreachable,
                "rover unreachable",
            ),
            PowerMode::Error => self.reject(
                req_id,
                PowerReasonCode::InvalidRequest,
                "use wake or set_standby to recover from error",
            ),
        }
    }

    pub(super) async fn cmd_standby(
        &mut self,
        req_id: String,
        reason: Option<PowerReason>,
        interval: Option<u64>,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        match self.state.mode {
            PowerMode::Active
            | PowerMode::LightSleep
            | PowerMode::Error
            | PowerMode::Unreachable => {
                let default_reason =
                    if matches!(self.state.mode, PowerMode::Error | PowerMode::Unreachable) {
                        PowerReason::ErrorRecovery
                    } else {
                        PowerReason::Manual
                    };
                if let Err(err) = self
                    .dora
                    .stop(&self.dataflow_name, DEFAULT_STOP_GRACE_DURATION)
                    .await
                {
                    return self
                        .fail_to_error(req_id, reason.unwrap_or(default_reason), err, tx)
                        .await;
                }
                if let Err(err) = self.dora.clean().await {
                    warn!(dataflow = %self.dataflow_name, error = %err, "best-effort dora clean failed");
                }
                if let Some(secs) = interval {
                    self.state.cycle_interval_s = secs;
                }
                let next_at = deadline_after_secs(self.clock.now_ms(), self.state.cycle_interval_s);
                self.commit(
                    PowerMode::Standby,
                    reason.unwrap_or(default_reason),
                    Some(next_at),
                    None,
                    None,
                    tx,
                )
                .await;
                self.ok_changed(req_id, None, false)
            }
            PowerMode::Standby => {
                let changed = if let Some(secs) = interval {
                    self.state.cycle_interval_s = secs;
                    let next_at = deadline_after_secs(self.clock.now_ms(), secs);
                    self.commit(
                        PowerMode::Standby,
                        self.state.reason,
                        Some(next_at),
                        None,
                        self.state.last_error.clone(),
                        tx,
                    )
                    .await;
                    true
                } else {
                    false
                };
                TransitionOutcome {
                    reply: make_reply(
                        req_id,
                        true,
                        Some(PowerReasonCode::AlreadyInState),
                        None,
                        Some(self.state.clone()),
                    ),
                    snapshot: Some(self.state.clone()),
                    state_changed: changed,
                    cycle_guard_deadline_ms: None,
                    cancel_cycle_timer: false,
                }
            }
            PowerMode::CycleClip | PowerMode::Waking => self.reject(
                req_id,
                PowerReasonCode::BusyTransition,
                "transition in progress",
            ),
        }
    }

    pub(super) async fn cmd_set_interval(
        &mut self,
        req_id: String,
        secs: u64,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        match self.state.mode {
            PowerMode::Active | PowerMode::LightSleep => {
                self.state.cycle_interval_s = secs;
                self.commit(
                    self.state.mode,
                    self.state.reason,
                    None,
                    None,
                    self.state.last_error.clone(),
                    tx,
                )
                .await;
                self.ok_changed(req_id, None, false)
            }
            PowerMode::Standby => {
                self.state.cycle_interval_s = secs;
                let next_at = deadline_after_secs(self.clock.now_ms(), secs);
                self.commit(
                    PowerMode::Standby,
                    self.state.reason,
                    Some(next_at),
                    None,
                    self.state.last_error.clone(),
                    tx,
                )
                .await;
                self.ok_changed(req_id, None, false)
            }
            PowerMode::CycleClip | PowerMode::Waking => self.reject(
                req_id,
                PowerReasonCode::BusyTransition,
                "cannot update interval during transition",
            ),
            PowerMode::Unreachable => self.reject(
                req_id,
                PowerReasonCode::RoverUnreachable,
                "rover unreachable",
            ),
            PowerMode::Error => self.reject(
                req_id,
                PowerReasonCode::InvalidRequest,
                "cannot update interval in error state",
            ),
        }
    }
}
