use robo_rover_lib::types::{PowerBootMode, PowerMode, PowerReason, PowerReasonCode};
use uuid::Uuid;

use crate::dora_ctl::DoraCtl;
use crate::pruner::prune_best_effort;

use super::actor::SnapshotPublisher;
use super::helpers::{
    deadline_after_secs, make_reply, reason_code_from_ctl_err, unchanged_ok_outcome,
};
use super::rover::RoverPowerController;
use super::types::{
    TransitionOutcome, CYCLE_CLIP_GUARD_SECS, DEFAULT_STOP_GRACE_DURATION, POWER_MODE_ACTIVE_JSON,
    POWER_MODE_PARAM_KEY, ROVER_HEAVY_NODE_IDS,
};

pub(crate) async fn set_heavy_nodes_power_with(
    dora: &dyn DoraCtl,
    dataflow_name: &str,
    json_value: &str,
) -> eyre::Result<()> {
    let calls = ROVER_HEAVY_NODE_IDS
        .iter()
        .map(|node| dora.param_set(dataflow_name, node, POWER_MODE_PARAM_KEY, json_value));
    futures_util::future::try_join_all(calls).await?;
    Ok(())
}

impl RoverPowerController {
    pub(super) async fn cmd_wake(
        &mut self,
        req_id: String,
        reason: Option<PowerReason>,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        match self.state.mode {
            PowerMode::Active => unchanged_ok_outcome(
                req_id,
                Some(PowerReasonCode::AlreadyInState),
                self.state.clone(),
            ),
            PowerMode::Waking => {
                self.reject(req_id, PowerReasonCode::BusyTransition, "already waking")
            }
            PowerMode::LightSleep => {
                let r = reason.unwrap_or(PowerReason::Manual);
                if let Err(err) = set_heavy_nodes_power_with(
                    &*self.dora,
                    &self.dataflow_name,
                    POWER_MODE_ACTIVE_JSON,
                )
                .await
                {
                    return self.fail_to_error(req_id, r, err, tx).await;
                }
                self.commit(PowerMode::Active, r, None, None, None, tx)
                    .await;
                self.ok_changed(req_id, None, true)
            }
            PowerMode::Standby | PowerMode::Error | PowerMode::Unreachable => {
                let is_recovery =
                    matches!(self.state.mode, PowerMode::Error | PowerMode::Unreachable);
                let default_r = if is_recovery {
                    PowerReason::ErrorRecovery
                } else {
                    PowerReason::Manual
                };
                let r = reason.unwrap_or(default_r);
                self.publish_waking(r, tx);
                if is_recovery {
                    if self.manage_daemon {
                        if let Err(err) = self.dora.up().await {
                            return self.fail_to_error(req_id, r, err, tx).await;
                        }
                    }
                    let entries = match self.dora.list().await {
                        Ok(entries) => entries,
                        Err(err) => return self.fail_to_error(req_id, r, err, tx).await,
                    };
                    if entries
                        .iter()
                        .any(|entry| entry.name == self.dataflow_name && entry.is_running())
                    {
                        if let Err(err) = self
                            .dora
                            .stop(&self.dataflow_name, DEFAULT_STOP_GRACE_DURATION)
                            .await
                        {
                            return self.fail_to_error(req_id, r, err, tx).await;
                        }
                    }
                }
                let _ = prune_best_effort(&*self.pruner).await;
                if let Err(err) = self.start_with_boot_mode(PowerBootMode::Awake).await {
                    return self.fail_to_error(req_id, r, err, tx).await;
                }
                self.commit(PowerMode::Active, r, None, None, None, tx)
                    .await;
                self.ok_changed(req_id, None, true)
            }
            PowerMode::CycleClip => {
                let r = reason.unwrap_or(PowerReason::Manual);
                self.publish_waking(r, tx);
                if let Err(err) = self
                    .dora
                    .stop(&self.dataflow_name, DEFAULT_STOP_GRACE_DURATION)
                    .await
                {
                    return self.fail_to_error(req_id, r, err, tx).await;
                }
                let _ = prune_best_effort(&*self.pruner).await;
                if let Err(err) = self.start_with_boot_mode(PowerBootMode::Awake).await {
                    return self.fail_to_error(req_id, r, err, tx).await;
                }
                self.commit(PowerMode::Active, r, None, None, None, tx)
                    .await;
                self.ok_changed(req_id, None, true)
            }
        }
    }

    pub(super) async fn cmd_start_cycle_clip(
        &mut self,
        req_id: String,
        cycle_id: String,
        reason: PowerReason,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        match self.state.mode {
            PowerMode::Standby => {
                let _ = prune_best_effort(&*self.pruner).await;
                if let Err(err) = self.start_with_boot_mode(PowerBootMode::CycleClip).await {
                    // W5 / F6: dataflow never started; remain Standby with last_error and
                    // re-armed timer so subsequent CycleTicks can retry cleanly.
                    let code = reason_code_from_ctl_err(&err);
                    let msg = err.to_string();
                    let next_at =
                        deadline_after_secs(self.clock.now_ms(), self.state.cycle_interval_s);
                    self.commit(
                        PowerMode::Standby,
                        reason,
                        Some(next_at),
                        None,
                        Some(msg.clone()),
                        tx,
                    )
                    .await;
                    return TransitionOutcome {
                        reply: make_reply(
                            req_id,
                            false,
                            Some(code),
                            Some(msg),
                            Some(self.state.clone()),
                        ),
                        snapshot: Some(self.state.clone()),
                        state_changed: true,
                        cycle_guard_deadline_ms: None,
                        cancel_cycle_timer: false,
                    };
                }
                let guard = deadline_after_secs(self.clock.now_ms(), CYCLE_CLIP_GUARD_SECS);
                self.commit(PowerMode::CycleClip, reason, None, Some(cycle_id), None, tx)
                    .await;
                self.ok_changed(req_id, Some(guard), false)
            }
            PowerMode::CycleClip
                if self.state.active_cycle_id.as_deref() == Some(cycle_id.as_str()) =>
            {
                unchanged_ok_outcome(
                    req_id,
                    Some(PowerReasonCode::AlreadyInState),
                    self.state.clone(),
                )
            }
            PowerMode::CycleClip | PowerMode::Waking => self.reject(
                req_id,
                PowerReasonCode::BusyTransition,
                "transition in progress",
            ),
            PowerMode::Unreachable => self.reject(
                req_id,
                PowerReasonCode::RoverUnreachable,
                "rover unreachable",
            ),
            PowerMode::Active | PowerMode::LightSleep | PowerMode::Error => self.reject(
                req_id,
                PowerReasonCode::InvalidRequest,
                "cycle clip requires standby mode",
            ),
        }
    }

    pub(super) async fn cmd_stop_to_standby(
        &mut self,
        req_id: String,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        match self.state.mode {
            PowerMode::CycleClip => self.stop_clip_to_standby(req_id, None, tx).await,
            PowerMode::Standby => unchanged_ok_outcome(
                req_id,
                Some(PowerReasonCode::AlreadyInState),
                self.state.clone(),
            ),
            PowerMode::Waking => self.reject(
                req_id,
                PowerReasonCode::BusyTransition,
                "waking in progress",
            ),
            PowerMode::Unreachable => self.reject(
                req_id,
                PowerReasonCode::RoverUnreachable,
                "rover unreachable",
            ),
            PowerMode::Active | PowerMode::LightSleep | PowerMode::Error => self.reject(
                req_id,
                PowerReasonCode::InvalidRequest,
                "stop_to_standby requires cycle_clip",
            ),
        }
    }

    pub(super) async fn handle_cycle_done(
        &mut self,
        entity_id: &str,
        cycle_id: &str,
        succeeded: bool,
        detail: Option<String>,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let req_id = Uuid::new_v4().to_string();
        if entity_id != self.entity_id {
            return self.reject(req_id, PowerReasonCode::InvalidEntity, "unknown entity_id");
        }
        match self.state.mode {
            PowerMode::CycleClip => {
                if self.state.active_cycle_id.as_deref() != Some(cycle_id) {
                    return self.reject(
                        req_id,
                        PowerReasonCode::InvalidRequest,
                        "cycle_id mismatch",
                    );
                }
                let err_detail = if succeeded {
                    None
                } else {
                    Some(detail.unwrap_or_else(|| "cycle clip failed".into()))
                };
                self.stop_clip_to_standby(req_id, err_detail, tx).await
            }
            PowerMode::Standby => unchanged_ok_outcome(
                req_id,
                Some(PowerReasonCode::AlreadyInState),
                self.state.clone(),
            ),
            PowerMode::Waking => self.reject(
                req_id,
                PowerReasonCode::BusyTransition,
                "waking in progress",
            ),
            _ => self.reject(req_id, PowerReasonCode::InvalidRequest, "not in cycle_clip"),
        }
    }
}
