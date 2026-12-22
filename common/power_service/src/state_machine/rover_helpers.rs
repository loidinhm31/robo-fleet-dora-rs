use robo_rover_lib::types::{PowerBootMode, PowerMode, PowerReason, PowerReasonCode};
use tracing::warn;

use crate::dora_ctl::DoraCtl;

use super::actor::SnapshotPublisher;
use super::helpers::{
    deadline_after_secs, make_reply, persist_snapshots_best_effort, reason_code_from_ctl_err,
    reject_outcome,
};
use super::rover::RoverPowerController;
use super::types::{TransitionOutcome, DEFAULT_STOP_GRACE_DURATION};

impl RoverPowerController {
    pub(super) async fn stop_clip_to_standby(
        &mut self,
        req_id: String,
        last_error: Option<String>,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        if let Err(err) = DoraCtl::stop(
            &*self.dora,
            &self.dataflow_name,
            DEFAULT_STOP_GRACE_DURATION,
        )
        .await
        {
            return self
                .fail_to_error(req_id, PowerReason::StandbyCycle, err, tx)
                .await;
        }
        if let Err(err) = self.dora.clean().await {
            warn!(dataflow = %self.dataflow_name, error = %err, "best-effort dora clean failed");
        }
        let next_at = deadline_after_secs(self.clock.now_ms(), self.state.cycle_interval_s);
        self.commit(
            PowerMode::Standby,
            PowerReason::StandbyCycle,
            Some(next_at),
            None,
            last_error,
            tx,
        )
        .await;
        self.ok_changed(req_id, None, false)
    }

    pub(super) async fn set_heavy_nodes_power(&self, json_value: &str) -> eyre::Result<()> {
        super::rover_wake_clip::set_heavy_nodes_power_with(
            &*self.dora,
            &self.dataflow_name,
            json_value,
        )
        .await
    }

    pub(super) async fn start_with_boot_mode(&self, boot_mode: PowerBootMode) -> eyre::Result<()> {
        self.dora
            .start(
                &self.dataflow_yaml,
                &self.dataflow_name,
                &[("POWER_BOOT_MODE", boot_mode.as_env_str())],
            )
            .await
    }

    fn next_timestamp_ms(&self) -> u64 {
        self.clock
            .now_ms()
            .max(self.state.updated_at_ms.saturating_add(1))
    }

    pub(super) fn publish_waking(&mut self, reason: PowerReason, tx: Option<&SnapshotPublisher>) {
        self.state.mode = PowerMode::Waking;
        self.state.reason = reason;
        self.state.next_cycle_at_ms = None;
        self.state.active_cycle_id = None;
        self.state.updated_at_ms = self.next_timestamp_ms();
        if let Some(tx) = tx {
            tx.publish(self.state.clone(), vec![self.state.clone()]);
        }
    }

    pub(super) async fn commit(
        &mut self,
        mode: PowerMode,
        reason: PowerReason,
        next_cycle_at_ms: Option<u64>,
        active_cycle_id: Option<String>,
        last_error: Option<String>,
        tx: Option<&SnapshotPublisher>,
    ) {
        self.state.mode = mode;
        self.state.reason = reason;
        self.state.next_cycle_at_ms = next_cycle_at_ms;
        self.state.active_cycle_id = active_cycle_id;
        self.state.last_error = last_error;
        self.state.updated_at_ms = self.next_timestamp_ms();
        persist_snapshots_best_effort(&self.store, std::iter::once(self.state.clone())).await;
        if let Some(tx) = tx {
            tx.publish(self.state.clone(), vec![self.state.clone()]);
        }
    }

    pub(super) async fn fail_to_error(
        &mut self,
        req_id: String,
        reason: PowerReason,
        err: eyre::Report,
        tx: Option<&SnapshotPublisher>,
    ) -> TransitionOutcome {
        let code = reason_code_from_ctl_err(&err);
        let msg = err.to_string();
        self.commit(PowerMode::Error, reason, None, None, Some(msg.clone()), tx)
            .await;
        TransitionOutcome {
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
            cancel_cycle_timer: true,
        }
    }

    pub(super) fn ok_changed(
        &self,
        req_id: String,
        guard: Option<u64>,
        cancel_timer: bool,
    ) -> TransitionOutcome {
        TransitionOutcome {
            reply: make_reply(req_id, true, None, None, Some(self.state.clone())),
            snapshot: Some(self.state.clone()),
            state_changed: true,
            cycle_guard_deadline_ms: guard,
            cancel_cycle_timer: cancel_timer,
        }
    }

    pub(super) fn reject(
        &self,
        req_id: String,
        code: PowerReasonCode,
        detail: impl Into<String>,
    ) -> TransitionOutcome {
        reject_outcome(req_id, code, detail, Some(self.state.clone()))
    }
}
