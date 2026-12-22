use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use robo_rover_lib::types::{
    PowerAction, PowerCommandReply, PowerCommandRequest, PowerMode, PowerReason, PowerReasonCode,
    PowerRole, PowerStateSnapshot, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS, POWER_PROTOCOL_VERSION,
};

use super::types::{RoverCommandSink, RoverTransportError};

#[derive(Debug, Clone)]
enum NextOutcome {
    TransportErr(RoverTransportError),
    ReplyReject {
        reason_code: PowerReasonCode,
        detail: String,
        mode: Option<PowerMode>,
    },
}

#[derive(Debug, Default)]
struct MockSinkState {
    calls: Vec<PowerCommandRequest>,
    one_shot: VecDeque<NextOutcome>,
    sticky_err: Option<RoverTransportError>,
    delay: Option<Duration>,
    event_log: Option<Arc<Mutex<Vec<String>>>>,
    rover_modes: std::collections::HashMap<String, PowerMode>,
    rover_intervals: std::collections::HashMap<String, u64>,
    rover_boot_id: Option<String>,
    rover_updated_at_ms: u64,
}

/// Deterministic in-memory mock for [`RoverCommandSink`].
#[derive(Debug, Clone, Default)]
pub struct MockRoverCommandSink {
    state: Arc<Mutex<MockSinkState>>,
}

impl MockRoverCommandSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_log(self, log: Arc<Mutex<Vec<String>>>) -> Self {
        self.state.lock().expect("mock sink lock").event_log = Some(log);
        self
    }

    pub fn fail_next(&self, err: RoverTransportError) {
        self.state
            .lock()
            .expect("mock sink lock")
            .one_shot
            .push_back(NextOutcome::TransportErr(err));
    }

    pub fn fail_sticky(&self, err: RoverTransportError) {
        self.state.lock().expect("mock sink lock").sticky_err = Some(err);
    }

    pub fn clear_sticky(&self) {
        self.state.lock().expect("mock sink lock").sticky_err = None;
    }

    pub fn reject_next(
        &self,
        reason_code: PowerReasonCode,
        detail: impl Into<String>,
        mode: Option<PowerMode>,
    ) {
        self.state
            .lock()
            .expect("mock sink lock")
            .one_shot
            .push_back(NextOutcome::ReplyReject {
                reason_code,
                detail: detail.into(),
                mode,
            });
    }

    pub fn set_delay(&self, delay: Option<Duration>) {
        self.state.lock().expect("mock sink lock").delay = delay;
    }

    pub fn calls(&self) -> Vec<PowerCommandRequest> {
        self.state.lock().expect("mock sink lock").calls.clone()
    }

    pub fn clear_calls(&self) {
        self.state.lock().expect("mock sink lock").calls.clear();
    }

    pub fn set_boot_id(&self, boot_id: Option<String>) {
        self.state.lock().expect("mock sink lock").rover_boot_id = boot_id;
    }

    pub fn set_updated_at_ms(&self, updated_at_ms: u64) {
        self.state
            .lock()
            .expect("mock sink lock")
            .rover_updated_at_ms = updated_at_ms;
    }
}

#[async_trait]
impl RoverCommandSink for MockRoverCommandSink {
    async fn send_command(&self, req: &PowerCommandRequest) -> eyre::Result<PowerCommandReply> {
        let (delay, log) = {
            let mut guard = self.state.lock().expect("mock sink lock");
            guard.calls.push(req.clone());
            (guard.delay, guard.event_log.clone())
        };
        if let Some(log) = log {
            log.lock()
                .expect("event log lock")
                .push(format!("zenoh:cmd {} {:?}", req.entity_id, req.action));
        }
        if let Some(d) = delay {
            tokio::time::sleep(d).await;
        }

        let mut guard = self.state.lock().expect("mock sink lock");
        if let Some(outcome) = guard.one_shot.pop_front() {
            match outcome {
                NextOutcome::TransportErr(err) => return Err(eyre::Report::new(err)),
                NextOutcome::ReplyReject {
                    reason_code,
                    detail,
                    mode,
                } => {
                    let resulting_mode = mode.unwrap_or_else(|| {
                        *guard
                            .rover_modes
                            .get(&req.entity_id)
                            .unwrap_or(&PowerMode::Error)
                    });
                    guard
                        .rover_modes
                        .insert(req.entity_id.clone(), resulting_mode);
                    let cycle_interval_s = *guard
                        .rover_intervals
                        .get(&req.entity_id)
                        .unwrap_or(&DEFAULT_STANDBY_CYCLE_INTERVAL_SECS);
                    return Ok(PowerCommandReply {
                        protocol_version: POWER_PROTOCOL_VERSION,
                        request_id: req.request_id.clone(),
                        accepted: false,
                        reason_code: Some(reason_code),
                        detail: Some(detail.clone()),
                        snapshot: Some(PowerStateSnapshot {
                            protocol_version: POWER_PROTOCOL_VERSION,
                            entity_id: req.entity_id.clone(),
                            role: PowerRole::Rover,
                            mode: resulting_mode,
                            reason: req.reason.unwrap_or(PowerReason::Manual),
                            cycle_interval_s,
                            next_cycle_at_ms: None,
                            active_cycle_id: None,
                            last_error: Some(detail),
                            updated_at_ms: guard.rover_updated_at_ms,
                            boot_id: guard.rover_boot_id.clone(),
                        }),
                    });
                }
            }
        }

        if let Some(err) = guard.sticky_err.clone() {
            return Err(eyre::Report::new(err));
        }

        let prev_mode = *guard
            .rover_modes
            .get(&req.entity_id)
            .unwrap_or(&PowerMode::Active);
        let next_mode = match &req.action {
            PowerAction::SetLightSleep => PowerMode::LightSleep,
            PowerAction::SetStandby { .. } | PowerAction::StopToStandby => PowerMode::Standby,
            PowerAction::Wake => PowerMode::Active,
            PowerAction::StartCycleClip { .. } => PowerMode::CycleClip,
            PowerAction::SetCycleInterval { .. } | PowerAction::GetState => prev_mode,
        };
        guard.rover_modes.insert(req.entity_id.clone(), next_mode);
        let next_interval = match &req.action {
            PowerAction::SetCycleInterval { cycle_interval_s } => *cycle_interval_s,
            PowerAction::SetStandby {
                cycle_interval_s: Some(secs),
            } => *secs,
            _ => *guard
                .rover_intervals
                .get(&req.entity_id)
                .unwrap_or(&DEFAULT_STANDBY_CYCLE_INTERVAL_SECS),
        };
        guard
            .rover_intervals
            .insert(req.entity_id.clone(), next_interval);

        Ok(PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: req.request_id.clone(),
            accepted: true,
            reason_code: None,
            detail: None,
            snapshot: Some(PowerStateSnapshot {
                protocol_version: POWER_PROTOCOL_VERSION,
                entity_id: req.entity_id.clone(),
                role: PowerRole::Rover,
                mode: next_mode,
                reason: req.reason.unwrap_or(PowerReason::Manual),
                cycle_interval_s: next_interval,
                next_cycle_at_ms: None,
                active_cycle_id: match &req.action {
                    PowerAction::StartCycleClip { cycle_id, .. } => Some(cycle_id.clone()),
                    _ => None,
                },
                last_error: None,
                updated_at_ms: guard.rover_updated_at_ms,
                boot_id: guard.rover_boot_id.clone(),
            }),
        })
    }
}
