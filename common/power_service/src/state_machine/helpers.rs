use robo_rover_lib::types::{
    validate_cycle_clip_seconds, validate_cycle_id, validate_cycle_interval_secs,
    validate_power_entity_id, validate_power_protocol_version, CycleClipDoneRequest, PowerAction,
    PowerCommandReply, PowerCommandRequest, PowerMode, PowerReason, PowerReasonCode, PowerRole,
    PowerStateSnapshot, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS, POWER_PROTOCOL_VERSION,
};
use robo_rover_lib::validate_uuid;
use tracing::warn;

use crate::dora_ctl::DoraCtlError;
use crate::persistence::{PersistedPowerState, PowerStateStore};

use super::types::{RoverTransportError, TransitionOutcome};

pub(super) struct EntityUpdate {
    pub mode: PowerMode,
    pub reason: PowerReason,
    pub next_cycle_at_ms: Option<u64>,
    pub active_cycle_id: Option<String>,
    pub last_error: Option<String>,
}

pub(super) fn reason_code_from_ctl_err(err: &eyre::Report) -> PowerReasonCode {
    match err.downcast_ref::<DoraCtlError>() {
        Some(DoraCtlError::Timeout(_)) => PowerReasonCode::Timeout,
        Some(DoraCtlError::Cli(_)) | None => PowerReasonCode::DoraCliError,
    }
}

pub(super) fn reason_code_from_transport_err(err: &eyre::Report) -> PowerReasonCode {
    match err.downcast_ref::<RoverTransportError>() {
        Some(RoverTransportError::Timeout(_)) => PowerReasonCode::Timeout,
        Some(RoverTransportError::Unreachable(_)) | None => PowerReasonCode::RoverUnreachable,
    }
}

/// Typed validation error mapping directly to a [`PowerReasonCode`] without string matching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PowerValidationError {
    InvalidRequest(String),
    InvalidEntity(String),
    InvalidInterval(String),
}

impl PowerValidationError {
    pub fn reason_code(&self) -> PowerReasonCode {
        match self {
            Self::InvalidRequest(_) => PowerReasonCode::InvalidRequest,
            Self::InvalidEntity(_) => PowerReasonCode::InvalidEntity,
            Self::InvalidInterval(_) => PowerReasonCode::InvalidInterval,
        }
    }

    pub fn into_parts(self) -> (PowerReasonCode, String) {
        let code = self.reason_code();
        let detail = match self {
            Self::InvalidRequest(msg) | Self::InvalidEntity(msg) | Self::InvalidInterval(msg) => {
                msg
            }
        };
        (code, detail)
    }
}

pub(super) fn validate_cycle_id_str(
    cycle_id: &str,
) -> std::result::Result<(), (PowerReasonCode, String)> {
    validate_cycle_id(cycle_id).map_err(|e| (PowerReasonCode::InvalidRequest, e))
}

/// Validate [`PowerCommandRequest`] fields using typed [`PowerValidationError`] variants.
pub fn validate_power_command_fields(
    req: &PowerCommandRequest,
) -> std::result::Result<(), PowerValidationError> {
    validate_power_protocol_version(req.protocol_version)
        .map_err(PowerValidationError::InvalidRequest)?;
    validate_uuid("request_id", &req.request_id).map_err(PowerValidationError::InvalidRequest)?;
    validate_power_entity_id(&req.entity_id).map_err(PowerValidationError::InvalidEntity)?;
    match &req.action {
        PowerAction::SetStandby {
            cycle_interval_s: Some(secs),
        }
        | PowerAction::SetCycleInterval {
            cycle_interval_s: secs,
        } => validate_cycle_interval_secs(*secs).map_err(PowerValidationError::InvalidInterval),
        PowerAction::StartCycleClip {
            cycle_id,
            clip_seconds,
        } => {
            validate_cycle_id(cycle_id).map_err(PowerValidationError::InvalidRequest)?;
            validate_cycle_clip_seconds(*clip_seconds).map_err(PowerValidationError::InvalidRequest)
        }
        PowerAction::SetLightSleep
        | PowerAction::SetStandby {
            cycle_interval_s: None,
        }
        | PowerAction::Wake
        | PowerAction::StopToStandby
        | PowerAction::GetState => Ok(()),
    }
}

/// Validate [`CycleClipDoneRequest`] fields using typed [`PowerValidationError`] variants.
pub fn validate_cycle_done_fields(
    req: &CycleClipDoneRequest,
) -> std::result::Result<(), PowerValidationError> {
    validate_power_protocol_version(req.protocol_version)
        .map_err(PowerValidationError::InvalidRequest)?;
    validate_uuid("request_id", &req.request_id).map_err(PowerValidationError::InvalidRequest)?;
    validate_power_entity_id(&req.entity_id).map_err(PowerValidationError::InvalidEntity)?;
    validate_cycle_id(&req.cycle_id).map_err(PowerValidationError::InvalidRequest)?;
    if let Some(recording_id) = &req.recording_id {
        validate_uuid("recording_id", recording_id)
            .map_err(PowerValidationError::InvalidRequest)?;
    }
    Ok(())
}

pub(super) fn validate_command_request(
    req: &PowerCommandRequest,
    entity_allowed: impl FnOnce(&str) -> bool,
) -> std::result::Result<(), (PowerReasonCode, String)> {
    validate_power_command_fields(req).map_err(PowerValidationError::into_parts)?;
    if !entity_allowed(&req.entity_id) {
        return Err((
            PowerReasonCode::InvalidEntity,
            format!("unknown entity_id: {}", req.entity_id),
        ));
    }
    Ok(())
}

pub(super) fn default_snapshot(
    entity_id: &str,
    role: PowerRole,
    now_ms: u64,
) -> PowerStateSnapshot {
    PowerStateSnapshot {
        protocol_version: POWER_PROTOCOL_VERSION,
        entity_id: entity_id.to_string(),
        role,
        mode: PowerMode::Active,
        reason: PowerReason::StartupRestore,
        cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
        next_cycle_at_ms: None,
        active_cycle_id: None,
        last_error: None,
        updated_at_ms: now_ms,
        boot_id: None,
    }
}

pub(super) fn restore_snapshot(
    persisted: &PersistedPowerState,
    entity_id: &str,
    role: PowerRole,
    now_ms: u64,
) -> PowerStateSnapshot {
    let Some(mut snap) = persisted.get(entity_id).cloned() else {
        return default_snapshot(entity_id, role, now_ms);
    };
    if snap.protocol_version != POWER_PROTOCOL_VERSION {
        warn!(
            entity_id = %entity_id,
            persisted_version = snap.protocol_version,
            expected_version = POWER_PROTOCOL_VERSION,
            "normalizing persisted snapshot protocol_version"
        );
        snap.protocol_version = POWER_PROTOCOL_VERSION;
    }
    if snap.entity_id != entity_id {
        warn!(
            map_entity_id = %entity_id,
            snapshot_entity_id = %snap.entity_id,
            "normalizing mismatched persisted snapshot entity_id to map key"
        );
        snap.entity_id = entity_id.to_string();
    }
    snap.role = role;
    if validate_cycle_interval_secs(snap.cycle_interval_s).is_err() {
        warn!(
            entity_id = %entity_id,
            invalid_interval_s = snap.cycle_interval_s,
            default_interval_s = DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            "invalid persisted cycle_interval_s; resetting to default"
        );
        snap.cycle_interval_s = DEFAULT_STANDBY_CYCLE_INTERVAL_SECS;
    }
    match snap.mode {
        PowerMode::CycleClip => {
            snap.mode = PowerMode::Standby;
            snap.reason = PowerReason::StartupRestore;
            snap.active_cycle_id = None;
            snap.next_cycle_at_ms = Some(deadline_after_secs(now_ms, snap.cycle_interval_s));
            snap.updated_at_ms = now_ms.max(snap.updated_at_ms.saturating_add(1));
        }
        PowerMode::Waking => {
            snap.mode = PowerMode::Active;
            snap.reason = PowerReason::StartupRestore;
            snap.active_cycle_id = None;
            snap.next_cycle_at_ms = None;
            snap.updated_at_ms = now_ms.max(snap.updated_at_ms.saturating_add(1));
        }
        PowerMode::Active | PowerMode::LightSleep | PowerMode::Error | PowerMode::Unreachable => {
            snap.active_cycle_id = None;
            snap.next_cycle_at_ms = None;
        }
        PowerMode::Standby => {
            snap.active_cycle_id = None;
            let max_next = deadline_after_secs(now_ms, snap.cycle_interval_s);
            snap.next_cycle_at_ms = Some(match snap.next_cycle_at_ms {
                Some(next) if next <= max_next => next,
                Some(next) => {
                    warn!(
                        entity_id = %entity_id,
                        persisted_next_cycle_at_ms = next,
                        clamped_next_cycle_at_ms = max_next,
                        "clamping future persisted next_cycle_at_ms to current clock deadline"
                    );
                    max_next
                }
                None => max_next,
            });
        }
    }
    snap
}

pub(super) async fn persist_snapshots_best_effort(
    store: &PowerStateStore,
    snapshots: impl Iterator<Item = PowerStateSnapshot>,
) {
    let mut persisted = PersistedPowerState::new();
    for snap in snapshots {
        persisted.set(snap);
    }
    let store = store.clone();
    let path_display = store.path().display().to_string();
    match tokio::task::spawn_blocking(move || store.save(&persisted)).await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            warn!(
                path = %path_display,
                error = %err,
                "failed to persist power state; continuing with in-memory state"
            );
        }
        Err(join_err) => {
            warn!(
                path = %path_display,
                error = %join_err,
                "persist task failed; continuing with in-memory state"
            );
        }
    }
}

pub(super) fn make_reply(
    request_id: String,
    accepted: bool,
    reason_code: Option<PowerReasonCode>,
    detail: Option<String>,
    snapshot: Option<PowerStateSnapshot>,
) -> PowerCommandReply {
    PowerCommandReply {
        protocol_version: POWER_PROTOCOL_VERSION,
        request_id,
        accepted,
        reason_code,
        detail,
        snapshot,
    }
}

pub(super) fn reject_outcome(
    request_id: String,
    code: PowerReasonCode,
    detail: impl Into<String>,
    snapshot: Option<PowerStateSnapshot>,
) -> TransitionOutcome {
    TransitionOutcome {
        reply: make_reply(
            request_id,
            false,
            Some(code),
            Some(detail.into()),
            snapshot.clone(),
        ),
        snapshot,
        state_changed: false,
        cycle_guard_deadline_ms: None,
        cancel_cycle_timer: false,
    }
}

pub fn unchanged_ok_outcome(
    request_id: String,
    code: Option<PowerReasonCode>,
    snapshot: PowerStateSnapshot,
) -> TransitionOutcome {
    TransitionOutcome {
        reply: make_reply(request_id, true, code, None, Some(snapshot.clone())),
        snapshot: Some(snapshot),
        state_changed: false,
        cycle_guard_deadline_ms: None,
        cancel_cycle_timer: false,
    }
}

pub(super) fn deadline_after_secs(now_ms: u64, secs: u64) -> u64 {
    now_ms.saturating_add(secs.saturating_mul(1_000))
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[test]
    fn typed_validation_distinguishes_entity_interval_and_request_errors() {
        let valid_req = PowerCommandRequest {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: Uuid::new_v4().to_string(),
            entity_id: "rover-kiwi".to_string(),
            reason: None,
            action: PowerAction::Wake,
        };
        assert!(validate_power_command_fields(&valid_req).is_ok());

        let mut bad_entity = valid_req.clone();
        bad_entity.entity_id = "-bad".to_string();
        assert!(matches!(
            validate_power_command_fields(&bad_entity),
            Err(PowerValidationError::InvalidEntity(_))
        ));

        let mut bad_interval = valid_req.clone();
        bad_interval.action = PowerAction::SetCycleInterval {
            cycle_interval_s: 10,
        };
        assert!(matches!(
            validate_power_command_fields(&bad_interval),
            Err(PowerValidationError::InvalidInterval(_))
        ));

        let mut bad_version = valid_req;
        bad_version.protocol_version = 99;
        assert!(matches!(
            validate_power_command_fields(&bad_version),
            Err(PowerValidationError::InvalidRequest(_))
        ));

        let valid_done = CycleClipDoneRequest {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: Uuid::new_v4().to_string(),
            entity_id: "rover-kiwi".to_string(),
            cycle_id: "cyc-1".to_string(),
            recording_id: Some(Uuid::new_v4().to_string()),
            succeeded: true,
            detail: None,
        };
        assert!(validate_cycle_done_fields(&valid_done).is_ok());

        let mut bad_done_entity = valid_done.clone();
        bad_done_entity.entity_id = "../bad".to_string();
        assert!(matches!(
            validate_cycle_done_fields(&bad_done_entity),
            Err(PowerValidationError::InvalidEntity(_))
        ));

        let mut bad_done_rec = valid_done;
        bad_done_rec.recording_id = Some("not-a-uuid".to_string());
        assert!(matches!(
            validate_cycle_done_fields(&bad_done_rec),
            Err(PowerValidationError::InvalidRequest(_))
        ));
    }

    #[test]
    fn restore_snapshot_advances_timestamp_when_rewriting_transient_modes() {
        for (transient_mode, expected_mode) in [
            (PowerMode::CycleClip, PowerMode::Standby),
            (PowerMode::Waking, PowerMode::Active),
        ] {
            let mut persisted = PersistedPowerState::new();
            let prev_ts = 1_700_000_010_000_u64;
            persisted.set(PowerStateSnapshot {
                protocol_version: POWER_PROTOCOL_VERSION,
                entity_id: "rover-kiwi".into(),
                role: PowerRole::Rover,
                mode: transient_mode,
                reason: PowerReason::StandbyCycle,
                cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
                next_cycle_at_ms: None,
                active_cycle_id: Some("cyc-crash".into()),
                last_error: None,
                updated_at_ms: prev_ts,
                boot_id: None,
            });

            // Even when clock == prev_ts (or behind prev_ts), updated_at_ms must strictly advance.
            let same_clock = restore_snapshot(&persisted, "rover-kiwi", PowerRole::Rover, prev_ts);
            assert_eq!(same_clock.mode, expected_mode);
            assert_eq!(same_clock.reason, PowerReason::StartupRestore);
            assert_eq!(same_clock.active_cycle_id, None);
            assert_eq!(same_clock.updated_at_ms, prev_ts + 1);

            let newer_now = prev_ts + 5_000;
            let newer_clock =
                restore_snapshot(&persisted, "rover-kiwi", PowerRole::Rover, newer_now);
            assert_eq!(newer_clock.mode, expected_mode);
            assert_eq!(newer_clock.updated_at_ms, newer_now);
        }
    }
}
