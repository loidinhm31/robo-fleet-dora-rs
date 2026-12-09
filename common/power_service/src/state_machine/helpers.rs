use robo_rover_lib::types::{
    validate_cycle_clip_seconds, validate_cycle_id, validate_cycle_interval_secs,
    validate_power_entity_id, validate_power_protocol_version, PowerAction, PowerCommandReply,
    PowerCommandRequest, PowerMode, PowerReason, PowerReasonCode, PowerRole, PowerStateSnapshot,
    DEFAULT_STANDBY_CYCLE_INTERVAL_SECS, POWER_PROTOCOL_VERSION,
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

pub(super) fn validate_cycle_id_str(
    cycle_id: &str,
) -> std::result::Result<(), (PowerReasonCode, String)> {
    validate_cycle_id(cycle_id).map_err(|e| (PowerReasonCode::InvalidRequest, e))
}

pub(super) fn validate_command_request(
    req: &PowerCommandRequest,
    entity_allowed: impl FnOnce(&str) -> bool,
) -> std::result::Result<(), (PowerReasonCode, String)> {
    validate_power_protocol_version(req.protocol_version)
        .map_err(|e| (PowerReasonCode::InvalidRequest, e))?;
    validate_uuid("request_id", &req.request_id)
        .map_err(|e| (PowerReasonCode::InvalidRequest, e))?;
    validate_power_entity_id(&req.entity_id).map_err(|e| (PowerReasonCode::InvalidEntity, e))?;
    if !entity_allowed(&req.entity_id) {
        return Err((
            PowerReasonCode::InvalidEntity,
            format!("unknown entity_id: {}", req.entity_id),
        ));
    }
    match &req.action {
        PowerAction::SetStandby {
            cycle_interval_s: Some(secs),
        }
        | PowerAction::SetCycleInterval {
            cycle_interval_s: secs,
        } => validate_cycle_interval_secs(*secs).map_err(|e| (PowerReasonCode::InvalidInterval, e)),
        PowerAction::StartCycleClip {
            cycle_id,
            clip_seconds,
        } => {
            validate_cycle_id_str(cycle_id)?;
            validate_cycle_clip_seconds(*clip_seconds)
                .map_err(|e| (PowerReasonCode::InvalidRequest, e))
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
        }
        PowerMode::Waking => {
            snap.mode = PowerMode::Active;
            snap.reason = PowerReason::StartupRestore;
            snap.active_cycle_id = None;
            snap.next_cycle_at_ms = None;
        }
        PowerMode::Active | PowerMode::LightSleep | PowerMode::Error | PowerMode::Unreachable => {
            snap.active_cycle_id = None;
            snap.next_cycle_at_ms = None;
        }
        PowerMode::Standby => {
            snap.active_cycle_id = None;
            if snap.next_cycle_at_ms.is_none() {
                snap.next_cycle_at_ms = Some(deadline_after_secs(now_ms, snap.cycle_interval_s));
            }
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

pub(super) fn unchanged_ok_outcome(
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
