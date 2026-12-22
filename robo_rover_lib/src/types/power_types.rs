use serde::{Deserialize, Serialize};

use super::{validate_id, validate_uuid};

/// Wire protocol version for power management messages.
pub const POWER_PROTOCOL_VERSION: u8 = 1;
/// Default interval between standby wake cycles (15 minutes).
pub const DEFAULT_STANDBY_CYCLE_INTERVAL_SECS: u64 = 900;
/// Minimum allowed interval between standby wake cycles (5 minutes).
pub const MIN_STANDBY_CYCLE_INTERVAL_SECS: u64 = 300;
/// Maximum allowed interval between standby wake cycles (24 hours).
pub const MAX_STANDBY_CYCLE_INTERVAL_SECS: u64 = 86_400;
/// Default duration for a scheduled standby cycle clip in seconds.
pub const DEFAULT_CYCLE_CLIP_SECONDS: u64 = 10;
/// Minimum allowed duration for a standby cycle clip in seconds.
pub const MIN_CYCLE_CLIP_SECONDS: u64 = 1;
/// Maximum allowed duration for a standby cycle clip in seconds.
pub const MAX_CYCLE_CLIP_SECONDS: u64 = 60;
/// Default local auto-wake timeout after a Zenoh partition on a rover (30 minutes).
pub const DEFAULT_PARTITION_WAKE_SECS: u64 = 1_800;
/// Maximum allowed length for a standby cycle clip identifier.
pub const MAX_CYCLE_ID_LEN: usize = 128;

/// Role of the `power_service` instance emitting or handling power state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PowerRole {
    Orchestra,
    Rover,
}

/// Current operational power mode for a managed rover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PowerMode {
    Active,
    LightSleep,
    Standby,
    CycleClip,
    Waking,
    Unreachable,
    Error,
}

/// Boot-time power mode passed via `dora start --env POWER_BOOT_MODE=<value>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PowerBootMode {
    Awake,
    CycleClip,
    Standby,
}

impl PowerBootMode {
    /// Non-numeric, `$`-free string value compatible with `dora start --env`.
    pub fn as_env_str(self) -> &'static str {
        match self {
            Self::Awake => "awake",
            Self::CycleClip => "cycle_clip",
            Self::Standby => "standby",
        }
    }
}

/// Cause of a power mode transition or state report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PowerReason {
    Manual,
    StandbyCycle,
    PartitionAutoWake,
    StartupRestore,
    ErrorRecovery,
}

/// Machine-readable reason code for rejected or blocked power commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PowerReasonCode {
    InvalidRequest,
    InvalidEntity,
    InvalidInterval,
    BusyTransition,
    AlreadyInState,
    NotSelectedRover,
    RoverUnreachable,
    DoraCliError,
    Timeout,
    RoverInStandby,
    RoverInLightSleep,
}

/// Action carried by a [`PowerCommandRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum PowerAction {
    /// Put heavy rover inference/camera pipelines into light sleep.
    SetLightSleep,
    /// Stop the rover dataflow into standby, optionally updating the cycle interval.
    SetStandby { cycle_interval_s: Option<u64> },
    /// Wake the rover back to full `Active` operation.
    Wake,
    /// Update the standby cycle interval (seconds) without changing mode.
    SetCycleInterval { cycle_interval_s: u64 },
    /// Start a bounded standby cycle clip on the rover.
    StartCycleClip { cycle_id: String, clip_seconds: u64 },
    /// Return a rover from `CycleClip` to `Standby`.
    StopToStandby,
    /// Query the current [`PowerStateSnapshot`].
    GetState,
}

/// Request sent over HTTP (`POST /v1/power/cmd`) or Zenoh (`power/{entity}/cmd`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PowerCommandRequest {
    /// Wire protocol version (`POWER_PROTOCOL_VERSION`).
    pub protocol_version: u8,
    /// Caller-generated UUID correlating the request and its [`PowerCommandReply`].
    pub request_id: String,
    /// Target rover entity ID (e.g. `"rover-kiwi"`).
    pub entity_id: String,
    /// Optional transition reason; callers may omit (`None` implies `Manual`).
    #[serde(default)]
    pub reason: Option<PowerReason>,
    /// Requested power action and parameters.
    #[serde(flatten)]
    pub action: PowerAction,
}

/// Point-in-time power state snapshot published on `power/{entity}/state` and SSE.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PowerStateSnapshot {
    /// Wire protocol version (`POWER_PROTOCOL_VERSION`).
    pub protocol_version: u8,
    /// Managed rover entity ID (e.g. `"rover-kiwi"`).
    pub entity_id: String,
    /// Role of the service reporting this snapshot.
    pub role: PowerRole,
    /// Current power mode of the rover.
    pub mode: PowerMode,
    /// Reason for the most recent transition or state report.
    pub reason: PowerReason,
    /// Configured standby cycle interval in seconds (`300..=86_400`).
    pub cycle_interval_s: u64,
    /// Unix epoch timestamp in milliseconds for the next scheduled cycle clip, if armed.
    #[serde(default)]
    pub next_cycle_at_ms: Option<u64>,
    /// Active cycle clip identifier while in `CycleClip`, otherwise `None`.
    #[serde(default)]
    pub active_cycle_id: Option<String>,
    /// Human-readable error detail from the most recent failure, if any.
    #[serde(default)]
    pub last_error: Option<String>,
    /// Unix epoch timestamp in milliseconds when this snapshot was produced.
    pub updated_at_ms: u64,
    /// Random ID of the Rover service process that produced this snapshot. `updated_at_ms` only
    /// orders snapshots sharing a `boot_id`, so a restarted Rover with a wrong clock is still heard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boot_id: Option<String>,
}

/// Reply returned for a [`PowerCommandRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PowerCommandReply {
    /// Wire protocol version (`POWER_PROTOCOL_VERSION`).
    pub protocol_version: u8,
    /// Request UUID copied from [`PowerCommandRequest::request_id`].
    pub request_id: String,
    /// Whether the command succeeded or was accepted.
    pub accepted: bool,
    /// Reason code explaining rejection or idempotency, when applicable.
    #[serde(default)]
    pub reason_code: Option<PowerReasonCode>,
    /// Optional human-readable diagnostic detail.
    #[serde(default)]
    pub detail: Option<String>,
    /// Resulting rover snapshot, if available.
    #[serde(default)]
    pub snapshot: Option<PowerStateSnapshot>,
}

/// Notification sent to `POST /v1/power/cycle-done` once a cycle clip finishes or aborts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CycleClipDoneRequest {
    /// Wire protocol version (`POWER_PROTOCOL_VERSION`).
    pub protocol_version: u8,
    /// Caller-generated UUID for request correlation.
    pub request_id: String,
    /// Target rover entity ID.
    pub entity_id: String,
    /// Cycle identifier matching the active `StartCycleClip` request.
    pub cycle_id: String,
    /// Recording UUID created for the cycle clip, if recording started.
    #[serde(default)]
    pub recording_id: Option<String>,
    /// Whether the cycle clip completed successfully.
    pub succeeded: bool,
    /// Optional failure or abort detail.
    #[serde(default)]
    pub detail: Option<String>,
}

/// Zenoh key expression for rover power commands: `power/{entity}/cmd`.
pub fn power_cmd_key(entity: &str) -> String {
    format!("power/{entity}/cmd")
}

/// Zenoh key expression for rover power state snapshots: `power/{entity}/state`.
pub fn power_state_key(entity: &str) -> String {
    format!("power/{entity}/state")
}

/// Validate that `version` matches [`POWER_PROTOCOL_VERSION`].
pub fn validate_power_protocol_version(version: u8) -> Result<(), String> {
    (version == POWER_PROTOCOL_VERSION)
        .then_some(())
        .ok_or_else(|| format!("unsupported power protocol version: {version}"))
}

/// Validate that `entity_id` has a sane length/charset, rejects leading `-`, and is safe as a single Zenoh key segment.
pub fn validate_power_entity_id(entity_id: &str) -> Result<(), String> {
    validate_id("entity_id", entity_id)?;
    if entity_id == "." || entity_id == ".." || entity_id.starts_with('-') {
        return Err("invalid entity_id".into());
    }
    Ok(())
}

/// Validate that `cycle_interval_s` falls within `300..=86_400`.
pub fn validate_cycle_interval_secs(cycle_interval_s: u64) -> Result<(), String> {
    (MIN_STANDBY_CYCLE_INTERVAL_SECS..=MAX_STANDBY_CYCLE_INTERVAL_SECS)
        .contains(&cycle_interval_s)
        .then_some(())
        .ok_or_else(|| {
            format!(
                "cycle_interval_s must be between {MIN_STANDBY_CYCLE_INTERVAL_SECS} and {MAX_STANDBY_CYCLE_INTERVAL_SECS}"
            )
        })
}

/// Validate that `clip_seconds` falls within `1..=60`.
pub fn validate_cycle_clip_seconds(clip_seconds: u64) -> Result<(), String> {
    (MIN_CYCLE_CLIP_SECONDS..=MAX_CYCLE_CLIP_SECONDS)
        .contains(&clip_seconds)
        .then_some(())
        .ok_or_else(|| {
            format!(
                "clip_seconds must be between {MIN_CYCLE_CLIP_SECONDS} and {MAX_CYCLE_CLIP_SECONDS}"
            )
        })
}

/// Validate that `cycle_id` is non-empty/non-whitespace and at most [`MAX_CYCLE_ID_LEN`] bytes.
pub fn validate_cycle_id(cycle_id: &str) -> Result<(), String> {
    if cycle_id.trim().is_empty() || cycle_id.len() > MAX_CYCLE_ID_LEN {
        return Err("invalid cycle_id".into());
    }
    Ok(())
}

impl PowerCommandRequest {
    /// Validate protocol version, UUID `request_id`, Zenoh-safe `entity_id`, and action bounds.
    pub fn validate(&self) -> Result<(), String> {
        validate_power_protocol_version(self.protocol_version)?;
        validate_uuid("request_id", &self.request_id)?;
        validate_power_entity_id(&self.entity_id)?;
        match &self.action {
            PowerAction::SetStandby {
                cycle_interval_s: Some(secs),
            } => validate_cycle_interval_secs(*secs),
            PowerAction::SetCycleInterval { cycle_interval_s } => {
                validate_cycle_interval_secs(*cycle_interval_s)
            }
            PowerAction::StartCycleClip {
                cycle_id,
                clip_seconds,
            } => {
                validate_cycle_id(cycle_id)?;
                validate_cycle_clip_seconds(*clip_seconds)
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
}

impl PowerStateSnapshot {
    /// Validate protocol version, Zenoh-safe `entity_id`, interval bounds, optional `active_cycle_id`, and optional `boot_id`.
    pub fn validate(&self) -> Result<(), String> {
        validate_power_protocol_version(self.protocol_version)?;
        validate_power_entity_id(&self.entity_id)?;
        validate_cycle_interval_secs(self.cycle_interval_s)?;
        if let Some(cycle_id) = &self.active_cycle_id {
            validate_cycle_id(cycle_id)?;
        }
        if let Some(boot_id) = &self.boot_id {
            validate_uuid("boot_id", boot_id)?;
        }
        Ok(())
    }
}

impl PowerCommandReply {
    /// Validate protocol version, UUID `request_id`, rejection invariants, and optional snapshot.
    pub fn validate(&self) -> Result<(), String> {
        validate_power_protocol_version(self.protocol_version)?;
        validate_uuid("request_id", &self.request_id)?;
        if !self.accepted && self.reason_code.is_none() {
            return Err("rejected power command reply requires reason_code".into());
        }
        if let Some(snapshot) = &self.snapshot {
            snapshot.validate()?;
        }
        Ok(())
    }
}

impl CycleClipDoneRequest {
    /// Validate protocol version, UUIDs, Zenoh-safe `entity_id`, and non-empty `cycle_id`.
    pub fn validate(&self) -> Result<(), String> {
        validate_power_protocol_version(self.protocol_version)?;
        validate_uuid("request_id", &self.request_id)?;
        validate_power_entity_id(&self.entity_id)?;
        validate_cycle_id(&self.cycle_id)?;
        if let Some(recording_id) = &self.recording_id {
            validate_uuid("recording_id", recording_id)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_uuid() -> String {
        "6ba7b810-9dad-11d1-80b4-00c04fd430c8".into()
    }

    fn sample_snapshot() -> PowerStateSnapshot {
        PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".into(),
            role: PowerRole::Orchestra,
            mode: PowerMode::Standby,
            reason: PowerReason::Manual,
            cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: Some(1_720_000_900_000),
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: 1_720_000_000_000,
            boot_id: None,
        }
    }

    #[test]
    fn enums_round_trip_with_expected_snake_case_strings() {
        assert_eq!(
            serde_json::to_value(PowerBootMode::Standby).unwrap(),
            json!("standby")
        );
        assert_eq!(
            serde_json::from_value::<PowerBootMode>(json!("cycle_clip")).unwrap(),
            PowerBootMode::CycleClip
        );
        for mode in [
            PowerBootMode::Awake,
            PowerBootMode::CycleClip,
            PowerBootMode::Standby,
        ] {
            let env_str = mode.as_env_str();
            assert!(!env_str.contains('$'));
            assert!(env_str.parse::<f64>().is_err());
            assert_eq!(serde_json::to_value(mode).unwrap(), json!(env_str));
        }

        assert_eq!(
            serde_json::to_value(PowerReasonCode::NotSelectedRover).unwrap(),
            json!("not_selected_rover")
        );
        assert_eq!(
            serde_json::from_value::<PowerReasonCode>(json!("not_selected_rover")).unwrap(),
            PowerReasonCode::NotSelectedRover
        );

        for (role, expected) in [
            (PowerRole::Orchestra, "orchestra"),
            (PowerRole::Rover, "rover"),
        ] {
            let value = serde_json::to_value(role).unwrap();
            assert_eq!(value, json!(expected));
            assert_eq!(serde_json::from_value::<PowerRole>(value).unwrap(), role);
        }

        for (mode, expected) in [
            (PowerMode::Active, "active"),
            (PowerMode::LightSleep, "light_sleep"),
            (PowerMode::Standby, "standby"),
            (PowerMode::CycleClip, "cycle_clip"),
            (PowerMode::Waking, "waking"),
            (PowerMode::Unreachable, "unreachable"),
            (PowerMode::Error, "error"),
        ] {
            let value = serde_json::to_value(mode).unwrap();
            assert_eq!(value, json!(expected));
            assert_eq!(serde_json::from_value::<PowerMode>(value).unwrap(), mode);
        }

        for (reason, expected) in [
            (PowerReason::Manual, "manual"),
            (PowerReason::StandbyCycle, "standby_cycle"),
            (PowerReason::PartitionAutoWake, "partition_auto_wake"),
            (PowerReason::StartupRestore, "startup_restore"),
            (PowerReason::ErrorRecovery, "error_recovery"),
        ] {
            let value = serde_json::to_value(reason).unwrap();
            assert_eq!(value, json!(expected));
            assert_eq!(
                serde_json::from_value::<PowerReason>(value).unwrap(),
                reason
            );
        }
    }

    #[test]
    fn structs_round_trip_json() {
        let req = PowerCommandRequest {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: sample_uuid(),
            entity_id: "rover-kiwi".into(),
            reason: Some(PowerReason::StandbyCycle),
            action: PowerAction::StartCycleClip {
                cycle_id: "cycle-001".into(),
                clip_seconds: DEFAULT_CYCLE_CLIP_SECONDS,
            },
        };
        req.validate().unwrap();
        let req_val = serde_json::to_value(&req).unwrap();
        assert_eq!(req_val["action"], "start_cycle_clip");
        assert_eq!(req_val["cycle_id"], "cycle-001");
        assert_eq!(req_val["clip_seconds"], 10);
        assert_eq!(
            serde_json::from_value::<PowerCommandRequest>(req_val).unwrap(),
            req
        );

        let omitted_reason: PowerCommandRequest = serde_json::from_value(json!({
            "protocol_version": 1,
            "request_id": sample_uuid(),
            "entity_id": "rover-kiwi",
            "action": "set_light_sleep"
        }))
        .unwrap();
        assert_eq!(omitted_reason.reason, None);
        assert_eq!(omitted_reason.action, PowerAction::SetLightSleep);
        omitted_reason.validate().unwrap();

        let snap = sample_snapshot();
        snap.validate().unwrap();
        let snap_val = serde_json::to_value(&snap).unwrap();
        assert_eq!(
            serde_json::from_value::<PowerStateSnapshot>(snap_val).unwrap(),
            snap
        );

        let reply = PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: sample_uuid(),
            accepted: false,
            reason_code: Some(PowerReasonCode::NotSelectedRover),
            detail: Some("Only the currently selected rover is supported".into()),
            snapshot: Some(snap),
        };
        reply.validate().unwrap();
        let reply_val = serde_json::to_value(&reply).unwrap();
        assert_eq!(reply_val["reason_code"], "not_selected_rover");
        assert_eq!(
            serde_json::from_value::<PowerCommandReply>(reply_val).unwrap(),
            reply
        );

        let done = CycleClipDoneRequest {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: sample_uuid(),
            entity_id: "rover-kiwi".into(),
            cycle_id: "cycle-001".into(),
            recording_id: Some("550e8400-e29b-41d4-a716-446655440000".into()),
            succeeded: true,
            detail: None,
        };
        done.validate().unwrap();
        let done_val = serde_json::to_value(&done).unwrap();
        assert_eq!(
            serde_json::from_value::<CycleClipDoneRequest>(done_val).unwrap(),
            done
        );
    }

    #[test]
    fn cycle_interval_bounds_enforced() {
        let mut req = PowerCommandRequest {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: sample_uuid(),
            entity_id: "rover-kiwi".into(),
            reason: None,
            action: PowerAction::SetCycleInterval {
                cycle_interval_s: 299,
            },
        };
        assert!(req.validate().is_err());

        req.action = PowerAction::SetCycleInterval {
            cycle_interval_s: 300,
        };
        assert!(req.validate().is_ok());

        req.action = PowerAction::SetCycleInterval {
            cycle_interval_s: 86_400,
        };
        assert!(req.validate().is_ok());

        req.action = PowerAction::SetCycleInterval {
            cycle_interval_s: 86_401,
        };
        assert!(req.validate().is_err());

        req.action = PowerAction::SetStandby {
            cycle_interval_s: Some(299),
        };
        assert!(req.validate().is_err());

        req.action = PowerAction::SetStandby {
            cycle_interval_s: Some(300),
        };
        assert!(req.validate().is_ok());

        let mut snap = sample_snapshot();
        snap.cycle_interval_s = 299;
        assert!(snap.validate().is_err());
        snap.cycle_interval_s = 86_401;
        assert!(snap.validate().is_err());
    }

    #[test]
    fn invalid_ids_versions_and_clip_bounds_are_rejected() {
        let base = PowerCommandRequest {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: sample_uuid(),
            entity_id: "rover-kiwi".into(),
            reason: None,
            action: PowerAction::Wake,
        };

        let mut bad_version = base.clone();
        bad_version.protocol_version = 2;
        assert!(bad_version.validate().is_err());

        let mut bad_uuid = base.clone();
        bad_uuid.request_id = "not-a-uuid".into();
        assert!(bad_uuid.validate().is_err());

        for bad_entity in [
            "",
            ".",
            "..",
            "-",
            "-x",
            "--help",
            "rover/kiwi",
            "rover*",
            "rover$1",
            "rover?",
            "rover#1",
            "rover kiwi",
            &"a".repeat(129),
        ] {
            let mut bad = base.clone();
            bad.entity_id = bad_entity.into();
            assert!(bad.validate().is_err(), "expected err for {bad_entity:?}");
        }

        for (cycle_id, clip_seconds, expected_ok) in [
            ("", 10, false),
            ("   ", 10, false),
            ("cycle-1", 0, false),
            ("cycle-1", 1, true),
            ("cycle-1", 60, true),
            ("cycle-1", 61, false),
        ] {
            let mut clip_req = base.clone();
            clip_req.action = PowerAction::StartCycleClip {
                cycle_id: cycle_id.into(),
                clip_seconds,
            };
            assert_eq!(clip_req.validate().is_ok(), expected_ok);
        }

        let rejected_without_code = PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: sample_uuid(),
            accepted: false,
            reason_code: None,
            detail: None,
            snapshot: None,
        };
        assert!(rejected_without_code.validate().is_err());

        let bad_done_rec_id = CycleClipDoneRequest {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: sample_uuid(),
            entity_id: "rover-kiwi".into(),
            cycle_id: "cycle-1".into(),
            recording_id: Some("bad-uuid".into()),
            succeeded: false,
            detail: None,
        };
        assert!(bad_done_rec_id.validate().is_err());
    }

    #[test]
    fn zenoh_topic_keys_format_correctly() {
        assert_eq!(power_cmd_key("rover-kiwi"), "power/rover-kiwi/cmd");
        assert_eq!(power_state_key("rover-kiwi"), "power/rover-kiwi/state");
    }

    #[test]
    fn set_standby_omitted_cycle_interval_deserializes_as_none() {
        let req: PowerCommandRequest = serde_json::from_value(json!({
            "protocol_version": POWER_PROTOCOL_VERSION,
            "request_id": sample_uuid(),
            "entity_id": "rover-kiwi",
            "action": "set_standby"
        }))
        .unwrap();
        assert_eq!(
            req.action,
            PowerAction::SetStandby {
                cycle_interval_s: None
            }
        );
        req.validate().unwrap();
    }

    #[test]
    fn boot_id_none_accepted_omitted_on_wire_and_defaults_on_deserialize() {
        let snap = sample_snapshot();
        assert_eq!(snap.boot_id, None);
        snap.validate().unwrap();

        let serialized = serde_json::to_value(&snap).unwrap();
        assert!(serialized.get("boot_id").is_none());

        let deserialized: PowerStateSnapshot = serde_json::from_value(serialized).unwrap();
        assert_eq!(deserialized.boot_id, None);
    }

    #[test]
    fn boot_id_valid_uuid_accepted_and_round_trips_json() {
        let mut snap = sample_snapshot();
        snap.boot_id = Some(sample_uuid());
        snap.validate().unwrap();

        let serialized = serde_json::to_value(&snap).unwrap();
        assert_eq!(serialized["boot_id"], sample_uuid());

        let deserialized: PowerStateSnapshot = serde_json::from_value(serialized).unwrap();
        assert_eq!(deserialized, snap);
        deserialized.validate().unwrap();
    }

    #[test]
    fn boot_id_invalid_values_are_rejected() {
        let long_string = "a".repeat(100 * 1024);
        for bad_boot_id in ["", "not-a-uuid", long_string.as_str()] {
            let mut snap = sample_snapshot();
            snap.boot_id = Some(bad_boot_id.into());
            let err = snap.validate().unwrap_err();
            assert_eq!(err, "invalid boot_id");
        }
    }
}
