use std::time::{Duration, Instant};

use robo_rover_lib::CameraAction;
use serde_json::Value;

const INITIAL_CAMERA_REOPEN_BACKOFF: Duration = Duration::from_millis(500);
const MAX_CAMERA_REOPEN_BACKOFF: Duration = Duration::from_secs(10);

/// Runtime power modes accepted via Dora `Event::ParamUpdate` for `power_mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodePowerMode {
    Active,
    Light,
}

/// Parse a `power_mode` runtime parameter update, ignoring unknown keys and warning on invalid values.
pub fn parse_power_mode_param(key: &str, value: &Value) -> Option<NodePowerMode> {
    if key != "power_mode" {
        return None;
    }

    match value.as_str() {
        Some("active") => Some(NodePowerMode::Active),
        Some("light") => Some(NodePowerMode::Light),
        _ => {
            tracing::warn!(key, ?value, "Ignoring invalid power_mode parameter value");
            None
        }
    }
}

/// Tracks desired camera open demand separately from power light-sleep suppression
/// and recording-only light-sleep wake overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PowerModeGate {
    desired_camera_open: bool,
    light_sleep: bool,
    recording_wake: bool,
}

impl Default for PowerModeGate {
    fn default() -> Self {
        Self {
            desired_camera_open: true,
            light_sleep: false,
            recording_wake: false,
        }
    }
}

impl PowerModeGate {
    pub fn is_light_sleep(&self) -> bool {
        self.light_sleep
    }

    pub fn is_recording_wake(&self) -> bool {
        self.recording_wake
    }

    pub fn desired_camera_open(&self) -> bool {
        self.desired_camera_open
    }

    pub fn should_hold_camera_open(&self) -> bool {
        self.desired_camera_open && (!self.light_sleep || self.recording_wake)
    }

    /// Record explicit camera demand from web/voice/targeted controls and return whether hardware should stay open.
    pub fn apply_camera_action(&mut self, action: &CameraAction) -> bool {
        self.desired_camera_open = match action {
            CameraAction::Start => true,
            CameraAction::Stop => false,
        };
        self.should_hold_camera_open()
    }

    /// Update recording-only light-sleep wake override when present.
    pub fn apply_recording_wake(&mut self, wake: Option<bool>) -> bool {
        if let Some(next_wake) = wake {
            self.recording_wake = next_wake;
        }
        self.should_hold_camera_open()
    }

    /// Apply a `NodePowerMode` transition, returning `true` only when light-sleep state actually changed.
    pub fn apply_power_mode(&mut self, mode: NodePowerMode) -> bool {
        let next_light_sleep = match mode {
            NodePowerMode::Active => false,
            NodePowerMode::Light => true,
        };
        if self.light_sleep == next_light_sleep {
            return false;
        }
        self.light_sleep = next_light_sleep;
        true
    }
}

/// Bounded exponential backoff for retrying transient camera reopen failures on tick.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CameraReopenBackoff {
    next_attempt: Option<Instant>,
    consecutive_failures: u32,
}

impl CameraReopenBackoff {
    pub fn is_due(&self, now: Instant) -> bool {
        self.next_attempt.is_some_and(|due| now >= due)
    }

    pub fn reset(&mut self) {
        self.next_attempt = None;
        self.consecutive_failures = 0;
    }

    /// Records a reopen failure and returns `true` on the first failure to avoid warning-log spam.
    pub fn record_failure(&mut self, now: Instant) -> bool {
        let shift = self.consecutive_failures.min(16);
        let delay = INITIAL_CAMERA_REOPEN_BACKOFF
            .saturating_mul(1u32 << shift)
            .min(MAX_CAMERA_REOPEN_BACKOFF);
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        self.next_attempt = Some(now + delay);
        self.consecutive_failures == 1
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_power_mode_param, CameraReopenBackoff, NodePowerMode, PowerModeGate};
    use robo_rover_lib::CameraAction;
    use serde_json::json;

    #[test]
    fn parse_power_mode_param_accepts_active_and_light_and_ignores_others() {
        assert_eq!(
            parse_power_mode_param("power_mode", &json!("active")),
            Some(NodePowerMode::Active)
        );
        assert_eq!(
            parse_power_mode_param("power_mode", &json!("light")),
            Some(NodePowerMode::Light)
        );
        assert_eq!(parse_power_mode_param("other_key", &json!("light")), None);
        assert_eq!(
            parse_power_mode_param("power_mode", &json!("standby")),
            None
        );
        assert_eq!(parse_power_mode_param("power_mode", &json!("ACTIVE")), None);
        assert_eq!(parse_power_mode_param("power_mode", &json!(null)), None);
        assert_eq!(parse_power_mode_param("power_mode", &json!(123)), None);
        assert_eq!(parse_power_mode_param("power_mode", &json!(true)), None);
    }

    #[test]
    fn power_mode_gate_defaults_to_active_with_camera_demand_enabled() {
        let gate = PowerModeGate::default();
        assert!(!gate.is_light_sleep());
        assert!(gate.desired_camera_open());
        assert!(gate.should_hold_camera_open());
    }

    #[test]
    fn power_mode_gate_transitions_are_idempotent() {
        let mut gate = PowerModeGate::default();

        assert!(!gate.apply_power_mode(NodePowerMode::Active));
        assert!(gate.apply_power_mode(NodePowerMode::Light));
        assert!(gate.is_light_sleep());
        assert!(!gate.should_hold_camera_open());

        assert!(!gate.apply_power_mode(NodePowerMode::Light));
        assert!(gate.apply_power_mode(NodePowerMode::Active));
        assert!(!gate.is_light_sleep());
        assert!(gate.should_hold_camera_open());
        assert!(!gate.apply_power_mode(NodePowerMode::Active));
    }

    #[test]
    fn power_mode_gate_preserves_camera_demand_across_light_active_cycles() {
        let mut gate = PowerModeGate::default();

        // Stopped camera before sleep stays stopped on wake.
        assert!(!gate.apply_camera_action(&CameraAction::Stop));
        assert!(!gate.desired_camera_open());
        assert!(gate.apply_power_mode(NodePowerMode::Light));
        assert!(gate.apply_power_mode(NodePowerMode::Active));
        assert!(!gate.desired_camera_open());
        assert!(!gate.should_hold_camera_open());

        // Start command during sleep updates demand without opening hardware until wake.
        assert!(gate.apply_power_mode(NodePowerMode::Light));
        assert!(!gate.apply_camera_action(&CameraAction::Start));
        assert!(gate.desired_camera_open());
        assert!(!gate.should_hold_camera_open());
        assert!(gate.apply_power_mode(NodePowerMode::Active));
        assert!(gate.should_hold_camera_open());

        // Stop command during sleep suppresses reopen on wake.
        assert!(gate.apply_power_mode(NodePowerMode::Light));
        assert!(!gate.apply_camera_action(&CameraAction::Stop));
        assert!(!gate.desired_camera_open());
        assert!(gate.apply_power_mode(NodePowerMode::Active));
        assert!(!gate.should_hold_camera_open());
    }

    #[test]
    fn camera_reopen_backoff_grows_bounded_and_resets() {
        let mut backoff = CameraReopenBackoff::default();
        let t0 = std::time::Instant::now();
        assert!(!backoff.is_due(t0));

        assert!(backoff.record_failure(t0));
        assert!(!backoff.is_due(t0 + super::Duration::from_millis(499)));
        assert!(backoff.is_due(t0 + super::Duration::from_millis(500)));

        assert!(!backoff.record_failure(t0 + super::Duration::from_millis(500)));
        assert!(!backoff.is_due(t0 + super::Duration::from_millis(1499)));
        assert!(backoff.is_due(t0 + super::Duration::from_millis(1500)));

        let mut cursor = t0 + super::Duration::from_millis(1500);
        for expected_secs in [2, 4, 8, 10, 10] {
            let expected = super::Duration::from_secs(expected_secs);
            assert!(!backoff.record_failure(cursor));
            assert!(!backoff.is_due(cursor + expected - super::Duration::from_millis(1)));
            assert!(backoff.is_due(cursor + expected));
            cursor += expected;
        }

        backoff.reset();
        assert!(!backoff.is_due(cursor + super::Duration::from_secs(60)));
        assert!(backoff.record_failure(cursor));
    }

    #[test]
    fn recording_wake_opens_camera_during_light_sleep_and_closes_on_release() {
        let mut gate = PowerModeGate::default();
        assert!(gate.apply_power_mode(NodePowerMode::Light));
        assert!(!gate.should_hold_camera_open());
        assert!(!gate.is_recording_wake());

        // Scheduled recording wakes camera during LightSleep.
        assert!(gate.apply_recording_wake(Some(true)));
        assert!(gate.is_light_sleep());
        assert!(gate.is_recording_wake());
        assert!(gate.should_hold_camera_open());

        // Unspecified wake field leaves override untouched.
        assert!(gate.apply_recording_wake(None));
        assert!(gate.should_hold_camera_open());

        // Release clears wake and suppresses camera immediately while preserving desired_camera_open.
        assert!(!gate.apply_recording_wake(Some(false)));
        assert!(gate.desired_camera_open());
        assert!(gate.is_light_sleep());
        assert!(!gate.is_recording_wake());
        assert!(!gate.should_hold_camera_open());

        // Explicit Stop while recording_wake=true still closes camera.
        assert!(gate.apply_recording_wake(Some(true)));
        assert!(!gate.apply_camera_action(&CameraAction::Stop));
        assert!(!gate.should_hold_camera_open());
    }
}
