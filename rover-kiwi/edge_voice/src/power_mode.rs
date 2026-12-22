use std::time::Duration;

use robo_rover_lib::types::PowerBootMode;
use serde_json::Value;

pub const POWER_MODE_PARAM_KEY: &str = "power_mode";
pub const POWER_BOOT_MODE_ENV: &str = "POWER_BOOT_MODE";
pub const IDLE_UNLOADED_POLL_CEILING: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodePowerMode {
    Active,
    LightSleep,
}

pub fn parse_power_mode_param(key: &str, value: &Value) -> Option<NodePowerMode> {
    if key != POWER_MODE_PARAM_KEY {
        return None;
    }
    match value.as_str() {
        Some("active") => Some(NodePowerMode::Active),
        Some("light") => Some(NodePowerMode::LightSleep),
        _ => {
            tracing::warn!(
                key,
                ?value,
                "ignored invalid edge_voice power_mode parameter"
            );
            None
        }
    }
}

pub fn parse_cycle_clip_boot_mode(raw: Option<&str>) -> bool {
    raw == Some(PowerBootMode::CycleClip.as_env_str())
}

pub fn is_cycle_clip_boot_mode() -> bool {
    parse_cycle_clip_boot_mode(std::env::var(POWER_BOOT_MODE_ENV).ok().as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvVarGuard {
        key: &'static str,
        previous: Option<String>,
    }

    impl EnvVarGuard {
        fn set(key: &'static str, value: Option<&str>) -> Self {
            let previous = std::env::var(key).ok();
            match value {
                Some(val) => std::env::set_var(key, val),
                None => std::env::remove_var(key),
            }
            Self { key, previous }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            match &self.previous {
                Some(val) => std::env::set_var(self.key, val),
                None => std::env::remove_var(self.key),
            }
        }
    }

    #[test]
    fn parses_valid_power_mode_param_and_ignores_others() {
        assert_eq!(
            parse_power_mode_param("power_mode", &json!("active")),
            Some(NodePowerMode::Active)
        );
        assert_eq!(
            parse_power_mode_param("power_mode", &json!("light")),
            Some(NodePowerMode::LightSleep)
        );
        assert_eq!(parse_power_mode_param("other_key", &json!("light")), None);
        assert_eq!(
            parse_power_mode_param("power_mode", &json!("standby")),
            None
        );
        assert_eq!(parse_power_mode_param("power_mode", &json!(123)), None);
        assert_eq!(parse_power_mode_param("power_mode", &json!(null)), None);
    }

    #[test]
    fn detects_cycle_clip_boot_mode_strictly() {
        assert!(parse_cycle_clip_boot_mode(Some(
            PowerBootMode::CycleClip.as_env_str()
        )));
        assert!(!parse_cycle_clip_boot_mode(Some(
            PowerBootMode::Awake.as_env_str()
        )));
        assert!(!parse_cycle_clip_boot_mode(Some(
            PowerBootMode::Standby.as_env_str()
        )));
        assert!(!parse_cycle_clip_boot_mode(Some("")));
        assert!(!parse_cycle_clip_boot_mode(None));
    }

    #[test]
    fn reads_power_boot_mode_from_env() {
        let _lock = ENV_LOCK.lock().unwrap();
        {
            let _guard = EnvVarGuard::set(POWER_BOOT_MODE_ENV, Some("cycle_clip"));
            assert!(is_cycle_clip_boot_mode());
        }
        {
            let _guard = EnvVarGuard::set(POWER_BOOT_MODE_ENV, Some("awake"));
            assert!(!is_cycle_clip_boot_mode());
        }
        {
            let _guard = EnvVarGuard::set(POWER_BOOT_MODE_ENV, None);
            assert!(!is_cycle_clip_boot_mode());
        }
    }
}
