use std::path::PathBuf;

use eyre::Result;
use robo_rover_lib::PowerRole;

mod parse;

use parse::{
    parse_bool, parse_cycle_clip_seconds, parse_entities, parse_non_empty_path,
    parse_non_empty_string, parse_nonzero_u16, parse_optional_non_empty,
    parse_optional_nonzero_u16, parse_partition_wake_secs, parse_prune_keep, parse_role,
};

const DEFAULT_ORCHESTRA_HTTP_PORT: u16 = 3031;
const DEFAULT_ROVER_HTTP_PORT: u16 = 3032;
const DEFAULT_ORCHESTRA_ZENOH_LISTEN: &str = "tcp/127.0.0.1:7449";
const DEFAULT_ROVER_ZENOH_CONNECT: &str = "tcp/127.0.0.1:7449";

/// Runtime configuration for `power_service`, loaded and validated from environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PowerConfig {
    pub role: PowerRole,
    pub entity_id: String,
    pub managed_rovers: Vec<String>,
    pub dataflow_name: String,
    pub dataflow_yaml: PathBuf,
    pub state_file: PathBuf,
    pub http_port: u16,
    pub zenoh_listen: Option<String>,
    pub zenoh_connect: Option<String>,
    pub manage_daemon: bool,
    pub prune_script: PathBuf,
    pub dora_out_dir: PathBuf,
    pub prune_keep: usize,
    pub cycle_clip_seconds: u64,
    pub partition_wake_secs: u64,
    pub dora_bin: PathBuf,
    pub dora_coordinator_port: Option<u16>,
}

impl PowerConfig {
    /// Load and validate configuration from process environment variables.
    pub fn from_env() -> Result<Self> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Load and validate configuration from a caller-provided lookup function.
    ///
    /// Tests use this entry point so configuration can be verified deterministically
    /// without mutating process environment variables.
    pub fn from_lookup<F>(lookup: F) -> Result<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        let role = parse_role(lookup("POWER_ROLE"))?;
        let (entity_id, managed_rovers) = parse_entities(role, &lookup)?;

        let default_df_name = match role {
            PowerRole::Orchestra => "orchestra",
            PowerRole::Rover => entity_id.as_str(),
        };
        let dataflow_name = parse_non_empty_string(
            lookup("POWER_DATAFLOW_NAME"),
            "POWER_DATAFLOW_NAME",
            default_df_name,
        )?;

        let default_df_yaml = match role {
            PowerRole::Orchestra => "orchestra/orchestra-dataflow.yml",
            PowerRole::Rover => "rover-kiwi/rover-kiwi-dataflow.yml",
        };
        let dataflow_yaml = parse_non_empty_path(
            lookup("POWER_DATAFLOW_YAML"),
            "POWER_DATAFLOW_YAML",
            default_df_yaml,
        )?;

        let state_file = parse_non_empty_path(
            lookup("POWER_STATE_FILE"),
            "POWER_STATE_FILE",
            "power-state.json",
        )?;

        let default_http_port = match role {
            PowerRole::Orchestra => DEFAULT_ORCHESTRA_HTTP_PORT,
            PowerRole::Rover => DEFAULT_ROVER_HTTP_PORT,
        };
        let http_port = parse_nonzero_u16(
            lookup("POWER_HTTP_PORT"),
            "POWER_HTTP_PORT",
            default_http_port,
        )?;

        let zenoh_listen = parse_optional_non_empty(
            lookup("POWER_ZENOH_LISTEN"),
            "POWER_ZENOH_LISTEN",
            match role {
                PowerRole::Orchestra => Some(DEFAULT_ORCHESTRA_ZENOH_LISTEN),
                PowerRole::Rover => None,
            },
        )?;
        let zenoh_connect = parse_optional_non_empty(
            lookup("POWER_ZENOH_CONNECT"),
            "POWER_ZENOH_CONNECT",
            match role {
                PowerRole::Orchestra => None,
                PowerRole::Rover => Some(DEFAULT_ROVER_ZENOH_CONNECT),
            },
        )?;

        let manage_daemon = parse_bool(
            lookup("POWER_MANAGE_DAEMON"),
            "POWER_MANAGE_DAEMON",
            matches!(role, PowerRole::Orchestra),
        )?;

        let prune_script = parse_non_empty_path(
            lookup("POWER_PRUNE_SCRIPT"),
            "POWER_PRUNE_SCRIPT",
            "scripts/prune-dora-out.sh",
        )?;
        let dora_out_dir = parse_non_empty_path(
            lookup("POWER_DORA_OUT_DIR"),
            "POWER_DORA_OUT_DIR",
            match role {
                PowerRole::Orchestra => "orchestra/out",
                PowerRole::Rover => "rover-kiwi/out",
            },
        )?;
        let prune_keep = parse_prune_keep(lookup("POWER_PRUNE_KEEP"))?;
        let cycle_clip_seconds = parse_cycle_clip_seconds(lookup("POWER_CYCLE_CLIP_SECONDS"))?;
        let partition_wake_secs = parse_partition_wake_secs(lookup("POWER_PARTITION_WAKE_SECS"))?;
        let dora_bin = parse_non_empty_path(lookup("DORA_BIN"), "DORA_BIN", "dora")?;
        let dora_coordinator_port =
            parse_optional_nonzero_u16(lookup("DORA_COORDINATOR_PORT"), "DORA_COORDINATOR_PORT")?;

        Ok(Self {
            role,
            entity_id,
            managed_rovers,
            dataflow_name,
            dataflow_yaml,
            state_file,
            http_port,
            zenoh_listen,
            zenoh_connect,
            manage_daemon,
            prune_script,
            dora_out_dir,
            prune_keep,
            cycle_clip_seconds,
            partition_wake_secs,
            dora_bin,
            dora_coordinator_port,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use robo_rover_lib::{DEFAULT_CYCLE_CLIP_SECONDS, DEFAULT_PARTITION_WAKE_SECS};

    use super::*;

    fn lookup_from(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |key| map.get(key).cloned()
    }

    #[test]
    fn rover_defaults_and_required_entity_id() {
        let cfg = PowerConfig::from_lookup(lookup_from(&[
            ("POWER_ROLE", "rover"),
            ("ENTITY_ID", "rover-kiwi"),
        ]))
        .expect("valid rover config");

        assert_eq!(cfg.role, PowerRole::Rover);
        assert_eq!(cfg.entity_id, "rover-kiwi");
        assert_eq!(cfg.managed_rovers, vec!["rover-kiwi"]);
        assert_eq!(cfg.dataflow_name, "rover-kiwi");
        assert_eq!(
            cfg.dataflow_yaml,
            PathBuf::from("rover-kiwi/rover-kiwi-dataflow.yml")
        );
        assert_eq!(cfg.state_file, PathBuf::from("power-state.json"));
        assert_eq!(cfg.http_port, 3032);
        assert_eq!(cfg.zenoh_listen, None);
        assert_eq!(cfg.zenoh_connect.as_deref(), Some("tcp/127.0.0.1:7449"));
        assert!(!cfg.manage_daemon);
        assert_eq!(cfg.prune_script, PathBuf::from("scripts/prune-dora-out.sh"));
        assert_eq!(cfg.dora_out_dir, PathBuf::from("rover-kiwi/out"));
        assert_eq!(cfg.prune_keep, 10);
        assert_eq!(cfg.cycle_clip_seconds, DEFAULT_CYCLE_CLIP_SECONDS);
        assert_eq!(cfg.partition_wake_secs, DEFAULT_PARTITION_WAKE_SECS);
        assert_eq!(cfg.dora_bin, PathBuf::from("dora"));
        assert_eq!(cfg.dora_coordinator_port, None);

        let err = PowerConfig::from_lookup(lookup_from(&[("POWER_ROLE", "rover")]))
            .expect_err("rover without ENTITY_ID must fail");
        assert!(err.to_string().contains("ENTITY_ID"));
    }

    #[test]
    fn orchestra_managed_rovers_and_entity_fallback() {
        let cfg = PowerConfig::from_lookup(lookup_from(&[
            ("POWER_ROLE", "orchestra"),
            ("POWER_MANAGED_ROVERS", "rover-kiwi, rover-2 , rover-kiwi"),
        ]))
        .expect("valid orchestra config");

        assert_eq!(cfg.role, PowerRole::Orchestra);
        assert_eq!(cfg.entity_id, "orchestra");
        assert_eq!(cfg.managed_rovers, vec!["rover-kiwi", "rover-2"]);
        assert_eq!(cfg.dataflow_name, "orchestra");
        assert_eq!(
            cfg.dataflow_yaml,
            PathBuf::from("orchestra/orchestra-dataflow.yml")
        );
        assert_eq!(cfg.http_port, 3031);
        assert_eq!(cfg.zenoh_listen.as_deref(), Some("tcp/127.0.0.1:7449"));
        assert_eq!(cfg.zenoh_connect, None);
        assert!(cfg.manage_daemon);
        assert_eq!(cfg.dora_out_dir, PathBuf::from("orchestra/out"));

        let fallback = PowerConfig::from_lookup(lookup_from(&[
            ("POWER_ROLE", "orchestra"),
            ("ENTITY_ID", "rover-kiwi"),
        ]))
        .expect("orchestra falls back to ENTITY_ID");
        assert_eq!(fallback.managed_rovers, vec!["rover-kiwi"]);
        assert_eq!(fallback.entity_id, "rover-kiwi");

        let missing = PowerConfig::from_lookup(lookup_from(&[("POWER_ROLE", "orchestra")]))
            .expect_err("orchestra without POWER_MANAGED_ROVERS or ENTITY_ID must fail");
        assert!(missing.to_string().contains("POWER_MANAGED_ROVERS"));
    }

    #[test]
    fn explicit_overrides_all_fields() {
        let cfg = PowerConfig::from_lookup(lookup_from(&[
            ("POWER_ROLE", "ROVER"),
            ("ENTITY_ID", "rover-alpha"),
            ("POWER_DATAFLOW_NAME", "custom-df"),
            ("POWER_DATAFLOW_YAML", "/tmp/df.yml"),
            ("POWER_STATE_FILE", "/var/lib/robo-fleet/power-state.json"),
            ("POWER_HTTP_PORT", "3099"),
            ("POWER_ZENOH_LISTEN", "tcp/127.0.0.1:7450"),
            ("POWER_ZENOH_CONNECT", "tcp/127.0.0.1:7449"),
            ("POWER_MANAGE_DAEMON", "true"),
            ("POWER_PRUNE_SCRIPT", "/app/scripts/prune-dora-out.sh"),
            ("POWER_DORA_OUT_DIR", "/tmp/out"),
            ("POWER_PRUNE_KEEP", "25"),
            ("POWER_CYCLE_CLIP_SECONDS", "45"),
            ("POWER_PARTITION_WAKE_SECS", "30"),
            ("DORA_BIN", "/usr/local/bin/dora"),
            ("DORA_COORDINATOR_PORT", "6014"),
        ]))
        .expect("overrides parse cleanly");

        assert_eq!(cfg.dataflow_name, "custom-df");
        assert_eq!(cfg.dataflow_yaml, PathBuf::from("/tmp/df.yml"));
        assert_eq!(
            cfg.state_file,
            PathBuf::from("/var/lib/robo-fleet/power-state.json")
        );
        assert_eq!(cfg.http_port, 3099);
        assert_eq!(cfg.zenoh_listen.as_deref(), Some("tcp/127.0.0.1:7450"));
        assert_eq!(cfg.zenoh_connect.as_deref(), Some("tcp/127.0.0.1:7449"));
        assert!(cfg.manage_daemon);
        assert_eq!(
            cfg.prune_script,
            PathBuf::from("/app/scripts/prune-dora-out.sh")
        );
        assert_eq!(cfg.dora_out_dir, PathBuf::from("/tmp/out"));
        assert_eq!(cfg.prune_keep, 25);
        assert_eq!(cfg.cycle_clip_seconds, 45);
        assert_eq!(cfg.partition_wake_secs, 30);
        assert_eq!(cfg.dora_bin, PathBuf::from("/usr/local/bin/dora"));
        assert_eq!(cfg.dora_coordinator_port, Some(6014));
    }

    #[test]
    fn rejects_invalid_values() {
        assert!(PowerConfig::from_lookup(lookup_from(&[])).is_err());
        assert!(PowerConfig::from_lookup(lookup_from(&[("POWER_ROLE", "invalid")])).is_err());

        for bad_entity in ["", "..", "rover/kiwi", "rover*", "rover$1"] {
            assert!(
                PowerConfig::from_lookup(lookup_from(&[
                    ("POWER_ROLE", "rover"),
                    ("ENTITY_ID", bad_entity),
                ]))
                .is_err(),
                "expected invalid ENTITY_ID for {bad_entity:?}"
            );
        }

        assert!(PowerConfig::from_lookup(lookup_from(&[
            ("POWER_ROLE", "orchestra"),
            ("POWER_MANAGED_ROVERS", "rover-kiwi,"),
        ]))
        .is_err());

        let base = [("POWER_ROLE", "rover"), ("ENTITY_ID", "rover-kiwi")];
        for (bad_k, bad_v) in [
            ("POWER_HTTP_PORT", "0"),
            ("POWER_HTTP_PORT", "abc"),
            ("POWER_MANAGE_DAEMON", "maybe"),
            ("POWER_PRUNE_KEEP", "0"),
            ("POWER_CYCLE_CLIP_SECONDS", "0"),
            ("POWER_CYCLE_CLIP_SECONDS", "61"),
            ("POWER_PARTITION_WAKE_SECS", "0"),
            ("DORA_COORDINATOR_PORT", "0"),
            ("DORA_BIN", ""),
            ("POWER_DATAFLOW_NAME", "   "),
            ("POWER_ZENOH_CONNECT", ""),
        ] {
            let mut pairs = base.to_vec();
            pairs.push((bad_k, bad_v));
            assert!(
                PowerConfig::from_lookup(lookup_from(&pairs)).is_err(),
                "expected error for {bad_k}={bad_v:?}"
            );
        }
    }
}
