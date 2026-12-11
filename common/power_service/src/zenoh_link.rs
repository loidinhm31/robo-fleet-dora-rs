use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use eyre::{eyre, WrapErr};
use robo_rover_lib::types::{
    power_cmd_key, validate_power_entity_id, PowerAction, PowerCommandReply, PowerCommandRequest,
};
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::config::PowerConfig;
use crate::dora_ctl::{
    DoraCliCtl, DEFAULT_CLEAN_TIMEOUT, DEFAULT_LIST_TIMEOUT, DEFAULT_PARAM_RETRY_TOTAL,
    DEFAULT_PARAM_SET_TIMEOUT, DEFAULT_START_TIMEOUT, DEFAULT_STOP_EXTRA_TIMEOUT,
    DEFAULT_UP_TIMEOUT,
};
use crate::pruner::DEFAULT_PRUNE_TIMEOUT;
use crate::state_machine::{RoverCommandSink, RoverTransportError, DEFAULT_STOP_GRACE_DURATION};

mod pubsub;

pub use pubsub::{
    run_orchestra_heartbeat_publisher, run_orchestra_state_subscriber, run_rover_cmd_queryable,
    run_rover_heartbeat_listener, run_rover_state_publisher, shutdown_service_runtime,
};
pub(crate) use pubsub::{
    spawn_orchestra_heartbeat_publisher, spawn_orchestra_state_subscriber,
    spawn_rover_cmd_queryable, spawn_rover_heartbeat_listener, spawn_rover_state_publisher,
};

pub const POWER_ORCHESTRA_HEARTBEAT_KEY: &str = "power/orchestra/heartbeat";
pub const POWER_ALL_STATES_KEY: &str = "power/*/state";
pub const DEFAULT_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(30);

const fn derive_stop_worst(
    stop_grace: Duration,
    stop_extra_timeout: Duration,
    list_timeout: Duration,
) -> Duration {
    stop_grace
        .saturating_add(stop_extra_timeout)
        .saturating_add(list_timeout)
}

const fn derive_wake_cmd_timeout(
    up_timeout: Duration,
    list_timeout: Duration,
    stop_grace: Duration,
    stop_extra_timeout: Duration,
    prune_timeout: Duration,
    start_timeout: Duration,
) -> Duration {
    let stop_worst = derive_stop_worst(stop_grace, stop_extra_timeout, list_timeout);
    up_timeout
        .saturating_add(list_timeout)
        .saturating_add(stop_worst)
        .saturating_add(prune_timeout)
        .saturating_add(start_timeout)
        .saturating_add(list_timeout)
}

const fn derive_standby_cmd_timeout(
    stop_grace: Duration,
    stop_extra_timeout: Duration,
    list_timeout: Duration,
    clean_timeout: Duration,
) -> Duration {
    derive_stop_worst(stop_grace, stop_extra_timeout, list_timeout)
        .saturating_add(clean_timeout)
        .saturating_add(list_timeout)
}

const fn derive_start_cycle_cmd_timeout(
    prune_timeout: Duration,
    start_timeout: Duration,
    list_timeout: Duration,
) -> Duration {
    prune_timeout
        .saturating_add(start_timeout)
        .saturating_add(list_timeout)
}

const fn derive_light_sleep_cmd_timeout(
    param_retry_total: Duration,
    param_set_timeout: Duration,
    list_timeout: Duration,
) -> Duration {
    param_retry_total
        .saturating_add(param_set_timeout)
        .saturating_add(list_timeout)
}

pub const DEFAULT_WAKE_CMD_TIMEOUT: Duration = derive_wake_cmd_timeout(
    DEFAULT_UP_TIMEOUT,
    DEFAULT_LIST_TIMEOUT,
    DEFAULT_STOP_GRACE_DURATION,
    DEFAULT_STOP_EXTRA_TIMEOUT,
    DEFAULT_PRUNE_TIMEOUT,
    DEFAULT_START_TIMEOUT,
);

pub const DEFAULT_STANDBY_CMD_TIMEOUT: Duration = derive_standby_cmd_timeout(
    DEFAULT_STOP_GRACE_DURATION,
    DEFAULT_STOP_EXTRA_TIMEOUT,
    DEFAULT_LIST_TIMEOUT,
    DEFAULT_CLEAN_TIMEOUT,
);

pub const DEFAULT_START_CYCLE_CMD_TIMEOUT: Duration = derive_start_cycle_cmd_timeout(
    DEFAULT_PRUNE_TIMEOUT,
    DEFAULT_START_TIMEOUT,
    DEFAULT_LIST_TIMEOUT,
);

pub const DEFAULT_LIGHT_SLEEP_CMD_TIMEOUT: Duration = derive_light_sleep_cmd_timeout(
    DEFAULT_PARAM_RETRY_TOTAL,
    DEFAULT_PARAM_SET_TIMEOUT,
    DEFAULT_LIST_TIMEOUT,
);

pub const DEFAULT_QUICK_CMD_TIMEOUT: Duration = DEFAULT_LIST_TIMEOUT;

/// Zenoh session endpoints and optional external JSON5 config override.
#[derive(Debug, Clone)]
pub struct ZenohLinkConfig {
    pub listen: Option<String>,
    pub connect: Option<String>,
    pub config_file: Option<PathBuf>,
}

impl ZenohLinkConfig {
    pub fn from_power_config(config: &PowerConfig, config_file: Option<PathBuf>) -> Self {
        Self {
            listen: config.zenoh_listen.clone(),
            connect: config.zenoh_connect.clone(),
            config_file,
        }
    }
}

/// Optional `POWER_ZENOH_CONFIG` file override from environment.
pub fn zenoh_config_path_from_env() -> Option<PathBuf> {
    std::env::var("POWER_ZENOH_CONFIG")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// Build programmatic peer-mode `zenoh::Config` with multicast scouting disabled.
pub fn build_zenoh_config(cfg: &ZenohLinkConfig) -> eyre::Result<zenoh::Config> {
    if let Some(path) = &cfg.config_file {
        return zenoh::Config::from_file(path).map_err(|err| {
            eyre!(
                "failed to load POWER_ZENOH_CONFIG from {}: {err}",
                path.display()
            )
        });
    }

    let mut zcfg = zenoh::Config::default();
    zcfg.insert_json5("mode", "\"peer\"")
        .map_err(|err| eyre!("failed to set zenoh mode=peer: {err}"))?;
    zcfg.insert_json5("scouting/multicast/enabled", "false")
        .map_err(|err| eyre!("failed to disable zenoh multicast scouting: {err}"))?;

    let listen_json = match &cfg.listen {
        Some(endpoint) => serde_json::to_string(&[endpoint])?,
        None => "[]".to_string(),
    };
    zcfg.insert_json5("listen/endpoints", &listen_json)
        .map_err(|err| eyre!("failed to configure zenoh listen/endpoints: {err}"))?;

    let connect_json = match &cfg.connect {
        Some(endpoint) => serde_json::to_string(&[endpoint])?,
        None => "[]".to_string(),
    };
    zcfg.insert_json5("connect/endpoints", &connect_json)
        .map_err(|err| eyre!("failed to configure zenoh connect/endpoints: {err}"))?;

    Ok(zcfg)
}

/// Returns `true` when a Zenoh locator endpoint (e.g. `tcp/127.0.0.1:7449` or `tcp/[::1]:7449`)
/// resolves to a loopback host address.
pub fn is_loopback_zenoh_endpoint(endpoint: &str) -> bool {
    let without_query = endpoint.split('?').next().unwrap_or(endpoint).trim();
    let host_port = without_query
        .split_once('/')
        .map(|(_, rest)| rest)
        .unwrap_or(without_query);
    if host_port.is_empty() {
        return false;
    }
    if let Some(after_open) = host_port.strip_prefix('[') {
        let Some((host, _)) = after_open.split_once(']') else {
            return false;
        };
        return host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
    }
    if let Ok(sock) = host_port.parse::<SocketAddr>() {
        return sock.ip().is_loopback();
    }
    let host = match host_port.rsplit_once(':') {
        Some((h, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => h,
        _ => host_port,
    };
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn warn_non_loopback_listeners(cfg: &ZenohLinkConfig, zcfg: &zenoh::Config) {
    let mut listeners: Vec<String> = Vec::new();
    if cfg.config_file.is_none() {
        if let Some(ep) = &cfg.listen {
            listeners.push(ep.clone());
        }
    } else if let Ok(json) = serde_json::from_str::<serde_json::Value>(&zcfg.to_string()) {
        if let Some(arr) = json["listen"]["endpoints"].as_array() {
            for val in arr {
                if let Some(ep) = val.as_str() {
                    listeners.push(ep.to_string());
                }
            }
        }
    }
    for endpoint in listeners {
        if !is_loopback_zenoh_endpoint(&endpoint) {
            warn!(
                listen_endpoint = %endpoint,
                "Zenoh power-service listener binds a non-loopback address; Zenoh :7449 has no built-in transport authentication — expose only on loopback or a trusted LAN/VPN, or configure transport TLS/auth via POWER_ZENOH_CONFIG"
            );
        }
    }
}

/// Open a Zenoh peer session from [`ZenohLinkConfig`].
pub async fn open_zenoh_session(cfg: &ZenohLinkConfig) -> eyre::Result<Arc<zenoh::Session>> {
    let zcfg = build_zenoh_config(cfg)?;
    warn_non_loopback_listeners(cfg, &zcfg);
    let session = zenoh::open(zcfg)
        .await
        .map_err(|err| eyre!("failed to open zenoh session: {err}"))?;
    Ok(Arc::new(session))
}

/// Heartbeat payload published periodically by Orchestra on `power/orchestra/heartbeat`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrchestraHeartbeat {
    pub protocol_version: u8,
    pub entity_id: String,
    pub ts_ms: u64,
}

/// Per-action-class Zenoh query timeout thresholds for [`ZenohRoverSink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZenohTimeoutConfig {
    pub wake_cmd_timeout: Duration,
    pub standby_cmd_timeout: Duration,
    pub start_cycle_cmd_timeout: Duration,
    pub light_sleep_cmd_timeout: Duration,
    pub quick_cmd_timeout: Duration,
}

impl ZenohTimeoutConfig {
    /// Derive Orchestra-side per-action query timeouts from concrete Dora CLI, stop grace, and prune bounds.
    pub fn from_dora_bounds(
        ctl: &DoraCliCtl,
        stop_grace: Duration,
        prune_timeout: Duration,
    ) -> Self {
        Self {
            wake_cmd_timeout: derive_wake_cmd_timeout(
                ctl.up_timeout(),
                ctl.list_timeout(),
                stop_grace,
                ctl.stop_extra_timeout(),
                prune_timeout,
                ctl.start_timeout(),
            ),
            standby_cmd_timeout: derive_standby_cmd_timeout(
                stop_grace,
                ctl.stop_extra_timeout(),
                ctl.list_timeout(),
                ctl.clean_timeout(),
            ),
            start_cycle_cmd_timeout: derive_start_cycle_cmd_timeout(
                prune_timeout,
                ctl.start_timeout(),
                ctl.list_timeout(),
            ),
            light_sleep_cmd_timeout: derive_light_sleep_cmd_timeout(
                ctl.param_retry_total(),
                ctl.param_set_timeout(),
                ctl.list_timeout(),
            ),
            quick_cmd_timeout: ctl.list_timeout(),
        }
    }
}

impl Default for ZenohTimeoutConfig {
    fn default() -> Self {
        Self {
            wake_cmd_timeout: DEFAULT_WAKE_CMD_TIMEOUT,
            standby_cmd_timeout: DEFAULT_STANDBY_CMD_TIMEOUT,
            start_cycle_cmd_timeout: DEFAULT_START_CYCLE_CMD_TIMEOUT,
            light_sleep_cmd_timeout: DEFAULT_LIGHT_SLEEP_CMD_TIMEOUT,
            quick_cmd_timeout: DEFAULT_QUICK_CMD_TIMEOUT,
        }
    }
}

/// [`RoverCommandSink`] forwarding [`PowerCommandRequest`] over Zenoh `power/{entity}/cmd`.
#[derive(Clone)]
pub struct ZenohRoverSink {
    session: Arc<zenoh::Session>,
    timeouts: ZenohTimeoutConfig,
}

impl ZenohRoverSink {
    pub fn new(session: Arc<zenoh::Session>) -> Self {
        Self {
            session,
            timeouts: ZenohTimeoutConfig::default(),
        }
    }

    pub fn with_timeouts(mut self, timeouts: ZenohTimeoutConfig) -> Self {
        self.timeouts = timeouts;
        self
    }

    pub fn timeout_for(&self, action: &PowerAction) -> Duration {
        match action {
            PowerAction::Wake => self.timeouts.wake_cmd_timeout,
            PowerAction::SetStandby { .. } | PowerAction::StopToStandby => {
                self.timeouts.standby_cmd_timeout
            }
            PowerAction::StartCycleClip { .. } => self.timeouts.start_cycle_cmd_timeout,
            PowerAction::SetLightSleep => self.timeouts.light_sleep_cmd_timeout,
            PowerAction::SetCycleInterval { .. } | PowerAction::GetState => {
                self.timeouts.quick_cmd_timeout
            }
        }
    }
}

#[async_trait]
impl RoverCommandSink for ZenohRoverSink {
    async fn send_command(&self, req: &PowerCommandRequest) -> eyre::Result<PowerCommandReply> {
        validate_power_entity_id(&req.entity_id)
            .map_err(|e| eyre!("invalid entity_id for zenoh query: {e}"))?;
        let key = power_cmd_key(&req.entity_id);
        let timeout = self.timeout_for(&req.action);
        let payload = serde_json::to_vec(req).wrap_err("serialize PowerCommandRequest")?;
        let started = Instant::now();

        let replies = self
            .session
            .get(&key)
            .payload(payload)
            .timeout(timeout)
            .await
            .map_err(|err| {
                eyre::Report::new(RoverTransportError::Unreachable(format!(
                    "zenoh get {key} failed: {err}"
                )))
            })?;

        let reply = match tokio::time::timeout(timeout, replies.recv_async()).await {
            Ok(Ok(reply)) => reply,
            Ok(Err(_)) => {
                if started.elapsed() >= timeout.saturating_sub(Duration::from_millis(50)) {
                    return Err(eyre::Report::new(RoverTransportError::Timeout(format!(
                        "zenoh query {key} timed out after {timeout:?}"
                    ))));
                }
                return Err(eyre::Report::new(RoverTransportError::Unreachable(
                    format!("no responder for {key}"),
                )));
            }
            Err(_) => {
                return Err(eyre::Report::new(RoverTransportError::Timeout(format!(
                    "zenoh query {key} timed out after {timeout:?}"
                ))));
            }
        };

        let sample = reply.into_result().map_err(|err| {
            eyre::Report::new(RoverTransportError::Unreachable(format!(
                "zenoh query {key} error reply: {err}"
            )))
        })?;
        let bytes = sample.payload().to_bytes();
        let cmd_reply: PowerCommandReply = serde_json::from_slice(bytes.as_ref())
            .wrap_err("decode PowerCommandReply from zenoh")?;
        cmd_reply
            .validate()
            .map_err(|e| eyre!("invalid PowerCommandReply from {key}: {e}"))?;
        if cmd_reply.request_id != req.request_id {
            return Err(eyre!(
                "mismatched reply request_id from {key}: expected {}, got {}",
                req.request_id,
                cmd_reply.request_id
            ));
        }
        Ok(cmd_reply)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programmatic_config_disables_multicast_and_sets_role_endpoints() {
        let orch_cfg = build_zenoh_config(&ZenohLinkConfig {
            listen: Some("tcp/127.0.0.1:7449".into()),
            connect: None,
            config_file: None,
        })
        .expect("orchestra zenoh config");
        let orch_json: serde_json::Value =
            serde_json::from_str(&orch_cfg.to_string()).expect("json5/json config");
        assert_eq!(orch_json["mode"], "peer");
        assert_eq!(orch_json["scouting"]["multicast"]["enabled"], false);
        assert_eq!(
            orch_json["listen"]["endpoints"],
            serde_json::json!(["tcp/127.0.0.1:7449"])
        );
        assert_eq!(orch_json["connect"]["endpoints"], serde_json::json!([]));

        let rover_cfg = build_zenoh_config(&ZenohLinkConfig {
            listen: None,
            connect: Some("tcp/127.0.0.1:7449".into()),
            config_file: None,
        })
        .expect("rover zenoh config");
        let rover_json: serde_json::Value =
            serde_json::from_str(&rover_cfg.to_string()).expect("json5/json config");
        assert_eq!(rover_json["mode"], "peer");
        assert_eq!(rover_json["scouting"]["multicast"]["enabled"], false);
        assert_eq!(rover_json["listen"]["endpoints"], serde_json::json!([]));
        assert_eq!(
            rover_json["connect"]["endpoints"],
            serde_json::json!(["tcp/127.0.0.1:7449"])
        );
    }

    #[test]
    fn config_file_override_loads_from_disk() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("custom.json5");
        std::fs::write(
            &path,
            r#"{ mode: "peer", scouting: { multicast: { enabled: false } }, listen: { endpoints: [] } }"#,
        )
        .unwrap();

        let cfg = build_zenoh_config(&ZenohLinkConfig {
            listen: Some("tcp/0.0.0.0:7449".into()),
            connect: None,
            config_file: Some(path),
        })
        .expect("load POWER_ZENOH_CONFIG file");
        let json: serde_json::Value = serde_json::from_str(&cfg.to_string()).unwrap();
        assert_eq!(json["mode"], "peer");
        assert_eq!(json["listen"]["endpoints"], serde_json::json!([]));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn default_timeouts_exceed_worst_case_rover_work_for_every_action() {
        tokio::time::timeout(Duration::from_secs(5), async {
        let cfg = ZenohLinkConfig {
            listen: None,
            connect: None,
            config_file: None,
        };
        let session = open_zenoh_session(&cfg).await.expect("open zenoh session");
        let sink = ZenohRoverSink::new(session.clone());

        let worst_stop = DEFAULT_STOP_GRACE_DURATION
            .saturating_add(DEFAULT_STOP_EXTRA_TIMEOUT)
            .saturating_add(DEFAULT_LIST_TIMEOUT);
        let worst_wake = DEFAULT_UP_TIMEOUT
            .saturating_add(DEFAULT_LIST_TIMEOUT)
            .saturating_add(worst_stop)
            .saturating_add(DEFAULT_PRUNE_TIMEOUT)
            .saturating_add(DEFAULT_START_TIMEOUT);
        let worst_standby = worst_stop.saturating_add(DEFAULT_CLEAN_TIMEOUT);
        let worst_start_cycle = DEFAULT_PRUNE_TIMEOUT.saturating_add(DEFAULT_START_TIMEOUT);
        let worst_light_sleep = DEFAULT_PARAM_RETRY_TOTAL.saturating_add(DEFAULT_PARAM_SET_TIMEOUT);

        let cases = [
            (
                PowerAction::Wake,
                worst_wake,
                Duration::from_secs(135),
            ),
            (
                PowerAction::SetStandby {
                    cycle_interval_s: None,
                },
                worst_standby,
                Duration::from_secs(75),
            ),
            (
                PowerAction::StartCycleClip {
                    cycle_id: "cyc-1".to_string(),
                    clip_seconds: 10,
                },
                worst_start_cycle,
                Duration::from_secs(55),
            ),
            (
                PowerAction::StopToStandby,
                worst_standby,
                Duration::from_secs(75),
            ),
            (
                PowerAction::SetLightSleep,
                worst_light_sleep,
                Duration::from_secs(25),
            ),
            (
                PowerAction::SetCycleInterval {
                    cycle_interval_s: 300,
                },
                Duration::ZERO,
                Duration::from_secs(10),
            ),
            (
                PowerAction::GetState,
                Duration::ZERO,
                Duration::from_secs(10),
            ),
        ];

        for (action, worst_case, expected_timeout) in cases {
            let timeout = sink.timeout_for(&action);
            assert_eq!(
                timeout, expected_timeout,
                "unexpected split timeout for {action:?}"
            );
            assert!(
                timeout > worst_case,
                "zenoh timeout {timeout:?} for {action:?} must exceed worst-case rover work {worst_case:?}"
            );
        }

        let custom_ctl = DoraCliCtl::new("dora", None).with_param_retry(
            Duration::from_millis(100),
            Duration::from_secs(12),
        );
        let derived = ZenohTimeoutConfig::from_dora_bounds(
            &custom_ctl,
            Duration::from_secs(25),
            Duration::from_secs(20),
        );
        assert_eq!(derived.quick_cmd_timeout, DEFAULT_LIST_TIMEOUT);
        assert!(derived.light_sleep_cmd_timeout > Duration::from_secs(12) + DEFAULT_PARAM_SET_TIMEOUT);
        assert!(derived.start_cycle_cmd_timeout > Duration::from_secs(20) + DEFAULT_START_TIMEOUT);
        assert!(
            derived.standby_cmd_timeout
                > Duration::from_secs(25)
                    + DEFAULT_STOP_EXTRA_TIMEOUT
                    + DEFAULT_LIST_TIMEOUT
                    + DEFAULT_CLEAN_TIMEOUT
        );
        assert!(
            derived.wake_cmd_timeout
                > DEFAULT_UP_TIMEOUT
                    + DEFAULT_LIST_TIMEOUT
                    + Duration::from_secs(25)
                    + DEFAULT_STOP_EXTRA_TIMEOUT
                    + DEFAULT_LIST_TIMEOUT
                    + Duration::from_secs(20)
                    + DEFAULT_START_TIMEOUT
        );

        let _ = session.close().await;
        })
        .await
        .expect("timeout bounds test timed out");
    }

    #[test]
    fn loopback_endpoint_detection_distinguishes_loopback_and_exposed_listeners() {
        for loopback in [
            "tcp/127.0.0.1:7449",
            "tcp/127.0.0.2:7449",
            "tcp/localhost:7449",
            "tcp/[::1]:7449",
            "tls/127.0.0.1:7449?prio=1",
        ] {
            assert!(
                is_loopback_zenoh_endpoint(loopback),
                "expected loopback for {loopback}"
            );
        }
        for non_loopback in [
            "tcp/0.0.0.0:7449",
            "tcp/[::]:7449",
            "tcp/192.168.1.50:7449",
            "tls/10.0.0.5:7449",
            "tcp/orchestra.lan:7449",
            "",
        ] {
            assert!(
                !is_loopback_zenoh_endpoint(non_loopback),
                "expected non-loopback for {non_loopback}"
            );
        }
    }
}
