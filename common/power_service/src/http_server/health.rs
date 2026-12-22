use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use axum::Json;
use robo_rover_lib::types::{PowerMode, PowerRole, PowerStateSnapshot};
use serde::{Deserialize, Serialize};
use tokio::sync::{watch, Mutex, RwLock};
use tracing::warn;

use crate::dora_ctl::DoraCtl;
use crate::state_machine::PowerActorHandle;

pub const DEFAULT_HEALTH_CACHE_TTL: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthResponse {
    pub ok: bool,
    pub role: PowerRole,
    pub entity_id: String,
    pub mode: PowerMode,
    pub dataflow_running: bool,
    pub detail: Option<String>,
}

#[derive(Debug, Clone)]
struct CachedProbe {
    fetched_at: Instant,
    modes: Vec<(String, PowerMode)>,
    result: Result<bool, String>,
}

/// 5 s cached `dora.list()` probe checking PascalCase `"Running"` without storming Dora CLI.
pub struct HealthProbeCache {
    dora: Arc<dyn DoraCtl>,
    dataflow_name: String,
    ttl: Duration,
    cached: RwLock<Option<CachedProbe>>,
    refresh_lock: Mutex<()>,
}

impl HealthProbeCache {
    pub fn new(dora: Arc<dyn DoraCtl>, dataflow_name: impl Into<String>, ttl: Duration) -> Self {
        Self {
            dora,
            dataflow_name: dataflow_name.into(),
            ttl,
            cached: RwLock::new(None),
            refresh_lock: Mutex::new(()),
        }
    }

    /// Run a fresh `dora.list()` probe immediately and store the cached result.
    pub async fn refresh_now(&self, snapshots: &[PowerStateSnapshot]) {
        let _guard = self.refresh_lock.lock().await;
        let _ = self.fetch_and_store(snapshots).await;
    }

    async fn read_or_refresh(&self, snapshots: &[PowerStateSnapshot]) -> Result<bool, String> {
        let current_modes = extract_modes(snapshots);
        {
            let guard = self.cached.read().await;
            if let Some(probe) = guard.as_ref() {
                if probe.fetched_at.elapsed() < self.ttl && probe.modes == current_modes {
                    return probe.result.clone();
                }
            }
        }

        let _guard = self.refresh_lock.lock().await;
        {
            let guard = self.cached.read().await;
            if let Some(probe) = guard.as_ref() {
                if probe.fetched_at.elapsed() < self.ttl && probe.modes == current_modes {
                    return probe.result.clone();
                }
            }
        }
        self.fetch_and_store(snapshots).await
    }

    async fn fetch_and_store(&self, snapshots: &[PowerStateSnapshot]) -> Result<bool, String> {
        let result = match self.dora.list().await {
            Ok(entries) => Ok(entries
                .iter()
                .any(|e| e.name == self.dataflow_name && e.is_running())),
            Err(err) => Err(err.to_string()),
        };
        let probe = CachedProbe {
            fetched_at: Instant::now(),
            modes: extract_modes(snapshots),
            result: result.clone(),
        };
        *self.cached.write().await = Some(probe);
        result
    }
}

fn extract_modes(snapshots: &[PowerStateSnapshot]) -> Vec<(String, PowerMode)> {
    snapshots
        .iter()
        .map(|s| (s.entity_id.clone(), s.mode))
        .collect()
}

/// Periodically refresh `HealthProbeCache` every `ttl` until shutdown.
pub async fn run_health_probe_loop(
    cache: Arc<HealthProbeCache>,
    actor: PowerActorHandle,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut ticker = tokio::time::interval(cache.ttl);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    // Initial probe already runs before HTTP server binds; skip immediate tick.
    ticker.tick().await;

    loop {
        tokio::select! {
            res = shutdown_rx.changed() => {
                if res.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            _ = ticker.tick() => {
                let snapshots = actor.latest_snapshots();
                cache.refresh_now(&snapshots).await;
                if let Some(probe) = cache.cached.read().await.as_ref() {
                    if let Err(err) = &probe.result {
                        warn!(error = %err, "background dora.list() health probe failed");
                    }
                }
            }
        }
    }
}

pub(super) async fn evaluate_health(
    role: PowerRole,
    entity_id: &str,
    dataflow_name: &str,
    actor: &PowerActorHandle,
    cache: &HealthProbeCache,
) -> (StatusCode, Json<HealthResponse>) {
    let snapshots = actor.latest_snapshots();
    let probe = cache.read_or_refresh(&snapshots).await;

    let primary = snapshots
        .first()
        .cloned()
        .unwrap_or_else(|| actor.latest_snapshot());
    let mode = primary.mode;

    let (ok, dataflow_running, detail) = match probe {
        Err(err) => (false, false, Some(format!("dora list failed: {err}"))),
        Ok(running) => match role {
            PowerRole::Rover => evaluate_rover_health(dataflow_name, &primary, running),
            PowerRole::Orchestra => evaluate_orchestra_health(dataflow_name, &snapshots, running),
        },
    };

    let status = if ok {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(HealthResponse {
            ok,
            role,
            entity_id: entity_id.to_string(),
            mode,
            dataflow_running,
            detail,
        }),
    )
}

fn evaluate_rover_health(
    dataflow_name: &str,
    snap: &PowerStateSnapshot,
    running: bool,
) -> (bool, bool, Option<String>) {
    match snap.mode {
        PowerMode::Active | PowerMode::LightSleep | PowerMode::CycleClip => {
            if running {
                (true, true, None)
            } else {
                (
                    false,
                    false,
                    Some(format!(
                        "dataflow {dataflow_name} expected Running in {:?} mode",
                        snap.mode
                    )),
                )
            }
        }
        PowerMode::Standby => {
            if !running {
                (true, false, None)
            } else {
                (
                    false,
                    true,
                    Some(format!(
                        "dataflow {dataflow_name} still Running while in standby"
                    )),
                )
            }
        }
        PowerMode::Waking => (true, running, Some("waking in progress".to_string())),
        PowerMode::Error | PowerMode::Unreachable => (
            false,
            running,
            snap.last_error
                .clone()
                .or_else(|| Some(format!("rover in {:?} mode", snap.mode))),
        ),
    }
}

fn evaluate_orchestra_health(
    dataflow_name: &str,
    snapshots: &[PowerStateSnapshot],
    running: bool,
) -> (bool, bool, Option<String>) {
    if !running {
        return (
            false,
            false,
            Some(format!("dataflow {dataflow_name} is not Running")),
        );
    }
    if let Some(err_snap) = snapshots.iter().find(|s| s.mode == PowerMode::Error) {
        return (
            false,
            true,
            err_snap
                .last_error
                .clone()
                .or_else(|| Some(format!("entity {} in error mode", err_snap.entity_id))),
        );
    }
    (true, true, None)
}
