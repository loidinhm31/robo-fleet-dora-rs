use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eyre::{bail, eyre};
use robo_rover_lib::types::{PowerBootMode, PowerMode, PowerRole};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tracing::{info, warn};

use crate::config::PowerConfig;
use crate::dora_ctl::DoraCtl;
use crate::http_server::{
    run_health_probe_loop, spawn_http_server, HealthProbeCache, HttpServerHandle,
    DEFAULT_HEALTH_CACHE_TTL,
};
use crate::pruner::{prune_best_effort, OutPruner};
use crate::state_machine::{
    set_heavy_nodes_power_with, Clock, PowerActor, PowerActorHandle, RoverPowerController,
    DEFAULT_ACTOR_MAILBOX_CAPACITY, DEFAULT_STOP_GRACE_DURATION, POWER_MODE_LIGHT_JSON,
};
use crate::zenoh_link::{
    open_zenoh_session, shutdown_service_runtime, spawn_rover_cmd_queryable,
    spawn_rover_heartbeat_listener, spawn_rover_state_publisher, ZenohLinkConfig,
    DEFAULT_HEARTBEAT_INTERVAL,
};

/// Runtime options for [`RoverService`].
#[derive(Debug, Clone)]
pub struct RoverRunnerOptions {
    pub stop_on_exit: bool,
    pub zenoh_config_path: Option<PathBuf>,
    pub state_heartbeat_interval: Duration,
    pub health_cache_ttl: Duration,
}

impl Default for RoverRunnerOptions {
    fn default() -> Self {
        Self {
            stop_on_exit: false,
            zenoh_config_path: None,
            state_heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
            health_cache_ttl: DEFAULT_HEALTH_CACHE_TTL,
        }
    }
}

struct ContactTracker {
    started_at: Instant,
    last_contact_ms: AtomicU64,
}

impl ContactTracker {
    fn new() -> Self {
        Self {
            started_at: Instant::now(),
            last_contact_ms: AtomicU64::new(0),
        }
    }

    fn touch(&self) {
        let now_ms = u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.last_contact_ms.store(now_ms, Ordering::SeqCst);
    }

    fn elapsed(&self) -> Duration {
        let now_ms = u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let last_ms = self.last_contact_ms.load(Ordering::SeqCst);
        Duration::from_millis(now_ms.saturating_sub(last_ms))
    }
}

/// Running Rover `power_service` instance managing Zenoh, `/health`, and partition watchdog.
pub struct RoverService {
    http_addr: SocketAddr,
    actor: PowerActorHandle,
    shutdown_tx: watch::Sender<bool>,
    actor_join: JoinHandle<()>,
    http_server: HttpServerHandle,
    tasks: Vec<JoinHandle<()>>,
    session: Arc<zenoh::Session>,
    dora: Arc<dyn DoraCtl>,
    dataflow_name: String,
    stop_on_exit: bool,
}

impl RoverService {
    /// Start Rover `power_service`: reconcile persisted state, Zenoh, `/health`, watchdog.
    pub async fn start(
        config: PowerConfig,
        dora: Arc<dyn DoraCtl>,
        pruner: Arc<dyn OutPruner>,
        clock: Arc<dyn Clock>,
        options: RoverRunnerOptions,
    ) -> eyre::Result<Self> {
        if config.role != PowerRole::Rover {
            bail!("RoverService requires POWER_ROLE=rover");
        }
        if config.manage_daemon {
            dora.up().await?;
        }

        let mut controller =
            RoverPowerController::from_config(&config, dora.clone(), pruner.clone(), clock);
        if let Some(startup_err) =
            reconcile_startup_dataflow(&config, &*dora, &*pruner, controller.snapshot().mode)
                .await?
        {
            warn!(
                entity_id = %config.entity_id,
                error = %startup_err,
                "startup param_set failed; entering Error mode while continuing service"
            );
            controller.mark_startup_error(startup_err).await;
        }

        let (actor, actor_join) =
            PowerActor::spawn_with_capacity(controller, DEFAULT_ACTOR_MAILBOX_CAPACITY);

        let health_cache = Arc::new(HealthProbeCache::new(
            dora.clone(),
            config.dataflow_name.clone(),
            options.health_cache_ttl,
        ));
        health_cache.refresh_now(&actor.latest_snapshots()).await;

        let zenoh_cfg =
            ZenohLinkConfig::from_power_config(&config, options.zenoh_config_path.clone());
        let session = open_zenoh_session(&zenoh_cfg).await?;

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let http_server = spawn_http_server(
            PowerRole::Rover,
            config.entity_id.clone(),
            config.dataflow_name.clone(),
            config.http_port,
            actor.clone(),
            health_cache.clone(),
            shutdown_rx.clone(),
        )
        .await?;
        let http_addr = http_server.local_addr;

        let contact = Arc::new(ContactTracker::new());
        let on_contact_cmd: Arc<dyn Fn() + Send + Sync> = {
            let contact = contact.clone();
            Arc::new(move || contact.touch())
        };
        let on_contact_hb = on_contact_cmd.clone();

        let probe_task = tokio::spawn(run_health_probe_loop(
            health_cache,
            actor.clone(),
            shutdown_rx.clone(),
        ));

        let cmd_task = spawn_rover_cmd_queryable(
            session.clone(),
            config.entity_id.clone(),
            actor.clone(),
            on_contact_cmd,
            shutdown_rx.clone(),
        )
        .await?;
        let hb_task =
            spawn_rover_heartbeat_listener(session.clone(), on_contact_hb, shutdown_rx.clone())
                .await?;
        let pub_task = spawn_rover_state_publisher(
            session.clone(),
            config.entity_id.clone(),
            actor.clone(),
            options.state_heartbeat_interval,
            shutdown_rx.clone(),
        )
        .await?;

        let watchdog_task = tokio::spawn(run_partition_watchdog(
            config.entity_id.clone(),
            actor.clone(),
            contact,
            Duration::from_secs(config.partition_wake_secs),
            shutdown_rx,
        ));

        info!(
            entity_id = %config.entity_id,
            http_addr = %http_addr,
            partition_wake_secs = config.partition_wake_secs,
            "rover power_service started"
        );

        Ok(Self {
            http_addr,
            actor,
            shutdown_tx,
            actor_join,
            http_server,
            tasks: vec![probe_task, cmd_task, hb_task, pub_task, watchdog_task],
            session,
            dora,
            dataflow_name: config.dataflow_name,
            stop_on_exit: options.stop_on_exit,
        })
    }

    pub fn http_addr(&self) -> SocketAddr {
        self.http_addr
    }

    pub fn actor(&self) -> &PowerActorHandle {
        &self.actor
    }

    /// Gracefully stop HTTP/Zenoh/watchdog, close Zenoh, and optionally stop Running dataflow.
    pub async fn shutdown(self) -> eyre::Result<()> {
        shutdown_service_runtime(
            "rover",
            self.shutdown_tx,
            self.http_server,
            self.tasks,
            self.session,
            self.actor,
            self.actor_join,
        )
        .await;
        if self.stop_on_exit {
            let entries = self.dora.list().await?;
            if entries
                .iter()
                .any(|e| e.name == self.dataflow_name && e.is_running())
            {
                if let Err(err) = self
                    .dora
                    .stop(&self.dataflow_name, DEFAULT_STOP_GRACE_DURATION)
                    .await
                {
                    return Err(eyre!("POWER_STOP_ON_EXIT dora stop failed: {err}"));
                }
            }
        }
        Ok(())
    }
}

async fn reconcile_startup_dataflow(
    config: &PowerConfig,
    dora: &dyn DoraCtl,
    pruner: &dyn OutPruner,
    mode: PowerMode,
) -> eyre::Result<Option<String>> {
    let entries = dora.list().await?;
    let is_running = entries
        .iter()
        .any(|e| e.name == config.dataflow_name && e.is_running());

    match mode {
        PowerMode::Standby => {
            if is_running {
                info!(dataflow = %config.dataflow_name, "stopping stale running dataflow for persisted Standby");
                dora.stop(&config.dataflow_name, DEFAULT_STOP_GRACE_DURATION)
                    .await?;
                if let Err(err) = dora.clean().await {
                    warn!(dataflow = %config.dataflow_name, error = %err, "best-effort dora clean failed");
                }
            }
        }
        PowerMode::Active => {
            if !is_running {
                let _ = prune_best_effort(pruner).await;
                dora.start(
                    &config.dataflow_yaml,
                    &config.dataflow_name,
                    &[("POWER_BOOT_MODE", PowerBootMode::Awake.as_env_str())],
                )
                .await?;
            }
        }
        PowerMode::LightSleep => {
            if !is_running {
                let _ = prune_best_effort(pruner).await;
                dora.start(
                    &config.dataflow_yaml,
                    &config.dataflow_name,
                    &[("POWER_BOOT_MODE", PowerBootMode::Awake.as_env_str())],
                )
                .await?;
            }
            if let Err(err) =
                set_heavy_nodes_power_with(dora, &config.dataflow_name, POWER_MODE_LIGHT_JSON).await
            {
                return Ok(Some(err.to_string()));
            }
        }
        PowerMode::Error | PowerMode::Unreachable | PowerMode::CycleClip | PowerMode::Waking => {
            warn!(mode = ?mode, "starting rover in non-nominal persisted mode");
        }
    }
    Ok(None)
}

async fn run_partition_watchdog(
    entity_id: String,
    actor: PowerActorHandle,
    contact: Arc<ContactTracker>,
    partition_wake_dur: Duration,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let tick_interval = (partition_wake_dur / 4)
        .min(Duration::from_secs(1))
        .max(Duration::from_millis(50));
    let mut ticker = tokio::time::interval(tick_interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            res = shutdown_rx.changed() => {
                if res.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            _ = ticker.tick() => {
                let mode = actor.latest_snapshot().mode;
                if matches!(mode, PowerMode::Standby | PowerMode::LightSleep)
                    && contact.elapsed() >= partition_wake_dur
                {
                    warn!(
                        entity_id = %entity_id,
                        elapsed_s = contact.elapsed().as_secs_f64(),
                        "orchestra partition timeout reached; triggering PartitionAutoWake"
                    );
                    if let Err(err) = actor.partition_auto_wake(&entity_id).await {
                        warn!(entity_id = %entity_id, error = %err, "partition_auto_wake failed");
                    }
                    contact.touch();
                }
            }
        }
    }
}
