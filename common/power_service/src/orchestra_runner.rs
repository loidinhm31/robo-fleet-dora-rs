use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use eyre::{bail, eyre};
use robo_rover_lib::types::PowerRole;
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
    Clock, NotifyCycleDrainWaiter, OrchestraPowerCoordinator, PowerActor, PowerActorHandle,
    CYCLE_CLIP_GUARD_SECS, DEFAULT_ACTOR_MAILBOX_CAPACITY, DEFAULT_CYCLE_DRAIN_TIMEOUT,
    DEFAULT_STOP_GRACE_DURATION,
};
use crate::zenoh_link::{
    open_zenoh_session, shutdown_service_runtime, spawn_orchestra_heartbeat_publisher,
    spawn_orchestra_state_subscriber, ZenohLinkConfig, ZenohRoverSink, ZenohTimeoutConfig,
    DEFAULT_HEARTBEAT_INTERVAL,
};

mod cycle_scheduler;

const DEFAULT_OVERDUE_CYCLE_GRACE: Duration = Duration::from_secs(5);
const DEFAULT_CYCLE_GUARD_RETRY_BACKOFF: Duration = Duration::from_secs(5);

/// Runtime options for [`OrchestraService`].
#[derive(Debug, Clone)]
pub struct OrchestraRunnerOptions {
    pub stop_on_exit: bool,
    pub zenoh_config_path: Option<PathBuf>,
    pub zenoh_timeouts: ZenohTimeoutConfig,
    pub heartbeat_interval: Duration,
    pub health_cache_ttl: Duration,
    pub cycle_drain_timeout: Duration,
    pub cycle_guard_timeout: Duration,
    pub cycle_guard_retry_backoff: Duration,
    pub overdue_cycle_grace: Duration,
}

impl Default for OrchestraRunnerOptions {
    fn default() -> Self {
        Self {
            stop_on_exit: false,
            zenoh_config_path: None,
            zenoh_timeouts: ZenohTimeoutConfig::default(),
            heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
            health_cache_ttl: DEFAULT_HEALTH_CACHE_TTL,
            cycle_drain_timeout: DEFAULT_CYCLE_DRAIN_TIMEOUT,
            cycle_guard_timeout: Duration::from_secs(CYCLE_CLIP_GUARD_SECS),
            cycle_guard_retry_backoff: DEFAULT_CYCLE_GUARD_RETRY_BACKOFF,
            overdue_cycle_grace: DEFAULT_OVERDUE_CYCLE_GRACE,
        }
    }
}

/// Running Orchestra `power_service` instance managing Zenoh, HTTP/SSE, and cycle timers.
pub struct OrchestraService {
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

impl OrchestraService {
    /// Start Orchestra `power_service`: optional `dora up`, OQ2 boot restore, actor, Zenoh, HTTP/SSE.
    pub async fn start(
        config: PowerConfig,
        dora: Arc<dyn DoraCtl>,
        pruner: Arc<dyn OutPruner>,
        clock: Arc<dyn Clock>,
        options: OrchestraRunnerOptions,
    ) -> eyre::Result<Self> {
        if config.role != PowerRole::Orchestra {
            bail!("OrchestraService requires POWER_ROLE=orchestra");
        }

        if config.manage_daemon {
            dora.up().await?;
        }

        let zenoh_cfg =
            ZenohLinkConfig::from_power_config(&config, options.zenoh_config_path.clone());
        let session = open_zenoh_session(&zenoh_cfg).await?;
        let rover_sink =
            Arc::new(ZenohRoverSink::new(session.clone()).with_timeouts(options.zenoh_timeouts));

        // Mandatory W1 wiring: attach shared NotifyCycleDrainWaiter before PowerActor::spawn.
        let drain_handle = Arc::new(NotifyCycleDrainWaiter::new());
        let mut coordinator = OrchestraPowerCoordinator::from_config(
            &config,
            dora.clone(),
            rover_sink,
            clock.clone(),
        )
        .with_notify_cycle_drain(drain_handle)
        .with_cycle_drain_timeout(options.cycle_drain_timeout);

        let entries = dora.list().await?;
        let is_running = entries
            .iter()
            .any(|e| e.name == config.dataflow_name && e.is_running());

        if !is_running {
            let _ = prune_best_effort(&*pruner).await;
            let boot_mode = coordinator.startup_boot_mode();
            dora.start(
                &config.dataflow_yaml,
                &config.dataflow_name,
                &[("POWER_BOOT_MODE", boot_mode.as_env_str())],
            )
            .await?;
        } else if let Err(err) = coordinator.reconcile_running_orchestra_stt().await {
            warn!(
                dataflow = %config.dataflow_name,
                error = %err,
                "startup STT param_set failed; entering Error mode while continuing service"
            );
            coordinator.mark_startup_error(err.to_string()).await;
        }

        let (actor, actor_join) =
            PowerActor::spawn_with_capacity(coordinator, DEFAULT_ACTOR_MAILBOX_CAPACITY);

        let health_cache = Arc::new(HealthProbeCache::new(
            dora.clone(),
            config.dataflow_name.clone(),
            options.health_cache_ttl,
        ));
        health_cache.refresh_now(&actor.latest_snapshots()).await;

        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let http_server = spawn_http_server(
            PowerRole::Orchestra,
            config.entity_id.clone(),
            config.dataflow_name.clone(),
            config.http_port,
            actor.clone(),
            health_cache.clone(),
            shutdown_rx.clone(),
        )
        .await?;
        let http_addr = http_server.local_addr;

        let probe_task = tokio::spawn(run_health_probe_loop(
            health_cache,
            actor.clone(),
            shutdown_rx.clone(),
        ));

        let state_sub_task =
            spawn_orchestra_state_subscriber(session.clone(), actor.clone(), shutdown_rx.clone())
                .await?;

        let hb_task = spawn_orchestra_heartbeat_publisher(
            session.clone(),
            config.entity_id.clone(),
            clock.clone(),
            options.heartbeat_interval,
            shutdown_rx.clone(),
        )
        .await?;

        let cycle_task = tokio::spawn(cycle_scheduler::run_cycle_scheduler(
            actor.clone(),
            clock,
            config.cycle_clip_seconds,
            options.cycle_guard_timeout,
            options.cycle_guard_retry_backoff,
            options.overdue_cycle_grace,
            shutdown_rx,
        ));

        info!(
            entity_id = %config.entity_id,
            http_addr = %http_addr,
            managed_rovers = ?config.managed_rovers,
            "orchestra power_service started"
        );

        Ok(Self {
            http_addr,
            actor,
            shutdown_tx,
            actor_join,
            http_server,
            tasks: vec![probe_task, state_sub_task, hb_task, cycle_task],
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

    /// Gracefully stop HTTP/Zenoh/timers, close Zenoh, and optionally stop `orchestra` dataflow.
    pub async fn shutdown(self) -> eyre::Result<()> {
        shutdown_service_runtime(
            "orchestra",
            self.shutdown_tx,
            self.http_server,
            self.tasks,
            self.session,
            self.actor,
            self.actor_join,
        )
        .await;
        if self.stop_on_exit {
            if let Err(err) = self
                .dora
                .stop(&self.dataflow_name, DEFAULT_STOP_GRACE_DURATION)
                .await
            {
                return Err(eyre!("POWER_STOP_ON_EXIT dora stop failed: {err}"));
            }
        }
        Ok(())
    }
}
