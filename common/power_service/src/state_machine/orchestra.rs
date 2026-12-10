use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use robo_rover_lib::types::{PowerBootMode, PowerMode, PowerReason, PowerRole, PowerStateSnapshot};

use crate::config::PowerConfig;
use crate::dora_ctl::DoraCtl;
use crate::persistence::PowerStateStore;

use super::actor::{PowerFsm, SnapshotPublisher};
use super::drain::{
    CycleDrainWaiter, NoopCycleDrainWaiter, NotifyCycleDrainWaiter, DEFAULT_CYCLE_DRAIN_TIMEOUT,
};
use super::helpers::{default_snapshot, restore_snapshot, EntityUpdate};
use super::types::{
    Clock, PowerEvent, RoverCommandSink, TransitionOutcome, POWER_MODE_STANDBY_JSON,
};

/// Newest Rover report already reflected in Orchestra state.
/// `updated_at_ms` is only comparable between reports sharing a `boot_id`.
#[derive(Debug, Clone)]
pub(super) struct RoverWatermark {
    pub(super) boot_id: Option<String>,
    pub(super) updated_at_ms: u64,
}

/// Multi-rover Orchestra FSM coordinating rover power commands, STT unload, and F5/OQ2.
pub struct OrchestraPowerCoordinator {
    pub(super) dataflow_name: String,
    pub(super) managed_rovers: Vec<String>,
    pub(super) rovers: BTreeMap<String, PowerStateSnapshot>,
    pub(super) rover_watermarks: BTreeMap<String, RoverWatermark>,
    pub(super) retired_boot_ids: BTreeMap<String, VecDeque<String>>,
    pub(super) dora: Arc<dyn DoraCtl>,
    pub(super) rover_sink: Arc<dyn RoverCommandSink>,
    pub(super) store: PowerStateStore,
    pub(super) clock: Arc<dyn Clock>,
    pub(super) drain_waiter: Arc<dyn CycleDrainWaiter>,
    pub(super) drain_handle: Option<Arc<NotifyCycleDrainWaiter>>,
    pub(super) cycle_drain_timeout: Duration,
}

impl OrchestraPowerCoordinator {
    pub fn new(
        dataflow_name: impl Into<String>,
        managed_rovers: Vec<String>,
        dora: Arc<dyn DoraCtl>,
        rover_sink: Arc<dyn RoverCommandSink>,
        store: PowerStateStore,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let persisted = store.load();
        let now_ms = clock.now_ms();
        let mut rovers = BTreeMap::new();
        for entity_id in &managed_rovers {
            let snap = restore_snapshot(&persisted, entity_id, PowerRole::Orchestra, now_ms);
            rovers.insert(entity_id.clone(), snap);
        }
        Self {
            dataflow_name: dataflow_name.into(),
            managed_rovers,
            rovers,
            rover_watermarks: BTreeMap::new(),
            retired_boot_ids: BTreeMap::new(),
            dora,
            rover_sink,
            store,
            clock,
            drain_waiter: Arc::new(NoopCycleDrainWaiter),
            drain_handle: None,
            cycle_drain_timeout: DEFAULT_CYCLE_DRAIN_TIMEOUT,
        }
    }

    pub fn from_config(
        config: &PowerConfig,
        dora: Arc<dyn DoraCtl>,
        rover_sink: Arc<dyn RoverCommandSink>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        Self::new(
            config.dataflow_name.clone(),
            config.managed_rovers.clone(),
            dora,
            rover_sink,
            PowerStateStore::new(&config.state_file),
            clock,
        )
    }

    /// Inject a custom [`CycleDrainWaiter`] for mid-cycle `Wake` / `StopToStandby` drain (F1).
    pub fn with_cycle_drain_waiter(mut self, waiter: Arc<dyn CycleDrainWaiter>) -> Self {
        self.drain_waiter = waiter;
        self.drain_handle = None;
        self
    }

    /// Wire an out-of-band [`NotifyCycleDrainWaiter`] shared with [`crate::state_machine::PowerActorHandle`].
    pub fn with_notify_cycle_drain(mut self, handle: Arc<NotifyCycleDrainWaiter>) -> Self {
        self.drain_waiter = handle.clone();
        self.drain_handle = Some(handle);
        self
    }

    /// Override the bounded wait timeout for mid-cycle clip drain (default `18 s`).
    pub fn with_cycle_drain_timeout(mut self, timeout: Duration) -> Self {
        self.cycle_drain_timeout = timeout;
        self
    }

    /// Returns `true` when at least one rover is managed and every managed rover is `Standby`.
    pub fn all_rovers_in_standby(&self) -> bool {
        !self.managed_rovers.is_empty()
            && self.managed_rovers.iter().all(|id| {
                self.rovers
                    .get(id)
                    .is_some_and(|s| s.mode == PowerMode::Standby)
            })
    }

    /// Startup `POWER_BOOT_MODE` for the `orchestra` dataflow (OQ2).
    pub fn startup_boot_mode(&self) -> PowerBootMode {
        if self.all_rovers_in_standby() {
            PowerBootMode::Standby
        } else {
            PowerBootMode::Awake
        }
    }

    /// Extra `--env` pairs for `dora start` on Orchestra startup (OQ2).
    pub fn startup_dora_env(&self) -> Vec<(&'static str, &'static str)> {
        if self.all_rovers_in_standby() {
            vec![("POWER_BOOT_MODE", PowerBootMode::Standby.as_env_str())]
        } else {
            Vec::new()
        }
    }

    /// Push `power_mode="standby"` to STT if `orchestra` was already running on startup.
    pub async fn reconcile_running_orchestra_stt(&self) -> eyre::Result<()> {
        if self.all_rovers_in_standby() {
            self.set_stt_power_mode(POWER_MODE_STANDBY_JSON).await?;
        }
        Ok(())
    }

    /// Transition all managed rovers to [`PowerMode::Error`] after a non-fatal startup fault.
    pub async fn mark_startup_error(&mut self, detail: String) {
        let ids = self.managed_rovers.clone();
        for entity_id in ids {
            self.commit_entity(
                &entity_id,
                EntityUpdate {
                    mode: PowerMode::Error,
                    reason: PowerReason::StartupRestore,
                    next_cycle_at_ms: None,
                    active_cycle_id: None,
                    last_error: Some(detail.clone()),
                },
                None,
            )
            .await;
        }
    }

    pub fn snapshot(&self, entity_id: &str) -> Option<&PowerStateSnapshot> {
        self.rovers.get(entity_id)
    }

    pub fn all_snapshots(&self) -> Vec<PowerStateSnapshot> {
        self.managed_rovers
            .iter()
            .filter_map(|id| self.rovers.get(id).cloned())
            .collect()
    }

    pub async fn handle_event_direct(&mut self, event: PowerEvent) -> TransitionOutcome {
        self.handle_event_with_tx(event, None).await
    }
}

#[async_trait]
impl PowerFsm for OrchestraPowerCoordinator {
    fn role(&self) -> PowerRole {
        PowerRole::Orchestra
    }

    fn snapshots(&self) -> Vec<PowerStateSnapshot> {
        self.all_snapshots()
    }

    fn primary_snapshot(&self) -> PowerStateSnapshot {
        self.managed_rovers
            .first()
            .and_then(|id| self.rovers.get(id).cloned())
            .unwrap_or_else(|| {
                default_snapshot("orchestra", PowerRole::Orchestra, self.clock.now_ms())
            })
    }

    fn cycle_drain_handle(&self) -> Option<Arc<NotifyCycleDrainWaiter>> {
        self.drain_handle.clone()
    }

    async fn handle_event(
        &mut self,
        event: PowerEvent,
        publisher: &SnapshotPublisher,
    ) -> TransitionOutcome {
        self.handle_event_with_tx(event, Some(publisher)).await
    }
}
