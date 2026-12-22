use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use robo_rover_lib::types::{PowerBootMode, PowerMode, PowerReason, PowerRole, PowerStateSnapshot};
use tokio::sync::Mutex as AsyncMutex;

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
/// `updated_at_ms` is only comparable between reports sharing a `boot_id`;
/// `last_seen_orchestra_ms` tracks Orchestra wall-clock freshness for active-boot staleness.
#[derive(Debug, Clone)]
pub(super) struct RoverWatermark {
    pub(super) boot_id: Option<String>,
    pub(super) updated_at_ms: u64,
    pub(super) last_seen_orchestra_ms: u64,
}

pub(super) struct OrchestraState {
    pub(super) rovers: BTreeMap<String, PowerStateSnapshot>,
    pub(super) rover_watermarks: BTreeMap<String, RoverWatermark>,
    pub(super) retired_boot_ids: BTreeMap<String, VecDeque<String>>,
}

/// Shared multi-rover Orchestra state and cross-rover synchronization primitives.
///
/// `state` is a fast synchronous mutex (never held across `.await`), while `persist_mu`
/// and `stt_mu` serialize disk writes and Orchestra STT `dora param set` updates without
/// ever being held across per-rover Zenoh commands or mid-cycle drain waits.
pub(super) struct OrchestraShared {
    pub(super) dataflow_name: String,
    pub(super) managed_rovers: Vec<String>,
    pub(super) state: Mutex<OrchestraState>,
    pub(super) persist_mu: AsyncMutex<()>,
    pub(super) stt_mu: AsyncMutex<()>,
    pub(super) dora: Arc<dyn DoraCtl>,
    pub(super) rover_sink: Arc<dyn RoverCommandSink>,
    pub(super) store: PowerStateStore,
    pub(super) clock: Arc<dyn Clock>,
    pub(super) drain_waiter: Arc<dyn CycleDrainWaiter>,
    pub(super) drain_handle: Option<Arc<NotifyCycleDrainWaiter>>,
    pub(super) cycle_drain_timeout: Duration,
}

/// Per-rover actor lane sharing [`OrchestraShared`] so slow/hung commands for one rover
/// never block commands, heartbeats, or reconciliation for other managed rovers.
struct OrchestraRoverLane {
    shared: Arc<OrchestraShared>,
}

/// Multi-rover Orchestra FSM coordinating rover power commands, STT unload, and F5/OQ2.
pub struct OrchestraPowerCoordinator {
    pub(super) shared: Arc<OrchestraShared>,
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
            shared: Arc::new(OrchestraShared {
                dataflow_name: dataflow_name.into(),
                managed_rovers,
                state: Mutex::new(OrchestraState {
                    rovers,
                    rover_watermarks: BTreeMap::new(),
                    retired_boot_ids: BTreeMap::new(),
                }),
                persist_mu: AsyncMutex::new(()),
                stt_mu: AsyncMutex::new(()),
                dora,
                rover_sink,
                store,
                clock,
                drain_waiter: Arc::new(NoopCycleDrainWaiter),
                drain_handle: None,
                cycle_drain_timeout: DEFAULT_CYCLE_DRAIN_TIMEOUT,
            }),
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
        let shared = Arc::get_mut(&mut self.shared)
            .expect("builder called before spawning OrchestraPowerCoordinator");
        shared.drain_waiter = waiter;
        shared.drain_handle = None;
        self
    }

    /// Wire an out-of-band [`NotifyCycleDrainWaiter`] shared with [`crate::state_machine::PowerActorHandle`].
    pub fn with_notify_cycle_drain(mut self, handle: Arc<NotifyCycleDrainWaiter>) -> Self {
        let shared = Arc::get_mut(&mut self.shared)
            .expect("builder called before spawning OrchestraPowerCoordinator");
        shared.drain_waiter = handle.clone();
        shared.drain_handle = Some(handle);
        self
    }

    /// Override the bounded wait timeout for mid-cycle clip drain (default `18 s`).
    pub fn with_cycle_drain_timeout(mut self, timeout: Duration) -> Self {
        let shared = Arc::get_mut(&mut self.shared)
            .expect("builder called before spawning OrchestraPowerCoordinator");
        shared.cycle_drain_timeout = timeout;
        self
    }

    /// Returns `true` when at least one rover is managed and every managed rover is `Standby`.
    pub fn all_rovers_in_standby(&self) -> bool {
        self.shared.all_rovers_in_standby()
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
            self.shared
                .set_stt_power_mode(POWER_MODE_STANDBY_JSON)
                .await?;
        }
        Ok(())
    }

    /// Transition all managed rovers to [`PowerMode::Error`] after a non-fatal startup fault.
    pub async fn mark_startup_error(&mut self, detail: String) {
        let ids = self.shared.managed_rovers.clone();
        for entity_id in ids {
            self.shared
                .commit_entity(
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

    pub fn snapshot(&self, entity_id: &str) -> Option<PowerStateSnapshot> {
        self.shared.rover_snapshot(entity_id)
    }

    pub fn all_snapshots(&self) -> Vec<PowerStateSnapshot> {
        self.shared.all_snapshots()
    }

    pub async fn handle_event_direct(&mut self, event: PowerEvent) -> TransitionOutcome {
        self.shared.handle_event_with_tx(event, None).await
    }

    #[cfg(test)]
    pub(super) fn mutate_rover_for_test(
        &self,
        entity_id: &str,
        f: impl FnOnce(&mut PowerStateSnapshot),
    ) {
        let mut st = self.shared.state.lock().expect("orchestra state lock");
        if let Some(snap) = st.rovers.get_mut(entity_id) {
            f(snap);
        }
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
        self.shared.primary_snapshot()
    }

    fn cycle_drain_handle(&self) -> Option<Arc<NotifyCycleDrainWaiter>> {
        self.shared.drain_handle.clone()
    }

    fn clone_entity_lanes(&self) -> Option<Vec<(String, Box<dyn PowerFsm>)>> {
        let lanes = self
            .shared
            .managed_rovers
            .iter()
            .map(|id| {
                let lane: Box<dyn PowerFsm> = Box::new(OrchestraRoverLane {
                    shared: Arc::clone(&self.shared),
                });
                (id.clone(), lane)
            })
            .collect();
        Some(lanes)
    }

    async fn handle_event(
        &mut self,
        event: PowerEvent,
        publisher: &SnapshotPublisher,
    ) -> TransitionOutcome {
        self.shared
            .handle_event_with_tx(event, Some(publisher))
            .await
    }
}

#[async_trait]
impl PowerFsm for OrchestraRoverLane {
    fn role(&self) -> PowerRole {
        PowerRole::Orchestra
    }

    fn snapshots(&self) -> Vec<PowerStateSnapshot> {
        self.shared.all_snapshots()
    }

    fn primary_snapshot(&self) -> PowerStateSnapshot {
        self.shared.primary_snapshot()
    }

    fn cycle_drain_handle(&self) -> Option<Arc<NotifyCycleDrainWaiter>> {
        self.shared.drain_handle.clone()
    }

    async fn handle_event(
        &mut self,
        event: PowerEvent,
        publisher: &SnapshotPublisher,
    ) -> TransitionOutcome {
        self.shared
            .handle_event_with_tx(event, Some(publisher))
            .await
    }
}

impl OrchestraShared {
    pub(super) fn all_rovers_in_standby(&self) -> bool {
        let st = self.state.lock().expect("orchestra state lock");
        !self.managed_rovers.is_empty()
            && self.managed_rovers.iter().all(|id| {
                st.rovers
                    .get(id)
                    .is_some_and(|s| s.mode == PowerMode::Standby)
            })
    }

    pub(super) fn all_other_rovers_in_standby(&self, entity_id: &str) -> bool {
        let st = self.state.lock().expect("orchestra state lock");
        !self.managed_rovers.is_empty()
            && self
                .managed_rovers
                .iter()
                .filter(|id| id.as_str() != entity_id)
                .all(|id| {
                    st.rovers
                        .get(id)
                        .is_some_and(|s| s.mode == PowerMode::Standby)
                })
    }

    pub(super) fn rover_snapshot(&self, entity_id: &str) -> Option<PowerStateSnapshot> {
        self.state
            .lock()
            .expect("orchestra state lock")
            .rovers
            .get(entity_id)
            .cloned()
    }

    pub(super) fn has_rover(&self, entity_id: &str) -> bool {
        self.state
            .lock()
            .expect("orchestra state lock")
            .rovers
            .contains_key(entity_id)
    }

    pub(super) fn all_snapshots(&self) -> Vec<PowerStateSnapshot> {
        let st = self.state.lock().expect("orchestra state lock");
        self.managed_rovers
            .iter()
            .filter_map(|id| st.rovers.get(id).cloned())
            .collect()
    }

    pub(super) fn primary_snapshot(&self) -> PowerStateSnapshot {
        let st = self.state.lock().expect("orchestra state lock");
        self.managed_rovers
            .first()
            .and_then(|id| st.rovers.get(id).cloned())
            .unwrap_or_else(|| {
                default_snapshot("orchestra", PowerRole::Orchestra, self.clock.now_ms())
            })
    }
}
