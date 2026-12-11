//! Single-owner serialized power state machines for Rover and Orchestra roles.
//!
//! # Architecture
//! - [`PowerActor`] owns an [`RoverPowerController`] or [`OrchestraPowerCoordinator`] behind a
//!   bounded `mpsc` mailbox, processing one [`PowerEvent`] at a time so `DoraCtl` / `OutPruner`
//!   calls never interleave across concurrent requests.
//! - Every transition emits updated [`robo_rover_lib::types::PowerStateSnapshot`] values via
//!   `watch::Sender` (coalescing) and `broadcast::Sender` (`subscribe_events()`, ordered, cap 64,
//!   including transient `Waking` updates) and persists state atomically through
//!   [`crate::persistence::PowerStateStore`] via `spawn_blocking` (save errors warn without aborting).
//! - No real timers or sleeps live here: Phase 02 arms cycle and 60 s guard timers from
//!   `snapshot.next_cycle_at_ms` and `TransitionOutcome::cycle_guard_deadline_ms` and feeds
//!   [`PowerEvent::CycleTick`], [`PowerEvent::CycleDone`], [`PowerEvent::CycleTimeout`],
//!   [`PowerEvent::PartitionAutoWake`], [`PowerEvent::RoverStateReported`], and
//!   [`PowerEvent::RoverUnreachable`] into [`PowerActorHandle`].
//!
//! # Phase 02 Integration Surface
//! - **Rover runner**: construct [`RoverPowerController::from_config`] and spawn via
//!   [`PowerActor::spawn`]. Forward Zenoh `power/{entity}/cmd` queries via
//!   [`PowerActorHandle::command`]; fire [`PowerActorHandle::partition_auto_wake`] on partition
//!   timeout; publish `subscribe_snapshot()` updates to `power/{entity}/state`.
//! - **Orchestra runner**: implement [`RoverCommandSink`] over Zenoh `power/{entity}/cmd`,
//!   construct [`OrchestraPowerCoordinator::from_config`], inspect
//!   [`OrchestraPowerCoordinator::startup_dora_env`] (`POWER_BOOT_MODE=standby` per OQ2) and
//!   [`OrchestraPowerCoordinator::reconcile_running_orchestra_stt`] before spawning with
//!   [`PowerActor::spawn`]. Feed `power/*/state` messages via
//!   [`PowerActorHandle::report_rover_state`] (F5), cycle timer expiry via
//!   [`PowerActorHandle::cycle_tick`] (F6: SSE `CycleClip` emits only after `accepted: true`),
//!   `/v1/power/cycle-done` via [`PowerActorHandle::cycle_done`], and 60 s guard expiry via
//!   [`PowerActorHandle::cycle_timeout`].

mod actor;
mod drain;
mod helpers;
pub mod mock_sink;
mod orchestra;
mod orchestra_cycle;
mod orchestra_dispatch;
mod orchestra_helpers;
mod orchestra_interval;
mod orchestra_ops;
mod orchestra_reconcile;
mod orchestra_wake;
mod rover;
mod rover_helpers;
mod rover_ops;
mod rover_wake_clip;
mod types;

pub use actor::{
    PowerActor, PowerActorHandle, PowerFsm, SnapshotPublisher, DEFAULT_ACTOR_MAILBOX_CAPACITY,
    DEFAULT_EVENT_BROADCAST_CAPACITY,
};
pub use drain::{
    CycleDrainWaiter, NoopCycleDrainWaiter, NotifyCycleDrainWaiter, DEFAULT_CYCLE_DRAIN_TIMEOUT,
};
pub use helpers::{
    validate_cycle_done_fields, validate_power_command_fields, PowerValidationError,
};
pub use mock_sink::MockRoverCommandSink;
pub use orchestra::OrchestraPowerCoordinator;
pub use rover::RoverPowerController;
pub(crate) use rover_wake_clip::set_heavy_nodes_power_with;
pub use types::{
    Clock, ManualClock, PowerEvent, RoverCommandSink, RoverTransportError, SystemClock,
    TransitionOutcome, ACTIVE_BOOT_STALE_MS, CYCLE_CLIP_GUARD_SECS, DEFAULT_STOP_GRACE_DURATION,
    MAX_ROVER_CLOCK_FUTURE_SKEW_MS, ORCHESTRA_STT_NODE_ID, POWER_MODE_ACTIVE_JSON,
    POWER_MODE_LIGHT_JSON, POWER_MODE_PARAM_KEY, POWER_MODE_STANDBY_JSON, ROVER_HEAVY_NODE_IDS,
};

#[cfg(test)]
mod tests_actor;
#[cfg(test)]
mod tests_orchestra;
#[cfg(test)]
mod tests_reconcile;
#[cfg(test)]
mod tests_rover;
