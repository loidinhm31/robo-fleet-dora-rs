use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use eyre::eyre;
use robo_rover_lib::types::{
    PowerCommandReply, PowerCommandRequest, PowerMode, PowerRole, PowerStateSnapshot,
};
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tokio::task::{JoinHandle, JoinSet};
use uuid::Uuid;

use super::drain::NotifyCycleDrainWaiter;
use super::helpers::unchanged_ok_outcome;
use super::types::{PowerEvent, TransitionOutcome};

/// Default bounded mailbox capacity for [`PowerActor`].
pub const DEFAULT_ACTOR_MAILBOX_CAPACITY: usize = 64;
/// Default bounded capacity for ordered SSE/event broadcast delivery.
pub const DEFAULT_EVENT_BROADCAST_CAPACITY: usize = 64;

/// Fan-out publisher passed into [`PowerFsm::handle_event`] so intermediate
/// transitions (such as transient `Waking`) reach all subscribers immediately.
#[derive(Clone)]
pub struct SnapshotPublisher {
    snapshot_tx: watch::Sender<PowerStateSnapshot>,
    all_tx: watch::Sender<Vec<PowerStateSnapshot>>,
    events_tx: broadcast::Sender<PowerStateSnapshot>,
}

impl SnapshotPublisher {
    pub fn new(
        snapshot_tx: watch::Sender<PowerStateSnapshot>,
        all_tx: watch::Sender<Vec<PowerStateSnapshot>>,
        events_tx: broadcast::Sender<PowerStateSnapshot>,
    ) -> Self {
        Self {
            snapshot_tx,
            all_tx,
            events_tx,
        }
    }

    /// Publish an updated snapshot and full entity list to all watch and broadcast channels.
    pub fn publish(&self, snap: PowerStateSnapshot, all: Vec<PowerStateSnapshot>) {
        let _ = self.snapshot_tx.send(snap.clone());
        let _ = self.all_tx.send(all);
        let _ = self.events_tx.send(snap);
    }
}

/// Single-owner state machine engine driven serially per entity by [`PowerActor`].
#[async_trait]
pub trait PowerFsm: Send + 'static {
    fn role(&self) -> PowerRole;
    fn snapshots(&self) -> Vec<PowerStateSnapshot>;
    fn primary_snapshot(&self) -> PowerStateSnapshot;
    fn cycle_drain_handle(&self) -> Option<Arc<NotifyCycleDrainWaiter>> {
        None
    }
    /// Optional per-entity lane split for multi-rover coordinators so one slow rover never
    /// blocks commands, heartbeats, or reconciliation for other rovers.
    fn clone_entity_lanes(&self) -> Option<Vec<(String, Box<dyn PowerFsm>)>> {
        None
    }
    async fn handle_event(
        &mut self,
        event: PowerEvent,
        publisher: &SnapshotPublisher,
    ) -> TransitionOutcome;
}

struct ActorEnvelope {
    event: PowerEvent,
    reply_tx: oneshot::Sender<TransitionOutcome>,
}

/// Cloneable handle to a running [`PowerActor`] (with per-entity lane routing when split).
#[derive(Clone)]
pub struct PowerActorHandle {
    tx: mpsc::Sender<ActorEnvelope>,
    entity_txs: Arc<HashMap<String, mpsc::Sender<ActorEnvelope>>>,
    snapshot_rx: watch::Receiver<PowerStateSnapshot>,
    all_rx: watch::Receiver<Vec<PowerStateSnapshot>>,
    events_tx: broadcast::Sender<PowerStateSnapshot>,
    drain_handle: Arc<NotifyCycleDrainWaiter>,
}

impl PowerActorHandle {
    fn sender_for(&self, entity_id: &str) -> &mpsc::Sender<ActorEnvelope> {
        self.entity_txs.get(entity_id).unwrap_or(&self.tx)
    }

    /// Returns `true` when `entity_id` has a dedicated per-entity lane or appears in snapshots.
    pub fn is_known_entity(&self, entity_id: &str) -> bool {
        self.entity_txs.contains_key(entity_id)
            || self
                .all_rx
                .borrow()
                .iter()
                .any(|s| s.entity_id == entity_id)
    }

    /// Submit an arbitrary [`PowerEvent`] and await serialized completion for its target entity.
    pub async fn send(&self, event: PowerEvent) -> eyre::Result<TransitionOutcome> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.sender_for(event.entity_id())
            .send(ActorEnvelope { event, reply_tx })
            .await
            .map_err(|_| eyre!("power actor mailbox closed"))?;
        reply_rx
            .await
            .map_err(|_| eyre!("power actor dropped reply channel"))
    }

    /// Submit a validated [`PowerCommandRequest`] and return its [`PowerCommandReply`].
    pub async fn command(&self, req: PowerCommandRequest) -> eyre::Result<PowerCommandReply> {
        Ok(self.send(PowerEvent::Command(req)).await?.reply)
    }

    pub async fn cycle_tick(
        &self,
        entity_id: impl Into<String>,
        cycle_id: impl Into<String>,
        clip_seconds: u64,
    ) -> eyre::Result<TransitionOutcome> {
        self.send(PowerEvent::CycleTick {
            entity_id: entity_id.into(),
            cycle_id: cycle_id.into(),
            clip_seconds,
        })
        .await
    }

    fn waking_snapshot(&self, entity_id: &str) -> Option<PowerStateSnapshot> {
        self.all_rx
            .borrow()
            .iter()
            .find(|s| s.entity_id == entity_id && s.mode == PowerMode::Waking)
            .cloned()
    }

    /// Signal cycle drain out-of-band and enqueue [`PowerEvent::CycleDone`].
    ///
    /// When `entity_id` is currently in [`PowerMode::Waking`], returns immediately with
    /// `accepted: true` after waking any active drain waiter instead of queueing behind `Wake`.
    pub async fn cycle_done(
        &self,
        entity_id: impl Into<String>,
        cycle_id: impl Into<String>,
        succeeded: bool,
        detail: Option<String>,
    ) -> eyre::Result<TransitionOutcome> {
        let entity_id = entity_id.into();
        let cycle_id = cycle_id.into();
        let lane_closed = self.sender_for(&entity_id).is_closed();
        // Snapshot Waking BEFORE notify_cycle_done so a fast Wake finishing on another worker
        // thread cannot race ahead to Active before we inspect all_rx.
        let waking_before = (!lane_closed)
            .then(|| self.waking_snapshot(&entity_id))
            .flatten();
        self.drain_handle.notify_cycle_done(&entity_id, &cycle_id);
        if !lane_closed {
            if let Some(snap) = waking_before.or_else(|| self.waking_snapshot(&entity_id)) {
                return Ok(unchanged_ok_outcome(Uuid::new_v4().to_string(), None, snap));
            }
        }
        self.send(PowerEvent::CycleDone {
            entity_id,
            cycle_id,
            succeeded,
            detail,
        })
        .await
    }

    /// Notify out-of-band (without entering the actor mailbox) that a cycle clip drained.
    pub fn notify_cycle_done(&self, entity_id: &str, cycle_id: &str) {
        self.drain_handle.notify_cycle_done(entity_id, cycle_id);
    }

    /// Shared out-of-band drain signaler for Phase 02 `/v1/power/cycle-done` integration.
    pub fn cycle_drain_handle(&self) -> Arc<NotifyCycleDrainWaiter> {
        Arc::clone(&self.drain_handle)
    }

    pub async fn cycle_timeout(
        &self,
        entity_id: impl Into<String>,
        cycle_id: impl Into<String>,
    ) -> eyre::Result<TransitionOutcome> {
        self.send(PowerEvent::CycleTimeout {
            entity_id: entity_id.into(),
            cycle_id: cycle_id.into(),
        })
        .await
    }

    pub async fn partition_auto_wake(
        &self,
        entity_id: impl Into<String>,
    ) -> eyre::Result<TransitionOutcome> {
        self.send(PowerEvent::PartitionAutoWake {
            entity_id: entity_id.into(),
        })
        .await
    }

    pub async fn report_rover_state(
        &self,
        snapshot: PowerStateSnapshot,
    ) -> eyre::Result<TransitionOutcome> {
        self.send(PowerEvent::RoverStateReported { snapshot }).await
    }

    pub async fn mark_unreachable(
        &self,
        entity_id: impl Into<String>,
        detail: Option<String>,
    ) -> eyre::Result<TransitionOutcome> {
        self.send(PowerEvent::RoverUnreachable {
            entity_id: entity_id.into(),
            detail,
        })
        .await
    }

    /// Subscribe to the latest primary snapshot via `watch` (coalesces rapid updates).
    pub fn subscribe_snapshot(&self) -> watch::Receiver<PowerStateSnapshot> {
        self.snapshot_rx.clone()
    }

    /// Subscribe to the latest snapshot list via `watch` (coalesces rapid updates).
    pub fn subscribe_all(&self) -> watch::Receiver<Vec<PowerStateSnapshot>> {
        self.all_rx.clone()
    }

    /// Subscribe to an ordered bounded broadcast stream of every snapshot update (non-coalescing).
    pub fn subscribe_events(&self) -> broadcast::Receiver<PowerStateSnapshot> {
        self.events_tx.subscribe()
    }

    pub fn latest_snapshot(&self) -> PowerStateSnapshot {
        self.snapshot_rx.borrow().clone()
    }

    pub fn latest_snapshots(&self) -> Vec<PowerStateSnapshot> {
        self.all_rx.borrow().clone()
    }
}

/// Actor driving a [`PowerFsm`] over bounded per-entity `mpsc` mailboxes.
pub struct PowerActor;

impl PowerActor {
    /// Spawn a [`PowerFsm`] onto the current Tokio runtime with default mailbox capacity.
    pub fn spawn<F: PowerFsm>(fsm: F) -> PowerActorHandle {
        Self::spawn_with_capacity(fsm, DEFAULT_ACTOR_MAILBOX_CAPACITY).0
    }

    /// Spawn a [`PowerFsm`] and return both its handle and background task [`JoinHandle`].
    pub fn spawn_with_capacity<F: PowerFsm>(
        mut fsm: F,
        capacity: usize,
    ) -> (PowerActorHandle, JoinHandle<()>) {
        let cap = capacity.max(1);
        let (snapshot_tx, snapshot_rx) = watch::channel(fsm.primary_snapshot());
        let (all_tx, all_rx) = watch::channel(fsm.snapshots());
        let (events_tx, _) = broadcast::channel(DEFAULT_EVENT_BROADCAST_CAPACITY);
        let drain_handle = fsm
            .cycle_drain_handle()
            .unwrap_or_else(|| Arc::new(NotifyCycleDrainWaiter::new()));
        let publisher = SnapshotPublisher::new(snapshot_tx, all_tx, events_tx.clone());

        let (tx, mut rx) = mpsc::channel::<ActorEnvelope>(cap);
        let mut entity_txs = HashMap::new();

        let join = match fsm.clone_entity_lanes() {
            None => tokio::spawn(async move {
                while let Some(envelope) = rx.recv().await {
                    let outcome = fsm.handle_event(envelope.event, &publisher).await;
                    let _ = envelope.reply_tx.send(outcome);
                }
            }),
            Some(lanes) => {
                let mut workers = JoinSet::new();
                for (entity_id, mut lane_fsm) in lanes {
                    let (lane_tx, mut lane_rx) = mpsc::channel::<ActorEnvelope>(cap);
                    entity_txs.insert(entity_id, lane_tx);
                    let pub_clone = publisher.clone();
                    workers.spawn(async move {
                        while let Some(envelope) = lane_rx.recv().await {
                            let outcome = lane_fsm.handle_event(envelope.event, &pub_clone).await;
                            let _ = envelope.reply_tx.send(outcome);
                        }
                    });
                }
                workers.spawn(async move {
                    while let Some(envelope) = rx.recv().await {
                        let outcome = fsm.handle_event(envelope.event, &publisher).await;
                        let _ = envelope.reply_tx.send(outcome);
                    }
                });
                tokio::spawn(async move { while workers.join_next().await.is_some() {} })
            }
        };

        let handle = PowerActorHandle {
            tx,
            entity_txs: Arc::new(entity_txs),
            snapshot_rx,
            all_rx,
            events_tx,
            drain_handle,
        };
        (handle, join)
    }
}
