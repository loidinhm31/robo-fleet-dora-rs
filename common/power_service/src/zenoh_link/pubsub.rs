use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use eyre::eyre;
use robo_rover_lib::types::{
    power_cmd_key, power_state_key, validate_power_entity_id, validate_power_protocol_version,
    PowerCommandReply, PowerCommandRequest, PowerReasonCode, PowerRole, PowerStateSnapshot,
    POWER_PROTOCOL_VERSION,
};
use tokio::sync::{broadcast, mpsc, watch, Semaphore};
use tokio::task::{JoinHandle, JoinSet};
use tracing::{debug, warn};
use uuid::Uuid;

use crate::http_server::HttpServerHandle;
use crate::state_machine::{
    validate_power_command_fields, Clock, PowerActorHandle, PowerValidationError,
    DEFAULT_ACTOR_MAILBOX_CAPACITY,
};

use super::{OrchestraHeartbeat, POWER_ALL_STATES_KEY, POWER_ORCHESTRA_HEARTBEAT_KEY};

pub const MAX_CONCURRENT_ROVER_QUERIES: usize = 16;

/// Declare and spawn the Rover `power/{entity}/cmd` Zenoh queryable so the route is registered before returning.
pub(crate) async fn spawn_rover_cmd_queryable(
    session: Arc<zenoh::Session>,
    entity_id: String,
    actor: PowerActorHandle,
    on_contact: Arc<dyn Fn() + Send + Sync>,
    shutdown_rx: watch::Receiver<bool>,
) -> eyre::Result<JoinHandle<()>> {
    spawn_rover_cmd_queryable_with_limit(
        session,
        entity_id,
        actor,
        on_contact,
        shutdown_rx,
        MAX_CONCURRENT_ROVER_QUERIES,
    )
    .await
}

pub(crate) async fn spawn_rover_cmd_queryable_with_limit(
    session: Arc<zenoh::Session>,
    entity_id: String,
    actor: PowerActorHandle,
    on_contact: Arc<dyn Fn() + Send + Sync>,
    shutdown_rx: watch::Receiver<bool>,
    max_concurrent: usize,
) -> eyre::Result<JoinHandle<()>> {
    let key = power_cmd_key(&entity_id);
    let queryable = session
        .declare_queryable(&key)
        .await
        .map_err(|err| eyre!("failed to declare queryable {key}: {err}"))?;
    debug!(key = %key, "declared rover power command queryable");
    Ok(tokio::spawn(serve_rover_cmd_queryable(
        queryable,
        key,
        entity_id,
        actor,
        on_contact,
        shutdown_rx,
        max_concurrent,
    )))
}

/// Serve Rover `power/{entity}/cmd` Zenoh queryable until `shutdown_rx` triggers.
pub async fn run_rover_cmd_queryable(
    session: Arc<zenoh::Session>,
    entity_id: String,
    actor: PowerActorHandle,
    on_contact: Arc<dyn Fn() + Send + Sync>,
    shutdown_rx: watch::Receiver<bool>,
) -> eyre::Result<()> {
    run_rover_cmd_queryable_with_limit(
        session,
        entity_id,
        actor,
        on_contact,
        shutdown_rx,
        MAX_CONCURRENT_ROVER_QUERIES,
    )
    .await
}

pub(crate) async fn run_rover_cmd_queryable_with_limit(
    session: Arc<zenoh::Session>,
    entity_id: String,
    actor: PowerActorHandle,
    on_contact: Arc<dyn Fn() + Send + Sync>,
    shutdown_rx: watch::Receiver<bool>,
    max_concurrent: usize,
) -> eyre::Result<()> {
    let key = power_cmd_key(&entity_id);
    let queryable = session
        .declare_queryable(&key)
        .await
        .map_err(|err| eyre!("failed to declare queryable {key}: {err}"))?;
    debug!(key = %key, "declared rover power command queryable");
    serve_rover_cmd_queryable(
        queryable,
        key,
        entity_id,
        actor,
        on_contact,
        shutdown_rx,
        max_concurrent,
    )
    .await;
    Ok(())
}

async fn serve_rover_cmd_queryable(
    queryable: zenoh::query::Queryable<zenoh::handlers::FifoChannelHandler<zenoh::query::Query>>,
    key: String,
    entity_id: String,
    actor: PowerActorHandle,
    on_contact: Arc<dyn Fn() + Send + Sync>,
    mut shutdown_rx: watch::Receiver<bool>,
    max_concurrent: usize,
) {
    let semaphore = Arc::new(Semaphore::new(max_concurrent.max(1)));
    let mut in_flight: JoinSet<()> = JoinSet::new();

    'outer: loop {
        if *shutdown_rx.borrow() {
            break 'outer;
        }
        let permit = loop {
            tokio::select! {
                res = shutdown_rx.changed() => {
                    if res.is_err() || *shutdown_rx.borrow() {
                        break 'outer;
                    }
                }
                Some(res) = in_flight.join_next(), if !in_flight.is_empty() => {
                    if let Err(err) = res {
                        warn!(key = %key, error = %err, "rover query handler task panicked");
                    }
                }
                res = semaphore.clone().acquire_owned() => {
                    match res {
                        Ok(p) => break p,
                        Err(_) => break 'outer,
                    }
                }
            }
        };

        let query = loop {
            tokio::select! {
                res = shutdown_rx.changed() => {
                    if res.is_err() || *shutdown_rx.borrow() {
                        break 'outer;
                    }
                }
                Some(res) = in_flight.join_next(), if !in_flight.is_empty() => {
                    if let Err(err) = res {
                        warn!(key = %key, error = %err, "rover query handler task panicked");
                    }
                }
                recv = queryable.recv_async() => {
                    match recv {
                        Ok(q) => break q,
                        Err(_) => break 'outer,
                    }
                }
            }
        };

        let actor = actor.clone();
        let expected_entity = entity_id.clone();
        let on_contact = on_contact.clone();
        let key = key.clone();
        in_flight.spawn(async move {
            let _permit = permit;
            let reply = dispatch_rover_query(&expected_entity, &actor, &*on_contact, &query).await;
            match serde_json::to_vec(&reply) {
                Ok(bytes) => {
                    if let Err(err) = query.reply(&key, bytes).await {
                        warn!(key = %key, error = %err, "failed to reply to zenoh query");
                    }
                }
                Err(err) => {
                    warn!(key = %key, error = %err, "failed to serialize PowerCommandReply");
                }
            }
        });
    }

    in_flight.shutdown().await;
}

async fn dispatch_rover_query(
    expected_entity_id: &str,
    actor: &PowerActorHandle,
    on_contact: &(dyn Fn() + Send + Sync),
    query: &zenoh::query::Query,
) -> PowerCommandReply {
    let Some(payload) = query.payload() else {
        return invalid_reply(
            Uuid::nil().to_string(),
            PowerReasonCode::InvalidRequest,
            "missing command payload",
        );
    };
    let req: PowerCommandRequest = match serde_json::from_slice(payload.to_bytes().as_ref()) {
        Ok(req) => req,
        Err(err) => {
            return invalid_reply(
                Uuid::nil().to_string(),
                PowerReasonCode::InvalidRequest,
                format!("invalid PowerCommandRequest JSON: {err}"),
            );
        }
    };
    if let Err(err) = validate_power_command_fields(&req) {
        let (code, detail) = err.into_parts();
        return invalid_reply(req.request_id, code, detail);
    }
    if req.entity_id != expected_entity_id {
        let (code, detail) = PowerValidationError::InvalidEntity(format!(
            "unexpected entity_id '{}', expected '{expected_entity_id}'",
            req.entity_id
        ))
        .into_parts();
        return invalid_reply(req.request_id, code, detail);
    }
    on_contact();
    let req_id = req.request_id.clone();
    match actor.command(req).await {
        Ok(reply) => reply,
        Err(err) => invalid_reply(
            req_id,
            PowerReasonCode::DoraCliError,
            format!("rover actor unavailable: {err}"),
        ),
    }
}

fn invalid_reply(
    request_id: String,
    code: PowerReasonCode,
    detail: impl Into<String>,
) -> PowerCommandReply {
    let safe_req_id = if Uuid::parse_str(&request_id).is_ok() {
        request_id
    } else {
        Uuid::nil().to_string()
    };
    PowerCommandReply {
        protocol_version: POWER_PROTOCOL_VERSION,
        request_id: safe_req_id,
        accepted: false,
        reason_code: Some(code),
        detail: Some(detail.into()),
        snapshot: None,
    }
}

/// Declare and spawn the Orchestra `power/*/state` subscriber so subscription is active before returning.
pub(crate) async fn spawn_orchestra_state_subscriber(
    session: Arc<zenoh::Session>,
    actor: PowerActorHandle,
    shutdown_rx: watch::Receiver<bool>,
) -> eyre::Result<JoinHandle<()>> {
    let subscriber = session
        .declare_subscriber(POWER_ALL_STATES_KEY)
        .await
        .map_err(|err| eyre!("failed to subscribe to {POWER_ALL_STATES_KEY}: {err}"))?;
    debug!(
        key = POWER_ALL_STATES_KEY,
        "subscribed to rover power states"
    );
    Ok(tokio::spawn(serve_orchestra_state_subscriber(
        subscriber,
        actor,
        shutdown_rx,
    )))
}

/// Subscribe to `power/*/state` on Orchestra and forward valid snapshots to `actor` (F5).
pub async fn run_orchestra_state_subscriber(
    session: Arc<zenoh::Session>,
    actor: PowerActorHandle,
    shutdown_rx: watch::Receiver<bool>,
) -> eyre::Result<()> {
    let subscriber = session
        .declare_subscriber(POWER_ALL_STATES_KEY)
        .await
        .map_err(|err| eyre!("failed to subscribe to {POWER_ALL_STATES_KEY}: {err}"))?;
    debug!(
        key = POWER_ALL_STATES_KEY,
        "subscribed to rover power states"
    );
    serve_orchestra_state_subscriber(subscriber, actor, shutdown_rx).await;
    Ok(())
}

async fn serve_orchestra_state_subscriber(
    subscriber: zenoh::pubsub::Subscriber<
        zenoh::handlers::FifoChannelHandler<zenoh::sample::Sample>,
    >,
    actor: PowerActorHandle,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    // Route each known rover's state reports through a dedicated bounded forwarder so a slow
    // command on Rover A's actor lane never stalls Rover B's incoming Zenoh state reports.
    let mut forwarders: HashMap<String, mpsc::Sender<PowerStateSnapshot>> = HashMap::new();
    let mut workers: JoinSet<()> = JoinSet::new();

    loop {
        tokio::select! {
            res = shutdown_rx.changed() => {
                if res.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            Some(res) = workers.join_next(), if !workers.is_empty() => {
                if let Err(err) = res {
                    warn!(error = %err, "orchestra state forwarder task panicked");
                }
            }
            recv = subscriber.recv_async() => {
                let Ok(sample) = recv else {
                    break;
                };
                let bytes = sample.payload().to_bytes();
                let snapshot: PowerStateSnapshot = match serde_json::from_slice(bytes.as_ref()) {
                    Ok(snap) => snap,
                    Err(err) => {
                        warn!(key = %sample.key_expr(), error = %err, "ignoring invalid PowerStateSnapshot");
                        continue;
                    }
                };
                if let Err(err) = snapshot.validate() {
                    warn!(key = %sample.key_expr(), error = %err, "ignoring invalid PowerStateSnapshot fields");
                    continue;
                }
                if snapshot.role != PowerRole::Rover {
                    warn!(key = %sample.key_expr(), role = ?snapshot.role, "ignoring non-rover PowerStateSnapshot");
                    continue;
                }
                let expected_key = power_state_key(&snapshot.entity_id);
                if sample.key_expr().as_str() != expected_key {
                    warn!(
                        key = %sample.key_expr(),
                        expected_key = %expected_key,
                        entity_id = %snapshot.entity_id,
                        "ignoring PowerStateSnapshot with mismatched key"
                    );
                    continue;
                }
                if !actor.is_known_entity(&snapshot.entity_id) {
                    if let Err(err) = actor.report_rover_state(snapshot).await {
                        warn!(error = %err, "failed to report rover state to orchestra actor");
                    }
                    continue;
                }
                let entity_id = snapshot.entity_id.clone();
                let tx = forwarders.entry(entity_id.clone()).or_insert_with(|| {
                    let (tx, mut rx) = mpsc::channel::<PowerStateSnapshot>(DEFAULT_ACTOR_MAILBOX_CAPACITY);
                    let actor_clone = actor.clone();
                    workers.spawn(async move {
                        while let Some(snap) = rx.recv().await {
                            if let Err(err) = actor_clone.report_rover_state(snap).await {
                                warn!(entity_id = %entity_id, error = %err, "failed to report rover state to orchestra actor");
                                break;
                            }
                        }
                    });
                    tx
                });
                if let Err(err) = tx.try_send(snapshot) {
                    match err {
                        mpsc::error::TrySendError::Full(snap) => {
                            warn!(entity_id = %snap.entity_id, "dropping rover state snapshot because per-entity forwarder queue is full");
                        }
                        mpsc::error::TrySendError::Closed(_) => {
                            forwarders.remove(&entity_id_from_key(sample.key_expr().as_str()));
                        }
                    }
                }
            }
        }
    }

    drop(forwarders);
    workers.shutdown().await;
}

fn entity_id_from_key(key: &str) -> String {
    key.strip_prefix("power/")
        .and_then(|rest| rest.strip_suffix("/state"))
        .unwrap_or(key)
        .to_string()
}

/// Declare and spawn the Orchestra heartbeat publisher before returning.
pub(crate) async fn spawn_orchestra_heartbeat_publisher(
    session: Arc<zenoh::Session>,
    entity_id: String,
    clock: Arc<dyn Clock>,
    interval: Duration,
    shutdown_rx: watch::Receiver<bool>,
) -> eyre::Result<JoinHandle<()>> {
    let publisher = session
        .declare_publisher(POWER_ORCHESTRA_HEARTBEAT_KEY)
        .await
        .map_err(|err| eyre!("failed to declare heartbeat publisher: {err}"))?;
    Ok(tokio::spawn(serve_orchestra_heartbeat_publisher(
        publisher,
        entity_id,
        clock,
        interval,
        shutdown_rx,
    )))
}

/// Publish `power/orchestra/heartbeat` periodically until `shutdown_rx` triggers.
pub async fn run_orchestra_heartbeat_publisher(
    session: Arc<zenoh::Session>,
    entity_id: String,
    clock: Arc<dyn Clock>,
    interval: Duration,
    shutdown_rx: watch::Receiver<bool>,
) -> eyre::Result<()> {
    let publisher = session
        .declare_publisher(POWER_ORCHESTRA_HEARTBEAT_KEY)
        .await
        .map_err(|err| eyre!("failed to declare heartbeat publisher: {err}"))?;
    serve_orchestra_heartbeat_publisher(publisher, entity_id, clock, interval, shutdown_rx).await;
    Ok(())
}

async fn serve_orchestra_heartbeat_publisher(
    publisher: zenoh::pubsub::Publisher<'static>,
    entity_id: String,
    clock: Arc<dyn Clock>,
    interval: Duration,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut ticker = tokio::time::interval(interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            res = shutdown_rx.changed() => {
                if res.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            _ = ticker.tick() => {
                let hb = OrchestraHeartbeat {
                    protocol_version: POWER_PROTOCOL_VERSION,
                    entity_id: entity_id.clone(),
                    ts_ms: clock.now_ms(),
                };
                if let Ok(bytes) = serde_json::to_vec(&hb) {
                    if let Err(err) = publisher.put(bytes).await {
                        warn!(error = %err, "failed to publish orchestra heartbeat");
                    }
                }
            }
        }
    }
}

/// Declare and spawn the Rover heartbeat listener before returning.
pub(crate) async fn spawn_rover_heartbeat_listener(
    session: Arc<zenoh::Session>,
    on_contact: Arc<dyn Fn() + Send + Sync>,
    shutdown_rx: watch::Receiver<bool>,
) -> eyre::Result<JoinHandle<()>> {
    let subscriber = session
        .declare_subscriber(POWER_ORCHESTRA_HEARTBEAT_KEY)
        .await
        .map_err(|err| eyre!("failed to subscribe to orchestra heartbeat: {err}"))?;
    Ok(tokio::spawn(serve_rover_heartbeat_listener(
        subscriber,
        on_contact,
        shutdown_rx,
    )))
}

/// Listen on `power/orchestra/heartbeat` and invoke `on_contact` on every heartbeat sample.
pub async fn run_rover_heartbeat_listener(
    session: Arc<zenoh::Session>,
    on_contact: Arc<dyn Fn() + Send + Sync>,
    shutdown_rx: watch::Receiver<bool>,
) -> eyre::Result<()> {
    let subscriber = session
        .declare_subscriber(POWER_ORCHESTRA_HEARTBEAT_KEY)
        .await
        .map_err(|err| eyre!("failed to subscribe to orchestra heartbeat: {err}"))?;
    serve_rover_heartbeat_listener(subscriber, on_contact, shutdown_rx).await;
    Ok(())
}

async fn serve_rover_heartbeat_listener(
    subscriber: zenoh::pubsub::Subscriber<
        zenoh::handlers::FifoChannelHandler<zenoh::sample::Sample>,
    >,
    on_contact: Arc<dyn Fn() + Send + Sync>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            res = shutdown_rx.changed() => {
                if res.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            recv = subscriber.recv_async() => {
                let Ok(sample) = recv else {
                    break;
                };
                let bytes = sample.payload().to_bytes();
                let hb: OrchestraHeartbeat = match serde_json::from_slice(bytes.as_ref()) {
                    Ok(hb) => hb,
                    Err(err) => {
                        warn!(key = %sample.key_expr(), error = %err, "ignoring invalid OrchestraHeartbeat");
                        continue;
                    }
                };
                if let Err(err) = validate_power_protocol_version(hb.protocol_version) {
                    warn!(key = %sample.key_expr(), error = %err, "ignoring OrchestraHeartbeat with unsupported protocol version");
                    continue;
                }
                if let Err(err) = validate_power_entity_id(&hb.entity_id) {
                    warn!(key = %sample.key_expr(), error = %err, "ignoring OrchestraHeartbeat with invalid entity_id");
                    continue;
                }
                on_contact();
            }
        }
    }
}

/// Declare and spawn the Rover state publisher before returning.
pub(crate) async fn spawn_rover_state_publisher(
    session: Arc<zenoh::Session>,
    entity_id: String,
    actor: PowerActorHandle,
    heartbeat_interval: Duration,
    shutdown_rx: watch::Receiver<bool>,
) -> eyre::Result<JoinHandle<()>> {
    let key = power_state_key(&entity_id);
    let publisher = session
        .declare_publisher(key.clone())
        .await
        .map_err(|err| eyre!("failed to declare state publisher {key}: {err}"))?;
    let events_rx = actor.subscribe_events();
    Ok(tokio::spawn(serve_rover_state_publisher(
        publisher,
        key,
        actor,
        events_rx,
        heartbeat_interval,
        shutdown_rx,
    )))
}

/// Publish Rover `PowerStateSnapshot` on `power/{entity}/state` on every transition + heartbeat.
pub async fn run_rover_state_publisher(
    session: Arc<zenoh::Session>,
    entity_id: String,
    actor: PowerActorHandle,
    heartbeat_interval: Duration,
    shutdown_rx: watch::Receiver<bool>,
) -> eyre::Result<()> {
    let key = power_state_key(&entity_id);
    let publisher = session
        .declare_publisher(key.clone())
        .await
        .map_err(|err| eyre!("failed to declare state publisher {key}: {err}"))?;
    let events_rx = actor.subscribe_events();
    serve_rover_state_publisher(
        publisher,
        key,
        actor,
        events_rx,
        heartbeat_interval,
        shutdown_rx,
    )
    .await;
    Ok(())
}

async fn serve_rover_state_publisher(
    publisher: zenoh::pubsub::Publisher<'static>,
    key: String,
    actor: PowerActorHandle,
    mut events_rx: broadcast::Receiver<PowerStateSnapshot>,
    heartbeat_interval: Duration,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    publish_snapshot(&publisher, &key, &actor.latest_snapshot()).await;

    let mut ticker = tokio::time::interval(heartbeat_interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    // Consume the immediate first tick since we already published the initial snapshot above.
    ticker.tick().await;

    loop {
        tokio::select! {
            res = shutdown_rx.changed() => {
                if res.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            recv = events_rx.recv() => {
                match recv {
                    Ok(snap) => publish_snapshot(&publisher, &key, &snap).await,
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        warn!(key = %key, skipped, "rover state publisher lagged; resyncing latest snapshot");
                        publish_snapshot(&publisher, &key, &actor.latest_snapshot()).await;
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            _ = ticker.tick() => {
                publish_snapshot(&publisher, &key, &actor.latest_snapshot()).await;
            }
        }
    }
}

async fn publish_snapshot(
    publisher: &zenoh::pubsub::Publisher<'_>,
    key: &str,
    snap: &PowerStateSnapshot,
) {
    match serde_json::to_vec(snap) {
        Ok(bytes) => {
            if let Err(err) = publisher.put(bytes).await {
                warn!(key = %key, error = %err, "failed to publish rover power state");
            }
        }
        Err(err) => warn!(key = %key, error = %err, "failed to serialize PowerStateSnapshot"),
    }
}

/// Gracefully shut down HTTP, background tasks, Zenoh session, and actor with bounded timeouts.
pub async fn shutdown_service_runtime(
    role_label: &str,
    shutdown_tx: watch::Sender<bool>,
    http_server: HttpServerHandle,
    tasks: Vec<JoinHandle<()>>,
    session: Arc<zenoh::Session>,
    actor: PowerActorHandle,
    mut actor_join: JoinHandle<()>,
) {
    const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(3);

    let _ = shutdown_tx.send(true);
    http_server.shutdown().await;

    for mut task in tasks {
        if tokio::time::timeout(SHUTDOWN_TIMEOUT, &mut task)
            .await
            .is_err()
        {
            warn!(
                role = role_label,
                "background task timed out on shutdown; aborting"
            );
            task.abort();
        }
    }

    match tokio::time::timeout(SHUTDOWN_TIMEOUT, session.close()).await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            warn!(role = role_label, error = %err, "failed to close zenoh session cleanly")
        }
        Err(_) => warn!(role = role_label, "zenoh session close timed out"),
    }

    drop(actor);
    match tokio::time::timeout(SHUTDOWN_TIMEOUT, &mut actor_join).await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => warn!(role = role_label, error = %err, "power actor join error"),
        Err(_) => {
            warn!(role = role_label, "power actor join timed out; aborting");
            actor_join.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use robo_rover_lib::types::{
        PowerAction, PowerMode, PowerReason, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
    };
    use tempfile::TempDir;

    use super::*;
    use crate::dora_ctl::mock::MockDoraCtl;
    use crate::dora_ctl::{DataflowEntry, DoraCtl};
    use crate::persistence::PowerStateStore;
    use crate::pruner::RecordingOutPruner;
    use crate::state_machine::{
        MockRoverCommandSink, OrchestraPowerCoordinator, PowerActor, RoverPowerController,
        SystemClock,
    };
    use crate::zenoh_link::{open_zenoh_session, ZenohLinkConfig};

    fn pick_ephemeral_port() -> u16 {
        use std::sync::atomic::AtomicU16;
        const BASE: u16 = 20_000;
        const SPAN: u16 = 10_000;
        static NEXT_OFFSET: AtomicU16 = AtomicU16::new(0);
        let pid_seed = ((std::process::id().wrapping_mul(37)) % u32::from(SPAN)) as u16;
        for _ in 0..SPAN {
            let step = NEXT_OFFSET.fetch_add(1, Ordering::Relaxed);
            let port = BASE + ((pid_seed.wrapping_add(step)) % SPAN);
            if std::net::TcpListener::bind(("127.0.0.1", port)).is_ok() {
                return port;
            }
        }
        panic!(
            "no free non-ephemeral test port available in {BASE}..{}",
            BASE + SPAN
        );
    }

    async fn open_loopback_pair() -> (Arc<zenoh::Session>, Arc<zenoh::Session>) {
        let port = pick_ephemeral_port();
        let listen_session = open_zenoh_session(&ZenohLinkConfig {
            listen: Some(format!("tcp/127.0.0.1:{port}")),
            connect: None,
            config_file: None,
        })
        .await
        .expect("open listen zenoh session");
        let connect_session = open_zenoh_session(&ZenohLinkConfig {
            listen: None,
            connect: Some(format!("tcp/127.0.0.1:{port}")),
            config_file: None,
        })
        .await
        .expect("open connect zenoh session");
        (listen_session, connect_session)
    }

    struct GateStartCtl {
        inner: Arc<MockDoraCtl>,
        entered_tx: watch::Sender<bool>,
        release_rx: watch::Receiver<bool>,
    }

    #[async_trait]
    impl DoraCtl for GateStartCtl {
        async fn up(&self) -> eyre::Result<()> {
            self.inner.up().await
        }

        async fn start(
            &self,
            yaml: &Path,
            name: &str,
            extra_env: &[(&str, &str)],
        ) -> eyre::Result<()> {
            self.entered_tx.send_replace(true);
            let mut release_rx = self.release_rx.clone();
            let _ = release_rx.wait_for(|&released| released).await;
            self.inner.start(yaml, name, extra_env).await
        }

        async fn stop(&self, name: &str, grace: Duration) -> eyre::Result<()> {
            self.inner.stop(name, grace).await
        }

        async fn list(&self) -> eyre::Result<Vec<DataflowEntry>> {
            self.inner.list().await
        }

        async fn param_set(
            &self,
            dataflow: &str,
            node: &str,
            key: &str,
            json_value: &str,
        ) -> eyre::Result<()> {
            self.inner.param_set(dataflow, node, key, json_value).await
        }

        async fn clean(&self) -> eyre::Result<()> {
            self.inner.clean().await
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn state_subscriber_rejects_mismatched_key_and_non_rover_role() {
        tokio::time::timeout(Duration::from_secs(10), async {
            let dir = TempDir::new().unwrap();
            let ctl = Arc::new(MockDoraCtl::new());
            let sink = Arc::new(MockRoverCommandSink::new());
            let clock = Arc::new(SystemClock);
            let coord = OrchestraPowerCoordinator::new(
                "orchestra",
                vec!["rover-kiwi".into()],
                ctl,
                sink,
                PowerStateStore::new(dir.path().join("orch-state.json")),
                clock.clone(),
            );
            let actor = PowerActor::spawn(coord);
            assert!(
                actor
                    .command(PowerCommandRequest {
                        protocol_version: POWER_PROTOCOL_VERSION,
                        request_id: Uuid::new_v4().to_string(),
                        entity_id: "rover-kiwi".into(),
                        reason: None,
                        action: PowerAction::SetStandby {
                            cycle_interval_s: Some(300),
                        },
                    })
                    .await
                    .unwrap()
                    .accepted
            );

            let (orch_session, pub_session) = open_loopback_pair().await;
            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let sub_task = tokio::spawn(run_orchestra_state_subscriber(
                orch_session.clone(),
                actor.clone(),
                shutdown_rx,
            ));
            tokio::time::sleep(Duration::from_millis(80)).await;

            let base_snap = PowerStateSnapshot {
                protocol_version: POWER_PROTOCOL_VERSION,
                entity_id: "rover-kiwi".into(),
                role: PowerRole::Rover,
                mode: PowerMode::Active,
                reason: PowerReason::PartitionAutoWake,
                cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
                next_cycle_at_ms: None,
                active_cycle_id: None,
                last_error: None,
                updated_at_ms: clock.now_ms(),
                boot_id: None,
            };

            // Wrong topic key for entity_id -> ignored.
            pub_session
                .put(
                    "power/other-rover/state",
                    serde_json::to_vec(&base_snap).unwrap(),
                )
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(80)).await;
            assert_eq!(actor.latest_snapshot().mode, PowerMode::Standby);

            // Non-Rover role on matching key -> ignored.
            let mut orch_role_snap = base_snap.clone();
            orch_role_snap.role = PowerRole::Orchestra;
            pub_session
                .put(
                    "power/rover-kiwi/state",
                    serde_json::to_vec(&orch_role_snap).unwrap(),
                )
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(80)).await;
            assert_eq!(actor.latest_snapshot().mode, PowerMode::Standby);

            // Valid Rover role + matching key -> reconciles to Active.
            pub_session
                .put(
                    "power/rover-kiwi/state",
                    serde_json::to_vec(&base_snap).unwrap(),
                )
                .await
                .unwrap();
            let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
            loop {
                if actor.latest_snapshot().mode == PowerMode::Active {
                    break;
                }
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "valid rover state snapshot did not reconcile"
                );
                tokio::time::sleep(Duration::from_millis(15)).await;
            }

            let _ = shutdown_tx.send(true);
            sub_task.await.unwrap().unwrap();
            let _ = pub_session.close().await;
            let _ = orch_session.close().await;
        })
        .await
        .expect("state subscriber test timed out");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn heartbeat_and_cmd_validate_payload_before_contact() {
        tokio::time::timeout(Duration::from_secs(10), async {
            let dir = TempDir::new().unwrap();
            let ctrl = RoverPowerController::new(
                "rover-kiwi",
                "rover-kiwi",
                "rover-kiwi/rover-kiwi-dataflow.yml",
                Arc::new(MockDoraCtl::new()),
                Arc::new(RecordingOutPruner::new()),
                PowerStateStore::new(dir.path().join("rover-state.json")),
                Arc::new(SystemClock),
            );
            let actor = PowerActor::spawn(ctrl);
            let (orch_session, rover_session) = open_loopback_pair().await;
            let (shutdown_tx, shutdown_rx) = watch::channel(false);

            let hb_contacts = Arc::new(AtomicUsize::new(0));
            let hb_cb: Arc<dyn Fn() + Send + Sync> = {
                let c = hb_contacts.clone();
                Arc::new(move || {
                    c.fetch_add(1, Ordering::SeqCst);
                })
            };
            let cmd_contacts = Arc::new(AtomicUsize::new(0));
            let cmd_cb: Arc<dyn Fn() + Send + Sync> = {
                let c = cmd_contacts.clone();
                Arc::new(move || {
                    c.fetch_add(1, Ordering::SeqCst);
                })
            };

            let hb_task = tokio::spawn(run_rover_heartbeat_listener(
                rover_session.clone(),
                hb_cb,
                shutdown_rx.clone(),
            ));
            let cmd_task = tokio::spawn(run_rover_cmd_queryable(
                rover_session.clone(),
                "rover-kiwi".to_string(),
                actor,
                cmd_cb,
                shutdown_rx,
            ));
            tokio::time::sleep(Duration::from_millis(80)).await;

            // Malformed and wrong-version heartbeats must not count as contact.
            orch_session
                .put(POWER_ORCHESTRA_HEARTBEAT_KEY, b"not-json".to_vec())
                .await
                .unwrap();
            let bad_hb = OrchestraHeartbeat {
                protocol_version: POWER_PROTOCOL_VERSION + 1,
                entity_id: "orchestra".into(),
                ts_ms: 1_700_000_000_000,
            };
            orch_session
                .put(
                    POWER_ORCHESTRA_HEARTBEAT_KEY,
                    serde_json::to_vec(&bad_hb).unwrap(),
                )
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(80)).await;
            assert_eq!(hb_contacts.load(Ordering::SeqCst), 0);

            let valid_hb = OrchestraHeartbeat {
                protocol_version: POWER_PROTOCOL_VERSION,
                entity_id: "orchestra".into(),
                ts_ms: 1_700_000_000_000,
            };
            orch_session
                .put(
                    POWER_ORCHESTRA_HEARTBEAT_KEY,
                    serde_json::to_vec(&valid_hb).unwrap(),
                )
                .await
                .unwrap();
            let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
            while hb_contacts.load(Ordering::SeqCst) == 0 {
                assert!(tokio::time::Instant::now() < deadline);
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
            assert_eq!(hb_contacts.load(Ordering::SeqCst), 1);

            // Malformed, wrong-version, and wrong-entity commands must not count as contact.
            let bad_payloads = [
                b"{bad".to_vec(),
                serde_json::to_vec(&PowerCommandRequest {
                    protocol_version: POWER_PROTOCOL_VERSION + 1,
                    request_id: Uuid::new_v4().to_string(),
                    entity_id: "rover-kiwi".into(),
                    reason: None,
                    action: PowerAction::GetState,
                })
                .unwrap(),
                serde_json::to_vec(&PowerCommandRequest {
                    protocol_version: POWER_PROTOCOL_VERSION,
                    request_id: Uuid::new_v4().to_string(),
                    entity_id: "other-rover".into(),
                    reason: None,
                    action: PowerAction::GetState,
                })
                .unwrap(),
            ];
            for payload in bad_payloads {
                let replies = orch_session
                    .get("power/rover-kiwi/cmd")
                    .payload(payload)
                    .timeout(Duration::from_secs(2))
                    .await
                    .unwrap();
                let sample = replies.recv_async().await.unwrap().into_result().unwrap();
                let reply: PowerCommandReply =
                    serde_json::from_slice(sample.payload().to_bytes().as_ref()).unwrap();
                assert!(!reply.accepted);
            }
            assert_eq!(cmd_contacts.load(Ordering::SeqCst), 0);

            let valid_cmd = PowerCommandRequest {
                protocol_version: POWER_PROTOCOL_VERSION,
                request_id: Uuid::new_v4().to_string(),
                entity_id: "rover-kiwi".into(),
                reason: None,
                action: PowerAction::GetState,
            };
            let replies = orch_session
                .get("power/rover-kiwi/cmd")
                .payload(serde_json::to_vec(&valid_cmd).unwrap())
                .timeout(Duration::from_secs(2))
                .await
                .unwrap();
            let sample = replies.recv_async().await.unwrap().into_result().unwrap();
            let reply: PowerCommandReply =
                serde_json::from_slice(sample.payload().to_bytes().as_ref()).unwrap();
            assert!(reply.accepted);
            assert_eq!(cmd_contacts.load(Ordering::SeqCst), 1);

            let _ = shutdown_tx.send(true);
            hb_task.await.unwrap().unwrap();
            cmd_task.await.unwrap().unwrap();
            let _ = rover_session.close().await;
            let _ = orch_session.close().await;
        })
        .await
        .expect("contact validation test timed out");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cmd_queryable_bounds_concurrency_and_shuts_down_promptly() {
        tokio::time::timeout(Duration::from_secs(10), async {
            let dir = TempDir::new().unwrap();
            let (entered_tx, mut entered_rx) = watch::channel(false);
            let (release_tx, release_rx) = watch::channel(false);
            let ctl = Arc::new(GateStartCtl {
                inner: Arc::new(MockDoraCtl::new()),
                entered_tx,
                release_rx,
            });
            let ctrl = RoverPowerController::new(
                "rover-kiwi",
                "rover-kiwi",
                "rover-kiwi/rover-kiwi-dataflow.yml",
                ctl,
                Arc::new(RecordingOutPruner::new()),
                PowerStateStore::new(dir.path().join("rover-state.json")),
                Arc::new(SystemClock),
            );
            let (actor, actor_join) = PowerActor::spawn_with_capacity(ctrl, 16);
            assert!(
                actor
                    .command(PowerCommandRequest {
                        protocol_version: POWER_PROTOCOL_VERSION,
                        request_id: Uuid::new_v4().to_string(),
                        entity_id: "rover-kiwi".into(),
                        reason: None,
                        action: PowerAction::SetStandby {
                            cycle_interval_s: None,
                        },
                    })
                    .await
                    .unwrap()
                    .accepted
            );

            let (orch_session, rover_session) = open_loopback_pair().await;
            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let (active_tx, mut active_rx) = watch::channel(0usize);
            let on_contact: Arc<dyn Fn() + Send + Sync> = {
                let tx = active_tx.clone();
                Arc::new(move || {
                    tx.send_modify(|count| *count += 1);
                })
            };

            let querier = orch_session
                .declare_querier("power/rover-kiwi/cmd")
                .timeout(Duration::from_secs(2))
                .await
                .unwrap();
            let matching_listener = querier.matching_listener().await.unwrap();

            let cmd_task = spawn_rover_cmd_queryable_with_limit(
                rover_session.clone(),
                "rover-kiwi".to_string(),
                actor.clone(),
                on_contact,
                shutdown_rx,
                2,
            )
            .await
            .unwrap();

            // Synchronize on Zenoh queryable route propagation instead of sleeping.
            while !querier.matching_status().await.unwrap().matching() {
                if matching_listener.recv_async().await.unwrap().matching() {
                    break;
                }
            }
            drop(matching_listener);

            // Fire 4 concurrent Wake queries; first blocks inside dora.start, limit=2 caps handlers.
            let querier = Arc::new(querier);
            let mut query_tasks = Vec::new();
            for _ in 0..4 {
                let querier = querier.clone();
                query_tasks.push(tokio::spawn(async move {
                    let req = PowerCommandRequest {
                        protocol_version: POWER_PROTOCOL_VERSION,
                        request_id: Uuid::new_v4().to_string(),
                        entity_id: "rover-kiwi".into(),
                        reason: None,
                        action: PowerAction::Wake,
                    };
                    let _ = querier
                        .get()
                        .payload(serde_json::to_vec(&req).unwrap())
                        .await;
                }));
            }

            let _ = entered_rx.wait_for(|&entered| entered).await;
            let _ = active_rx.wait_for(|&count| count >= 2).await;
            // Confirm no 3rd handler is admitted while the first two remain blocked.
            assert!(
                tokio::time::timeout(
                    Duration::from_millis(80),
                    active_rx.wait_for(|&count| count > 2),
                )
                .await
                .is_err(),
                "semaphore must cap concurrent query handlers at 2, observed {}",
                *active_rx.borrow()
            );
            assert_eq!(
                *active_rx.borrow(),
                2,
                "semaphore must cap concurrent query handlers at 2"
            );

            // Shutdown must abort blocked handlers immediately and not leak actor clones.
            let _ = shutdown_tx.send(true);
            tokio::time::timeout(Duration::from_millis(300), cmd_task)
                .await
                .expect("queryable shutdown must not stall behind blocked handlers")
                .unwrap();

            drop(actor);
            release_tx.send_replace(true);
            tokio::time::timeout(Duration::from_millis(300), actor_join)
                .await
                .expect("actor must exit cleanly once queryable aborts handlers")
                .unwrap();

            for qt in query_tasks {
                let _ = qt.await;
            }
            drop(querier);
            let _ = rover_session.close().await;
            let _ = orch_session.close().await;
        })
        .await
        .expect("queryable concurrency/shutdown test timed out");
    }
}
