use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use eyre::{eyre, WrapErr};
use robo_rover_lib::types::{
    CycleClipDoneRequest, PowerCommandReply, PowerCommandRequest, PowerMode, PowerReasonCode,
    PowerStateSnapshot,
};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

pub const DEFAULT_POWER_SERVICE_URL: &str = "http://127.0.0.1:3031";
pub const POWER_STATE_TIMEOUT: Duration = Duration::from_secs(5);
/// Must stay >= 180 s to cover worst-case mid-cycle Wake (~168 s).
pub const POWER_CMD_TIMEOUT: Duration = Duration::from_secs(185);
pub const POWER_CYCLE_DONE_TIMEOUT: Duration = Duration::from_secs(10);
pub const SSE_RECONNECT_INITIAL: Duration = Duration::from_secs(1);
pub const SSE_RECONNECT_MAX: Duration = Duration::from_secs(10);
const SSE_BUFFER_LIMIT_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone)]
pub struct PowerStateTransition {
    pub previous_mode: Option<PowerMode>,
    pub snapshot: PowerStateSnapshot,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandRejectedPayload {
    pub command: String,
    pub entity_id: String,
    pub reason_code: PowerReasonCode,
    pub detail: String,
}

/// RAII drop guard keeping `pre_stopping` active until the 5-step pre-stop exits or finishes.
pub struct PreStoppingGuard {
    power_client: Arc<PowerClient>,
    entity_id: String,
}

impl PreStoppingGuard {
    pub fn try_acquire(
        power_client: Arc<PowerClient>,
        entity_id: impl Into<String>,
    ) -> Option<Self> {
        let entity_id = entity_id.into();
        let inserted = power_client
            .pre_stopping_entities
            .write()
            .ok()?
            .insert(entity_id.clone());
        inserted.then(|| Self {
            power_client,
            entity_id,
        })
    }
}

impl Drop for PreStoppingGuard {
    fn drop(&mut self) {
        self.power_client.set_pre_stopping(&self.entity_id, false);
    }
}

pub struct PowerClient {
    http: reqwest::Client,
    base_url: String,
    states: Arc<RwLock<HashMap<String, PowerStateSnapshot>>>,
    pre_stopping_entities: Arc<RwLock<HashSet<String>>>,
    transition_tx: RwLock<Option<mpsc::UnboundedSender<PowerStateTransition>>>,
    cmd_timeout: Duration,
}

impl PowerClient {
    pub fn from_env() -> Self {
        let base_url = std::env::var("POWER_SERVICE_URL")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| DEFAULT_POWER_SERVICE_URL.to_string());
        Self::with_base_url(base_url)
    }

    pub fn with_base_url(base_url: impl Into<String>) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(POWER_STATE_TIMEOUT)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            http,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            states: Arc::new(RwLock::new(HashMap::new())),
            pre_stopping_entities: Arc::new(RwLock::new(HashSet::new())),
            transition_tx: RwLock::new(None),
            cmd_timeout: POWER_CMD_TIMEOUT,
        }
    }

    pub fn set_transition_sender(&self, tx: mpsc::UnboundedSender<PowerStateTransition>) {
        if let Ok(mut guard) = self.transition_tx.write() {
            *guard = Some(tx);
        }
    }

    #[cfg(test)]
    pub fn cmd_timeout(&self) -> Duration {
        self.cmd_timeout
    }

    pub fn set_pre_stopping(&self, entity_id: &str, active: bool) {
        if let Ok(mut guard) = self.pre_stopping_entities.write() {
            if active {
                guard.insert(entity_id.to_owned());
            } else {
                guard.remove(entity_id);
            }
        }
    }

    pub fn is_pre_stopping(&self, entity_id: &str) -> bool {
        self.pre_stopping_entities
            .read()
            .is_ok_and(|guard| guard.contains(entity_id))
    }

    pub fn cached_snapshots(&self) -> Vec<PowerStateSnapshot> {
        let mut snapshots: Vec<PowerStateSnapshot> = self
            .states
            .read()
            .map(|guard| guard.values().cloned().collect())
            .unwrap_or_default();
        snapshots.sort_by(|a, b| a.entity_id.cmp(&b.entity_id));
        snapshots
    }

    pub fn cached_snapshot(&self, entity_id: &str) -> Option<PowerStateSnapshot> {
        self.states
            .read()
            .ok()
            .and_then(|guard| guard.get(entity_id).cloned())
    }

    pub fn cached_mode(&self, entity_id: &str) -> Option<PowerMode> {
        self.states
            .read()
            .ok()
            .and_then(|guard| guard.get(entity_id).map(|snap| snap.mode))
    }

    /// Atomically apply a validated snapshot if monotonic (`boot_id` changed or `updated_at_ms >= existing`)
    /// and emit a `PowerStateTransition` in FIFO order while holding the `states` write guard.
    pub fn apply_snapshot(&self, snapshot: PowerStateSnapshot) -> bool {
        let sender = self
            .transition_tx
            .read()
            .ok()
            .and_then(|guard| guard.clone());
        let Ok(mut guard) = self.states.write() else {
            return false;
        };
        if let Some(existing) = guard.get(&snapshot.entity_id) {
            if existing.boot_id == snapshot.boot_id
                && snapshot.updated_at_ms < existing.updated_at_ms
            {
                debug!(
                    entity_id = %snapshot.entity_id,
                    existing_updated_at_ms = existing.updated_at_ms,
                    incoming_updated_at_ms = snapshot.updated_at_ms,
                    "ignoring stale power state snapshot"
                );
                return false;
            }
        }
        let previous = guard.insert(snapshot.entity_id.clone(), snapshot.clone());
        let previous_mode = previous.as_ref().map(|prev| prev.mode);
        let previous_active_cycle_id = previous
            .as_ref()
            .and_then(|prev| prev.active_cycle_id.as_deref());
        let changed = previous_mode != Some(snapshot.mode)
            || previous_active_cycle_id != snapshot.active_cycle_id.as_deref();
        if changed {
            if let Some(tx) = sender {
                let _ = tx.send(PowerStateTransition {
                    previous_mode,
                    snapshot,
                });
            }
        }
        true
    }

    pub fn is_rover_command_blocked(
        mode: PowerMode,
        pre_stopping: bool,
    ) -> Option<PowerReasonCode> {
        if pre_stopping {
            return Some(PowerReasonCode::BusyTransition);
        }
        match mode {
            PowerMode::Standby
            | PowerMode::CycleClip
            | PowerMode::Waking
            | PowerMode::Unreachable => Some(PowerReasonCode::RoverInStandby),
            PowerMode::LightSleep => Some(PowerReasonCode::RoverInLightSleep),
            PowerMode::Active | PowerMode::Error => None,
        }
    }

    pub fn check_command_allowed(&self, entity_id: &str) -> Result<(), PowerReasonCode> {
        let pre_stopping = self.is_pre_stopping(entity_id);
        if pre_stopping {
            return Err(PowerReasonCode::BusyTransition);
        }
        let Some(mode) = self.cached_mode(entity_id) else {
            return Ok(());
        };
        match Self::is_rover_command_blocked(mode, false) {
            Some(code) => Err(code),
            None => Ok(()),
        }
    }

    /// Light Sleep keeps scheduled recordings allowed; Standby/CycleClip/Waking/pre_stopping reject.
    pub fn is_standby_for_schedule(&self, entity_id: &str) -> bool {
        if self.is_pre_stopping(entity_id) {
            return true;
        }
        matches!(
            self.cached_mode(entity_id),
            Some(PowerMode::Standby | PowerMode::CycleClip | PowerMode::Waking)
        )
    }

    pub async fn fetch_states(&self) -> eyre::Result<Vec<PowerStateSnapshot>> {
        let url = format!("{}/v1/power/state", self.base_url);
        let resp = self
            .http
            .get(&url)
            .timeout(POWER_STATE_TIMEOUT)
            .send()
            .await
            .wrap_err("GET /v1/power/state failed")?;
        if !resp.status().is_success() {
            return Err(eyre!("GET /v1/power/state returned HTTP {}", resp.status()));
        }
        let snapshots: Vec<PowerStateSnapshot> = resp
            .json()
            .await
            .wrap_err("invalid PowerStateSnapshot list JSON")?;
        for snap in &snapshots {
            if let Err(err) = snap.validate() {
                warn!(entity_id = %snap.entity_id, %err, "ignoring invalid power state snapshot");
                continue;
            }
            self.apply_snapshot(snap.clone());
        }
        Ok(snapshots)
    }

    pub async fn send_command(&self, req: &PowerCommandRequest) -> eyre::Result<PowerCommandReply> {
        let url = format!("{}/v1/power/cmd", self.base_url);
        let resp = self
            .http
            .post(&url)
            .timeout(self.cmd_timeout)
            .json(req)
            .send()
            .await
            .wrap_err("POST /v1/power/cmd failed")?;
        let status = resp.status();
        let body = resp
            .bytes()
            .await
            .wrap_err("failed reading POST /v1/power/cmd body")?;
        if let Ok(reply) = serde_json::from_slice::<PowerCommandReply>(&body) {
            if let Some(snap) = &reply.snapshot {
                if snap.validate().is_ok() {
                    self.apply_snapshot(snap.clone());
                }
            }
            return Ok(reply);
        }
        Err(eyre!(
            "POST /v1/power/cmd returned HTTP {status} with unparseable body"
        ))
    }

    pub async fn notify_cycle_done(
        &self,
        req: &CycleClipDoneRequest,
    ) -> eyre::Result<PowerCommandReply> {
        let url = format!("{}/v1/power/cycle-done", self.base_url);
        let resp = self
            .http
            .post(&url)
            .timeout(POWER_CYCLE_DONE_TIMEOUT)
            .json(req)
            .send()
            .await
            .wrap_err("POST /v1/power/cycle-done failed")?;
        let status = resp.status();
        let body = resp
            .bytes()
            .await
            .wrap_err("failed reading POST /v1/power/cycle-done body")?;
        if let Ok(reply) = serde_json::from_slice::<PowerCommandReply>(&body) {
            if let Some(snap) = &reply.snapshot {
                if snap.validate().is_ok() {
                    self.apply_snapshot(snap.clone());
                }
            }
            return Ok(reply);
        }
        Err(eyre!(
            "POST /v1/power/cycle-done returned HTTP {status} with unparseable body"
        ))
    }

    pub fn spawn_power_event_listener(
        self: Arc<Self>,
        transition_tx: mpsc::UnboundedSender<PowerStateTransition>,
        on_snapshot: Arc<dyn Fn(&PowerStateSnapshot) + Send + Sync>,
    ) -> JoinHandle<()> {
        self.set_transition_sender(transition_tx);
        tokio::spawn(async move {
            let mut backoff = SSE_RECONNECT_INITIAL;
            let url = format!("{}/v1/power/events", self.base_url);
            loop {
                debug!(%url, "connecting to power_service SSE");
                match self.http.get(&url).send().await {
                    Ok(mut resp) if resp.status().is_success() => {
                        info!(%url, "connected to power_service SSE");
                        backoff = SSE_RECONNECT_INITIAL;
                        let mut buf = String::new();
                        loop {
                            match resp.chunk().await {
                                Ok(Some(chunk)) => {
                                    buf.push_str(&String::from_utf8_lossy(&chunk));
                                    if buf.len() > SSE_BUFFER_LIMIT_BYTES {
                                        warn!(
                                            "power_service SSE buffer exceeded limit; reconnecting"
                                        );
                                        break;
                                    }
                                    while let Some(snap) = take_next_sse_snapshot(&mut buf) {
                                        if let Err(err) = snap.validate() {
                                            warn!(%err, "ignoring invalid SSE power_state snapshot");
                                            continue;
                                        }
                                        if self.apply_snapshot(snap.clone()) {
                                            on_snapshot(&snap);
                                        }
                                    }
                                }
                                Ok(None) => {
                                    warn!("power_service SSE stream ended; reconnecting");
                                    break;
                                }
                                Err(err) => {
                                    warn!(%err, "power_service SSE read error; reconnecting");
                                    break;
                                }
                            }
                        }
                    }
                    Ok(resp) => {
                        warn!(status = %resp.status(), "power_service SSE rejected connection");
                    }
                    Err(err) => {
                        debug!(%err, "power_service SSE unavailable");
                    }
                }
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(SSE_RECONNECT_MAX);
            }
        })
    }
}

pub fn reason_code_detail(code: PowerReasonCode) -> &'static str {
    match code {
        PowerReasonCode::BusyTransition => "rover power transition in progress",
        PowerReasonCode::RoverInStandby => "rover is in standby",
        PowerReasonCode::RoverInLightSleep => "rover is in light sleep",
        PowerReasonCode::NotSelectedRover => "Only the currently selected rover is supported",
        PowerReasonCode::InvalidRequest => "invalid power command request",
        PowerReasonCode::InvalidEntity => "unknown rover entity",
        PowerReasonCode::InvalidInterval => "invalid standby cycle interval",
        PowerReasonCode::AlreadyInState => "rover already in requested power state",
        PowerReasonCode::RoverUnreachable => "rover unreachable",
        PowerReasonCode::DoraCliError => "power service error",
        PowerReasonCode::Timeout => "power command timed out",
    }
}

fn take_next_sse_snapshot(buf: &mut String) -> Option<PowerStateSnapshot> {
    let normalized = if buf.contains('\r') {
        *buf = buf.replace("\r\n", "\n");
        buf.as_str()
    } else {
        buf.as_str()
    };
    let mut search_from = 0usize;
    while let Some(rel_idx) = normalized[search_from..].find("\n\n") {
        let end = search_from + rel_idx;
        let block = normalized[search_from..end].to_string();
        search_from = end + 2;

        let mut event_name: Option<String> = None;
        let mut data_lines = Vec::new();
        for line in block.lines() {
            if line.starts_with(':') {
                continue;
            }
            if let Some(v) = line.strip_prefix("event:") {
                event_name = Some(v.trim().to_string());
            } else if let Some(v) = line.strip_prefix("data:") {
                data_lines.push(v.trim_start().to_string());
            }
        }

        let is_power_event = matches!(event_name.as_deref(), Some("power_state") | None);
        if is_power_event && !data_lines.is_empty() {
            let json = data_lines.join("\n");
            match serde_json::from_str::<PowerStateSnapshot>(&json) {
                Ok(snap) => {
                    buf.drain(..search_from);
                    return Some(snap);
                }
                Err(err) => {
                    warn!(%err, "failed to parse SSE power_state payload");
                    continue;
                }
            }
        }
    }
    if search_from > 0 {
        buf.drain(..search_from);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::extract::State;
    use axum::http::header;
    use axum::response::IntoResponse;
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use robo_rover_lib::types::{
        PowerAction, PowerReason, PowerRole, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
        POWER_PROTOCOL_VERSION,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::AsyncWriteExt;
    use tokio::sync::broadcast;
    use tokio_util::io::ReaderStream;
    use uuid::Uuid;

    fn sample_snapshot(entity: &str, mode: PowerMode) -> PowerStateSnapshot {
        PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: entity.to_string(),
            role: PowerRole::Orchestra,
            mode,
            reason: PowerReason::Manual,
            cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: None,
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: 1_720_000_000_000,
            boot_id: None,
        }
    }

    #[derive(Clone)]
    struct MockServerState {
        snapshot: Arc<RwLock<PowerStateSnapshot>>,
        sse_tx: broadcast::Sender<PowerStateSnapshot>,
        sse_connects: Arc<AtomicUsize>,
        last_cycle_done: Arc<RwLock<Option<CycleClipDoneRequest>>>,
    }

    async fn mock_get_state(State(st): State<MockServerState>) -> Json<Vec<PowerStateSnapshot>> {
        Json(vec![st.snapshot.read().unwrap().clone()])
    }

    async fn mock_post_cmd(
        State(st): State<MockServerState>,
        Json(req): Json<PowerCommandRequest>,
    ) -> Json<PowerCommandReply> {
        let mut snap = st.snapshot.read().unwrap().clone();
        snap.mode = match req.action {
            PowerAction::SetLightSleep => PowerMode::LightSleep,
            PowerAction::SetStandby { .. } => PowerMode::Standby,
            PowerAction::Wake => PowerMode::Active,
            _ => snap.mode,
        };
        *st.snapshot.write().unwrap() = snap.clone();
        let _ = st.sse_tx.send(snap.clone());
        Json(PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: req.request_id,
            accepted: true,
            reason_code: None,
            detail: None,
            snapshot: Some(snap),
        })
    }

    async fn mock_post_cycle_done(
        State(st): State<MockServerState>,
        Json(req): Json<CycleClipDoneRequest>,
    ) -> Json<PowerCommandReply> {
        *st.last_cycle_done.write().unwrap() = Some(req.clone());
        let snap = st.snapshot.read().unwrap().clone();
        Json(PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: req.request_id,
            accepted: true,
            reason_code: None,
            detail: None,
            snapshot: Some(snap),
        })
    }

    async fn mock_sse(State(st): State<MockServerState>) -> impl IntoResponse {
        let attempt = st.sse_connects.fetch_add(1, Ordering::SeqCst);
        let initial = st.snapshot.read().unwrap().clone();
        let mut rx = st.sse_tx.subscribe();
        let (read_half, mut write_half) = tokio::io::duplex(4096);
        tokio::spawn(async move {
            let line = format!(
                "event: power_state\ndata: {}\n\n",
                serde_json::to_string(&initial).unwrap()
            );
            if write_half.write_all(line.as_bytes()).await.is_err() {
                return;
            }
            // First connection drops immediately after first event to test reconnect.
            if attempt == 0 {
                return;
            }
            while let Ok(snap) = rx.recv().await {
                let line = format!(
                    "event: power_state\ndata: {}\n\n",
                    serde_json::to_string(&snap).unwrap()
                );
                if write_half.write_all(line.as_bytes()).await.is_err() {
                    break;
                }
            }
        });
        (
            [(header::CONTENT_TYPE, "text/event-stream")],
            Body::from_stream(ReaderStream::new(read_half)),
        )
    }

    #[test]
    fn blocking_matrix_and_pre_stopping_guard_behave_as_specified() {
        assert_eq!(
            PowerClient::is_rover_command_blocked(PowerMode::Active, false),
            None
        );
        assert_eq!(
            PowerClient::is_rover_command_blocked(PowerMode::Error, false),
            None
        );
        assert_eq!(
            PowerClient::is_rover_command_blocked(PowerMode::LightSleep, false),
            Some(PowerReasonCode::RoverInLightSleep)
        );
        for mode in [
            PowerMode::Standby,
            PowerMode::CycleClip,
            PowerMode::Waking,
            PowerMode::Unreachable,
        ] {
            assert_eq!(
                PowerClient::is_rover_command_blocked(mode, false),
                Some(PowerReasonCode::RoverInStandby)
            );
        }
        for mode in [
            PowerMode::Active,
            PowerMode::LightSleep,
            PowerMode::Standby,
            PowerMode::CycleClip,
            PowerMode::Waking,
            PowerMode::Unreachable,
            PowerMode::Error,
        ] {
            assert_eq!(
                PowerClient::is_rover_command_blocked(mode, true),
                Some(PowerReasonCode::BusyTransition)
            );
        }

        let client = Arc::new(PowerClient::with_base_url("http://127.0.0.1:3031"));
        assert!(client.cmd_timeout() >= Duration::from_secs(180));
        assert!(client.check_command_allowed("rover-kiwi").is_ok());

        {
            let guard = PreStoppingGuard::try_acquire(client.clone(), "rover-kiwi")
                .expect("first guard acquires");
            assert!(PreStoppingGuard::try_acquire(client.clone(), "rover-kiwi").is_none());
            assert_eq!(
                client.check_command_allowed("rover-kiwi"),
                Err(PowerReasonCode::BusyTransition)
            );
            assert!(client.is_standby_for_schedule("rover-kiwi"));
            drop(guard);
        }
        assert!(!client.is_pre_stopping("rover-kiwi"));
        assert!(client.check_command_allowed("rover-kiwi").is_ok());

        // LightSleep allows scheduled recordings while blocking manual commands.
        assert!(client.apply_snapshot(sample_snapshot("rover-kiwi", PowerMode::LightSleep)));
        assert_eq!(
            client.check_command_allowed("rover-kiwi"),
            Err(PowerReasonCode::RoverInLightSleep)
        );
        assert!(!client.is_standby_for_schedule("rover-kiwi"));

        assert!(client.apply_snapshot(sample_snapshot("rover-kiwi", PowerMode::Standby)));
        assert!(client.is_standby_for_schedule("rover-kiwi"));
    }

    #[tokio::test]
    async fn http_endpoints_and_sse_reconnect_update_cache_and_emit_transitions() {
        let (sse_tx, _) = broadcast::channel(16);
        let state = MockServerState {
            snapshot: Arc::new(RwLock::new(sample_snapshot(
                "rover-kiwi",
                PowerMode::Active,
            ))),
            sse_tx,
            sse_connects: Arc::new(AtomicUsize::new(0)),
            last_cycle_done: Arc::new(RwLock::new(None)),
        };

        let app = Router::new()
            .route("/v1/power/state", get(mock_get_state))
            .route("/v1/power/cmd", post(mock_post_cmd))
            .route("/v1/power/cycle-done", post(mock_post_cycle_done))
            .route("/v1/power/events", get(mock_sse))
            .with_state(state.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_handle = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let client = Arc::new(PowerClient::with_base_url(format!("http://{addr}")));
        let states = client.fetch_states().await.unwrap();
        assert_eq!(states.len(), 1);
        assert_eq!(client.cached_mode("rover-kiwi"), Some(PowerMode::Active));

        let (tx, mut rx) = mpsc::unbounded_channel();
        let seen_broadcasts = Arc::new(AtomicUsize::new(0));
        let seen_clone = seen_broadcasts.clone();
        let sse_handle = client.clone().spawn_power_event_listener(
            tx,
            Arc::new(move |_snap| {
                seen_clone.fetch_add(1, Ordering::SeqCst);
            }),
        );

        // Initial SSE snapshot matches already-fetched Active state: broadcasts without duplicate transition.
        tokio::time::timeout(Duration::from_secs(2), async {
            while seen_broadcasts.load(Ordering::SeqCst) < 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("initial SSE event must broadcast");

        // Wait for reconnect attempt (>= 1s backoff).
        tokio::time::timeout(Duration::from_secs(3), async {
            while seen_broadcasts.load(Ordering::SeqCst) < 2
                || state.sse_connects.load(Ordering::SeqCst) < 2
            {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("SSE reconnect must deliver second Active snapshot");
        assert!(rx.try_recv().is_err());

        let reply = client
            .send_command(&PowerCommandRequest {
                protocol_version: POWER_PROTOCOL_VERSION,
                request_id: Uuid::new_v4().to_string(),
                entity_id: "rover-kiwi".into(),
                reason: Some(PowerReason::Manual),
                action: PowerAction::SetStandby {
                    cycle_interval_s: None,
                },
            })
            .await
            .unwrap();
        assert!(reply.accepted);
        assert_eq!(client.cached_mode("rover-kiwi"), Some(PowerMode::Standby));

        let transition = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(transition.previous_mode, Some(PowerMode::Active));
        assert_eq!(transition.snapshot.mode, PowerMode::Standby);
        tokio::time::timeout(Duration::from_secs(2), async {
            while seen_broadcasts.load(Ordering::SeqCst) < 3 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("SSE must broadcast Standby snapshot");
        assert!(rx.try_recv().is_err());

        let done_reply = client
            .notify_cycle_done(&CycleClipDoneRequest {
                protocol_version: POWER_PROTOCOL_VERSION,
                request_id: Uuid::new_v4().to_string(),
                entity_id: "rover-kiwi".into(),
                cycle_id: "cycle-1".into(),
                recording_id: None,
                succeeded: true,
                detail: None,
            })
            .await
            .unwrap();
        assert!(done_reply.accepted);
        assert_eq!(
            state
                .last_cycle_done
                .read()
                .unwrap()
                .as_ref()
                .unwrap()
                .cycle_id,
            "cycle-1"
        );

        sse_handle.abort();
        server_handle.abort();
    }

    #[test]
    fn apply_snapshot_enforces_boot_id_and_updated_at_monotonicity() {
        let client = PowerClient::with_base_url("http://127.0.0.1:3031");
        let (tx, mut rx) = mpsc::unbounded_channel();
        client.set_transition_sender(tx);

        let boot_1 = Uuid::new_v4().to_string();
        let boot_2 = Uuid::new_v4().to_string();

        let mut initial = sample_snapshot("rover-kiwi", PowerMode::Standby);
        initial.boot_id = Some(boot_1.clone());
        initial.updated_at_ms = 2_000;
        assert!(client.apply_snapshot(initial));
        let first_tx = rx.try_recv().expect("initial snapshot emits transition");
        assert_eq!(first_tx.previous_mode, None);
        assert_eq!(first_tx.snapshot.mode, PowerMode::Standby);

        // Stale snapshot (same boot_id, older updated_at_ms) must be rejected.
        let mut stale = sample_snapshot("rover-kiwi", PowerMode::Active);
        stale.boot_id = Some(boot_1.clone());
        stale.updated_at_ms = 1_999;
        assert!(!client.apply_snapshot(stale));
        assert_eq!(client.cached_mode("rover-kiwi"), Some(PowerMode::Standby));
        assert_eq!(
            client.cached_snapshot("rover-kiwi").unwrap().updated_at_ms,
            2_000
        );
        assert!(rx.try_recv().is_err());

        // Equal updated_at_ms on same boot_id is accepted.
        let mut equal_ts = sample_snapshot("rover-kiwi", PowerMode::Active);
        equal_ts.boot_id = Some(boot_1.clone());
        equal_ts.updated_at_ms = 2_000;
        assert!(client.apply_snapshot(equal_ts));
        assert_eq!(client.cached_mode("rover-kiwi"), Some(PowerMode::Active));
        let second_tx = rx.try_recv().expect("mode change emits transition");
        assert_eq!(second_tx.previous_mode, Some(PowerMode::Standby));
        assert_eq!(second_tx.snapshot.mode, PowerMode::Active);

        // Newer updated_at_ms on same boot_id is accepted; same mode + same active_cycle_id emits no transition.
        let mut newer_same_mode = sample_snapshot("rover-kiwi", PowerMode::Active);
        newer_same_mode.boot_id = Some(boot_1);
        newer_same_mode.updated_at_ms = 2_500;
        assert!(client.apply_snapshot(newer_same_mode));
        assert_eq!(
            client.cached_snapshot("rover-kiwi").unwrap().updated_at_ms,
            2_500
        );
        assert!(rx.try_recv().is_err());

        // Different boot_id is accepted even with older updated_at_ms.
        let mut new_boot = sample_snapshot("rover-kiwi", PowerMode::LightSleep);
        new_boot.boot_id = Some(boot_2.clone());
        new_boot.updated_at_ms = 500;
        assert!(client.apply_snapshot(new_boot));
        let cached = client.cached_snapshot("rover-kiwi").unwrap();
        assert_eq!(cached.mode, PowerMode::LightSleep);
        assert_eq!(cached.boot_id.as_deref(), Some(boot_2.as_str()));
        assert_eq!(cached.updated_at_ms, 500);
        let third_tx = rx
            .try_recv()
            .expect("new boot mode change emits transition");
        assert_eq!(third_tx.previous_mode, Some(PowerMode::Active));
        assert_eq!(third_tx.snapshot.mode, PowerMode::LightSleep);
    }

    #[tokio::test]
    async fn wake_http_reply_before_sse_emits_single_transition() {
        let (sse_tx, _) = broadcast::channel(16);
        let boot_id = Uuid::new_v4().to_string();
        let mut standby = sample_snapshot("rover-kiwi", PowerMode::Standby);
        standby.boot_id = Some(boot_id.clone());
        standby.updated_at_ms = 1_000;

        let shared_snap = Arc::new(RwLock::new(standby.clone()));
        let app = Router::new()
            .route(
                "/v1/power/cmd",
                post({
                    let shared_snap = shared_snap.clone();
                    let sse_tx = sse_tx.clone();
                    move |Json(req): Json<PowerCommandRequest>| {
                        let shared_snap = shared_snap.clone();
                        let sse_tx = sse_tx.clone();
                        async move {
                            let mut active = shared_snap.read().unwrap().clone();
                            active.mode = PowerMode::Active;
                            active.updated_at_ms = 2_000;
                            *shared_snap.write().unwrap() = active.clone();
                            // Delay SSE delivery so HTTP reply arrives first.
                            tokio::spawn(async move {
                                tokio::time::sleep(Duration::from_millis(50)).await;
                                let _ = sse_tx.send(active);
                            });
                            let snap = shared_snap.read().unwrap().clone();
                            Json(PowerCommandReply {
                                protocol_version: POWER_PROTOCOL_VERSION,
                                request_id: req.request_id,
                                accepted: true,
                                reason_code: None,
                                detail: None,
                                snapshot: Some(snap),
                            })
                        }
                    }
                }),
            )
            .route(
                "/v1/power/events",
                get({
                    let sse_tx = sse_tx.clone();
                    move || {
                        let mut rx = sse_tx.subscribe();
                        async move {
                            let (read_half, mut write_half) = tokio::io::duplex(4096);
                            tokio::spawn(async move {
                                while let Ok(snap) = rx.recv().await {
                                    let line = format!(
                                        "event: power_state\ndata: {}\n\n",
                                        serde_json::to_string(&snap).unwrap()
                                    );
                                    if write_half.write_all(line.as_bytes()).await.is_err() {
                                        break;
                                    }
                                }
                            });
                            (
                                [(header::CONTENT_TYPE, "text/event-stream")],
                                Body::from_stream(ReaderStream::new(read_half)),
                            )
                        }
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_handle = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let client = Arc::new(PowerClient::with_base_url(format!("http://{addr}")));
        let (tx, mut rx) = mpsc::unbounded_channel();
        let seen_sse = Arc::new(AtomicUsize::new(0));
        let seen_sse_clone = seen_sse.clone();
        let sse_handle = client.clone().spawn_power_event_listener(
            tx,
            Arc::new(move |_| {
                seen_sse_clone.fetch_add(1, Ordering::SeqCst);
            }),
        );

        assert!(client.apply_snapshot(standby));
        let initial_tx = rx.recv().await.unwrap();
        assert_eq!(initial_tx.snapshot.mode, PowerMode::Standby);

        // Wait briefly for SSE subscription to attach before Wake.
        tokio::time::sleep(Duration::from_millis(30)).await;

        let reply = client
            .send_command(&PowerCommandRequest {
                protocol_version: POWER_PROTOCOL_VERSION,
                request_id: Uuid::new_v4().to_string(),
                entity_id: "rover-kiwi".into(),
                reason: Some(PowerReason::Manual),
                action: PowerAction::Wake,
            })
            .await
            .unwrap();
        assert!(reply.accepted);
        assert_eq!(client.cached_mode("rover-kiwi"), Some(PowerMode::Active));

        // Transition emitted immediately from HTTP reply with previous_mode = Some(Standby).
        let wake_tx = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(wake_tx.previous_mode, Some(PowerMode::Standby));
        assert_eq!(wake_tx.snapshot.mode, PowerMode::Active);

        // Wait for delayed SSE Active snapshot to arrive and be observed by on_snapshot.
        tokio::time::timeout(Duration::from_secs(2), async {
            while seen_sse.load(Ordering::SeqCst) < 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("delayed SSE Active snapshot must arrive");

        // Duplicate SSE Active event must NOT emit a second PowerStateTransition.
        assert!(rx.try_recv().is_err());

        sse_handle.abort();
        server_handle.abort();
    }

    #[test]
    fn take_next_sse_snapshot_recovers_after_malformed_block_in_same_chunk() {
        let valid = sample_snapshot("rover-kiwi", PowerMode::CycleClip);
        let valid_json = serde_json::to_string(&valid).unwrap();
        let mut buf = format!(
            ":keepalive\n\nevent: power_state\ndata: {{malformed json\n\nevent: power_state\ndata: {valid_json}\n\nevent: power_state\ndata: {{\"partial\""
        );

        let parsed = take_next_sse_snapshot(&mut buf)
            .expect("trailing valid event in same chunk must parse immediately");
        assert_eq!(parsed.entity_id, "rover-kiwi");
        assert_eq!(parsed.mode, PowerMode::CycleClip);
        assert_eq!(buf, "event: power_state\ndata: {\"partial\"");
        assert!(take_next_sse_snapshot(&mut buf).is_none());
    }

    #[test]
    fn apply_snapshot_concurrent_updates_preserve_fifo_transition_ordering() {
        let boot_id = Uuid::new_v4().to_string();
        for round in 0..200u64 {
            let client = Arc::new(PowerClient::with_base_url("http://127.0.0.1:3031"));
            let (tx, mut rx) = mpsc::unbounded_channel();
            client.set_transition_sender(tx);

            let base_ts = (round + 1) * 10;
            let mut initial = sample_snapshot("rover-kiwi", PowerMode::Active);
            initial.boot_id = Some(boot_id.clone());
            initial.updated_at_ms = base_ts;
            assert!(client.apply_snapshot(initial));
            let _ = rx.try_recv().unwrap();

            let mut s1 = sample_snapshot("rover-kiwi", PowerMode::Standby);
            s1.boot_id = Some(boot_id.clone());
            s1.updated_at_ms = base_ts + 1;

            let mut s2 = sample_snapshot("rover-kiwi", PowerMode::LightSleep);
            s2.boot_id = Some(boot_id.clone());
            s2.updated_at_ms = base_ts + 2;

            let barrier = Arc::new(std::sync::Barrier::new(2));
            let c1 = client.clone();
            let b1 = barrier.clone();
            let t1 = std::thread::spawn(move || {
                b1.wait();
                c1.apply_snapshot(s1);
            });
            let c2 = client.clone();
            let b2 = barrier.clone();
            let t2 = std::thread::spawn(move || {
                b2.wait();
                c2.apply_snapshot(s2);
            });
            t1.join().unwrap();
            t2.join().unwrap();

            let mut transitions = Vec::new();
            while let Ok(tr) = rx.try_recv() {
                transitions.push(tr);
            }
            assert!(!transitions.is_empty());
            assert_eq!(transitions[0].previous_mode, Some(PowerMode::Active));
            for pair in transitions.windows(2) {
                assert_eq!(pair[1].previous_mode, Some(pair[0].snapshot.mode));
                assert!(pair[0].snapshot.updated_at_ms < pair[1].snapshot.updated_at_ms);
            }
        }
    }
}
