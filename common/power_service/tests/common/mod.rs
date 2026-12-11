#![allow(dead_code)]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use power_service::config::PowerConfig;
use power_service::dora_ctl::mock::MockDoraCtl;
use power_service::dora_ctl::{DataflowEntry, DoraCtl};
use power_service::http_server::HealthResponse;
use power_service::orchestra_runner::{OrchestraRunnerOptions, OrchestraService};
use power_service::pruner::RecordingOutPruner;
use power_service::rover_runner::{RoverRunnerOptions, RoverService};
use power_service::state_machine::SystemClock;
use robo_rover_lib::types::{
    CycleClipDoneRequest, PowerAction, PowerCommandReply, PowerCommandRequest, PowerMode,
    PowerRole, PowerStateSnapshot, DEFAULT_CYCLE_CLIP_SECONDS, POWER_PROTOCOL_VERSION,
};
use tempfile::TempDir;
use tokio::sync::{oneshot, Mutex as AsyncMutex};
use uuid::Uuid;

pub async fn run_bounded<F>(name: &str, timeout: Duration, fut: F)
where
    F: std::future::Future<Output = ()>,
{
    tokio::time::timeout(timeout, fut)
        .await
        .unwrap_or_else(|_| panic!("{name} timed out after {timeout:?}"));
}

pub fn pick_ephemeral_port() -> u16 {
    use std::sync::atomic::{AtomicU16, Ordering};
    // Allocate from 20000..30000 (below Linux's 32768..60999 ip_local_port_range) with a
    // process-wide atomic cursor so neither parallel tests nor OS ephemeral sockets
    // (reqwest, axum :0, Zenoh client connections) can steal a port between probe and bind
    // or during Orchestra restart windows (scenario_5/6).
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

pub fn orchestra_config(dir: &TempDir, zenoh_port: u16) -> PowerConfig {
    PowerConfig {
        role: PowerRole::Orchestra,
        entity_id: "orchestra".to_string(),
        managed_rovers: vec!["rover-kiwi".to_string()],
        dataflow_name: "orchestra".to_string(),
        dataflow_yaml: PathBuf::from("orchestra/orchestra-dataflow.yml"),
        state_file: dir.path().join("orch-state.json"),
        http_port: 0,
        zenoh_listen: Some(format!("tcp/127.0.0.1:{zenoh_port}")),
        zenoh_connect: None,
        manage_daemon: false,
        prune_script: PathBuf::from("scripts/prune-dora-out.sh"),
        dora_out_dir: dir.path().join("orch-out"),
        prune_keep: 10,
        cycle_clip_seconds: DEFAULT_CYCLE_CLIP_SECONDS,
        partition_wake_secs: 1800,
        dora_bin: PathBuf::from("dora"),
        dora_coordinator_port: None,
    }
}

pub fn rover_config(dir: &TempDir, zenoh_port: u16, partition_wake_secs: u64) -> PowerConfig {
    PowerConfig {
        role: PowerRole::Rover,
        entity_id: "rover-kiwi".to_string(),
        managed_rovers: vec!["rover-kiwi".to_string()],
        dataflow_name: "rover-kiwi".to_string(),
        dataflow_yaml: PathBuf::from("rover-kiwi/rover-kiwi-dataflow.yml"),
        state_file: dir.path().join("rover-state.json"),
        http_port: 0,
        zenoh_listen: None,
        zenoh_connect: Some(format!("tcp/127.0.0.1:{zenoh_port}")),
        manage_daemon: false,
        prune_script: PathBuf::from("scripts/prune-dora-out.sh"),
        dora_out_dir: dir.path().join("rover-out"),
        prune_keep: 10,
        cycle_clip_seconds: DEFAULT_CYCLE_CLIP_SECONDS,
        partition_wake_secs,
        dora_bin: PathBuf::from("dora"),
        dora_coordinator_port: None,
    }
}

pub async fn start_pair(
    orch_dir: &TempDir,
    rover_dir: &TempDir,
    zenoh_port: u16,
    partition_wake_secs: u64,
    orch_ctl: Arc<dyn DoraCtl>,
    rover_ctl: Arc<dyn DoraCtl>,
) -> (OrchestraService, RoverService) {
    let clock = Arc::new(SystemClock);
    let orch = OrchestraService::start(
        orchestra_config(orch_dir, zenoh_port),
        orch_ctl,
        Arc::new(RecordingOutPruner::new()),
        clock.clone(),
        OrchestraRunnerOptions::default(),
    )
    .await
    .expect("start orchestra");

    let rover = RoverService::start(
        rover_config(rover_dir, zenoh_port, partition_wake_secs),
        rover_ctl,
        Arc::new(RecordingOutPruner::new()),
        clock,
        RoverRunnerOptions {
            state_heartbeat_interval: Duration::from_millis(150),
            ..RoverRunnerOptions::default()
        },
    )
    .await
    .expect("start rover");

    (orch, rover)
}

pub fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .expect("build reqwest client")
}

pub async fn get_health(client: &reqwest::Client, addr: SocketAddr) -> (u16, HealthResponse) {
    let resp = client
        .get(format!("http://{addr}/health"))
        .send()
        .await
        .expect("GET /health");
    let status = resp.status().as_u16();
    let body = resp.json::<HealthResponse>().await.expect("parse health");
    (status, body)
}

pub async fn get_states(client: &reqwest::Client, addr: SocketAddr) -> Vec<PowerStateSnapshot> {
    client
        .get(format!("http://{addr}/v1/power/state"))
        .send()
        .await
        .expect("GET /v1/power/state")
        .error_for_status()
        .expect("state 200")
        .json::<Vec<PowerStateSnapshot>>()
        .await
        .expect("parse state list")
}

pub async fn post_cmd(
    client: &reqwest::Client,
    addr: SocketAddr,
    action: PowerAction,
) -> (u16, PowerCommandReply) {
    let req = PowerCommandRequest {
        protocol_version: POWER_PROTOCOL_VERSION,
        request_id: Uuid::new_v4().to_string(),
        entity_id: "rover-kiwi".to_string(),
        reason: None,
        action,
    };
    let resp = client
        .post(format!("http://{addr}/v1/power/cmd"))
        .json(&req)
        .send()
        .await
        .expect("POST /v1/power/cmd");
    let status = resp.status().as_u16();
    let body = resp
        .json::<PowerCommandReply>()
        .await
        .expect("parse PowerCommandReply");
    (status, body)
}

pub async fn post_cycle_done(
    client: &reqwest::Client,
    addr: SocketAddr,
    cycle_id: &str,
    succeeded: bool,
    detail: Option<String>,
) -> (u16, PowerCommandReply) {
    let req = CycleClipDoneRequest {
        protocol_version: POWER_PROTOCOL_VERSION,
        request_id: Uuid::new_v4().to_string(),
        entity_id: "rover-kiwi".to_string(),
        cycle_id: cycle_id.to_string(),
        recording_id: None,
        succeeded,
        detail,
    };
    let resp = client
        .post(format!("http://{addr}/v1/power/cycle-done"))
        .json(&req)
        .send()
        .await
        .expect("POST /v1/power/cycle-done");
    let status = resp.status().as_u16();
    let body = resp
        .json::<PowerCommandReply>()
        .await
        .expect("parse cycle-done reply");
    (status, body)
}

pub async fn wait_zenoh_ready(client: &reqwest::Client, orch_addr: SocketAddr) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let (_, reply) = post_cmd(
            client,
            orch_addr,
            PowerAction::SetCycleInterval {
                cycle_interval_s: 900,
            },
        )
        .await;
        if reply.accepted {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "zenoh peer link did not become ready: {reply:?}"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

pub struct SseReader {
    resp: reqwest::Response,
    buf: String,
}

impl SseReader {
    pub async fn connect(addr: SocketAddr) -> Self {
        let client = reqwest::Client::new();
        let resp = client
            .get(format!("http://{addr}/v1/power/events"))
            .send()
            .await
            .expect("GET /v1/power/events")
            .error_for_status()
            .expect("SSE 200");
        Self {
            resp,
            buf: String::new(),
        }
    }

    pub async fn next_snapshot(&mut self, timeout: Duration) -> Option<PowerStateSnapshot> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if let Some(evt) = self.take_buffered_event() {
                return Some(evt);
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return None;
            }
            let chunk = tokio::time::timeout(remaining, self.resp.chunk())
                .await
                .ok()?
                .ok()??;
            self.buf.push_str(&String::from_utf8_lossy(&chunk));
        }
    }

    pub async fn wait_for_mode(
        &mut self,
        target: PowerMode,
        timeout: Duration,
    ) -> PowerStateSnapshot {
        let deadline = tokio::time::Instant::now() + timeout;
        let mut seen = Vec::new();
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            let snap = self.next_snapshot(remaining).await.unwrap_or_else(|| {
                panic!("timed out waiting for SSE mode {target:?}; seen snapshots: {seen:?}")
            });
            if snap.mode == target {
                return snap;
            }
            seen.push(snap);
        }
    }

    fn take_buffered_event(&mut self) -> Option<PowerStateSnapshot> {
        loop {
            let normalized = self.buf.replace("\r\n", "\n");
            let idx = normalized.find("\n\n")?;
            let block = normalized[..idx].to_string();
            let rest = normalized[idx + 2..].to_string();
            self.buf = rest;

            let mut event_name: Option<String> = None;
            let mut data_lines = Vec::new();
            for line in block.lines() {
                if let Some(v) = line.strip_prefix("event:") {
                    event_name = Some(v.trim().to_string());
                } else if let Some(v) = line.strip_prefix("data:") {
                    data_lines.push(v.trim_start());
                }
            }
            if event_name.as_deref() == Some("power_state") && !data_lines.is_empty() {
                let json = data_lines.join("\n");
                return Some(serde_json::from_str(&json).expect("parse SSE PowerStateSnapshot"));
            }
        }
    }
}

/// `DoraCtl` wrapper gating the next `start()` call on oneshot channels for deterministic F6 testing.
pub struct GateNextStartDoraCtl {
    pub inner: Arc<MockDoraCtl>,
    gate: AsyncMutex<Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>>,
}

impl GateNextStartDoraCtl {
    pub fn new(inner: Arc<MockDoraCtl>) -> Self {
        Self {
            inner,
            gate: AsyncMutex::new(None),
        }
    }

    pub async fn arm_gate(&self) -> (oneshot::Receiver<()>, oneshot::Sender<()>) {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        *self.gate.lock().await = Some((entered_tx, release_rx));
        (entered_rx, release_tx)
    }
}

#[async_trait]
impl DoraCtl for GateNextStartDoraCtl {
    async fn up(&self) -> eyre::Result<()> {
        self.inner.up().await
    }

    async fn start(&self, yaml: &Path, name: &str, extra_env: &[(&str, &str)]) -> eyre::Result<()> {
        let maybe_gate = self.gate.lock().await.take();
        if let Some((entered_tx, release_rx)) = maybe_gate {
            let _ = entered_tx.send(());
            let _ = release_rx.await;
        }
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
