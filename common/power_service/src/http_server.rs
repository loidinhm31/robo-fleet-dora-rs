use std::collections::VecDeque;
use std::convert::Infallible;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use eyre::WrapErr;
use futures_util::stream::{self, Stream};
use robo_rover_lib::types::{
    CycleClipDoneRequest, PowerCommandReply, PowerCommandRequest, PowerReasonCode, PowerRole,
    PowerStateSnapshot, POWER_PROTOCOL_VERSION,
};
use tokio::net::TcpListener;
use tokio::sync::{broadcast, watch};
use tokio::task::JoinHandle;
use tracing::warn;
use uuid::Uuid;

use crate::state_machine::{
    validate_cycle_done_fields, validate_power_command_fields, PowerActorHandle,
};

mod health;

pub use health::{
    run_health_probe_loop, HealthProbeCache, HealthResponse, DEFAULT_HEALTH_CACHE_TTL,
};

const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);

#[derive(Clone)]
struct HttpState {
    role: PowerRole,
    entity_id: String,
    dataflow_name: String,
    actor: PowerActorHandle,
    health_cache: Arc<HealthProbeCache>,
    shutdown_rx: watch::Receiver<bool>,
}

/// Running loopback HTTP/SSE server handle with bound local address and shutdown trigger.
pub struct HttpServerHandle {
    pub local_addr: SocketAddr,
    pub join_handle: JoinHandle<()>,
}

impl HttpServerHandle {
    /// Await HTTP server shutdown up to 2 s, aborting if a client holds an open socket.
    pub async fn shutdown(mut self) {
        if tokio::time::timeout(Duration::from_secs(2), &mut self.join_handle)
            .await
            .is_err()
        {
            warn!("http server shutdown timed out; aborting remaining connections");
            self.join_handle.abort();
        }
    }
}

/// Bind and serve `power_service` HTTP endpoints strictly on `127.0.0.1:<port>`.
pub async fn spawn_http_server(
    role: PowerRole,
    entity_id: String,
    dataflow_name: String,
    port: u16,
    actor: PowerActorHandle,
    health_cache: Arc<HealthProbeCache>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> eyre::Result<HttpServerHandle> {
    let bind_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port));
    let listener = TcpListener::bind(bind_addr)
        .await
        .wrap_err_with(|| format!("failed to bind loopback HTTP server on {bind_addr}"))?;
    let local_addr = listener
        .local_addr()
        .wrap_err("failed to inspect bound HTTP local_addr")?;

    let state = HttpState {
        role,
        entity_id,
        dataflow_name,
        actor,
        health_cache,
        shutdown_rx: shutdown_rx.clone(),
    };
    let router = build_router(state);

    let join_handle = tokio::spawn(async move {
        let server = axum::serve(listener, router).with_graceful_shutdown(async move {
            while !*shutdown_rx.borrow() {
                if shutdown_rx.changed().await.is_err() {
                    break;
                }
            }
        });
        if let Err(err) = server.await {
            warn!(error = %err, "power_service HTTP server exited with error");
        }
    });

    Ok(HttpServerHandle {
        local_addr,
        join_handle,
    })
}

fn build_router(state: HttpState) -> Router {
    let mut router = Router::new().route("/health", get(get_health));
    if state.role == PowerRole::Orchestra {
        router = router
            .route("/v1/power/state", get(get_power_state))
            .route("/v1/power/cmd", post(post_power_cmd))
            .route("/v1/power/cycle-done", post(post_cycle_done))
            .route("/v1/power/events", get(get_power_events));
    }
    router.with_state(state)
}

async fn get_health(State(state): State<HttpState>) -> (StatusCode, Json<HealthResponse>) {
    health::evaluate_health(
        state.role,
        &state.entity_id,
        &state.dataflow_name,
        &state.actor,
        &state.health_cache,
    )
    .await
}

async fn get_power_state(State(state): State<HttpState>) -> Json<Vec<PowerStateSnapshot>> {
    Json(state.actor.latest_snapshots())
}

async fn post_power_cmd(
    State(state): State<HttpState>,
    payload: Result<Json<PowerCommandRequest>, JsonRejection>,
) -> (StatusCode, Json<PowerCommandReply>) {
    let Json(req) = match payload {
        Ok(json) => json,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(error_reply(
                    Uuid::nil().to_string(),
                    PowerReasonCode::InvalidRequest,
                    format!("malformed PowerCommandRequest JSON: {}", err.body_text()),
                )),
            );
        }
    };

    if let Err(err) = validate_power_command_fields(&req) {
        let (code, detail) = err.into_parts();
        return (
            StatusCode::BAD_REQUEST,
            Json(error_reply(req.request_id, code, detail)),
        );
    }

    let req_id = req.request_id.clone();
    match state.actor.command(req).await {
        Ok(reply) => (StatusCode::OK, Json(reply)),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(error_reply(
                req_id,
                PowerReasonCode::DoraCliError,
                err.to_string(),
            )),
        ),
    }
}

async fn post_cycle_done(
    State(state): State<HttpState>,
    payload: Result<Json<CycleClipDoneRequest>, JsonRejection>,
) -> (StatusCode, Json<PowerCommandReply>) {
    let Json(req) = match payload {
        Ok(json) => json,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(error_reply(
                    Uuid::nil().to_string(),
                    PowerReasonCode::InvalidRequest,
                    format!("malformed CycleClipDoneRequest JSON: {}", err.body_text()),
                )),
            );
        }
    };

    if let Err(err) = validate_cycle_done_fields(&req) {
        let (code, detail) = err.into_parts();
        return (
            StatusCode::BAD_REQUEST,
            Json(error_reply(req.request_id, code, detail)),
        );
    }

    let req_id = req.request_id.clone();
    // Mandatory Phase 01 carry-over: call actor.cycle_done(...), never PowerAction::StopToStandby.
    match state
        .actor
        .cycle_done(req.entity_id, req.cycle_id, req.succeeded, req.detail)
        .await
    {
        Ok(mut outcome) => {
            outcome.reply.request_id = req_id;
            (StatusCode::OK, Json(outcome.reply))
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(error_reply(
                req_id,
                PowerReasonCode::DoraCliError,
                err.to_string(),
            )),
        ),
    }
}

struct SseState {
    actor: PowerActorHandle,
    rx: broadcast::Receiver<PowerStateSnapshot>,
    pending: VecDeque<PowerStateSnapshot>,
    shutdown_rx: watch::Receiver<bool>,
}

async fn get_power_events(
    State(state): State<HttpState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    // Subscribe before snapshotting so transitions occurring at connect time are not lost.
    let rx = state.actor.subscribe_events();
    let pending: VecDeque<PowerStateSnapshot> = state.actor.latest_snapshots().into();
    let sse_state = SseState {
        actor: state.actor,
        rx,
        pending,
        shutdown_rx: state.shutdown_rx,
    };

    let event_stream = stream::unfold(sse_state, |mut st| async move {
        loop {
            if *st.shutdown_rx.borrow() {
                return None;
            }
            if let Some(snap) = st.pending.pop_front() {
                if let Some(evt) = snapshot_to_sse_event(&snap) {
                    return Some((Ok(evt), st));
                }
                continue;
            }
            tokio::select! {
                res = st.shutdown_rx.changed() => {
                    if res.is_err() || *st.shutdown_rx.borrow() {
                        return None;
                    }
                }
                recv = st.rx.recv() => {
                    match recv {
                        Ok(snap) => {
                            if let Some(evt) = snapshot_to_sse_event(&snap) {
                                return Some((Ok(evt), st));
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(skipped)) => {
                            warn!(skipped, "SSE client lagged; resyncing from latest snapshots");
                            st.pending.extend(st.actor.latest_snapshots());
                        }
                        Err(broadcast::error::RecvError::Closed) => return None,
                    }
                }
            }
        }
    });

    Sse::new(event_stream).keep_alive(
        KeepAlive::new()
            .interval(SSE_KEEPALIVE_INTERVAL)
            .text("keepalive"),
    )
}

fn snapshot_to_sse_event(snap: &PowerStateSnapshot) -> Option<Event> {
    match Event::default().event("power_state").json_data(snap) {
        Ok(evt) => Some(evt),
        Err(err) => {
            warn!(error = %err, "failed to serialize SSE power_state event");
            None
        }
    }
}

fn error_reply(
    request_id: String,
    code: PowerReasonCode,
    detail: impl Into<String>,
) -> PowerCommandReply {
    let safe_id = if Uuid::parse_str(&request_id).is_ok() {
        request_id
    } else {
        Uuid::nil().to_string()
    };
    PowerCommandReply {
        protocol_version: POWER_PROTOCOL_VERSION,
        request_id: safe_id,
        accepted: false,
        reason_code: Some(code),
        detail: Some(detail.into()),
        snapshot: None,
    }
}
