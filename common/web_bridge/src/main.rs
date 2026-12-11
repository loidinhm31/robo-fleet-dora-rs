use dora_node_api::{
    arrow_v59::array::{Array, BinaryArray, Float32Array},
    dora_core::config::DataId,
    DoraNode, Event,
};
use eyre::Result;
use robo_rover_lib::types::{
    ActiveRoversStatus, DetectionFrame, FleetSelectCommand, FleetStatus, FleetSubscriptionCommand,
    PowerAction, PowerCommandReply, PowerCommandRequest, PowerMode, PowerReasonCode,
    PowerStateSnapshot, RecordingClipQuery, RecordingDeleteRequest, RecordingDeleteResult,
    RecordingOccurrence, RecordingPlaybackTicketRequest, RecordingScheduleCommandResult,
    RecordingScheduleSnapshot, RecordingSchedulerReadiness, RecordingSchedulerStatus,
    RecordingSessionAction, RecordingSessionCommand, RecordingSessionState,
    ScheduledRecordingIntentAction, SpeechTranscription, SttStatus, SystemMetrics, TrackingCommand,
    TrackingTelemetry, POWER_PROTOCOL_VERSION,
};
use robo_rover_lib::{
    capture_age_ms, init_tracing, record_capture_age, ArmCommand, ArmCommandWithMetadata,
    AudioAction, AudioFrameMetadata, AudioFrameSequenceTracker, CameraAction, CommandMetadata,
    CommandPriority, FrameSequenceTracker, InputSource, MetricWindow, PcmSampleFormat,
    RecordingClipQueryResult, RecordingCoordinatorFeedback, RecordingReasonCode,
    RecordingReconciliationRequest, RecordingReconciliationSnapshot, RecordingSessionCommandResult,
    RecordingSessionStatus, RoverCommand, RoverCommandWithMetadata, ScheduledRecordingIntent,
    TargetedMediaControl, TtsAckState, TtsCommand, TtsCommandAck, TtsCommandResult,
    TtsConfigCommand, TtsConfigState, TtsConfigUpdate, TtsLanguage, TtsRuntimeConfig,
    VoiceReasonCode, VoiceState, VoiceStatus, RECORDING_PROTOCOL_VERSION,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Notify;

const QUEUE_DRAIN_BATCH_LIMIT: usize = 32;

use axum::http::{HeaderValue, Method};
use axum::{body::Body, middleware, response::Response};
use mongodb::Collection;
use serde_json::Value;
use socketioxide::{
    extract::{Bin, Data, SocketRef, TryData},
    SocketIo,
};
use std::env;
use tower::ServiceBuilder;
use tower_http::cors::CorsLayer;

mod security;
use security::{
    extract_client_ip, load_or_generate_jwt_secret, log_auth_attempt, log_rate_limit_exceeded,
    log_validation_error, parse_allowed_origins, warn_http_origins, AuthRateLimiter,
    CommandRateLimiter, IpRateLimiter, SessionRegistry,
};

mod audio_counters;
use audio_counters::AudioDeliveryCounters;

#[path = "recording-access.rs"]
mod recording_access;
#[path = "recording-playback.rs"]
mod recording_playback;
#[path = "recording-processor-loops.rs"]
mod recording_processor_loops;
#[path = "recording-schedule-feedback-spool.rs"]
mod recording_schedule_feedback_spool;
#[path = "recording-schedule-gateway.rs"]
mod recording_schedule_gateway;
#[path = "recording-schedule-queues.rs"]
mod recording_schedule_queues;
#[path = "recording-socket.rs"]
mod recording_socket;
#[path = "scheduled-recording-coordinator.rs"]
mod scheduled_recording_coordinator;
use recording_access::RecordingAccess;
use recording_processor_loops::{
    run_recording_processor_loop, run_schedule_processor_loop, RecordingDoraMessage,
    ScheduleOutputKind,
};
use recording_schedule_feedback_spool::RecordingScheduleFeedbackSpool;
use recording_schedule_queues::RecordingScheduleState;
use recording_socket::{PendingRequest, RecordingState, RequestKind, ScheduledCommandGuard};
use scheduled_recording_coordinator::{CoordinatorEffect, ScheduledRecordingCoordinator};

#[path = "media-demand-registry.rs"]
mod media_demand_registry;
use media_demand_registry::{MediaDemandRegistry, MediaDemandTransition, MediaResource};

mod cycle_clip;
use cycle_clip::CycleClipManager;

mod power_client;
use power_client::{
    reason_code_detail, CommandRejectedPayload, PowerClient, PowerStateTransition, PreStoppingGuard,
};

mod stt_bridge;
mod stt_ingress;
mod stt_protocol;
mod stt_socket_delivery;
mod stt_stream_registry;
mod stt_stream_state;
mod stt_transcript_routing;
mod voice_runtime;
#[path = "walkie-audio.rs"]
mod walkie_audio;
use stt_bridge::{SttBridge, SttBridgeConfig, TranscriptRoute};
use stt_protocol::{
    send_dora_message, SttDoraMessage, SttOutputIds, VoiceCommandAudioFrame, VoiceCommandControl,
};
use stt_socket_delivery::{emit_authenticated, AUTHENTICATED_ROOM};
use voice_runtime::{ConfigUpdateOutcome, VoiceRuntimeState, DEFAULT_TTS_REPLAY_COOLDOWN};
use walkie_audio::{WalkieAudioFrameMetadata, WalkieIngress};

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct JointPositions {
    pub shoulder_pan: f64,
    pub shoulder_lift: f64,
    pub elbow_flex: f64,
    pub wrist_flex: f64,
    pub wrist_roll: f64,
    pub gripper: f64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct WebArmCommand {
    pub command_type: String, // "joint_position", "cartesian", "home", "stop"
    pub joint_positions: Option<JointPositions>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct WebRoverCommand {
    pub command_type: String,
    pub wheel1: Option<f64>,
    pub wheel2: Option<f64>,
    pub wheel3: Option<f64>,
    pub wheel4: Option<f64>,
}

// Client state for video and audio streaming
#[derive(Clone)]
struct ClientState {
    socket_id: String,
    media_entity_id: String,
    video_enabled: bool,
    audio_enabled: bool,
    target_fps: u8,
    last_video_sent: Arc<Mutex<SystemTime>>,
    last_audio_sent: Arc<Mutex<SystemTime>>,
    last_activity: Arc<Mutex<Instant>>,
    video_frames_sent: Arc<Mutex<u64>>,
    audio_frames_sent: Arc<Mutex<u64>>,
    audio_frames_dropped: Arc<Mutex<u64>>,
    frames_dropped: Arc<Mutex<u64>>,
}

impl ClientState {
    fn new(socket_id: String, media_entity_id: String) -> Self {
        Self {
            socket_id,
            media_entity_id,
            video_enabled: false,
            audio_enabled: false,
            target_fps: 15,
            last_video_sent: Arc::new(Mutex::new(SystemTime::now())),
            last_audio_sent: Arc::new(Mutex::new(SystemTime::now())),
            last_activity: Arc::new(Mutex::new(Instant::now())),
            video_frames_sent: Arc::new(Mutex::new(0)),
            audio_frames_sent: Arc::new(Mutex::new(0)),
            audio_frames_dropped: Arc::new(Mutex::new(0)),
            frames_dropped: Arc::new(Mutex::new(0)),
        }
    }

    fn views_video_from(&self, entity_id: &str) -> bool {
        self.video_enabled && self.media_entity_id == entity_id
    }

    fn video_frame_due(&self) -> bool {
        let last_sent = self.last_video_sent.lock().unwrap();
        let elapsed = last_sent.elapsed().unwrap_or(Duration::from_secs(1));
        let min_interval = Duration::from_millis((1000 / self.target_fps as u64).max(1));

        elapsed >= min_interval
    }

    fn mark_video_sent(&self) {
        *self.last_video_sent.lock().unwrap() = SystemTime::now();
        *self.video_frames_sent.lock().unwrap() += 1;
    }

    fn should_send_audio(&self, entity_id: &str) -> bool {
        self.audio_enabled && self.media_entity_id == entity_id
    }

    fn mark_audio_sent(&self) {
        *self.last_audio_sent.lock().unwrap() = SystemTime::now();
        *self.audio_frames_sent.lock().unwrap() += 1;
    }

    fn mark_frame_dropped(&self) {
        *self.frames_dropped.lock().unwrap() += 1;
    }

    fn mark_audio_dropped(&self) {
        *self.audio_frames_dropped.lock().unwrap() += 1;
    }
}

fn record_audio_error(metrics: &mut MetricWindow, total_errors: &mut u64) {
    metrics.record_error();
    *total_errors = total_errors.saturating_add(1);
}

#[derive(Default)]
struct AudioDeliveryErrorCounts {
    input: u64,
    socket_id: u64,
    socket_missing: u64,
    routing: u64,
    emit: u64,
}

impl AudioDeliveryErrorCounts {
    fn total(&self) -> u64 {
        self.input
            .saturating_add(self.socket_id)
            .saturating_add(self.socket_missing)
            .saturating_add(self.routing)
            .saturating_add(self.emit)
    }
}

fn touch_activity(clients: &Mutex<Vec<ClientState>>, socket_id: &str) {
    if let Ok(clients) = clients.lock() {
        if let Some(client) = clients.iter().find(|c| c.socket_id == socket_id) {
            *client.last_activity.lock().unwrap() = Instant::now();
        }
    }
}

fn browser_consumer_prefix(socket_id: &str) -> String {
    format!("browser:{socket_id}:")
}

fn browser_consumer_id(socket_id: &str, intent: &str) -> String {
    format!("{}{}", browser_consumer_prefix(socket_id), intent)
}

fn push_and_notify<T>(queue: &Mutex<Vec<T>>, notify: &Notify, item: T) {
    if let Ok(mut guard) = queue.lock() {
        guard.push(item);
        drop(guard);
        notify.notify_one();
    }
}

fn drain_vec_batch<T>(queue: &Mutex<Vec<T>>, limit: usize) -> (Vec<T>, bool) {
    let Ok(mut guard) = queue.lock() else {
        return (Vec::new(), false);
    };
    let count = guard.len().min(limit);
    if count == 0 {
        return (Vec::new(), false);
    }
    let batch = guard.drain(..count).collect();
    let has_more = !guard.is_empty();
    (batch, has_more)
}

async fn run_notify_batch_loop<T, F>(
    queue: Arc<Mutex<Vec<T>>>,
    notify: Arc<Notify>,
    mut handle_item: F,
) where
    F: FnMut(T),
{
    loop {
        let (batch, has_more) = drain_vec_batch(&queue, QUEUE_DRAIN_BATCH_LIMIT);
        if batch.is_empty() {
            notify.notified().await;
            continue;
        }
        let hit_limit = batch.len() == QUEUE_DRAIN_BATCH_LIMIT;
        for item in batch {
            handle_item(item);
        }
        if hit_limit || has_more {
            tokio::task::yield_now().await;
        }
    }
}

fn send_dora_json_output<T: Serialize>(
    node: &Mutex<DoraNode>,
    output: &DataId,
    payload: &T,
) -> bool {
    let Ok(serialized) = serde_json::to_vec(payload) else {
        return false;
    };
    let arrow_data = BinaryArray::from_vec(vec![serialized.as_slice()]);
    if let Ok(mut node_guard) = node.lock() {
        let _ = node_guard.send_output(output.clone(), Default::default(), arrow_data);
        true
    } else {
        false
    }
}

async fn run_stt_transport_loop<F>(stt_bridge: Arc<SttBridge>, mut deliver: F)
where
    F: FnMut(&SttDoraMessage) -> Result<(), String>,
{
    let stt_notify = stt_bridge.notifier();
    let mut sweep_interval = tokio::time::interval(Duration::from_secs(1));
    sweep_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        let mut retry_needed = false;
        let mut drained = 0usize;
        while drained < QUEUE_DRAIN_BATCH_LIMIT {
            let Some(message) = stt_bridge.pop_message() else {
                break;
            };
            drained += 1;
            match deliver(&message) {
                Ok(()) => stt_bridge.complete_delivery(),
                Err(error) => {
                    tracing::error!(
                        %error,
                        "Failed to forward browser STT transport message; retrying in order"
                    );
                    stt_bridge.retry_delivery(message);
                    retry_needed = true;
                    break;
                }
            }
        }
        if retry_needed {
            let retry_sleep = tokio::time::sleep(Duration::from_millis(100));
            tokio::pin!(retry_sleep);
            loop {
                tokio::select! {
                    _ = sweep_interval.tick() => {
                        stt_bridge.sweep();
                    }
                    _ = &mut retry_sleep => break,
                }
            }
            continue;
        }
        if drained == QUEUE_DRAIN_BATCH_LIMIT {
            tokio::task::yield_now().await;
            continue;
        }
        tokio::select! {
            _ = sweep_interval.tick() => {
                stt_bridge.sweep();
            }
            _ = stt_notify.notified() => {}
        }
    }
}

fn enqueue_media_controls(
    queue: &Mutex<Vec<TargetedMediaControl>>,
    notify: &Notify,
    controls: impl IntoIterator<Item = TargetedMediaControl>,
) {
    let mut controls = controls.into_iter().peekable();
    if controls.peek().is_none() {
        return;
    }
    if let Ok(mut queue) = queue.lock() {
        queue.extend(controls);
        drop(queue);
        notify.notify_one();
    }
}

fn enqueue_media_transitions(
    queue: &Mutex<Vec<TargetedMediaControl>>,
    notify: &Notify,
    transitions: impl IntoIterator<Item = MediaDemandTransition>,
) {
    enqueue_media_controls(
        queue,
        notify,
        transitions
            .into_iter()
            .map(|transition| transition.targeted_control()),
    );
}

fn selected_browser_target<'a>(
    shared_state: &SharedState,
    client: &'a ClientState,
) -> Option<&'a str> {
    shared_state
        .active_rovers_status
        .lock()
        .ok()?
        .active_rovers
        .contains(&client.media_entity_id)
        .then_some(client.media_entity_id.as_str())
}

fn active_rover_status_includes(status: &ActiveRoversStatus, entity_id: &str) -> bool {
    status
        .active_rovers
        .iter()
        .any(|active| active == entity_id)
}

/// Authoritative per-entity browser media control state synced via `media_state`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityMediaState {
    pub entity_id: String,
    pub camera_enabled: bool,
    pub stream_enabled: bool,
    pub audio_enabled: bool,
    pub updated_at_ms: u64,
}

impl EntityMediaState {
    fn new(entity_id: impl Into<String>, updated_at_ms: u64) -> Self {
        Self {
            entity_id: entity_id.into(),
            camera_enabled: false,
            stream_enabled: false,
            audio_enabled: false,
            updated_at_ms,
        }
    }
}

fn entity_media_state_from_registry(
    registry: &MediaDemandRegistry,
    entity_id: &str,
) -> EntityMediaState {
    EntityMediaState {
        entity_id: entity_id.to_owned(),
        camera_enabled: registry.has_demand(entity_id, MediaResource::Camera),
        stream_enabled: registry.has_demand(entity_id, MediaResource::Jpeg),
        audio_enabled: registry.has_demand(entity_id, MediaResource::Microphone),
        updated_at_ms: current_timestamp_ms(),
    }
}

fn current_entity_media_state(shared_state: &SharedState, entity_id: &str) -> EntityMediaState {
    if let Ok(registry) = shared_state.media_demand_registry.lock() {
        return entity_media_state_from_registry(&registry, entity_id);
    }
    EntityMediaState::new(entity_id, current_timestamp_ms())
}

fn snapshot_entity_media_states(
    registry: &MediaDemandRegistry,
    entities: impl IntoIterator<Item = String>,
) -> Vec<EntityMediaState> {
    entities
        .into_iter()
        .filter(|entity_id| !entity_id.is_empty())
        .map(|entity_id| entity_media_state_from_registry(registry, &entity_id))
        .collect()
}

fn emit_media_state(socket: &SocketRef, state: &EntityMediaState) {
    match serde_json::to_value(state) {
        Ok(payload) => {
            if let Err(error) = socket.emit("media_state", payload) {
                tracing::warn!(%error, "failed to emit media_state");
            }
        }
        Err(error) => {
            tracing::warn!(%error, "failed to serialize media_state");
        }
    }
}

fn broadcast_media_state(
    io: &SocketIo,
    session_registry: &SessionRegistry,
    state: &EntityMediaState,
) {
    if let Some(namespace) = io.of("/") {
        emit_authenticated(
            namespace,
            session_registry,
            "media_state",
            serde_json::to_value(state).unwrap_or(Value::Null),
        );
    }
}

fn acquire_and_collect_starts(
    registry: &mut MediaDemandRegistry,
    socket_id: &str,
    entity_id: &str,
    acquires: &[(&str, MediaResource)],
    controls: &mut Vec<TargetedMediaControl>,
) {
    for (intent, resource) in acquires {
        if let Some(transition) = registry.acquire(
            entity_id.to_owned(),
            browser_consumer_id(socket_id, intent),
            *resource,
        ) {
            controls.push(transition.targeted_control());
        }
    }
}

/// Release browser demand claims across one or more intents and append
/// `TargetedMediaControl` stop commands for any checked resource that now has
/// zero remaining demand in `MediaDemandRegistry` — even if this socket held no
/// prior demand (e.g. rover booted ON before the client connected).
fn release_and_collect_stops(
    registry: &mut MediaDemandRegistry,
    socket_id: &str,
    selected: Option<&str>,
    releases: &[(&str, MediaResource)],
    check_resources: &[MediaResource],
    controls: &mut Vec<TargetedMediaControl>,
) -> BTreeSet<String> {
    let mut entities = BTreeSet::new();
    if let Some(entity_id) = selected.filter(|entity_id| !entity_id.is_empty()) {
        entities.insert(entity_id.to_owned());
    }

    for (intent, resource) in releases {
        if let Some(entity_id) = registry
            .release_consumer_resource_entity(&browser_consumer_id(socket_id, intent), *resource)
        {
            entities.insert(entity_id);
        }
    }

    for entity_id in &entities {
        let stop_if_unclaimed = |resource: MediaResource| {
            check_resources
                .contains(&resource)
                .then(|| !registry.has_demand(entity_id, resource))
                .filter(|stop| *stop)
                .map(|_| false)
        };
        let camera_enabled = stop_if_unclaimed(MediaResource::Camera);
        let jpeg_enabled = stop_if_unclaimed(MediaResource::Jpeg);
        let microphone_enabled = stop_if_unclaimed(MediaResource::Microphone);
        if camera_enabled.is_some() || jpeg_enabled.is_some() || microphone_enabled.is_some() {
            controls.push(TargetedMediaControl {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                entity_id: entity_id.clone(),
                camera_enabled,
                jpeg_enabled,
                microphone_enabled,
                light_sleep_recording_wake: None,
            });
        }
    }

    entities
}

fn apply_camera_control(
    shared_state: &SharedState,
    socket_id: &str,
    web_cmd: &WebCameraCommand,
) -> Vec<EntityMediaState> {
    let Some(action) = convert_web_command_to_camera_command(web_cmd) else {
        return Vec::new();
    };
    let Ok(mut clients) = shared_state.video_clients.lock() else {
        return Vec::new();
    };
    let Some(client) = clients
        .iter_mut()
        .find(|client| client.socket_id == socket_id)
    else {
        return Vec::new();
    };
    let mut controls = Vec::new();
    let states = match action {
        CameraAction::Start => {
            let Some(entity_id) = selected_browser_target(shared_state, client) else {
                tracing::warn!(
                    socket_id,
                    "rejected browser media demand without an active selected rover"
                );
                return Vec::new();
            };
            shared_state
                .media_demand_registry
                .lock()
                .ok()
                .map(|mut registry| {
                    acquire_and_collect_starts(
                        &mut registry,
                        socket_id,
                        entity_id,
                        &[("camera", MediaResource::Camera)],
                        &mut controls,
                    );
                    snapshot_entity_media_states(&registry, [entity_id.to_owned()])
                })
                .unwrap_or_default()
        }
        CameraAction::Stop => {
            client.video_enabled = false;
            let selected = selected_browser_target(shared_state, client);
            shared_state
                .media_demand_registry
                .lock()
                .ok()
                .map(|mut registry| {
                    let entities = release_and_collect_stops(
                        &mut registry,
                        socket_id,
                        selected,
                        &[
                            ("camera", MediaResource::Camera),
                            ("stream", MediaResource::Camera),
                            ("stream", MediaResource::Jpeg),
                        ],
                        &[MediaResource::Camera, MediaResource::Jpeg],
                        &mut controls,
                    );
                    snapshot_entity_media_states(&registry, entities)
                })
                .unwrap_or_default()
        }
    };
    enqueue_media_controls(
        &shared_state.targeted_media_control_queue,
        &shared_state.targeted_media_control_notify,
        controls,
    );
    states
}

fn apply_stream_control(
    shared_state: &SharedState,
    socket_id: &str,
    web_cmd: &WebStreamControlCommand,
) -> Vec<EntityMediaState> {
    let video_enabled = match web_cmd.command.as_str() {
        "start" | "resume" => web_cmd.video_enabled != Some(false),
        "stop" | "pause" => false,
        _ => web_cmd.video_enabled.unwrap_or(false),
    };

    let Ok(mut clients) = shared_state.video_clients.lock() else {
        return Vec::new();
    };
    let Some(client) = clients
        .iter_mut()
        .find(|client| client.socket_id == socket_id)
    else {
        return Vec::new();
    };
    if let Some(target_fps) = web_cmd.target_fps {
        client.target_fps = target_fps.clamp(1, 120);
    }

    let mut controls = Vec::new();
    let states = if video_enabled {
        let Some(entity_id) = selected_browser_target(shared_state, client) else {
            tracing::warn!(
                socket_id,
                "rejected browser media demand without an active selected rover"
            );
            return Vec::new();
        };
        let mut acquires = vec![
            ("stream", MediaResource::Camera),
            ("stream", MediaResource::Jpeg),
        ];
        if web_cmd.audio_enabled == Some(true) {
            acquires.push(("stream", MediaResource::Microphone));
        }

        let states = shared_state
            .media_demand_registry
            .lock()
            .ok()
            .map(|mut registry| {
                acquire_and_collect_starts(
                    &mut registry,
                    socket_id,
                    entity_id,
                    &acquires,
                    &mut controls,
                );
                let mut entities = BTreeSet::from([entity_id.to_owned()]);
                if web_cmd.audio_enabled == Some(false) {
                    entities.extend(release_and_collect_stops(
                        &mut registry,
                        socket_id,
                        Some(entity_id),
                        &[("stream", MediaResource::Microphone)],
                        &[MediaResource::Microphone],
                        &mut controls,
                    ));
                }
                snapshot_entity_media_states(&registry, entities)
            })
            .unwrap_or_default();

        client.video_enabled = true;
        if let Some(audio_enabled) = web_cmd.audio_enabled {
            client.audio_enabled = audio_enabled;
        }
        states
    } else {
        client.video_enabled = false;
        if web_cmd.audio_enabled == Some(false) {
            client.audio_enabled = false;
        }
        let selected = selected_browser_target(shared_state, client);
        let mut releases = vec![
            ("stream", MediaResource::Camera),
            ("stream", MediaResource::Jpeg),
        ];
        let mut check_resources = vec![MediaResource::Camera, MediaResource::Jpeg];
        if web_cmd.audio_enabled == Some(false) {
            releases.push(("stream", MediaResource::Microphone));
            check_resources.push(MediaResource::Microphone);
        }

        let mut acquired_audio = false;
        let states = shared_state
            .media_demand_registry
            .lock()
            .ok()
            .map(|mut registry| {
                let mut entities = release_and_collect_stops(
                    &mut registry,
                    socket_id,
                    selected,
                    &releases,
                    &check_resources,
                    &mut controls,
                );
                if web_cmd.audio_enabled == Some(true) {
                    if let Some(target) = selected {
                        acquire_and_collect_starts(
                            &mut registry,
                            socket_id,
                            target,
                            &[("stream", MediaResource::Microphone)],
                            &mut controls,
                        );
                        entities.insert(target.to_owned());
                        acquired_audio = true;
                    } else {
                        tracing::warn!(
                            socket_id,
                            "rejected browser media demand without an active selected rover"
                        );
                    }
                }
                snapshot_entity_media_states(&registry, entities)
            })
            .unwrap_or_default();

        if acquired_audio {
            client.audio_enabled = true;
        }
        states
    };

    enqueue_media_controls(
        &shared_state.targeted_media_control_queue,
        &shared_state.targeted_media_control_notify,
        controls,
    );
    states
}

fn apply_audio_control(
    shared_state: &SharedState,
    socket_id: &str,
    web_cmd: &WebAudioCommand,
) -> Vec<EntityMediaState> {
    let Some(action) = convert_web_command_to_audio_command(web_cmd) else {
        return Vec::new();
    };
    let Ok(mut clients) = shared_state.video_clients.lock() else {
        return Vec::new();
    };
    let Some(client) = clients
        .iter_mut()
        .find(|client| client.socket_id == socket_id)
    else {
        return Vec::new();
    };
    let mut controls = Vec::new();
    let states = match action {
        AudioAction::Start => {
            let Some(entity_id) = selected_browser_target(shared_state, client) else {
                tracing::warn!(
                    socket_id,
                    "rejected browser media demand without an active selected rover"
                );
                return Vec::new();
            };
            let states = shared_state
                .media_demand_registry
                .lock()
                .ok()
                .map(|mut registry| {
                    acquire_and_collect_starts(
                        &mut registry,
                        socket_id,
                        entity_id,
                        &[("audio", MediaResource::Microphone)],
                        &mut controls,
                    );
                    snapshot_entity_media_states(&registry, [entity_id.to_owned()])
                })
                .unwrap_or_default();
            client.audio_enabled = true;
            states
        }
        AudioAction::Stop => {
            client.audio_enabled = false;
            let selected = selected_browser_target(shared_state, client);
            shared_state
                .media_demand_registry
                .lock()
                .ok()
                .map(|mut registry| {
                    let entities = release_and_collect_stops(
                        &mut registry,
                        socket_id,
                        selected,
                        &[
                            ("audio", MediaResource::Microphone),
                            ("stream", MediaResource::Microphone),
                        ],
                        &[MediaResource::Microphone],
                        &mut controls,
                    );
                    snapshot_entity_media_states(&registry, entities)
                })
                .unwrap_or_default()
        }
    };
    enqueue_media_controls(
        &shared_state.targeted_media_control_queue,
        &shared_state.targeted_media_control_notify,
        controls,
    );
    states
}

fn move_browser_media_demand(
    shared_state: &SharedState,
    socket_id: &str,
    entity_id: &str,
) -> Vec<EntityMediaState> {
    let prefix = browser_consumer_prefix(socket_id);
    let (transitions, states) = shared_state
        .media_demand_registry
        .lock()
        .ok()
        .map(|mut registry| {
            let old_entities = registry.entities_for_consumer_prefix(&prefix);
            let transitions = registry.move_consumer_prefix(&prefix, entity_id);
            let mut affected: BTreeSet<String> = old_entities
                .into_iter()
                .filter(|old_entity| !old_entity.is_empty() && old_entity != entity_id)
                .collect();
            if !entity_id.is_empty() {
                affected.insert(entity_id.to_owned());
            }
            let states = snapshot_entity_media_states(&registry, affected);
            (transitions, states)
        })
        .unwrap_or_default();
    enqueue_media_transitions(
        &shared_state.targeted_media_control_queue,
        &shared_state.targeted_media_control_notify,
        transitions,
    );
    states
}

fn apply_fleet_select(
    shared_state: &SharedState,
    socket_id: &str,
    select_cmd: &FleetSelectCommand,
) -> Option<(FleetStatus, Vec<EntityMediaState>)> {
    let target_is_active = shared_state
        .active_rovers_status
        .lock()
        .ok()
        .is_some_and(|status| active_rover_status_includes(&status, &select_cmd.entity_id));

    if !target_is_active {
        tracing::warn!("Cannot select inactive rover: {}", select_cmd.entity_id);
        return None;
    }

    // Serialize routing changes with media control and frame delivery for this socket.
    let mut clients = shared_state.video_clients.lock().ok()?;
    let client = clients
        .iter_mut()
        .find(|client| client.socket_id == socket_id)?;
    let mut queued_select = false;
    let status_clone = {
        let mut fleet_status = shared_state.fleet_status.lock().unwrap();
        if !fleet_status.fleet_roster.contains(&select_cmd.entity_id) {
            tracing::warn!("Invalid entity_id selection: {}", select_cmd.entity_id);
            return None;
        }
        fleet_status.selected_entity = select_cmd.entity_id.clone();
        fleet_status.timestamp = select_cmd.timestamp;

        // Queue command to send to orchestra-bridge
        if let Ok(mut queue) = shared_state.fleet_select_command_queue.lock() {
            queue.push(select_cmd.clone());
            queued_select = true;
        }

        // Release lock before migrating media demand and broadcasting
        fleet_status.clone()
    };
    if queued_select {
        shared_state.fleet_select_notify.notify_one();
    }

    // Migrate only this browser's owned demand. Recorder demand stays pinned.
    let media_states = move_browser_media_demand(shared_state, socket_id, &select_cmd.entity_id);
    client.media_entity_id.clone_from(&select_cmd.entity_id);
    Some((status_clone, media_states))
}

fn release_browser_media_demand(
    video_clients: &Mutex<Vec<ClientState>>,
    media_demand_registry: &Mutex<MediaDemandRegistry>,
    targeted_media_control_queue: &Mutex<Vec<TargetedMediaControl>>,
    targeted_media_control_notify: &Notify,
    socket_id: &str,
) -> Vec<EntityMediaState> {
    if let Ok(mut clients) = video_clients.lock() {
        clients.retain(|client| client.socket_id != socket_id);
    }
    let prefix = browser_consumer_prefix(socket_id);
    let (transitions, states) = media_demand_registry
        .lock()
        .ok()
        .map(|mut registry| {
            let affected_entities = registry.entities_for_consumer_prefix(&prefix);
            let transitions = registry.release_consumer_prefix(&prefix);
            let states = snapshot_entity_media_states(&registry, affected_entities);
            (transitions, states)
        })
        .unwrap_or_default();
    enqueue_media_transitions(
        targeted_media_control_queue,
        targeted_media_control_notify,
        transitions,
    );
    states
}

fn remove_browser_media_demand(
    shared_state: &SharedState,
    socket_id: &str,
) -> Vec<EntityMediaState> {
    release_browser_media_demand(
        &shared_state.video_clients,
        &shared_state.media_demand_registry,
        &shared_state.targeted_media_control_queue,
        &shared_state.targeted_media_control_notify,
        socket_id,
    )
}

fn browser_video_frame_payload(
    capture_timestamp_ms: u64,
    frame_id: u64,
    width: u32,
    height: u32,
    codec: &str,
) -> Value {
    serde_json::json!({
        "timestamp": capture_timestamp_ms,
        "capture_timestamp_ms": capture_timestamp_ms,
        "frame_id": frame_id,
        "width": width,
        "height": height,
        "codec": codec,
    })
}

fn validate_browser_jpeg_payload(payload: &[u8]) -> Result<(), &'static str> {
    if payload.len() < 4 {
        return Err("jpeg payload too short");
    }
    if payload[0..2] != [0xff, 0xd8] {
        return Err("jpeg payload missing SOI marker");
    }
    if payload[payload.len() - 2..] != [0xff, 0xd9] {
        return Err("jpeg payload missing EOI marker");
    }
    Ok(())
}

fn media_source_entity<'a>(
    parameters: &'a BTreeMap<String, dora_node_api::Parameter>,
    standalone_entity_id: Option<&'a str>,
) -> Option<&'a str> {
    match parameters.get("entity_id") {
        Some(dora_node_api::Parameter::String(entity_id)) if !entity_id.trim().is_empty() => {
            Some(entity_id.as_str())
        }
        // Native camera, microphone and playback nodes omit the tag in standalone mode.
        None => standalone_entity_id,
        _ => None,
    }
}

fn audio_frame_metadata(
    parameters: &BTreeMap<String, dora_node_api::Parameter>,
    payload_len: usize,
) -> Result<AudioFrameMetadata, String> {
    let integer = |key: &str| {
        parameters
            .get(key)
            .and_then(|value| match value {
                dora_node_api::Parameter::Integer(value) => u64::try_from(*value).ok(),
                _ => None,
            })
            .ok_or_else(|| format!("missing or invalid {key}"))
    };
    let string = |key: &str| {
        parameters
            .get(key)
            .and_then(|value| match value {
                dora_node_api::Parameter::String(value) => Some(value.as_str()),
                _ => None,
            })
            .ok_or_else(|| format!("missing or invalid {key}"))
    };
    let metadata = AudioFrameMetadata {
        stream_id: uuid::Uuid::parse_str(string("stream_id")?).map_err(|e| e.to_string())?,
        frame_id: integer("frame_id")?,
        capture_timestamp_ms: integer("capture_timestamp_ms")?,
        sample_rate: integer("sample_rate")?
            .try_into()
            .map_err(|_| "sample_rate exceeds u32")?,
        channels: integer("channels")?
            .try_into()
            .map_err(|_| "channels exceeds u16")?,
        sample_count: integer("sample_count")?
            .try_into()
            .map_err(|_| "sample_count exceeds u32")?,
        format: PcmSampleFormat::from_metadata_name(string("format")?)?,
    };
    validate_browser_pcm_payload(metadata, payload_len)?;
    Ok(metadata)
}

fn browser_audio_frame_payload(
    metadata: AudioFrameMetadata,
    entity_id: &str,
    source_kind: &'static str,
) -> Value {
    let duration_ms = f64::from(metadata.sample_count) * 1_000.0
        / (f64::from(metadata.sample_rate) * f64::from(metadata.channels));
    serde_json::json!({
        "protocol_version": 1,
        "timestamp": metadata.capture_timestamp_ms,
        "capture_timestamp_ms": metadata.capture_timestamp_ms,
        "stream_id": metadata.stream_id.to_string(),
        "frame_id": metadata.frame_id,
        "sample_rate": metadata.sample_rate,
        "channels": metadata.channels,
        "sample_count": metadata.sample_count,
        "duration_ms": duration_ms,
        "format": metadata.format.metadata_name(),
        "entity_id": entity_id,
        "source_kind": source_kind,
    })
}

fn validate_browser_pcm_payload(
    metadata: AudioFrameMetadata,
    payload_len: usize,
) -> Result<(), String> {
    if metadata.format != PcmSampleFormat::S16Le {
        return Err("browser audio input must be s16le".into());
    }

    let expected_len = (metadata.sample_count as usize)
        .checked_mul(PcmSampleFormat::S16Le.bytes_per_sample())
        .ok_or_else(|| "browser PCM payload length overflow".to_string())?;
    if payload_len != expected_len {
        return Err(format!(
            "browser PCM payload length mismatch: expected {expected_len}, got {payload_len}"
        ));
    }

    metadata.validate_payload_len(payload_len)
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct WebCameraCommand {
    pub command: String, // "start" or "stop"
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct WebAudioCommand {
    pub command: String, // "start" or "stop"
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct WebStreamControlCommand {
    pub command: String, // "start" or "stop"
    pub video_enabled: Option<bool>,
    pub audio_enabled: Option<bool>,
    pub target_fps: Option<u8>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct AuthCredentials {
    pub username: String,
    pub password: String,
    pub token: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct WebTrackingCommand {
    pub command_type: String, // "enable", "disable", "select_target", "clear_target"
    pub tracking_id: Option<u32>, // For "select_target"
    pub detection_index: Option<usize>, // For "select_target" by index
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct WebTtsCommand {
    pub text: String,
}

const WALKIE_ACTIVITY_TTL: Duration = Duration::from_millis(250);

#[derive(Debug, Default)]
struct VoiceAdmissionState {
    walkie_activity: HashMap<String, Instant>,
}

impl VoiceAdmissionState {
    fn note_walkie_frame(&mut self, entity_id: &str, now: Instant) {
        self.prune_expired(now);
        self.walkie_activity.insert(entity_id.to_owned(), now);
    }

    fn is_walkie_active(&mut self, entity_id: &str, now: Instant) -> bool {
        self.prune_expired(now);
        self.walkie_activity.contains_key(entity_id)
    }

    fn prune_expired(&mut self, now: Instant) {
        self.walkie_activity
            .retain(|_, last_seen| now.duration_since(*last_seen) <= WALKIE_ACTIVITY_TTL);
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct WebFleetSubscriptionCommand {
    pub action: String,                  // "activate", "deactivate", "set_active"
    pub entity_id: Option<String>,       // For activate/deactivate
    pub entity_ids: Option<Vec<String>>, // For set_active
}

#[derive(Clone)]
struct SharedState {
    pub arm_command_queue: Arc<Mutex<Vec<WebArmCommand>>>,
    pub arm_command_notify: Arc<Notify>,
    pub rover_command_queue: Arc<Mutex<Vec<WebRoverCommand>>>,
    pub rover_command_notify: Arc<Notify>,
    pub targeted_media_control_queue: Arc<Mutex<Vec<TargetedMediaControl>>>,
    pub targeted_media_control_notify: Arc<Notify>,
    pub tracking_command_queue: Arc<Mutex<Vec<WebTrackingCommand>>>,
    pub tracking_command_notify: Arc<Notify>,
    pub tts_command_queue: Arc<Mutex<Vec<TtsCommand>>>,
    pub tts_command_notify: Arc<Notify>,
    pub walkie_ingress: Arc<Mutex<WalkieIngress>>,
    pub walkie_notify: Arc<Notify>,
    pub stt_bridge: Arc<SttBridge>,
    pub fleet_subscription_command_queue: Arc<Mutex<Vec<WebFleetSubscriptionCommand>>>,
    pub fleet_subscription_notify: Arc<Notify>,
    pub fleet_select_command_queue: Arc<Mutex<Vec<FleetSelectCommand>>>,
    pub fleet_select_notify: Arc<Notify>,
    pub video_clients: Arc<Mutex<Vec<ClientState>>>,
    pub media_demand_registry: Arc<Mutex<MediaDemandRegistry>>,
    pub performance_monitoring_enabled: Arc<Mutex<bool>>,
    pub auth_rate_limiter: Arc<AuthRateLimiter>,
    pub ip_rate_limiter: Arc<IpRateLimiter>,
    pub command_rate_limiter: Arc<CommandRateLimiter>,
    pub tts_config_rate_limiter: Arc<CommandRateLimiter>,
    pub session_registry: Arc<SessionRegistry>,
    pub fleet_status: Arc<Mutex<FleetStatus>>,
    pub active_rovers_status: Arc<Mutex<ActiveRoversStatus>>,
    pub voice_runtime: Arc<Mutex<VoiceRuntimeState>>,
    pub voice_admission: Arc<Mutex<VoiceAdmissionState>>,
    /// Process-level cumulative audio delivery counters. Lives in
    /// `SharedState` (not on `ClientState`) so lifetime totals survive
    /// client disconnects. See `audio_counters::AudioDeliveryCounters`.
    pub audio_counters: Arc<AudioDeliveryCounters>,
    pub recording: RecordingState,
    pub schedule: RecordingScheduleState,
    pub schedule_feedback_spool: RecordingScheduleFeedbackSpool,
    pub scheduled_coordinator: Arc<Mutex<ScheduledRecordingCoordinator>>,
    pub recording_access: Arc<RecordingAccess>,
    pub power_client: Arc<PowerClient>,
    pub cycle_clip: Arc<CycleClipManager>,
    pub video_sequences: Arc<Mutex<HashMap<String, FrameSequenceTracker>>>,
    pub pre_stop_settle_ms: u64,
}

impl SharedState {
    fn new(schedule_feedback_spool: RecordingScheduleFeedbackSpool) -> Self {
        // Read fleet configuration from environment variables
        let selected_entity =
            env::var("SELECTED_ENTITY_ID").unwrap_or_else(|_| "rover-kiwi".to_string());
        let fleet_roster_str =
            env::var("FLEET_ROSTER").unwrap_or_else(|_| "rover-kiwi".to_string());
        let fleet_roster: Vec<String> = fleet_roster_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        // Read active rovers configuration (defaults to selected entity)
        let active_rovers_str =
            env::var("ACTIVE_ROVERS").unwrap_or_else(|_| selected_entity.clone());
        let active_rovers: Vec<String> = active_rovers_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        let fleet_status = FleetStatus::new(selected_entity, fleet_roster);
        let active_rovers_status = ActiveRoversStatus::new(active_rovers);
        let voice_runtime = VoiceRuntimeState::new(
            active_rovers_status.active_rovers.clone(),
            default_tts_runtime_from_env(),
        );

        tracing::info!("Fleet roster: {:?}", fleet_status.fleet_roster);
        tracing::info!("Active rovers: {:?}", active_rovers_status.active_rovers);

        let pre_stop_settle_ms = env::var("POWER_PRE_STOP_SETTLE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(600)
            .max(1);

        let power_client = Arc::new(PowerClient::from_env());
        let media_demand_registry = Arc::new(Mutex::new(MediaDemandRegistry::default()));
        let targeted_media_control_queue = Arc::new(Mutex::new(Vec::new()));
        let targeted_media_control_notify = Arc::new(Notify::new());
        let recording = RecordingState::from_env();
        let cycle_clip = Arc::new(CycleClipManager::from_env(
            power_client.clone(),
            recording.clone(),
            media_demand_registry.clone(),
            targeted_media_control_queue.clone(),
            targeted_media_control_notify.clone(),
        ));

        Self {
            arm_command_queue: Arc::new(Mutex::new(Vec::new())),
            arm_command_notify: Arc::new(Notify::new()),
            rover_command_queue: Arc::new(Mutex::new(Vec::new())),
            rover_command_notify: Arc::new(Notify::new()),
            targeted_media_control_queue,
            targeted_media_control_notify,
            tracking_command_queue: Arc::new(Mutex::new(Vec::new())),
            tracking_command_notify: Arc::new(Notify::new()),
            tts_command_queue: Arc::new(Mutex::new(Vec::new())),
            tts_command_notify: Arc::new(Notify::new()),
            walkie_ingress: Arc::new(Mutex::new(WalkieIngress::default())),
            walkie_notify: Arc::new(Notify::new()),
            stt_bridge: Arc::new(SttBridge::new(stt_bridge_config())),
            fleet_subscription_command_queue: Arc::new(Mutex::new(Vec::new())),
            fleet_subscription_notify: Arc::new(Notify::new()),
            fleet_select_command_queue: Arc::new(Mutex::new(Vec::new())),
            fleet_select_notify: Arc::new(Notify::new()),
            video_clients: Arc::new(Mutex::new(Vec::new())),
            media_demand_registry,
            performance_monitoring_enabled: Arc::new(Mutex::new(true)),
            auth_rate_limiter: Arc::new(AuthRateLimiter::new()),
            ip_rate_limiter: Arc::new(IpRateLimiter::new()),
            command_rate_limiter: Arc::new(CommandRateLimiter::new()),
            tts_config_rate_limiter: Arc::new(CommandRateLimiter::new_tts_config()),
            session_registry: Arc::new(SessionRegistry::new()),
            fleet_status: Arc::new(Mutex::new(fleet_status)),
            active_rovers_status: Arc::new(Mutex::new(active_rovers_status)),
            voice_runtime: Arc::new(Mutex::new(voice_runtime)),
            voice_admission: Arc::new(Mutex::new(VoiceAdmissionState::default())),
            audio_counters: Arc::new(AudioDeliveryCounters::new()),
            recording,
            schedule: RecordingScheduleState::from_env(),
            schedule_feedback_spool,
            scheduled_coordinator: Arc::new(Mutex::new(ScheduledRecordingCoordinator::default())),
            recording_access: Arc::new(RecordingAccess::from_env()),
            power_client,
            cycle_clip,
            video_sequences: Arc::new(Mutex::new(HashMap::new())),
            pre_stop_settle_ms,
        }
    }
}

fn stt_bridge_config() -> SttBridgeConfig {
    let decode_capacity = env::var("STT_DECODE_QUEUE_CAPACITY")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(8);
    let queue_capacity = env::var("WEB_STT_QUEUE_CAPACITY")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or_else(|| decode_capacity.saturating_mul(8))
        .clamp(4, 4_096);
    let stream_idle_seconds = env::var("WEB_STT_STREAM_IDLE_SECONDS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(30)
        .clamp(5, 3_600);
    let closing_seconds = env::var("WEB_STT_CLOSING_SECONDS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(30)
        .clamp(5, 300);

    tracing::info!(
        queue_capacity,
        stream_idle_seconds,
        closing_seconds,
        "Browser STT transport configured"
    );
    SttBridgeConfig {
        queue_capacity,
        stream_idle_ttl: Duration::from_secs(stream_idle_seconds),
        closing_ttl: Duration::from_secs(closing_seconds),
    }
}

fn default_tts_runtime_from_env() -> TtsRuntimeConfig {
    let default = TtsRuntimeConfig::default();
    let language = match env::var("TTS_DEFAULT_LANGUAGE") {
        Ok(value) if value.eq_ignore_ascii_case("vi") => TtsLanguage::Vi,
        Ok(value) if value.eq_ignore_ascii_case("en") => TtsLanguage::En,
        Ok(_) | Err(env::VarError::NotUnicode(_)) => default.language,
        Err(env::VarError::NotPresent) => default.language,
    };

    let parse_or_default =
        |name: &str, fallback: String| -> String { env::var(name).unwrap_or(fallback) };

    let config = TtsRuntimeConfig {
        language,
        speaker_id: parse_or_default("TTS_DEFAULT_SPEAKER_ID", default.speaker_id.to_string())
            .parse()
            .unwrap_or(default.speaker_id),
        speed: parse_or_default("TTS_DEFAULT_SPEED", default.speed.to_string())
            .parse()
            .unwrap_or(default.speed),
        num_steps: parse_or_default("TTS_DEFAULT_STEPS", default.num_steps.to_string())
            .parse()
            .unwrap_or(default.num_steps),
        volume: parse_or_default("TTS_DEFAULT_VOLUME", default.volume.to_string())
            .parse()
            .unwrap_or(default.volume),
    };

    if let Err(error) = config.validate() {
        tracing::warn!(%error, "invalid web_bridge TTS defaults; falling back to code defaults");
        default
    } else {
        config
    }
}

fn setup_socketio(
    shared_state: SharedState,
    node_handle: Arc<Mutex<DoraNode>>,
    tts_config_command_output: DataId,
    user_collection: Arc<Collection<security::User>>,
    jwt_secret: Arc<String>,
    session_ttl_secs: u64,
    trust_proxy: bool,
) -> (SocketIo, socketioxide::layer::SocketIoLayer) {
    let (layer, io) = SocketIo::new_layer();

    tracing::info!(
        "Authentication: MongoDB + bcrypt + JWT (TTL {}s)",
        session_ttl_secs
    );
    tracing::info!(
        "Security features: Rate limiting enabled, Input validation enabled, JWT sessions enabled"
    );
    tracing::info!("Proxy trust: {}", trust_proxy);

    // Clone io for use inside the closure
    let io_for_fleet = io.clone();
    let io_for_active_rovers = io.clone();
    let io_for_voice = io.clone();
    let io_for_media = io.clone();
    let io_for_power = io.clone();

    io.ns("/", move |socket: SocketRef, TryData::<AuthCredentials>(auth)| {
        let user_collection = user_collection.clone();
        let jwt_secret = jwt_secret.clone();
        let shared_state = shared_state.clone();
        let node_handle = node_handle.clone();
        let tts_config_command_output = tts_config_command_output.clone();

        async move {
        let socket_id = socket.id.to_string();

        // Per-IP rate limit (in addition to per-socket)
        let client_ip = extract_client_ip(&socket.req_parts().headers, trust_proxy);
        if !shared_state.ip_rate_limiter.check_auth_attempt_ip(&client_ip) {
            log_rate_limit_exceeded(&socket_id, "auth_ip");
            tracing::warn!(security_event = "ip_rate_limit_exceeded", client_ip = %client_ip, "Per-IP auth rate limit exceeded");
            socket.emit("auth_error", serde_json::json!({"reason": "rate_limited"})).ok();
            socket.disconnect().ok();
            return;
        }

        // Check rate limit for authentication attempts
        if !shared_state.auth_rate_limiter.check_auth_attempt(&socket_id) {
            log_rate_limit_exceeded(&socket_id, "auth");
            socket.emit("auth_error", serde_json::json!({"reason": "rate_limited"})).ok();
            socket.disconnect().ok();
            return;
        }

        let credentials = match auth {
            Ok(c) => c,
            Err(_) => {
                log_auth_attempt(&socket_id, "unknown", false);
                socket.emit("auth_error", serde_json::json!({"reason": "invalid_credentials"})).ok();
                socket.disconnect().ok();
                return;
            }
        };

        let username_for_log = credentials.username.clone();
        let token_ref = credentials.token.as_deref();

        match security::authenticate_and_issue_token(
            token_ref,
            &credentials.username,
            &credentials.password,
            &user_collection,
            &jwt_secret,
            session_ttl_secs,
        ).await {
            Ok((token, claims)) => {
                let sub = claims.sub.clone();
                log_auth_attempt(&socket_id, &sub, true);
                socket.emit("auth_token", token).ok();
                shared_state.session_registry.register(&socket_id, claims);
                if let Err(error) = socket.join(AUTHENTICATED_ROOM) {
                    tracing::error!(%error, "Failed to join authenticated Socket.IO room");
                    shared_state.session_registry.remove(&socket_id);
                    socket.disconnect().ok();
                    return;
                }
                shared_state.auth_rate_limiter.reset(&socket_id);
                tracing::info!("Client authenticated and connected: {} (user={})", socket_id, sub);
            }
            Err(reason) => {
                log_auth_attempt(&socket_id, &username_for_log, false);
                socket.emit("auth_error", serde_json::json!({"reason": reason.as_str()})).ok();
                socket.disconnect().ok();
                return;
            }
        }

        // New sockets start at the fleet default; their media selections are independent.
        let fleet_status = shared_state.fleet_status.lock().unwrap().clone();
        let selected_entity = fleet_status.selected_entity.clone();
        let client_state = ClientState::new(socket_id.clone(), selected_entity.clone());
        shared_state.video_clients.lock().unwrap().push(client_state);
        socket.emit("fleet_status", fleet_status).ok();
        if !selected_entity.is_empty() {
            let media_state = current_entity_media_state(&shared_state, &selected_entity);
            emit_media_state(&socket, &media_state);
        }
        emit_tts_config_state(&socket, &current_tts_config_state(&shared_state));
        for status in current_voice_statuses(&shared_state) {
            emit_voice_status(&socket, &status);
        }

        // STT status is authoritative and process-wide. Reconnects either receive
        // the cached lifecycle state or trigger a fresh response from central STT.
        if let Some(status) = shared_state.stt_bridge.cached_status() {
            socket.emit("stt_status", status).ok();
        } else {
            shared_state.stt_bridge.request_status();
        }

        for status in shared_state.recording.status_snapshot() {
            emit_recording_event(&socket, "recording_session_status", status);
        }
        for snapshot in shared_state.power_client.cached_snapshots() {
            emit_power_state(&socket, &snapshot);
        }
        recording_schedule_gateway::register(&socket, &socket_id, shared_state.clone());

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        let io_for_power_clone = io_for_power.clone();
        socket.on("power_command", move |socket: SocketRef, Data::<Value>(data)| {
            if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                socket
                    .emit("auth_error", serde_json::json!({"reason": "token_expired"}))
                    .ok();
                socket.disconnect().ok();
                return;
            }
            if !shared_state_clone
                .command_rate_limiter
                .check_command(&socket_id_clone)
            {
                log_rate_limit_exceeded(&socket_id_clone, "power_command");
                return;
            }
            touch_activity(&shared_state_clone.video_clients, &socket_id_clone);

            let req = match serde_json::from_value::<PowerCommandRequest>(data.clone()) {
                Ok(req) => req,
                Err(error) => {
                    let fallback_id = data
                        .get("request_id")
                        .and_then(|v| v.as_str())
                        .filter(|id| uuid::Uuid::parse_str(id).is_ok())
                        .map(str::to_owned)
                        .unwrap_or_else(|| uuid::Uuid::nil().to_string());
                    log_validation_error(&socket_id_clone, &format!("power command: {error}"));
                    emit_power_command_result(
                        &socket,
                        &PowerCommandReply {
                            protocol_version: POWER_PROTOCOL_VERSION,
                            request_id: fallback_id,
                            accepted: false,
                            reason_code: Some(PowerReasonCode::InvalidRequest),
                            detail: Some(format!("malformed power_command: {error}")),
                            snapshot: None,
                        },
                    );
                    return;
                }
            };

            let state = shared_state_clone.clone();
            let io_broadcast = io_for_power_clone.clone();
            tokio::spawn(async move {
                let reply = execute_power_command(&state, req).await;
                emit_power_command_result(&socket, &reply);
                if let Some(snapshot) = accepted_reply_snapshot(&reply) {
                    broadcast_power_state(&io_broadcast, &state.session_registry, snapshot);
                }
            });
        });

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        socket.on(
            "recording_session_command",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "recording_session_command");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);
                let command = match serde_json::from_value::<RecordingSessionCommand>(data) {
                    Ok(command) => command,
                    Err(error) => {
                        log_validation_error(&socket_id_clone, &format!("recording command: {error}"));
                        return;
                    }
                };
                if let Err(error) = command.validate() {
                    log_validation_error(&socket_id_clone, &format!("recording command: {error}"));
                    emit_recording_event(
                        &socket,
                        "recording_session_command_result",
                        rejected_recording_command(
                            &command.request_id,
                            RecordingReasonCode::InvalidRequest,
                            &error,
                        ),
                    );
                    return;
                }
                let request_id = command.request_id.clone();
                let consumer_id = recording_consumer_id(&request_id);
                match &command.action {
                    RecordingSessionAction::Start { entity_id, .. } => {
                        if let Err(reason_code) =
                            shared_state_clone.power_client.check_command_allowed(entity_id)
                        {
                            emit_command_rejected(
                                &socket,
                                "recording_session_command",
                                entity_id,
                                reason_code,
                            );
                            emit_recording_event(
                                &socket,
                                "recording_session_command_result",
                                rejected_recording_command(
                                    &request_id,
                                    RecordingReasonCode::InvalidEntity,
                                    reason_code_detail(reason_code),
                                ),
                            );
                            return;
                        }
                        if !is_target_active(&shared_state_clone, entity_id) {
                            emit_recording_event(
                                &socket,
                                "recording_session_command_result",
                                rejected_recording_command(
                                    &request_id,
                                    RecordingReasonCode::InvalidEntity,
                                    "target rover is not active",
                                ),
                            );
                            return;
                        }
                        let scheduled_active = shared_state_clone
                            .scheduled_coordinator
                            .lock()
                            .map(|coordinator| coordinator.has_scheduled_entity(entity_id))
                            .unwrap_or(false);
                        if !scheduled_active && shared_state_clone.recording.active_entities.lock().ok().is_some_and(|active| {
                            active.values().any(|active_entity| active_entity == entity_id)
                        }) {
                            emit_recording_event(
                                &socket,
                                "recording_session_command_result",
                                rejected_recording_command(
                                    &request_id,
                                    RecordingReasonCode::AlreadyRecording,
                                    "rover already has an active recording",
                                ),
                            );
                            return;
                        }
                        if let Err(reason) = shared_state_clone
                            .recording
                            .admit(&request_id, &socket_id_clone, RequestKind::Command)
                        {
                            emit_recording_event(
                                &socket,
                                "recording_session_command_result",
                                rejected_recording_command(&request_id, RecordingReasonCode::ResourceLimit, reason),
                            );
                            return;
                        }
                        // Admission precedes suppression mutation. A full/manual-rejected
                        // command therefore cannot alter the scheduled group's ownership.
                        let deferred = shared_state_clone
                            .scheduled_coordinator
                            .lock()
                            .ok()
                            .and_then(|mut coordinator| coordinator.defer_manual_start(command.clone()));
                        if let Some(effects) = deferred {
                            apply_scheduled_effects(&shared_state_clone, effects);
                            return;
                        }
                        if enqueue_recording_demand(&shared_state_clone, entity_id, &consumer_id, true).is_err()
                            || shared_state_clone.recording.enqueue_command(command.clone()).is_err()
                        {
                            shared_state_clone.recording.take(&request_id);
                            let _ = enqueue_recording_demand(&shared_state_clone, entity_id, &consumer_id, false);
                            emit_recording_event(
                                &socket,
                                "recording_session_command_result",
                                rejected_recording_command(&request_id, RecordingReasonCode::Internal, "recording queue unavailable"),
                            );
                            return;
                        }
                        tracing::info!(action = "recording_start", entity_id, request_id = %request_id, outcome = "queued", "recording request admitted");
                    }
                    RecordingSessionAction::Stop { recording_id } => {
                        if shared_state_clone.recording.active_entity(recording_id).is_none() {
                            emit_recording_event(
                                &socket,
                                "recording_session_command_result",
                                rejected_recording_command(&request_id, RecordingReasonCode::NotFound, "recording session not found"),
                            );
                            return;
                        }
                        if let Err(reason) = shared_state_clone
                            .recording
                            .admit(&request_id, &socket_id_clone, RequestKind::Command)
                        {
                            emit_recording_event(
                                &socket,
                                "recording_session_command_result",
                                rejected_recording_command(&request_id, RecordingReasonCode::ResourceLimit, reason),
                            );
                            return;
                        }
                        let scheduled_stop = shared_state_clone
                            .scheduled_coordinator
                            .lock()
                            .ok()
                            .and_then(|mut coordinator| coordinator.suppress_manual_stop(command.clone()));
                        if let Some(effects) = scheduled_stop {
                            apply_scheduled_effects(&shared_state_clone, effects);
                            return;
                        }
                        if shared_state_clone.recording.enqueue_command(command.clone()).is_err() {
                            shared_state_clone.recording.take(&request_id);
                            emit_recording_event(
                                &socket,
                                "recording_session_command_result",
                                rejected_recording_command(&request_id, RecordingReasonCode::Internal, "recording queue unavailable"),
                            );
                            return;
                        }
                        tracing::info!(action = "recording_stop", clip_id = %recording_id, request_id = %request_id, outcome = "queued", "recording stop admitted");
                    }
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        socket.on(
            "recording_clip_list",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "recording_clip_list");
                    return;
                }
                let query = match serde_json::from_value::<RecordingClipQuery>(data) {
                    Ok(query) => query,
                    Err(error) => {
                        log_validation_error(&socket_id_clone, &format!("recording clip query: {error}"));
                        return;
                    }
                };
                if let Err(error) = query.validate() {
                    emit_recording_event(&socket, "recording_clip_list_result", RecordingClipQueryResult {
                        protocol_version: robo_rover_lib::RECORDING_PROTOCOL_VERSION,
                        request_id: query.request_id,
                        accepted: false,
                        clips: Vec::new(),
                        reason_code: Some(RecordingReasonCode::InvalidRequest),
                        detail: Some(error.chars().take(256).collect()),
                    });
                    return;
                }
                let request_id = query.request_id.clone();
                let admitted = shared_state_clone
                    .recording
                    .admit(&request_id, &socket_id_clone, RequestKind::ClipList);
                if let Err(reason) = admitted {
                    emit_recording_event(&socket, "recording_clip_list_result", RecordingClipQueryResult {
                        protocol_version: robo_rover_lib::RECORDING_PROTOCOL_VERSION,
                        request_id,
                        accepted: false,
                        clips: Vec::new(),
                        reason_code: Some(RecordingReasonCode::ResourceLimit),
                        detail: Some(reason.into()),
                    });
                    return;
                }
                let queued = admitted.is_ok()
                    && shared_state_clone
                        .recording
                        .enqueue_clip_query(query)
                        .is_ok();
                if !queued {
                    shared_state_clone.recording.take(&request_id);
                    emit_recording_event(
                        &socket,
                        "recording_clip_list_result",
                        rejected_recording_clip_query(
                            &request_id,
                            RecordingReasonCode::Internal,
                            "recording queue unavailable",
                        ),
                    );
                    tracing::warn!(action = "recording_clip_list", request_id = %request_id, outcome = "rejected", reason = "queue_full", "recording catalog request rejected");
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        socket.on(
            "recording_playback_ticket",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "recording_playback_ticket");
                    return;
                }
                let request = match serde_json::from_value::<RecordingPlaybackTicketRequest>(data) {
                    Ok(request) => request,
                    Err(error) => {
                        log_validation_error(&socket_id_clone, &format!("recording playback request: {error}"));
                        return;
                    }
                };
                if let Err(error) = request.validate() {
                    tracing::warn!(action = "playback_ticket", request_id = %request.request_id, outcome = "rejected", reason = %error, "invalid playback ticket request");
                    emit_recording_event(
                        &socket,
                        "recording_playback_ticket_result",
                        rejected_recording_playback_ticket(
                            &request.request_id,
                            RecordingReasonCode::InvalidRequest,
                            &error,
                        ),
                    );
                    return;
                }
                let request_id = request.request_id.clone();
                let admitted = shared_state_clone
                    .recording
                    .admit(&request_id, &socket_id_clone, RequestKind::PlaybackTicket);
                if let Err(reason) = admitted {
                    emit_recording_event(
                        &socket,
                        "recording_playback_ticket_result",
                        serde_json::json!({
                            "protocol_version": robo_rover_lib::RECORDING_PROTOCOL_VERSION,
                            "request_id": request_id,
                            "accepted": false,
                            "reason_code": "resource_limit",
                            "detail": reason,
                        }),
                    );
                    return;
                }
                let queued = admitted.is_ok()
                    && shared_state_clone
                        .recording
                        .enqueue_playback_query(request)
                        .is_ok();
                if !queued {
                    shared_state_clone.recording.take(&request_id);
                    tracing::warn!(action = "playback_ticket", request_id = %request_id, outcome = "rejected", reason = "queue_full", "playback ticket request rejected");
                    emit_recording_event(
                        &socket,
                        "recording_playback_ticket_result",
                        rejected_recording_playback_ticket(
                            &request_id,
                            RecordingReasonCode::Internal,
                            "recording queue unavailable",
                        ),
                    );
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        socket.on(
            "recording_delete",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "recording_delete");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);
                let request = match serde_json::from_value::<RecordingDeleteRequest>(data) {
                    Ok(request) => request,
                    Err(error) => {
                        log_validation_error(&socket_id_clone, &format!("recording delete: {error}"));
                        return;
                    }
                };
                if let Err(error) = request.validate() {
                    emit_recording_event(&socket, "recording_delete_result", rejected_recording_delete(&request.request_id, RecordingReasonCode::InvalidRequest, &error));
                    return;
                }
                let request_id = request.request_id.clone();
                if let Err(reason) = shared_state_clone.recording.admit(&request_id, &socket_id_clone, RequestKind::Delete) {
                    emit_recording_event(&socket, "recording_delete_result", rejected_recording_delete(&request_id, RecordingReasonCode::ResourceLimit, reason));
                    return;
                }
                let queued = shared_state_clone.recording.enqueue_delete_query(request).is_ok();
                if !queued {
                    shared_state_clone.recording.take(&request_id);
                    emit_recording_event(&socket, "recording_delete_result", rejected_recording_delete(&request_id, RecordingReasonCode::Internal, "recording delete queue unavailable"));
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        socket.on("arm_command", move |socket: SocketRef, Data::<Value>(data)| {
            if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                socket.disconnect().ok();
                return;
            }
            if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                log_rate_limit_exceeded(&socket_id_clone, "arm_command");
                return;
            }
            touch_activity(&shared_state_clone.video_clients, &socket_id_clone);
            let target = selected_target_entity(&shared_state_clone);
            if !check_socket_command_allowed(&shared_state_clone, &socket, "arm_command", &target)
            {
                return;
            }

            if let Ok(web_cmd) = serde_json::from_value::<WebArmCommand>(data) {
                // Validate joint positions if present
                if let Some(ref positions) = web_cmd.joint_positions {
                    let joint_values = [
                        positions.shoulder_pan, positions.shoulder_lift, positions.elbow_flex,
                        positions.wrist_flex, positions.wrist_roll, positions.gripper
                    ];
                    for (i, &angle) in joint_values.iter().enumerate() {
                        if let Err(e) = security::validation::validate_joint_position(angle) {
                            log_validation_error(&socket_id_clone, &format!("Arm joint {}: {}", i, e));
                            tracing::warn!("Arm command validation failed: {}", e);
                            return;
                        }
                    }
                }

                tracing::debug!("Received arm command: {:?}", web_cmd.command_type);
                push_and_notify(
                    &shared_state_clone.arm_command_queue,
                    &shared_state_clone.arm_command_notify,
                    web_cmd,
                );
            }
        });

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        socket.on(
            "rover_command",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "rover_command");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);
                let target = selected_target_entity(&shared_state_clone);
                if !check_socket_command_allowed(
                    &shared_state_clone,
                    &socket,
                    "rover_command",
                    &target,
                ) {
                    return;
                }

                if let Ok(web_cmd) = serde_json::from_value::<WebRoverCommand>(data) {
                    // Validate wheel velocities if present
                    let wheels = [web_cmd.wheel1, web_cmd.wheel2, web_cmd.wheel3, web_cmd.wheel4];
                    for (i, wheel_opt) in wheels.iter().enumerate() {
                        if let Some(velocity) = wheel_opt {
                            if let Err(e) = security::validation::validate_wheel_velocity(*velocity) {
                                log_validation_error(&socket_id_clone, &format!("Wheel {}: {}", i+1, e));
                                tracing::warn!("Rover command validation failed: {}", e);
                                return;
                            }
                        }
                    }

                    tracing::debug!("Received rover command: {:?}", web_cmd.command_type);
                    push_and_notify(
                        &shared_state_clone.rover_command_queue,
                        &shared_state_clone.rover_command_notify,
                        web_cmd,
                    );
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        let io_for_media_clone = io_for_media.clone();
        socket.on(
            "camera_control",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "camera_control");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);
                let target = client_media_entity(&shared_state_clone, &socket_id_clone);
                if let Ok(web_cmd) = serde_json::from_value::<WebCameraCommand>(data) {
                    if camera_control_requires_active_power(&web_cmd)
                        && !check_socket_command_allowed(
                            &shared_state_clone,
                            &socket,
                            "camera_control",
                            &target,
                        )
                    {
                        return;
                    }
                    tracing::debug!("Received camera control: {:?}", web_cmd.command);
                    for state in apply_camera_control(&shared_state_clone, &socket_id_clone, &web_cmd) {
                        broadcast_media_state(
                            &io_for_media_clone,
                            &shared_state_clone.session_registry,
                            &state,
                        );
                    }
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        let io_for_media_clone = io_for_media.clone();
        socket.on(
            "stream_control",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "stream_control");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);
                let target = client_media_entity(&shared_state_clone, &socket_id_clone);
                if let Ok(web_cmd) = serde_json::from_value::<WebStreamControlCommand>(data) {
                    if stream_control_requires_active_power(&web_cmd)
                        && !check_socket_command_allowed(
                            &shared_state_clone,
                            &socket,
                            "stream_control",
                            &target,
                        )
                    {
                        return;
                    }
                    for state in apply_stream_control(&shared_state_clone, &socket_id_clone, &web_cmd) {
                        broadcast_media_state(
                            &io_for_media_clone,
                            &shared_state_clone.session_registry,
                            &state,
                        );
                    }
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        let io_for_media_clone = io_for_media.clone();
        socket.on(
            "audio_control",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "audio_control");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);
                let target = client_media_entity(&shared_state_clone, &socket_id_clone);
                if let Ok(web_cmd) = serde_json::from_value::<WebAudioCommand>(data) {
                    if audio_control_requires_active_power(&web_cmd)
                        && !check_socket_command_allowed(
                            &shared_state_clone,
                            &socket,
                            "audio_control",
                            &target,
                        )
                    {
                        return;
                    }
                    tracing::debug!("Received audio control: {:?}", web_cmd.command);
                    for state in apply_audio_control(&shared_state_clone, &socket_id_clone, &web_cmd) {
                        broadcast_media_state(
                            &io_for_media_clone,
                            &shared_state_clone.session_registry,
                            &state,
                        );
                    }
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        socket.on(
            "tracking_command",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "tracking_command");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);
                let target = selected_target_entity(&shared_state_clone);
                if !check_socket_command_allowed(
                    &shared_state_clone,
                    &socket,
                    "tracking_command",
                    &target,
                ) {
                    return;
                }
                if let Ok(web_cmd) = serde_json::from_value::<WebTrackingCommand>(data) {
                    tracing::debug!("Received tracking command: {:?}", web_cmd.command_type);
                    push_and_notify(
                        &shared_state_clone.tracking_command_queue,
                        &shared_state_clone.tracking_command_notify,
                        web_cmd,
                    );
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        let io_for_voice_clone = io_for_voice.clone();
        socket.on(
            "tts_config_update",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone
                    .tts_config_rate_limiter
                    .check_command(&socket_id_clone)
                {
                    log_rate_limit_exceeded(&socket_id_clone, "tts_config_update");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);

                let update = match serde_json::from_value::<TtsConfigUpdate>(data) {
                    Ok(update) => update,
                    Err(error) => {
                        log_validation_error(&socket_id_clone, &format!("TTS config: {error}"));
                        emit_tts_config_state(&socket, &current_tts_config_state(&shared_state_clone));
                        return;
                    }
                };

                if let Err(error) = update.validate() {
                    log_validation_error(&socket_id_clone, &format!("TTS config: {error}"));
                    emit_tts_config_state(&socket, &current_tts_config_state(&shared_state_clone));
                    return;
                }

                let outcome = {
                    let runtime = shared_state_clone.voice_runtime.lock().unwrap();
                    runtime.preview_config_update(update, current_timestamp_ms())
                };

                match outcome {
                    ConfigUpdateOutcome::Accepted { command, .. } => {
                        if !send_tts_config_command(
                            &node_handle,
                            &tts_config_command_output,
                            &command,
                        ) {
                            tracing::error!("failed to send tts_config_command to Dora");
                            emit_tts_config_state(
                                &socket,
                                &current_tts_config_state(&shared_state_clone),
                            );
                            return;
                        }

                        let state = {
                            let mut runtime = shared_state_clone.voice_runtime.lock().unwrap();
                            match runtime.commit_config_command(command) {
                                ConfigUpdateOutcome::Accepted { state, .. } => state,
                                ConfigUpdateOutcome::Stale { state } => state,
                            }
                        };
                        broadcast_tts_config_state(
                            &io_for_voice_clone,
                            &shared_state_clone.session_registry,
                            &state,
                        );
                    }
                    ConfigUpdateOutcome::Stale { state } => emit_tts_config_state(&socket, &state),
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        socket.on(
            "tts_command",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "tts_command");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);

                match serde_json::from_value::<WebTtsCommand>(data) {
                    Ok(web_cmd) => {
                        let selected_target = selected_target_entity(&shared_state_clone);
                        let tts_command = convert_web_command_to_tts_command(&web_cmd);
                        if let Err(reason_code) = shared_state_clone
                            .power_client
                            .check_command_allowed(&selected_target)
                        {
                            emit_command_rejected(
                                &socket,
                                "tts_command",
                                &selected_target,
                                reason_code,
                            );
                            emit_tts_ack(
                                &socket,
                                &build_tts_ack(
                                    &tts_command.command_id,
                                    &selected_target,
                                    TtsAckState::Rejected,
                                    Some(VoiceReasonCode::VoiceNotReady),
                                    Some(reason_code_detail(reason_code).to_string()),
                                ),
                            );
                            return;
                        }
                        // Validate TTS text
                        if let Err(e) = security::validation::validate_tts_text(&web_cmd.text) {
                            log_validation_error(&socket_id_clone, &format!("TTS text: {}", e));
                            tracing::warn!("TTS command validation failed: {}", e);
                            emit_tts_ack(
                                &socket,
                                &build_tts_ack(
                                    &tts_command.command_id,
                                    &selected_target,
                                    TtsAckState::Rejected,
                                    Some(VoiceReasonCode::InvalidCommand),
                                    Some("invalid tts text".to_string()),
                                ),
                            );
                            return;
                        }
                        if !is_target_active(&shared_state_clone, &selected_target) {
                            tracing::warn!(
                                target_entity = %selected_target,
                                command_id = %tts_command.command_id,
                                "Rejected TTS command because selected rover is inactive"
                            );
                            emit_tts_ack(
                                &socket,
                                &build_tts_ack(
                                    &tts_command.command_id,
                                    &selected_target,
                                    TtsAckState::Rejected,
                                    Some(VoiceReasonCode::VoiceNotReady),
                                    Some("selected rover is not active".to_string()),
                                ),
                            );
                            return;
                        }
                        if is_walkie_active(&shared_state_clone, &selected_target) {
                            tracing::warn!(
                                target_entity = %selected_target,
                                command_id = %tts_command.command_id,
                                "Rejected TTS command because walkie is active"
                            );
                            emit_tts_ack(
                                &socket,
                                &build_tts_ack(
                                    &tts_command.command_id,
                                    &selected_target,
                                    TtsAckState::Rejected,
                                    Some(VoiceReasonCode::WalkieActive),
                                    Some("walkie stream is active".to_string()),
                                ),
                            );
                            return;
                        }

                        tracing::info!(
                            target_entity = %selected_target,
                            command_id = %tts_command.command_id,
                            text_len = web_cmd.text.len(),
                            "Accepted TTS command from authenticated socket"
                        );
                        emit_tts_ack(
                            &socket,
                            &build_tts_ack(
                                &tts_command.command_id,
                                &selected_target,
                                TtsAckState::Accepted,
                                None,
                                None,
                            ),
                        );
                        push_and_notify(
                            &shared_state_clone.tts_command_queue,
                            &shared_state_clone.tts_command_notify,
                            tts_command,
                        );
                    }
                    Err(error) => {
                        tracing::warn!(%error, "Rejected malformed tts_command payload");
                    }
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        socket.on(
            "audio_stream",
            move |socket: SocketRef,
                  TryData::<WalkieAudioFrameMetadata>(metadata),
                  Bin(attachments)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "audio_stream");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);
                let target = selected_target_entity(&shared_state_clone);
                if !check_socket_command_allowed(
                    &shared_state_clone,
                    &socket,
                    "audio_stream",
                    &target,
                ) {
                    return;
                }
                let metadata = match metadata {
                    Ok(metadata) => metadata,
                    Err(error) => {
                        if let Ok(mut ingress) = shared_state_clone.walkie_ingress.lock() {
                            ingress.record_malformed_metadata();
                        }
                        log_validation_error(
                            &socket_id_clone,
                            &format!("Walkie metadata: {error}"),
                        );
                        return;
                    }
                };
                let now = Instant::now();
                let admitted = shared_state_clone
                    .walkie_ingress
                    .lock()
                    .map_err(|_| "walkie ingress lock poisoned".to_string())
                    .and_then(|mut ingress| {
                        ingress.admit(&socket_id_clone, metadata, attachments, now)
                    });
                if let Err(error) = admitted {
                    log_validation_error(
                        &socket_id_clone,
                        &format!("Walkie frame: {error}"),
                    );
                    return;
                }
                shared_state_clone.walkie_notify.notify_one();
                let selected_target = selected_target_entity(&shared_state_clone);
                if is_target_active(&shared_state_clone, &selected_target) {
                    if let Ok(mut admission) = shared_state_clone.voice_admission.lock() {
                        admission.note_walkie_frame(&selected_target, now);
                    }
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        socket.on(
            "voice_command_control",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "voice_command_control");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);
                let target = selected_target_entity(&shared_state_clone);
                if !check_socket_command_allowed(
                    &shared_state_clone,
                    &socket,
                    "voice_command_control",
                    &target,
                ) {
                    return;
                }
                let control = match serde_json::from_value::<VoiceCommandControl>(data) {
                    Ok(control) => control,
                    Err(error) => {
                        log_validation_error(
                            &socket_id_clone,
                            &format!("Voice control: {error}"),
                        );
                        return;
                    }
                };
                let selected_target = matches!(&control, VoiceCommandControl::Start { .. })
                    .then(|| {
                        shared_state_clone
                            .fleet_status
                            .lock()
                            .ok()
                            .map(|status| status.selected_entity.clone())
                    })
                    .flatten();
                let target_is_active = selected_target.as_ref().is_some_and(|target| {
                    shared_state_clone
                        .active_rovers_status
                        .lock()
                        .map(|status| status.active_rovers.contains(target))
                        .unwrap_or(false)
                });
                if let Err(error) = shared_state_clone.stt_bridge.handle_control(
                    &socket_id_clone,
                    control,
                    selected_target.as_deref(),
                    target_is_active,
                ) {
                    log_validation_error(&socket_id_clone, &format!("Voice control: {error}"));
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        socket.on(
            "voice_command_audio",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "voice_command_audio");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);
                handle_voice_command_audio_ingress(
                    &shared_state_clone,
                    &socket_id_clone,
                    data,
                    |payload| {
                        if let Err(error) = socket.emit("command_rejected", payload) {
                            tracing::warn!(%error, command = "voice_command_audio", "failed to emit command_rejected");
                        }
                    },
                );
            },
        );

        let shared_state_clone = shared_state.clone();
        socket.on(
            "performance_control",
            move |_socket: SocketRef, Data::<Value>(data)| {
                if let Some(enabled) = data.get("enabled").and_then(|v| v.as_bool()) {
                    tracing::info!("Performance monitoring {}", if enabled { "enabled" } else { "disabled" });
                    *shared_state_clone.performance_monitoring_enabled.lock().unwrap() = enabled;
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        let io_for_fleet_clone = io_for_fleet.clone();
        socket.on(
            "fleet_select",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "fleet_select");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);
                if let Ok(select_cmd) = serde_json::from_value::<FleetSelectCommand>(data) {
                    tracing::info!("Fleet select requested: {}", select_cmd.entity_id);
                    if let Some((status_clone, media_states)) =
                        apply_fleet_select(&shared_state_clone, &socket_id_clone, &select_cmd)
                    {
                        io_for_fleet_clone.emit("fleet_status", status_clone).ok();
                        for media_state in media_states {
                            broadcast_media_state(
                                &io_for_fleet_clone,
                                &shared_state_clone.session_registry,
                                &media_state,
                            );
                        }
                        tracing::info!("Fleet selection updated and broadcast to all clients");
                    }
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let socket_id_clone = socket_id.clone();
        let io_for_active_rovers = io_for_active_rovers.clone();
        let io_for_voice_clone = io_for_voice.clone();
        socket.on(
            "fleet_subscription",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !shared_state_clone.session_registry.is_valid(&socket_id_clone) {
                    socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                if !shared_state_clone.command_rate_limiter.check_command(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "fleet_subscription");
                    return;
                }
                touch_activity(&shared_state_clone.video_clients, &socket_id_clone);
                if let Ok(sub_cmd) = serde_json::from_value::<WebFleetSubscriptionCommand>(data) {
                    tracing::info!("Fleet subscription command: action={}", sub_cmd.action);

                    // Add to queue for processing by Dora task
                    push_and_notify(
                        &shared_state_clone.fleet_subscription_command_queue,
                        &shared_state_clone.fleet_subscription_notify,
                        sub_cmd.clone(),
                    );

                    // Update active rovers status in memory
                    let mut active_rovers = shared_state_clone.active_rovers_status.lock().unwrap();

                    match sub_cmd.action.as_str() {
                        "activate" => {
                            if let Some(entity_id) = &sub_cmd.entity_id {
                                if !active_rovers.active_rovers.contains(entity_id) {
                                    active_rovers.active_rovers.push(entity_id.clone());
                                    active_rovers.timestamp = SystemTime::now()
                                        .duration_since(UNIX_EPOCH)
                                        .unwrap()
                                        .as_millis() as u64;
                                    tracing::info!("Activated rover: {}", entity_id);
                                }
                            }
                        }
                        "deactivate" => {
                            if let Some(entity_id) = &sub_cmd.entity_id {
                                active_rovers.active_rovers.retain(|id| id != entity_id);
                                active_rovers.timestamp = SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .unwrap()
                                    .as_millis() as u64;
                                tracing::info!("Deactivated rover: {}", entity_id);
                            }
                        }
                        "set_active" => {
                            if let Some(entity_ids) = &sub_cmd.entity_ids {
                                active_rovers.active_rovers = entity_ids.clone();
                                active_rovers.timestamp = SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .unwrap()
                                    .as_millis() as u64;
                                tracing::info!("Set active rovers: {:?}", entity_ids);
                            }
                        }
                        _ => {
                            tracing::warn!("Unknown fleet subscription action: {}", sub_cmd.action);
                        }
                    }

                    // Broadcast updated active rovers status to all clients
                    let status_clone = active_rovers.clone();
                    drop(active_rovers); // Release lock before async operation

                    io_for_active_rovers
                        .emit("active_rovers_status", &status_clone)
                        .ok();
                    let voice_state = {
                        let mut runtime = shared_state_clone.voice_runtime.lock().unwrap();
                        runtime.sync_active_rovers(status_clone.active_rovers.clone());
                        runtime.config_state(current_timestamp_ms())
                    };
                    broadcast_tts_config_state(
                        &io_for_voice_clone,
                        &shared_state_clone.session_registry,
                        &voice_state,
                    );
                    tracing::info!("Active rovers status updated and broadcast");
                }
            },
        );

        // auth_refresh: client proactively refreshes its token before expiry
        let jwt_secret_clone = jwt_secret.clone();
        let session_registry_clone = shared_state.session_registry.clone();
        let auth_rate_limiter_clone = shared_state.auth_rate_limiter.clone();
        let socket_id_clone = socket_id.clone();
        socket.on(
            "auth_refresh",
            move |socket: SocketRef, Data::<Value>(data)| {
                if !auth_rate_limiter_clone.check_auth_attempt(&socket_id_clone) {
                    log_rate_limit_exceeded(&socket_id_clone, "auth_refresh");
                    socket.emit("auth_error", serde_json::json!({"reason": "rate_limited"})).ok();
                    socket.disconnect().ok();
                    return;
                }
                let current_token = data.get("token").and_then(|v| v.as_str()).unwrap_or("");
                match security::jwt::validate_token(current_token, &jwt_secret_clone) {
                    Ok(old_claims) => {
                        match security::jwt::generate_token(
                            &old_claims.sub,
                            &old_claims.role,
                            &jwt_secret_clone,
                            session_ttl_secs,
                        ) {
                            Ok((new_token, new_claims)) => {
                                session_registry_clone.register(&socket_id_clone, new_claims);
                                socket.emit("auth_token", new_token).ok();
                                tracing::debug!("Token refreshed for: {}", socket_id_clone);
                            }
                            Err(e) => {
                                tracing::error!("Token refresh generation failed: {}", e);
                                socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                                socket.disconnect().ok();
                            }
                        }
                    }
                    Err(_) => {
                        session_registry_clone.remove(&socket_id_clone);
                        socket.emit("auth_error", serde_json::json!({"reason": "token_expired"})).ok();
                        socket.disconnect().ok();
                    }
                }
            },
        );

        let shared_state_clone = shared_state.clone();
        let io_for_disconnect = io_for_media.clone();
        socket.on_disconnect(move |socket: SocketRef| {
            let socket_id = socket.id.to_string();
            tracing::info!("Client disconnected: {}", socket_id);

            let updated_media_states = remove_browser_media_demand(&shared_state_clone, &socket_id);
            let stopped_voice_streams = shared_state_clone.stt_bridge.close_owner(&socket_id);
            if stopped_voice_streams > 0 {
                tracing::info!(
                    stopped_voice_streams,
                    "Flushing browser speech streams for disconnected client"
                );
            }
            shared_state_clone.session_registry.remove(&socket_id);
            for media_state in updated_media_states {
                broadcast_media_state(
                    &io_for_disconnect,
                    &shared_state_clone.session_registry,
                    &media_state,
                );
            }
            if let Ok(mut ingress) = shared_state_clone.walkie_ingress.lock() {
                ingress.remove_socket(&socket_id);
            }
            // Process-level cumulative: this client's per-client counters
            // are dropped by `remove_browser_media_demand`, but
            // the cumulative counters in `SharedState` retain all of the
            // work the bridge did for this client during its lifetime.
            shared_state_clone.audio_counters.record_client_disconnect();
        });

        } // end async move
    });

    (io, layer)
}

async fn security_headers(req: axum::http::Request<Body>, next: middleware::Next) -> Response {
    let mut response = next.run(req).await;
    let h = response.headers_mut();
    h.insert("x-frame-options", HeaderValue::from_static("DENY"));
    h.insert(
        "x-content-type-options",
        HeaderValue::from_static("nosniff"),
    );
    h.insert(
        "strict-transport-security",
        HeaderValue::from_static("max-age=31536000; includeSubDomains"),
    );
    h.insert("referrer-policy", HeaderValue::from_static("no-referrer"));
    response
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = init_tracing();
    dotenv::dotenv().ok();

    tracing::info!("Starting Web Bridge...");

    // MongoDB startup
    let mongodb_uri =
        env::var("MONGODB_URI").unwrap_or_else(|_| "mongodb://localhost:27017".to_string());
    let mongodb_database = env::var("MONGODB_DATABASE").unwrap_or_else(|_| "db".to_string());

    tracing::info!(
        "Connecting to MongoDB at {}, database: {}",
        mongodb_uri,
        mongodb_database
    );
    let db = security::connect_db(&mongodb_uri, &mongodb_database)
        .await
        .map_err(|e| {
            tracing::error!("MongoDB connection failed: {}", e);
            e
        })?;
    let user_collection: Arc<Collection<security::User>> =
        Arc::new(db.collection("roboControlUser"));

    security::ensure_indexes(&user_collection).await?;
    security::seed_admin_user(&user_collection).await?;
    let schedule_feedback_spool = RecordingScheduleFeedbackSpool::from_database(db.clone());
    schedule_feedback_spool.ensure_indexes().await?;

    // Default credential guard
    let allow_default =
        env::var("ALLOW_DEFAULT_CREDENTIALS").unwrap_or_else(|_| "false".to_string()) == "true";
    if !allow_default {
        if let Ok(Some(admin)) = security::find_user(&user_collection, "admin").await {
            let still_default = tokio::task::spawn_blocking(move || {
                security::verify_password_blocking("password", &admin.password_hash)
            })
            .await
            .unwrap_or(false);

            if still_default {
                tracing::error!(
                    "FATAL: admin account still uses default password. \
                     Change it or set ALLOW_DEFAULT_CREDENTIALS=true"
                );
                std::process::exit(1);
            }
        }
    }

    let jwt_secret = Arc::new(load_or_generate_jwt_secret());
    let session_ttl_secs = env::var("SESSION_TTL_SECONDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3600u64);
    let trust_proxy =
        env::var("TRUST_PROXY_HEADERS").unwrap_or_else(|_| "false".to_string()) == "true";
    let idle_timeout_secs = env::var("IDLE_TIMEOUT_SECONDS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(1800);

    let (node, mut events) = DoraNode::init_from_env()?;
    let arm_command_output = DataId::from("arm_command".to_owned());
    let rover_command_output = DataId::from("rover_command".to_owned());
    let targeted_media_control_output = DataId::from("targeted_media_control".to_owned());
    let tracking_command_output = DataId::from("tracking_command".to_owned());
    let tts_command_output = DataId::from("tts_command".to_owned());
    let tts_config_command_output = DataId::from("tts_config_command".to_owned());
    let audio_stream_output = DataId::from("audio_stream".to_owned());
    let stt_outputs = SttOutputIds {
        audio: DataId::from("voice_command_audio".to_owned()),
        control: DataId::from("voice_command_control".to_owned()),
        status_request: DataId::from("stt_status_request".to_owned()),
    };
    let fleet_subscription_command_output = DataId::from("fleet_subscription_command".to_owned());
    let fleet_select_command_output = DataId::from("fleet_select_command".to_owned());
    let recording_session_command_output = DataId::from("recording_session_command".to_owned());
    let recording_clip_query_output = DataId::from("recording_clip_query".to_owned());
    let recording_playback_ticket_output = DataId::from("recording_playback_ticket".to_owned());
    let recording_delete_output = DataId::from("recording_delete".to_owned());
    let recording_schedule_command_output = DataId::from("recording_schedule_command".to_owned());
    let recording_schedule_query_output = DataId::from("recording_schedule_query".to_owned());
    let scheduler_feedback_output =
        DataId::from("recording_scheduler_recorder_feedback".to_owned());
    let reconciliation_request_output = DataId::from("recording_reconciliation_request".to_owned());
    let reconciliation_snapshot_output =
        DataId::from("recording_reconciliation_snapshot".to_owned());

    let node_handle = Arc::new(Mutex::new(node));
    let shared_state = SharedState::new(schedule_feedback_spool);
    let standalone_media_entity = (env::var("MODE").as_deref() == Ok("standalone")).then(|| {
        shared_state
            .fleet_status
            .lock()
            .unwrap()
            .selected_entity
            .clone()
    });
    let (io, layer) = setup_socketio(
        shared_state.clone(),
        node_handle.clone(),
        tts_config_command_output.clone(),
        user_collection,
        jwt_secret.clone(),
        session_ttl_secs,
        trust_proxy,
    );
    let io_handle = Arc::new(Mutex::new(Some(io.clone())));

    let (power_transition_tx, mut power_transition_rx) =
        tokio::sync::mpsc::unbounded_channel::<PowerStateTransition>();
    shared_state
        .power_client
        .set_transition_sender(power_transition_tx.clone());
    if let Err(err) = shared_state.power_client.fetch_states().await {
        tracing::debug!(%err, "initial power_service state fetch deferred to SSE");
    }
    let power_sse_io = io.clone();
    let power_sse_sessions = shared_state.session_registry.clone();
    let power_sse_handle = shared_state
        .power_client
        .clone()
        .spawn_power_event_listener(
            power_transition_tx,
            Arc::new(move |snapshot| {
                broadcast_power_state(&power_sse_io, &power_sse_sessions, snapshot);
            }),
        );
    let power_transition_state = shared_state.clone();
    let power_transition_handle = tokio::spawn(async move {
        while let Some(transition) = power_transition_rx.recv().await {
            handle_power_transition(&power_transition_state, transition);
        }
    });

    // Background sweep: disconnect sessions whose JWT has expired
    let sweep_registry = shared_state.session_registry.clone();
    let sweep_clients = shared_state.video_clients.clone();
    let sweep_media_registry = shared_state.media_demand_registry.clone();
    let sweep_media_queue = shared_state.targeted_media_control_queue.clone();
    let sweep_media_notify = shared_state.targeted_media_control_notify.clone();
    let sweep_audio_counters = shared_state.audio_counters.clone();
    let sweep_stt = shared_state.stt_bridge.clone();
    let sweep_io = io.clone();
    let session_sweep_handle = tokio::spawn(async move {
        tracing::info!("Session sweep task started (interval: 60s)");
        loop {
            tokio::time::sleep(Duration::from_secs(60)).await;
            let expired = sweep_registry.sweep_expired();
            for socket_id in expired {
                tracing::debug!("Sweep: disconnecting expired session {}", socket_id);
                let updated_media_states = release_browser_media_demand(
                    &sweep_clients,
                    &sweep_media_registry,
                    &sweep_media_queue,
                    &sweep_media_notify,
                    &socket_id,
                );
                for media_state in updated_media_states {
                    broadcast_media_state(&sweep_io, &sweep_registry, &media_state);
                }
                sweep_stt.close_owner(&socket_id);
                // Process-level cumulative: sweep-driven disconnects must
                // count toward the lifetime client_disconnects total, and
                // the per-client counters we just dropped are still
                // represented in the cumulative emit totals.
                sweep_audio_counters.record_client_disconnect();
                if let Ok(sid) = socket_id.parse() {
                    if let Some(ns) = sweep_io.of("/") {
                        if let Some(socket) = ns.get_socket(sid) {
                            socket
                                .emit("auth_error", serde_json::json!({"reason": "token_expired"}))
                                .ok();
                            socket.disconnect().ok();
                        }
                    }
                }
            }
        }
    });

    // Background sweep: disconnect idle clients exceeding IDLE_TIMEOUT_SECONDS
    let idle_clients = shared_state.video_clients.clone();
    let idle_session_registry = shared_state.session_registry.clone();
    let idle_media_registry = shared_state.media_demand_registry.clone();
    let idle_media_queue = shared_state.targeted_media_control_queue.clone();
    let idle_media_notify = shared_state.targeted_media_control_notify.clone();
    let idle_audio_counters = shared_state.audio_counters.clone();
    let idle_stt = shared_state.stt_bridge.clone();
    let idle_io = io.clone();
    let idle_sweep_handle = tokio::spawn(async move {
        tracing::info!(
            "Idle sweep task started (timeout: {}s, interval: 60s)",
            idle_timeout_secs
        );
        let timeout = Duration::from_secs(idle_timeout_secs);
        loop {
            tokio::time::sleep(Duration::from_secs(60)).await;
            let idle_ids: Vec<String> = {
                // Snapshot (socket_id, elapsed) under the outer lock, then release.
                // last_activity.lock() is always acquired after video_clients.lock() so
                // lock ordering is consistent and deadlock-free.
                let clients = idle_clients.lock().unwrap();
                clients
                    .iter()
                    .filter_map(|c| {
                        let elapsed = c.last_activity.lock().unwrap().elapsed();
                        if elapsed >= timeout {
                            Some(c.socket_id.clone())
                        } else {
                            None
                        }
                    })
                    .collect()
            };
            for socket_id in idle_ids {
                tracing::info!("Idle sweep: disconnecting idle client {}", socket_id);
                let updated_media_states = release_browser_media_demand(
                    &idle_clients,
                    &idle_media_registry,
                    &idle_media_queue,
                    &idle_media_notify,
                    &socket_id,
                );
                idle_stt.close_owner(&socket_id);
                // Process-level cumulative: idle-sweep-driven disconnects
                // must count toward the lifetime client_disconnects total.
                idle_audio_counters.record_client_disconnect();
                if let Ok(sid) = socket_id.parse() {
                    if let Some(ns) = idle_io.of("/") {
                        if let Some(socket) = ns.get_socket(sid) {
                            socket
                                .emit("auth_error", serde_json::json!({"reason": "idle_timeout"}))
                                .ok();
                            socket.disconnect().ok();
                        }
                    }
                }
                for media_state in updated_media_states {
                    broadcast_media_state(&idle_io, &idle_session_registry, &media_state);
                }
            }
        }
    });

    let recording_sweep_io = io.clone();
    let recording_sweep_state = shared_state.clone();
    let recording_sweep_handle = tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            for (request_id, pending) in recording_sweep_state.recording.expire() {
                if pending.kind == RequestKind::Command {
                    release_recording_demand(&recording_sweep_state, &request_id);
                }
                emit_recording_timeout(
                    &recording_sweep_io,
                    &recording_sweep_state,
                    &request_id,
                    &pending,
                );
                tracing::warn!(
                    action = ?pending.kind,
                    request_id = %request_id,
                    outcome = "timeout",
                    reason = "correlation_deadline",
                    "recording request expired"
                );
            }
        }
    });

    // Start Socket.IO and ticketed playback server
    let recording_access_for_http = shared_state.recording_access.clone();
    let socketio_handle = tokio::spawn(async move {
        // Get allowed origins from environment
        let allowed_origins = parse_allowed_origins();
        warn_http_origins(&allowed_origins);
        tracing::info!("CORS allowed origins: {:?}", allowed_origins);

        let cors_layer = if allowed_origins.iter().any(|o| o == "*") {
            // Wildcard: AllowOrigin::list rejects "*", must use permissive()
            tracing::warn!("CORS wildcard origin configured - credentials disabled");
            CorsLayer::permissive()
        } else {
            // Convert to HeaderValue for CORS layer
            let origins: Vec<HeaderValue> = allowed_origins
                .iter()
                .filter_map(|origin| origin.parse().ok())
                .collect();

            if origins.is_empty() {
                tracing::warn!("No valid CORS origins configured, defaulting to localhost");
                CorsLayer::new()
                    .allow_origin([
                        "http://localhost:3000".parse::<HeaderValue>().unwrap(),
                        "http://localhost:5173".parse::<HeaderValue>().unwrap(),
                    ])
                    .allow_methods([Method::GET, Method::POST, Method::HEAD])
                    .allow_headers([
                        axum::http::header::CONTENT_TYPE,
                        axum::http::header::AUTHORIZATION,
                        axum::http::header::ACCEPT,
                        axum::http::header::RANGE,
                    ])
                    .expose_headers([
                        axum::http::header::CONTENT_RANGE,
                        axum::http::header::ACCEPT_RANGES,
                        axum::http::header::CONTENT_LENGTH,
                    ])
                    .allow_credentials(true)
            } else {
                CorsLayer::new()
                    .allow_origin(origins)
                    .allow_methods([Method::GET, Method::POST, Method::HEAD])
                    .allow_headers([
                        axum::http::header::CONTENT_TYPE,
                        axum::http::header::AUTHORIZATION,
                        axum::http::header::ACCEPT,
                        axum::http::header::RANGE,
                    ])
                    .expose_headers([
                        axum::http::header::CONTENT_RANGE,
                        axum::http::header::ACCEPT_RANGES,
                        axum::http::header::CONTENT_LENGTH,
                    ])
                    .allow_credentials(true)
            }
        };

        let app = axum::Router::new()
            .route(
                "/health",
                axum::routing::get(|| async { axum::Json(serde_json::json!({"status": "ok"})) }),
            )
            .route(
                "/recordings/playback/:ticket",
                axum::routing::get(recording_playback::serve_playback)
                    .head(recording_playback::serve_playback),
            )
            .with_state(recording_access_for_http)
            .layer(middleware::from_fn(security_headers))
            .layer(ServiceBuilder::new().layer(cors_layer).layer(layer));

        let bind_address = env::var("BIND_ADDRESS").unwrap_or_else(|_| "127.0.0.1".to_string());
        let port = env::var("SOCKET_IO_PORT").unwrap_or_else(|_| "3030".to_string());
        let addr = format!("{}:{}", bind_address, port);

        tracing::info!("Binding Socket.IO server to: {}", addr);

        let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();

        tracing::info!("Socket.IO server listening on http://{}", addr);
        axum::serve(listener, app).await.unwrap();
    });

    // Process commands
    let node_clone_arm = node_handle.clone();
    let node_clone_rover = node_clone_arm.clone();
    let node_clone_targeted_media = node_clone_arm.clone();
    let node_clone_tracking = node_clone_arm.clone();
    let node_clone_tts = node_clone_arm.clone();
    let node_clone_audio_stream = node_clone_arm.clone();
    let node_clone_stt = node_clone_arm.clone();
    let node_clone_fleet_sub = node_clone_arm.clone();
    let node_clone_recording = node_clone_arm.clone();
    let node_clone_schedule = node_clone_arm.clone();
    let state_clone_arm = shared_state.clone();

    let state_clone_recording = shared_state.clone();
    let recording_processor = tokio::spawn(run_recording_processor_loop(
        state_clone_recording,
        move |message| match message {
            RecordingDoraMessage::SessionCommand(command) => {
                send_dora_json_output(
                    &node_clone_recording,
                    &recording_session_command_output,
                    &command,
                );
            }
            RecordingDoraMessage::ClipQuery(query) => {
                send_dora_json_output(&node_clone_recording, &recording_clip_query_output, &query);
            }
            RecordingDoraMessage::PlaybackQuery(request) => {
                send_dora_json_output(
                    &node_clone_recording,
                    &recording_playback_ticket_output,
                    &request,
                );
            }
            RecordingDoraMessage::DeleteQuery(request) => {
                send_dora_json_output(&node_clone_recording, &recording_delete_output, &request);
            }
        },
    ));

    // Schedule requests retain their bounded in-process admission queue. Recorder
    // feedback is first persisted in Mongo, so a recorder burst cannot starve
    // CRUD/reconciliation work or grow an in-memory retry ledger.
    let state_clone_schedule = shared_state.clone();
    let schedule_processor = tokio::spawn(run_schedule_processor_loop(
        state_clone_schedule.schedule.clone(),
        state_clone_schedule.schedule_feedback_spool.clone(),
        Duration::from_secs(1),
        move |kind, bytes| {
            let output = match kind {
                ScheduleOutputKind::Command => &recording_schedule_command_output,
                ScheduleOutputKind::Query => &recording_schedule_query_output,
                ScheduleOutputKind::Feedback => &scheduler_feedback_output,
            };
            let arrow_data = BinaryArray::from_vec(vec![bytes.as_slice()]);
            node_clone_schedule
                .lock()
                .map_err(|_| "Dora node unavailable".to_owned())
                .and_then(|mut node| {
                    node.send_output(output.clone(), Default::default(), arrow_data)
                        .map_err(|error| error.to_string())
                })
        },
    ));

    let arm_command_processor = tokio::spawn(run_notify_batch_loop(
        state_clone_arm.arm_command_queue.clone(),
        state_clone_arm.arm_command_notify.clone(),
        move |web_cmd| {
            if let Some(arm_cmd) = convert_web_command_to_arm_command(&web_cmd) {
                let cmd_with_metadata = ArmCommandWithMetadata {
                    command: Some(arm_cmd),
                    metadata: create_metadata(),
                };
                send_dora_json_output(&node_clone_arm, &arm_command_output, &cmd_with_metadata);
            }
        },
    ));

    // Process rover commands
    let state_clone_rover = shared_state.clone();
    let rover_command_processor = tokio::spawn(run_notify_batch_loop(
        state_clone_rover.rover_command_queue.clone(),
        state_clone_rover.rover_command_notify.clone(),
        move |web_cmd| {
            if let Some(rover_cmd) = convert_web_command_to_rover_command(&web_cmd) {
                let cmd_with_metadata = RoverCommandWithMetadata {
                    command: rover_cmd,
                    metadata: create_metadata(),
                    target_entity_id: None, // web commands use selected rover
                };
                send_dora_json_output(&node_clone_rover, &rover_command_output, &cmd_with_metadata);
            }
        },
    ));

    // Target-aware media demand never relies on mutable fleet selection.
    let state_clone_targeted_media = shared_state.clone();
    let targeted_media_output_for_processor = targeted_media_control_output.clone();
    let targeted_media_control_processor = tokio::spawn(run_notify_batch_loop(
        state_clone_targeted_media
            .targeted_media_control_queue
            .clone(),
        state_clone_targeted_media
            .targeted_media_control_notify
            .clone(),
        move |control| {
            send_dora_json_output(
                &node_clone_targeted_media,
                &targeted_media_output_for_processor,
                &control,
            );
        },
    ));

    // Process tracking commands
    let state_clone_tracking = shared_state.clone();
    let tracking_command_processor = tokio::spawn(run_notify_batch_loop(
        state_clone_tracking.tracking_command_queue.clone(),
        state_clone_tracking.tracking_command_notify.clone(),
        move |web_cmd| {
            if let Some(tracking_cmd) = convert_web_command_to_tracking_command(&web_cmd) {
                send_dora_json_output(
                    &node_clone_tracking,
                    &tracking_command_output,
                    &tracking_cmd,
                );
            }
        },
    ));

    // Process TTS commands
    let state_clone_tts = shared_state.clone();
    let tts_command_processor = tokio::spawn(run_notify_batch_loop(
        state_clone_tts.tts_command_queue.clone(),
        state_clone_tts.tts_command_notify.clone(),
        move |tts_cmd| {
            send_dora_json_output(&node_clone_tts, &tts_command_output, &tts_cmd);
        },
    ));

    // Process audio stream from Web UI microphone (walkie-talkie mode)
    let state_clone_audio_stream = shared_state.clone();
    let audio_stream_processor = tokio::spawn(async move {
        let mut metrics_interval = tokio::time::interval(Duration::from_secs(5));
        metrics_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        metrics_interval.tick().await;
        let walkie_notify = state_clone_audio_stream.walkie_notify.clone();
        loop {
            let mut drained = 0usize;
            while drained < QUEUE_DRAIN_BATCH_LIMIT {
                let frame = state_clone_audio_stream
                    .walkie_ingress
                    .lock()
                    .ok()
                    .and_then(|mut ingress| ingress.pop_front());
                let Some(frame) = frame else {
                    break;
                };
                drained += 1;
                let metadata = frame.parameters();
                let arrow_data = Float32Array::from(frame.samples);
                let sent = node_clone_audio_stream
                    .lock()
                    .map_err(|_| "Dora node lock poisoned".to_string())
                    .and_then(|mut node| {
                        node.send_output(audio_stream_output.clone(), metadata, arrow_data)
                            .map_err(|error| error.to_string())
                    });
                if let Ok(mut ingress) = state_clone_audio_stream.walkie_ingress.lock() {
                    match sent {
                        Ok(()) => ingress.record_forwarded(),
                        Err(error) => {
                            ingress.record_send_failure();
                            tracing::warn!(%error, "Failed to forward walkie frame to Dora");
                        }
                    }
                }
            }
            let has_more = state_clone_audio_stream
                .walkie_ingress
                .lock()
                .is_ok_and(|ingress| ingress.metrics().queue_frames > 0);
            if drained == QUEUE_DRAIN_BATCH_LIMIT || has_more {
                tokio::task::yield_now().await;
                continue;
            }
            tokio::select! {
                _ = metrics_interval.tick() => {
                    if let Ok(mut ingress) = state_clone_audio_stream.walkie_ingress.lock() {
                        ingress.expire_streams(Instant::now());
                        ingress.log_metrics("periodic");
                    }
                }
                _ = walkie_notify.notified() => {}
            }
        }
    });

    // Preserve start/audio/stop ordering while keeping browser STT transport bounded.
    let state_clone_stt = shared_state.clone();
    let stt_transport_processor = tokio::spawn(run_stt_transport_loop(
        state_clone_stt.stt_bridge.clone(),
        move |message| {
            let mut node_guard = node_clone_stt
                .lock()
                .map_err(|_| "Dora node lock poisoned".to_string())?;
            send_dora_message(&mut node_guard, &stt_outputs, message)
                .map_err(|error| error.to_string())
        },
    ));

    // Process fleet subscription commands
    let state_clone_fleet_sub = shared_state.clone();
    let node_for_fleet_sub = node_clone_fleet_sub.clone();
    let fleet_subscription_processor = tokio::spawn(run_notify_batch_loop(
        state_clone_fleet_sub
            .fleet_subscription_command_queue
            .clone(),
        state_clone_fleet_sub.fleet_subscription_notify.clone(),
        move |web_cmd| {
            tracing::debug!(
                "Processing fleet subscription command: action={}",
                web_cmd.action
            );

            // Convert Web command to FleetSubscriptionCommand
            let fleet_cmd = match web_cmd.action.as_str() {
                "activate" => web_cmd
                    .entity_id
                    .map(FleetSubscriptionCommand::activate_rover),
                "deactivate" => web_cmd
                    .entity_id
                    .map(FleetSubscriptionCommand::deactivate_rover),
                "set_active" => web_cmd
                    .entity_ids
                    .map(FleetSubscriptionCommand::set_active_rovers),
                _ => None,
            };

            if let Some(cmd) = fleet_cmd {
                if send_dora_json_output(
                    &node_for_fleet_sub,
                    &fleet_subscription_command_output,
                    &cmd,
                ) {
                    tracing::info!("Sent fleet subscription command to zenoh_bridge");
                }
            }
        },
    ));

    // Process fleet select commands
    let state_clone_fleet_select = shared_state.clone();
    let node_clone_fleet_select = node_clone_fleet_sub.clone();
    let fleet_select_command_output_clone = fleet_select_command_output.clone();
    let fleet_select_processor = tokio::spawn(run_notify_batch_loop(
        state_clone_fleet_select.fleet_select_command_queue.clone(),
        state_clone_fleet_select.fleet_select_notify.clone(),
        move |cmd| {
            tracing::debug!(
                "Processing fleet select command: entity_id={}",
                cmd.entity_id
            );

            if send_dora_json_output(
                &node_clone_fleet_select,
                &fleet_select_command_output_clone,
                &cmd,
            ) {
                tracing::info!(
                    "Sent fleet select command to orchestra-bridge: {}",
                    cmd.entity_id
                );
            }
        },
    ));

    tracing::info!("Web Bridge initialized - waiting for events...");

    // Event loop - handle video frames
    let state_for_video = shared_state.clone();
    let io_for_video = io_handle.clone();
    let mut video_emit_metrics = MetricWindow::new(Duration::from_secs(5));
    let mut video_age_metrics = MetricWindow::new(Duration::from_secs(5));
    let mut audio_emit_metrics = MetricWindow::new(Duration::from_secs(5));
    let mut audio_age_metrics = MetricWindow::new(Duration::from_secs(5));
    let mut audio_sequences: HashMap<String, AudioFrameSequenceTracker> = HashMap::new();
    let mut audio_errors = AudioDeliveryErrorCounts::default();
    let mut audio_sequence_drops = 0u64;

    while let Some(event) = events.recv_async().await {
        match event {
            Event::Input {
                id, data, metadata, ..
            } => match id.as_str() {
                "audio_frame" | "playback_audio_frame" => {
                    let source_kind = if id.as_str() == "playback_audio_frame" {
                        "rover_playback"
                    } else {
                        "rover_microphone"
                    };
                    let Some(entity_id) = media_source_entity(
                        &metadata.parameters,
                        standalone_media_entity.as_deref(),
                    ) else {
                        record_audio_error(&mut audio_emit_metrics, &mut audio_errors.input);
                        tracing::debug!("skipping audio frame without a rover identity");
                        continue;
                    };
                    let started = Instant::now();
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() != 1 {
                            record_audio_error(&mut audio_emit_metrics, &mut audio_errors.input);
                            tracing::warn!("audio frame must contain exactly one payload");
                            continue;
                        }
                        let audio_bytes = binary_array.value(0);
                        match audio_frame_metadata(&metadata.parameters, audio_bytes.len()) {
                            Ok(origin) => {
                                let sequence_key = format!("{source_kind}:{entity_id}");
                                match audio_sequences
                                    .entry(sequence_key)
                                    .or_default()
                                    .observe(origin)
                                {
                                    Ok(observation) => {
                                        audio_emit_metrics.record_drops(observation.missing_frames);
                                        audio_sequence_drops = audio_sequence_drops
                                            .saturating_add(observation.missing_frames);
                                        // Process-level cumulative: these drops
                                        // would otherwise be lost on client
                                        // disconnect.
                                        state_for_video
                                            .audio_counters
                                            .record_sequence_drops(observation.missing_frames);
                                    }
                                    Err(error) => {
                                        record_audio_error(
                                            &mut audio_emit_metrics,
                                            &mut audio_errors.input,
                                        );
                                        tracing::warn!(%error, "rejected duplicate or regressed browser audio frame");
                                        continue;
                                    }
                                }
                                let frame_age_ms = record_capture_age(
                                    &mut audio_age_metrics,
                                    origin.capture_timestamp_ms,
                                );
                                if frame_age_ms.is_none() {
                                    record_audio_error(
                                        &mut audio_emit_metrics,
                                        &mut audio_errors.input,
                                    );
                                }
                                let mut audio_frame_data = None;

                                if let Ok(clients) = state_for_video.video_clients.lock() {
                                    for client in clients
                                        .iter()
                                        .filter(|client| client.should_send_audio(entity_id))
                                    {
                                        let socket_id = match client.socket_id.parse() {
                                            Ok(socket_id) => socket_id,
                                            Err(error) => {
                                                record_audio_error(
                                                    &mut audio_emit_metrics,
                                                    &mut audio_errors.socket_id,
                                                );
                                                tracing::warn!(%error, "invalid audio client socket ID");
                                                continue;
                                            }
                                        };
                                        let io_guard = match io_for_video.lock() {
                                            Ok(guard) => guard,
                                            Err(_) => {
                                                record_audio_error(
                                                    &mut audio_emit_metrics,
                                                    &mut audio_errors.routing,
                                                );
                                                continue;
                                            }
                                        };
                                        let Some(io) = io_guard.as_ref() else {
                                            record_audio_error(
                                                &mut audio_emit_metrics,
                                                &mut audio_errors.routing,
                                            );
                                            continue;
                                        };
                                        let Some(namespace) = io.of("/") else {
                                            record_audio_error(
                                                &mut audio_emit_metrics,
                                                &mut audio_errors.routing,
                                            );
                                            continue;
                                        };
                                        let Some(socket) = namespace.get_socket(socket_id) else {
                                            record_audio_error(
                                                &mut audio_emit_metrics,
                                                &mut audio_errors.socket_missing,
                                            );
                                            audio_emit_metrics.record_drop();
                                            client.mark_audio_dropped();
                                            // Process-level cumulative: this
                                            // drop would otherwise be lost when
                                            // the client disconnects.
                                            state_for_video.audio_counters.record_emit_drop();
                                            continue;
                                        };
                                        let frame_data =
                                            audio_frame_data.get_or_insert_with(|| {
                                                browser_audio_frame_payload(
                                                    origin,
                                                    entity_id,
                                                    source_kind,
                                                )
                                            });
                                        match socket
                                            .bin(vec![audio_bytes.to_vec()])
                                            .emit("audio_frame", &*frame_data)
                                        {
                                            Ok(()) => {
                                                client.mark_audio_sent();
                                                // Process-level cumulative: must
                                                // move in lockstep with the
                                                // per-client counter so totals
                                                // survive client disconnect.
                                                state_for_video
                                                    .audio_counters
                                                    .record_emit_success();
                                                audio_emit_metrics
                                                    .record(started.elapsed(), audio_bytes.len());
                                            }
                                            Err(error) => {
                                                record_audio_error(
                                                    &mut audio_emit_metrics,
                                                    &mut audio_errors.emit,
                                                );
                                                audio_emit_metrics.record_drop();
                                                client.mark_audio_dropped();
                                                // Process-level cumulative: emit
                                                // errors must persist past
                                                // disconnect.
                                                state_for_video.audio_counters.record_emit_drop();
                                                tracing::warn!(%error, "failed to emit audio frame");
                                            }
                                        }
                                    }
                                } else {
                                    record_audio_error(
                                        &mut audio_emit_metrics,
                                        &mut audio_errors.routing,
                                    );
                                }

                                if let Some(snapshot) = audio_emit_metrics.snapshot_if_due() {
                                    tracing::info!(metric="audio_pipeline", stage="web_socket_emit",
                                            stream_id=%origin.stream_id, frame_id=origin.frame_id,
                                            frame_age_ms=?frame_age_ms, count=snapshot.count, bytes=snapshot.bytes,
                                            drops=snapshot.drops, errors=snapshot.errors,
                                            p50_us=snapshot.p50_us, p95_us=snapshot.p95_us,
                                            p99_us=snapshot.p99_us, max_us=snapshot.max_us);
                                }
                                if let Some(snapshot) = audio_age_metrics.snapshot_if_due() {
                                    tracing::info!(
                                        metric = "audio_pipeline",
                                        stage = "web_socket_emit_age",
                                        count = snapshot.count,
                                        p50_us = snapshot.p50_us,
                                        p95_us = snapshot.p95_us,
                                        p99_us = snapshot.p99_us,
                                        max_us = snapshot.max_us
                                    );
                                }
                            }
                            Err(error) => {
                                record_audio_error(
                                    &mut audio_emit_metrics,
                                    &mut audio_errors.input,
                                );
                                tracing::warn!(%error, "rejected invalid browser audio frame");
                                if let Some(snapshot) = audio_emit_metrics.snapshot_if_due() {
                                    tracing::info!(
                                        metric = "audio_pipeline",
                                        stage = "web_socket_emit",
                                        count = snapshot.count,
                                        bytes = snapshot.bytes,
                                        drops = snapshot.drops,
                                        errors = snapshot.errors,
                                        p50_us = snapshot.p50_us,
                                        p95_us = snapshot.p95_us,
                                        p99_us = snapshot.p99_us,
                                        max_us = snapshot.max_us
                                    );
                                }
                            }
                        }
                    } else {
                        record_audio_error(&mut audio_emit_metrics, &mut audio_errors.input);
                        tracing::error!("Invalid audio frame data type (expected BinaryArray)");
                    }
                }
                "video_frame" => {
                    let Some(entity_id) = media_source_entity(
                        &metadata.parameters,
                        standalone_media_entity.as_deref(),
                    ) else {
                        video_emit_metrics.record_error();
                        tracing::debug!("skipping video frame without a rover identity");
                        continue;
                    };
                    // Extract metadata (added by video-encoder)
                    let width = metadata
                        .parameters
                        .get("width")
                        .and_then(|v| match v {
                            dora_node_api::Parameter::Integer(i) => Some(*i as u32),
                            _ => None,
                        })
                        .unwrap_or(640);

                    let height = metadata
                        .parameters
                        .get("height")
                        .and_then(|v| match v {
                            dora_node_api::Parameter::Integer(i) => Some(*i as u32),
                            _ => None,
                        })
                        .unwrap_or(480);

                    let codec = metadata
                        .parameters
                        .get("codec")
                        .and_then(|v| match v {
                            dora_node_api::Parameter::String(s) => Some(s.clone()),
                            _ => None,
                        })
                        .unwrap_or_else(|| "jpeg".to_string());

                    let capture_frame_id =
                        metadata
                            .parameters
                            .get("frame_id")
                            .and_then(|value| match value {
                                dora_node_api::Parameter::Integer(value) => {
                                    u64::try_from(*value).ok()
                                }
                                _ => None,
                            });
                    let capture_timestamp_ms = metadata
                        .parameters
                        .get("capture_timestamp_ms")
                        .and_then(|value| match value {
                            dora_node_api::Parameter::Integer(value) => u64::try_from(*value).ok(),
                            _ => None,
                        });

                    // Get pre-encoded JPEG data from video-encoder (sent as BinaryArray)
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            let emit_started = Instant::now();
                            let jpeg_data = binary_array.value(0);

                            let (Some(capture_frame_id), Some(capture_timestamp_ms)) =
                                (capture_frame_id, capture_timestamp_ms)
                            else {
                                video_emit_metrics.record_error();
                                tracing::error!("video frame missing capture identity");
                                continue;
                            };
                            let observation = {
                                let mut sequences = state_for_video.video_sequences.lock().unwrap();
                                if let Some(sequence) = sequences.get_mut(entity_id) {
                                    sequence.observe(capture_frame_id)
                                } else {
                                    sequences
                                        .entry(entity_id.to_owned())
                                        .or_default()
                                        .observe(capture_frame_id)
                                }
                            };
                            match observation {
                                Ok(missing) => video_emit_metrics.record_drops(missing),
                                Err(()) => video_emit_metrics.record_error(),
                            }
                            let frame_age_ms =
                                capture_age_ms(capture_timestamp_ms).unwrap_or_else(|| {
                                    video_emit_metrics.record_error();
                                    0
                                });
                            video_age_metrics.record(Duration::from_millis(frame_age_ms), 0);

                            tracing::debug!(
                                "Received pre-encoded frame {}: {}x{} {} ({} bytes)",
                                capture_frame_id,
                                width,
                                height,
                                codec,
                                jpeg_data.len()
                            );

                            if let Err(reason) = validate_browser_jpeg_payload(jpeg_data) {
                                video_emit_metrics.record_error();
                                tracing::warn!(
                                    reason,
                                    frame_id = capture_frame_id,
                                    bytes = jpeg_data.len(),
                                    head = ?jpeg_data.get(..jpeg_data.len().min(4)),
                                    tail = ?jpeg_data.get(jpeg_data.len().saturating_sub(4)..),
                                    "rejected invalid browser jpeg payload"
                                );
                                continue;
                            }

                            state_for_video.cycle_clip.on_video_frame(entity_id);

                            if let Ok(clients) = state_for_video.video_clients.lock() {
                                let namespace = io_for_video
                                    .lock()
                                    .unwrap()
                                    .as_ref()
                                    .and_then(|io| io.of("/"));
                                if let Some(namespace) = namespace {
                                    let mut frame_data = None;
                                    for client in clients
                                        .iter()
                                        .filter(|client| client.views_video_from(entity_id))
                                    {
                                        if !client.video_frame_due() {
                                            client.mark_frame_dropped();
                                            video_emit_metrics.record_drop();
                                            continue;
                                        }
                                        client.mark_video_sent();
                                        if let Some(socket) =
                                            client.socket_id.parse().ok().and_then(|socket_id| {
                                                namespace.get_socket(socket_id)
                                            })
                                        {
                                            let data = frame_data.get_or_insert_with(|| {
                                                browser_video_frame_payload(
                                                    capture_timestamp_ms,
                                                    capture_frame_id,
                                                    width,
                                                    height,
                                                    &codec,
                                                )
                                            });
                                            match socket
                                                .bin(vec![jpeg_data.to_vec()])
                                                .emit("video_frame", &*data)
                                            {
                                                Ok(()) => video_emit_metrics.record(
                                                    emit_started.elapsed(),
                                                    jpeg_data.len(),
                                                ),
                                                Err(error) => {
                                                    video_emit_metrics.record_error();
                                                    tracing::warn!(%error, "video frame emit failed");
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some(snapshot) = video_emit_metrics.snapshot_if_due() {
                                let frame_age_ms = capture_age_ms(capture_timestamp_ms)
                                    .unwrap_or_else(|| {
                                        video_emit_metrics.record_error();
                                        0
                                    });
                                tracing::info!(
                                    metric = "video_pipeline",
                                    stage = "web_emit",
                                    frame_id = capture_frame_id,
                                    frame_age_ms,
                                    count = snapshot.count,
                                    bytes = snapshot.bytes,
                                    drops = snapshot.drops,
                                    errors = snapshot.errors,
                                    p50_us = snapshot.p50_us,
                                    p95_us = snapshot.p95_us,
                                    p99_us = snapshot.p99_us,
                                    max_us = snapshot.max_us
                                );
                            }
                            if let Some(snapshot) = video_age_metrics.snapshot_if_due() {
                                tracing::info!(
                                    metric = "video_pipeline",
                                    stage = "web_receive_age",
                                    count = snapshot.count,
                                    p50_us = snapshot.p50_us,
                                    p95_us = snapshot.p95_us,
                                    p99_us = snapshot.p99_us,
                                    max_us = snapshot.max_us
                                );
                            }
                        }
                    } else {
                        tracing::error!("Invalid video frame data type (expected BinaryArray from video-encoder)");
                    }
                }
                "detections" => {
                    // Handle detection frames from object_detector
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            let detection_data = binary_array.value(0);

                            // Deserialize DetectionFrame
                            match serde_json::from_slice::<DetectionFrame>(detection_data) {
                                Ok(detection_frame) => {
                                    // Forward detections to all connected clients
                                    if let Ok(_clients) = state_for_video.video_clients.lock() {
                                        if let Some(ref io) = *io_for_video.lock().unwrap() {
                                            // Emit to all clients via Socket.IO
                                            let _ = io.of("/").unwrap().emit(
                                                "detections",
                                                serde_json::to_value(&detection_frame).unwrap(),
                                            );
                                            tracing::info!(
                                                event = "detections_forwarded",
                                                frame_id = detection_frame.frame_id,
                                                object_count = detection_frame.detections.len(),
                                                width = detection_frame.width,
                                                height = detection_frame.height
                                            );
                                        }
                                    }
                                }
                                Err(e) => {
                                    tracing::error!("Failed to deserialize detections: {}", e);
                                }
                            }
                        } else {
                            tracing::warn!("Received empty detections payload from Dora input");
                        }
                    } else {
                        tracing::error!(
                            "Invalid detections data type (expected BinaryArray from gst-camera)"
                        );
                    }
                }
                "tracked_detections" => {
                    // Handle tracked detection frames from object_tracker
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            let detection_data = binary_array.value(0);

                            // Deserialize DetectionFrame with tracking IDs
                            match serde_json::from_slice::<DetectionFrame>(detection_data) {
                                Ok(detection_frame) => {
                                    // Forward tracked detections to all connected clients
                                    if let Some(ref io) = *io_for_video.lock().unwrap() {
                                        let _ = io.of("/").unwrap().emit(
                                            "tracked_detections",
                                            serde_json::to_value(&detection_frame).unwrap(),
                                        );
                                        tracing::info!(
                                            event = "tracked_detections_forwarded",
                                            frame_id = detection_frame.frame_id,
                                            object_count = detection_frame.detections.len(),
                                            width = detection_frame.width,
                                            height = detection_frame.height
                                        );
                                    }
                                }
                                Err(e) => {
                                    tracing::error!(
                                        "Failed to deserialize tracked detections: {}",
                                        e
                                    );
                                }
                            }
                        } else {
                            tracing::warn!(
                                "Received empty tracked_detections payload from Dora input"
                            );
                        }
                    } else {
                        tracing::error!(
                                "Invalid tracked_detections data type (expected BinaryArray from gst-camera)"
                            );
                    }
                }
                "tracking_telemetry" => {
                    // Handle tracking telemetry from object_tracker
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            let telemetry_data = binary_array.value(0);

                            // Deserialize TrackingTelemetry
                            match serde_json::from_slice::<TrackingTelemetry>(telemetry_data) {
                                Ok(telemetry) => {
                                    // Forward telemetry to all connected clients
                                    if let Some(ref io) = *io_for_video.lock().unwrap() {
                                        let _ = io.of("/").unwrap().emit(
                                            "tracking_telemetry",
                                            serde_json::to_value(&telemetry).unwrap(),
                                        );
                                        tracing::info!(
                                            event = "tracking_telemetry_forwarded",
                                            state = ?telemetry.state,
                                            has_target = telemetry.target.is_some(),
                                            control_mode = ?telemetry.control_mode,
                                            timestamp = telemetry.timestamp
                                        );
                                    }
                                }
                                Err(e) => {
                                    tracing::error!(
                                        "Failed to deserialize tracking telemetry: {}",
                                        e
                                    );
                                }
                            }
                        } else {
                            tracing::warn!(
                                "Received empty tracking_telemetry payload from Dora input"
                            );
                        }
                    } else {
                        tracing::error!(
                                "Invalid tracking_telemetry data type (expected BinaryArray from gst-camera)"
                            );
                    }
                }
                "servo_telemetry" => {
                    // Handle servo telemetry from visual-servo-controller
                    // This includes distance estimation and control mode (auto/manual)
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            let telemetry_data = binary_array.value(0);

                            // Deserialize TrackingTelemetry (with enhanced distance and mode)
                            match serde_json::from_slice::<TrackingTelemetry>(telemetry_data) {
                                Ok(telemetry) => {
                                    // Forward enhanced telemetry to all connected clients
                                    if let Some(ref io) = *io_for_video.lock().unwrap() {
                                        let _ = io.of("/").unwrap().emit(
                                            "servo_telemetry",
                                            serde_json::to_value(&telemetry).unwrap(),
                                        );
                                    }
                                }
                                Err(e) => {
                                    tracing::error!("Failed to deserialize servo telemetry: {}", e);
                                }
                            }
                        }
                    }
                }
                "transcription" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            let transcription_data = binary_array.value(0);
                            match serde_json::from_slice::<SpeechTranscription>(transcription_data)
                            {
                                Ok(transcription) => {
                                    tracing::info!(
                                        source = ?transcription.source_kind,
                                        stream_id = %transcription.stream_id,
                                        utterance_id = %transcription.utterance_id,
                                        "Final transcription received"
                                    );
                                    if let Some(ref io) = *io_for_video.lock().unwrap() {
                                        if let Some(namespace) = io.of("/") {
                                            let payload = serde_json::to_value(&transcription)
                                                .unwrap_or(Value::Null);
                                            match state_for_video
                                                .stt_bridge
                                                .route_transcription(&transcription)
                                            {
                                                TranscriptRoute::Browser { socket_id } => {
                                                    if !state_for_video
                                                        .session_registry
                                                        .is_valid(&socket_id)
                                                    {
                                                        tracing::warn!(
                                                            stream_id = %transcription.stream_id,
                                                            "Dropping browser transcription for unauthenticated owner"
                                                        );
                                                        continue;
                                                    }
                                                    let socket = socket_id
                                                        .parse()
                                                        .ok()
                                                        .and_then(|sid| namespace.get_socket(sid));
                                                    if let Some(socket) = socket {
                                                        if let Err(error) = socket.emit(
                                                            "voice_command_transcription",
                                                            payload,
                                                        ) {
                                                            tracing::warn!(
                                                                %error,
                                                                stream_id = %transcription.stream_id,
                                                                "Failed to emit private browser transcription"
                                                            );
                                                        }
                                                    } else {
                                                        tracing::warn!(
                                                            stream_id = %transcription.stream_id,
                                                            "Browser transcription owner disconnected before emit"
                                                        );
                                                    }
                                                }
                                                TranscriptRoute::RoverBroadcast => {
                                                    emit_authenticated(
                                                        namespace,
                                                        &state_for_video.session_registry,
                                                        "transcription",
                                                        payload,
                                                    );
                                                }
                                                TranscriptRoute::Drop(reason) => {
                                                    tracing::warn!(
                                                        %reason,
                                                        stream_id = %transcription.stream_id,
                                                        "Dropping unroutable transcription"
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                                Err(e) => {
                                    tracing::error!("Failed to deserialize transcription: {}", e);
                                }
                            }
                        }
                    }
                }
                "stt_status" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            match serde_json::from_slice::<SttStatus>(binary_array.value(0)) {
                                Ok(status) => {
                                    state_for_video.stt_bridge.cache_status(status.clone());
                                    if let Some(ref io) = *io_for_video.lock().unwrap() {
                                        if let Some(namespace) = io.of("/") {
                                            emit_authenticated(
                                                namespace,
                                                &state_for_video.session_registry,
                                                "stt_status",
                                                serde_json::to_value(status).unwrap_or(Value::Null),
                                            );
                                        }
                                    }
                                }
                                Err(error) => {
                                    tracing::error!(%error, "Failed to deserialize STT status");
                                }
                            }
                        }
                    }
                }
                "voice_status" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            match serde_json::from_slice::<VoiceStatus>(binary_array.value(0)) {
                                Ok(status) => {
                                    if let Err(error) = status.validate() {
                                        tracing::warn!(%error, "Rejected invalid voice status");
                                        continue;
                                    }
                                    let accepted = {
                                        let mut runtime =
                                            state_for_video.voice_runtime.lock().unwrap();
                                        runtime.record_voice_status(status.clone())
                                    };
                                    if !accepted {
                                        tracing::debug!(
                                            entity_id = %status.entity_id,
                                            revision = status.applied_revision,
                                            timestamp = status.timestamp,
                                            "Ignored stale voice status"
                                        );
                                        continue;
                                    }
                                    maybe_replay_tts_config_on_voice_status(
                                        &state_for_video,
                                        &node_handle,
                                        &tts_config_command_output,
                                        &status,
                                    );
                                    if let Some(ref io) = *io_for_video.lock().unwrap() {
                                        if let Some(namespace) = io.of("/") {
                                            emit_authenticated(
                                                namespace,
                                                &state_for_video.session_registry,
                                                "voice_status",
                                                serde_json::to_value(&status)
                                                    .unwrap_or(Value::Null),
                                            );
                                        }
                                        if let Some(namespace) = io.of("/") {
                                            let config_state =
                                                current_tts_config_state(&state_for_video);
                                            emit_authenticated(
                                                namespace,
                                                &state_for_video.session_registry,
                                                "tts_config_state",
                                                serde_json::to_value(config_state)
                                                    .unwrap_or(Value::Null),
                                            );
                                        }
                                    }
                                }
                                Err(error) => {
                                    tracing::error!(
                                        %error,
                                        "Failed to deserialize voice status"
                                    );
                                }
                            }
                        }
                    }
                }
                "tts_command_result" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            match serde_json::from_slice::<TtsCommandResult>(binary_array.value(0))
                            {
                                Ok(result) => {
                                    if let Err(error) = result.validate() {
                                        tracing::warn!(%error, "Rejected invalid TTS result");
                                        continue;
                                    }
                                    if let Some(ref io) = *io_for_video.lock().unwrap() {
                                        if let Some(namespace) = io.of("/") {
                                            emit_authenticated(
                                                namespace,
                                                &state_for_video.session_registry,
                                                "tts_command_result",
                                                serde_json::to_value(result).unwrap_or(Value::Null),
                                            );
                                        }
                                    }
                                }
                                Err(error) => {
                                    tracing::error!(%error, "Failed to deserialize TTS result");
                                }
                            }
                        }
                    }
                }
                "recording_session_command_result" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            let result = match serde_json::from_slice::<RecordingSessionCommandResult>(
                                binary_array.value(0),
                            ) {
                                Ok(result) => result,
                                Err(error) => {
                                    tracing::warn!(%error, "rejected malformed recording command result");
                                    continue;
                                }
                            };
                            if let Err(error) = result.validate() {
                                tracing::warn!(%error, "rejected invalid recording command result");
                                continue;
                            }
                            let scheduled_effects = state_for_video
                                .scheduled_coordinator
                                .lock()
                                .map(|mut coordinator| coordinator.recorder_result(&result))
                                .unwrap_or_default();
                            apply_scheduled_effects(&state_for_video, scheduled_effects);
                            if !result.accepted {
                                release_recording_demand(&state_for_video, &result.request_id);
                            }
                            state_for_video.recording.complete_internal(&result);
                            state_for_video
                                .cycle_clip
                                .on_recording_command_result(&result);
                            if let Some(pending) =
                                state_for_video.recording.take(&result.request_id)
                            {
                                if let Ok(payload) = serde_json::to_value(&result) {
                                    if let Some(io) =
                                        io_for_video.lock().ok().and_then(|io| io.clone())
                                    {
                                        emit_recording_to_owner(
                                            &io,
                                            &state_for_video,
                                            &pending.socket_id,
                                            "recording_session_command_result",
                                            payload,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                "recording_session_status" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            let status = match serde_json::from_slice::<RecordingSessionStatus>(
                                binary_array.value(0),
                            ) {
                                Ok(status) => status,
                                Err(error) => {
                                    tracing::warn!(%error, "rejected malformed recording status");
                                    continue;
                                }
                            };
                            if let Err(error) = status.validate() {
                                tracing::warn!(%error, "rejected invalid recording status");
                                continue;
                            }
                            if matches!(
                                status.state,
                                RecordingSessionState::Starting
                                    | RecordingSessionState::Recording
                                    | RecordingSessionState::Stopping
                            ) {
                                if status.state == RecordingSessionState::Starting {
                                    rename_recording_demand(
                                        &state_for_video,
                                        &status.request_id,
                                        &status.recording_id,
                                    );
                                }
                                state_for_video
                                    .recording
                                    .remember_active(&status.recording_id, &status.entity_id);
                            } else {
                                release_recording_demand(&state_for_video, &status.recording_id);
                                state_for_video
                                    .recording
                                    .forget_active(&status.recording_id);
                            }
                            let status_changed =
                                state_for_video.recording.cache_status(status.clone());
                            state_for_video.cycle_clip.on_recording_status(&status);
                            let scheduled_effects = state_for_video
                                .scheduled_coordinator
                                .lock()
                                .map(|mut coordinator| {
                                    coordinator.recorder_status(&status.recording_id, status.state)
                                })
                                .unwrap_or_default();
                            apply_scheduled_effects(&state_for_video, scheduled_effects);
                            if status_changed {
                                if let Some(io) = io_for_video.lock().ok().and_then(|io| io.clone())
                                {
                                    if let Some(namespace) = io.of("/") {
                                        emit_authenticated(
                                            namespace,
                                            &state_for_video.session_registry,
                                            "recording_session_status",
                                            serde_json::to_value(status).unwrap_or(Value::Null),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                "scheduled_recording_intent" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() == 1 {
                            match serde_json::from_slice::<ScheduledRecordingIntent>(
                                binary_array.value(0),
                            ) {
                                Ok(intent) => {
                                    handle_scheduled_recording_intent(&state_for_video, intent);
                                }
                                Err(error) => {
                                    tracing::warn!(%error, "rejected malformed scheduled recording intent")
                                }
                            }
                        }
                    }
                }
                "recording_schedule_command_result" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() == 1 {
                            let Ok(result) = serde_json::from_slice::<RecordingScheduleCommandResult>(
                                binary_array.value(0),
                            ) else {
                                continue;
                            };
                            if result.validate().is_err() {
                                continue;
                            }
                            if let Some(pending) = state_for_video.schedule.take(&result.request_id)
                            {
                                if let Some(io) = io_for_video.lock().ok().and_then(|io| io.clone())
                                {
                                    emit_recording_to_owner(
                                        &io,
                                        &state_for_video,
                                        &pending.socket_id,
                                        "recording_schedule_command_result",
                                        serde_json::to_value(result).unwrap_or(Value::Null),
                                    );
                                }
                            }
                        }
                    }
                }
                "recording_schedule_snapshot" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() == 1 {
                            let Ok(snapshot) = serde_json::from_slice::<RecordingScheduleSnapshot>(
                                binary_array.value(0),
                            ) else {
                                continue;
                            };
                            if snapshot.validate().is_err() {
                                continue;
                            }
                            if let Some(pending) =
                                state_for_video.schedule.take(&snapshot.request_id)
                            {
                                if let Some(io) = io_for_video.lock().ok().and_then(|io| io.clone())
                                {
                                    emit_recording_to_owner(
                                        &io,
                                        &state_for_video,
                                        &pending.socket_id,
                                        "recording_schedule_snapshot",
                                        serde_json::to_value(snapshot).unwrap_or(Value::Null),
                                    );
                                }
                            }
                        }
                    }
                }
                "recording_occurrence_status" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() == 1 {
                            let Ok(occurrence) = serde_json::from_slice::<RecordingOccurrence>(
                                binary_array.value(0),
                            ) else {
                                continue;
                            };
                            if occurrence.validate().is_err() {
                                continue;
                            }
                            if let Some(io) = io_for_video.lock().ok().and_then(|io| io.clone()) {
                                if let Some(namespace) = io.of("/") {
                                    emit_authenticated(
                                        namespace,
                                        &state_for_video.session_registry,
                                        "recording_occurrence_status",
                                        serde_json::to_value(occurrence).unwrap_or(Value::Null),
                                    );
                                }
                            }
                        }
                    }
                }
                "recording_scheduler_status" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() == 1 {
                            let Ok(status) = serde_json::from_slice::<RecordingSchedulerStatus>(
                                binary_array.value(0),
                            ) else {
                                continue;
                            };
                            if status.protocol_version
                                != robo_rover_lib::RECORDING_SCHEDULE_PROTOCOL_VERSION
                            {
                                continue;
                            }
                            let ready = status.readiness == RecordingSchedulerReadiness::Ready;
                            state_for_video.schedule.set_ready(ready);
                            tracing::info!(
                                scheduler_ready = ready,
                                readiness = ?status.readiness,
                                "recording scheduler status updated"
                            );
                            if let Some(io) = io_for_video.lock().ok().and_then(|io| io.clone()) {
                                if let Some(namespace) = io.of("/") {
                                    emit_authenticated(
                                        namespace,
                                        &state_for_video.session_registry,
                                        "recording_scheduler_status",
                                        serde_json::to_value(status).unwrap_or(Value::Null),
                                    );
                                }
                            }
                        }
                    }
                }
                "recording_reconciliation_request" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() == 1 {
                            let Ok(request) = serde_json::from_slice::<
                                RecordingReconciliationRequest,
                            >(binary_array.value(0)) else {
                                continue;
                            };
                            if request.validate().is_ok() {
                                if let Ok(bytes) = serde_json::to_vec(&request) {
                                    if let Ok(mut node) = node_handle.lock() {
                                        let _ = node.send_output(
                                            reconciliation_request_output.clone(),
                                            Default::default(),
                                            BinaryArray::from_vec(vec![bytes.as_slice()]),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                "recording_reconciliation_snapshot" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() == 1 {
                            let Ok(snapshot) = serde_json::from_slice::<
                                RecordingReconciliationSnapshot,
                            >(binary_array.value(0)) else {
                                continue;
                            };
                            if snapshot.validate().is_ok() {
                                let effects = state_for_video
                                    .scheduled_coordinator
                                    .lock()
                                    .map(|mut coordinator| {
                                        coordinator.reconcile_snapshot(&snapshot)
                                    })
                                    .unwrap_or_default();
                                apply_scheduled_effects(&state_for_video, effects);
                                if let Ok(bytes) = serde_json::to_vec(&snapshot) {
                                    if let Ok(mut node) = node_handle.lock() {
                                        let _ = node.send_output(
                                            reconciliation_snapshot_output.clone(),
                                            Default::default(),
                                            BinaryArray::from_vec(vec![bytes.as_slice()]),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                "recording_scheduler_manual_suppression_ack" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() == 1 {
                            let Ok(feedback) = serde_json::from_slice::<RecordingCoordinatorFeedback>(
                                binary_array.value(0),
                            ) else {
                                continue;
                            };
                            let effects = state_for_video
                                .scheduled_coordinator
                                .lock()
                                .map(|mut coordinator| {
                                    coordinator.manual_suppression_persisted(&feedback)
                                })
                                .unwrap_or_default();
                            apply_scheduled_effects(&state_for_video, effects);
                        }
                    }
                }
                "recording_clip_list_result" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            let result = match serde_json::from_slice::<RecordingClipQueryResult>(
                                binary_array.value(0),
                            ) {
                                Ok(result) => result,
                                Err(error) => {
                                    tracing::warn!(%error, "rejected malformed recording clip result");
                                    continue;
                                }
                            };
                            if let Err(error) = result.validate() {
                                tracing::warn!(%error, "rejected invalid recording clip result");
                                continue;
                            }
                            if let Some(pending) =
                                state_for_video.recording.take(&result.request_id)
                            {
                                if let Some(io) = io_for_video.lock().ok().and_then(|io| io.clone())
                                {
                                    emit_recording_to_owner(
                                        &io,
                                        &state_for_video,
                                        &pending.socket_id,
                                        "recording_clip_list_result",
                                        serde_json::to_value(result).unwrap_or(Value::Null),
                                    );
                                }
                            }
                        }
                    }
                }
                "recording_playback_clip_result" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            let result = match serde_json::from_slice::<RecordingClipQueryResult>(
                                binary_array.value(0),
                            ) {
                                Ok(result) => result,
                                Err(error) => {
                                    tracing::warn!(%error, "rejected malformed playback lookup result");
                                    continue;
                                }
                            };
                            if let Err(error) = result.validate() {
                                tracing::warn!(%error, "rejected invalid playback lookup result");
                                continue;
                            }
                            if let Some(pending) =
                                state_for_video.recording.take(&result.request_id)
                            {
                                if let Some(io) = io_for_video.lock().ok().and_then(|io| io.clone())
                                {
                                    let payload = if result.accepted && result.clips.len() == 1 {
                                        match state_for_video
                                            .recording_access
                                            .issue(&result.request_id, &result.clips[0])
                                        {
                                            Ok(ticket) => {
                                                serde_json::to_value(ticket).unwrap_or(Value::Null)
                                            }
                                            Err(error) => serde_json::json!({
                                                "protocol_version": robo_rover_lib::RECORDING_PROTOCOL_VERSION,
                                                "request_id": result.request_id,
                                                "accepted": false,
                                                "reason_code": "storage_unavailable",
                                                "detail": error.chars().take(256).collect::<String>(),
                                            }),
                                        }
                                    } else {
                                        serde_json::json!({
                                            "protocol_version": robo_rover_lib::RECORDING_PROTOCOL_VERSION,
                                            "request_id": result.request_id,
                                            "accepted": false,
                                            "reason_code": result.reason_code.map(|code| serde_json::to_value(code).unwrap_or(Value::Null)).unwrap_or(serde_json::json!("not_found")),
                                            "detail": result.detail,
                                        })
                                    };
                                    emit_recording_to_owner(
                                        &io,
                                        &state_for_video,
                                        &pending.socket_id,
                                        "recording_playback_ticket_result",
                                        payload,
                                    );
                                }
                            }
                        }
                    }
                }
                "recording_delete_result" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            let result = match serde_json::from_slice::<RecordingDeleteResult>(
                                binary_array.value(0),
                            ) {
                                Ok(result) => result,
                                Err(error) => {
                                    tracing::warn!(%error, "rejected malformed recording delete result");
                                    continue;
                                }
                            };
                            if let Err(error) = result.validate() {
                                tracing::warn!(%error, "rejected invalid recording delete result");
                                continue;
                            }
                            if let Some(pending) =
                                state_for_video.recording.take(&result.request_id)
                            {
                                if result.accepted {
                                    if let Some(recording_id) = result.recording_id.as_deref() {
                                        state_for_video.recording_access.revoke(recording_id);
                                    }
                                }
                                if let Some(io) = io_for_video.lock().ok().and_then(|io| io.clone())
                                {
                                    emit_recording_to_owner(
                                        &io,
                                        &state_for_video,
                                        &pending.socket_id,
                                        "recording_delete_result",
                                        serde_json::to_value(result).unwrap_or(Value::Null),
                                    );
                                }
                            }
                        }
                    }
                }
                "performance_metrics" => {
                    // Handle performance metrics from performance_monitor
                    // Only forward if monitoring is enabled
                    let monitoring_enabled = *state_for_video
                        .performance_monitoring_enabled
                        .lock()
                        .unwrap();

                    if monitoring_enabled {
                        if let Some(binary_array) =
                            data.as_array().as_any().downcast_ref::<BinaryArray>()
                        {
                            if binary_array.len() > 0 {
                                let metrics_data = binary_array.value(0);

                                // Deserialize SystemMetrics
                                match serde_json::from_slice::<SystemMetrics>(metrics_data) {
                                    Ok(metrics) => {
                                        tracing::trace!(
                                                "Performance metrics - CPU: {:.1}%, Memory: {:.0}MB, FPS: {:.1}, Latency: {:.1}ms",
                                                metrics.total_cpu_percent,
                                                metrics.total_memory_mb,
                                                metrics.dataflow_fps,
                                                metrics.end_to_end_latency_ms
                                            );

                                        // Forward metrics to all connected clients
                                        if let Some(ref io) = *io_for_video.lock().unwrap() {
                                            let _ = io.of("/").unwrap().emit(
                                                "performance_metrics",
                                                serde_json::to_value(&metrics).unwrap(),
                                            );
                                        }
                                    }
                                    Err(e) => {
                                        tracing::error!(
                                            "Failed to deserialize performance metrics: {}",
                                            e
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                "power_keepalive" => {
                    tracing::trace!("Received orchestra power keepalive tick");
                }
                other => {
                    tracing::warn!("Unhandled dora input: '{}'", other);
                }
            },
            Event::Stop(_) => {
                let controls = state_for_video
                    .media_demand_registry
                    .lock()
                    .ok()
                    .map(|mut registry| registry.shutdown_controls())
                    .unwrap_or_default();
                for control in controls {
                    if let Ok(serialized) = serde_json::to_vec(&control) {
                        let arrow_data = BinaryArray::from_vec(vec![serialized.as_slice()]);
                        if let Ok(mut node) = node_handle.lock() {
                            let _ = node.send_output(
                                targeted_media_control_output.clone(),
                                Default::default(),
                                arrow_data,
                            );
                        }
                    }
                }
                if let Ok(ingress) = state_for_video.walkie_ingress.lock() {
                    ingress.log_metrics("shutdown");
                }
                let stt_metrics = state_for_video.stt_bridge.metrics();
                tracing::info!(
                    metric = "browser_stt_transport_total",
                    queue_drops = stt_metrics.queue_drops,
                    terminated_streams = stt_metrics.terminated_streams,
                    expired_streams = stt_metrics.expired_streams,
                    late_transcriptions = stt_metrics.late_transcriptions,
                    status_requests = stt_metrics.status_requests,
                    "Browser STT transport shutdown totals"
                );
                // Process-level cumulative totals survive client
                // disconnects, so the shutdown log now reports the
                // actual lifetime work the bridge performed rather
                // than just the work for the still-connected subset
                // of clients. The per-client counters remain in
                // `ClientState` for live per-client debugging.
                let cumulative = state_for_video.audio_counters.cumulative_totals();
                let still_connected = state_for_video
                    .video_clients
                    .lock()
                    .map(|clients| clients.len())
                    .unwrap_or(0);
                let per_client_sends: u64 = state_for_video
                    .video_clients
                    .lock()
                    .ok()
                    .map(|clients| {
                        clients
                            .iter()
                            .filter_map(|c| c.audio_frames_sent.lock().ok().map(|v| *v))
                            .sum()
                    })
                    .unwrap_or(0);
                let per_client_drops: u64 = state_for_video
                    .video_clients
                    .lock()
                    .ok()
                    .map(|clients| {
                        clients
                            .iter()
                            .filter_map(|c| c.audio_frames_dropped.lock().ok().map(|v| *v))
                            .sum()
                    })
                    .unwrap_or(0);
                tracing::info!(
                    metric = "audio_pipeline_total",
                    stage = "web_socket_emit",
                    deliveries_emitted = cumulative.frames_sent,
                    sequence_drops = audio_sequence_drops,
                    client_drops = cumulative.frames_dropped,
                    per_client_sends_still_connected = per_client_sends,
                    per_client_drops_still_connected = per_client_drops,
                    still_connected_clients = still_connected,
                    lifetime_client_disconnects = cumulative.client_disconnects,
                    input_errors = audio_errors.input,
                    socket_id_errors = audio_errors.socket_id,
                    socket_missing_errors = audio_errors.socket_missing,
                    routing_errors = audio_errors.routing,
                    emit_errors = audio_errors.emit,
                    errors = audio_errors.total()
                );
                tracing::info!("Stop event received");
                break;
            }
            _ => {}
        }
    }

    // Cleanup
    shared_state.cycle_clip.shutdown();
    power_sse_handle.abort();
    power_transition_handle.abort();
    session_sweep_handle.abort();
    idle_sweep_handle.abort();
    recording_sweep_handle.abort();
    socketio_handle.abort();
    recording_processor.abort();
    schedule_processor.abort();
    arm_command_processor.abort();
    rover_command_processor.abort();
    targeted_media_control_processor.abort();
    tracking_command_processor.abort();
    tts_command_processor.abort();
    audio_stream_processor.abort();
    stt_transport_processor.abort();
    fleet_subscription_processor.abort();
    fleet_select_processor.abort();
    tracing::info!("Web Bridge shutdown complete");

    Ok(())
}

fn convert_web_command_to_arm_command(web_cmd: &WebArmCommand) -> Option<ArmCommand> {
    match web_cmd.command_type.as_str() {
        "joint_position" => {
            web_cmd
                .joint_positions
                .as_ref()
                .map(|positions| ArmCommand::JointPosition {
                    joint_angles: vec![
                        positions.shoulder_pan,
                        positions.shoulder_lift,
                        positions.elbow_flex,
                        positions.wrist_flex,
                        positions.wrist_roll,
                        positions.gripper,
                    ],
                    max_velocity: None,
                })
        }
        "home" => Some(ArmCommand::Home),
        "stop" => Some(ArmCommand::Stop),
        _ => None,
    }
}

fn convert_web_command_to_rover_command(web_cmd: &WebRoverCommand) -> Option<RoverCommand> {
    use std::time::{SystemTime, UNIX_EPOCH};
    use uuid;

    match web_cmd.command_type.as_str() {
        "wheel_positions" => {
            let timestamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis() as u64;
            let command_id = uuid::Uuid::new_v4().to_string();

            Some(RoverCommand::JointPositions {
                wheel1: web_cmd.wheel1.unwrap_or(0.0),
                wheel2: web_cmd.wheel2.unwrap_or(0.0),
                wheel3: web_cmd.wheel3.unwrap_or(0.0),
                timestamp,
                command_id,
            })
        }
        "stop" => {
            let timestamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis() as u64;
            let command_id = uuid::Uuid::new_v4().to_string();

            Some(RoverCommand::Stop {
                timestamp,
                command_id,
            })
        }
        _ => None,
    }
}

fn convert_web_command_to_camera_command(web_cmd: &WebCameraCommand) -> Option<CameraAction> {
    match web_cmd.command.as_str() {
        "start" => Some(CameraAction::Start),
        "stop" => Some(CameraAction::Stop),
        _ => None,
    }
}

fn convert_web_command_to_audio_command(web_cmd: &WebAudioCommand) -> Option<AudioAction> {
    match web_cmd.command.as_str() {
        "start" => Some(AudioAction::Start),
        "stop" => Some(AudioAction::Stop),
        _ => None,
    }
}

fn convert_web_command_to_tracking_command(
    web_cmd: &WebTrackingCommand,
) -> Option<TrackingCommand> {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;

    match web_cmd.command_type.as_str() {
        "enable_detection" => Some(TrackingCommand::EnableDetection { timestamp }),
        "disable_detection" => Some(TrackingCommand::DisableDetection { timestamp }),
        "enable" => Some(TrackingCommand::Enable { timestamp }),
        "disable" => Some(TrackingCommand::Disable { timestamp }),
        "select_target" => {
            if let Some(tracking_id) = web_cmd.tracking_id {
                Some(TrackingCommand::SelectTargetById {
                    tracking_id,
                    timestamp,
                })
            } else {
                web_cmd
                    .detection_index
                    .map(|detection_index| TrackingCommand::SelectTarget {
                        detection_index,
                        timestamp,
                    })
            }
        }
        "clear_target" => Some(TrackingCommand::ClearTarget { timestamp }),
        _ => None,
    }
}

fn current_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn current_tts_config_state(shared_state: &SharedState) -> TtsConfigState {
    shared_state
        .voice_runtime
        .lock()
        .map(|runtime| runtime.config_state(current_timestamp_ms()))
        .unwrap_or_else(|_| TtsConfigState {
            desired_revision: 0,
            desired_config: TtsRuntimeConfig::default(),
            applied_rovers: 0,
            active_rovers: 0,
            rovers: Vec::new(),
            timestamp: current_timestamp_ms(),
        })
}

fn current_voice_statuses(shared_state: &SharedState) -> Vec<VoiceStatus> {
    shared_state
        .voice_runtime
        .lock()
        .map(|runtime| runtime.active_voice_statuses(current_timestamp_ms()))
        .unwrap_or_default()
}

fn emit_tts_config_state(socket: &SocketRef, state: &TtsConfigState) {
    if let Err(error) = state.validate() {
        tracing::warn!(%error, "refusing to emit invalid tts_config_state");
        return;
    }
    match serde_json::to_value(state) {
        Ok(payload) => {
            if let Err(error) = socket.emit("tts_config_state", payload) {
                tracing::warn!(%error, "failed to emit tts_config_state");
            }
        }
        Err(error) => {
            tracing::warn!(%error, "failed to serialize tts_config_state");
        }
    }
}

fn emit_voice_status(socket: &SocketRef, status: &VoiceStatus) {
    if let Err(error) = status.validate() {
        tracing::warn!(%error, "refusing to emit invalid voice_status");
        return;
    }
    match serde_json::to_value(status) {
        Ok(payload) => {
            if let Err(error) = socket.emit("voice_status", payload) {
                tracing::warn!(%error, "failed to emit voice_status");
            }
        }
        Err(error) => {
            tracing::warn!(%error, "failed to serialize voice_status");
        }
    }
}

fn broadcast_tts_config_state(
    io: &SocketIo,
    session_registry: &SessionRegistry,
    state: &TtsConfigState,
) {
    if let Err(error) = state.validate() {
        tracing::warn!(%error, "refusing to broadcast invalid tts_config_state");
        return;
    }
    if let Some(namespace) = io.of("/") {
        emit_authenticated(
            namespace,
            session_registry,
            "tts_config_state",
            serde_json::to_value(state).unwrap_or(Value::Null),
        );
    }
}

fn selected_target_entity(shared_state: &SharedState) -> String {
    shared_state
        .fleet_status
        .lock()
        .map(|status| status.selected_entity.clone())
        .unwrap_or_else(|_| "rover-kiwi".to_string())
}

fn is_target_active(shared_state: &SharedState, entity_id: &str) -> bool {
    shared_state
        .active_rovers_status
        .lock()
        .map(|status| status.active_rovers.contains(&entity_id.to_string()))
        .unwrap_or(false)
}

fn recording_consumer_id(recording_id: &str) -> String {
    format!("recording:{recording_id}")
}

fn unix_now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .try_into()
        .unwrap_or(i64::MAX)
}

fn enqueue_recording_demand(
    shared_state: &SharedState,
    entity_id: &str,
    consumer_id: &str,
    enabled: bool,
) -> Result<(), &'static str> {
    let resources = [
        MediaResource::Camera,
        MediaResource::Jpeg,
        MediaResource::Microphone,
    ];
    let controls = shared_state
        .media_demand_registry
        .lock()
        .map_err(|_| "media demand unavailable")
        .map(|mut registry| {
            if enabled {
                registry.acquire_recording_consumer(entity_id, consumer_id, &resources)
            } else {
                registry.release_recording_consumer(consumer_id)
            }
        })?;
    enqueue_media_controls(
        &shared_state.targeted_media_control_queue,
        &shared_state.targeted_media_control_notify,
        controls,
    );
    Ok(())
}

fn rename_recording_demand(shared_state: &SharedState, request_id: &str, recording_id: &str) {
    if let Ok(mut registry) = shared_state.media_demand_registry.lock() {
        registry.rename_consumer(
            &recording_consumer_id(request_id),
            &recording_consumer_id(recording_id),
        );
    }
}

fn release_recording_demand(shared_state: &SharedState, recording_id: &str) {
    let controls = shared_state
        .media_demand_registry
        .lock()
        .ok()
        .map(|mut registry| {
            registry.release_recording_consumer(&recording_consumer_id(recording_id))
        })
        .unwrap_or_default();
    enqueue_media_controls(
        &shared_state.targeted_media_control_queue,
        &shared_state.targeted_media_control_notify,
        controls,
    );
}

fn apply_scheduled_effects(shared_state: &SharedState, effects: Vec<CoordinatorEffect>) {
    for effect in effects {
        match effect {
            CoordinatorEffect::StartScheduled {
                group_id,
                generation,
                entity_id,
                consumer_id,
                planned_end_ms,
                command,
            } => {
                let failure = if !is_target_active(shared_state, &entity_id) {
                    Some("target rover is not active")
                } else if enqueue_recording_demand(shared_state, &entity_id, &consumer_id, true)
                    .is_err()
                {
                    Some("scheduled media demand unavailable")
                } else if shared_state
                    .recording
                    .enqueue_scheduled_command(
                        command,
                        ScheduledCommandGuard {
                            group_id: group_id.clone(),
                            generation,
                            consumer_id: consumer_id.clone(),
                            planned_end_ms,
                        },
                    )
                    .is_err()
                {
                    // The scheduled consumer is generation-scoped, so this rollback
                    // cannot release a browser/manual recording hold.
                    let _ = enqueue_recording_demand(shared_state, &entity_id, &consumer_id, false);
                    Some("recording command queue is full")
                } else {
                    shared_state
                        .scheduled_coordinator
                        .lock()
                        .map(|mut coordinator| {
                            coordinator.scheduled_start_enqueued(&group_id, generation)
                        })
                        .ok();
                    None
                };
                if let Some(detail) = failure {
                    let effects = shared_state
                        .scheduled_coordinator
                        .lock()
                        .map(|mut coordinator| {
                            coordinator
                                .scheduled_start_enqueue_failed(&group_id, generation, detail)
                        })
                        .unwrap_or_default();
                    apply_scheduled_effects(shared_state, effects);
                }
            }
            CoordinatorEffect::AcquireMedia {
                entity_id,
                consumer_id,
            } => {
                if let Err(error) =
                    enqueue_recording_demand(shared_state, &entity_id, &consumer_id, true)
                {
                    tracing::warn!(%error, entity_id, "failed to acquire scheduled recording demand");
                }
            }
            CoordinatorEffect::ReleaseMedia { consumer_id } => {
                if let Err(error) = enqueue_recording_demand(shared_state, "", &consumer_id, false)
                {
                    tracing::warn!(%error, "failed to release scheduled recording demand");
                }
            }
            CoordinatorEffect::RecorderCommand(command) => {
                let durable_manual_stop = shared_state
                    .scheduled_coordinator
                    .lock()
                    .map(|coordinator| coordinator.is_durable_manual_stop(&command))
                    .unwrap_or(false);
                if durable_manual_stop {
                    // Scheduler suppression is already durable. Wait for the
                    // bounded recorder queue to make room instead of dropping
                    // the exact Stop and diverging from that durable state.
                    while shared_state
                        .recording
                        .enqueue_command(command.clone())
                        .is_err()
                    {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                } else if shared_state
                    .recording
                    .enqueue_command(command.clone())
                    .is_err()
                {
                    tracing::warn!("recording command queue unavailable for scheduled intent");
                    let effects = shared_state
                        .scheduled_coordinator
                        .lock()
                        .map(|mut coordinator| {
                            coordinator.recorder_command_enqueue_failed(&command)
                        })
                        .unwrap_or_default();
                    apply_scheduled_effects(shared_state, effects);
                }
            }
            CoordinatorEffect::ManualRecorderCommand(command) => {
                let RecordingSessionAction::Start { entity_id, .. } = &command.action else {
                    continue;
                };
                let entity_id = entity_id.clone();
                let consumer_id = recording_consumer_id(&command.request_id);
                if enqueue_recording_demand(shared_state, &entity_id, &consumer_id, true).is_err() {
                    tracing::warn!(
                        entity_id,
                        "failed to acquire manual replacement media demand"
                    );
                    continue;
                }
                if shared_state.recording.enqueue_command(command).is_ok() {
                    // The manual session begins only after terminal scheduled status
                    // released the generation-scoped scheduled consumer.
                } else {
                    let _ = enqueue_recording_demand(shared_state, &entity_id, &consumer_id, false);
                    tracing::warn!("recording command queue unavailable for manual replacement");
                }
            }
            CoordinatorEffect::Feedback(feedback) => {
                let _ = shared_state
                    .schedule_feedback_spool
                    .persist_blocking(feedback);
            }
            CoordinatorEffect::InvariantViolation { entity_id } => {
                tracing::error!(
                    entity_id,
                    "recorder snapshot has multiple active sessions; refusing scheduled adoption"
                );
            }
            CoordinatorEffect::ManualStartDeferred { entity_id } => {
                tracing::info!(
                    entity_id,
                    "manual start deferred until scheduled recording finalizes"
                );
            }
        }
    }
}

fn rejected_recording_command(
    request_id: &str,
    reason_code: RecordingReasonCode,
    detail: &str,
) -> RecordingSessionCommandResult {
    RecordingSessionCommandResult {
        protocol_version: robo_rover_lib::RECORDING_PROTOCOL_VERSION,
        request_id: request_id.to_owned(),
        accepted: false,
        recording_id: None,
        reason_code: Some(reason_code),
        detail: Some(detail.chars().take(256).collect()),
    }
}

fn rejected_recording_clip_query(
    request_id: &str,
    reason_code: RecordingReasonCode,
    detail: &str,
) -> RecordingClipQueryResult {
    RecordingClipQueryResult {
        protocol_version: robo_rover_lib::RECORDING_PROTOCOL_VERSION,
        request_id: request_id.to_owned(),
        accepted: false,
        clips: Vec::new(),
        reason_code: Some(reason_code),
        detail: Some(detail.chars().take(256).collect()),
    }
}

fn rejected_recording_playback_ticket(
    request_id: &str,
    reason_code: RecordingReasonCode,
    detail: &str,
) -> Value {
    serde_json::json!({
        "protocol_version": robo_rover_lib::RECORDING_PROTOCOL_VERSION,
        "request_id": request_id,
        "accepted": false,
        "reason_code": reason_code,
        "detail": detail.chars().take(256).collect::<String>(),
    })
}

fn rejected_recording_delete(
    request_id: &str,
    reason_code: RecordingReasonCode,
    detail: &str,
) -> RecordingDeleteResult {
    RecordingDeleteResult {
        protocol_version: robo_rover_lib::RECORDING_PROTOCOL_VERSION,
        request_id: request_id.to_owned(),
        accepted: false,
        recording_id: None,
        reason_code: Some(reason_code),
        detail: Some(detail.chars().take(256).collect()),
    }
}

fn emit_recording_timeout(
    io: &SocketIo,
    state: &SharedState,
    request_id: &str,
    pending: &PendingRequest,
) {
    let detail = "recording request timed out";
    let (event, payload) = match pending.kind {
        RequestKind::Command => (
            "recording_session_command_result",
            serde_json::to_value(rejected_recording_command(
                request_id,
                RecordingReasonCode::Timeout,
                detail,
            ))
            .unwrap_or(Value::Null),
        ),
        RequestKind::ClipList => (
            "recording_clip_list_result",
            serde_json::to_value(rejected_recording_clip_query(
                request_id,
                RecordingReasonCode::Timeout,
                detail,
            ))
            .unwrap_or(Value::Null),
        ),
        RequestKind::PlaybackTicket => (
            "recording_playback_ticket_result",
            rejected_recording_playback_ticket(request_id, RecordingReasonCode::Timeout, detail),
        ),
        RequestKind::Delete => (
            "recording_delete_result",
            serde_json::to_value(rejected_recording_delete(
                request_id,
                RecordingReasonCode::Timeout,
                detail,
            ))
            .unwrap_or(Value::Null),
        ),
    };
    emit_recording_to_owner(io, state, &pending.socket_id, event, payload);
}

fn emit_recording_event(socket: &SocketRef, event: &'static str, payload: impl Serialize) {
    if let Err(error) = socket.emit(event, payload) {
        tracing::debug!(%error, event, "recording event delivery failed");
    }
}

fn emit_recording_to_owner(
    io: &SocketIo,
    state: &SharedState,
    owner: &str,
    event: &'static str,
    payload: Value,
) {
    if !state.session_registry.is_valid(owner) {
        return;
    }
    let Some(namespace) = io.of("/") else {
        return;
    };
    let Ok(socket_id) = owner.parse() else {
        return;
    };
    if let Some(socket) = namespace.get_socket(socket_id) {
        socket.emit(event, payload).ok();
    }
}

fn is_walkie_active(shared_state: &SharedState, entity_id: &str) -> bool {
    shared_state
        .voice_admission
        .lock()
        .map(|mut state| state.is_walkie_active(entity_id, Instant::now()))
        .unwrap_or(false)
}

fn build_tts_ack(
    command_id: &str,
    target_entity_id: &str,
    state: TtsAckState,
    reason_code: Option<VoiceReasonCode>,
    detail: Option<String>,
) -> TtsCommandAck {
    TtsCommandAck {
        command_id: command_id.to_string(),
        target_entity_id: target_entity_id.to_string(),
        state,
        timestamp: current_timestamp_ms(),
        reason_code,
        detail,
    }
}

fn emit_tts_ack(socket: &SocketRef, ack: &TtsCommandAck) {
    if let Err(error) = ack.validate() {
        tracing::warn!(%error, "refusing to emit invalid tts_command_ack");
        return;
    }
    match serde_json::to_value(ack) {
        Ok(payload) => {
            if let Err(error) = socket.emit("tts_command_ack", payload) {
                tracing::warn!(%error, "failed to emit tts_command_ack");
            }
        }
        Err(error) => {
            tracing::warn!(%error, "failed to serialize tts_command_ack");
        }
    }
}

fn convert_web_command_to_tts_command(web_cmd: &WebTtsCommand) -> robo_rover_lib::TtsCommand {
    use robo_rover_lib::TtsPriority;

    robo_rover_lib::TtsCommand {
        command_id: uuid::Uuid::new_v4().to_string(),
        text: web_cmd.text.clone(),
        timestamp: current_timestamp_ms(),
        priority: TtsPriority::Normal,
    }
}

fn create_metadata() -> CommandMetadata {
    CommandMetadata {
        source: InputSource::WebBridge,
        priority: CommandPriority::Normal,
        timestamp: current_timestamp_ms(),
        command_id: uuid::Uuid::new_v4().to_string(),
    }
}

fn emit_power_state(socket: &SocketRef, snapshot: &PowerStateSnapshot) {
    if let Err(error) = snapshot.validate() {
        tracing::warn!(%error, "refusing to emit invalid power_state");
        return;
    }
    match serde_json::to_value(snapshot) {
        Ok(payload) => {
            if let Err(error) = socket.emit("power_state", payload) {
                tracing::warn!(%error, "failed to emit power_state");
            }
        }
        Err(error) => {
            tracing::warn!(%error, "failed to serialize power_state");
        }
    }
}

fn accepted_reply_snapshot(reply: &PowerCommandReply) -> Option<&PowerStateSnapshot> {
    reply.accepted.then_some(reply.snapshot.as_ref()).flatten()
}

fn broadcast_power_state(
    io: &SocketIo,
    session_registry: &SessionRegistry,
    snapshot: &PowerStateSnapshot,
) {
    if let Err(error) = snapshot.validate() {
        tracing::warn!(%error, "refusing to broadcast invalid power_state");
        return;
    }
    if let Some(namespace) = io.of("/") {
        emit_authenticated(
            namespace,
            session_registry,
            "power_state",
            serde_json::to_value(snapshot).unwrap_or(Value::Null),
        );
    }
}

fn emit_power_command_result(socket: &SocketRef, reply: &PowerCommandReply) {
    match serde_json::to_value(reply) {
        Ok(payload) => {
            if let Err(error) = socket.emit("power_command_result", payload) {
                tracing::warn!(%error, "failed to emit power_command_result");
            }
        }
        Err(error) => {
            tracing::warn!(%error, "failed to serialize power_command_result");
        }
    }
}

fn build_command_rejected_payload(
    command: &str,
    entity_id: &str,
    reason_code: PowerReasonCode,
) -> CommandRejectedPayload {
    CommandRejectedPayload {
        command: command.to_owned(),
        entity_id: entity_id.to_owned(),
        reason_code,
        detail: reason_code_detail(reason_code).to_owned(),
    }
}

fn emit_command_rejected(
    socket: &SocketRef,
    command: &str,
    entity_id: &str,
    reason_code: PowerReasonCode,
) {
    let payload = build_command_rejected_payload(command, entity_id, reason_code);
    if let Err(error) = socket.emit("command_rejected", payload) {
        tracing::warn!(%error, command, "failed to emit command_rejected");
    }
}

fn handle_voice_command_audio_ingress<F>(
    shared_state: &SharedState,
    socket_id: &str,
    data: Value,
    emit_rejected: F,
) -> bool
where
    F: FnOnce(CommandRejectedPayload),
{
    let target = selected_target_entity(shared_state);
    if let Err(reason_code) = shared_state.power_client.check_command_allowed(&target) {
        emit_rejected(build_command_rejected_payload(
            "voice_command_audio",
            &target,
            reason_code,
        ));
        return false;
    }
    let frame = match serde_json::from_value::<VoiceCommandAudioFrame>(data) {
        Ok(frame) => frame,
        Err(error) => {
            log_validation_error(socket_id, &format!("Voice audio: {error}"));
            return false;
        }
    };
    if let Err(error) = shared_state.stt_bridge.handle_audio(socket_id, frame) {
        log_validation_error(socket_id, &format!("Voice audio: {error}"));
        return false;
    }
    true
}

fn client_media_entity(shared_state: &SharedState, socket_id: &str) -> String {
    shared_state
        .video_clients
        .lock()
        .ok()
        .and_then(|clients| {
            clients
                .iter()
                .find(|c| c.socket_id == socket_id)
                .map(|c| c.media_entity_id.clone())
        })
        .unwrap_or_else(|| selected_target_entity(shared_state))
}

fn camera_control_requires_active_power(cmd: &WebCameraCommand) -> bool {
    !matches!(
        convert_web_command_to_camera_command(cmd),
        Some(CameraAction::Stop)
    )
}

fn audio_control_requires_active_power(cmd: &WebAudioCommand) -> bool {
    !matches!(
        convert_web_command_to_audio_command(cmd),
        Some(AudioAction::Stop)
    )
}

fn stream_control_requires_active_power(cmd: &WebStreamControlCommand) -> bool {
    let starts_video = match cmd.command.as_str() {
        "start" | "resume" => cmd.video_enabled != Some(false),
        "stop" | "pause" => false,
        _ => true,
    };
    let starts_audio = cmd.audio_enabled == Some(true);
    starts_video || starts_audio
}

fn check_socket_command_allowed(
    shared_state: &SharedState,
    socket: &SocketRef,
    command: &str,
    entity_id: &str,
) -> bool {
    match shared_state.power_client.check_command_allowed(entity_id) {
        Ok(()) => true,
        Err(reason_code) => {
            emit_command_rejected(socket, command, entity_id, reason_code);
            false
        }
    }
}

fn validate_power_command_reason(
    req: &PowerCommandRequest,
) -> Result<(), (PowerReasonCode, String)> {
    robo_rover_lib::types::validate_power_protocol_version(req.protocol_version)
        .map_err(|detail| (PowerReasonCode::InvalidRequest, detail))?;
    robo_rover_lib::types::validate_uuid("request_id", &req.request_id)
        .map_err(|detail| (PowerReasonCode::InvalidRequest, detail))?;
    robo_rover_lib::types::validate_power_entity_id(&req.entity_id)
        .map_err(|detail| (PowerReasonCode::InvalidEntity, detail))?;
    match &req.action {
        PowerAction::SetStandby {
            cycle_interval_s: Some(secs),
        }
        | PowerAction::SetCycleInterval {
            cycle_interval_s: secs,
        } => robo_rover_lib::types::validate_cycle_interval_secs(*secs)
            .map_err(|detail| (PowerReasonCode::InvalidInterval, detail)),
        PowerAction::StartCycleClip {
            cycle_id,
            clip_seconds,
        } => {
            robo_rover_lib::types::validate_cycle_id(cycle_id)
                .map_err(|detail| (PowerReasonCode::InvalidRequest, detail))?;
            robo_rover_lib::types::validate_cycle_clip_seconds(*clip_seconds)
                .map_err(|detail| (PowerReasonCode::InvalidRequest, detail))
        }
        PowerAction::SetLightSleep
        | PowerAction::SetStandby {
            cycle_interval_s: None,
        }
        | PowerAction::Wake
        | PowerAction::StopToStandby
        | PowerAction::GetState => Ok(()),
    }
}

fn validate_and_guard_power_command(
    shared_state: &SharedState,
    req: &PowerCommandRequest,
) -> Option<PowerCommandReply> {
    if let Err((reason_code, detail)) = validate_power_command_reason(req) {
        return Some(PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: req.request_id.clone(),
            accepted: false,
            reason_code: Some(reason_code),
            detail: Some(detail),
            snapshot: None,
        });
    }

    let (in_roster, selected_entity) = shared_state
        .fleet_status
        .lock()
        .map(|fleet| {
            (
                fleet.fleet_roster.iter().any(|id| id == &req.entity_id),
                fleet.selected_entity.clone(),
            )
        })
        .unwrap_or((false, String::new()));

    if !in_roster {
        return Some(PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: req.request_id.clone(),
            accepted: false,
            reason_code: Some(PowerReasonCode::InvalidEntity),
            detail: Some(format!("unknown entity_id: {}", req.entity_id)),
            snapshot: None,
        });
    }

    if matches!(
        req.action,
        PowerAction::StartCycleClip { .. } | PowerAction::StopToStandby
    ) {
        return Some(PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: req.request_id.clone(),
            accepted: false,
            reason_code: Some(PowerReasonCode::InvalidRequest),
            detail: Some("internal power action is not allowed from browser".to_string()),
            snapshot: shared_state.power_client.cached_snapshot(&req.entity_id),
        });
    }

    // OQ1 guard: zenoh_bridge routes rover/arm/tracking commands to selected_entity only.
    if matches!(
        req.action,
        PowerAction::SetStandby { .. } | PowerAction::Wake | PowerAction::SetLightSleep
    ) && req.entity_id != selected_entity
    {
        return Some(PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: req.request_id.clone(),
            accepted: false,
            reason_code: Some(PowerReasonCode::NotSelectedRover),
            detail: Some("Only the currently selected rover is supported".to_string()),
            snapshot: shared_state.power_client.cached_snapshot(&req.entity_id),
        });
    }

    None
}

async fn drain_active_recordings_for_standby(
    shared_state: &SharedState,
    entity_id: &str,
    timeout: Duration,
) -> bool {
    let active_ids = shared_state
        .recording
        .active_recordings_for_entity(entity_id);
    if active_ids.is_empty() {
        return true;
    }

    let deadline = tokio::time::Instant::now() + timeout;
    let mut all_drained = true;
    for rec_id in active_ids {
        let now = tokio::time::Instant::now();
        if now >= deadline {
            all_drained = false;
            break;
        }
        let stop_req_id = uuid::Uuid::new_v4().to_string();
        if let Err(err) = shared_state.recording.admit_internal(&stop_req_id) {
            tracing::warn!(
                entity_id,
                recording_id = %rec_id,
                stop_request_id = %stop_req_id,
                %err,
                "failed to admit standby pre-stop recording command"
            );
        }
        let stop_cmd = RecordingSessionCommand {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            request_id: stop_req_id.clone(),
            action: RecordingSessionAction::Stop {
                recording_id: rec_id.clone(),
            },
        };
        let scheduled_stop = shared_state
            .scheduled_coordinator
            .lock()
            .ok()
            .and_then(|mut coordinator| coordinator.suppress_manual_stop(stop_cmd.clone()));
        if let Some(effects) = scheduled_stop {
            apply_scheduled_effects(shared_state, effects);
        } else if shared_state.recording.enqueue_command(stop_cmd).is_err() {
            shared_state.recording.release_internal(&stop_req_id);
            all_drained = false;
            continue;
        }
        let remaining = deadline.saturating_duration_since(now);
        if !shared_state
            .recording
            .wait_recording_stopped(&rec_id, &stop_req_id, remaining)
            .await
        {
            tracing::warn!(
                entity_id,
                recording_id = %rec_id,
                "pre-stop recording drain timed out; continuing standby transition"
            );
            all_drained = false;
        }
    }
    all_drained
}

fn enqueue_pre_stop_initial_commands(shared_state: &SharedState) {
    push_and_notify(
        &shared_state.tracking_command_queue,
        &shared_state.tracking_command_notify,
        WebTrackingCommand {
            command_type: "disable_detection".to_string(),
            tracking_id: None,
            detection_index: None,
        },
    );
    push_and_notify(
        &shared_state.arm_command_queue,
        &shared_state.arm_command_notify,
        WebArmCommand {
            command_type: "stop".to_string(),
            joint_positions: None,
        },
    );
    push_and_notify(
        &shared_state.rover_command_queue,
        &shared_state.rover_command_notify,
        WebRoverCommand {
            command_type: "stop".to_string(),
            wheel1: None,
            wheel2: None,
            wheel3: None,
            wheel4: None,
        },
    );
}

fn enqueue_pre_stop_post_settle_commands(shared_state: &SharedState) {
    // Re-send normal RoverCommand::Stop + ArmCommand::Stop AFTER settle (> 500ms D1b
    // stale-servo timeout) so rover_controller expires active visual servo and emits Stop.
    push_and_notify(
        &shared_state.rover_command_queue,
        &shared_state.rover_command_notify,
        WebRoverCommand {
            command_type: "stop".to_string(),
            wheel1: None,
            wheel2: None,
            wheel3: None,
            wheel4: None,
        },
    );
    push_and_notify(
        &shared_state.arm_command_queue,
        &shared_state.arm_command_notify,
        WebArmCommand {
            command_type: "stop".to_string(),
            joint_positions: None,
        },
    );
}

async fn forward_power_command(
    shared_state: &SharedState,
    req: &PowerCommandRequest,
) -> PowerCommandReply {
    match shared_state.power_client.send_command(req).await {
        Ok(reply) => reply,
        Err(err) => {
            let is_timeout = err.chain().any(|cause| {
                cause
                    .downcast_ref::<reqwest::Error>()
                    .is_some_and(|e| e.is_timeout())
            });
            let reason_code = if is_timeout {
                PowerReasonCode::Timeout
            } else {
                PowerReasonCode::DoraCliError
            };
            PowerCommandReply {
                protocol_version: POWER_PROTOCOL_VERSION,
                request_id: req.request_id.clone(),
                accepted: false,
                reason_code: Some(reason_code),
                detail: Some(err.to_string()),
                snapshot: shared_state.power_client.cached_snapshot(&req.entity_id),
            }
        }
    }
}

async fn execute_set_standby(
    shared_state: &SharedState,
    req: PowerCommandRequest,
) -> PowerCommandReply {
    // Step 1: Activate pre_stopping gate with RAII drop guard.
    let Some(_guard) =
        PreStoppingGuard::try_acquire(shared_state.power_client.clone(), &req.entity_id)
    else {
        return PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: req.request_id,
            accepted: false,
            reason_code: Some(PowerReasonCode::BusyTransition),
            detail: Some("power transition already in progress".to_string()),
            snapshot: shared_state.power_client.cached_snapshot(&req.entity_id),
        };
    };

    // Step 2: Enqueue DisableDetection, Arm Stop, initial normal Rover Stop,
    // and drain any active manual/scheduled recording (bounded <= 18 s, F1).
    enqueue_pre_stop_initial_commands(shared_state);
    let _ =
        drain_active_recordings_for_standby(shared_state, &req.entity_id, Duration::from_secs(18))
            .await;

    // Step 3: Settle past Step 0 D1b 500ms stale-servo timeout (default 600ms, F3).
    tokio::time::sleep(Duration::from_millis(shared_state.pre_stop_settle_ms)).await;

    // Step 4: Re-enqueue normal Rover Stop + Arm Stop, then flush 100ms.
    enqueue_pre_stop_post_settle_commands(shared_state);
    tokio::time::sleep(Duration::from_millis(100)).await;

    // Step 5: Forward SetStandby to power_service; _guard drops on return.
    forward_power_command(shared_state, &req).await
}

async fn execute_power_command(
    shared_state: &SharedState,
    req: PowerCommandRequest,
) -> PowerCommandReply {
    if let Some(reply) = validate_and_guard_power_command(shared_state, &req) {
        return reply;
    }

    if matches!(req.action, PowerAction::SetStandby { .. }) {
        return execute_set_standby(shared_state, req).await;
    }

    if shared_state.power_client.is_pre_stopping(&req.entity_id) {
        return PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: req.request_id,
            accepted: false,
            reason_code: Some(PowerReasonCode::BusyTransition),
            detail: Some(reason_code_detail(PowerReasonCode::BusyTransition).to_string()),
            snapshot: shared_state.power_client.cached_snapshot(&req.entity_id),
        };
    }

    forward_power_command(shared_state, &req).await
}

fn send_tts_config_command(
    node_handle: &Mutex<DoraNode>,
    tts_config_command_output: &DataId,
    command: &TtsConfigCommand,
) -> bool {
    let serialized = match serde_json::to_vec(command) {
        Ok(serialized) => serialized,
        Err(error) => {
            tracing::error!(%error, "failed to serialize TTS config command");
            return false;
        }
    };
    let arrow_data = BinaryArray::from_vec(vec![serialized.as_slice()]);
    node_handle
        .lock()
        .ok()
        .and_then(|mut node_guard| {
            node_guard
                .send_output(
                    tts_config_command_output.clone(),
                    Default::default(),
                    arrow_data,
                )
                .ok()
        })
        .is_some()
}

fn plan_voice_status_tts_replay(
    shared_state: &SharedState,
    status: &VoiceStatus,
    now: Instant,
) -> Option<TtsConfigCommand> {
    if status.state == VoiceState::Unavailable {
        return None;
    }
    let mut runtime = shared_state.voice_runtime.lock().ok()?;
    runtime.take_due_replay_command(
        &status.entity_id,
        status.applied_revision,
        now,
        DEFAULT_TTS_REPLAY_COOLDOWN,
    )
}

fn maybe_replay_tts_config_on_voice_status(
    shared_state: &SharedState,
    node_handle: &Mutex<DoraNode>,
    tts_config_command_output: &DataId,
    status: &VoiceStatus,
) {
    if let Some(cmd) = plan_voice_status_tts_replay(shared_state, status, Instant::now()) {
        if send_tts_config_command(node_handle, tts_config_command_output, &cmd) {
            tracing::info!(
                entity_id = %status.entity_id,
                applied_revision = status.applied_revision,
                desired_revision = cmd.revision,
                "replayed TtsConfigCommand after wake via voice_status"
            );
        } else {
            tracing::error!(
                entity_id = %status.entity_id,
                revision = cmd.revision,
                "failed to replay tts_config_command to Dora after wake"
            );
        }
    }
}

const WAKE_MEDIA_RESYNC_DELAYS_MS: &[u64] = &[500, 1_000, 2_000, 3_000, 5_000];

fn spawn_wake_media_resync_with_delays(
    shared_state: SharedState,
    entity_id: String,
    delays_ms: &'static [u64],
) {
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    handle.spawn(async move {
        for (idx, delay_ms) in delays_ms.iter().enumerate() {
            tokio::time::sleep(Duration::from_millis(*delay_ms)).await;
            if shared_state.power_client.cached_mode(&entity_id) != Some(PowerMode::Active) {
                break;
            }
            let controls = shared_state
                .media_demand_registry
                .lock()
                .ok()
                .and_then(|registry| registry.snapshot_entity_controls(&entity_id));
            let Some(control) = controls else {
                break;
            };
            let video_wanted =
                control.camera_enabled == Some(true) || control.jpeg_enabled == Some(true);
            let video_resumed = shared_state
                .video_sequences
                .lock()
                .ok()
                .map(|seqs| seqs.contains_key(&entity_id))
                .unwrap_or(false);
            if video_wanted && video_resumed {
                break;
            }
            enqueue_media_controls(
                &shared_state.targeted_media_control_queue,
                &shared_state.targeted_media_control_notify,
                Some(control),
            );
            if !video_wanted && idx >= 2 {
                break;
            }
        }
    });
}

fn handle_power_transition(shared_state: &SharedState, transition: PowerStateTransition) {
    shared_state.cycle_clip.on_power_state(&transition.snapshot);

    if transition.snapshot.mode == PowerMode::LightSleep {
        let entity_id = &transition.snapshot.entity_id;
        let active_recording_controls =
            shared_state
                .media_demand_registry
                .lock()
                .ok()
                .and_then(|registry| {
                    registry
                        .has_recording_demand(entity_id)
                        .then(|| registry.snapshot_entity_controls(entity_id))
                        .flatten()
                });
        enqueue_media_controls(
            &shared_state.targeted_media_control_queue,
            &shared_state.targeted_media_control_notify,
            active_recording_controls,
        );
    }

    if transition.snapshot.mode == PowerMode::Active
        && matches!(
            transition.previous_mode,
            Some(PowerMode::Standby | PowerMode::Waking | PowerMode::CycleClip)
        )
    {
        let entity_id = &transition.snapshot.entity_id;
        if let Ok(mut sequences) = shared_state.video_sequences.lock() {
            sequences.remove(entity_id);
        }
        if let Ok(mut runtime) = shared_state.voice_runtime.lock() {
            runtime.reset_rover_for_wake(entity_id);
        }
        let controls = shared_state
            .media_demand_registry
            .lock()
            .ok()
            .and_then(|registry| registry.snapshot_entity_controls(entity_id));
        let has_controls = controls.is_some();
        enqueue_media_controls(
            &shared_state.targeted_media_control_queue,
            &shared_state.targeted_media_control_notify,
            controls,
        );
        // Replay demand briefly while the newly booted rover Zenoh bridge finishes peering
        // so open viewers resume automatically once the rover subscribes (SE8).
        if has_controls {
            spawn_wake_media_resync_with_delays(
                shared_state.clone(),
                entity_id.clone(),
                WAKE_MEDIA_RESYNC_DELAYS_MS,
            );
        }
    }
}

fn handle_scheduled_recording_intent(shared_state: &SharedState, intent: ScheduledRecordingIntent) {
    let effects = {
        let standby_rejected = intent.action == ScheduledRecordingIntentAction::Acquire
            && shared_state
                .power_client
                .is_standby_for_schedule(&intent.entity_id);
        let mut coordinator = shared_state.scheduled_coordinator.lock().unwrap();
        if standby_rejected {
            coordinator.reject_for_standby(&intent)
        } else {
            coordinator.apply(intent)
        }
    };
    apply_scheduled_effects(shared_state, effects);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording_processor_loops::ScheduleFeedbackSpool;
    use socketioxide::packet::{Packet, PacketData};

    #[test]
    fn video_frame_packet_uses_binary_attachment_not_json_byte_array() {
        let payload = browser_video_frame_payload(1_717_000_000_000, 42, 640, 480, "jpeg");
        let jpeg = vec![0xff, 0xd8, 0xff, 0xd9];
        let packet = Packet::bin_event("/", "video_frame", payload, vec![jpeg.clone()]);

        match packet.inner {
            PacketData::BinaryEvent(event, binary, None) => {
                assert_eq!(event, "video_frame");
                assert_eq!(binary.bin, vec![jpeg]);
                assert_eq!(binary.data[0]["frame_id"], 42);
                assert!(binary.data[0].get("data").is_none());
                assert_eq!(binary.data[1]["_placeholder"], true);
                assert_eq!(binary.data[1]["num"], 0);
            }
            other => panic!("expected binary event, got {other:?}"),
        }
    }

    #[test]
    fn browser_jpeg_payload_validation_accepts_marker_bounded_payload() {
        let jpeg = [0xff, 0xd8, 0x11, 0x22, 0xff, 0xd9];

        assert!(validate_browser_jpeg_payload(&jpeg).is_ok());
    }

    #[test]
    fn browser_jpeg_payload_validation_rejects_empty_or_truncated_payload() {
        assert!(validate_browser_jpeg_payload(&[]).is_err());
        assert!(validate_browser_jpeg_payload(&[0xff, 0xd8, 0x11, 0x22]).is_err());
        assert!(validate_browser_jpeg_payload(&[0x00, 0xd8, 0xff, 0xd9]).is_err());
    }

    #[test]
    fn browser_audio_packet_uses_one_binary_attachment_and_metadata_only() {
        let origin = AudioFrameMetadata {
            stream_id: uuid::Uuid::from_u128(42),
            frame_id: 7,
            capture_timestamp_ms: 1_717_000_000_000,
            sample_rate: 16_000,
            channels: 1,
            sample_count: 800,
            format: PcmSampleFormat::S16Le,
        };
        let payload = browser_audio_frame_payload(origin, "rover-a", "rover_microphone");
        let pcm = vec![0u8; 1_600];
        let packet = Packet::bin_event("/", "audio_frame", payload, vec![pcm.clone()]);

        match packet.inner {
            PacketData::BinaryEvent(event, binary, None) => {
                assert_eq!(event, "audio_frame");
                assert_eq!(binary.bin, vec![pcm]);
                assert_eq!(binary.data[0]["protocol_version"], 1);
                assert_eq!(binary.data[0]["stream_id"], origin.stream_id.to_string());
                assert_eq!(binary.data[0]["frame_id"], origin.frame_id);
                assert_eq!(
                    binary.data[0]["capture_timestamp_ms"],
                    origin.capture_timestamp_ms
                );
                assert_eq!(binary.data[0]["sample_count"], origin.sample_count);
                assert_eq!(binary.data[0]["duration_ms"], 50.0);
                assert_eq!(binary.data[0]["entity_id"], "rover-a");
                assert!(binary.data[0].get("data").is_none());
                assert_eq!(binary.data[1]["_placeholder"], true);
                assert_eq!(binary.data[1]["num"], 0);
            }
            other => panic!("expected binary event, got {other:?}"),
        }
    }

    #[test]
    fn browser_pcm_validation_accepts_standard_s16le_frame() {
        let metadata = AudioFrameMetadata {
            stream_id: uuid::Uuid::from_u128(42),
            frame_id: 7,
            capture_timestamp_ms: 1_717_000_000_000,
            sample_rate: 16_000,
            channels: 1,
            sample_count: 800,
            format: PcmSampleFormat::S16Le,
        };

        assert!(validate_browser_pcm_payload(metadata, 1_600).is_ok());
    }

    #[test]
    fn browser_pcm_validation_rejects_format_and_length_mismatches() {
        let metadata = AudioFrameMetadata {
            stream_id: uuid::Uuid::from_u128(42),
            frame_id: 7,
            capture_timestamp_ms: 1_717_000_000_000,
            sample_rate: 16_000,
            channels: 1,
            sample_count: 2,
            format: PcmSampleFormat::S16Le,
        };

        assert!(validate_browser_pcm_payload(metadata, 3).is_err());
        assert!(validate_browser_pcm_payload(metadata, 6).is_err());
        assert!(validate_browser_pcm_payload(
            AudioFrameMetadata {
                format: PcmSampleFormat::F32Le,
                ..metadata
            },
            8,
        )
        .is_err());
    }

    #[test]
    fn audio_drop_accounting_is_separate_from_video_drops() {
        let client = ClientState::new("client-a".to_owned(), "rover-a".to_owned());

        client.mark_audio_dropped();

        assert_eq!(*client.audio_frames_dropped.lock().unwrap(), 1);
        assert_eq!(*client.frames_dropped.lock().unwrap(), 0);
    }

    #[test]
    fn inactive_rover_cannot_become_browser_demand_target() {
        let active = ActiveRoversStatus::new(vec!["rover-a".into()]);
        assert!(active_rover_status_includes(&active, "rover-a"));
        assert!(!active_rover_status_includes(&active, "rover-b"));
    }

    #[test]
    fn walkie_activity_expires_after_ttl() {
        let mut admission = VoiceAdmissionState::default();
        let start = Instant::now();

        admission.note_walkie_frame("rover-kiwi", start);
        assert!(admission.is_walkie_active("rover-kiwi", start));
        assert!(admission.is_walkie_active(
            "rover-kiwi",
            start + WALKIE_ACTIVITY_TTL - Duration::from_millis(1),
        ));
        assert!(!admission.is_walkie_active(
            "rover-kiwi",
            start + WALKIE_ACTIVITY_TTL + Duration::from_millis(1),
        ));
    }

    #[test]
    fn rejected_tts_ack_uses_contract_reason_codes() {
        let ack = build_tts_ack(
            "550e8400-e29b-41d4-a716-446655440000",
            "rover-kiwi",
            TtsAckState::Rejected,
            Some(VoiceReasonCode::WalkieActive),
            Some("walkie stream is active".into()),
        );

        assert_eq!(ack.target_entity_id, "rover-kiwi");
        assert_eq!(ack.state, TtsAckState::Rejected);
        assert_eq!(ack.reason_code, Some(VoiceReasonCode::WalkieActive));
        ack.validate().unwrap();
    }

    fn test_shared_state(selected: &str, active: &[&str]) -> SharedState {
        let client_options = mongodb::options::ClientOptions::builder()
            .hosts(vec![mongodb::options::ServerAddress::Tcp {
                host: "127.0.0.1".into(),
                port: Some(27017),
            }])
            .build();
        let db = mongodb::Client::with_options(client_options)
            .unwrap()
            .database("web_bridge_unit_test");
        let spool = RecordingScheduleFeedbackSpool::from_database(db);
        let state = SharedState::new(spool);
        {
            let mut fleet = state.fleet_status.lock().unwrap();
            fleet.selected_entity = selected.to_owned();
            fleet.fleet_roster = active.iter().map(|s| (*s).to_owned()).collect();
        }
        {
            let mut active_rovers = state.active_rovers_status.lock().unwrap();
            active_rovers.active_rovers = active.iter().map(|s| (*s).to_owned()).collect();
        }
        state
    }

    fn register_test_client(state: &SharedState, socket_id: &str) {
        let entity_id = state.fleet_status.lock().unwrap().selected_entity.clone();
        state
            .video_clients
            .lock()
            .unwrap()
            .push(ClientState::new(socket_id.to_owned(), entity_id));
    }

    #[test]
    fn client_state_defaults_disable_auto_streaming() {
        let client = ClientState::new("socket-default".to_owned(), "rover-a".to_owned());

        assert!(!client.video_enabled);
        assert!(!client.audio_enabled);
        assert!(!client.views_video_from("rover-a"));
        assert!(!client.should_send_audio("rover-a"));
    }

    #[test]
    fn untagged_media_is_attributed_only_to_the_standalone_rover() {
        let mut parameters = BTreeMap::new();
        assert_eq!(media_source_entity(&parameters, None), None);
        assert_eq!(
            media_source_entity(&parameters, Some("rover-a")),
            Some("rover-a")
        );

        parameters.insert(
            "entity_id".into(),
            dora_node_api::Parameter::String("rover-b".into()),
        );
        assert_eq!(
            media_source_entity(&parameters, Some("rover-a")),
            Some("rover-b")
        );
        parameters.insert(
            "entity_id".into(),
            dora_node_api::Parameter::String(" ".into()),
        );
        assert_eq!(media_source_entity(&parameters, Some("rover-a")), None);
    }

    #[tokio::test]
    async fn browser_media_routes_only_to_each_sockets_selected_rover() {
        let state = test_shared_state("rover-a", &["rover-a", "rover-b"]);
        register_test_client(&state, "viewer-a");
        register_test_client(&state, "viewer-b");

        let start = WebStreamControlCommand {
            command: "start".into(),
            video_enabled: Some(true),
            audio_enabled: Some(true),
            target_fps: None,
        };
        apply_stream_control(&state, "viewer-b", &start);
        apply_fleet_select(
            &state,
            "viewer-b",
            &FleetSelectCommand {
                entity_id: "rover-b".into(),
                timestamp: 1,
            },
        )
        .unwrap();
        // Starting the other browser after the global default changed must not
        // switch its media target or let it receive the other browser's frames.
        let states = apply_stream_control(&state, "viewer-a", &start);
        assert_eq!(states[0].entity_id, "rover-a");
        assert!(states[0].stream_enabled && states[0].audio_enabled);

        let clients = state.video_clients.lock().unwrap();
        for (entity_id, socket_id) in [("rover-a", "viewer-a"), ("rover-b", "viewer-b")] {
            let video: Vec<_> = clients
                .iter()
                .filter(|client| client.views_video_from(entity_id))
                .map(|client| client.socket_id.as_str())
                .collect();
            let audio: Vec<_> = clients
                .iter()
                .filter(|client| client.should_send_audio(entity_id))
                .map(|client| client.socket_id.as_str())
                .collect();
            assert_eq!(video, [socket_id]);
            assert_eq!(audio, [socket_id]);
        }
    }

    #[tokio::test]
    async fn camera_stop_after_stream_start_releases_both_intents_and_emits_stop() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        register_test_client(&state, "s1");

        let started = apply_stream_control(
            &state,
            "s1",
            &WebStreamControlCommand {
                command: "start".into(),
                video_enabled: None,
                audio_enabled: None,
                target_fps: None,
            },
        );
        assert_eq!(started.len(), 1);
        assert!(started[0].camera_enabled);
        assert!(started[0].stream_enabled);
        assert!(!started[0].audio_enabled);
        assert!(state.video_clients.lock().unwrap()[0].video_enabled);
        state.targeted_media_control_queue.lock().unwrap().clear();

        let stopped = apply_camera_control(
            &state,
            "s1",
            &WebCameraCommand {
                command: "stop".into(),
            },
        );
        assert_eq!(stopped.len(), 1);
        assert_eq!(stopped[0].entity_id, "rover-kiwi");
        assert!(!stopped[0].camera_enabled);
        assert!(!stopped[0].stream_enabled);
        assert!(!state.video_clients.lock().unwrap()[0].video_enabled);

        {
            let registry = state.media_demand_registry.lock().unwrap();
            assert!(!registry.has_consumer(&browser_consumer_id("s1", "camera")));
            assert!(!registry.has_consumer(&browser_consumer_id("s1", "stream")));
        }

        let controls: Vec<_> = state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .drain(..)
            .collect();
        assert_eq!(
            controls,
            vec![TargetedMediaControl {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                entity_id: "rover-kiwi".into(),
                camera_enabled: Some(false),
                jpeg_enabled: Some(false),
                microphone_enabled: None,
                light_sleep_recording_wake: None,
            }]
        );
    }

    #[tokio::test]
    async fn audio_stop_after_stream_start_releases_both_intents_and_emits_stop() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        register_test_client(&state, "s1");

        let started = apply_stream_control(
            &state,
            "s1",
            &WebStreamControlCommand {
                command: "start".into(),
                video_enabled: Some(true),
                audio_enabled: Some(true),
                target_fps: None,
            },
        );
        assert!(started[0].audio_enabled);
        assert!(state.video_clients.lock().unwrap()[0].audio_enabled);
        state.targeted_media_control_queue.lock().unwrap().clear();

        let stopped = apply_audio_control(
            &state,
            "s1",
            &WebAudioCommand {
                command: "stop".into(),
            },
        );
        assert_eq!(stopped.len(), 1);
        assert!(!stopped[0].audio_enabled);
        assert!(!state.video_clients.lock().unwrap()[0].audio_enabled);

        {
            let registry = state.media_demand_registry.lock().unwrap();
            assert!(!registry.has_demand("rover-kiwi", MediaResource::Microphone));
        }

        let controls: Vec<_> = state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .drain(..)
            .collect();
        assert_eq!(
            controls,
            vec![TargetedMediaControl {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                entity_id: "rover-kiwi".into(),
                camera_enabled: None,
                jpeg_enabled: None,
                microphone_enabled: Some(false),
                light_sleep_recording_wake: None,
            }]
        );
    }

    #[tokio::test]
    async fn fresh_socket_stop_emits_stop_without_prior_acquire_and_respects_other_consumers() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        register_test_client(&state, "s-fresh");

        // Rover booted ON before any browser acquired demand: stop must still emit.
        apply_camera_control(
            &state,
            "s-fresh",
            &WebCameraCommand {
                command: "stop".into(),
            },
        );
        apply_audio_control(
            &state,
            "s-fresh",
            &WebAudioCommand {
                command: "stop".into(),
            },
        );
        let controls: Vec<_> = state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .drain(..)
            .collect();
        assert_eq!(
            controls,
            vec![
                TargetedMediaControl {
                    protocol_version: RECORDING_PROTOCOL_VERSION,
                    entity_id: "rover-kiwi".into(),
                    camera_enabled: Some(false),
                    jpeg_enabled: Some(false),
                    microphone_enabled: None,
                    light_sleep_recording_wake: None,
                },
                TargetedMediaControl {
                    protocol_version: RECORDING_PROTOCOL_VERSION,
                    entity_id: "rover-kiwi".into(),
                    camera_enabled: None,
                    jpeg_enabled: None,
                    microphone_enabled: Some(false),
                    light_sleep_recording_wake: None,
                },
            ]
        );

        // When an active recorder holds demand, fresh socket stop must NOT stop hardware.
        enqueue_recording_demand(&state, "rover-kiwi", "recording:rec-1", true).unwrap();
        state.targeted_media_control_queue.lock().unwrap().clear();

        apply_camera_control(
            &state,
            "s-fresh",
            &WebCameraCommand {
                command: "stop".into(),
            },
        );
        apply_audio_control(
            &state,
            "s-fresh",
            &WebAudioCommand {
                command: "stop".into(),
            },
        );
        assert!(state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .is_empty());

        // When a second browser holds demand, first browser stop preserves hardware for viewer 2.
        release_recording_demand(&state, "rec-1");
        state.targeted_media_control_queue.lock().unwrap().clear();

        register_test_client(&state, "s-viewer-2");
        apply_stream_control(
            &state,
            "s-viewer-2",
            &WebStreamControlCommand {
                command: "start".into(),
                video_enabled: None,
                audio_enabled: Some(true),
                target_fps: None,
            },
        );
        state.targeted_media_control_queue.lock().unwrap().clear();

        apply_camera_control(
            &state,
            "s-fresh",
            &WebCameraCommand {
                command: "stop".into(),
            },
        );
        apply_audio_control(
            &state,
            "s-fresh",
            &WebAudioCommand {
                command: "stop".into(),
            },
        );
        assert!(state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .is_empty());
        assert!(state.video_clients.lock().unwrap()[1].video_enabled);
        assert!(state.video_clients.lock().unwrap()[1].audio_enabled);
    }

    #[tokio::test]
    async fn stream_stop_preserves_camera_intent_and_respects_video_enabled_false_on_start() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        register_test_client(&state, "s1");

        apply_camera_control(
            &state,
            "s1",
            &WebCameraCommand {
                command: "start".into(),
            },
        );
        apply_stream_control(
            &state,
            "s1",
            &WebStreamControlCommand {
                command: "start".into(),
                video_enabled: None,
                audio_enabled: None,
                target_fps: None,
            },
        );
        state.targeted_media_control_queue.lock().unwrap().clear();

        let stopped = apply_stream_control(
            &state,
            "s1",
            &WebStreamControlCommand {
                command: "stop".into(),
                video_enabled: None,
                audio_enabled: None,
                target_fps: None,
            },
        );
        assert!(stopped[0].camera_enabled);
        assert!(!stopped[0].stream_enabled);
        assert!(!state.video_clients.lock().unwrap()[0].video_enabled);

        let controls: Vec<_> = state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .drain(..)
            .collect();
        assert_eq!(
            controls,
            vec![TargetedMediaControl {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                entity_id: "rover-kiwi".into(),
                camera_enabled: None,
                jpeg_enabled: Some(false),
                microphone_enabled: None,
                light_sleep_recording_wake: None,
            }]
        );

        // `stream_control: start` with `video_enabled: Some(false)` must not enable video.
        let audio_only = apply_stream_control(
            &state,
            "s1",
            &WebStreamControlCommand {
                command: "start".into(),
                video_enabled: Some(false),
                audio_enabled: Some(true),
                target_fps: None,
            },
        );
        assert!(!audio_only[0].stream_enabled);
        assert!(audio_only[0].audio_enabled);
        assert!(!state.video_clients.lock().unwrap()[0].video_enabled);
        assert!(state.video_clients.lock().unwrap()[0].audio_enabled);
    }

    #[tokio::test]
    async fn entity_media_state_resets_on_last_disconnect_and_serializes_contract_fields() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi", "rover-b"]);
        register_test_client(&state, "s1");

        apply_stream_control(
            &state,
            "s1",
            &WebStreamControlCommand {
                command: "start".into(),
                video_enabled: Some(true),
                audio_enabled: Some(true),
                target_fps: Some(30),
            },
        );
        state.targeted_media_control_queue.lock().unwrap().clear();

        // Disconnect removes socket, releases rover demand, and returns reset EntityMediaState.
        let updated = remove_browser_media_demand(&state, "s1");
        assert!(state.video_clients.lock().unwrap().is_empty());
        assert!(!state
            .media_demand_registry
            .lock()
            .unwrap()
            .has_demand("rover-kiwi", MediaResource::Camera));
        assert!(!state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .is_empty());

        assert_eq!(updated.len(), 1);
        assert_eq!(updated[0].entity_id, "rover-kiwi");
        assert!(!updated[0].camera_enabled);
        assert!(!updated[0].stream_enabled);
        assert!(!updated[0].audio_enabled);

        let reset = current_entity_media_state(&state, "rover-kiwi");
        assert_eq!(reset.entity_id, "rover-kiwi");
        assert!(!reset.camera_enabled);
        assert!(!reset.stream_enabled);
        assert!(!reset.audio_enabled);

        // Unconfigured entities default to all false and serialize the exact contract JSON.
        let default_b = current_entity_media_state(&state, "rover-b");
        let json = serde_json::to_value(&default_b).unwrap();
        let obj = json.as_object().unwrap();
        assert_eq!(obj.len(), 5);
        assert_eq!(obj["entity_id"], "rover-b");
        assert_eq!(obj["camera_enabled"], false);
        assert_eq!(obj["stream_enabled"], false);
        assert_eq!(obj["audio_enabled"], false);
        assert!(obj["updated_at_ms"].as_u64().is_some());
    }

    #[tokio::test]
    async fn fleet_select_updates_media_state_for_both_old_and_new_entity() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi", "rover-b"]);
        register_test_client(&state, "s1");

        apply_camera_control(
            &state,
            "s1",
            &WebCameraCommand {
                command: "start".into(),
            },
        );
        apply_stream_control(
            &state,
            "s1",
            &WebStreamControlCommand {
                command: "start".into(),
                video_enabled: Some(true),
                audio_enabled: Some(true),
                target_fps: None,
            },
        );
        state.targeted_media_control_queue.lock().unwrap().clear();

        let (fleet_status, states) = apply_fleet_select(
            &state,
            "s1",
            &FleetSelectCommand {
                entity_id: "rover-b".into(),
                timestamp: 1234,
            },
        )
        .unwrap();
        assert_eq!(fleet_status.selected_entity, "rover-b");
        assert_eq!(states.len(), 2);

        let old_state = states.iter().find(|s| s.entity_id == "rover-kiwi").unwrap();
        assert!(!old_state.camera_enabled);
        assert!(!old_state.stream_enabled);
        assert!(!old_state.audio_enabled);

        let new_state = states.iter().find(|s| s.entity_id == "rover-b").unwrap();
        assert!(new_state.camera_enabled);
        assert!(new_state.stream_enabled);
        assert!(new_state.audio_enabled);

        // If another browser still holds demand on the old entity, old entity stays active.
        register_test_client(&state, "s2");
        apply_camera_control(
            &state,
            "s2",
            &WebCameraCommand {
                command: "start".into(),
            },
        );
        // Move s2 back to rover-kiwi while s1 stays on rover-b.
        let (_, back_states) = apply_fleet_select(
            &state,
            "s2",
            &FleetSelectCommand {
                entity_id: "rover-kiwi".into(),
                timestamp: 1235,
            },
        )
        .unwrap();
        let rover_b_after = back_states
            .iter()
            .find(|s| s.entity_id == "rover-b")
            .unwrap();
        assert!(rover_b_after.camera_enabled);
        assert!(rover_b_after.stream_enabled);
        assert!(rover_b_after.audio_enabled);
        let rover_kiwi_after = back_states
            .iter()
            .find(|s| s.entity_id == "rover-kiwi")
            .unwrap();
        assert!(rover_kiwi_after.camera_enabled);
        assert!(!rover_kiwi_after.stream_enabled);
        assert!(!rover_kiwi_after.audio_enabled);
    }

    #[tokio::test]
    async fn multi_consumer_stop_preserves_media_state_until_last_consumer_stops() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        register_test_client(&state, "s1");
        register_test_client(&state, "s2");

        apply_stream_control(
            &state,
            "s1",
            &WebStreamControlCommand {
                command: "start".into(),
                video_enabled: Some(true),
                audio_enabled: Some(true),
                target_fps: None,
            },
        );
        apply_stream_control(
            &state,
            "s2",
            &WebStreamControlCommand {
                command: "start".into(),
                video_enabled: Some(true),
                audio_enabled: Some(true),
                target_fps: None,
            },
        );
        state.targeted_media_control_queue.lock().unwrap().clear();

        // Browser A stops while Browser B still holds demand: media_state stays true.
        let after_cam_stop = apply_camera_control(
            &state,
            "s1",
            &WebCameraCommand {
                command: "stop".into(),
            },
        );
        assert_eq!(after_cam_stop.len(), 1);
        assert!(after_cam_stop[0].camera_enabled);
        assert!(after_cam_stop[0].stream_enabled);
        assert!(after_cam_stop[0].audio_enabled);

        let after_audio_stop = apply_audio_control(
            &state,
            "s1",
            &WebAudioCommand {
                command: "stop".into(),
            },
        );
        assert_eq!(after_audio_stop.len(), 1);
        assert!(after_audio_stop[0].camera_enabled);
        assert!(after_audio_stop[0].stream_enabled);
        assert!(after_audio_stop[0].audio_enabled);
        assert!(state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .is_empty());

        // Recorder demand also keeps media_state active when the last browser stops.
        enqueue_recording_demand(&state, "rover-kiwi", "recording:rec-1", true).unwrap();
        let wake_controls: Vec<_> = state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .drain(..)
            .collect();
        assert_eq!(wake_controls.len(), 1);
        assert_eq!(wake_controls[0].light_sleep_recording_wake, Some(true));
        let after_s2_stop = apply_stream_control(
            &state,
            "s2",
            &WebStreamControlCommand {
                command: "stop".into(),
                video_enabled: None,
                audio_enabled: Some(false),
                target_fps: None,
            },
        );
        assert_eq!(after_s2_stop.len(), 1);
        assert!(after_s2_stop[0].camera_enabled);
        assert!(after_s2_stop[0].stream_enabled);
        assert!(after_s2_stop[0].audio_enabled);
        assert!(state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .is_empty());

        // Once the recorder also releases, all resources drop to false.
        release_recording_demand(&state, "rec-1");
        let final_state = current_entity_media_state(&state, "rover-kiwi");
        assert!(!final_state.camera_enabled);
        assert!(!final_state.stream_enabled);
        assert!(!final_state.audio_enabled);
    }

    #[tokio::test]
    async fn on_disconnect_of_last_consumer_resets_media_state_while_other_consumer_keeps_it() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        register_test_client(&state, "s1");
        register_test_client(&state, "s2");

        apply_stream_control(
            &state,
            "s1",
            &WebStreamControlCommand {
                command: "start".into(),
                video_enabled: Some(true),
                audio_enabled: Some(true),
                target_fps: None,
            },
        );
        apply_camera_control(
            &state,
            "s2",
            &WebCameraCommand {
                command: "start".into(),
            },
        );

        let after_s1_disconnect = remove_browser_media_demand(&state, "s1");
        assert_eq!(after_s1_disconnect.len(), 1);
        assert_eq!(after_s1_disconnect[0].entity_id, "rover-kiwi");
        assert!(after_s1_disconnect[0].camera_enabled);
        assert!(!after_s1_disconnect[0].stream_enabled);
        assert!(!after_s1_disconnect[0].audio_enabled);

        let after_s2_disconnect = remove_browser_media_demand(&state, "s2");
        assert_eq!(after_s2_disconnect.len(), 1);
        assert_eq!(after_s2_disconnect[0].entity_id, "rover-kiwi");
        assert!(!after_s2_disconnect[0].camera_enabled);
        assert!(!after_s2_disconnect[0].stream_enabled);
        assert!(!after_s2_disconnect[0].audio_enabled);
    }

    struct PollCounter<F> {
        inner: std::pin::Pin<Box<F>>,
        polls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl<F: std::future::Future> std::future::Future for PollCounter<F> {
        type Output = F::Output;

        fn poll(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Self::Output> {
            self.polls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.as_mut().poll(cx)
        }
    }

    #[tokio::test]
    async fn command_queue_notify_wakes_promptly_preserves_pre_await_permit_and_has_zero_idle_spin()
    {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // 1. Pre-await stored permit does not lose wakeup.
        let pre_queue = Arc::new(Mutex::new(Vec::<usize>::new()));
        let pre_notify = Arc::new(Notify::new());
        push_and_notify(&pre_queue, &pre_notify, 42);
        let pre_seen = Arc::new(Mutex::new(Vec::new()));
        let pre_done = Arc::new(Notify::new());
        let pre_handle = tokio::spawn({
            let queue = pre_queue.clone();
            let notify = pre_notify.clone();
            let seen = pre_seen.clone();
            let done = pre_done.clone();
            run_notify_batch_loop(queue, notify, move |item| {
                seen.lock().unwrap().push(item);
                done.notify_one();
            })
        });
        tokio::time::timeout(Duration::from_millis(50), pre_done.notified())
            .await
            .expect("pre-await stored permit should wake consumer immediately");
        assert_eq!(*pre_seen.lock().unwrap(), vec![42]);
        pre_handle.abort();

        // 2. Idle consumer performs 0 wakeups over 100ms, then wakes within <50ms on push+notify.
        let queue = Arc::new(Mutex::new(Vec::<usize>::new()));
        let notify = Arc::new(Notify::new());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let done = Arc::new(Notify::new());
        let polls = Arc::new(AtomicUsize::new(0));

        let handle = tokio::spawn(PollCounter {
            inner: Box::pin(run_notify_batch_loop(queue.clone(), notify.clone(), {
                let seen = seen.clone();
                let done = done.clone();
                move |item| {
                    let mut guard = seen.lock().unwrap();
                    guard.push(item);
                    if guard.len() == 1 || guard.len() == 41 {
                        done.notify_one();
                    }
                }
            })),
            polls: polls.clone(),
        });

        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            polls.load(Ordering::SeqCst),
            1,
            "idle Notify consumer must not spin over 100ms"
        );
        assert!(seen.lock().unwrap().is_empty());

        let started = Instant::now();
        push_and_notify(&queue, &notify, 7);
        tokio::time::timeout(Duration::from_millis(50), done.notified())
            .await
            .expect("push+notify should wake parked consumer within 50ms");
        assert!(started.elapsed() < Duration::from_millis(50));
        assert_eq!(*seen.lock().unwrap(), vec![7]);

        // 3. Burst > QUEUE_DRAIN_BATCH_LIMIT (32) drains in order without parking mid-burst.
        for i in 100..140 {
            push_and_notify(&queue, &notify, i);
        }
        tokio::time::timeout(Duration::from_millis(100), done.notified())
            .await
            .expect("burst >32 should drain completely");
        let expected: Vec<usize> = std::iter::once(7).chain(100..140).collect();
        assert_eq!(*seen.lock().unwrap(), expected);

        handle.abort();
    }

    #[tokio::test]
    async fn fleet_select_and_media_controls_notify_on_push_only() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi", "rover-b"]);
        register_test_client(&state, "s1");

        // Empty controls must not store a permit on targeted_media_control_notify.
        enqueue_media_controls(
            &state.targeted_media_control_queue,
            &state.targeted_media_control_notify,
            std::iter::empty(),
        );
        assert!(
            tokio::time::timeout(
                Duration::from_millis(20),
                state.targeted_media_control_notify.notified()
            )
            .await
            .is_err(),
            "empty controls must not trigger notify_one"
        );

        // apply_fleet_select must notify fleet_select_notify after releasing locks.
        let res = apply_fleet_select(
            &state,
            "s1",
            &FleetSelectCommand {
                entity_id: "rover-b".into(),
                timestamp: 1234,
            },
        );
        assert!(res.is_some());
        tokio::time::timeout(
            Duration::from_millis(50),
            state.fleet_select_notify.notified(),
        )
        .await
        .expect("apply_fleet_select should notify fleet_select_notify");
    }

    #[tokio::test]
    async fn stt_transport_loop_retries_failed_delivery_without_new_notify() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let bridge = Arc::new(SttBridge::new(SttBridgeConfig {
            queue_capacity: 16,
            stream_idle_ttl: Duration::from_secs(30),
            closing_ttl: Duration::from_secs(15),
        }));
        let attempts = Arc::new(AtomicUsize::new(0));
        let delivered = Arc::new(Notify::new());

        let handle = tokio::spawn(run_stt_transport_loop(bridge.clone(), {
            let attempts = attempts.clone();
            let delivered = delivered.clone();
            move |_msg| {
                let attempt = attempts.fetch_add(1, Ordering::SeqCst);
                if attempt == 0 {
                    Err("transient dora send error".into())
                } else {
                    delivered.notify_one();
                    Ok(())
                }
            }
        }));

        // Single request_status() produces one notification; first delivery fails and must retry
        // within ~100ms without any additional notify_one().
        bridge.request_status();
        tokio::time::timeout(Duration::from_millis(250), delivered.notified())
            .await
            .expect("failed STT delivery must retry within ~100ms without a new notify");
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        handle.abort();
    }

    #[derive(Clone)]
    struct TestFeedbackSpool {
        entries:
            Arc<Mutex<std::collections::VecDeque<recording_schedule_feedback_spool::SpoolEntry>>>,
        notify: Arc<Notify>,
        dirty: Arc<std::sync::atomic::AtomicBool>,
        next_calls: Arc<std::sync::atomic::AtomicUsize>,
        fail_next: Arc<std::sync::atomic::AtomicBool>,
    }

    impl TestFeedbackSpool {
        fn new(
            entries: Vec<recording_schedule_feedback_spool::SpoolEntry>,
            dirty: bool,
            fail_next: bool,
        ) -> Self {
            Self {
                entries: Arc::new(Mutex::new(entries.into())),
                notify: Arc::new(Notify::new()),
                dirty: Arc::new(std::sync::atomic::AtomicBool::new(dirty)),
                next_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                fail_next: Arc::new(std::sync::atomic::AtomicBool::new(fail_next)),
            }
        }
    }

    impl recording_processor_loops::ScheduleFeedbackSpool for TestFeedbackSpool {
        fn notifier(&self) -> Arc<Notify> {
            self.notify.clone()
        }

        fn take_dirty(&self) -> bool {
            self.dirty.swap(false, std::sync::atomic::Ordering::AcqRel)
        }

        fn mark_dirty(&self) {
            self.dirty.store(true, std::sync::atomic::Ordering::Release);
        }

        async fn next(
            &self,
        ) -> Result<Option<recording_schedule_feedback_spool::SpoolEntry>, String> {
            self.next_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_next.load(std::sync::atomic::Ordering::Acquire) {
                return Err("mongo unavailable".into());
            }
            Ok(self.entries.lock().unwrap().front().cloned())
        }

        async fn acknowledge(&self, id: &str) -> Result<(), String> {
            let mut entries = self.entries.lock().unwrap();
            if entries.front().is_some_and(|entry| entry.id == id) {
                entries.pop_front();
            }
            Ok(())
        }
    }

    #[tokio::test]
    async fn recording_state_notify_wakes_on_push_and_does_not_spin_when_idle() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        let delivered = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(Notify::new());
        let polls = Arc::new(AtomicUsize::new(0));

        let handle = tokio::spawn(PollCounter {
            inner: Box::pin(run_recording_processor_loop(state.clone(), {
                let delivered = delivered.clone();
                let done = done.clone();
                move |_msg| {
                    delivered.fetch_add(1, Ordering::SeqCst);
                    done.notify_one();
                }
            })),
            polls: polls.clone(),
        });

        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(polls.load(Ordering::SeqCst), 1);
        assert_eq!(delivered.load(Ordering::SeqCst), 0);

        state
            .recording
            .enqueue_command(RecordingSessionCommand {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                request_id: "cmd-1".into(),
                action: RecordingSessionAction::Stop {
                    recording_id: "rec-1".into(),
                },
            })
            .unwrap();
        tokio::time::timeout(Duration::from_millis(50), done.notified())
            .await
            .expect("enqueue_command should wake recording consumer");

        state
            .recording
            .enqueue_clip_query(RecordingClipQuery {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                request_id: "clip-1".into(),
                entity_id: Some("rover-kiwi".into()),
                relative_directory: None,
            })
            .unwrap();
        tokio::time::timeout(Duration::from_millis(50), done.notified())
            .await
            .expect("enqueue_clip_query should wake recording consumer");

        state
            .recording
            .enqueue_playback_query(RecordingPlaybackTicketRequest {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                request_id: "play-1".into(),
                recording_id: "rec-1".into(),
            })
            .unwrap();
        tokio::time::timeout(Duration::from_millis(50), done.notified())
            .await
            .expect("enqueue_playback_query should wake recording consumer");

        state
            .recording
            .enqueue_delete_query(RecordingDeleteRequest {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                request_id: "del-1".into(),
                recording_id: "rec-1".into(),
            })
            .unwrap();
        tokio::time::timeout(Duration::from_millis(50), done.notified())
            .await
            .expect("enqueue_delete_query should wake recording consumer");

        assert_eq!(delivered.load(Ordering::SeqCst), 4);
        handle.abort();
    }

    #[tokio::test]
    async fn recording_schedule_state_notify_wakes_on_command_and_query() {
        use robo_rover_lib::{
            AuthenticatedRecordingScheduleCommand, RecordingScheduleAction,
            RecordingScheduleCommand, RecordingScheduleQuery, RECORDING_SCHEDULE_PROTOCOL_VERSION,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        let schedule = RecordingScheduleState::from_env();
        let spool = TestFeedbackSpool::new(Vec::new(), false, false);
        let delivered = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(Notify::new());
        let polls = Arc::new(AtomicUsize::new(0));

        let handle = tokio::spawn(PollCounter {
            inner: Box::pin(run_schedule_processor_loop(
                schedule.clone(),
                spool,
                Duration::from_secs(1),
                {
                    let delivered = delivered.clone();
                    let done = done.clone();
                    move |_kind, _bytes| {
                        delivered.fetch_add(1, Ordering::SeqCst);
                        done.notify_one();
                        Ok(())
                    }
                },
            )),
            polls: polls.clone(),
        });

        tokio::time::sleep(Duration::from_millis(20)).await;
        let idle_baseline = polls.load(Ordering::SeqCst);
        assert!(
            idle_baseline <= 2,
            "initial poll + t=0 interval tick should settle in <= 2 polls, got {idle_baseline}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            polls.load(Ordering::SeqCst),
            idle_baseline,
            "idle schedule consumer must not spin over 100ms"
        );

        schedule
            .admit(
                "sched-cmd-1",
                "s1",
                recording_schedule_queues::ScheduleRequestKind::Command,
            )
            .unwrap();
        schedule
            .enqueue_command(AuthenticatedRecordingScheduleCommand {
                command: RecordingScheduleCommand {
                    protocol_version: RECORDING_SCHEDULE_PROTOCOL_VERSION,
                    request_id: "sched-cmd-1".into(),
                    action: RecordingScheduleAction::Delete {
                        schedule_id: "sched-1".into(),
                        expected_revision: 1,
                    },
                },
                audit_actor: "admin".into(),
            })
            .unwrap();
        tokio::time::timeout(Duration::from_millis(50), done.notified())
            .await
            .expect("schedule.enqueue_command should wake consumer");

        schedule
            .admit(
                "sched-qry-1",
                "s1",
                recording_schedule_queues::ScheduleRequestKind::Query,
            )
            .unwrap();
        schedule
            .enqueue_query(RecordingScheduleQuery {
                protocol_version: RECORDING_SCHEDULE_PROTOCOL_VERSION,
                request_id: "sched-qry-1".into(),
                entity_id: "rover-kiwi".into(),
            })
            .unwrap();
        tokio::time::timeout(Duration::from_millis(50), done.notified())
            .await
            .expect("schedule.enqueue_query should wake consumer");

        assert_eq!(delivered.load(Ordering::SeqCst), 2);
        handle.abort();
    }

    #[tokio::test]
    async fn stt_bridge_request_status_and_handle_control_notify_without_idle_spin() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let bridge = Arc::new(SttBridge::new(SttBridgeConfig {
            queue_capacity: 16,
            stream_idle_ttl: Duration::from_secs(30),
            closing_ttl: Duration::from_secs(15),
        }));
        let delivered = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(Notify::new());
        let polls = Arc::new(AtomicUsize::new(0));

        let handle = tokio::spawn(PollCounter {
            inner: Box::pin(run_stt_transport_loop(bridge.clone(), {
                let delivered = delivered.clone();
                let done = done.clone();
                move |_msg| {
                    delivered.fetch_add(1, Ordering::SeqCst);
                    done.notify_one();
                    Ok(())
                }
            })),
            polls: polls.clone(),
        });

        tokio::time::sleep(Duration::from_millis(20)).await;
        let idle_baseline = polls.load(Ordering::SeqCst);
        assert!(
            idle_baseline <= 2,
            "initial poll + t=0 interval tick should settle in <= 2 polls, got {idle_baseline}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            polls.load(Ordering::SeqCst),
            idle_baseline,
            "idle STT consumer must not spin over 100ms"
        );

        bridge.request_status();
        tokio::time::timeout(Duration::from_millis(50), done.notified())
            .await
            .expect("SttBridge::request_status should wake consumer");

        bridge
            .handle_control(
                "s1",
                VoiceCommandControl::Start {
                    stream_id: uuid::Uuid::new_v4(),
                    sample_rate: 48_000,
                    channels: 1,
                },
                Some("rover-kiwi"),
                true,
            )
            .unwrap();
        tokio::time::timeout(Duration::from_millis(50), done.notified())
            .await
            .expect("SttBridge::handle_control should wake consumer");

        assert_eq!(delivered.load(Ordering::SeqCst), 2);
        handle.abort();
    }

    #[tokio::test]
    async fn release_browser_media_demand_notifies_only_when_transitions_occur() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        register_test_client(&state, "s1");
        register_test_client(&state, "s2");
        register_test_client(&state, "s3");

        apply_stream_control(
            &state,
            "s1",
            &WebStreamControlCommand {
                command: "start".into(),
                video_enabled: Some(true),
                audio_enabled: Some(true),
                target_fps: None,
            },
        );
        apply_camera_control(
            &state,
            "s2",
            &WebCameraCommand {
                command: "start".into(),
            },
        );
        state.targeted_media_control_queue.lock().unwrap().clear();
        let _ = tokio::time::timeout(
            Duration::from_millis(10),
            state.targeted_media_control_notify.notified(),
        )
        .await;

        let states = release_browser_media_demand(
            &state.video_clients,
            &state.media_demand_registry,
            &state.targeted_media_control_queue,
            &state.targeted_media_control_notify,
            "s1",
        );
        assert_eq!(states.len(), 1);
        assert!(states[0].camera_enabled);
        assert!(!states[0].stream_enabled);
        assert!(!states[0].audio_enabled);
        tokio::time::timeout(
            Duration::from_millis(50),
            state.targeted_media_control_notify.notified(),
        )
        .await
        .expect("release_browser_media_demand should notify when transitions are produced");
        assert!(!state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .is_empty());

        state.targeted_media_control_queue.lock().unwrap().clear();
        let no_transition_states = release_browser_media_demand(
            &state.video_clients,
            &state.media_demand_registry,
            &state.targeted_media_control_queue,
            &state.targeted_media_control_notify,
            "s3",
        );
        assert!(no_transition_states.is_empty());
        assert!(
            tokio::time::timeout(
                Duration::from_millis(20),
                state.targeted_media_control_notify.notified()
            )
            .await
            .is_err(),
            "release_browser_media_demand must not notify when no transitions occur"
        );
    }

    #[tokio::test]
    async fn schedule_processor_does_not_drop_request_when_sending_feedback_and_alternates_fairly()
    {
        use robo_rover_lib::{
            AuthenticatedRecordingScheduleCommand, RecordingScheduleAction,
            RecordingScheduleCommand, RecordingScheduleQuery, RecordingScheduleReasonCode,
            RECORDING_SCHEDULE_PROTOCOL_VERSION,
        };

        let make_feedback = |id: &str| recording_schedule_feedback_spool::SpoolEntry {
            id: id.into(),
            feedback: RecordingCoordinatorFeedback {
                intent_id: id.into(),
                occurrence_id: "occ-1".into(),
                generation: 1,
                accepted: true,
                applied: true,
                retryable: false,
                group_id: Some("grp-1".into()),
                recording_id: None,
                recorder_state: Some(RecordingSessionState::Recording),
                manual_suppression: false,
                reason_code: Some(RecordingScheduleReasonCode::Unavailable),
                detail: None,
            },
        };

        let schedule = RecordingScheduleState::from_env();
        schedule
            .admit(
                "sched-cmd-1",
                "s1",
                recording_schedule_queues::ScheduleRequestKind::Command,
            )
            .unwrap();
        schedule
            .enqueue_command(AuthenticatedRecordingScheduleCommand {
                command: RecordingScheduleCommand {
                    protocol_version: RECORDING_SCHEDULE_PROTOCOL_VERSION,
                    request_id: "sched-cmd-1".into(),
                    action: RecordingScheduleAction::Delete {
                        schedule_id: "sched-1".into(),
                        expected_revision: 1,
                    },
                },
                audit_actor: "admin".into(),
            })
            .unwrap();
        schedule
            .admit(
                "sched-qry-1",
                "s1",
                recording_schedule_queues::ScheduleRequestKind::Query,
            )
            .unwrap();
        schedule
            .enqueue_query(RecordingScheduleQuery {
                protocol_version: RECORDING_SCHEDULE_PROTOCOL_VERSION,
                request_id: "sched-qry-1".into(),
                entity_id: "rover-kiwi".into(),
            })
            .unwrap();

        let spool = TestFeedbackSpool::new(
            vec![make_feedback("fb-1"), make_feedback("fb-2")],
            true,
            false,
        );
        let delivered = Arc::new(Mutex::new(Vec::<(ScheduleOutputKind, String)>::new()));
        let done = Arc::new(Notify::new());

        let handle = tokio::spawn(run_schedule_processor_loop(
            schedule.clone(),
            spool,
            Duration::from_secs(60),
            {
                let delivered = delivered.clone();
                let done = done.clone();
                move |kind, bytes| {
                    let id = match kind {
                        ScheduleOutputKind::Command => {
                            serde_json::from_slice::<AuthenticatedRecordingScheduleCommand>(&bytes)
                                .unwrap()
                                .command
                                .request_id
                        }
                        ScheduleOutputKind::Query => {
                            serde_json::from_slice::<RecordingScheduleQuery>(&bytes)
                                .unwrap()
                                .request_id
                        }
                        ScheduleOutputKind::Feedback => {
                            serde_json::from_slice::<RecordingCoordinatorFeedback>(&bytes)
                                .unwrap()
                                .intent_id
                        }
                    };
                    let mut guard = delivered.lock().unwrap();
                    guard.push((kind, id));
                    if guard.len() == 4 {
                        done.notify_one();
                    }
                    Ok(())
                }
            },
        ));

        tokio::time::timeout(Duration::from_millis(100), done.notified())
            .await
            .expect("all 2 feedback entries and 2 requests must be delivered without dropping");

        assert_eq!(
            *delivered.lock().unwrap(),
            vec![
                (ScheduleOutputKind::Feedback, "fb-1".to_string()),
                (ScheduleOutputKind::Command, "sched-cmd-1".to_string()),
                (ScheduleOutputKind::Feedback, "fb-2".to_string()),
                (ScheduleOutputKind::Query, "sched-qry-1".to_string()),
            ]
        );
        handle.abort();
    }

    #[tokio::test]
    async fn schedule_processor_retry_pause_ignores_notifies_and_services_expiry() {
        use std::sync::atomic::Ordering;

        let schedule = RecordingScheduleState::for_test_with_ttl(Duration::from_millis(25));
        schedule
            .admit(
                "expiring-req",
                "s1",
                recording_schedule_queues::ScheduleRequestKind::Query,
            )
            .unwrap();
        let spool = TestFeedbackSpool::new(Vec::new(), true, true);
        let schedule_notify = schedule.notifier();
        let spool_notify = spool.notifier();

        let handle = tokio::spawn(run_schedule_processor_loop(
            schedule.clone(),
            spool.clone(),
            Duration::from_millis(20),
            |_kind, _bytes| Ok(()),
        ));

        tokio::time::sleep(Duration::from_millis(10)).await;
        assert_eq!(spool.next_calls.load(Ordering::SeqCst), 1);

        // Fire both notifies during the 100ms retry pause; neither may cut the pause short.
        schedule_notify.notify_one();
        spool_notify.notify_one();
        tokio::time::sleep(Duration::from_millis(45)).await;
        assert_eq!(
            spool.next_calls.load(Ordering::SeqCst),
            1,
            "schedule/spool notifies must not cut the 100ms retry pause short"
        );
        assert!(
            schedule.take("expiring-req").is_none(),
            "expiry must still be serviced during the retry pause"
        );

        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(
            spool.next_calls.load(Ordering::SeqCst) >= 2,
            "retry pause should resume spool checks after 100ms"
        );
        handle.abort();
    }

    async fn spawn_mock_power_cmd_server(
        calls: Arc<Mutex<Vec<(Instant, PowerCommandRequest)>>>,
    ) -> (String, tokio::task::JoinHandle<()>) {
        use axum::routing::post;
        use robo_rover_lib::types::{PowerReason, PowerRole, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS};

        let app = axum::Router::new().route(
            "/v1/power/cmd",
            post(move |axum::Json(req): axum::Json<PowerCommandRequest>| {
                let calls = calls.clone();
                async move {
                    calls.lock().unwrap().push((Instant::now(), req.clone()));
                    let snap = PowerStateSnapshot {
                        protocol_version: POWER_PROTOCOL_VERSION,
                        entity_id: req.entity_id.clone(),
                        role: PowerRole::Orchestra,
                        mode: match req.action {
                            PowerAction::SetStandby { .. } => PowerMode::Standby,
                            PowerAction::SetLightSleep => PowerMode::LightSleep,
                            PowerAction::Wake => PowerMode::Active,
                            _ => PowerMode::Active,
                        },
                        reason: req.reason.unwrap_or(PowerReason::Manual),
                        cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
                        next_cycle_at_ms: None,
                        active_cycle_id: None,
                        last_error: None,
                        updated_at_ms: current_timestamp_ms(),
                        boot_id: None,
                    };
                    axum::Json(PowerCommandReply {
                        protocol_version: POWER_PROTOCOL_VERSION,
                        request_id: req.request_id,
                        accepted: true,
                        reason_code: None,
                        detail: None,
                        snapshot: Some(snap),
                    })
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{addr}"), handle)
    }

    #[tokio::test]
    async fn power_command_oq1_rejects_non_selected_rover_without_calling_power_service() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let (base_url, server_handle) = spawn_mock_power_cmd_server(calls.clone()).await;

        let mut state = test_shared_state("rover-kiwi", &["rover-kiwi", "rover-a"]);
        state.power_client = Arc::new(PowerClient::with_base_url(base_url));

        for action in [
            PowerAction::SetStandby {
                cycle_interval_s: None,
            },
            PowerAction::Wake,
            PowerAction::SetLightSleep,
        ] {
            let reply = execute_power_command(
                &state,
                PowerCommandRequest {
                    protocol_version: POWER_PROTOCOL_VERSION,
                    request_id: uuid::Uuid::new_v4().to_string(),
                    entity_id: "rover-a".into(),
                    reason: None,
                    action,
                },
            )
            .await;
            assert!(!reply.accepted);
            assert_eq!(reply.reason_code, Some(PowerReasonCode::NotSelectedRover));
            assert_eq!(
                reply.detail.as_deref(),
                Some("Only the currently selected rover is supported")
            );
        }
        assert!(calls.lock().unwrap().is_empty());

        // SetCycleInterval is permitted on non-selected rovers.
        let reply = execute_power_command(
            &state,
            PowerCommandRequest {
                protocol_version: POWER_PROTOCOL_VERSION,
                request_id: uuid::Uuid::new_v4().to_string(),
                entity_id: "rover-a".into(),
                reason: None,
                action: PowerAction::SetCycleInterval {
                    cycle_interval_s: 300,
                },
            },
        )
        .await;
        assert!(reply.accepted);
        assert_eq!(calls.lock().unwrap().len(), 1);

        server_handle.abort();
    }

    #[tokio::test]
    async fn set_standby_pre_stop_drains_recording_and_resends_stop_after_settle() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let (base_url, server_handle) = spawn_mock_power_cmd_server(calls.clone()).await;

        let mut state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        state.power_client = Arc::new(PowerClient::with_base_url(base_url));
        state.pre_stop_settle_ms = 80;

        // Seed an active recording that must drain before SetStandby proceeds (F1).
        state
            .recording
            .remember_active("rec-active-1", "rover-kiwi");

        // Record timestamps of rover/arm/tracking commands as they are consumed.
        let rover_events = Arc::new(Mutex::new(Vec::<(Instant, RoverCommandWithMetadata)>::new()));
        let arm_events = Arc::new(Mutex::new(Vec::<(Instant, ArmCommandWithMetadata)>::new()));
        let tracking_events = Arc::new(Mutex::new(Vec::<TrackingCommand>::new()));

        let rover_events_clone = rover_events.clone();
        let rover_task = tokio::spawn(run_notify_batch_loop(
            state.rover_command_queue.clone(),
            state.rover_command_notify.clone(),
            move |web_cmd| {
                if let Some(cmd) = convert_web_command_to_rover_command(&web_cmd) {
                    rover_events_clone.lock().unwrap().push((
                        Instant::now(),
                        RoverCommandWithMetadata {
                            command: cmd,
                            metadata: create_metadata(),
                            target_entity_id: None,
                        },
                    ));
                }
            },
        ));
        let arm_events_clone = arm_events.clone();
        let arm_task = tokio::spawn(run_notify_batch_loop(
            state.arm_command_queue.clone(),
            state.arm_command_notify.clone(),
            move |web_cmd| {
                if let Some(cmd) = convert_web_command_to_arm_command(&web_cmd) {
                    arm_events_clone.lock().unwrap().push((
                        Instant::now(),
                        ArmCommandWithMetadata {
                            command: Some(cmd),
                            metadata: create_metadata(),
                        },
                    ));
                }
            },
        ));
        let tracking_events_clone = tracking_events.clone();
        let tracking_task = tokio::spawn(run_notify_batch_loop(
            state.tracking_command_queue.clone(),
            state.tracking_command_notify.clone(),
            move |web_cmd| {
                if let Some(cmd) = convert_web_command_to_tracking_command(&web_cmd) {
                    tracking_events_clone.lock().unwrap().push(cmd);
                }
            },
        ));

        let standby_state = state.clone();
        let standby_handle = tokio::spawn(async move {
            execute_power_command(
                &standby_state,
                PowerCommandRequest {
                    protocol_version: POWER_PROTOCOL_VERSION,
                    request_id: uuid::Uuid::new_v4().to_string(),
                    entity_id: "rover-kiwi".into(),
                    reason: None,
                    action: PowerAction::SetStandby {
                        cycle_interval_s: None,
                    },
                },
            )
            .await
        });

        // Wait until Stop command for rec-active-1 is enqueued, verifying pre_stopping gate is active.
        let stop_cmd = tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if let Some(queued) = state.recording.next_command() {
                    return queued.command;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("F1 pre-stop must enqueue Stop for active recording");
        assert_eq!(
            stop_cmd.action,
            RecordingSessionAction::Stop {
                recording_id: "rec-active-1".into()
            }
        );
        assert_eq!(
            state.power_client.check_command_allowed("rover-kiwi"),
            Err(PowerReasonCode::BusyTransition)
        );
        // No POST /v1/power/cmd may occur while recording is still active and settle hasn't finished.
        assert!(calls.lock().unwrap().is_empty());

        // Complete the active recording so pre-stop advances to settle -> post-settle Stop -> POST /cmd.
        state.recording.forget_active("rec-active-1");
        state.recording.cache_status(RecordingSessionStatus {
            protocol_version: 1,
            request_id: stop_cmd.request_id,
            recording_id: "rec-active-1".into(),
            entity_id: "rover-kiwi".into(),
            state: RecordingSessionState::Completed,
            started_at_ms: Some(100),
            duration_ms: 500,
            bytes_written: 128,
            reason_code: None,
        });

        let reply = tokio::time::timeout(Duration::from_secs(2), standby_handle)
            .await
            .unwrap()
            .unwrap();
        assert!(reply.accepted);
        let cmd_received_at = {
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded.len(), 1);
            recorded[0].0
        };
        assert!(!state.power_client.is_pre_stopping("rover-kiwi"));

        // Verify F3: DisableDetection sent, and Rover/Arm Stop emitted both before AND after settle.
        assert_eq!(tracking_events.lock().unwrap().len(), 1);
        assert!(matches!(
            tracking_events.lock().unwrap()[0],
            TrackingCommand::DisableDetection { .. }
        ));

        let rovers = rover_events.lock().unwrap();
        assert_eq!(rovers.len(), 2);
        assert!(matches!(rovers[0].1.command, RoverCommand::Stop { .. }));
        assert!(matches!(rovers[1].1.command, RoverCommand::Stop { .. }));
        assert_eq!(rovers[0].1.metadata.priority, CommandPriority::Normal);
        assert_eq!(rovers[1].1.metadata.priority, CommandPriority::Normal);
        assert!(
            rovers[1].0.duration_since(rovers[0].0) >= Duration::from_millis(75),
            "post-settle Stop must be emitted after settle delay"
        );
        assert!(
            cmd_received_at.duration_since(rovers[1].0) >= Duration::from_millis(90),
            "POST /v1/power/cmd must wait ~100ms post-resend flush delay (actual: {:?})",
            cmd_received_at.duration_since(rovers[1].0)
        );

        let arms = arm_events.lock().unwrap();
        assert_eq!(arms.len(), 2);
        assert!(matches!(arms[0].1.command, Some(ArmCommand::Stop)));
        assert!(matches!(arms[1].1.command, Some(ArmCommand::Stop)));
        assert_eq!(arms[0].1.metadata.priority, CommandPriority::Normal);
        assert_eq!(arms[1].1.metadata.priority, CommandPriority::Normal);

        rover_task.abort();
        arm_task.abort();
        tracking_task.abort();
        server_handle.abort();
    }

    #[tokio::test]
    async fn power_gating_maps_standby_light_sleep_and_pre_stopping_for_all_rover_bounds() {
        use robo_rover_lib::types::{PowerReason, PowerRole, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS};

        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        let snap = |mode: PowerMode| PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".into(),
            role: PowerRole::Orchestra,
            mode,
            reason: PowerReason::Manual,
            cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: None,
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: 1_720_000_000_000,
            boot_id: None,
        };

        state.power_client.apply_snapshot(snap(PowerMode::Standby));
        assert_eq!(
            state.power_client.check_command_allowed("rover-kiwi"),
            Err(PowerReasonCode::RoverInStandby)
        );
        state
            .power_client
            .apply_snapshot(snap(PowerMode::LightSleep));
        assert_eq!(
            state.power_client.check_command_allowed("rover-kiwi"),
            Err(PowerReasonCode::RoverInLightSleep)
        );
        state.power_client.apply_snapshot(snap(PowerMode::Active));
        assert!(state
            .power_client
            .check_command_allowed("rover-kiwi")
            .is_ok());

        // voice_command_audio uses stt_bridge only when power_client allows; verify gate blocks when Standby.
        state.power_client.apply_snapshot(snap(PowerMode::Standby));
        assert_eq!(
            state.power_client.check_command_allowed("rover-kiwi"),
            Err(PowerReasonCode::RoverInStandby)
        );
    }

    #[tokio::test]
    async fn wake_resync_clears_video_sequences_arms_voice_replay_and_replays_media_demand() {
        use robo_rover_lib::types::{PowerReason, PowerRole, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS};

        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);

        // Seed video sequence tracker, active media demand, and non-zero TTS revision.
        state
            .video_sequences
            .lock()
            .unwrap()
            .entry("rover-kiwi".into())
            .or_default()
            .observe(42)
            .unwrap();
        {
            let mut registry = state.media_demand_registry.lock().unwrap();
            registry.acquire("rover-kiwi", "browser:1:stream", MediaResource::Camera);
            registry.acquire("rover-kiwi", "browser:1:stream", MediaResource::Jpeg);
        }
        {
            let mut runtime = state.voice_runtime.lock().unwrap();
            let cfg = TtsRuntimeConfig {
                language: TtsLanguage::Vi,
                ..TtsRuntimeConfig::default()
            };
            let _ = runtime.handle_config_update(
                TtsConfigUpdate {
                    base_revision: 0,
                    config: cfg,
                },
                10,
            );
            assert!(runtime.record_voice_status(VoiceStatus {
                entity_id: "rover-kiwi".into(),
                state: VoiceState::Ready,
                applied_revision: 1,
                applied_config: TtsRuntimeConfig {
                    language: TtsLanguage::Vi,
                    ..TtsRuntimeConfig::default()
                },
                active_command_id: None,
                timestamp: 20,
                reason_code: None,
                detail: None,
            }));
        }

        let snap = PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".into(),
            role: PowerRole::Orchestra,
            mode: PowerMode::Active,
            reason: PowerReason::Manual,
            cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: None,
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: 1_720_000_000_000,
            boot_id: None,
        };
        handle_power_transition(
            &state,
            PowerStateTransition {
                previous_mode: Some(PowerMode::Waking),
                snapshot: snap,
            },
        );

        // 1. video_sequences cleared (SE10).
        assert!(!state
            .video_sequences
            .lock()
            .unwrap()
            .contains_key("rover-kiwi"));

        // 2. VoiceRuntimeState reset for wake (F8).
        let replay = state
            .voice_runtime
            .lock()
            .unwrap()
            .pending_replay_command("rover-kiwi", 0)
            .expect("pending replay armed on wake");
        assert_eq!(replay.revision, 1);

        // 3. MediaDemandRegistry replayed onto targeted_media_control_queue (SE8).
        let controls = state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .drain(..)
            .collect::<Vec<_>>();
        assert_eq!(controls.len(), 1);
        assert_eq!(controls[0].entity_id, "rover-kiwi");
        assert_eq!(controls[0].camera_enabled, Some(true));
        assert_eq!(controls[0].jpeg_enabled, Some(true));
        assert_eq!(controls[0].microphone_enabled, None);
    }

    #[tokio::test]
    async fn voice_status_tts_replay_honors_unavailable_and_per_revision_cooldown() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        {
            let mut runtime = state.voice_runtime.lock().unwrap();
            let cfg = TtsRuntimeConfig {
                language: TtsLanguage::Vi,
                ..TtsRuntimeConfig::default()
            };
            let _ = runtime.handle_config_update(
                TtsConfigUpdate {
                    base_revision: 0,
                    config: cfg,
                },
                10,
            );
            runtime.reset_rover_for_wake("rover-kiwi");
        }

        let mut unavail = VoiceStatus {
            entity_id: "rover-kiwi".into(),
            state: VoiceState::Unavailable,
            applied_revision: 0,
            applied_config: TtsRuntimeConfig::default(),
            active_command_id: None,
            timestamp: 30,
            reason_code: Some(VoiceReasonCode::VoiceNotReady),
            detail: None,
        };
        let t0 = Instant::now();
        assert_eq!(plan_voice_status_tts_replay(&state, &unavail, t0), None);

        unavail.state = VoiceState::Ready;
        let cmd = plan_voice_status_tts_replay(&state, &unavail, t0)
            .expect("Ready status at rev 0 should trigger replay for rev 1");
        assert_eq!(cmd.revision, 1);

        // Immediate follow-up voice_status within cooldown is suppressed.
        assert_eq!(
            plan_voice_status_tts_replay(&state, &unavail, t0 + Duration::from_millis(500)),
            None
        );

        // Once applied_revision reaches 1, replay stops permanently.
        unavail.applied_revision = 1;
        state
            .voice_runtime
            .lock()
            .unwrap()
            .record_voice_status(unavail.clone());
        assert_eq!(
            plan_voice_status_tts_replay(&state, &unavail, t0 + Duration::from_secs(5)),
            None
        );
    }

    #[tokio::test]
    async fn standby_scheduler_intent_produces_non_retryable_feedback_while_light_sleep_allows() {
        use robo_rover_lib::types::{
            PowerReason, PowerRole, RecordingScheduleReasonCode,
            DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
        };

        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        let snap = |mode: PowerMode| PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".into(),
            role: PowerRole::Orchestra,
            mode,
            reason: PowerReason::Manual,
            cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: None,
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: 1_720_000_000_000,
            boot_id: None,
        };

        state.power_client.apply_snapshot(snap(PowerMode::Standby));
        let standby_intent = ScheduledRecordingIntent {
            intent_id: uuid::Uuid::new_v4().to_string(),
            occurrence_id: uuid::Uuid::new_v4().to_string(),
            group_id: "sched-group-1".into(),
            generation: 1,
            entity_id: "rover-kiwi".into(),
            start_request_id: uuid::Uuid::new_v4().to_string(),
            planned_start_ms: 100,
            planned_end_ms: 200,
            relative_directory: "scheduled/a".into(),
            action: ScheduledRecordingIntentAction::Acquire,
        };
        let effects = {
            let standby_rejected = standby_intent.action == ScheduledRecordingIntentAction::Acquire
                && state
                    .power_client
                    .is_standby_for_schedule(&standby_intent.entity_id);
            let mut coordinator = state.scheduled_coordinator.lock().unwrap();
            assert!(standby_rejected);
            coordinator.reject_for_standby(&standby_intent)
        };
        assert_eq!(effects.len(), 1);
        match &effects[0] {
            CoordinatorEffect::Feedback(fb) => {
                assert!(!fb.accepted);
                assert!(!fb.applied);
                assert!(!fb.retryable);
                assert_eq!(
                    fb.reason_code,
                    Some(RecordingScheduleReasonCode::Unavailable)
                );
                assert_eq!(fb.detail.as_deref(), Some("rover_in_standby"));
            }
            other => panic!("expected non-retryable feedback, got {other:?}"),
        }

        // Light Sleep does NOT reject scheduled_recording_intent.
        state
            .power_client
            .apply_snapshot(snap(PowerMode::LightSleep));
        assert!(!state.power_client.is_standby_for_schedule("rover-kiwi"));
    }

    #[tokio::test]
    async fn power_command_validation_returns_distinct_invalid_interval_and_invalid_entity() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);

        // Out-of-range intervals on SetCycleInterval and SetStandby -> InvalidInterval.
        for bad_interval in [0u64, 299, 86_401] {
            for action in [
                PowerAction::SetCycleInterval {
                    cycle_interval_s: bad_interval,
                },
                PowerAction::SetStandby {
                    cycle_interval_s: Some(bad_interval),
                },
            ] {
                let reply = execute_power_command(
                    &state,
                    PowerCommandRequest {
                        protocol_version: POWER_PROTOCOL_VERSION,
                        request_id: uuid::Uuid::new_v4().to_string(),
                        entity_id: "rover-kiwi".into(),
                        reason: None,
                        action,
                    },
                )
                .await;
                assert!(!reply.accepted);
                assert_eq!(reply.reason_code, Some(PowerReasonCode::InvalidInterval));
            }
        }

        // Malformed entity_id syntax and unknown roster entity_id -> InvalidEntity.
        for bad_entity in [
            "",
            "   ",
            "-leading-dash",
            "rover/kiwi",
            "..",
            "rover-unknown",
        ] {
            let reply = execute_power_command(
                &state,
                PowerCommandRequest {
                    protocol_version: POWER_PROTOCOL_VERSION,
                    request_id: uuid::Uuid::new_v4().to_string(),
                    entity_id: bad_entity.into(),
                    reason: None,
                    action: PowerAction::Wake,
                },
            )
            .await;
            assert!(!reply.accepted);
            assert_eq!(
                reply.reason_code,
                Some(PowerReasonCode::InvalidEntity),
                "entity_id `{bad_entity}` must yield InvalidEntity"
            );
        }

        // Non-UUID request_id -> InvalidRequest.
        let bad_req_reply = execute_power_command(
            &state,
            PowerCommandRequest {
                protocol_version: POWER_PROTOCOL_VERSION,
                request_id: "not-a-uuid".into(),
                entity_id: "rover-kiwi".into(),
                reason: None,
                action: PowerAction::Wake,
            },
        )
        .await;
        assert!(!bad_req_reply.accepted);
        assert_eq!(
            bad_req_reply.reason_code,
            Some(PowerReasonCode::InvalidRequest)
        );
    }

    #[tokio::test]
    async fn voice_command_audio_ingress_bypasses_stt_bridge_and_emits_command_rejected_when_blocked(
    ) {
        use robo_rover_lib::types::{PowerReason, PowerRole, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS};

        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        let stream_id = uuid::Uuid::new_v4();
        state
            .stt_bridge
            .handle_control(
                "sock-1",
                VoiceCommandControl::Start {
                    stream_id,
                    sample_rate: 48_000,
                    channels: 1,
                },
                Some("rover-kiwi"),
                true,
            )
            .unwrap();
        assert!(matches!(
            state.stt_bridge.pop_message(),
            Some(SttDoraMessage::Control(_))
        ));
        state.stt_bridge.complete_delivery();

        let frame_json = |frame_id: u64| {
            serde_json::json!({
                "stream_id": stream_id,
                "frame_id": frame_id,
                "sample_rate": 48_000,
                "channels": 1,
                "sample_count": 2,
                "audio_data": [0.0, 0.1],
            })
        };
        let snap = |mode: PowerMode| PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".into(),
            role: PowerRole::Orchestra,
            mode,
            reason: PowerReason::Manual,
            cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: None,
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: 1_720_000_000_000,
            boot_id: None,
        };

        // 1. Standby -> bypassed & command_rejected(RoverInStandby).
        state.power_client.apply_snapshot(snap(PowerMode::Standby));
        let mut rejected = None;
        assert!(!handle_voice_command_audio_ingress(
            &state,
            "sock-1",
            frame_json(0),
            |payload| rejected = Some(payload),
        ));
        assert!(state.stt_bridge.pop_message().is_none());
        let rejected_payload = rejected.expect("Standby must emit command_rejected");
        assert_eq!(rejected_payload.command, "voice_command_audio");
        assert_eq!(rejected_payload.entity_id, "rover-kiwi");
        assert_eq!(
            rejected_payload.reason_code,
            PowerReasonCode::RoverInStandby
        );

        // 2. LightSleep -> bypassed & command_rejected(RoverInLightSleep).
        state
            .power_client
            .apply_snapshot(snap(PowerMode::LightSleep));
        let mut rejected = None;
        assert!(!handle_voice_command_audio_ingress(
            &state,
            "sock-1",
            frame_json(0),
            |payload| rejected = Some(payload),
        ));
        assert!(state.stt_bridge.pop_message().is_none());
        assert_eq!(
            rejected
                .expect("LightSleep must emit command_rejected")
                .reason_code,
            PowerReasonCode::RoverInLightSleep
        );

        // 3. pre_stopping -> bypassed & command_rejected(BusyTransition).
        state.power_client.apply_snapshot(snap(PowerMode::Active));
        let guard = PreStoppingGuard::try_acquire(state.power_client.clone(), "rover-kiwi")
            .expect("pre_stopping guard acquires");
        let mut rejected = None;
        assert!(!handle_voice_command_audio_ingress(
            &state,
            "sock-1",
            frame_json(0),
            |payload| rejected = Some(payload),
        ));
        assert!(state.stt_bridge.pop_message().is_none());
        assert_eq!(
            rejected
                .expect("pre_stopping must emit command_rejected")
                .reason_code,
            PowerReasonCode::BusyTransition
        );
        drop(guard);

        // 4. Active (and not pre_stopping) -> delivered to stt_bridge without command_rejected.
        let mut rejected = None;
        assert!(handle_voice_command_audio_ingress(
            &state,
            "sock-1",
            frame_json(0),
            |payload| rejected = Some(payload),
        ));
        assert!(rejected.is_none());
        assert!(matches!(
            state.stt_bridge.pop_message(),
            Some(SttDoraMessage::Audio { .. })
        ));
    }

    #[tokio::test]
    async fn wake_http_reply_before_sse_triggers_handle_power_transition_once() {
        use axum::body::Body;
        use axum::http::header;
        use axum::response::IntoResponse;
        use axum::routing::{get, post};
        use robo_rover_lib::types::{PowerReason, PowerRole, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::AsyncWriteExt;
        use tokio::sync::broadcast;
        use tokio_util::io::ReaderStream;

        let (sse_tx, _) = broadcast::channel::<PowerStateSnapshot>(16);
        let boot_id = uuid::Uuid::new_v4().to_string();
        let standby = PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".into(),
            role: PowerRole::Orchestra,
            mode: PowerMode::Standby,
            reason: PowerReason::Manual,
            cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: None,
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: 1_000,
            boot_id: Some(boot_id),
        };
        let shared_snap = Arc::new(Mutex::new(standby.clone()));

        let app = axum::Router::new()
            .route(
                "/v1/power/cmd",
                post({
                    let shared_snap = shared_snap.clone();
                    let sse_tx = sse_tx.clone();
                    move |axum::Json(req): axum::Json<PowerCommandRequest>| {
                        let shared_snap = shared_snap.clone();
                        let sse_tx = sse_tx.clone();
                        async move {
                            let active = {
                                let mut guard = shared_snap.lock().unwrap();
                                guard.mode = PowerMode::Active;
                                guard.updated_at_ms = 2_000;
                                guard.clone()
                            };
                            tokio::spawn(async move {
                                tokio::time::sleep(Duration::from_millis(50)).await;
                                let _ = sse_tx.send(active);
                            });
                            let snap = shared_snap.lock().unwrap().clone();
                            axum::Json(PowerCommandReply {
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
                                .into_response()
                        }
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_handle = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        state.power_client = Arc::new(PowerClient::with_base_url(format!("http://{addr}")));

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let sse_seen = Arc::new(AtomicUsize::new(0));
        let sse_seen_clone = sse_seen.clone();
        let sse_handle = state.power_client.clone().spawn_power_event_listener(
            tx,
            Arc::new(move |_| {
                sse_seen_clone.fetch_add(1, Ordering::SeqCst);
            }),
        );

        assert!(state.power_client.apply_snapshot(standby));
        let initial_transition = rx.recv().await.unwrap();
        handle_power_transition(&state, initial_transition);

        // Seed video sequence, media demand, and TTS config after Standby is cached.
        state
            .video_sequences
            .lock()
            .unwrap()
            .entry("rover-kiwi".into())
            .or_default()
            .observe(7)
            .unwrap();
        state.media_demand_registry.lock().unwrap().acquire(
            "rover-kiwi",
            "browser:1:stream",
            MediaResource::Camera,
        );
        {
            let mut runtime = state.voice_runtime.lock().unwrap();
            let _ = runtime.handle_config_update(
                TtsConfigUpdate {
                    base_revision: 0,
                    config: TtsRuntimeConfig {
                        language: TtsLanguage::Vi,
                        ..TtsRuntimeConfig::default()
                    },
                },
                10,
            );
        }

        tokio::time::sleep(Duration::from_millis(30)).await;

        let reply = execute_power_command(
            &state,
            PowerCommandRequest {
                protocol_version: POWER_PROTOCOL_VERSION,
                request_id: uuid::Uuid::new_v4().to_string(),
                entity_id: "rover-kiwi".into(),
                reason: Some(PowerReason::Manual),
                action: PowerAction::Wake,
            },
        )
        .await;
        assert!(reply.accepted);

        // Wake transition emitted immediately from HTTP reply before SSE arrives.
        let wake_transition = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(wake_transition.previous_mode, Some(PowerMode::Standby));
        assert_eq!(wake_transition.snapshot.mode, PowerMode::Active);
        handle_power_transition(&state, wake_transition);

        // Verify wake resync ran once.
        assert!(!state
            .video_sequences
            .lock()
            .unwrap()
            .contains_key("rover-kiwi"));
        assert!(state
            .voice_runtime
            .lock()
            .unwrap()
            .pending_replay_command("rover-kiwi", 0)
            .is_some());
        let first_controls: Vec<_> = state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .drain(..)
            .collect();
        assert_eq!(first_controls.len(), 1);

        // Wait for delayed SSE Active snapshot to arrive.
        tokio::time::timeout(Duration::from_secs(2), async {
            while sse_seen.load(Ordering::SeqCst) < 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("delayed SSE Active snapshot must arrive");

        // No duplicate transition -> handle_power_transition does NOT re-trigger wake resync.
        assert!(rx.try_recv().is_err());
        assert!(state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .is_empty());

        sse_handle.abort();
        server_handle.abort();
    }

    #[test]
    fn accepted_reply_snapshot_filters_out_rejected_replies() {
        let snapshot = PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".into(),
            role: robo_rover_lib::types::PowerRole::Orchestra,
            mode: PowerMode::Standby,
            reason: robo_rover_lib::types::PowerReason::Manual,
            cycle_interval_s: robo_rover_lib::types::DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: None,
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: 1_720_000_000_000,
            boot_id: None,
        };

        let rejected = PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: uuid::Uuid::new_v4().to_string(),
            accepted: false,
            reason_code: Some(PowerReasonCode::BusyTransition),
            detail: Some("busy".into()),
            snapshot: Some(snapshot.clone()),
        };
        assert!(accepted_reply_snapshot(&rejected).is_none());

        let accepted = PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: uuid::Uuid::new_v4().to_string(),
            accepted: true,
            reason_code: None,
            detail: None,
            snapshot: Some(snapshot.clone()),
        };
        assert_eq!(accepted_reply_snapshot(&accepted), Some(&snapshot));

        let accepted_no_snap = PowerCommandReply {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: uuid::Uuid::new_v4().to_string(),
            accepted: true,
            reason_code: None,
            detail: None,
            snapshot: None,
        };
        assert!(accepted_reply_snapshot(&accepted_no_snap).is_none());
    }

    #[tokio::test]
    async fn wake_media_resync_replays_until_video_resumes() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        state.power_client.apply_snapshot(PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".into(),
            role: robo_rover_lib::types::PowerRole::Orchestra,
            mode: PowerMode::Active,
            reason: robo_rover_lib::types::PowerReason::Manual,
            cycle_interval_s: robo_rover_lib::types::DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: None,
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: 1_720_000_000_000,
            boot_id: None,
        });
        {
            let mut reg = state.media_demand_registry.lock().unwrap();
            reg.acquire("rover-kiwi", "browser:s1:stream", MediaResource::Camera);
            reg.acquire("rover-kiwi", "browser:s1:stream", MediaResource::Jpeg);
        }

        const FAST_DELAYS: &[u64] = &[20, 40, 40];
        spawn_wake_media_resync_with_delays(state.clone(), "rover-kiwi".into(), FAST_DELAYS);

        // Wait for the first replay.
        tokio::time::sleep(Duration::from_millis(35)).await;
        let first_len = {
            let mut q = state.targeted_media_control_queue.lock().unwrap();
            let n = q.len();
            q.clear();
            n
        };
        assert_eq!(first_len, 1);

        // Simulate first post-wake video frame arriving -> subsequent replays must stop.
        state
            .video_sequences
            .lock()
            .unwrap()
            .entry("rover-kiwi".into())
            .or_default()
            .observe(1)
            .unwrap();

        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn scheduled_recording_during_light_sleep_emits_wake_and_release_while_preserving_browser_demand(
    ) {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        register_test_client(&state, "s1");
        apply_stream_control(
            &state,
            "s1",
            &WebStreamControlCommand {
                command: "start".into(),
                video_enabled: Some(true),
                audio_enabled: Some(false),
                target_fps: None,
            },
        );
        state.targeted_media_control_queue.lock().unwrap().clear();

        // Enter LightSleep before scheduled recording fires.
        let light_snap = PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".into(),
            role: robo_rover_lib::types::PowerRole::Orchestra,
            mode: PowerMode::LightSleep,
            reason: robo_rover_lib::types::PowerReason::Manual,
            cycle_interval_s: robo_rover_lib::types::DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: None,
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: 1_720_000_001_000,
            boot_id: None,
        };
        state.power_client.apply_snapshot(light_snap.clone());
        handle_power_transition(
            &state,
            PowerStateTransition {
                previous_mode: Some(PowerMode::Active),
                snapshot: light_snap,
            },
        );
        assert!(state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .is_empty());

        // Complete the reconciliation snapshot barrier as media_recorder does on startup.
        state
            .scheduled_coordinator
            .lock()
            .unwrap()
            .reconcile_snapshot(&RecordingReconciliationSnapshot {
                request_id: uuid::Uuid::new_v4().to_string(),
                sessions: Vec::new(),
            });

        // Scheduled Acquire during LightSleep must NOT be rejected and must emit wake=true.
        let now_ms = unix_now_ms();
        let acquire_intent = ScheduledRecordingIntent {
            intent_id: uuid::Uuid::new_v4().to_string(),
            occurrence_id: uuid::Uuid::new_v4().to_string(),
            group_id: "group-ls".into(),
            generation: 1,
            entity_id: "rover-kiwi".into(),
            start_request_id: uuid::Uuid::new_v4().to_string(),
            planned_start_ms: now_ms,
            planned_end_ms: now_ms + 60_000,
            relative_directory: "scheduled".into(),
            action: ScheduledRecordingIntentAction::Acquire,
        };
        handle_scheduled_recording_intent(&state, acquire_intent);

        let acquire_controls: Vec<_> = state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .drain(..)
            .collect();
        assert_eq!(
            acquire_controls,
            vec![TargetedMediaControl {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                entity_id: "rover-kiwi".into(),
                camera_enabled: Some(true),
                jpeg_enabled: Some(true),
                microphone_enabled: Some(true),
                light_sleep_recording_wake: Some(true),
            }]
        );

        // Releasing scheduled consumer clears wake=false while keeping browser camera/jpeg demand.
        enqueue_recording_demand(&state, "", "scheduled:group-ls:1", false).unwrap();
        let release_controls: Vec<_> = state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .drain(..)
            .collect();
        assert_eq!(
            release_controls,
            vec![TargetedMediaControl {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                entity_id: "rover-kiwi".into(),
                camera_enabled: Some(true),
                jpeg_enabled: Some(true),
                microphone_enabled: Some(false),
                light_sleep_recording_wake: Some(false),
            }]
        );
    }

    #[tokio::test]
    async fn entering_light_sleep_during_active_scheduled_recording_replays_recording_wake() {
        let state = test_shared_state("rover-kiwi", &["rover-kiwi"]);
        enqueue_recording_demand(&state, "rover-kiwi", "scheduled:group-mid:1", true).unwrap();
        state.targeted_media_control_queue.lock().unwrap().clear();

        let light_snap = PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: "rover-kiwi".into(),
            role: robo_rover_lib::types::PowerRole::Orchestra,
            mode: PowerMode::LightSleep,
            reason: robo_rover_lib::types::PowerReason::Manual,
            cycle_interval_s: robo_rover_lib::types::DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: None,
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: 1_720_000_002_000,
            boot_id: None,
        };
        handle_power_transition(
            &state,
            PowerStateTransition {
                previous_mode: Some(PowerMode::Active),
                snapshot: light_snap,
            },
        );

        let replayed: Vec<_> = state
            .targeted_media_control_queue
            .lock()
            .unwrap()
            .drain(..)
            .collect();
        assert_eq!(
            replayed,
            vec![TargetedMediaControl {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                entity_id: "rover-kiwi".into(),
                camera_enabled: Some(true),
                jpeg_enabled: Some(true),
                microphone_enabled: Some(true),
                light_sleep_recording_wake: Some(true),
            }]
        );
    }

    #[test]
    fn media_stop_commands_bypass_power_sleep_gate_while_starts_remain_blocked() {
        assert!(!audio_control_requires_active_power(&WebAudioCommand {
            command: "stop".into(),
        }));
        assert!(audio_control_requires_active_power(&WebAudioCommand {
            command: "start".into(),
        }));
        assert!(audio_control_requires_active_power(&WebAudioCommand {
            command: "unknown".into(),
        }));

        assert!(!camera_control_requires_active_power(&WebCameraCommand {
            command: "stop".into(),
        }));
        assert!(camera_control_requires_active_power(&WebCameraCommand {
            command: "start".into(),
        }));

        assert!(!stream_control_requires_active_power(
            &WebStreamControlCommand {
                command: "stop".into(),
                video_enabled: Some(false),
                audio_enabled: Some(false),
                target_fps: None,
            }
        ));
        assert!(stream_control_requires_active_power(
            &WebStreamControlCommand {
                command: "stop".into(),
                video_enabled: Some(false),
                audio_enabled: Some(true),
                target_fps: None,
            }
        ));
        assert!(stream_control_requires_active_power(
            &WebStreamControlCommand {
                command: "start".into(),
                video_enabled: Some(true),
                audio_enabled: None,
                target_fps: None,
            }
        ));
    }
}
