use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use robo_rover_lib::types::{
    CycleClipDoneRequest, PowerMode, PowerStateSnapshot, RecordingReasonCode,
    RecordingSessionAction, RecordingSessionCommand, RecordingSessionCommandResult,
    RecordingSessionState, RecordingSessionStatus, TargetedMediaControl,
    DEFAULT_CYCLE_CLIP_SECONDS, MAX_CYCLE_CLIP_SECONDS, MIN_CYCLE_CLIP_SECONDS,
    POWER_PROTOCOL_VERSION, RECORDING_PROTOCOL_VERSION,
};
use tokio::sync::Notify;
use tokio::task::AbortHandle;
use tracing::{info, warn};
use uuid::Uuid;

use crate::media_demand_registry::{MediaDemandRegistry, MediaResource};
use crate::power_client::PowerClient;
use crate::recording_socket::RecordingState;

pub const DEFAULT_FIRST_FRAME_WAIT_TIMEOUT: Duration = Duration::from_secs(20);
pub const DEFAULT_MEDIA_REPLAY_INTERVAL: Duration = Duration::from_secs(1);
pub const CYCLE_CLIP_RELATIVE_DIR: &str = "standby-cycles";

#[derive(Debug)]
enum CyclePhase {
    WaitingFirstFrame {
        replay_abort: Option<AbortHandle>,
    },
    Starting {
        known_recording_id: Option<String>,
    },
    Recording {
        recording_id: String,
        stop_timer_abort: AbortHandle,
    },
    Stopping {
        recording_id: String,
    },
}

#[derive(Debug)]
struct ActiveCycle {
    cycle_id: String,
    consumer_id: String,
    phase: CyclePhase,
    request_id: Option<String>,
    stop_request_id: Option<String>,
    clip_duration: Duration,
    #[allow(dead_code)]
    started_at: Instant,
    woken_mid_clip: bool,
}

#[derive(Clone)]
pub struct CycleClipManager {
    power_client: Arc<PowerClient>,
    recording: RecordingState,
    media_demand_registry: Arc<Mutex<MediaDemandRegistry>>,
    targeted_media_control_queue: Arc<Mutex<Vec<TargetedMediaControl>>>,
    targeted_media_control_notify: Arc<Notify>,
    clip_duration: Duration,
    first_frame_timeout: Duration,
    media_replay_interval: Duration,
    cycles: Arc<Mutex<HashMap<String, ActiveCycle>>>,
}

impl CycleClipManager {
    pub fn from_env(
        power_client: Arc<PowerClient>,
        recording: RecordingState,
        media_demand_registry: Arc<Mutex<MediaDemandRegistry>>,
        targeted_media_control_queue: Arc<Mutex<Vec<TargetedMediaControl>>>,
        targeted_media_control_notify: Arc<Notify>,
    ) -> Self {
        let clip_seconds = std::env::var("POWER_CYCLE_CLIP_SECONDS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_CYCLE_CLIP_SECONDS)
            .clamp(MIN_CYCLE_CLIP_SECONDS, MAX_CYCLE_CLIP_SECONDS);

        Self::new(
            power_client,
            recording,
            media_demand_registry,
            targeted_media_control_queue,
            targeted_media_control_notify,
            Duration::from_secs(clip_seconds),
            DEFAULT_FIRST_FRAME_WAIT_TIMEOUT,
            DEFAULT_MEDIA_REPLAY_INTERVAL,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        power_client: Arc<PowerClient>,
        recording: RecordingState,
        media_demand_registry: Arc<Mutex<MediaDemandRegistry>>,
        targeted_media_control_queue: Arc<Mutex<Vec<TargetedMediaControl>>>,
        targeted_media_control_notify: Arc<Notify>,
        clip_duration: Duration,
        first_frame_timeout: Duration,
        media_replay_interval: Duration,
    ) -> Self {
        Self {
            power_client,
            recording,
            media_demand_registry,
            targeted_media_control_queue,
            targeted_media_control_notify,
            clip_duration,
            first_frame_timeout,
            media_replay_interval,
            cycles: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn shutdown(&self) {
        let (aborts, request_ids): (Vec<AbortHandle>, Vec<String>) = {
            let Ok(mut guard) = self.cycles.lock() else {
                return;
            };
            let mut aborts = Vec::new();
            let mut request_ids = Vec::new();
            for (_, cycle) in guard.drain() {
                if let Some(id) = cycle.request_id {
                    request_ids.push(id);
                }
                if let Some(id) = cycle.stop_request_id {
                    request_ids.push(id);
                }
                match cycle.phase {
                    CyclePhase::WaitingFirstFrame {
                        replay_abort: Some(replay_abort),
                    } => aborts.push(replay_abort),
                    CyclePhase::Recording {
                        stop_timer_abort, ..
                    } => aborts.push(stop_timer_abort),
                    CyclePhase::WaitingFirstFrame { replay_abort: None }
                    | CyclePhase::Starting { .. }
                    | CyclePhase::Stopping { .. } => {}
                }
            }
            (aborts, request_ids)
        };
        for abort in aborts {
            abort.abort();
        }
        for id in request_ids {
            self.recording.release_internal(&id);
        }
    }

    #[cfg(test)]
    pub(crate) fn has_active_cycle(&self, entity_id: &str) -> bool {
        self.cycles
            .lock()
            .is_ok_and(|cycles| cycles.contains_key(entity_id))
    }

    fn release_internal_ids(&self, request_id: Option<&str>, stop_request_id: Option<&str>) {
        if let Some(id) = request_id {
            self.recording.release_internal(id);
        }
        if let Some(id) = stop_request_id {
            self.recording.release_internal(id);
        }
    }

    pub fn on_power_state(&self, snapshot: &PowerStateSnapshot) {
        if snapshot.mode == PowerMode::CycleClip {
            if let Some(cycle_id) = snapshot.active_cycle_id.as_deref() {
                self.start_cycle(&snapshot.entity_id, cycle_id);
            }
        } else {
            self.handle_exit_cycle_clip(&snapshot.entity_id);
        }
    }

    fn start_cycle(&self, entity_id: &str, cycle_id: &str) {
        let mut stale_consumer_to_release: Option<String> = None;
        let mut stale_abort: Option<AbortHandle> = None;
        let mut stale_request_ids: (Option<String>, Option<String>) = (None, None);
        {
            let Ok(mut cycles) = self.cycles.lock() else {
                return;
            };
            if let Some(existing) = cycles.get(entity_id) {
                if existing.cycle_id == cycle_id {
                    return;
                }
            }
            if let Some(old) = cycles.remove(entity_id) {
                stale_consumer_to_release = Some(old.consumer_id);
                stale_request_ids = (old.request_id, old.stop_request_id);
                stale_abort = match old.phase {
                    CyclePhase::WaitingFirstFrame { replay_abort } => replay_abort,
                    CyclePhase::Recording {
                        stop_timer_abort, ..
                    } => Some(stop_timer_abort),
                    _ => None,
                };
            }
        }
        if let Some(abort) = stale_abort {
            abort.abort();
        }
        self.release_internal_ids(
            stale_request_ids.0.as_deref(),
            stale_request_ids.1.as_deref(),
        );
        if let Some(old_consumer) = stale_consumer_to_release {
            self.release_cycle_demand(&old_consumer);
        }

        let consumer_id = format!("cycle-clip:{cycle_id}");
        self.acquire_cycle_demand(entity_id, &consumer_id);

        let mut replace_abort = None;
        let mut replace_request_ids: (Option<String>, Option<String>) = (None, None);
        let mut replace_consumer_to_release: Option<String> = None;
        let mut started = false;
        if let Ok(mut cycles) = self.cycles.lock() {
            if cycles
                .get(entity_id)
                .is_some_and(|c| c.cycle_id == cycle_id)
            {
                return;
            }
            // Insert ActiveCycle before spawning so first-frame timeout cannot race ahead of insertion.
            if let Some(old) = cycles.insert(
                entity_id.to_owned(),
                ActiveCycle {
                    cycle_id: cycle_id.to_owned(),
                    consumer_id: consumer_id.clone(),
                    phase: CyclePhase::WaitingFirstFrame { replay_abort: None },
                    request_id: None,
                    stop_request_id: None,
                    clip_duration: self.clip_duration,
                    started_at: Instant::now(),
                    woken_mid_clip: false,
                },
            ) {
                replace_request_ids = (old.request_id, old.stop_request_id);
                if old.consumer_id != consumer_id {
                    replace_consumer_to_release = Some(old.consumer_id);
                }
                replace_abort = match old.phase {
                    CyclePhase::WaitingFirstFrame { replay_abort } => replay_abort,
                    CyclePhase::Recording {
                        stop_timer_abort, ..
                    } => Some(stop_timer_abort),
                    _ => None,
                };
            }

            let replay_manager = self.clone();
            let entity_owned = entity_id.to_owned();
            let cycle_owned = cycle_id.to_owned();
            let first_frame_timeout = self.first_frame_timeout;
            let replay_interval = self.media_replay_interval;
            let replay_handle = tokio::spawn(async move {
                let deadline = tokio::time::Instant::now() + first_frame_timeout;
                loop {
                    let now = tokio::time::Instant::now();
                    if now >= deadline {
                        replay_manager
                            .on_first_frame_timeout(&entity_owned, &cycle_owned)
                            .await;
                        break;
                    }
                    let sleep_dur = deadline.saturating_duration_since(now).min(replay_interval);
                    tokio::time::sleep(sleep_dur).await;
                    if tokio::time::Instant::now() >= deadline {
                        replay_manager
                            .on_first_frame_timeout(&entity_owned, &cycle_owned)
                            .await;
                        break;
                    }
                    replay_manager.replay_entity_media_controls(&entity_owned);
                }
            });

            if let Some(cycle) = cycles.get_mut(entity_id) {
                if let CyclePhase::WaitingFirstFrame { replay_abort } = &mut cycle.phase {
                    *replay_abort = Some(replay_handle.abort_handle());
                }
            }
            started = true;
        }
        if !started {
            self.release_cycle_demand(&consumer_id);
            return;
        }
        if let Some(abort) = replace_abort {
            abort.abort();
        }
        self.release_internal_ids(
            replace_request_ids.0.as_deref(),
            replace_request_ids.1.as_deref(),
        );
        if let Some(old_consumer) = replace_consumer_to_release {
            self.release_cycle_demand(&old_consumer);
        }
        info!(entity_id, cycle_id, "started CycleClip first-frame wait");
    }

    /// Called on every validated `video_frame` for `entity_id` (F6).
    pub fn on_video_frame(&self, entity_id: &str) {
        enum Action {
            None,
            StartRecording {
                cycle_id: String,
                consumer_id: String,
                request_id: String,
                replay_abort: Option<AbortHandle>,
            },
        }

        let action = {
            let Ok(mut cycles) = self.cycles.lock() else {
                return;
            };
            let Some(cycle) = cycles.get_mut(entity_id) else {
                return;
            };
            if !matches!(cycle.phase, CyclePhase::WaitingFirstFrame { .. }) {
                return;
            }
            let request_id = Uuid::new_v4().to_string();
            let old_phase = std::mem::replace(
                &mut cycle.phase,
                CyclePhase::Starting {
                    known_recording_id: None,
                },
            );
            cycle.request_id = Some(request_id.clone());
            match old_phase {
                CyclePhase::WaitingFirstFrame { replay_abort } => Action::StartRecording {
                    cycle_id: cycle.cycle_id.clone(),
                    consumer_id: cycle.consumer_id.clone(),
                    request_id,
                    replay_abort,
                },
                _ => Action::None,
            }
        };

        let Action::StartRecording {
            cycle_id,
            consumer_id,
            request_id,
            replay_abort,
        } = action
        else {
            return;
        };

        if let Some(abort) = replay_abort {
            abort.abort();
        }
        self.admit_and_enqueue_cycle_start(entity_id, &cycle_id, &consumer_id, &request_id);
    }

    fn admit_and_enqueue_cycle_start(
        &self,
        entity_id: &str,
        cycle_id: &str,
        consumer_id: &str,
        request_id: &str,
    ) {
        if let Err(err) = self.recording.admit_internal(request_id) {
            warn!(entity_id, cycle_id, request_id = %request_id, %err, "failed to admit CycleClip Start command");
        }
        let still_starting = self.cycles.lock().is_ok_and(|cycles| {
            cycles
                .get(entity_id)
                .is_some_and(|c| c.request_id.as_deref() == Some(request_id))
        });
        if !still_starting {
            self.recording.release_internal(request_id);
            return;
        }
        let cmd = RecordingSessionCommand {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            request_id: request_id.to_owned(),
            action: RecordingSessionAction::Start {
                entity_id: entity_id.to_owned(),
                relative_directory: CYCLE_CLIP_RELATIVE_DIR.to_owned(),
            },
        };
        if let Err(err) = self.recording.enqueue_command(cmd) {
            warn!(entity_id, cycle_id, %err, "failed to enqueue CycleClip Start command");
            self.recording.release_internal(request_id);
            let removed = self
                .cycles
                .lock()
                .ok()
                .and_then(|mut cycles| {
                    cycles
                        .get(entity_id)
                        .is_some_and(|c| c.cycle_id == cycle_id)
                        .then(|| cycles.remove(entity_id))
                        .flatten()
                })
                .is_some();
            if removed {
                self.release_cycle_demand(consumer_id);
                self.spawn_notify_cycle_done(
                    entity_id,
                    cycle_id,
                    None,
                    false,
                    Some("recording_queue_unavailable".to_string()),
                );
            }
        } else {
            info!(
                entity_id,
                cycle_id,
                request_id = %request_id,
                "first video_frame received; enqueued CycleClip RecordingSessionAction::Start"
            );
        }
    }

    pub fn on_recording_command_result(&self, result: &RecordingSessionCommandResult) {
        enum Outcome {
            MatchedNoop,
            Finish {
                entity_id: String,
                cycle_id: String,
                consumer_id: String,
                recording_id: Option<String>,
                request_id: Option<String>,
                stop_request_id: Option<String>,
                detail: Option<String>,
            },
            StopMidWake {
                entity_id: String,
                recording_id: String,
                stop_request_id: String,
            },
        }

        let outcome = {
            let Ok(mut cycles) = self.cycles.lock() else {
                return;
            };
            let Some(entity_id) = cycles.iter().find_map(|(ent, c)| {
                (c.request_id.as_deref() == Some(&result.request_id)
                    || c.stop_request_id.as_deref() == Some(&result.request_id))
                .then(|| ent.clone())
            }) else {
                return;
            };
            let Some(cycle) = cycles.get_mut(&entity_id) else {
                return;
            };

            if !result.accepted {
                let can_abort = matches!(cycle.phase, CyclePhase::Starting { .. })
                    || (matches!(cycle.phase, CyclePhase::Stopping { .. })
                        && result.reason_code == Some(RecordingReasonCode::NotFound));
                if can_abort {
                    let recording_id = match &cycle.phase {
                        CyclePhase::Stopping { recording_id } => Some(recording_id.clone()),
                        CyclePhase::Starting { known_recording_id } => known_recording_id.clone(),
                        _ => None,
                    };
                    let removed = cycles.remove(&entity_id).expect("checked cycle exists");
                    Outcome::Finish {
                        entity_id,
                        cycle_id: removed.cycle_id,
                        consumer_id: removed.consumer_id,
                        recording_id,
                        request_id: removed.request_id,
                        stop_request_id: removed.stop_request_id,
                        detail: result
                            .detail
                            .clone()
                            .or_else(|| Some("cycle_recording_rejected".to_string())),
                    }
                } else {
                    Outcome::MatchedNoop
                }
            } else if let (CyclePhase::Starting { .. }, true, Some(rec_id)) = (
                &cycle.phase,
                cycle.woken_mid_clip,
                result.recording_id.as_ref(),
            ) {
                let rec_id = rec_id.clone();
                let stop_request_id = Uuid::new_v4().to_string();
                cycle.stop_request_id = Some(stop_request_id.clone());
                cycle.phase = CyclePhase::Stopping {
                    recording_id: rec_id.clone(),
                };
                Outcome::StopMidWake {
                    entity_id,
                    recording_id: rec_id,
                    stop_request_id,
                }
            } else {
                if let (CyclePhase::Starting { known_recording_id }, Some(rec_id)) =
                    (&mut cycle.phase, result.recording_id.as_ref())
                {
                    *known_recording_id = Some(rec_id.clone());
                }
                Outcome::MatchedNoop
            }
        };

        self.recording.release_internal(&result.request_id);

        match outcome {
            Outcome::MatchedNoop => {}
            Outcome::Finish {
                entity_id,
                cycle_id,
                consumer_id,
                recording_id,
                request_id,
                stop_request_id,
                detail,
            } => {
                self.release_internal_ids(request_id.as_deref(), stop_request_id.as_deref());
                self.release_cycle_demand(&consumer_id);
                self.spawn_notify_cycle_done(&entity_id, &cycle_id, recording_id, false, detail);
            }
            Outcome::StopMidWake {
                entity_id,
                recording_id,
                stop_request_id,
            } => {
                self.enqueue_cycle_stop(&entity_id, &recording_id, stop_request_id);
            }
        }
    }

    pub fn on_recording_status(&self, status: &RecordingSessionStatus) {
        enum Action {
            None,
            EnqueueStop {
                entity_id: String,
                recording_id: String,
                stop_request_id: String,
            },
            Terminal {
                entity_id: String,
                cycle_id: String,
                consumer_id: String,
                recording_id: String,
                request_id: Option<String>,
                stop_request_id: Option<String>,
                succeeded: bool,
                detail: Option<String>,
                abort: Option<AbortHandle>,
            },
        }

        let action = {
            let Ok(mut cycles) = self.cycles.lock() else {
                return;
            };
            let Some(cycle) = cycles.get_mut(&status.entity_id) else {
                return;
            };

            let matches_cycle = cycle.request_id.as_deref() == Some(&status.request_id)
                || cycle.stop_request_id.as_deref() == Some(&status.request_id)
                || match &cycle.phase {
                    CyclePhase::Starting { known_recording_id } => {
                        known_recording_id.as_deref() == Some(&status.recording_id)
                    }
                    CyclePhase::Recording { recording_id, .. }
                    | CyclePhase::Stopping { recording_id } => recording_id == &status.recording_id,
                    CyclePhase::WaitingFirstFrame { .. } => false,
                };
            if !matches_cycle {
                return;
            }

            match status.state {
                RecordingSessionState::Starting => {
                    if let CyclePhase::Starting { known_recording_id } = &mut cycle.phase {
                        *known_recording_id = Some(status.recording_id.clone());
                        if cycle.woken_mid_clip {
                            let stop_request_id = Uuid::new_v4().to_string();
                            cycle.stop_request_id = Some(stop_request_id.clone());
                            cycle.phase = CyclePhase::Stopping {
                                recording_id: status.recording_id.clone(),
                            };
                            Action::EnqueueStop {
                                entity_id: status.entity_id.clone(),
                                recording_id: status.recording_id.clone(),
                                stop_request_id,
                            }
                        } else {
                            Action::None
                        }
                    } else {
                        Action::None
                    }
                }
                RecordingSessionState::Recording => {
                    if matches!(cycle.phase, CyclePhase::Starting { .. }) {
                        if cycle.woken_mid_clip {
                            let stop_request_id = Uuid::new_v4().to_string();
                            cycle.stop_request_id = Some(stop_request_id.clone());
                            cycle.phase = CyclePhase::Stopping {
                                recording_id: status.recording_id.clone(),
                            };
                            Action::EnqueueStop {
                                entity_id: status.entity_id.clone(),
                                recording_id: status.recording_id.clone(),
                                stop_request_id,
                            }
                        } else {
                            // F1: Arm local clip_seconds timer on FIRST Recording status.
                            let manager = self.clone();
                            let entity_owned = status.entity_id.clone();
                            let cycle_owned = cycle.cycle_id.clone();
                            let rec_owned = status.recording_id.clone();
                            let clip_duration = cycle.clip_duration;
                            let timer_handle = tokio::spawn(async move {
                                tokio::time::sleep(clip_duration).await;
                                manager.on_clip_timer_expired(
                                    &entity_owned,
                                    &cycle_owned,
                                    &rec_owned,
                                );
                            });
                            cycle.phase = CyclePhase::Recording {
                                recording_id: status.recording_id.clone(),
                                stop_timer_abort: timer_handle.abort_handle(),
                            };
                            Action::None
                        }
                    } else {
                        Action::None
                    }
                }
                RecordingSessionState::Stopping => {
                    if matches!(cycle.phase, CyclePhase::Recording { .. }) {
                        let old = std::mem::replace(
                            &mut cycle.phase,
                            CyclePhase::Stopping {
                                recording_id: status.recording_id.clone(),
                            },
                        );
                        if let CyclePhase::Recording {
                            stop_timer_abort, ..
                        } = old
                        {
                            stop_timer_abort.abort();
                        }
                    }
                    Action::None
                }
                RecordingSessionState::Completed | RecordingSessionState::Failed => {
                    let removed = cycles
                        .remove(&status.entity_id)
                        .expect("checked cycle exists");
                    let abort = match removed.phase {
                        CyclePhase::WaitingFirstFrame { replay_abort } => replay_abort,
                        CyclePhase::Recording {
                            stop_timer_abort, ..
                        } => Some(stop_timer_abort),
                        CyclePhase::Starting { .. } | CyclePhase::Stopping { .. } => None,
                    };
                    let succeeded = status.state == RecordingSessionState::Completed;
                    let detail = if succeeded {
                        None
                    } else {
                        Some("cycle_recording_failed".to_string())
                    };
                    Action::Terminal {
                        entity_id: status.entity_id.clone(),
                        cycle_id: removed.cycle_id,
                        consumer_id: removed.consumer_id,
                        recording_id: status.recording_id.clone(),
                        request_id: removed.request_id,
                        stop_request_id: removed.stop_request_id,
                        succeeded,
                        detail,
                        abort,
                    }
                }
            }
        };

        match action {
            Action::None => {}
            Action::EnqueueStop {
                entity_id,
                recording_id,
                stop_request_id,
            } => {
                self.enqueue_cycle_stop(&entity_id, &recording_id, stop_request_id);
            }
            Action::Terminal {
                entity_id,
                cycle_id,
                consumer_id,
                recording_id,
                request_id,
                stop_request_id,
                succeeded,
                detail,
                abort,
            } => {
                if let Some(abort) = abort {
                    abort.abort();
                }
                self.release_internal_ids(request_id.as_deref(), stop_request_id.as_deref());
                self.release_cycle_demand(&consumer_id);
                self.spawn_notify_cycle_done(
                    &entity_id,
                    &cycle_id,
                    Some(recording_id),
                    succeeded,
                    detail,
                );
            }
        }
    }

    async fn on_first_frame_timeout(&self, entity_id: &str, cycle_id: &str) {
        let removed = {
            let Ok(mut cycles) = self.cycles.lock() else {
                return;
            };
            let matches_waiting = cycles.get(entity_id).is_some_and(|cycle| {
                cycle.cycle_id == cycle_id
                    && matches!(cycle.phase, CyclePhase::WaitingFirstFrame { .. })
            });
            if matches_waiting {
                cycles.remove(entity_id)
            } else {
                None
            }
        };
        if let Some(cycle) = removed {
            warn!(
                entity_id,
                cycle_id, "CycleClip timed out waiting for first video_frame"
            );
            self.release_internal_ids(
                cycle.request_id.as_deref(),
                cycle.stop_request_id.as_deref(),
            );
            self.release_cycle_demand(&cycle.consumer_id);
            let req = CycleClipDoneRequest {
                protocol_version: POWER_PROTOCOL_VERSION,
                request_id: Uuid::new_v4().to_string(),
                entity_id: entity_id.to_owned(),
                cycle_id: cycle_id.to_owned(),
                recording_id: None,
                succeeded: false,
                detail: Some("first_frame_timeout".to_string()),
            };
            if let Err(err) = self.power_client.notify_cycle_done(&req).await {
                warn!(entity_id, cycle_id, %err, "POST /v1/power/cycle-done failed on frame timeout");
            }
        }
    }

    fn on_clip_timer_expired(&self, entity_id: &str, cycle_id: &str, recording_id: &str) {
        let stop_request_id = {
            let Ok(mut cycles) = self.cycles.lock() else {
                return;
            };
            let Some(cycle) = cycles.get_mut(entity_id) else {
                return;
            };
            let matches_recording = cycle.cycle_id == cycle_id
                && matches!(
                    &cycle.phase,
                    CyclePhase::Recording {
                        recording_id: active_rec,
                        ..
                    } if active_rec == recording_id
                );
            if matches_recording {
                let stop_req_id = Uuid::new_v4().to_string();
                cycle.stop_request_id = Some(stop_req_id.clone());
                cycle.phase = CyclePhase::Stopping {
                    recording_id: recording_id.to_owned(),
                };
                Some(stop_req_id)
            } else {
                None
            }
        };
        if let Some(stop_req_id) = stop_request_id {
            info!(
                entity_id,
                cycle_id, recording_id, "CycleClip local timer expired; enqueueing Stop"
            );
            self.enqueue_cycle_stop(entity_id, recording_id, stop_req_id);
        }
    }

    fn handle_exit_cycle_clip(&self, entity_id: &str) {
        enum ExitAction {
            None,
            AbortWaiting {
                cycle_id: String,
                consumer_id: String,
                request_id: Option<String>,
                stop_request_id: Option<String>,
                replay_abort: Option<AbortHandle>,
            },
            EnqueueStop {
                recording_id: String,
                stop_request_id: String,
                stop_timer_abort: Option<AbortHandle>,
            },
        }

        let action = {
            let Ok(mut cycles) = self.cycles.lock() else {
                return;
            };
            let Some(cycle) = cycles.get_mut(entity_id) else {
                return;
            };
            cycle.woken_mid_clip = true;
            match &cycle.phase {
                CyclePhase::WaitingFirstFrame { .. } => {
                    let removed = cycles.remove(entity_id).expect("checked cycle exists");
                    let CyclePhase::WaitingFirstFrame { replay_abort } = removed.phase else {
                        unreachable!()
                    };
                    ExitAction::AbortWaiting {
                        cycle_id: removed.cycle_id,
                        consumer_id: removed.consumer_id,
                        request_id: removed.request_id,
                        stop_request_id: removed.stop_request_id,
                        replay_abort,
                    }
                }
                CyclePhase::Starting { known_recording_id } => {
                    if let Some(rec_id) = known_recording_id.clone() {
                        let stop_request_id = Uuid::new_v4().to_string();
                        cycle.stop_request_id = Some(stop_request_id.clone());
                        cycle.phase = CyclePhase::Stopping {
                            recording_id: rec_id.clone(),
                        };
                        ExitAction::EnqueueStop {
                            recording_id: rec_id,
                            stop_request_id,
                            stop_timer_abort: None,
                        }
                    } else {
                        ExitAction::None
                    }
                }
                CyclePhase::Recording { recording_id, .. } => {
                    let rec_id = recording_id.clone();
                    let stop_request_id = Uuid::new_v4().to_string();
                    cycle.stop_request_id = Some(stop_request_id.clone());
                    let old = std::mem::replace(
                        &mut cycle.phase,
                        CyclePhase::Stopping {
                            recording_id: rec_id.clone(),
                        },
                    );
                    let CyclePhase::Recording {
                        stop_timer_abort, ..
                    } = old
                    else {
                        unreachable!()
                    };
                    ExitAction::EnqueueStop {
                        recording_id: rec_id,
                        stop_request_id,
                        stop_timer_abort: Some(stop_timer_abort),
                    }
                }
                CyclePhase::Stopping { .. } => ExitAction::None,
            }
        };

        match action {
            ExitAction::None => {}
            ExitAction::AbortWaiting {
                cycle_id,
                consumer_id,
                request_id,
                stop_request_id,
                replay_abort,
            } => {
                if let Some(abort) = replay_abort {
                    abort.abort();
                }
                self.release_internal_ids(request_id.as_deref(), stop_request_id.as_deref());
                self.release_cycle_demand(&consumer_id);
                self.spawn_notify_cycle_done(
                    entity_id,
                    &cycle_id,
                    None,
                    false,
                    Some("woken_before_recording".to_string()),
                );
            }
            ExitAction::EnqueueStop {
                recording_id,
                stop_request_id,
                stop_timer_abort,
            } => {
                if let Some(abort) = stop_timer_abort {
                    abort.abort();
                }
                self.enqueue_cycle_stop(entity_id, &recording_id, stop_request_id);
            }
        }
    }

    fn enqueue_cycle_stop(&self, entity_id: &str, recording_id: &str, stop_req_id: String) {
        if let Err(err) = self.recording.admit_internal(&stop_req_id) {
            warn!(entity_id, recording_id, stop_request_id = %stop_req_id, %err, "failed to admit CycleClip Stop command");
        }
        let still_stopping = self.cycles.lock().is_ok_and(|cycles| {
            cycles
                .get(entity_id)
                .is_some_and(|c| c.stop_request_id.as_deref() == Some(&stop_req_id))
        });
        if !still_stopping {
            self.recording.release_internal(&stop_req_id);
            return;
        }
        let cmd = RecordingSessionCommand {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            request_id: stop_req_id.clone(),
            action: RecordingSessionAction::Stop {
                recording_id: recording_id.to_owned(),
            },
        };
        if let Err(err) = self.recording.enqueue_command(cmd) {
            warn!(entity_id, recording_id, %err, "failed to enqueue CycleClip Stop command");
            self.recording.release_internal(&stop_req_id);
        }
    }

    fn acquire_cycle_demand(&self, entity_id: &str, consumer_id: &str) {
        let resources = [
            MediaResource::Camera,
            MediaResource::Jpeg,
            MediaResource::Microphone,
        ];
        let controls: Vec<TargetedMediaControl> = {
            let Ok(mut registry) = self.media_demand_registry.lock() else {
                return;
            };
            resources
                .into_iter()
                .filter_map(|res| {
                    registry
                        .acquire(entity_id, consumer_id, res)
                        .map(|t| t.targeted_control())
                })
                .collect()
        };
        self.enqueue_media_controls(controls);
    }

    fn release_cycle_demand(&self, consumer_id: &str) {
        let controls: Vec<TargetedMediaControl> = {
            let Ok(mut registry) = self.media_demand_registry.lock() else {
                return;
            };
            registry
                .release_consumer(consumer_id)
                .into_iter()
                .map(|t| t.targeted_control())
                .collect()
        };
        self.enqueue_media_controls(controls);
    }

    fn replay_entity_media_controls(&self, entity_id: &str) {
        let control = self
            .media_demand_registry
            .lock()
            .ok()
            .and_then(|registry| registry.snapshot_entity_controls(entity_id));
        self.enqueue_media_controls(control);
    }

    fn enqueue_media_controls(&self, controls: impl IntoIterator<Item = TargetedMediaControl>) {
        let mut iter = controls.into_iter().peekable();
        if iter.peek().is_none() {
            return;
        }
        if let Ok(mut queue) = self.targeted_media_control_queue.lock() {
            queue.extend(iter);
            drop(queue);
            self.targeted_media_control_notify.notify_one();
        }
    }

    fn spawn_notify_cycle_done(
        &self,
        entity_id: &str,
        cycle_id: &str,
        recording_id: Option<String>,
        succeeded: bool,
        detail: Option<String>,
    ) {
        let power_client = self.power_client.clone();
        let req = CycleClipDoneRequest {
            protocol_version: POWER_PROTOCOL_VERSION,
            request_id: Uuid::new_v4().to_string(),
            entity_id: entity_id.to_owned(),
            cycle_id: cycle_id.to_owned(),
            recording_id,
            succeeded,
            detail,
        };
        tokio::spawn(async move {
            if let Err(err) = power_client.notify_cycle_done(&req).await {
                warn!(
                    entity_id = %req.entity_id,
                    cycle_id = %req.cycle_id,
                    %err,
                    "POST /v1/power/cycle-done failed"
                );
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::State;
    use axum::routing::post;
    use axum::{Json, Router};
    use robo_rover_lib::types::{
        PowerCommandReply, PowerReason, PowerRole, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
    };

    fn cycle_snapshot(
        entity_id: &str,
        mode: PowerMode,
        active_cycle_id: Option<&str>,
    ) -> PowerStateSnapshot {
        PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: entity_id.to_string(),
            role: PowerRole::Orchestra,
            mode,
            reason: PowerReason::StandbyCycle,
            cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: None,
            active_cycle_id: active_cycle_id.map(str::to_owned),
            last_error: None,
            updated_at_ms: 1_720_000_000_000,
            boot_id: None,
        }
    }

    async fn spawn_cycle_done_server(
        done_tx: tokio::sync::mpsc::UnboundedSender<CycleClipDoneRequest>,
    ) -> (String, tokio::task::JoinHandle<()>) {
        let app = Router::new()
            .route(
                "/v1/power/cycle-done",
                post(
                    move |State(tx): State<
                        tokio::sync::mpsc::UnboundedSender<CycleClipDoneRequest>,
                    >,
                          Json(req): Json<CycleClipDoneRequest>| async move {
                        let _ = tx.send(req.clone());
                        Json(PowerCommandReply {
                            protocol_version: POWER_PROTOCOL_VERSION,
                            request_id: req.request_id,
                            accepted: true,
                            reason_code: None,
                            detail: None,
                            snapshot: None,
                        })
                    },
                ),
            )
            .with_state(done_tx);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{addr}"), handle)
    }

    #[tokio::test]
    async fn cycle_clip_happy_path_waits_first_frame_arms_local_timer_and_posts_cycle_done() {
        let (done_tx, mut done_rx) = tokio::sync::mpsc::unbounded_channel();
        let (base_url, server_handle) = spawn_cycle_done_server(done_tx).await;

        let power_client = Arc::new(PowerClient::with_base_url(base_url));
        let recording = RecordingState::from_env();
        let media_registry = Arc::new(Mutex::new(MediaDemandRegistry::default()));
        let media_queue = Arc::new(Mutex::new(Vec::new()));
        let media_notify = Arc::new(Notify::new());

        let manager = CycleClipManager::new(
            power_client,
            recording.clone(),
            media_registry.clone(),
            media_queue.clone(),
            media_notify,
            Duration::from_millis(80),
            Duration::from_secs(2),
            Duration::from_millis(25),
        );

        manager.on_power_state(&cycle_snapshot(
            "rover-kiwi",
            PowerMode::CycleClip,
            Some("cycle-1"),
        ));

        // Media demand acquired immediately.
        assert!(media_registry
            .lock()
            .unwrap()
            .has_demand("rover-kiwi", MediaResource::Camera));
        assert!(media_registry
            .lock()
            .unwrap()
            .has_demand("rover-kiwi", MediaResource::Jpeg));
        assert!(media_registry
            .lock()
            .unwrap()
            .has_demand("rover-kiwi", MediaResource::Microphone));

        // Replay loop emits TargetedMediaControl before first frame.
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(media_queue.lock().unwrap().len() >= 2);
        assert!(recording.next_command().is_none());

        // First video_frame triggers RecordingSessionAction::Start.
        manager.on_video_frame("rover-kiwi");
        let start_cmd = recording
            .next_command()
            .expect("Start command must be enqueued after first video_frame")
            .command;
        assert_eq!(
            start_cmd.action,
            RecordingSessionAction::Start {
                entity_id: "rover-kiwi".into(),
                relative_directory: "standby-cycles".into(),
            }
        );

        let rec_id = Uuid::new_v4().to_string();
        let start_result = RecordingSessionCommandResult {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            request_id: start_cmd.request_id.clone(),
            accepted: true,
            recording_id: Some(rec_id.clone()),
            reason_code: None,
            detail: None,
        };
        assert!(recording.complete_internal(&start_result));
        manager.on_recording_command_result(&start_result);
        assert_eq!(recording.internal_results_len(), 0);

        // First Recording status arms local clip timer (even with duration_ms == 0).
        manager.on_recording_status(&RecordingSessionStatus {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            request_id: start_cmd.request_id.clone(),
            recording_id: rec_id.clone(),
            entity_id: "rover-kiwi".into(),
            state: RecordingSessionState::Recording,
            started_at_ms: Some(1_000),
            duration_ms: 0,
            bytes_written: 0,
            reason_code: None,
        });

        // Local timer fires Stop without inspecting duration_ms.
        let stop_cmd = tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if let Some(queued) = recording.next_command() {
                    return queued.command;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("local clip timer must enqueue Stop");
        assert_eq!(
            stop_cmd.action,
            RecordingSessionAction::Stop {
                recording_id: rec_id.clone()
            }
        );
        let stop_result = RecordingSessionCommandResult {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            request_id: stop_cmd.request_id.clone(),
            accepted: true,
            recording_id: Some(rec_id.clone()),
            reason_code: None,
            detail: None,
        };
        assert!(recording.complete_internal(&stop_result));
        manager.on_recording_command_result(&stop_result);
        assert_eq!(recording.internal_results_len(), 0);

        // cycle-done MUST NOT fire before terminal status.
        assert!(done_rx.try_recv().is_err());

        manager.on_recording_status(&RecordingSessionStatus {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            request_id: start_cmd.request_id,
            recording_id: rec_id.clone(),
            entity_id: "rover-kiwi".into(),
            state: RecordingSessionState::Completed,
            started_at_ms: Some(1_000),
            duration_ms: 85,
            bytes_written: 2048,
            reason_code: None,
        });

        let done = tokio::time::timeout(Duration::from_secs(1), done_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(done.entity_id, "rover-kiwi");
        assert_eq!(done.cycle_id, "cycle-1");
        assert_eq!(done.recording_id.as_deref(), Some(rec_id.as_str()));
        assert!(done.succeeded);
        assert!(!media_registry
            .lock()
            .unwrap()
            .has_demand("rover-kiwi", MediaResource::Camera));
        assert!(!manager.has_active_cycle("rover-kiwi"));
        assert_eq!(recording.internal_results_len(), 0);
        assert_eq!(recording.internal_pending_len(), 0);

        manager.shutdown();
        server_handle.abort();
    }

    #[tokio::test]
    async fn cycle_clip_first_frame_timeout_releases_demand_and_notifies_failure() {
        let (done_tx, mut done_rx) = tokio::sync::mpsc::unbounded_channel();
        let (base_url, server_handle) = spawn_cycle_done_server(done_tx).await;

        let power_client = Arc::new(PowerClient::with_base_url(base_url));
        let recording = RecordingState::from_env();
        let media_registry = Arc::new(Mutex::new(MediaDemandRegistry::default()));
        let media_queue = Arc::new(Mutex::new(Vec::new()));
        let media_notify = Arc::new(Notify::new());

        let manager = CycleClipManager::new(
            power_client,
            recording.clone(),
            media_registry.clone(),
            media_queue,
            media_notify,
            Duration::from_secs(10),
            Duration::from_millis(80),
            Duration::from_millis(25),
        );

        manager.on_power_state(&cycle_snapshot(
            "rover-kiwi",
            PowerMode::CycleClip,
            Some("cycle-timeout"),
        ));

        let done = tokio::time::timeout(Duration::from_secs(1), done_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(done.cycle_id, "cycle-timeout");
        assert!(!done.succeeded);
        assert_eq!(done.detail.as_deref(), Some("first_frame_timeout"));
        assert!(done.recording_id.is_none());
        assert!(recording.next_command().is_none());
        assert!(!media_registry
            .lock()
            .unwrap()
            .has_demand("rover-kiwi", MediaResource::Camera));
        assert!(!manager.has_active_cycle("rover-kiwi"));
        assert_eq!(recording.internal_results_len(), 0);
        assert_eq!(recording.internal_pending_len(), 0);

        manager.shutdown();
        server_handle.abort();
    }

    #[tokio::test]
    async fn cycle_clip_mid_clip_wake_cancels_timer_stops_recording_and_waits_terminal() {
        let (done_tx, mut done_rx) = tokio::sync::mpsc::unbounded_channel();
        let (base_url, server_handle) = spawn_cycle_done_server(done_tx).await;

        let power_client = Arc::new(PowerClient::with_base_url(base_url));
        let recording = RecordingState::from_env();
        let media_registry = Arc::new(Mutex::new(MediaDemandRegistry::default()));
        let media_queue = Arc::new(Mutex::new(Vec::new()));
        let media_notify = Arc::new(Notify::new());

        let manager = CycleClipManager::new(
            power_client,
            recording.clone(),
            media_registry.clone(),
            media_queue,
            media_notify,
            Duration::from_secs(10),
            Duration::from_secs(2),
            Duration::from_millis(50),
        );

        // Case 1: Woken while still waiting for first frame -> immediate abort.
        manager.on_power_state(&cycle_snapshot(
            "rover-kiwi",
            PowerMode::CycleClip,
            Some("cycle-early-wake"),
        ));
        manager.on_power_state(&cycle_snapshot("rover-kiwi", PowerMode::Waking, None));
        let early_done = tokio::time::timeout(Duration::from_secs(1), done_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(early_done.cycle_id, "cycle-early-wake");
        assert!(!early_done.succeeded);
        assert_eq!(early_done.detail.as_deref(), Some("woken_before_recording"));

        // Case 2: Woken while recording -> stops recording and waits for terminal status.
        manager.on_power_state(&cycle_snapshot(
            "rover-kiwi",
            PowerMode::CycleClip,
            Some("cycle-mid-wake"),
        ));
        manager.on_video_frame("rover-kiwi");
        let start_cmd = recording.next_command().unwrap().command;
        let rec_id = Uuid::new_v4().to_string();
        manager.on_recording_status(&RecordingSessionStatus {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            request_id: start_cmd.request_id.clone(),
            recording_id: rec_id.clone(),
            entity_id: "rover-kiwi".into(),
            state: RecordingSessionState::Recording,
            started_at_ms: Some(1_000),
            duration_ms: 0,
            bytes_written: 0,
            reason_code: None,
        });

        // Wake arrives -> Stop enqueued immediately, demand kept until terminal status.
        manager.on_power_state(&cycle_snapshot("rover-kiwi", PowerMode::Waking, None));
        let stop_cmd = recording
            .next_command()
            .expect("mid-clip wake must enqueue Stop")
            .command;
        assert_eq!(
            stop_cmd.action,
            RecordingSessionAction::Stop {
                recording_id: rec_id.clone()
            }
        );
        let stop_result = RecordingSessionCommandResult {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            request_id: stop_cmd.request_id.clone(),
            accepted: true,
            recording_id: Some(rec_id.clone()),
            reason_code: None,
            detail: None,
        };
        assert!(recording.complete_internal(&stop_result));
        manager.on_recording_command_result(&stop_result);
        assert_eq!(recording.internal_results_len(), 0);
        assert!(done_rx.try_recv().is_err());
        assert!(media_registry
            .lock()
            .unwrap()
            .has_demand("rover-kiwi", MediaResource::Camera));

        manager.on_recording_status(&RecordingSessionStatus {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            request_id: start_cmd.request_id,
            recording_id: rec_id.clone(),
            entity_id: "rover-kiwi".into(),
            state: RecordingSessionState::Completed,
            started_at_ms: Some(1_000),
            duration_ms: 200,
            bytes_written: 512,
            reason_code: None,
        });

        let mid_done = tokio::time::timeout(Duration::from_secs(1), done_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(mid_done.cycle_id, "cycle-mid-wake");
        assert!(mid_done.succeeded);
        assert!(!media_registry
            .lock()
            .unwrap()
            .has_demand("rover-kiwi", MediaResource::Camera));
        assert!(!manager.has_active_cycle("rover-kiwi"));
        assert_eq!(recording.internal_results_len(), 0);
        assert_eq!(recording.internal_pending_len(), 0);

        manager.shutdown();
        server_handle.abort();
    }

    #[tokio::test]
    async fn cycle_clip_stopping_not_found_aborts_cleanly_releases_demand_and_clears_internal_results(
    ) {
        let (done_tx, mut done_rx) = tokio::sync::mpsc::unbounded_channel();
        let (base_url, server_handle) = spawn_cycle_done_server(done_tx).await;

        let power_client = Arc::new(PowerClient::with_base_url(base_url));
        let recording = RecordingState::from_env();
        let media_registry = Arc::new(Mutex::new(MediaDemandRegistry::default()));
        let media_queue = Arc::new(Mutex::new(Vec::new()));
        let media_notify = Arc::new(Notify::new());

        let manager = CycleClipManager::new(
            power_client,
            recording.clone(),
            media_registry.clone(),
            media_queue,
            media_notify,
            Duration::from_millis(60),
            Duration::from_secs(2),
            Duration::from_millis(25),
        );

        manager.on_power_state(&cycle_snapshot(
            "rover-kiwi",
            PowerMode::CycleClip,
            Some("cycle-not-found"),
        ));
        manager.on_video_frame("rover-kiwi");
        let start_cmd = recording.next_command().unwrap().command;
        let rec_id = Uuid::new_v4().to_string();
        let start_result = RecordingSessionCommandResult {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            request_id: start_cmd.request_id.clone(),
            accepted: true,
            recording_id: Some(rec_id.clone()),
            reason_code: None,
            detail: None,
        };
        assert!(recording.complete_internal(&start_result));
        manager.on_recording_command_result(&start_result);
        assert_eq!(recording.internal_results_len(), 0);

        manager.on_recording_status(&RecordingSessionStatus {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            request_id: start_cmd.request_id,
            recording_id: rec_id.clone(),
            entity_id: "rover-kiwi".into(),
            state: RecordingSessionState::Recording,
            started_at_ms: Some(1_000),
            duration_ms: 0,
            bytes_written: 0,
            reason_code: None,
        });

        let stop_cmd = tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if let Some(queued) = recording.next_command() {
                    return queued.command;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("local clip timer must enqueue Stop");
        assert!(manager.has_active_cycle("rover-kiwi"));

        // Recorder rejects Stop with NotFound -> CycleClipManager must match stop_request_id,
        // abort cleanly, release demand, clear active cycle, POST /cycle-done, and leak 0 internal_results.
        let stop_not_found = RecordingSessionCommandResult {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            request_id: stop_cmd.request_id,
            accepted: false,
            recording_id: Some(rec_id.clone()),
            reason_code: Some(RecordingReasonCode::NotFound),
            detail: Some("recording already exited".into()),
        };
        assert!(recording.complete_internal(&stop_not_found));
        manager.on_recording_command_result(&stop_not_found);

        let done = tokio::time::timeout(Duration::from_secs(1), done_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(done.entity_id, "rover-kiwi");
        assert_eq!(done.cycle_id, "cycle-not-found");
        assert_eq!(done.recording_id.as_deref(), Some(rec_id.as_str()));
        assert!(!done.succeeded);
        assert_eq!(done.detail.as_deref(), Some("recording already exited"));

        assert!(!manager.has_active_cycle("rover-kiwi"));
        for res in [
            MediaResource::Camera,
            MediaResource::Jpeg,
            MediaResource::Microphone,
        ] {
            assert!(!media_registry.lock().unwrap().has_demand("rover-kiwi", res));
        }
        assert_eq!(recording.internal_results_len(), 0);
        assert_eq!(recording.internal_pending_len(), 0);

        manager.shutdown();
        server_handle.abort();
    }

    #[tokio::test]
    async fn cycle_clip_zero_first_frame_timeout_inserts_cycle_before_task_runs() {
        let (done_tx, mut done_rx) = tokio::sync::mpsc::unbounded_channel();
        let (base_url, server_handle) = spawn_cycle_done_server(done_tx).await;

        let power_client = Arc::new(PowerClient::with_base_url(base_url));
        let recording = RecordingState::from_env();
        let media_registry = Arc::new(Mutex::new(MediaDemandRegistry::default()));
        let media_queue = Arc::new(Mutex::new(Vec::new()));
        let media_notify = Arc::new(Notify::new());

        let manager = CycleClipManager::new(
            power_client,
            recording.clone(),
            media_registry.clone(),
            media_queue,
            media_notify,
            Duration::from_secs(10),
            Duration::ZERO,
            Duration::from_millis(10),
        );

        for idx in 0..50 {
            let cycle_id = format!("cycle-zero-{idx}");
            manager.on_power_state(&cycle_snapshot(
                "rover-kiwi",
                PowerMode::CycleClip,
                Some(&cycle_id),
            ));

            let done = tokio::time::timeout(Duration::from_secs(1), done_rx.recv())
                .await
                .expect("zero-timeout cycle must still notify cycle-done")
                .unwrap();
            assert_eq!(done.cycle_id, cycle_id);
            assert!(!done.succeeded);
            assert_eq!(done.detail.as_deref(), Some("first_frame_timeout"));
            assert!(!manager.has_active_cycle("rover-kiwi"));
            assert!(!media_registry
                .lock()
                .unwrap()
                .has_demand("rover-kiwi", MediaResource::Camera));
        }

        manager.shutdown();
        server_handle.abort();
    }

    #[tokio::test]
    async fn on_video_frame_start_releases_admitted_request_id_after_concurrent_shutdown() {
        let power_client = Arc::new(PowerClient::with_base_url("http://127.0.0.1:3031"));
        let recording = RecordingState::from_env();
        let media_registry = Arc::new(Mutex::new(MediaDemandRegistry::default()));
        let media_queue = Arc::new(Mutex::new(Vec::new()));
        let media_notify = Arc::new(Notify::new());

        let manager = CycleClipManager::new(
            power_client,
            recording.clone(),
            media_registry,
            media_queue,
            media_notify,
            Duration::from_secs(10),
            Duration::from_secs(2),
            Duration::from_millis(25),
        );

        manager.on_power_state(&cycle_snapshot(
            "rover-kiwi",
            PowerMode::CycleClip,
            Some("cycle-shutdown-race"),
        ));
        manager.shutdown();

        manager.admit_and_enqueue_cycle_start(
            "rover-kiwi",
            "cycle-shutdown-race",
            "cycle-clip:cycle-shutdown-race",
            "req-after-shutdown",
        );

        assert_eq!(recording.internal_pending_len(), 0);
        assert!(recording.next_command().is_none());
    }
}
