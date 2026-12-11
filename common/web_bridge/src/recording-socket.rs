use robo_rover_lib::{
    RecordingClipQuery, RecordingDeleteRequest, RecordingPlaybackTicketRequest,
    RecordingReasonCode, RecordingSessionCommand, RecordingSessionCommandResult,
    RecordingSessionState, RecordingSessionStatus,
};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Notify;

const DEFAULT_QUEUE_CAPACITY: usize = 64;
const MAX_QUEUE_CAPACITY: usize = 1_024;
const DEFAULT_REQUEST_TTL: Duration = Duration::from_secs(15);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestKind {
    Command,
    ClipList,
    PlaybackTicket,
    Delete,
}

#[derive(Debug, Clone)]
pub struct PendingRequest {
    pub socket_id: String,
    pub kind: RequestKind,
    pub deadline: Instant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledCommandGuard {
    pub group_id: String,
    pub generation: u64,
    pub consumer_id: String,
    pub planned_end_ms: i64,
}

impl ScheduledCommandGuard {
    pub fn is_expired_at(&self, now_ms: i64) -> bool {
        now_ms >= self.planned_end_ms
    }
}

#[derive(Debug, Clone)]
pub struct QueuedRecordingCommand {
    pub command: RecordingSessionCommand,
    pub scheduled_guard: Option<ScheduledCommandGuard>,
}

#[derive(Clone)]
pub struct RecordingState {
    pub commands: Arc<Mutex<VecDeque<QueuedRecordingCommand>>>,
    pub clip_queries: Arc<Mutex<VecDeque<RecordingClipQuery>>>,
    pub playback_queries: Arc<Mutex<VecDeque<RecordingPlaybackTicketRequest>>>,
    pub delete_queries: Arc<Mutex<VecDeque<RecordingDeleteRequest>>>,
    pub pending: Arc<Mutex<HashMap<String, PendingRequest>>>,
    pub internal_pending: Arc<Mutex<HashMap<String, Instant>>>,
    pub internal_results: Arc<Mutex<HashMap<String, RecordingSessionCommandResult>>>,
    pub statuses: Arc<Mutex<HashMap<String, RecordingSessionStatus>>>,
    pub active_entities: Arc<Mutex<HashMap<String, String>>>,
    notify: Arc<Notify>,
    status_notify: Arc<Notify>,
    result_notify: Arc<Notify>,
    capacity: usize,
    request_ttl: Duration,
}

impl RecordingState {
    pub fn from_env() -> Self {
        let capacity = std::env::var("RECORDING_CONTROL_QUEUE_CAPACITY")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(DEFAULT_QUEUE_CAPACITY)
            .clamp(8, MAX_QUEUE_CAPACITY);
        let request_ttl = std::env::var("RECORDING_REQUEST_TIMEOUT_SECONDS")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .map(|seconds| Duration::from_secs(seconds.clamp(1, 60)))
            .unwrap_or(DEFAULT_REQUEST_TTL);
        Self {
            commands: Arc::new(Mutex::new(VecDeque::new())),
            clip_queries: Arc::new(Mutex::new(VecDeque::new())),
            playback_queries: Arc::new(Mutex::new(VecDeque::new())),
            delete_queries: Arc::new(Mutex::new(VecDeque::new())),
            pending: Arc::new(Mutex::new(HashMap::new())),
            internal_pending: Arc::new(Mutex::new(HashMap::new())),
            internal_results: Arc::new(Mutex::new(HashMap::new())),
            statuses: Arc::new(Mutex::new(HashMap::new())),
            active_entities: Arc::new(Mutex::new(HashMap::new())),
            notify: Arc::new(Notify::new()),
            status_notify: Arc::new(Notify::new()),
            result_notify: Arc::new(Notify::new()),
            capacity,
            request_ttl,
        }
    }

    pub fn notifier(&self) -> Arc<Notify> {
        self.notify.clone()
    }

    pub fn admit(
        &self,
        request_id: &str,
        socket_id: &str,
        kind: RequestKind,
    ) -> Result<(), &'static str> {
        let mut pending = self.pending.lock().map_err(|_| "state unavailable")?;
        let internal = self
            .internal_pending
            .lock()
            .map_err(|_| "state unavailable")?;
        if pending.len() + internal.len() >= self.capacity {
            return Err("recording request queue is full");
        }
        if pending.contains_key(request_id) || internal.contains_key(request_id) {
            return Err("request_id is already pending");
        }
        pending.insert(
            request_id.into(),
            PendingRequest {
                socket_id: socket_id.into(),
                kind,
                deadline: Instant::now() + self.request_ttl,
            },
        );
        Ok(())
    }

    /// Admit an internal non-socket recording command (used by standby pre-stop
    /// and cycle-clip manager) so its completion never routes to a Socket.IO client.
    pub fn admit_internal(&self, request_id: &str) -> Result<(), &'static str> {
        let pending = self.pending.lock().map_err(|_| "state unavailable")?;
        let mut internal = self
            .internal_pending
            .lock()
            .map_err(|_| "state unavailable")?;
        if pending.len() + internal.len() >= self.capacity {
            return Err("recording request queue is full");
        }
        if pending.contains_key(request_id) || internal.contains_key(request_id) {
            return Err("request_id is already pending");
        }
        internal.insert(request_id.into(), Instant::now() + self.request_ttl);
        Ok(())
    }

    pub fn release_internal(&self, request_id: &str) {
        if let Ok(mut internal) = self.internal_pending.lock() {
            internal.remove(request_id);
        }
        if let Ok(mut results) = self.internal_results.lock() {
            results.remove(request_id);
        }
    }

    pub fn complete_internal(&self, result: &RecordingSessionCommandResult) -> bool {
        let was_internal = self
            .internal_pending
            .lock()
            .ok()
            .and_then(|mut internal| internal.remove(&result.request_id))
            .is_some();
        if !was_internal {
            return false;
        }
        if let Ok(mut results) = self.internal_results.lock() {
            if results.len() >= self.capacity {
                results.clear();
            }
            results.insert(result.request_id.clone(), result.clone());
        }
        self.result_notify.notify_waiters();
        true
    }

    pub fn take_internal_result(&self, request_id: &str) -> Option<RecordingSessionCommandResult> {
        self.internal_results.lock().ok()?.remove(request_id)
    }

    #[cfg(test)]
    pub fn internal_results_len(&self) -> usize {
        self.internal_results.lock().map(|r| r.len()).unwrap_or(0)
    }

    #[cfg(test)]
    pub fn internal_pending_len(&self) -> usize {
        self.internal_pending.lock().map(|p| p.len()).unwrap_or(0)
    }

    pub fn take(&self, request_id: &str) -> Option<PendingRequest> {
        self.pending.lock().ok()?.remove(request_id)
    }

    /// Commands from both the browser and the scheduler use one bounded recorder
    /// queue so scheduled demand can be rolled back before an unbounded backlog forms.
    pub fn enqueue_command(&self, command: RecordingSessionCommand) -> Result<(), &'static str> {
        let mut queue = self
            .commands
            .lock()
            .map_err(|_| "recording command queue unavailable")?;
        if queue.len() >= self.capacity {
            return Err("recording command queue is full");
        }
        queue.push_back(QueuedRecordingCommand {
            command,
            scheduled_guard: None,
        });
        drop(queue);
        self.notify.notify_one();
        Ok(())
    }

    pub fn enqueue_scheduled_command(
        &self,
        command: RecordingSessionCommand,
        scheduled_guard: ScheduledCommandGuard,
    ) -> Result<(), &'static str> {
        let mut queue = self
            .commands
            .lock()
            .map_err(|_| "recording command queue unavailable")?;
        if queue.len() >= self.capacity {
            return Err("recording command queue is full");
        }
        queue.push_back(QueuedRecordingCommand {
            command,
            scheduled_guard: Some(scheduled_guard),
        });
        drop(queue);
        self.notify.notify_one();
        Ok(())
    }

    pub fn enqueue_clip_query(&self, query: RecordingClipQuery) -> Result<(), &'static str> {
        let mut queue = self
            .clip_queries
            .lock()
            .map_err(|_| "recording clip query queue unavailable")?;
        queue.push_back(query);
        drop(queue);
        self.notify.notify_one();
        Ok(())
    }

    pub fn enqueue_playback_query(
        &self,
        request: RecordingPlaybackTicketRequest,
    ) -> Result<(), &'static str> {
        let mut queue = self
            .playback_queries
            .lock()
            .map_err(|_| "recording playback query queue unavailable")?;
        queue.push_back(request);
        drop(queue);
        self.notify.notify_one();
        Ok(())
    }

    pub fn enqueue_delete_query(
        &self,
        request: RecordingDeleteRequest,
    ) -> Result<(), &'static str> {
        let mut queue = self
            .delete_queries
            .lock()
            .map_err(|_| "recording delete query queue unavailable")?;
        queue.push_back(request);
        drop(queue);
        self.notify.notify_one();
        Ok(())
    }

    pub fn next_command(&self) -> Option<QueuedRecordingCommand> {
        self.commands.lock().ok()?.pop_front()
    }

    pub fn next_clip_query(&self) -> Option<RecordingClipQuery> {
        self.clip_queries.lock().ok()?.pop_front()
    }

    pub fn next_playback_query(&self) -> Option<RecordingPlaybackTicketRequest> {
        self.playback_queries.lock().ok()?.pop_front()
    }

    pub fn next_delete_query(&self) -> Option<RecordingDeleteRequest> {
        self.delete_queries.lock().ok()?.pop_front()
    }

    pub fn has_queued_work(&self) -> bool {
        self.commands.lock().is_ok_and(|q| !q.is_empty())
            || self.clip_queries.lock().is_ok_and(|q| !q.is_empty())
            || self.playback_queries.lock().is_ok_and(|q| !q.is_empty())
            || self.delete_queries.lock().is_ok_and(|q| !q.is_empty())
    }

    pub fn expire(&self) -> Vec<(String, PendingRequest)> {
        let now = Instant::now();
        if let Ok(mut internal) = self.internal_pending.lock() {
            internal.retain(|_, deadline| *deadline > now);
        }
        let Ok(mut pending) = self.pending.lock() else {
            return Vec::new();
        };
        let expired_ids: Vec<String> = pending
            .iter()
            .filter(|(_, request)| request.deadline <= now)
            .map(|(request_id, _)| request_id.clone())
            .collect();
        expired_ids
            .into_iter()
            .filter_map(|request_id| {
                pending
                    .remove(&request_id)
                    .map(|request| (request_id, request))
            })
            .collect()
    }

    pub fn active_entity(&self, recording_id: &str) -> Option<String> {
        self.active_entities.lock().ok()?.get(recording_id).cloned()
    }

    pub fn active_recordings_for_entity(&self, entity_id: &str) -> Vec<String> {
        self.active_entities
            .lock()
            .map(|active| {
                active
                    .iter()
                    .filter(|&(_, ent)| ent == entity_id)
                    .map(|(rec_id, _)| rec_id.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn is_recording_active(&self, recording_id: &str) -> bool {
        self.active_entities
            .lock()
            .is_ok_and(|active| active.contains_key(recording_id))
    }

    pub fn remember_active(&self, recording_id: &str, entity_id: &str) {
        if let Ok(mut active) = self.active_entities.lock() {
            active.insert(recording_id.into(), entity_id.into());
        }
    }

    pub fn forget_active(&self, recording_id: &str) {
        if let Ok(mut active) = self.active_entities.lock() {
            active.remove(recording_id);
        }
        self.status_notify.notify_waiters();
    }

    pub fn cache_status(&self, status: RecordingSessionStatus) -> bool {
        let changed = if let Ok(mut statuses) = self.statuses.lock() {
            let changed = statuses
                .get(&status.recording_id)
                .is_none_or(|previous| previous != &status);
            statuses.insert(status.recording_id.clone(), status);
            changed
        } else {
            false
        };
        self.status_notify.notify_waiters();
        changed
    }

    pub fn status_for(&self, recording_id: &str) -> Option<RecordingSessionStatus> {
        self.statuses.lock().ok()?.get(recording_id).cloned()
    }

    pub fn status_snapshot(&self) -> Vec<RecordingSessionStatus> {
        self.statuses
            .lock()
            .map(|statuses| statuses.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Wait up to `timeout` for `recording_id` to reach a terminal state (`Completed` / `Failed`)
    /// or disappear from `active_entities` (including `NotFound` on the internal Stop command).
    /// Holds no `std::sync::MutexGuard` across `.await`.
    pub async fn wait_recording_stopped(
        &self,
        recording_id: &str,
        stop_request_id: &str,
        timeout: Duration,
    ) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let status_notified = self.status_notify.notified();
            let result_notified = self.result_notify.notified();
            tokio::pin!(status_notified);
            tokio::pin!(result_notified);
            status_notified.as_mut().enable();
            result_notified.as_mut().enable();

            let is_terminal = self.status_for(recording_id).is_some_and(|status| {
                matches!(
                    status.state,
                    RecordingSessionState::Completed | RecordingSessionState::Failed
                )
            });
            if is_terminal || !self.is_recording_active(recording_id) {
                self.release_internal(stop_request_id);
                return true;
            }
            if let Some(result) = self.take_internal_result(stop_request_id) {
                if !result.accepted {
                    self.release_internal(stop_request_id);
                    return result.reason_code == Some(RecordingReasonCode::NotFound);
                }
            }

            let now = tokio::time::Instant::now();
            if now >= deadline {
                self.release_internal(stop_request_id);
                return false;
            }
            let remaining = deadline.saturating_duration_since(now);
            tokio::select! {
                _ = status_notified => {}
                _ = result_notified => {}
                _ = tokio::time::sleep(remaining) => {
                    self.release_internal(stop_request_id);
                    return false;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_request_ids_are_unique_and_bounded_by_admission() {
        let state = RecordingState::from_env();
        state
            .admit("request-a", "socket-a", RequestKind::ClipList)
            .unwrap();
        assert!(state
            .admit("request-a", "socket-b", RequestKind::PlaybackTicket)
            .is_err());
        let pending = state.take("request-a").unwrap();
        assert_eq!(pending.socket_id, "socket-a");
        assert_eq!(pending.kind, RequestKind::ClipList);
    }

    #[test]
    fn scheduled_command_retains_generation_guard_until_dispatch() {
        let state = RecordingState::from_env();
        let command = RecordingSessionCommand {
            protocol_version: 1,
            request_id: "start-request".into(),
            action: robo_rover_lib::RecordingSessionAction::Start {
                entity_id: "rover-a".into(),
                relative_directory: "scheduled/a".into(),
            },
        };
        state
            .enqueue_scheduled_command(
                command.clone(),
                ScheduledCommandGuard {
                    group_id: "group-a".into(),
                    generation: 7,
                    consumer_id: "scheduled:group-a:7".into(),
                    planned_end_ms: 100,
                },
            )
            .unwrap();
        let queued = state.next_command().unwrap();
        assert_eq!(queued.command, command);
        let guard = queued.scheduled_guard.unwrap();
        assert_eq!(guard.generation, 7);
        assert!(!guard.is_expired_at(99));
        assert!(guard.is_expired_at(100));
    }

    #[tokio::test]
    async fn internal_admission_and_stop_waiter_wake_on_terminal_status() {
        let state = RecordingState::from_env();
        state.remember_active("rec-1", "rover-kiwi");
        assert_eq!(
            state.active_recordings_for_entity("rover-kiwi"),
            vec!["rec-1".to_string()]
        );
        state.admit_internal("stop-req-1").unwrap();
        assert!(state
            .admit("stop-req-1", "sock-1", RequestKind::Command)
            .is_err());

        let state_clone = state.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            state_clone.forget_active("rec-1");
            state_clone.cache_status(RecordingSessionStatus {
                protocol_version: 1,
                request_id: "start-1".into(),
                recording_id: "rec-1".into(),
                entity_id: "rover-kiwi".into(),
                state: RecordingSessionState::Completed,
                started_at_ms: Some(100),
                duration_ms: 500,
                bytes_written: 1024,
                reason_code: None,
            });
        });

        assert!(
            state
                .wait_recording_stopped("rec-1", "stop-req-1", Duration::from_secs(2))
                .await
        );
        assert!(state.active_recordings_for_entity("rover-kiwi").is_empty());
    }
}
