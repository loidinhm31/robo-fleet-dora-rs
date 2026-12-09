use crate::recording_schedule_feedback_spool::{RecordingScheduleFeedbackSpool, SpoolEntry};
use crate::recording_schedule_queues::RecordingScheduleState;
use crate::{enqueue_recording_demand, unix_now_ms, SharedState, QUEUE_DRAIN_BATCH_LIMIT};
use robo_rover_lib::types::{
    RecordingClipQuery, RecordingDeleteRequest, RecordingPlaybackTicketRequest,
    RecordingSessionCommand,
};
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Notify;

pub(crate) enum RecordingDoraMessage {
    SessionCommand(RecordingSessionCommand),
    ClipQuery(RecordingClipQuery),
    PlaybackQuery(RecordingPlaybackTicketRequest),
    DeleteQuery(RecordingDeleteRequest),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScheduleOutputKind {
    Command,
    Query,
    Feedback,
}

pub(crate) trait ScheduleFeedbackSpool: Send + Sync {
    fn notifier(&self) -> Arc<Notify>;
    fn take_dirty(&self) -> bool;
    fn mark_dirty(&self);
    fn next(&self) -> impl Future<Output = Result<Option<SpoolEntry>, String>> + Send;
    fn acknowledge(&self, id: &str) -> impl Future<Output = Result<(), String>> + Send;
}

impl ScheduleFeedbackSpool for RecordingScheduleFeedbackSpool {
    fn notifier(&self) -> Arc<Notify> {
        RecordingScheduleFeedbackSpool::notifier(self)
    }

    fn take_dirty(&self) -> bool {
        RecordingScheduleFeedbackSpool::take_dirty(self)
    }

    fn mark_dirty(&self) {
        RecordingScheduleFeedbackSpool::mark_dirty(self)
    }

    async fn next(&self) -> Result<Option<SpoolEntry>, String> {
        RecordingScheduleFeedbackSpool::next(self)
            .await
            .map_err(|error| error.to_string())
    }

    async fn acknowledge(&self, id: &str) -> Result<(), String> {
        RecordingScheduleFeedbackSpool::acknowledge(self, id)
            .await
            .map_err(|error| error.to_string())
    }
}

fn expire_schedule_requests(schedule: &RecordingScheduleState) {
    for (request_id, pending) in schedule.expire() {
        tracing::warn!(
            request_id,
            socket_id = pending.socket_id,
            kind = ?pending.kind,
            "recording schedule request timed out"
        );
    }
}

pub(crate) async fn run_recording_processor_loop<F>(shared_state: SharedState, mut deliver: F)
where
    F: FnMut(RecordingDoraMessage),
{
    let recording_notify = shared_state.recording.notifier();
    loop {
        let mut drained = 0usize;
        while drained < QUEUE_DRAIN_BATCH_LIMIT {
            if let Some(queued) = shared_state.recording.next_command() {
                drained += 1;
                if let Some(guard) = queued.scheduled_guard.as_ref() {
                    let current = shared_state
                        .scheduled_coordinator
                        .lock()
                        .map(|coordinator| {
                            coordinator.has_current_scheduled_start(
                                &guard.group_id,
                                guard.generation,
                                &queued.command.request_id,
                            )
                        })
                        .unwrap_or(false);
                    if !current || guard.is_expired_at(unix_now_ms()) {
                        let _ =
                            enqueue_recording_demand(&shared_state, "", &guard.consumer_id, false);
                        tracing::info!(
                            group_id = guard.group_id,
                            generation = guard.generation,
                            "discarded stale scheduled recorder command"
                        );
                        continue;
                    }
                }
                deliver(RecordingDoraMessage::SessionCommand(queued.command));
                continue;
            }
            if let Some(query) = shared_state.recording.next_clip_query() {
                drained += 1;
                deliver(RecordingDoraMessage::ClipQuery(query));
                continue;
            }
            if let Some(request) = shared_state.recording.next_playback_query() {
                drained += 1;
                deliver(RecordingDoraMessage::PlaybackQuery(request));
                continue;
            }
            if let Some(request) = shared_state.recording.next_delete_query() {
                drained += 1;
                deliver(RecordingDoraMessage::DeleteQuery(request));
                continue;
            }
            break;
        }
        if drained == QUEUE_DRAIN_BATCH_LIMIT || shared_state.recording.has_queued_work() {
            tokio::task::yield_now().await;
        } else {
            recording_notify.notified().await;
        }
    }
}

pub(crate) async fn run_schedule_processor_loop<S, F>(
    schedule: RecordingScheduleState,
    spool: S,
    expire_period: Duration,
    mut deliver: F,
) where
    S: ScheduleFeedbackSpool,
    F: FnMut(ScheduleOutputKind, Vec<u8>) -> Result<(), String>,
{
    let schedule_notify = schedule.notifier();
    let spool_notify = spool.notifier();
    let mut expire_interval = tokio::time::interval(expire_period);
    expire_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut pending_feedback: Option<SpoolEntry> = None;
    let mut prefer_feedback = true;
    loop {
        let mut drained = 0usize;
        let mut needs_retry_delay = false;
        while drained < QUEUE_DRAIN_BATCH_LIMIT {
            let mut feedback = if let Some(feedback) = pending_feedback.take() {
                Some(feedback)
            } else if spool.take_dirty() {
                match spool.next().await {
                    Ok(Some(entry)) => {
                        // Keep dirty set until Mongo returns Ok(None) so multi-item backlogs drain cleanly.
                        spool.mark_dirty();
                        Some(entry)
                    }
                    Ok(None) => None,
                    Err(error) => {
                        spool.mark_dirty();
                        tracing::error!(%error, "recording scheduler feedback spool unavailable; pausing schedule delivery");
                        needs_retry_delay = true;
                        break;
                    }
                }
            } else {
                None
            };
            let request = if prefer_feedback && feedback.is_some() {
                None
            } else {
                schedule
                    .next_command()
                    .and_then(|value| serde_json::to_vec(&value).ok())
                    .map(|bytes| (ScheduleOutputKind::Command, bytes, false))
                    .or_else(|| {
                        schedule
                            .next_query()
                            .and_then(|value| serde_json::to_vec(&value).ok())
                            .map(|bytes| (ScheduleOutputKind::Query, bytes, false))
                    })
            };
            let next = if let Some(value) = feedback
                .as_ref()
                .filter(|_| prefer_feedback || request.is_none())
            {
                serde_json::to_vec(&value.feedback)
                    .ok()
                    .map(|bytes| (ScheduleOutputKind::Feedback, bytes, true))
            } else {
                if feedback.is_some() {
                    pending_feedback = feedback.take();
                }
                request
            };
            let Some((kind, bytes, is_feedback)) = next else {
                if feedback.is_some() {
                    // Serialization of a typed protocol value should not fail. Retain
                    // it defensively rather than silently losing terminal feedback.
                    pending_feedback = feedback;
                    needs_retry_delay = true;
                }
                break;
            };
            drained += 1;
            match deliver(kind, bytes) {
                Ok(()) => {
                    if is_feedback {
                        let Some(feedback) = feedback.take() else {
                            unreachable!("feedback output requires a spool entry")
                        };
                        if let Err(error) = spool.acknowledge(&feedback.id).await {
                            tracing::warn!(%error, "scheduler feedback delivered but spool acknowledgement failed");
                            pending_feedback = Some(feedback);
                            needs_retry_delay = true;
                            break;
                        }
                    }
                    prefer_feedback = !is_feedback;
                }
                Err(error) => {
                    tracing::warn!(%error, "failed to forward recording schedule message");
                    if is_feedback {
                        pending_feedback = feedback;
                        needs_retry_delay = true;
                        break;
                    }
                }
            }
        }
        if needs_retry_delay {
            let retry_sleep = tokio::time::sleep(Duration::from_millis(100));
            tokio::pin!(retry_sleep);
            loop {
                tokio::select! {
                    _ = expire_interval.tick() => {
                        expire_schedule_requests(&schedule);
                    }
                    _ = &mut retry_sleep => break,
                }
            }
            continue;
        }
        if drained == QUEUE_DRAIN_BATCH_LIMIT
            || schedule.queue_depth() > 0
            || pending_feedback.is_some()
        {
            tokio::task::yield_now().await;
            continue;
        }
        tokio::select! {
            _ = schedule_notify.notified() => {}
            _ = spool_notify.notified() => {}
            _ = expire_interval.tick() => {
                expire_schedule_requests(&schedule);
            }
        }
    }
}
