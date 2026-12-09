use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::Notify;

/// Default bounded wait (`18 s`) for an active cycle clip to drain before stopping Rover (F1).
pub const DEFAULT_CYCLE_DRAIN_TIMEOUT: Duration = Duration::from_secs(18);

const MAX_PENDING_DRAIN_NOTIFICATIONS: usize = 64;

/// Phase 02 integration boundary for awaiting terminal clip completion before stopping Rover (F1).
#[async_trait]
pub trait CycleDrainWaiter: Send + Sync {
    /// Wait up to `timeout` for `(entity_id, cycle_id)` to finish draining.
    ///
    /// Returns `true` if a cycle-done notification arrived, or `false` on timeout.
    async fn wait_cycle_drained(&self, entity_id: &str, cycle_id: &str, timeout: Duration) -> bool;
}

/// Default no-op [`CycleDrainWaiter`] returning immediately (`true`).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopCycleDrainWaiter;

#[async_trait]
impl CycleDrainWaiter for NoopCycleDrainWaiter {
    async fn wait_cycle_drained(
        &self,
        _entity_id: &str,
        _cycle_id: &str,
        _timeout: Duration,
    ) -> bool {
        true
    }
}

/// Out-of-band `tokio::sync::Notify`-backed [`CycleDrainWaiter`] shared between
/// `PowerActorHandle` and `OrchestraPowerCoordinator` so `/cycle-done` never deadlocks
/// behind an in-flight `Wake` in the single-owner actor mailbox.
#[derive(Debug, Default)]
pub struct NotifyCycleDrainWaiter {
    notify: Notify,
    completed: Mutex<VecDeque<(String, String)>>,
}

impl NotifyCycleDrainWaiter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Signal out-of-band that `(entity_id, cycle_id)` finished draining.
    pub fn notify_cycle_done(&self, entity_id: &str, cycle_id: &str) {
        let key = (entity_id.to_string(), cycle_id.to_string());
        {
            let mut guard = self.completed.lock().expect("cycle drain lock poisoned");
            if !guard.contains(&key) {
                if guard.len() >= MAX_PENDING_DRAIN_NOTIFICATIONS {
                    guard.pop_front();
                }
                guard.push_back(key);
            }
        }
        self.notify.notify_waiters();
    }

    /// Clear any unconsumed notification for `(entity_id, cycle_id)`.
    pub fn clear_cycle(&self, entity_id: &str, cycle_id: &str) {
        let mut guard = self.completed.lock().expect("cycle drain lock poisoned");
        guard.retain(|(e, c)| !(e == entity_id && c == cycle_id));
    }

    fn take_completed(&self, entity_id: &str, cycle_id: &str) -> bool {
        let mut guard = self.completed.lock().expect("cycle drain lock poisoned");
        if let Some(pos) = guard
            .iter()
            .position(|(e, c)| e == entity_id && c == cycle_id)
        {
            guard.remove(pos);
            true
        } else {
            false
        }
    }
}

#[async_trait]
impl CycleDrainWaiter for NotifyCycleDrainWaiter {
    async fn wait_cycle_drained(&self, entity_id: &str, cycle_id: &str, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            // Register waiter before checking `completed` so no wakeup is lost.
            notified.as_mut().enable();
            if self.take_completed(entity_id, cycle_id) {
                return true;
            }
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::select! {
                biased;
                _ = &mut notified => {}
                _ = tokio::time::sleep_until(deadline) => {
                    return self.take_completed(entity_id, cycle_id);
                }
            }
        }
    }
}
