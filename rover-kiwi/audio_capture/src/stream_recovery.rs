use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default)]
pub(crate) struct StreamFaultSignal {
    failed: Arc<AtomicBool>,
    error_count: Arc<AtomicU64>,
}

impl StreamFaultSignal {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn record_error(&self) -> bool {
        self.error_count.fetch_add(1, Ordering::Relaxed);
        self.failed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    pub(crate) fn is_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    pub(crate) fn take_error_count(&self) -> u64 {
        self.error_count.swap(0, Ordering::Relaxed)
    }
}

#[derive(Debug, Default)]
pub(crate) struct RebuildBackoff {
    step_index: usize,
    consecutive_failed_rebuilds: u32,
    unavailable_logged: bool,
    next_attempt: Option<Instant>,
    healthy_since: Option<Instant>,
}

impl RebuildBackoff {
    pub(crate) const BACKOFF_SECS: [u64; 6] = [1, 2, 4, 8, 16, 30];
    pub(crate) const UNAVAILABLE_AFTER_FAILURES: u32 = 5;
    pub(crate) const HEALTHY_RESET_DURATION: Duration = Duration::from_secs(5);

    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn next_delay(&mut self) -> Duration {
        let delay = Duration::from_secs(Self::BACKOFF_SECS[self.step_index]);
        self.step_index = (self.step_index + 1).min(Self::BACKOFF_SECS.len() - 1);
        delay
    }

    pub(crate) fn schedule_after_fault(&mut self, now: Instant) {
        self.healthy_since = None;
        if self.next_attempt.is_none() {
            let delay = self.next_delay();
            self.next_attempt = Some(now + delay);
        }
    }

    pub(crate) fn on_rebuild_failure(&mut self, now: Instant) -> (bool, Duration) {
        self.healthy_since = None;
        let delay = self.next_delay();
        self.consecutive_failed_rebuilds = self.consecutive_failed_rebuilds.saturating_add(1);
        self.next_attempt = Some(now + delay);
        let became_unavailable = if self.consecutive_failed_rebuilds
            >= Self::UNAVAILABLE_AFTER_FAILURES
            && !self.unavailable_logged
        {
            self.unavailable_logged = true;
            true
        } else {
            false
        };
        (became_unavailable, delay)
    }

    pub(crate) fn on_stream_opened(&mut self, now: Instant) {
        self.next_attempt = None;
        self.healthy_since = Some(now);
    }

    pub(crate) fn observe_healthy(&mut self, now: Instant) {
        if self.healthy_since.is_some_and(|since| {
            now.saturating_duration_since(since) >= Self::HEALTHY_RESET_DURATION
        }) {
            self.step_index = 0;
            self.consecutive_failed_rebuilds = 0;
            self.unavailable_logged = false;
            self.healthy_since = None;
        }
    }

    pub(crate) fn is_due(&self, now: Instant) -> bool {
        self.next_attempt.is_some_and(|at| now >= at)
    }

    pub(crate) fn cancel(&mut self) {
        self.next_attempt = None;
        self.healthy_since = None;
        self.step_index = 0;
        self.consecutive_failed_rebuilds = 0;
        self.unavailable_logged = false;
    }
}

#[derive(Debug)]
pub(crate) struct ErrorSummaryLimiter {
    window: Duration,
    pending_errors: u64,
    last_emitted: Option<Instant>,
}

impl ErrorSummaryLimiter {
    pub(crate) fn new(window: Duration) -> Self {
        Self {
            window,
            pending_errors: 0,
            last_emitted: None,
        }
    }

    pub(crate) fn record_first_fault(&mut self, total_errors: u64, now: Instant) {
        self.record(total_errors.saturating_sub(1));
        if self
            .last_emitted
            .is_none_or(|last| now.saturating_duration_since(last) >= self.window)
        {
            self.last_emitted = Some(now);
        }
    }

    pub(crate) fn record(&mut self, count: u64) {
        self.pending_errors = self.pending_errors.saturating_add(count);
    }

    pub(crate) fn take_due(&mut self, now: Instant) -> Option<u64> {
        if self.pending_errors == 0 {
            return None;
        }
        if self
            .last_emitted
            .is_none_or(|last| now.saturating_duration_since(last) >= self.window)
        {
            self.last_emitted = Some(now);
            Some(std::mem::take(&mut self.pending_errors))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_due_after(backoff: &RebuildBackoff, base: Instant, expected_secs: u64) {
        let just_before = base + Duration::from_secs(expected_secs) - Duration::from_millis(1);
        let exact = base + Duration::from_secs(expected_secs);
        assert!(
            !backoff.is_due(just_before),
            "expected not due before {expected_secs}s"
        );
        assert!(backoff.is_due(exact), "expected due at {expected_secs}s");
    }

    #[test]
    fn fault_signal_logs_once_and_counts_all_errors() {
        let signal = StreamFaultSignal::new();
        let cb_clone = signal.clone();

        assert!(!signal.is_failed());
        assert!(cb_clone.record_error());
        for _ in 0..100 {
            assert!(!cb_clone.record_error());
        }

        assert!(signal.is_failed());
        assert_eq!(signal.take_error_count(), 101);
        assert_eq!(signal.take_error_count(), 0);

        let isolated = StreamFaultSignal::new();
        assert!(!isolated.is_failed());
        assert_eq!(isolated.take_error_count(), 0);
    }

    #[test]
    fn rebuild_backoff_startup_failures_follow_table_and_warn_once_at_five() {
        let mut backoff = RebuildBackoff::new();
        let mut t = Instant::now();
        let expected_delays = [1, 2, 4, 8, 16, 30, 30];

        for (idx, &secs) in expected_delays.iter().enumerate() {
            let (became_unavailable, delay) = backoff.on_rebuild_failure(t);
            assert_eq!(delay, Duration::from_secs(secs));
            assert_eq!(
                became_unavailable,
                idx + 1 == 5,
                "unexpected unavailable flag at failure #{}",
                idx + 1
            );
            assert_due_after(&backoff, t, secs);
            t += Duration::from_secs(secs);
        }
    }

    #[test]
    fn rebuild_backoff_post_fault_sequence_matches_table_and_warns_at_five() {
        let mut backoff = RebuildBackoff::new();
        let mut t = Instant::now();

        backoff.schedule_after_fault(t);
        assert_due_after(&backoff, t, 1);
        t += Duration::from_secs(1);

        let expected_rebuild_delays = [2, 4, 8, 16, 30, 30];
        for (idx, &secs) in expected_rebuild_delays.iter().enumerate() {
            let (became_unavailable, delay) = backoff.on_rebuild_failure(t);
            assert_eq!(delay, Duration::from_secs(secs));
            assert_eq!(
                became_unavailable,
                idx + 1 == 5,
                "unexpected unavailable flag at rebuild failure #{}",
                idx + 1
            );
            assert_due_after(&backoff, t, secs);
            t += Duration::from_secs(secs);
        }
    }

    #[test]
    fn rebuild_backoff_resets_only_after_five_seconds_of_healthy_capture() {
        let mut backoff = RebuildBackoff::new();
        let mut t = Instant::now();

        backoff.schedule_after_fault(t);
        assert_due_after(&backoff, t, 1);
        t += Duration::from_secs(1);

        backoff.on_stream_opened(t);
        assert!(!backoff.is_due(t));
        backoff.observe_healthy(t + Duration::from_millis(4900));
        t += Duration::from_millis(4900);

        backoff.schedule_after_fault(t);
        assert_due_after(&backoff, t, 2);
        t += Duration::from_secs(2);

        backoff.on_stream_opened(t);
        backoff.observe_healthy(t + Duration::from_millis(4900));
        t += Duration::from_millis(4900);

        backoff.schedule_after_fault(t);
        assert_due_after(&backoff, t, 4);
        t += Duration::from_secs(4);

        backoff.on_stream_opened(t);
        backoff.observe_healthy(t + Duration::from_secs(5));
        t += Duration::from_secs(5);

        backoff.schedule_after_fault(t);
        assert_due_after(&backoff, t, 1);
        t += Duration::from_secs(1);

        // Unavailable alert is re-armed after a sustained healthy reset.
        for failure in 1..=5 {
            let (became_unavailable, _) = backoff.on_rebuild_failure(t);
            assert_eq!(became_unavailable, failure == 5);
            t += Duration::from_secs(30);
        }
    }

    #[test]
    fn rebuild_backoff_cancel_clears_pending_and_resets_state() {
        let mut backoff = RebuildBackoff::new();
        let t = Instant::now();

        for _ in 0..5 {
            backoff.on_rebuild_failure(t);
        }
        assert!(backoff.is_due(t + Duration::from_secs(30)));

        backoff.cancel();
        assert!(!backoff.is_due(t + Duration::from_secs(300)));

        backoff.schedule_after_fault(t);
        assert_due_after(&backoff, t, 1);
        for failure in 1..=5 {
            let (became_unavailable, _) = backoff.on_rebuild_failure(t);
            assert_eq!(became_unavailable, failure == 5);
        }
    }

    #[test]
    fn error_summary_limiter_seeds_first_fault_and_rate_limits_summaries() {
        let mut limiter = ErrorSummaryLimiter::new(Duration::from_secs(5));
        let t0 = Instant::now();

        limiter.record_first_fault(1, t0);
        assert_eq!(limiter.take_due(t0 + Duration::from_millis(50)), None);
        assert_eq!(limiter.take_due(t0 + Duration::from_secs(5)), None);

        let t1 = t0 + Duration::from_secs(10);
        limiter.record_first_fault(50, t1);
        assert_eq!(limiter.take_due(t1 + Duration::from_millis(50)), None);
        assert_eq!(limiter.take_due(t1 + Duration::from_millis(4999)), None);
        assert_eq!(limiter.take_due(t1 + Duration::from_secs(5)), Some(49));
        assert_eq!(limiter.take_due(t1 + Duration::from_secs(5)), None);

        limiter.record(12);
        limiter.record(8);
        assert_eq!(limiter.take_due(t1 + Duration::from_secs(9)), None);
        assert_eq!(limiter.take_due(t1 + Duration::from_secs(10)), Some(20));
        assert_eq!(limiter.take_due(t1 + Duration::from_secs(11)), None);
    }
}
