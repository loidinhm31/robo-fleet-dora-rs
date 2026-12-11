use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

use robo_rover_lib::{
    types::{TrackingCommand, TrackingState, TrackingTelemetry},
    CameraAction, MetricWindow,
};
use serde_json::{json, Value};

use super::{
    apply_power_mode_update_with, build_pipeline_config, capture_tick_frame,
    handle_camera_action_with, handle_camera_control_with, maybe_reopen_camera_on_tick_with,
    shutdown_worker, CameraDevice, CameraReopenBackoff, PowerModeGate, TelemetrySink,
    VisionSubmissionGate,
};
use crate::vision_worker::VisionWorker;

#[derive(Clone, Default)]
struct FakeCameraCounters {
    open_calls: Arc<AtomicUsize>,
    start_calls: Arc<AtomicUsize>,
    close_calls: Arc<AtomicUsize>,
    grab_calls: Arc<AtomicUsize>,
}

struct FakeCamera {
    counters: FakeCameraCounters,
    fail_start: bool,
}

impl FakeCamera {
    fn new(counters: FakeCameraCounters, fail_start: bool) -> Self {
        Self {
            counters,
            fail_start,
        }
    }

    fn grab(&mut self) -> Result<Option<()>, Box<dyn std::error::Error>> {
        self.counters.grab_calls.fetch_add(1, Ordering::SeqCst);
        Ok(Some(()))
    }
}

impl CameraDevice for FakeCamera {
    fn start_device(&self) -> Result<(), Box<dyn std::error::Error>> {
        self.counters.start_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_start {
            return Err("simulated camera start failure".into());
        }
        Ok(())
    }

    fn close_device(self) -> Result<(), Box<dyn std::error::Error>> {
        self.counters.close_calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[derive(Default)]
struct RecordingTelemetrySink {
    states: Vec<TrackingState>,
}

impl TelemetrySink for RecordingTelemetrySink {
    fn send_tracking_telemetry(
        &mut self,
        telemetry: &TrackingTelemetry,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.states.push(telemetry.state.clone());
        Ok(())
    }
}

struct CaptureHarness {
    counters: FakeCameraCounters,
    power_gate: PowerModeGate,
    reopen_backoff: CameraReopenBackoff,
    camera_opt: Option<FakeCamera>,
    vision_worker: Option<VisionWorker>,
    vision_submission: VisionSubmissionGate,
    last_capture: Option<Instant>,
    sink: RecordingTelemetrySink,
    capture_metrics: MetricWindow,
    now: Instant,
}

impl CaptureHarness {
    fn new() -> Self {
        let counters = FakeCameraCounters::default();
        let config = build_pipeline_config().expect("pipeline config builds without model files");
        let now = Instant::now();
        Self {
            camera_opt: Some(FakeCamera::new(counters.clone(), false)),
            counters,
            power_gate: PowerModeGate::default(),
            reopen_backoff: CameraReopenBackoff::default(),
            vision_worker: Some(VisionWorker::start(config)),
            vision_submission: VisionSubmissionGate::default(),
            last_capture: Some(now),
            sink: RecordingTelemetrySink::default(),
            capture_metrics: MetricWindow::new(Duration::from_secs(60)),
            now,
        }
    }

    fn send_param<F>(&mut self, value: Value, open_camera: F)
    where
        F: FnMut(&str, &str) -> Result<FakeCamera, Box<dyn std::error::Error>>,
    {
        apply_power_mode_update_with(
            "power_mode",
            &value,
            &mut self.power_gate,
            &mut self.camera_opt,
            &mut self.reopen_backoff,
            "webcam",
            "/dev/video0",
            &mut self.vision_worker,
            &mut self.vision_submission,
            &mut self.last_capture,
            &mut self.sink,
            self.now,
            open_camera,
        )
        .unwrap();
    }

    fn camera_action<F>(&mut self, action: CameraAction, open_camera: F)
    where
        F: FnMut(&str, &str) -> Result<FakeCamera, Box<dyn std::error::Error>>,
    {
        handle_camera_action_with(
            action,
            &mut self.power_gate,
            &mut self.camera_opt,
            &mut self.reopen_backoff,
            "webcam",
            "/dev/video0",
            open_camera,
        )
        .unwrap();
    }

    fn camera_control<F>(
        &mut self,
        action: Option<CameraAction>,
        recording_wake: Option<bool>,
        open_camera: F,
    ) where
        F: FnMut(&str, &str) -> Result<FakeCamera, Box<dyn std::error::Error>>,
    {
        handle_camera_control_with(
            action,
            recording_wake,
            &mut self.power_gate,
            &mut self.camera_opt,
            &mut self.reopen_backoff,
            "webcam",
            "/dev/video0",
            self.now,
            open_camera,
        )
        .unwrap();
    }

    fn tick<F>(&mut self, open_camera: F) -> Option<()>
    where
        F: FnMut(&str, &str) -> Result<FakeCamera, Box<dyn std::error::Error>>,
    {
        maybe_reopen_camera_on_tick_with(
            &self.power_gate,
            &mut self.camera_opt,
            &mut self.reopen_backoff,
            "webcam",
            "/dev/video0",
            self.now,
            open_camera,
        );
        capture_tick_frame(
            &self.power_gate,
            &mut self.camera_opt,
            &mut self.capture_metrics,
            |cam| cam.grab(),
        )
        .unwrap()
        .map(|(_, frame)| frame)
    }
}

impl Drop for CaptureHarness {
    fn drop(&mut self) {
        shutdown_worker(&mut self.vision_worker);
    }
}

#[test]
fn enter_light_sleep_closes_camera_shuts_worker_emits_disabled_and_suppresses_tick() {
    let mut h = CaptureHarness::new();
    h.vision_submission
        .apply_tracking_command(&TrackingCommand::EnableDetection { timestamp: 1 });
    assert!(h.vision_submission.should_submit_frames());

    h.send_param(json!("light"), |_, _| {
        unreachable!("light must not open camera")
    });

    assert!(h.power_gate.is_light_sleep());
    assert!(h.camera_opt.is_none());
    assert_eq!(h.counters.close_calls.load(Ordering::SeqCst), 1);
    assert!(h.vision_worker.is_none());
    assert!(!h.vision_submission.should_submit_frames());
    assert!(h.last_capture.is_none());
    assert_eq!(h.sink.states, vec![TrackingState::Disabled]);

    let tick = capture_tick_frame(
        &h.power_gate,
        &mut h.camera_opt,
        &mut h.capture_metrics,
        |cam| cam.grab(),
    )
    .unwrap();
    assert!(tick.is_none());
    assert_eq!(h.counters.grab_calls.load(Ordering::SeqCst), 0);
    assert_eq!(h.capture_metrics.snapshot().drops, 0);

    // Repeated light update is idempotent and does not re-emit telemetry.
    h.send_param(json!("light"), |_, _| {
        unreachable!("repeated light must not open")
    });
    assert_eq!(h.sink.states, vec![TrackingState::Disabled]);
}

#[test]
fn resume_active_mode_respawns_worker_and_reopens_camera_only_if_demanded() {
    let mut h = CaptureHarness::new();

    h.camera_action(CameraAction::Stop, |_, _| {
        unreachable!("stop must not open")
    });
    assert!(h.camera_opt.is_none());

    h.send_param(json!("light"), |_, _| unreachable!("light must not open"));
    assert!(h.vision_worker.is_none());

    // Resuming active with desired_camera_open == false respawns worker without reopening camera.
    let counters = h.counters.clone();
    h.send_param(json!("active"), |_, _| {
        counters.open_calls.fetch_add(1, Ordering::SeqCst);
        Ok(FakeCamera::new(counters.clone(), false))
    });
    assert!(h.vision_worker.is_some());
    assert!(h.camera_opt.is_none());
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 0);

    // Light -> Start demand while sleeping -> Active reopens camera and tick grabs again.
    h.send_param(json!("light"), |_, _| unreachable!("light must not open"));
    h.camera_action(CameraAction::Start, |_, _| {
        unreachable!("deferred while sleeping")
    });
    assert!(h.camera_opt.is_none());

    let counters = h.counters.clone();
    h.send_param(json!("active"), |_, _| {
        counters.open_calls.fetch_add(1, Ordering::SeqCst);
        Ok(FakeCamera::new(counters.clone(), false))
    });
    assert!(h.vision_worker.is_some());
    assert!(h.camera_opt.is_some());
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 1);
    assert_eq!(h.counters.start_calls.load(Ordering::SeqCst), 1);

    let tick = capture_tick_frame(
        &h.power_gate,
        &mut h.camera_opt,
        &mut h.capture_metrics,
        |cam| cam.grab(),
    )
    .unwrap();
    assert!(tick.is_some());
    assert_eq!(h.counters.grab_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn resume_active_mode_camera_reopen_failure_does_not_crash() {
    let mut h = CaptureHarness::new();
    h.send_param(json!("light"), |_, _| unreachable!("light must not open"));

    let counters = h.counters.clone();
    h.send_param(json!("active"), |_, _| {
        counters.open_calls.fetch_add(1, Ordering::SeqCst);
        Err("device busy".into())
    });
    assert!(!h.power_gate.is_light_sleep());
    assert!(h.vision_worker.is_some());
    assert!(h.camera_opt.is_none());
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 1);

    h.send_param(json!("light"), |_, _| unreachable!());
    let counters = h.counters.clone();
    h.send_param(json!("active"), |_, _| {
        Ok(FakeCamera::new(counters.clone(), true))
    });
    assert!(!h.power_gate.is_light_sleep());
    assert!(h.vision_worker.is_some());
    assert!(h.camera_opt.is_none());
    assert_eq!(h.counters.start_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn repeated_active_and_tick_backoff_recover_after_transient_reopen_failure() {
    let mut h = CaptureHarness::new();
    h.send_param(json!("light"), |_, _| unreachable!("light must not open"));

    // Initial active resume hits transient EBUSY.
    let counters = h.counters.clone();
    h.send_param(json!("active"), |_, _| {
        counters.open_calls.fetch_add(1, Ordering::SeqCst);
        Err("EBUSY".into())
    });
    assert!(h.camera_opt.is_none());
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 1);

    // Ticks before the 500ms backoff expires do not hammer open_camera.
    for _ in 0..5 {
        h.now += Duration::from_millis(50);
        assert!(h
            .tick(|_, _| unreachable!("backoff must suppress per-tick open"))
            .is_none());
    }
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 1);

    // At 500ms, tick retries once and backs off to 1s on continued failure.
    h.now += Duration::from_millis(250);
    let counters = h.counters.clone();
    assert!(h
        .tick(|_, _| {
            counters.open_calls.fetch_add(1, Ordering::SeqCst);
            Err("still busy".into())
        })
        .is_none());
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 2);

    // Next 900ms of ticks stay quiet; at 1000ms tick retries and recovers.
    h.now += Duration::from_millis(900);
    assert!(h
        .tick(|_, _| unreachable!("1s backoff still active"))
        .is_none());
    h.now += Duration::from_millis(100);
    let counters = h.counters.clone();
    assert!(h
        .tick(|_, _| {
            counters.open_calls.fetch_add(1, Ordering::SeqCst);
            Ok(FakeCamera::new(counters.clone(), false))
        })
        .is_some());
    assert!(h.camera_opt.is_some());
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 3);
    assert_eq!(h.counters.grab_calls.load(Ordering::SeqCst), 1);

    // Repeated active param update also retries immediately and recovers.
    h.send_param(json!("light"), |_, _| unreachable!("light must not open"));
    let counters = h.counters.clone();
    h.send_param(json!("active"), |_, _| {
        counters.open_calls.fetch_add(1, Ordering::SeqCst);
        Err("EBUSY".into())
    });
    assert!(h.camera_opt.is_none());
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 4);

    let counters = h.counters.clone();
    h.send_param(json!("active"), |_, _| {
        counters.open_calls.fetch_add(1, Ordering::SeqCst);
        Ok(FakeCamera::new(counters.clone(), false))
    });
    assert!(h.camera_opt.is_some());
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 5);

    // Repeated active once camera is already open is a no-op.
    h.send_param(json!("active"), |_, _| {
        unreachable!("already open must not reopen")
    });
}

#[test]
fn failed_reopen_does_not_retry_during_light_sleep_or_when_not_demanded() {
    let mut h = CaptureHarness::new();
    h.send_param(json!("light"), |_, _| unreachable!("light must not open"));

    let counters = h.counters.clone();
    h.send_param(json!("active"), |_, _| {
        counters.open_calls.fetch_add(1, Ordering::SeqCst);
        Err("EBUSY".into())
    });
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 1);

    // Entering light sleep cancels pending reopen backoff; advancing time never retries.
    h.send_param(json!("light"), |_, _| unreachable!("light must not open"));
    h.now += Duration::from_secs(60);
    assert!(h
        .tick(|_, _| unreachable!("light sleep must never retry open"))
        .is_none());

    // Resuming with EBUSY then stopping camera demand clears retry on both tick and repeated active.
    let counters = h.counters.clone();
    h.send_param(json!("active"), |_, _| {
        counters.open_calls.fetch_add(1, Ordering::SeqCst);
        Err("EBUSY".into())
    });
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 2);

    h.camera_action(CameraAction::Stop, |_, _| {
        unreachable!("stop must not open")
    });
    h.now += Duration::from_secs(60);
    assert!(h
        .tick(|_, _| unreachable!("undemanded camera must not retry on tick"))
        .is_none());
    h.send_param(json!("active"), |_, _| {
        unreachable!("undemanded camera must not retry on repeated active")
    });
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 2);
}

#[test]
fn light_sleep_recording_wake_opens_camera_without_vision_worker_and_closes_on_release() {
    let mut h = CaptureHarness::new();
    h.send_param(json!("light"), |_, _| unreachable!("light must not open"));
    assert!(h.camera_opt.is_none());
    assert!(h.vision_worker.is_none());

    // Scheduled recording wakes camera while staying in LightSleep (VisionWorker stays None).
    let counters = h.counters.clone();
    h.camera_control(Some(CameraAction::Start), Some(true), |_, _| {
        counters.open_calls.fetch_add(1, Ordering::SeqCst);
        Ok(FakeCamera::new(counters.clone(), false))
    });
    assert!(h.power_gate.is_light_sleep());
    assert!(h.power_gate.is_recording_wake());
    assert!(h.camera_opt.is_some());
    assert!(h.vision_worker.is_none());
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 1);

    // Tick grabs frames while recording wake is active.
    assert!(h
        .tick(|_, _| unreachable!("already open during recording wake"))
        .is_some());
    assert_eq!(h.counters.grab_calls.load(Ordering::SeqCst), 1);

    // Releasing scheduled recording while browser still demands camera (Start + wake=false)
    // immediately closes hardware while preserving desired_camera_open for future Active wake.
    h.camera_control(Some(CameraAction::Start), Some(false), |_, _| {
        unreachable!("release must close camera")
    });
    assert!(h.power_gate.is_light_sleep());
    assert!(h.power_gate.desired_camera_open());
    assert!(!h.power_gate.is_recording_wake());
    assert!(h.camera_opt.is_none());
    assert_eq!(h.counters.close_calls.load(Ordering::SeqCst), 2);
    assert!(h
        .tick(|_, _| unreachable!("closed again in light sleep"))
        .is_none());

    // Later Wake to Active reopens camera and respawns VisionWorker.
    let counters = h.counters.clone();
    h.send_param(json!("active"), |_, _| {
        counters.open_calls.fetch_add(1, Ordering::SeqCst);
        Ok(FakeCamera::new(counters.clone(), false))
    });
    assert!(!h.power_gate.is_light_sleep());
    assert!(h.vision_worker.is_some());
    assert!(h.camera_opt.is_some());
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 2);
}

#[test]
fn entering_light_sleep_during_active_recording_keeps_camera_open_and_unloads_vision_worker() {
    let mut h = CaptureHarness::new();
    h.vision_submission
        .apply_tracking_command(&TrackingCommand::EnableDetection { timestamp: 1 });

    // Recording wake enabled while Active.
    h.camera_control(Some(CameraAction::Start), Some(true), |_, _| {
        unreachable!("camera already open")
    });

    // Entering LightSleep shuts down VisionWorker & tracking, but keeps camera open for recording.
    h.send_param(json!("light"), |_, _| unreachable!("must not reopen"));
    assert!(h.power_gate.is_light_sleep());
    assert!(h.vision_worker.is_none());
    assert!(!h.vision_submission.should_submit_frames());
    assert_eq!(h.sink.states, vec![TrackingState::Disabled]);
    assert!(h.camera_opt.is_some());
    assert_eq!(h.counters.close_calls.load(Ordering::SeqCst), 0);
    assert!(h.tick(|_, _| unreachable!("camera stays open")).is_some());

    // Once recording releases, camera closes immediately while staying in LightSleep.
    h.camera_control(Some(CameraAction::Stop), Some(false), |_, _| {
        unreachable!("stop must not open")
    });
    assert!(h.camera_opt.is_none());
    assert_eq!(h.counters.close_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn light_sleep_recording_wake_ebusy_retries_on_tick_and_stops_on_release() {
    let mut h = CaptureHarness::new();
    h.send_param(json!("light"), |_, _| unreachable!("light must not open"));

    let counters = h.counters.clone();
    h.camera_control(Some(CameraAction::Start), Some(true), |_, _| {
        counters.open_calls.fetch_add(1, Ordering::SeqCst);
        Err("EBUSY".into())
    });
    assert!(h.camera_opt.is_none());
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 1);

    h.now += Duration::from_millis(500);
    let counters = h.counters.clone();
    assert!(h
        .tick(|_, _| {
            counters.open_calls.fetch_add(1, Ordering::SeqCst);
            Ok(FakeCamera::new(counters.clone(), false))
        })
        .is_some());
    assert!(h.camera_opt.is_some());
    assert_eq!(h.counters.open_calls.load(Ordering::SeqCst), 2);

    // Release closes camera and clears retry state.
    h.camera_control(Some(CameraAction::Start), Some(false), |_, _| {
        unreachable!("release closes")
    });
    assert!(h.camera_opt.is_none());
    h.now += Duration::from_secs(60);
    assert!(h
        .tick(|_, _| unreachable!("no retry after release"))
        .is_none());
}
