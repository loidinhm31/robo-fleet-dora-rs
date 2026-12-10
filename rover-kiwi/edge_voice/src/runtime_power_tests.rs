use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc, Arc, Mutex,
};
use std::time::{Duration, Instant};

use dora_node_api::MetadataParameters;
use eyre::Result;
use robo_rover_lib::{
    TtsCommand, TtsCommandResult, TtsPriority, TtsResultState, TtsRuntimeConfig, VoiceReasonCode,
    VoiceState, VoiceStatus,
};
use serde_json::Value;

use super::{
    apply_power_mode_with_timeout, start_active_command, RuntimeState, SpawnedWorker,
    VoiceOutputSink, WorkerSupervisor, INPUT_POLL_CEILING, WORKER_STOP_DRAIN_TIMEOUT,
};
use crate::config::{DeploymentConfig, DEFAULT_QUEUE_CAPACITY};
use crate::power_mode::{NodePowerMode, IDLE_UNLOADED_POLL_CEILING};
use crate::worker;

#[derive(Default)]
struct RecordingVoiceSink {
    statuses: Vec<VoiceStatus>,
    command_results: Vec<TtsCommandResult>,
    synthesis_states: Vec<TtsCommandResult>,
    metrics: Vec<Value>,
}

impl VoiceOutputSink for RecordingVoiceSink {
    fn send_voice_status(&mut self, status: VoiceStatus) -> Result<()> {
        self.statuses.push(status);
        Ok(())
    }

    fn send_tts_command_result(&mut self, result: TtsCommandResult) -> Result<()> {
        self.command_results.push(result);
        Ok(())
    }

    fn send_tts_synthesis_state(&mut self, result: TtsCommandResult) -> Result<()> {
        self.synthesis_states.push(result);
        Ok(())
    }

    fn send_tts_audio(&mut self, _metadata: MetadataParameters, _samples: Vec<f32>) -> Result<()> {
        Ok(())
    }

    fn send_metric(&mut self, value: Value) -> Result<()> {
        self.metrics.push(value);
        Ok(())
    }
}

struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn test_deployment() -> DeploymentConfig {
    DeploymentConfig {
        entity_id: "rover-kiwi".to_string(),
        model_dir: "unused".into(),
        num_threads: 1,
        queue_capacity: DEFAULT_QUEUE_CAPACITY,
        debug: false,
        default_runtime: TtsRuntimeConfig::default(),
    }
}

fn tts_command(id: &str, text: &str) -> TtsCommand {
    TtsCommand {
        command_id: id.to_string(),
        text: text.to_string(),
        timestamp: 1,
        priority: TtsPriority::Normal,
    }
}

fn stop_and_join(supervisor: &mut WorkerSupervisor) {
    if let Some(SpawnedWorker { handle, rx, join }) = supervisor.active.take() {
        handle.stop();
        let _ = rx.recv_timeout(Duration::from_secs(2));
        join.join().unwrap();
    }
    if let Some(join) = supervisor.exiting.take() {
        join.join().unwrap();
    }
}

struct ActiveEngineGuard {
    active_engines: Arc<AtomicUsize>,
    dropped: Arc<AtomicBool>,
}

impl ActiveEngineGuard {
    fn acquire(
        active_engines: Arc<AtomicUsize>,
        max_concurrent: &AtomicUsize,
        dropped: Arc<AtomicBool>,
    ) -> Self {
        let current = active_engines.fetch_add(1, Ordering::SeqCst) + 1;
        max_concurrent.fetch_max(current, Ordering::SeqCst);
        Self {
            active_engines,
            dropped,
        }
    }
}

impl Drop for ActiveEngineGuard {
    fn drop(&mut self) {
        self.active_engines.fetch_sub(1, Ordering::SeqCst);
        self.dropped.store(true, Ordering::SeqCst);
    }
}

#[test]
fn apply_power_mode_light_rejects_active_and_queued_tts_drops_worker_and_reports_unavailable() {
    let active_id = uuid::Uuid::new_v4().to_string();
    let queued_1 = uuid::Uuid::new_v4().to_string();
    let queued_2 = uuid::Uuid::new_v4().to_string();
    let deployment = test_deployment();
    let mut runtime = RuntimeState::new(deployment.clone());
    runtime.ready = true;
    start_active_command(
        &mut runtime,
        active_id.clone(),
        1,
        TtsRuntimeConfig::default(),
    );
    runtime.queue.enqueue(tts_command(&queued_1, "first"));
    runtime.queue.enqueue(tts_command(&queued_2, "second"));

    let dropped = Arc::new(AtomicBool::new(false));
    let mut supervisor = WorkerSupervisor {
        active: Some(SpawnedWorker::from_parts(worker::spawn_with_engine(
            DropFlag(dropped.clone()),
            |_, _, _, _| {},
        ))),
        ..Default::default()
    };
    let handle_probe = supervisor.active_handle().unwrap().clone();
    let mut sink = RecordingVoiceSink::default();

    apply_power_mode_with_timeout(
        NodePowerMode::LightSleep,
        &deployment,
        &mut sink,
        &mut runtime,
        &mut supervisor,
        WORKER_STOP_DRAIN_TIMEOUT,
        |_| unreachable!("light sleep must not spawn worker"),
    )
    .unwrap();

    assert!(supervisor.active.is_none());
    assert!(supervisor.exiting.is_none());
    assert!(dropped.load(Ordering::SeqCst));
    assert_eq!(
        handle_probe.cancel_state(),
        (true, Some(VoiceReasonCode::Cancelled))
    );
    assert!(runtime.power_light_sleep);
    assert!(!runtime.ready);
    assert_eq!(runtime.queue.len(), 0);
    assert!(runtime.active_command_id.is_none());
    assert_eq!(
        runtime.input_timeout(supervisor.has_active_or_pending()),
        IDLE_UNLOADED_POLL_CEILING
    );

    assert_eq!(sink.synthesis_states.len(), 1);
    assert_eq!(sink.synthesis_states[0].command_id, active_id);
    assert_eq!(sink.synthesis_states[0].state, TtsResultState::Rejected);
    assert_eq!(
        sink.synthesis_states[0].reason_code,
        Some(VoiceReasonCode::VoiceNotReady)
    );
    assert_eq!(
        sink.synthesis_states[0].detail.as_deref(),
        Some("light_sleep")
    );

    let rejected_ids: Vec<&str> = sink
        .command_results
        .iter()
        .map(|r| r.command_id.as_str())
        .collect();
    assert_eq!(
        rejected_ids,
        vec![active_id.as_str(), queued_1.as_str(), queued_2.as_str()]
    );
    for result in &sink.command_results {
        assert_eq!(result.state, TtsResultState::Rejected);
        assert_eq!(result.reason_code, Some(VoiceReasonCode::VoiceNotReady));
        assert_eq!(result.detail.as_deref(), Some("light_sleep"));
    }

    assert_eq!(sink.statuses.len(), 1);
    assert_eq!(sink.statuses[0].state, VoiceState::Unavailable);
    assert_eq!(
        sink.statuses[0].reason_code,
        Some(VoiceReasonCode::VoiceNotReady)
    );
    assert_eq!(sink.statuses[0].detail.as_deref(), Some("light_sleep"));
}

#[test]
fn apply_power_mode_active_reports_loading_and_respawns_worker() {
    let deployment = test_deployment();
    let mut runtime = RuntimeState::new(deployment.clone());
    runtime.set_unavailable("light_sleep", true);
    let mut supervisor = WorkerSupervisor::default();
    let mut sink = RecordingVoiceSink::default();
    let spawn_count = Arc::new(AtomicUsize::new(0));

    apply_power_mode_with_timeout(
        NodePowerMode::Active,
        &deployment,
        &mut sink,
        &mut runtime,
        &mut supervisor,
        WORKER_STOP_DRAIN_TIMEOUT,
        |_| {
            spawn_count.fetch_add(1, Ordering::SeqCst);
            SpawnedWorker::from_parts(worker::spawn_with_engine((), |_, _, _, _| {}))
        },
    )
    .unwrap();

    assert_eq!(spawn_count.load(Ordering::SeqCst), 1);
    assert!(supervisor.active.is_some());
    assert!(!runtime.power_light_sleep);
    assert!(runtime.unavailable_detail.is_none());
    assert_eq!(sink.statuses.len(), 1);
    assert_eq!(sink.statuses[0].state, VoiceState::Loading);
    assert_eq!(sink.statuses[0].reason_code, None);
    assert_eq!(sink.statuses[0].detail, None);

    stop_and_join(&mut supervisor);
}

#[test]
fn apply_power_mode_repeated_same_mode_is_harmless_and_cycle_clip_wakes() {
    let deployment = test_deployment();
    let mut runtime = RuntimeState::new(deployment.clone());
    runtime.set_unavailable("light_sleep", true);
    let mut supervisor = WorkerSupervisor::default();
    let mut sink = RecordingVoiceSink::default();

    // Repeated LightSleep while already sleeping with no worker is a no-op.
    apply_power_mode_with_timeout(
        NodePowerMode::LightSleep,
        &deployment,
        &mut sink,
        &mut runtime,
        &mut supervisor,
        WORKER_STOP_DRAIN_TIMEOUT,
        |_| unreachable!("repeated light sleep must not spawn"),
    )
    .unwrap();
    assert!(sink.statuses.is_empty());
    assert!(sink.command_results.is_empty());

    // Booted in cycle_clip (worker=None, unavailable_detail="cycle_clip"): Active wakes and spawns.
    runtime.set_unavailable("cycle_clip", false);
    let spawn_count = Arc::new(AtomicUsize::new(0));
    apply_power_mode_with_timeout(
        NodePowerMode::Active,
        &deployment,
        &mut sink,
        &mut runtime,
        &mut supervisor,
        WORKER_STOP_DRAIN_TIMEOUT,
        |_| {
            spawn_count.fetch_add(1, Ordering::SeqCst);
            SpawnedWorker::from_parts(worker::spawn_with_engine((), |_, _, _, _| {}))
        },
    )
    .unwrap();
    assert_eq!(spawn_count.load(Ordering::SeqCst), 1);
    assert_eq!(sink.statuses.len(), 1);
    assert_eq!(sink.statuses[0].state, VoiceState::Loading);

    // Repeated Active while worker is present and not unavailable is a no-op.
    apply_power_mode_with_timeout(
        NodePowerMode::Active,
        &deployment,
        &mut sink,
        &mut runtime,
        &mut supervisor,
        WORKER_STOP_DRAIN_TIMEOUT,
        |_| {
            spawn_count.fetch_add(1, Ordering::SeqCst);
            unreachable!("repeated active must not respawn");
        },
    )
    .unwrap();
    assert_eq!(spawn_count.load(Ordering::SeqCst), 1);
    assert_eq!(sink.statuses.len(), 1);

    stop_and_join(&mut supervisor);
}

#[test]
fn light_to_active_bounce_defers_respawn_until_exiting_worker_finishes() {
    let deployment = test_deployment();
    let mut runtime = RuntimeState::new(deployment.clone());
    runtime.ready = true;
    let mut sink = RecordingVoiceSink::default();

    let active_engines = Arc::new(AtomicUsize::new(0));
    let max_concurrent = Arc::new(AtomicUsize::new(0));
    let first_dropped = Arc::new(AtomicBool::new(false));
    let second_dropped = Arc::new(AtomicBool::new(false));
    let (started_tx, started_rx) = mpsc::sync_channel::<()>(1);
    let (release_tx, release_rx) = mpsc::sync_channel::<()>(1);
    let release_rx = Arc::new(Mutex::new(release_rx));

    let first_engine = ActiveEngineGuard::acquire(
        Arc::clone(&active_engines),
        &max_concurrent,
        Arc::clone(&first_dropped),
    );
    let mut supervisor = WorkerSupervisor {
        active: Some(SpawnedWorker::from_parts(worker::spawn_with_engine(
            first_engine,
            move |_, _, _, _| {
                let _ = started_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
            },
        ))),
        ..Default::default()
    };

    // Put the first worker into a blocking synthesis step so drain times out.
    supervisor
        .active_handle()
        .unwrap()
        .synthesize(
            tts_command("cmd-1", "blocking"),
            TtsRuntimeConfig::default(),
            1,
        )
        .unwrap();
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();

    let drain_bound = Duration::from_millis(30);
    let started_light = Instant::now();
    apply_power_mode_with_timeout(
        NodePowerMode::LightSleep,
        &deployment,
        &mut sink,
        &mut runtime,
        &mut supervisor,
        drain_bound,
        |_| unreachable!("light sleep must not spawn"),
    )
    .unwrap();
    assert!(started_light.elapsed() < Duration::from_millis(500));
    assert!(supervisor.active.is_none());
    assert!(supervisor.exiting.is_some());
    assert!(!first_dropped.load(Ordering::SeqCst));

    // Bounce immediately back to Active while old worker is still alive.
    let spawn_count = Arc::new(AtomicUsize::new(0));
    let spawn_worker = {
        let spawn_count = Arc::clone(&spawn_count);
        let active_engines = Arc::clone(&active_engines);
        let max_concurrent = Arc::clone(&max_concurrent);
        let second_dropped = Arc::clone(&second_dropped);
        move || {
            spawn_count.fetch_add(1, Ordering::SeqCst);
            let engine = ActiveEngineGuard::acquire(
                Arc::clone(&active_engines),
                &max_concurrent,
                Arc::clone(&second_dropped),
            );
            SpawnedWorker::from_parts(worker::spawn_with_engine(engine, |_, _, _, _| {}))
        }
    };

    apply_power_mode_with_timeout(
        NodePowerMode::Active,
        &deployment,
        &mut sink,
        &mut runtime,
        &mut supervisor,
        drain_bound,
        |_| spawn_worker(),
    )
    .unwrap();
    assert_eq!(spawn_count.load(Ordering::SeqCst), 0);
    assert!(supervisor.pending_respawn);
    assert!(supervisor.active.is_none());
    assert!(supervisor.exiting.is_some());
    assert_eq!(
        runtime.input_timeout(supervisor.has_active_or_pending()),
        INPUT_POLL_CEILING
    );
    assert_eq!(sink.statuses.last().unwrap().state, VoiceState::Loading);

    // Polling before old worker exits keeps respawn deferred; repeated Active stays idempotent.
    supervisor.poll_deferred_respawn_with(&deployment, &mut runtime, |_| spawn_worker());
    let loading_count_before = sink.statuses.len();
    apply_power_mode_with_timeout(
        NodePowerMode::Active,
        &deployment,
        &mut sink,
        &mut runtime,
        &mut supervisor,
        drain_bound,
        |_| spawn_worker(),
    )
    .unwrap();
    assert_eq!(spawn_count.load(Ordering::SeqCst), 0);
    assert_eq!(sink.statuses.len(), loading_count_before);

    // Unblock old worker; deferred respawn runs only after old engine drops and thread exits.
    release_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while supervisor.active.is_none() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for deferred respawn after old worker exit"
        );
        supervisor.poll_deferred_respawn_with(&deployment, &mut runtime, |_| spawn_worker());
        std::thread::sleep(Duration::from_millis(5));
    }

    assert!(first_dropped.load(Ordering::SeqCst));
    assert!(supervisor.exiting.is_none());
    assert!(!supervisor.pending_respawn);
    assert_eq!(spawn_count.load(Ordering::SeqCst), 1);
    assert_eq!(max_concurrent.load(Ordering::SeqCst), 1);

    stop_and_join(&mut supervisor);
    assert!(second_dropped.load(Ordering::SeqCst));
}

#[test]
fn new_light_sleep_cancels_deferred_respawn_while_old_worker_exits() {
    let deployment = test_deployment();
    let mut runtime = RuntimeState::new(deployment.clone());
    runtime.ready = true;
    let mut sink = RecordingVoiceSink::default();

    let first_dropped = Arc::new(AtomicBool::new(false));
    let (started_tx, started_rx) = mpsc::sync_channel::<()>(1);
    let (release_tx, release_rx) = mpsc::sync_channel::<()>(1);
    let release_rx = Arc::new(Mutex::new(release_rx));

    let mut supervisor = WorkerSupervisor {
        active: Some(SpawnedWorker::from_parts(worker::spawn_with_engine(
            DropFlag(Arc::clone(&first_dropped)),
            move |_, _, _, _| {
                let _ = started_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
            },
        ))),
        ..Default::default()
    };

    supervisor
        .active_handle()
        .unwrap()
        .synthesize(
            tts_command("cmd-1", "blocking"),
            TtsRuntimeConfig::default(),
            1,
        )
        .unwrap();
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();

    let drain_bound = Duration::from_millis(30);
    apply_power_mode_with_timeout(
        NodePowerMode::LightSleep,
        &deployment,
        &mut sink,
        &mut runtime,
        &mut supervisor,
        drain_bound,
        |_| unreachable!("light sleep must not spawn"),
    )
    .unwrap();
    assert!(supervisor.exiting.is_some());

    // Bounce to Active -> deferred respawn armed.
    apply_power_mode_with_timeout(
        NodePowerMode::Active,
        &deployment,
        &mut sink,
        &mut runtime,
        &mut supervisor,
        drain_bound,
        |_| unreachable!("active must defer while old worker is exiting"),
    )
    .unwrap();
    assert!(supervisor.pending_respawn);
    assert!(!runtime.power_light_sleep);

    // New LightSleep cancels the deferred respawn and restores Unavailable state.
    apply_power_mode_with_timeout(
        NodePowerMode::LightSleep,
        &deployment,
        &mut sink,
        &mut runtime,
        &mut supervisor,
        drain_bound,
        |_| unreachable!("light sleep must not spawn"),
    )
    .unwrap();
    assert!(!supervisor.pending_respawn);
    assert!(runtime.power_light_sleep);
    assert_eq!(sink.statuses.last().unwrap().state, VoiceState::Unavailable);
    assert_eq!(
        runtime.input_timeout(supervisor.has_active_or_pending()),
        IDLE_UNLOADED_POLL_CEILING
    );

    // Once old worker exits, exiting handle is joined without respawning a replacement.
    release_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while supervisor.exiting.is_some() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for exiting worker cleanup"
        );
        supervisor.poll_deferred_respawn_with(&deployment, &mut runtime, |_| {
            unreachable!("cancelled respawn must never spawn")
        });
        std::thread::sleep(Duration::from_millis(5));
    }

    assert!(first_dropped.load(Ordering::SeqCst));
    assert!(supervisor.active.is_none());
    assert!(!supervisor.pending_respawn);
}
