mod audio_dump;
mod capture_gate;
mod signal_metrics;
mod stream_recovery;

use capture_gate::CaptureGate;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, Stream};
use dora_node_api::arrow_v59::array::{Array, BinaryArray, Float32Array};
use dora_node_api::dora_core::config::DataId;
use dora_node_api::{DoraNode, Event, MetadataParameters, Parameter};
use eyre::Result;
use ringbuf::{traits::*, HeapRb};
use robo_rover_lib::PlaybackState;
use robo_rover_lib::{
    describe_device_preference, init_tracing, matches_device_override, select_input_capture_plan,
    select_preferred_device_name, AudioAction, AudioControl, InputCapturePlan, MetricWindow,
    SupportedInputConfigDescriptor, TargetedMediaControl,
};
use signal_metrics::{analyze_signal, PreflightSignalProbe, SignalMetricWindow};
use std::env;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use stream_recovery::{
    should_switch_to_override, ErrorSummaryLimiter, OverrideRecheck, RebuildBackoff,
    StreamFaultSignal,
};
use uuid::Uuid;

const SILENCE_THRESHOLD: f32 = 300.0 / 32768.0;
const PRE_FLIGHT_DURATION_MS: u32 = 1000;
const SIGNAL_METRIC_WINDOW: Duration = Duration::from_secs(5);
const POWER_MODE_PARAM_KEY: &str = "power_mode";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodePowerMode {
    Active,
    Light,
}

struct ActiveStream<S = Stream> {
    _stream: S,
    fault: StreamFaultSignal,
    device_name: String,
    override_miss: Option<String>,
}

fn main() -> Result<()> {
    let _guard = init_tracing();

    tracing::info!("Starting audio capture node");

    // Read configuration from environment variables with defaults
    let sample_rate: u32 = env::var("SAMPLE_RATE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16000);

    let channels: u16 = env::var("CHANNELS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);

    let chunk_size: usize = env::var("CHUNK_SIZE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(800);

    let local_entity_id = env::var("ENTITY_ID")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());

    tracing::info!(
        "Audio configuration: {}Hz, {} channels, {} samples per chunk",
        sample_rate,
        channels,
        chunk_size
    );

    // Optional debug dump of exactly what this node sends downstream (post
    // downmix/resample, e.g. 16 kHz mono f32) to a playable WAV. Off unless
    // AUDIO_DUMP_FILE is set; AUDIO_DUMP_MAX_SECS caps the file size.
    let mut audio_dumper = audio_dump::AudioDumper::from_env(sample_rate, channels);

    // Initialize Dora node first — so a failed audio init never cascades to other nodes
    let (mut node, mut events) = DoraNode::init_from_env()?;
    let output_id = DataId::from("audio".to_owned());

    // Create ring buffer for audio samples (larger buffer to prevent underruns)
    let ring = HeapRb::<f32>::new(chunk_size * 10);
    let (producer, consumer) = ring.split();
    let producer = Arc::new(Mutex::new(producer));
    let consumer = Arc::new(Mutex::new(consumer));
    let rejected_samples = Arc::new(AtomicU64::new(0));

    let mut stream_wanted = true;
    let mut power_light_sleep = false;
    let mut recording_wake = false;
    let mut rebuild_backoff = RebuildBackoff::new();
    let mut override_recheck = OverrideRecheck::new();
    let mut error_summary = ErrorSummaryLimiter::new(Duration::from_secs(5));

    // Try to open the microphone — degrade gracefully if ALSA/hardware is unavailable
    let mut stream_opt: Option<ActiveStream> = match try_open_input_stream(
        sample_rate,
        channels,
        producer.clone(),
        rejected_samples.clone(),
    ) {
        Ok(active) => {
            override_recheck.on_stream_opened(Instant::now(), active.override_miss.is_some());
            tracing::info!("Audio stream started successfully");
            Some(active)
        }
        Err(e) => {
            record_startup_open_failure(&mut rebuild_backoff, Instant::now(), &e);
            None
        }
    };

    let stream_id = Uuid::new_v4();
    let mut next_frame_id = 0u64;
    let mut frames_sent = 0u64;
    let mut send_errors = 0u64;
    let mut samples_rejected = 0u64;
    let mut suppression_flushes = 0u64;
    let mut suppression_samples = 0u64;
    let mut capture_metrics = MetricWindow::new(SIGNAL_METRIC_WINDOW);
    let mut signal_metrics = SignalMetricWindow::new(SIGNAL_METRIC_WINDOW);
    let mut preflight_probe =
        PreflightSignalProbe::new(sample_rate, channels, PRE_FLIGHT_DURATION_MS);
    let mut audio_buffer = Vec::with_capacity(chunk_size);
    let mut capture_gate = CaptureGate::new(true);
    tracing::info!(%stream_id, "audio capture stream identity created");

    loop {
        match events.recv() {
            Some(Event::Input { id, data, .. }) => match id.as_str() {
                "tick" => {
                    let now = Instant::now();
                    let rejected = rejected_samples.swap(0, Ordering::Relaxed);
                    if rejected > 0 {
                        samples_rejected = samples_rejected.saturating_add(rejected);
                        capture_metrics.record_drops(rejected);
                    }
                    if !is_light_sleep_suppressed(power_light_sleep, recording_wake) {
                        if stream_opt.as_ref().is_some_and(|s| s.fault.is_failed()) {
                            let ActiveStream { _stream, fault, .. } = stream_opt.take().unwrap();
                            preflight_probe.log_if_pending("capture_preflight_partial");
                            // Drop Stream first so the CPAL ALSA worker joins before reading errors.
                            drop(_stream);
                            let errors = fault.take_error_count();
                            error_summary.record_first_fault(errors, now);
                            clear_capture_buffers(&consumer, &mut audio_buffer);
                            override_recheck.cancel();
                            if should_open_mic(stream_wanted, power_light_sleep, recording_wake) {
                                rebuild_backoff.schedule_after_fault(now);
                            }
                        } else if stream_opt.is_some() {
                            rebuild_backoff.observe_healthy(now);
                            let switch_target = stream_opt.as_ref().and_then(|active| {
                                active
                                    .override_miss
                                    .as_deref()
                                    .map(|target| (target, active.device_name.as_str()))
                            });
                            if let Some((target, previous_device)) = switch_target {
                                if should_switch_to_override(
                                    should_open_mic(
                                        stream_wanted,
                                        power_light_sleep,
                                        recording_wake,
                                    ),
                                    Some(target),
                                    &mut override_recheck,
                                    now,
                                    list_input_device_names,
                                ) {
                                    tracing::info!(
                                        override_value = %target,
                                        previous_device = %previous_device,
                                        "AUDIO_DEVICE override device is available again; switching"
                                    );
                                    let ActiveStream { _stream, .. } = stream_opt.take().unwrap();
                                    preflight_probe.log_if_pending("capture_preflight_partial");
                                    drop(_stream);
                                    open_input_stream_with_backoff(
                                        &mut stream_opt,
                                        &mut rebuild_backoff,
                                        &mut override_recheck,
                                        &mut audio_buffer,
                                        &consumer,
                                        sample_rate,
                                        channels,
                                        &producer,
                                        &rejected_samples,
                                        &mut preflight_probe,
                                        now,
                                        "Audio stream switched to override device",
                                        "Audio stream switch failed; backing off",
                                    );
                                }
                            }
                        }
                    }

                    if let Some(errors) = error_summary.take_due(now) {
                        tracing::warn!(
                            error_count = errors,
                            window_secs = 5,
                            "Audio stream error summary"
                        );
                    }

                    if should_rebuild_on_tick(
                        stream_opt.is_some(),
                        stream_wanted,
                        power_light_sleep,
                        recording_wake,
                        rebuild_backoff.is_due(now),
                    ) {
                        open_input_stream_with_backoff(
                            &mut stream_opt,
                            &mut rebuild_backoff,
                            &mut override_recheck,
                            &mut audio_buffer,
                            &consumer,
                            sample_rate,
                            channels,
                            &producer,
                            &rejected_samples,
                            &mut preflight_probe,
                            now,
                            "Audio stream rebuilt successfully",
                            "Audio stream rebuild failed; backing off",
                        );
                    }

                    if is_light_sleep_suppressed(power_light_sleep, recording_wake) {
                        continue;
                    }

                    // Keep draining captured samples while playback suppression is active.
                    // This prevents speaker audio queued during the 400 ms tail from leaking
                    // into the first frame published after capture resumes.
                    if !capture_gate.can_publish(now) {
                        let flushed = clear_capture_buffers(&consumer, &mut audio_buffer);
                        if flushed > 0 {
                            let flushed = flushed as u64;
                            samples_rejected = samples_rejected.saturating_add(flushed);
                            suppression_flushes = suppression_flushes.saturating_add(1);
                            suppression_samples = suppression_samples.saturating_add(flushed);
                            capture_metrics.record_drops(flushed);
                        }
                    } else if stream_opt.is_some() {
                        // Read available samples from ring buffer
                        if let Ok(mut cons) = consumer.lock() {
                            while cons.occupied_len() > 0 && audio_buffer.len() < chunk_size {
                                if let Some(sample) = cons.try_pop() {
                                    audio_buffer.push(sample);
                                } else {
                                    break;
                                }
                            }
                        }

                        // Send chunk when we have enough samples
                        if audio_buffer.len() >= chunk_size {
                            let chunk: Vec<f32> = audio_buffer.drain(..chunk_size).collect();
                            audio_dumper.write_chunk(&chunk);
                            let started = Instant::now();
                            let frame_id = next_frame_id;
                            next_frame_id = next_frame_id.saturating_add(1);
                            let capture_timestamp_ms = current_time_ms()?;
                            let sample_count = u32::try_from(chunk.len())?;
                            let payload_bytes = chunk.len() * std::mem::size_of::<f32>();
                            let signal_summary = analyze_signal(&chunk, SILENCE_THRESHOLD);
                            let debug_range = (frames_sent < 5)
                                .then_some((signal_summary.min_sample, signal_summary.max_sample));
                            preflight_probe.observe_summary(&signal_summary);
                            preflight_probe.log_if_ready();
                            signal_metrics.record_summary(&signal_summary);

                            // Create metadata
                            let mut metadata = MetadataParameters::default();
                            metadata.insert(
                                "sample_rate".to_string(),
                                Parameter::Integer(sample_rate as i64),
                            );
                            metadata.insert(
                                "channels".to_string(),
                                Parameter::Integer(channels as i64),
                            );
                            metadata.insert(
                                "format".to_string(),
                                Parameter::String("f32le".to_string()),
                            );
                            metadata.insert(
                                "stream_id".to_string(),
                                Parameter::String(stream_id.to_string()),
                            );
                            metadata.insert(
                                "frame_id".to_string(),
                                Parameter::Integer(i64::try_from(frame_id)?),
                            );
                            metadata.insert(
                                "capture_timestamp_ms".to_string(),
                                Parameter::Integer(i64::try_from(capture_timestamp_ms)?),
                            );
                            metadata.insert(
                                "sample_count".to_string(),
                                Parameter::Integer(i64::from(sample_count)),
                            );

                            // Send to Dora
                            let audio_array = Float32Array::from(chunk);
                            if let Err(error) =
                                node.send_output(output_id.clone(), metadata, audio_array)
                            {
                                send_errors = send_errors.saturating_add(1);
                                capture_metrics.record_error();
                                tracing::error!(%error, %stream_id, frame_id, "failed to send audio frame to Dora");
                                continue;
                            }

                            frames_sent = frames_sent.saturating_add(1);
                            capture_metrics.record(started.elapsed(), payload_bytes);
                            if let Some((min, max)) = debug_range {
                                tracing::debug!(
                                    %stream_id,
                                    frame_id,
                                    "Sent audio frame: {} samples, range [{:.3}, {:.3}]",
                                    chunk_size,
                                    min,
                                    max
                                );
                            }
                        }
                    }
                }
                "audio_control" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            let control_bytes = binary_array.value(0);
                            if let Ok(audio_control) =
                                serde_json::from_slice::<AudioControl>(control_bytes)
                            {
                                tracing::info!(
                                    "Audio control received: {:?} (recording_wake={:?})",
                                    audio_control.command,
                                    audio_control.light_sleep_recording_wake
                                );
                                capture_gate.set_user_enabled(matches!(
                                    audio_control.command,
                                    AudioAction::Start
                                ));
                                apply_audio_stream_action(
                                    Some(audio_control.command),
                                    audio_control.light_sleep_recording_wake,
                                    &mut stream_opt,
                                    &mut stream_wanted,
                                    power_light_sleep,
                                    &mut recording_wake,
                                    &mut rebuild_backoff,
                                    &mut override_recheck,
                                    &mut audio_buffer,
                                    &consumer,
                                    sample_rate,
                                    channels,
                                    &producer,
                                    &rejected_samples,
                                    &mut preflight_probe,
                                );
                            } else {
                                tracing::error!("Failed to parse audio control command");
                            }
                        }
                    }
                }
                "targeted_media_control" => {
                    if let Some(binary_array) =
                        data.as_array().as_any().downcast_ref::<BinaryArray>()
                    {
                        if binary_array.len() > 0 {
                            match apply_targeted_media_to_capture_gate(
                                binary_array.value(0),
                                local_entity_id.as_deref(),
                                &mut capture_gate,
                            ) {
                                Ok(Some(applied)) => {
                                    tracing::info!(
                                        entity_id = %applied.entity_id,
                                        action = ?applied.action,
                                        recording_wake = ?applied.recording_wake,
                                        "Targeted media control audio action"
                                    );
                                    apply_audio_stream_action(
                                        applied.action,
                                        applied.recording_wake,
                                        &mut stream_opt,
                                        &mut stream_wanted,
                                        power_light_sleep,
                                        &mut recording_wake,
                                        &mut rebuild_backoff,
                                        &mut override_recheck,
                                        &mut audio_buffer,
                                        &consumer,
                                        sample_rate,
                                        channels,
                                        &producer,
                                        &rejected_samples,
                                        &mut preflight_probe,
                                    );
                                }
                                Ok(None) => {}
                                Err(error) => {
                                    tracing::warn!(%error, "Failed to handle targeted media control");
                                }
                            }
                        }
                    }
                }
                "playback_state" => match parse_playback_state(data.as_array().as_ref()) {
                    Ok(state) => {
                        capture_gate.observe_playback(&state, Instant::now());
                        let flushed = clear_capture_buffers(&consumer, &mut audio_buffer);
                        if flushed > 0 {
                            let flushed = flushed as u64;
                            samples_rejected = samples_rejected.saturating_add(flushed);
                            suppression_flushes = suppression_flushes.saturating_add(1);
                            suppression_samples = suppression_samples.saturating_add(flushed);
                            capture_metrics.record_drops(flushed);
                        }
                    }
                    Err(error) => tracing::warn!(%error, "rejected playback suppression state"),
                },
                other => tracing::warn!("Ignoring unexpected input: {}", other),
            },
            Some(Event::ParamUpdate { key, value }) => {
                if let Some(mode) = parse_power_mode_param(&key, &value) {
                    apply_power_mode_param_with(
                        mode,
                        &mut power_light_sleep,
                        recording_wake,
                        &mut stream_opt,
                        stream_wanted,
                        &mut rebuild_backoff,
                        &mut override_recheck,
                        &mut audio_buffer,
                        &consumer,
                        sample_rate,
                        channels,
                        &mut preflight_probe,
                        Instant::now(),
                        || {
                            try_open_input_stream(
                                sample_rate,
                                channels,
                                producer.clone(),
                                rejected_samples.clone(),
                            )
                        },
                    );
                }
            }
            Some(Event::Stop(_)) => {
                tracing::info!("Stop event received");
                break;
            }
            Some(_) => {}
            None => {
                break;
            }
        }

        if let Some(snapshot) = capture_metrics.snapshot_if_due() {
            let signal_snapshot = signal_metrics.snapshot();
            let gate_metrics = capture_gate.metrics();
            tracing::info!(
                metric = "audio_pipeline",
                stage = "capture",
                %stream_id,
                count = snapshot.count,
                bytes = snapshot.bytes,
                drops = snapshot.drops,
                errors = snapshot.errors,
                p50_us = snapshot.p50_us,
                p95_us = snapshot.p95_us,
                p99_us = snapshot.p99_us,
                max_us = snapshot.max_us,
                rms_dbfs = signal_snapshot.rms_dbfs,
                peak_dbfs = signal_snapshot.peak_dbfs,
                silence_pct = signal_snapshot.silence_pct,
                suppression_flushes,
                suppression_samples,
                playback_states_accepted = gate_metrics.accepted_states,
                playback_states_stale = gate_metrics.stale_states,
                suppression_entries = gate_metrics.suppression_entries,
                suppression_tail_entries = gate_metrics.tail_entries,
                unavailable_while_active = gate_metrics.unavailable_while_active,
                playback_suppressed = gate_metrics.playback_suppressed,
                suppression_tail_active = gate_metrics.tail_active
            );
        }
    }

    preflight_probe.log_if_pending("capture_preflight_partial");
    drop(stream_opt);
    audio_dumper.close();
    let gate_metrics = capture_gate.metrics();
    tracing::info!(
        metric = "audio_pipeline_total",
        stage = "capture",
        %stream_id,
        frames_sent,
        send_errors,
        samples_rejected,
        suppression_flushes,
        suppression_samples,
        playback_states_accepted = gate_metrics.accepted_states,
        playback_states_stale = gate_metrics.stale_states,
        suppression_entries = gate_metrics.suppression_entries,
        suppression_tail_entries = gate_metrics.tail_entries,
        unavailable_while_active = gate_metrics.unavailable_while_active,
        playback_suppressed = gate_metrics.playback_suppressed,
        suppression_tail_active = gate_metrics.tail_active,
        "Audio capture stopped"
    );
    Ok(())
}

struct TargetedAudioControl {
    entity_id: String,
    action: Option<AudioAction>,
    recording_wake: Option<bool>,
}

fn apply_targeted_media_to_capture_gate(
    bytes: &[u8],
    local_entity_id: Option<&str>,
    capture_gate: &mut CaptureGate,
) -> Result<Option<TargetedAudioControl>> {
    let control: TargetedMediaControl = serde_json::from_slice(bytes)?;
    control.validate().map_err(eyre::Report::msg)?;
    if let Some(expected_entity) = local_entity_id.filter(|id| !id.trim().is_empty()) {
        if control.entity_id != expected_entity {
            tracing::debug!(
                target_entity = %control.entity_id,
                local_entity = %expected_entity,
                "Ignoring targeted media control for another entity"
            );
            return Ok(None);
        }
    }
    let action = control.microphone_enabled.map(|enabled| {
        capture_gate.set_user_enabled(enabled);
        if enabled {
            AudioAction::Start
        } else {
            AudioAction::Stop
        }
    });
    if action.is_none() && control.light_sleep_recording_wake.is_none() {
        return Ok(None);
    }
    Ok(Some(TargetedAudioControl {
        entity_id: control.entity_id,
        action,
        recording_wake: control.light_sleep_recording_wake,
    }))
}

fn record_startup_open_failure(
    rebuild_backoff: &mut RebuildBackoff,
    now: Instant,
    error: &eyre::Report,
) {
    let (_, retry_delay) = rebuild_backoff.on_rebuild_failure(now);
    tracing::warn!(
        retry_secs = retry_delay.as_secs(),
        "Audio input unavailable ({}), running in silent mode. \
             No audio will be captured or sent.",
        error
    );
}

#[allow(clippy::too_many_arguments)]
fn open_input_stream_with_backoff(
    stream_opt: &mut Option<ActiveStream>,
    rebuild_backoff: &mut RebuildBackoff,
    override_recheck: &mut OverrideRecheck,
    audio_buffer: &mut Vec<f32>,
    consumer: &Arc<Mutex<ringbuf::HeapCons<f32>>>,
    sample_rate: u32,
    channels: u16,
    producer: &Arc<Mutex<ringbuf::HeapProd<f32>>>,
    rejected_samples: &Arc<AtomicU64>,
    preflight_probe: &mut PreflightSignalProbe,
    now: Instant,
    success_message: &'static str,
    failure_message: &'static str,
) {
    open_input_stream_with(
        stream_opt,
        rebuild_backoff,
        override_recheck,
        audio_buffer,
        consumer,
        sample_rate,
        channels,
        preflight_probe,
        now,
        success_message,
        failure_message,
        || {
            try_open_input_stream(
                sample_rate,
                channels,
                producer.clone(),
                rejected_samples.clone(),
            )
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn open_input_stream_with<S, F>(
    stream_opt: &mut Option<ActiveStream<S>>,
    rebuild_backoff: &mut RebuildBackoff,
    override_recheck: &mut OverrideRecheck,
    audio_buffer: &mut Vec<f32>,
    consumer: &Arc<Mutex<ringbuf::HeapCons<f32>>>,
    sample_rate: u32,
    channels: u16,
    preflight_probe: &mut PreflightSignalProbe,
    now: Instant,
    success_message: &'static str,
    failure_message: &'static str,
    open_stream: F,
) where
    F: FnOnce() -> Result<ActiveStream<S>>,
{
    clear_capture_buffers(consumer, audio_buffer);
    match open_stream() {
        Ok(active) => {
            let is_fallback = active.override_miss.is_some();
            *stream_opt = Some(active);
            rebuild_backoff.on_stream_opened(now);
            override_recheck.on_stream_opened(now, is_fallback);
            *preflight_probe =
                PreflightSignalProbe::new(sample_rate, channels, PRE_FLIGHT_DURATION_MS);
            tracing::info!("{success_message}");
        }
        Err(e) => {
            override_recheck.cancel();
            let (became_unavailable, retry_delay) = rebuild_backoff.on_rebuild_failure(now);
            if became_unavailable {
                tracing::error!(
                    error = %e,
                    retry_secs = retry_delay.as_secs(),
                    "Audio input device unavailable after 5 rebuild attempts; continuing periodic retry"
                );
            } else {
                tracing::warn!(
                    error = %e,
                    retry_secs = retry_delay.as_secs(),
                    "{failure_message}"
                );
            }
        }
    }
}

fn parse_power_mode_param(key: &str, value: &serde_json::Value) -> Option<NodePowerMode> {
    if key != POWER_MODE_PARAM_KEY {
        return None;
    }
    match value.as_str() {
        Some("active") => Some(NodePowerMode::Active),
        Some("light") => Some(NodePowerMode::Light),
        _ => {
            tracing::warn!(%key, ?value, "Ignoring invalid power_mode parameter value");
            None
        }
    }
}

fn is_light_sleep_suppressed(power_light_sleep: bool, recording_wake: bool) -> bool {
    power_light_sleep && !recording_wake
}

fn should_open_mic(stream_wanted: bool, power_light_sleep: bool, recording_wake: bool) -> bool {
    stream_wanted && !is_light_sleep_suppressed(power_light_sleep, recording_wake)
}

fn should_rebuild_on_tick(
    stream_open: bool,
    stream_wanted: bool,
    power_light_sleep: bool,
    recording_wake: bool,
    backoff_due: bool,
) -> bool {
    !stream_open && should_open_mic(stream_wanted, power_light_sleep, recording_wake) && backoff_due
}

#[allow(clippy::too_many_arguments)]
fn apply_power_mode_param_with<S, F>(
    mode: NodePowerMode,
    power_light_sleep: &mut bool,
    recording_wake: bool,
    stream_opt: &mut Option<ActiveStream<S>>,
    stream_wanted: bool,
    rebuild_backoff: &mut RebuildBackoff,
    override_recheck: &mut OverrideRecheck,
    audio_buffer: &mut Vec<f32>,
    consumer: &Arc<Mutex<ringbuf::HeapCons<f32>>>,
    sample_rate: u32,
    channels: u16,
    preflight_probe: &mut PreflightSignalProbe,
    now: Instant,
    open_stream: F,
) where
    F: FnOnce() -> Result<ActiveStream<S>>,
{
    match mode {
        NodePowerMode::Light => {
            let was_light_sleep = *power_light_sleep;
            *power_light_sleep = true;
            if should_open_mic(stream_wanted, *power_light_sleep, recording_wake) {
                if !was_light_sleep {
                    tracing::info!(
                        "Entering light sleep with active recording wake; keeping audio capture open"
                    );
                }
                return;
            }
            rebuild_backoff.cancel();
            override_recheck.cancel();
            if let Some(active) = stream_opt.take() {
                preflight_probe.log_if_pending("capture_preflight_partial");
                tracing::info!("Entering light sleep; stopping audio capture stream");
                // Drop ActiveStream so the CPAL ALSA worker joins before clearing buffers.
                drop(active);
                clear_capture_buffers(consumer, audio_buffer);
                tracing::info!("Audio capture stream stopped for light sleep");
            } else {
                clear_capture_buffers(consumer, audio_buffer);
                if !was_light_sleep {
                    tracing::info!("Entering light sleep; audio capture already closed");
                }
            }
        }
        NodePowerMode::Active => {
            *power_light_sleep = false;
            if should_open_mic(stream_wanted, *power_light_sleep, recording_wake)
                && stream_opt.is_none()
            {
                tracing::info!("Exiting light sleep; resuming audio capture stream");
                open_input_stream_with(
                    stream_opt,
                    rebuild_backoff,
                    override_recheck,
                    audio_buffer,
                    consumer,
                    sample_rate,
                    channels,
                    preflight_probe,
                    now,
                    "Audio stream resumed from light sleep",
                    "Failed to resume audio stream from light sleep; backing off",
                    open_stream,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_audio_stream_action(
    action: Option<AudioAction>,
    recording_wake_update: Option<bool>,
    stream_opt: &mut Option<ActiveStream>,
    stream_wanted: &mut bool,
    power_light_sleep: bool,
    recording_wake: &mut bool,
    rebuild_backoff: &mut RebuildBackoff,
    override_recheck: &mut OverrideRecheck,
    audio_buffer: &mut Vec<f32>,
    consumer: &Arc<Mutex<ringbuf::HeapCons<f32>>>,
    sample_rate: u32,
    channels: u16,
    producer: &Arc<Mutex<ringbuf::HeapProd<f32>>>,
    rejected_samples: &Arc<AtomicU64>,
    preflight_probe: &mut PreflightSignalProbe,
) {
    apply_audio_stream_action_with(
        action,
        recording_wake_update,
        stream_opt,
        stream_wanted,
        power_light_sleep,
        recording_wake,
        rebuild_backoff,
        override_recheck,
        audio_buffer,
        consumer,
        sample_rate,
        channels,
        preflight_probe,
        Instant::now(),
        || {
            try_open_input_stream(
                sample_rate,
                channels,
                producer.clone(),
                rejected_samples.clone(),
            )
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn apply_audio_stream_action_with<S, F>(
    action: Option<AudioAction>,
    recording_wake_update: Option<bool>,
    stream_opt: &mut Option<ActiveStream<S>>,
    stream_wanted: &mut bool,
    power_light_sleep: bool,
    recording_wake: &mut bool,
    rebuild_backoff: &mut RebuildBackoff,
    override_recheck: &mut OverrideRecheck,
    audio_buffer: &mut Vec<f32>,
    consumer: &Arc<Mutex<ringbuf::HeapCons<f32>>>,
    sample_rate: u32,
    channels: u16,
    preflight_probe: &mut PreflightSignalProbe,
    now: Instant,
    open_stream: F,
) where
    F: FnOnce() -> Result<ActiveStream<S>>,
{
    if let Some(action) = action {
        *stream_wanted = matches!(action, AudioAction::Start);
    }
    if let Some(next_wake) = recording_wake_update {
        *recording_wake = next_wake;
    }

    if should_open_mic(*stream_wanted, power_light_sleep, *recording_wake) {
        if stream_opt.is_none() {
            tracing::info!(
                power_light_sleep,
                recording_wake = *recording_wake,
                "Starting audio stream"
            );
            open_input_stream_with(
                stream_opt,
                rebuild_backoff,
                override_recheck,
                audio_buffer,
                consumer,
                sample_rate,
                channels,
                preflight_probe,
                now,
                "Audio stream started",
                "Failed to start audio stream",
                open_stream,
            );
        }
    } else {
        rebuild_backoff.cancel();
        override_recheck.cancel();
        if let Some(active) = stream_opt.take() {
            preflight_probe.log_if_pending("capture_preflight_partial");
            tracing::info!(
                power_light_sleep,
                recording_wake = *recording_wake,
                "Stopping audio stream"
            );
            drop(active);
            clear_capture_buffers(consumer, audio_buffer);
            tracing::info!("Audio stream stopped");
        } else {
            clear_capture_buffers(consumer, audio_buffer);
            if power_light_sleep && *stream_wanted {
                tracing::debug!("Deferring audio stream start while in light sleep");
            }
        }
    }
}

fn parse_playback_state(data: &dyn Array) -> Result<PlaybackState> {
    let binary = data
        .as_any()
        .downcast_ref::<BinaryArray>()
        .ok_or_else(|| eyre::eyre!("playback state must be BinaryArray"))?;
    if binary.len() != 1 {
        return Err(eyre::eyre!("playback state must contain one payload"));
    }
    let state = serde_json::from_slice::<PlaybackState>(binary.value(0))?;
    state.validate().map_err(eyre::Report::msg)?;
    Ok(state)
}

fn clear_capture_buffers(
    consumer: &Arc<Mutex<ringbuf::HeapCons<f32>>>,
    audio_buffer: &mut Vec<f32>,
) -> usize {
    let mut cleared = audio_buffer.len();
    audio_buffer.clear();
    if let Ok(mut consumer) = consumer.lock() {
        while consumer.try_pop().is_some() {
            cleared += 1;
        }
    }
    cleared
}

fn list_input_device_names() -> Vec<String> {
    let Ok(devices) = cpal::default_host().input_devices() else {
        return Vec::new();
    };
    devices.filter_map(|device| device.name().ok()).collect()
}

/// Try to open a CPAL input stream. Returns Err if no microphone / ALSA device is available.
/// Respects AUDIO_DEVICE env var: substring-matches against device names reported by cpal.
/// Example: AUDIO_DEVICE="USB Audio" targets the USB camera mic on systems where card 0/1
/// are playback-only and ALSA's 'default' resolves to the wrong card.
fn try_open_input_stream(
    sample_rate: u32,
    channels: u16,
    producer: Arc<Mutex<ringbuf::HeapProd<f32>>>,
    rejected_samples: Arc<AtomicU64>,
) -> Result<ActiveStream> {
    let host = cpal::default_host();
    let default_device_name = host
        .default_input_device()
        .and_then(|device| device.name().ok());
    let mut devices: Vec<(String, cpal::Device)> = host
        .input_devices()?
        .filter_map(|device| device.name().ok().map(|name| (name, device)))
        .collect();
    let available_names: Vec<String> = devices.iter().map(|(name, _)| name.clone()).collect();

    if available_names.is_empty() {
        return Err(eyre::eyre!("No audio input devices available"));
    }

    let candidate_summary: Vec<String> = available_names
        .iter()
        .map(|name| {
            format!(
                "{} [score={}, reason={}]",
                name,
                robo_rover_lib::device_preference_score(name),
                describe_device_preference(name, default_device_name.as_deref())
            )
        })
        .collect();

    let (selected_index, override_miss) = match env::var("AUDIO_DEVICE")
        .ok()
        .filter(|target| !target.trim().is_empty())
    {
        Some(target) => {
            tracing::info!("AUDIO_DEVICE='{}', scanning input devices", target);
            if let Some(index) = devices
                .iter()
                .position(|(name, _)| matches_device_override(name, &target))
            {
                (index, None)
            } else {
                let fallback_index = auto_select_device_index(
                    &devices,
                    &available_names,
                    default_device_name.as_deref(),
                )?;
                tracing::warn!(
                    override_value = %target,
                    candidates = ?candidate_summary,
                    fallback_device = %devices[fallback_index].0,
                    fallback_reason = describe_device_preference(
                        &devices[fallback_index].0,
                        default_device_name.as_deref()
                    ),
                    "AUDIO_DEVICE override did not match any input device; falling back to auto-detect"
                );
                (fallback_index, Some(target))
            }
        }
        None => {
            tracing::info!(
                candidates = ?candidate_summary,
                default_device = ?default_device_name,
                "Discovered audio input devices for auto-detect"
            );
            let index = auto_select_device_index(
                &devices,
                &available_names,
                default_device_name.as_deref(),
            )?;
            (index, None)
        }
    };

    let (device_name, device) = devices.swap_remove(selected_index);
    let supported_configs: Vec<SupportedInputConfigDescriptor> = device
        .supported_input_configs()?
        .map(SupportedInputConfigDescriptor::from)
        .collect();
    let capture_plan = select_input_capture_plan(&supported_configs, sample_rate, channels)
        .ok_or_else(|| {
            eyre::eyre!(
                "No compatible capture config for {}Hz/{}ch on '{}'. Supported: {:?}",
                sample_rate,
                channels,
                device_name,
                supported_configs
            )
        })?;

    tracing::info!(
        device = %device_name,
        capture_channels = capture_plan.capture_channels,
        output_channels = capture_plan.output_channels,
        capture_sample_rate = capture_plan.capture_sample_rate,
        output_sample_rate = capture_plan.output_sample_rate,
        sample_format = ?capture_plan.sample_format,
        downmix_to_mono = capture_plan.downmix_to_mono,
        resample_to_output_rate = capture_plan.resample_to_output_rate,
        selection_reason = capture_plan.selection_reason,
        device_reason = describe_device_preference(&device_name, default_device_name.as_deref()),
        selected_device_score = robo_rover_lib::device_preference_score(&device_name),
        "Using audio input device"
    );
    if capture_plan.resample_to_output_rate {
        tracing::warn!(
            device = %device_name,
            capture_sample_rate = capture_plan.capture_sample_rate,
            output_sample_rate = capture_plan.output_sample_rate,
            selection_reason = capture_plan.selection_reason,
            resample_mode = if capture_plan.capture_sample_rate % capture_plan.output_sample_rate == 0 {
                "integer-average-downsample"
            } else {
                "linear-fallback-resample"
            },
            "Audio capture is using native-rate fallback with runtime resampling"
        );
    }

    let fault = StreamFaultSignal::new();
    let stream = match capture_plan.sample_format {
        SampleFormat::F32 => build_input_stream_for_format::<f32>(
            &device,
            &capture_plan,
            producer,
            rejected_samples,
            fault.clone(),
        )?,
        SampleFormat::I16 => build_input_stream_for_format::<i16>(
            &device,
            &capture_plan,
            producer,
            rejected_samples,
            fault.clone(),
        )?,
        SampleFormat::U16 => build_input_stream_for_format::<u16>(
            &device,
            &capture_plan,
            producer,
            rejected_samples,
            fault.clone(),
        )?,
        sample_format => {
            return Err(eyre::eyre!(
                "Unsupported input sample format {:?} for device '{}'",
                sample_format,
                device_name
            ));
        }
    };
    stream.play()?;
    Ok(ActiveStream {
        _stream: stream,
        fault,
        device_name,
        override_miss,
    })
}

fn auto_select_device_index(
    devices: &[(String, cpal::Device)],
    available_names: &[String],
    default_device_name: Option<&str>,
) -> Result<usize> {
    let selected_name = select_preferred_device_name(available_names, default_device_name)
        .ok_or_else(|| eyre::eyre!("No preferred audio input device found"))?;
    Ok(devices
        .iter()
        .position(|(name, _)| *name == selected_name)
        .unwrap_or(0))
}

fn build_input_stream_for_format<T>(
    device: &cpal::Device,
    capture_plan: &InputCapturePlan,
    producer: Arc<Mutex<ringbuf::HeapProd<f32>>>,
    rejected_samples: Arc<AtomicU64>,
    fault_for_cb: StreamFaultSignal,
) -> Result<Stream>
where
    T: Sample + SizedSample,
    f32: FromSample<T>,
{
    let mut transform = StreamSampleTransform::new(capture_plan);
    Ok(device.build_input_stream(
        &capture_plan.stream_config(),
        move |data: &[T], _: &_| {
            let output = transform.process(data);
            if let Ok(mut prod) = producer.lock() {
                let rejected = write_samples(output, &mut prod);
                rejected_samples.fetch_add(rejected as u64, Ordering::Relaxed);
            } else {
                rejected_samples.fetch_add(transform.last_output_len as u64, Ordering::Relaxed);
            }
        },
        move |err| {
            if fault_for_cb.record_error() {
                tracing::warn!(error = %err, "Audio stream error detected; scheduling rebuild");
            }
        },
        None,
    )?)
}

fn convert_input_samples<T>(input: &[T], input_channels: u16, output_channels: u16) -> Vec<f32>
where
    T: Sample,
    f32: FromSample<T>,
{
    if input_channels == output_channels {
        return input
            .iter()
            .map(|sample| f32::from_sample(*sample))
            .collect();
    }

    if output_channels == 1 && input_channels > 1 {
        return input
            .chunks_exact(input_channels as usize)
            .map(|frame| {
                frame
                    .iter()
                    .map(|sample| f32::from_sample(*sample))
                    .sum::<f32>()
                    / frame.len() as f32
            })
            .collect();
    }

    Vec::new()
}

fn write_samples(
    samples: impl IntoIterator<Item = f32>,
    producer: &mut ringbuf::HeapProd<f32>,
) -> usize {
    let mut rejected = 0;
    for sample in samples {
        if producer.try_push(sample).is_err() {
            rejected += 1;
        }
    }
    rejected
}

fn current_time_ms() -> Result<u64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)?
        .as_millis()
        .try_into()?)
}

struct StreamSampleTransform {
    input_channels: u16,
    output_channels: u16,
    resampler: Option<FrameResampler>,
    last_output_len: usize,
}

impl StreamSampleTransform {
    fn new(plan: &InputCapturePlan) -> Self {
        Self {
            input_channels: plan.capture_channels,
            output_channels: plan.output_channels,
            resampler: plan.resample_to_output_rate.then(|| {
                FrameResampler::new(
                    plan.output_channels as usize,
                    plan.capture_sample_rate,
                    plan.output_sample_rate,
                )
            }),
            last_output_len: 0,
        }
    }

    fn process<T>(&mut self, input: &[T]) -> Vec<f32>
    where
        T: Sample,
        f32: FromSample<T>,
    {
        let converted = convert_input_samples(input, self.input_channels, self.output_channels);
        let output = if let Some(resampler) = self.resampler.as_mut() {
            resampler.process(&converted)
        } else {
            converted
        };
        self.last_output_len = output.len();
        output
    }
}

struct FrameResampler {
    channels: usize,
    input_rate: u32,
    output_rate: u32,
    integer_downsample_factor: Option<usize>,
    frame_position: f64,
    buffer: Vec<f32>,
}

impl FrameResampler {
    fn new(channels: usize, input_rate: u32, output_rate: u32) -> Self {
        let integer_downsample_factor = (input_rate > output_rate
            && input_rate.is_multiple_of(output_rate))
        .then_some((input_rate / output_rate) as usize);
        Self {
            channels,
            input_rate,
            output_rate,
            integer_downsample_factor,
            frame_position: 0.0,
            buffer: Vec::new(),
        }
    }

    fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if self.input_rate == self.output_rate || self.channels == 0 {
            return input.to_vec();
        }

        if let Some(factor) = self.integer_downsample_factor {
            return self.process_integer_downsample(input, factor);
        }

        self.buffer.extend_from_slice(input);
        let available_frames = self.buffer.len() / self.channels;
        let mut output = Vec::new();
        let frame_step = self.input_rate as f64 / self.output_rate as f64;

        while self.frame_position + 1.0 < available_frames as f64 {
            let frame_index = self.frame_position.floor() as usize;
            let next_frame_index = frame_index + 1;
            let interpolation = (self.frame_position - frame_index as f64) as f32;
            for channel in 0..self.channels {
                let first = self.buffer[frame_index * self.channels + channel];
                let second = self.buffer[next_frame_index * self.channels + channel];
                output.push(first + (second - first) * interpolation);
            }
            self.frame_position += frame_step;
        }

        let consumed_frames = self.frame_position.floor() as usize;
        if consumed_frames > 0 {
            let consumed_samples = consumed_frames * self.channels;
            self.buffer.drain(..consumed_samples);
            self.frame_position -= consumed_frames as f64;
        }

        output
    }

    fn process_integer_downsample(&mut self, input: &[f32], factor: usize) -> Vec<f32> {
        self.buffer.extend_from_slice(input);
        let frames_per_output = factor * self.channels;
        let available_outputs = self.buffer.len() / frames_per_output;
        let mut output = Vec::with_capacity(available_outputs * self.channels);

        for output_index in 0..available_outputs {
            let start = output_index * frames_per_output;
            for channel in 0..self.channels {
                let mut sum = 0.0;
                for frame_offset in 0..factor {
                    sum += self.buffer[start + frame_offset * self.channels + channel];
                }
                output.push(sum / factor as f32);
            }
        }

        let consumed_samples = available_outputs * frames_per_output;
        if consumed_samples > 0 {
            self.buffer.drain(..consumed_samples);
        }

        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_samples_reports_rejected_samples() {
        let ring = HeapRb::<f32>::new(2);
        let (mut producer, _consumer) = ring.split();

        assert_eq!(write_samples([0.1, 0.2, 0.3], &mut producer), 1);
    }

    #[test]
    fn convert_input_samples_downmixes_stereo_input_to_mono() {
        assert_eq!(
            convert_input_samples(&[0.4, 0.2, -0.2, -0.6], 2, 1),
            vec![0.3, -0.4]
        );
    }

    #[test]
    fn frame_resampler_downsamples_native_rate_to_requested_rate() {
        let mut resampler = FrameResampler::new(1, 48_000, 16_000);
        let output = resampler.process(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);

        assert_eq!(output, vec![1.0, 4.0]);
    }

    #[test]
    fn preflight_probe_classifies_silent_audio() {
        let mut probe = PreflightSignalProbe::new(4, 1, 1000);
        let summary = analyze_signal(&[0.0, 0.0, 0.0, 0.0], SILENCE_THRESHOLD);
        probe.observe_summary(&summary);
        probe.log_if_ready();

        assert!(probe.is_emitted());
    }

    #[test]
    fn suppression_flushes_queued_and_partial_microphone_samples() {
        let ring = HeapRb::<f32>::new(4);
        let (mut producer, consumer) = ring.split();
        producer.try_push(0.1).unwrap();
        producer.try_push(0.2).unwrap();
        let consumer = Arc::new(Mutex::new(consumer));
        let mut partial = vec![0.3];

        let cleared = clear_capture_buffers(&consumer, &mut partial);

        assert!(partial.is_empty());
        assert_eq!(consumer.lock().unwrap().occupied_len(), 0);
        assert_eq!(cleared, 3);
    }

    #[test]
    fn targeted_media_control_toggles_capture_gate_for_matching_entity() {
        let mut gate = CaptureGate::new(false);
        let enable_payload = serde_json::to_vec(&TargetedMediaControl {
            protocol_version: 1,
            entity_id: "rover-kiwi".into(),
            camera_enabled: None,
            jpeg_enabled: None,
            microphone_enabled: Some(true),
            light_sleep_recording_wake: None,
        })
        .unwrap();

        let applied =
            apply_targeted_media_to_capture_gate(&enable_payload, Some("rover-kiwi"), &mut gate)
                .unwrap();
        assert!(matches!(
            applied,
            Some(TargetedAudioControl {
                action: Some(AudioAction::Start),
                recording_wake: None,
                ..
            })
        ));
        assert!(gate.can_publish(Instant::now()));

        let disable_payload = serde_json::to_vec(&TargetedMediaControl {
            protocol_version: 1,
            entity_id: "rover-kiwi".into(),
            camera_enabled: Some(true),
            jpeg_enabled: Some(true),
            microphone_enabled: Some(false),
            light_sleep_recording_wake: None,
        })
        .unwrap();

        let applied =
            apply_targeted_media_to_capture_gate(&disable_payload, Some("rover-kiwi"), &mut gate)
                .unwrap();
        assert!(matches!(
            applied,
            Some(TargetedAudioControl {
                action: Some(AudioAction::Stop),
                recording_wake: None,
                ..
            })
        ));
        assert!(!gate.can_publish(Instant::now()));
    }

    #[test]
    fn targeted_media_control_none_microphone_is_noop() {
        let mut gate = CaptureGate::new(true);
        let video_only_payload = serde_json::to_vec(&TargetedMediaControl {
            protocol_version: 1,
            entity_id: "rover-kiwi".into(),
            camera_enabled: Some(false),
            jpeg_enabled: Some(false),
            microphone_enabled: None,
            light_sleep_recording_wake: None,
        })
        .unwrap();

        let applied = apply_targeted_media_to_capture_gate(
            &video_only_payload,
            Some("rover-kiwi"),
            &mut gate,
        )
        .unwrap();
        assert!(applied.is_none());
        assert!(gate.can_publish(Instant::now()));
    }

    #[test]
    fn targeted_media_control_filters_other_entity_id() {
        let mut gate = CaptureGate::new(false);
        let other_entity_payload = serde_json::to_vec(&TargetedMediaControl {
            protocol_version: 1,
            entity_id: "rover-a".into(),
            camera_enabled: None,
            jpeg_enabled: None,
            microphone_enabled: Some(true),
            light_sleep_recording_wake: None,
        })
        .unwrap();

        let applied = apply_targeted_media_to_capture_gate(
            &other_entity_payload,
            Some("rover-kiwi"),
            &mut gate,
        )
        .unwrap();
        assert!(applied.is_none());
        assert!(!gate.can_publish(Instant::now()));

        let applied_unfiltered =
            apply_targeted_media_to_capture_gate(&other_entity_payload, None, &mut gate).unwrap();
        assert!(matches!(
            applied_unfiltered,
            Some(TargetedAudioControl {
                action: Some(AudioAction::Start),
                recording_wake: None,
                ..
            })
        ));
        assert!(gate.can_publish(Instant::now()));
    }

    #[test]
    fn unavailable_logs_report_actual_scheduled_delay_across_all_paths() {
        struct CapturedLog {
            message: String,
            retry_secs: Option<u64>,
        }

        #[derive(Default)]
        struct UnavailableLogCapture {
            entries: Arc<Mutex<Vec<CapturedLog>>>,
        }

        #[derive(Default)]
        struct FieldVisitor {
            message: Option<String>,
            retry_secs: Option<u64>,
        }

        impl tracing::field::Visit for FieldVisitor {
            fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
                if field.name() == "retry_secs" {
                    self.retry_secs = Some(value);
                }
            }

            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    self.message = Some(format!("{value:?}"));
                }
            }
        }

        impl tracing::Subscriber for UnavailableLogCapture {
            fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {
            }
            fn event(&self, event: &tracing::Event<'_>) {
                let mut visitor = FieldVisitor::default();
                event.record(&mut visitor);
                if let Some(msg) = visitor.message {
                    if msg.contains("unavailable") {
                        self.entries.lock().unwrap().push(CapturedLog {
                            message: msg,
                            retry_secs: visitor.retry_secs,
                        });
                    }
                }
            }
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }

        let entries = Arc::new(Mutex::new(Vec::new()));
        let subscriber = UnavailableLogCapture {
            entries: entries.clone(),
        };
        tracing::subscriber::with_default(subscriber, || {
            let ring = HeapRb::<f32>::new(4);
            let (_producer, consumer) = ring.split();
            let consumer = Arc::new(Mutex::new(consumer));
            let mut audio_buffer = Vec::new();
            let mut probe = PreflightSignalProbe::new(16_000, 1, 100);

            // 1. Startup path: initial failure schedules 1s, then 4 tick retries -> failure #5 schedules 16s.
            let mut startup_backoff = RebuildBackoff::new();
            let mut startup_recheck = OverrideRecheck::new();
            let mut t = Instant::now();
            record_startup_open_failure(&mut startup_backoff, t, &eyre::eyre!("no mic"));
            assert!(startup_backoff.is_due(t + Duration::from_secs(1)));
            t += Duration::from_secs(1);

            let mut stream_opt: Option<ActiveStream> = None;
            for step_secs in [2u64, 4, 8, 16] {
                open_input_stream_with(
                    &mut stream_opt,
                    &mut startup_backoff,
                    &mut startup_recheck,
                    &mut audio_buffer,
                    &consumer,
                    16_000,
                    1,
                    &mut probe,
                    t,
                    "ok",
                    "fail",
                    || Err(eyre::eyre!("no mic")),
                );
                assert!(!startup_backoff
                    .is_due(t + Duration::from_secs(step_secs) - Duration::from_millis(1)));
                assert!(startup_backoff.is_due(t + Duration::from_secs(step_secs)));
                t += Duration::from_secs(step_secs);
            }

            // 2. AudioAction::Start path: Start failure #1 schedules 1s, failure #5 schedules 16s.
            let mut start_backoff = RebuildBackoff::new();
            let mut start_recheck = OverrideRecheck::new();
            let mut stream_wanted = false;
            let mut recording_wake = false;
            let mut t_start = Instant::now();
            apply_audio_stream_action_with(
                Some(AudioAction::Start),
                None,
                &mut stream_opt,
                &mut stream_wanted,
                false,
                &mut recording_wake,
                &mut start_backoff,
                &mut start_recheck,
                &mut audio_buffer,
                &consumer,
                16_000,
                1,
                &mut probe,
                t_start,
                || Err(eyre::eyre!("no mic")),
            );
            t_start += Duration::from_secs(1);
            for step_secs in [2u64, 4, 8, 16] {
                open_input_stream_with(
                    &mut stream_opt,
                    &mut start_backoff,
                    &mut start_recheck,
                    &mut audio_buffer,
                    &consumer,
                    16_000,
                    1,
                    &mut probe,
                    t_start,
                    "ok",
                    "fail",
                    || Err(eyre::eyre!("no mic")),
                );
                t_start += Duration::from_secs(step_secs);
            }

            // 3. Post-fault path: fault consumes 1s, 5 rebuild failures -> failure #5 schedules 30s.
            let mut fault_backoff = RebuildBackoff::new();
            let mut fault_recheck = OverrideRecheck::new();
            let mut t_fault = Instant::now();
            fault_backoff.schedule_after_fault(t_fault);
            t_fault += Duration::from_secs(1);
            for step_secs in [2u64, 4, 8, 16, 30] {
                open_input_stream_with(
                    &mut stream_opt,
                    &mut fault_backoff,
                    &mut fault_recheck,
                    &mut audio_buffer,
                    &consumer,
                    16_000,
                    1,
                    &mut probe,
                    t_fault,
                    "ok",
                    "fail",
                    || Err(eyre::eyre!("no mic")),
                );
                t_fault += Duration::from_secs(step_secs);
            }
        });

        let logged = entries.lock().unwrap();
        assert_eq!(logged.len(), 4);
        assert!(logged[0].message.contains("Audio input unavailable"));
        assert_eq!(logged[0].retry_secs, Some(1));
        assert!(logged[1]
            .message
            .contains("unavailable after 5 rebuild attempts"));
        assert_eq!(logged[1].retry_secs, Some(16));
        assert!(logged[2]
            .message
            .contains("unavailable after 5 rebuild attempts"));
        assert_eq!(logged[2].retry_secs, Some(16));
        assert!(logged[3]
            .message
            .contains("unavailable after 5 rebuild attempts"));
        assert_eq!(logged[3].retry_secs, Some(30));
    }

    struct FakeStream {
        dropped: Arc<std::sync::atomic::AtomicBool>,
    }

    impl Drop for FakeStream {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    fn fake_active_stream(
        dropped: Arc<std::sync::atomic::AtomicBool>,
        override_miss: Option<&str>,
    ) -> ActiveStream<FakeStream> {
        ActiveStream {
            _stream: FakeStream { dropped },
            fault: StreamFaultSignal::new(),
            device_name: "fake-mic".to_string(),
            override_miss: override_miss.map(str::to_string),
        }
    }

    #[test]
    fn parse_power_mode_param_handles_valid_unknown_and_invalid_values() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        struct WarnCounter {
            warns: Arc<AtomicUsize>,
        }

        impl tracing::Subscriber for WarnCounter {
            fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {
            }
            fn event(&self, event: &tracing::Event<'_>) {
                if *event.metadata().level() == tracing::Level::WARN {
                    self.warns.fetch_add(1, AtomicOrdering::SeqCst);
                }
            }
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }

        let warns = Arc::new(AtomicUsize::new(0));
        tracing::subscriber::with_default(
            WarnCounter {
                warns: warns.clone(),
            },
            || {
                assert_eq!(
                    parse_power_mode_param("power_mode", &serde_json::json!("active")),
                    Some(NodePowerMode::Active)
                );
                assert_eq!(
                    parse_power_mode_param("power_mode", &serde_json::json!("light")),
                    Some(NodePowerMode::Light)
                );
                assert_eq!(warns.load(AtomicOrdering::SeqCst), 0);

                // Unknown keys are ignored silently without warnings.
                assert_eq!(
                    parse_power_mode_param("unrelated_param", &serde_json::json!("bogus")),
                    None
                );
                assert_eq!(warns.load(AtomicOrdering::SeqCst), 0);

                // Invalid power_mode values warn and return None without crashing.
                for invalid in [
                    serde_json::json!("standby"),
                    serde_json::json!("cycle_clip"),
                    serde_json::json!("ACTIVE"),
                    serde_json::json!(null),
                    serde_json::json!(42),
                    serde_json::json!(true),
                    serde_json::json!({"mode": "light"}),
                ] {
                    assert_eq!(parse_power_mode_param("power_mode", &invalid), None);
                }
                assert_eq!(warns.load(AtomicOrdering::SeqCst), 7);
            },
        );
    }

    #[test]
    fn should_open_mic_and_tick_rebuild_gate_on_stream_wanted_and_light_sleep() {
        assert!(should_open_mic(true, false, false));
        assert!(!should_open_mic(false, false, false));
        assert!(!should_open_mic(true, true, false));
        assert!(!should_open_mic(false, true, false));
        assert!(should_open_mic(true, true, true));
        assert!(!should_open_mic(false, true, true));

        assert!(should_rebuild_on_tick(false, true, false, false, true));
        assert!(!should_rebuild_on_tick(true, true, false, false, true));
        assert!(!should_rebuild_on_tick(false, false, false, false, true));
        assert!(!should_rebuild_on_tick(false, true, true, false, true));
        assert!(should_rebuild_on_tick(false, true, true, true, true));
        assert!(!should_rebuild_on_tick(false, true, false, false, false));
    }

    #[test]
    fn power_mode_light_drops_stream_cancels_recovery_and_flushes_buffers() {
        let ring = HeapRb::<f32>::new(8);
        let (mut producer, consumer) = ring.split();
        producer.try_push(0.25).unwrap();
        producer.try_push(-0.5).unwrap();
        let consumer = Arc::new(Mutex::new(consumer));
        let mut audio_buffer = vec![0.1, 0.2];
        let mut probe = PreflightSignalProbe::new(16_000, 1, 1000);

        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut stream_opt = Some(fake_active_stream(dropped.clone(), Some("USB Audio")));
        let mut power_light_sleep = false;
        let stream_wanted = true;
        let t0 = Instant::now();

        let mut rebuild_backoff = RebuildBackoff::new();
        rebuild_backoff.schedule_after_fault(t0);
        assert!(rebuild_backoff.is_due(t0 + Duration::from_secs(1)));

        let mut override_recheck = OverrideRecheck::new();
        override_recheck.on_stream_opened(t0, true);
        assert!(override_recheck.is_due(t0 + OverrideRecheck::RECHECK_INTERVAL));

        apply_power_mode_param_with(
            NodePowerMode::Light,
            &mut power_light_sleep,
            false,
            &mut stream_opt,
            stream_wanted,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0,
            || panic!("light sleep must not open stream"),
        );

        assert!(power_light_sleep);
        assert!(stream_opt.is_none());
        assert!(dropped.load(Ordering::SeqCst));
        assert!(audio_buffer.is_empty());
        assert_eq!(consumer.lock().unwrap().occupied_len(), 0);
        assert!(!rebuild_backoff.is_due(t0 + Duration::from_secs(300)));
        assert!(!override_recheck.is_due(t0 + Duration::from_secs(300)));

        // Repeated "light" update is idempotent.
        apply_power_mode_param_with(
            NodePowerMode::Light,
            &mut power_light_sleep,
            false,
            &mut stream_opt,
            stream_wanted,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0 + Duration::from_secs(1),
            || panic!("repeated light sleep must not open stream"),
        );
        assert!(power_light_sleep);
        assert!(stream_opt.is_none());
    }

    #[test]
    fn audio_controls_update_stream_wanted_without_opening_mic_during_light_sleep() {
        let ring = HeapRb::<f32>::new(8);
        let (_producer, consumer) = ring.split();
        let consumer = Arc::new(Mutex::new(consumer));
        let mut audio_buffer = Vec::new();
        let mut probe = PreflightSignalProbe::new(16_000, 1, 1000);
        let mut rebuild_backoff = RebuildBackoff::new();
        let mut override_recheck = OverrideRecheck::new();
        let mut gate = CaptureGate::new(true);

        let initial_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut stream_opt = Some(fake_active_stream(initial_dropped.clone(), None));
        let mut stream_wanted = true;
        let mut power_light_sleep = false;
        let mut recording_wake = false;
        let t0 = Instant::now();

        // Enter light sleep.
        apply_power_mode_param_with(
            NodePowerMode::Light,
            &mut power_light_sleep,
            recording_wake,
            &mut stream_opt,
            stream_wanted,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0,
            || panic!("must not open on light"),
        );
        assert!(initial_dropped.load(Ordering::SeqCst));

        // Targeted media control disables mic while sleeping; stream_wanted updates cleanly.
        let disable_payload = serde_json::to_vec(&TargetedMediaControl {
            protocol_version: 1,
            entity_id: "rover-kiwi".into(),
            camera_enabled: None,
            jpeg_enabled: None,
            microphone_enabled: Some(false),
            light_sleep_recording_wake: None,
        })
        .unwrap();
        let applied =
            apply_targeted_media_to_capture_gate(&disable_payload, Some("rover-kiwi"), &mut gate)
                .unwrap()
                .unwrap();
        apply_audio_stream_action_with(
            applied.action,
            applied.recording_wake,
            &mut stream_opt,
            &mut stream_wanted,
            power_light_sleep,
            &mut recording_wake,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0,
            || panic!("stop must not open stream"),
        );
        assert!(!stream_wanted);
        assert!(!gate.can_publish(t0));

        // Resuming active while stream_wanted == false keeps the mic closed.
        let mut open_calls = 0usize;
        apply_power_mode_param_with(
            NodePowerMode::Active,
            &mut power_light_sleep,
            recording_wake,
            &mut stream_opt,
            stream_wanted,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0 + Duration::from_secs(1),
            || {
                open_calls += 1;
                Err(eyre::eyre!("should not be called"))
            },
        );
        assert!(!power_light_sleep);
        assert!(stream_opt.is_none());
        assert_eq!(open_calls, 0);

        // Re-enter light sleep, then receive AudioAction::Start while sleeping.
        apply_power_mode_param_with(
            NodePowerMode::Light,
            &mut power_light_sleep,
            recording_wake,
            &mut stream_opt,
            stream_wanted,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0 + Duration::from_secs(2),
            || panic!("must not open on light"),
        );
        gate.set_user_enabled(true);
        apply_audio_stream_action_with(
            Some(AudioAction::Start),
            None,
            &mut stream_opt,
            &mut stream_wanted,
            power_light_sleep,
            &mut recording_wake,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0 + Duration::from_secs(3),
            || {
                open_calls += 1;
                Err(eyre::eyre!("must not open during light sleep"))
            },
        );
        assert!(stream_wanted);
        assert!(stream_opt.is_none());
        assert_eq!(open_calls, 0);
        assert!(!rebuild_backoff.is_due(t0 + Duration::from_secs(300)));

        // Resume active now that stream_wanted == true -> opens stream once.
        let resumed_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        apply_power_mode_param_with(
            NodePowerMode::Active,
            &mut power_light_sleep,
            recording_wake,
            &mut stream_opt,
            stream_wanted,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0 + Duration::from_secs(4),
            || {
                open_calls += 1;
                Ok(fake_active_stream(resumed_dropped.clone(), None))
            },
        );
        assert!(!power_light_sleep);
        assert!(stream_opt.is_some());
        assert_eq!(open_calls, 1);

        // Repeated "active" update is idempotent and does not reopen an active stream.
        apply_power_mode_param_with(
            NodePowerMode::Active,
            &mut power_light_sleep,
            recording_wake,
            &mut stream_opt,
            stream_wanted,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0 + Duration::from_secs(5),
            || {
                open_calls += 1;
                Ok(fake_active_stream(resumed_dropped.clone(), None))
            },
        );
        assert_eq!(open_calls, 1);
        drop(stream_opt);
        assert!(resumed_dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn power_mode_active_delegates_open_ok_and_err_to_rebuild_backoff() {
        let ring = HeapRb::<f32>::new(8);
        let (_producer, consumer) = ring.split();
        let consumer = Arc::new(Mutex::new(consumer));
        let mut audio_buffer = Vec::new();
        let mut probe = PreflightSignalProbe::new(16_000, 1, 1000);
        let mut rebuild_backoff = RebuildBackoff::new();
        let mut override_recheck = OverrideRecheck::new();
        let mut stream_opt: Option<ActiveStream<FakeStream>> = None;
        let mut power_light_sleep = true;
        let stream_wanted = true;
        let t0 = Instant::now();

        // Err path on resume delegates to rebuild_backoff.on_rebuild_failure(now).
        apply_power_mode_param_with(
            NodePowerMode::Active,
            &mut power_light_sleep,
            false,
            &mut stream_opt,
            stream_wanted,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0,
            || Err(eyre::eyre!("alsa busy")),
        );
        assert!(!power_light_sleep);
        assert!(stream_opt.is_none());
        assert!(!rebuild_backoff.is_due(t0 + Duration::from_millis(999)));
        assert!(rebuild_backoff.is_due(t0 + Duration::from_secs(1)));
        assert!(!override_recheck.is_due(t0 + Duration::from_secs(300)));

        // Re-enter light sleep (cancels backoff), then Ok path delegates to on_stream_opened(now).
        let t1 = t0 + Duration::from_secs(1);
        apply_power_mode_param_with(
            NodePowerMode::Light,
            &mut power_light_sleep,
            false,
            &mut stream_opt,
            stream_wanted,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t1,
            || panic!("must not open on light"),
        );

        let t2 = t1 + Duration::from_secs(1);
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        apply_power_mode_param_with(
            NodePowerMode::Active,
            &mut power_light_sleep,
            false,
            &mut stream_opt,
            stream_wanted,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t2,
            || Ok(fake_active_stream(dropped.clone(), Some("USB Audio"))),
        );
        assert!(!power_light_sleep);
        assert!(stream_opt.is_some());
        assert!(!rebuild_backoff.is_due(t2 + Duration::from_secs(300)));
        assert!(override_recheck.is_due(t2 + OverrideRecheck::RECHECK_INTERVAL));

        // Prove healthy_since was armed by on_stream_opened(t2): after 5s healthy, step resets to 1s.
        rebuild_backoff.observe_healthy(t2 + RebuildBackoff::HEALTHY_RESET_DURATION);
        rebuild_backoff.schedule_after_fault(t2 + RebuildBackoff::HEALTHY_RESET_DURATION);
        assert!(rebuild_backoff
            .is_due(t2 + RebuildBackoff::HEALTHY_RESET_DURATION + Duration::from_secs(1)));
    }

    #[test]
    fn override_recheck_cannot_reopen_mic_while_light_sleeping() {
        let mut override_recheck = OverrideRecheck::new();
        let t0 = Instant::now();
        override_recheck.on_stream_opened(t0, true);
        let t_due = t0 + OverrideRecheck::RECHECK_INTERVAL;

        assert!(!should_switch_to_override(
            should_open_mic(true, true, false),
            Some("USB Audio"),
            &mut override_recheck,
            t_due,
            || panic!("must not enumerate devices while light sleeping"),
        ));
    }

    #[test]
    fn recording_wake_opens_mic_during_light_sleep_and_closes_on_release() {
        let ring = HeapRb::<f32>::new(8);
        let (_producer, consumer) = ring.split();
        let consumer = Arc::new(Mutex::new(consumer));
        let mut audio_buffer = Vec::new();
        let mut probe = PreflightSignalProbe::new(16_000, 1, 1000);
        let mut rebuild_backoff = RebuildBackoff::new();
        let mut override_recheck = OverrideRecheck::new();
        let mut stream_opt: Option<ActiveStream<FakeStream>> = None;
        let mut stream_wanted = false;
        let mut power_light_sleep = true;
        let mut recording_wake = false;
        let t0 = Instant::now();

        // Scheduled recording starts during LightSleep -> opens mic.
        let wake_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        apply_audio_stream_action_with(
            Some(AudioAction::Start),
            Some(true),
            &mut stream_opt,
            &mut stream_wanted,
            power_light_sleep,
            &mut recording_wake,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0,
            || Ok(fake_active_stream(wake_dropped.clone(), None)),
        );
        assert!(stream_wanted);
        assert!(recording_wake);
        assert!(!is_light_sleep_suppressed(
            power_light_sleep,
            recording_wake
        ));
        assert!(stream_opt.is_some());

        // Scheduled recording releases while a browser still wants audio (Start + wake=false):
        // mic closes immediately while staying in LightSleep, preserving stream_wanted=true.
        apply_audio_stream_action_with(
            Some(AudioAction::Start),
            Some(false),
            &mut stream_opt,
            &mut stream_wanted,
            power_light_sleep,
            &mut recording_wake,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0 + Duration::from_secs(1),
            || panic!("release must close stream"),
        );
        assert!(stream_wanted);
        assert!(!recording_wake);
        assert!(is_light_sleep_suppressed(power_light_sleep, recording_wake));
        assert!(stream_opt.is_none());
        assert!(wake_dropped.load(Ordering::SeqCst));

        // Entering LightSleep while recording_wake is already active keeps stream open until release.
        let mid_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        power_light_sleep = false;
        recording_wake = true;
        stream_opt = Some(fake_active_stream(mid_dropped.clone(), None));
        apply_power_mode_param_with(
            NodePowerMode::Light,
            &mut power_light_sleep,
            recording_wake,
            &mut stream_opt,
            stream_wanted,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0 + Duration::from_secs(2),
            || panic!("already open"),
        );
        assert!(power_light_sleep);
        assert!(stream_opt.is_some());
        assert!(!mid_dropped.load(Ordering::SeqCst));

        // Releasing recording wake now closes the mic immediately.
        apply_audio_stream_action_with(
            Some(AudioAction::Stop),
            Some(false),
            &mut stream_opt,
            &mut stream_wanted,
            power_light_sleep,
            &mut recording_wake,
            &mut rebuild_backoff,
            &mut override_recheck,
            &mut audio_buffer,
            &consumer,
            16_000,
            1,
            &mut probe,
            t0 + Duration::from_secs(3),
            || panic!("stop must not open"),
        );
        assert!(stream_opt.is_none());
        assert!(mid_dropped.load(Ordering::SeqCst));
    }
}
