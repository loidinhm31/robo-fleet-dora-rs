use std::sync::Arc;
use std::time::{Duration, Instant};

use dora_node_api::{
    arrow_v59::array::BinaryArray, DoraNode, Event, MetadataParameters, Parameter,
};
use eyre::Result;
use robo_rover_lib::{types::PowerBootMode, AudioFrameMetadata, PcmSampleFormat, TtsResultState};
use uuid::Uuid;

use crate::arbiter::SourceArbiter;
use crate::buffers::PlaybackBuffers;
use crate::device::default_output_plan;
use crate::playback_event::ArbiterEvent;
use crate::playback_result::report_tts_result;
use crate::protocol::{parse_source_frame, AudioSource};
use crate::state::{current_time_ms, PlaybackOutputs, StateReporter};
use crate::tts_result::parse_tts_result;

const DEFAULT_TTS_BUFFER_MILLIS: usize = 1_000;
const DEFAULT_WALKIE_BUFFER_MILLIS: usize = 80;
const DEFAULT_TTS_STALL_MILLIS: u64 = 60;
const MIN_BUFFER_MILLIS: usize = 20;
const MAX_TTS_BUFFER_MILLIS: usize = 5_000;
const MAX_WALKIE_BUFFER_MILLIS: usize = 250;
const MAX_TTS_STALL_MILLIS: u64 = 250;
const METRIC_INTERVAL: Duration = Duration::from_secs(5);
const POWER_MODE_PARAM_KEY: &str = "power_mode";
const DEFAULT_FALLBACK_OUTPUT_RATE: u32 = 48_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodePowerMode {
    Active,
    Light,
}

pub fn run() -> Result<()> {
    tracing::info!("starting source-aware audio playback node");
    let (mut node, mut events) = DoraNode::init_from_env()?;
    let outputs = PlaybackOutputs::new();
    let entity_id = std::env::var("ENTITY_ID").unwrap_or_else(|_| "rover-kiwi".to_owned());
    let volume = playback_volume();
    let mut reporter = StateReporter::new(entity_id.clone());

    let cycle_clip_boot = is_cycle_clip_boot_mode();
    let mut boot_reporter = DoraBootReporter {
        reporter: &mut reporter,
        node: &mut node,
        outputs: &outputs,
    };
    let BootPlaybackState {
        mut output_rate,
        mut buffers,
        mut arbiter,
        mut playback_monitor,
        mut device,
        mut available,
    } = boot_playback_with(
        cycle_clip_boot,
        volume,
        default_output_plan,
        &mut boot_reporter,
    )?;
    if let Some(ref playback_device) = device {
        tracing::info!(
            sample_rate = playback_device.sample_rate,
            channels = playback_device.channels,
            sample_format = ?playback_device.sample_format,
            volume,
            "audio playback ready"
        );
    }
    let mut last_metric = Instant::now();
    let mut power_light_sleep = false;
    let mut unavailable_failed_command = None;
    let mut observed_stream_errors = buffers.stream_errors();

    while let Some(event) = events.recv() {
        match event {
            Event::Input { id, data, metadata } => match id.as_str() {
                "tick" => {
                    if available {
                        let event = buffers.take_interval_consumption();
                        reporter.report_consumption(
                            &mut node,
                            &outputs,
                            event.source,
                            event.token,
                            arbiter.command_ids(),
                        )?;
                        playback_monitor.flush(
                            &buffers,
                            &mut node,
                            &outputs,
                            event.source == crate::buffers::SOURCE_IDLE,
                        )?;
                        if let Some(event) = arbiter.tick(Instant::now()) {
                            handle_arbiter_event(event, &mut reporter, &mut node, &outputs)?;
                        }
                        arbiter.prune_command_ids();
                        let stream_errors = buffers.stream_errors();
                        if stream_errors > observed_stream_errors {
                            observed_stream_errors = stream_errors;
                            if let Some(event) = close_device_and_reset(
                                &mut available,
                                &mut device,
                                &mut arbiter,
                                &buffers,
                                &mut playback_monitor,
                                &mut unavailable_failed_command,
                            ) {
                                handle_arbiter_event(event, &mut reporter, &mut node, &outputs)?;
                            }
                            reporter.report_unavailable(&mut node, &outputs)?;
                        }
                    }
                    if last_metric.elapsed() >= METRIC_INTERVAL {
                        log_playback_metrics("audio_pipeline", &buffers, &arbiter, output_rate);
                        last_metric = Instant::now();
                    }
                }
                "tts_audio" | "walkie_audio" => {
                    let source = if id.as_str() == "tts_audio" {
                        AudioSource::Tts
                    } else {
                        AudioSource::Walkie
                    };
                    match parse_source_frame(source, &metadata.parameters, data.as_array().as_ref())
                    {
                        Ok(frame) if available => {
                            if frame.normalized_samples > 0 {
                                tracing::warn!(
                                    count = frame.normalized_samples,
                                    "normalized non-finite playback samples to silence"
                                );
                            }
                            if let Some(event) = arbiter.accept(frame, Instant::now())? {
                                handle_arbiter_event(event, &mut reporter, &mut node, &outputs)?;
                            }
                        }
                        Ok(frame) => {
                            if frame.source == AudioSource::Tts {
                                if let Some(command_id) = frame.command_id {
                                    if unavailable_failed_command.as_deref() != Some(&command_id) {
                                        report_tts_result(
                                            &mut node,
                                            &outputs,
                                            reporter.entity_id(),
                                            command_id.clone(),
                                            false,
                                        )?;
                                        unavailable_failed_command = Some(command_id);
                                    }
                                }
                            }
                            tracing::debug!("discarded validated audio in silent mode");
                        }
                        Err(error) => tracing::warn!(input = %id, %error, "rejected audio frame"),
                    }
                }
                "tts_synthesis_state" => match parse_tts_result(data.as_array().as_ref()) {
                    Ok(result) if result.state == TtsResultState::Completed && !available => {
                        if unavailable_failed_command.as_deref() != Some(&result.command_id) {
                            report_tts_result(
                                &mut node,
                                &outputs,
                                reporter.entity_id(),
                                result.command_id.clone(),
                                false,
                            )?;
                            unavailable_failed_command = Some(result.command_id);
                        }
                    }
                    Ok(result) if result.state == TtsResultState::Completed => {
                        if unavailable_failed_command.as_deref() == Some(&result.command_id) {
                            continue;
                        }
                        let known_command = arbiter.owns_tts(&result.command_id);
                        if let Some(event) =
                            arbiter.finish_tts(&result.command_id, Instant::now())?
                        {
                            handle_arbiter_event(event, &mut reporter, &mut node, &outputs)?;
                        } else if !known_command {
                            report_tts_result(
                                &mut node,
                                &outputs,
                                reporter.entity_id(),
                                result.command_id,
                                true,
                            )?;
                        }
                    }
                    Ok(result) => arbiter.abort_tts(&result.command_id),
                    Err(error) => tracing::warn!(%error, "rejected TTS terminal result"),
                },
                other => tracing::warn!(input = other, "ignored unexpected playback input"),
            },
            Event::ParamUpdate { key, value } => match parse_power_mode_param(&key, &value) {
                None => {}
                Some(NodePowerMode::Light) => {
                    let (transitioned, failed_event) = enter_light_sleep(
                        &mut power_light_sleep,
                        &mut available,
                        &mut device,
                        &mut arbiter,
                        &buffers,
                        &mut playback_monitor,
                        &mut unavailable_failed_command,
                    );
                    if transitioned {
                        tracing::info!("entering light sleep; closed audio output device");
                        if let Some(event) = failed_event {
                            handle_arbiter_event(event, &mut reporter, &mut node, &outputs)?;
                        }
                        reporter.report_unavailable(&mut node, &outputs)?;
                    }
                }
                Some(NodePowerMode::Active) => {
                    if !should_reopen_on_active(&mut power_light_sleep, &device) {
                        continue;
                    }
                    reopen_device(
                        &entity_id,
                        volume,
                        &mut output_rate,
                        &mut buffers,
                        &mut arbiter,
                        &mut playback_monitor,
                        &mut device,
                        &mut available,
                        &mut observed_stream_errors,
                        &mut reporter,
                        &mut node,
                        &outputs,
                    )?;
                }
            },
            Event::Stop(_) => break,
            _ => {}
        }
    }

    let (dropped_tts, dropped_walkie) = buffers.dropped_counts();
    log_playback_metrics("audio_pipeline_total", &buffers, &arbiter, output_rate);
    tracing::info!(
        dropped_tts,
        dropped_walkie,
        stream_errors = buffers.stream_errors(),
        "audio playback stopped"
    );
    drop(device);
    Ok(())
}

struct PlaybackRuntimeConfig {
    tts_capacity_samples: usize,
    walkie_capacity_samples: usize,
    monitor_capacity_samples: usize,
    tts_stall_timeout: Duration,
}

impl PlaybackRuntimeConfig {
    fn from_env(output_rate: u32) -> Self {
        let tts_buffer_ms = env_millis(
            "PLAYBACK_TTS_BUFFER_MS",
            DEFAULT_TTS_BUFFER_MILLIS,
            MIN_BUFFER_MILLIS,
            MAX_TTS_BUFFER_MILLIS,
        );
        let walkie_buffer_ms = env_millis(
            "PLAYBACK_WALKIE_BUFFER_MS",
            DEFAULT_WALKIE_BUFFER_MILLIS,
            MIN_BUFFER_MILLIS,
            MAX_WALKIE_BUFFER_MILLIS,
        );
        let stall_ms = env_millis_u64(
            "PLAYBACK_TTS_STALL_MS",
            DEFAULT_TTS_STALL_MILLIS,
            MIN_BUFFER_MILLIS as u64,
            MAX_TTS_STALL_MILLIS,
        );
        let monitor_buffer_ms = env_millis(
            "PLAYBACK_MONITOR_BUFFER_MS",
            DEFAULT_TTS_BUFFER_MILLIS,
            MIN_BUFFER_MILLIS,
            MAX_TTS_BUFFER_MILLIS,
        );
        let tts_capacity_samples = millis_to_samples(output_rate, tts_buffer_ms).max(1);
        let walkie_capacity_samples = millis_to_samples(output_rate, walkie_buffer_ms).max(1);
        let monitor_capacity_samples = millis_to_samples(output_rate, monitor_buffer_ms).max(1);
        tracing::info!(
            output_rate,
            tts_buffer_ms,
            walkie_buffer_ms,
            monitor_buffer_ms,
            stall_ms,
            tts_capacity_samples,
            walkie_capacity_samples,
            monitor_capacity_samples,
            "audio playback buffer configuration"
        );
        Self {
            tts_capacity_samples,
            walkie_capacity_samples,
            monitor_capacity_samples,
            tts_stall_timeout: Duration::from_millis(stall_ms),
        }
    }
}

struct PlaybackMonitor {
    stream_id: Uuid,
    next_frame_id: u64,
    frame_samples: usize,
    sample_rate: u32,
    pending: Vec<f32>,
}

impl PlaybackMonitor {
    fn new(sample_rate: u32) -> Self {
        let frame_samples = millis_to_samples(sample_rate, 20).max(1);
        Self {
            stream_id: Uuid::new_v4(),
            next_frame_id: 0,
            frame_samples,
            sample_rate,
            pending: Vec::with_capacity(frame_samples),
        }
    }

    fn clear_pending(&mut self) {
        self.pending.clear();
    }

    fn flush(
        &mut self,
        buffers: &PlaybackBuffers,
        node: &mut DoraNode,
        outputs: &PlaybackOutputs,
        flush_partial: bool,
    ) -> Result<()> {
        loop {
            let needed = self.frame_samples.saturating_sub(self.pending.len());
            if needed > 0 {
                let drained = buffers.drain_monitor_samples(needed);
                if drained.is_empty() {
                    break;
                }
                self.pending.extend(drained);
            }
            if self.pending.len() < self.frame_samples {
                break;
            }

            let remainder = self.pending.split_off(self.frame_samples);
            let samples = std::mem::replace(&mut self.pending, remainder);
            self.send_frame(samples, node, outputs)?;
        }
        if flush_partial && !self.pending.is_empty() {
            let samples = std::mem::take(&mut self.pending);
            self.send_frame(samples, node, outputs)?;
        }
        Ok(())
    }

    fn send_frame(
        &mut self,
        samples: Vec<f32>,
        node: &mut DoraNode,
        outputs: &PlaybackOutputs,
    ) -> Result<()> {
        let payload = float32_to_s16le(&samples);
        let metadata = AudioFrameMetadata {
            stream_id: self.stream_id,
            frame_id: self.next_frame_id,
            capture_timestamp_ms: current_time_ms(),
            sample_rate: self.sample_rate,
            channels: 1,
            sample_count: samples.len().try_into()?,
            format: PcmSampleFormat::S16Le,
        };
        metadata
            .validate_payload_len(payload.len())
            .map_err(eyre::Report::msg)?;
        self.next_frame_id = self.next_frame_id.saturating_add(1);
        let params = audio_parameters(metadata, payload.len())?;
        node.send_output(
            outputs.playback_audio.clone(),
            params,
            BinaryArray::from_vec(vec![payload.as_slice()]),
        )?;
        Ok(())
    }
}

fn audio_parameters(
    metadata: AudioFrameMetadata,
    payload_len: usize,
) -> Result<MetadataParameters> {
    metadata
        .validate_payload_len(payload_len)
        .map_err(eyre::Report::msg)?;
    Ok(MetadataParameters::from([
        (
            "stream_id".into(),
            Parameter::String(metadata.stream_id.to_string()),
        ),
        (
            "frame_id".into(),
            Parameter::Integer(metadata.frame_id.try_into()?),
        ),
        (
            "capture_timestamp_ms".into(),
            Parameter::Integer(metadata.capture_timestamp_ms.try_into()?),
        ),
        (
            "sample_rate".into(),
            Parameter::Integer(i64::from(metadata.sample_rate)),
        ),
        (
            "channels".into(),
            Parameter::Integer(i64::from(metadata.channels)),
        ),
        (
            "sample_count".into(),
            Parameter::Integer(i64::from(metadata.sample_count)),
        ),
        (
            "format".into(),
            Parameter::String(metadata.format.metadata_name().into()),
        ),
        ("size".into(), Parameter::Integer(payload_len.try_into()?)),
    ]))
}

fn float32_to_s16le(samples: &[f32]) -> Vec<u8> {
    let mut output = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let converted = if sample <= -1.0 {
            i16::MIN
        } else {
            (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16
        };
        output.extend_from_slice(&converted.to_le_bytes());
    }
    output
}

fn env_millis(name: &str, default: usize, min: usize, max: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .map(|value| value.clamp(min, max))
        .unwrap_or(default)
}

fn env_millis_u64(name: &str, default: u64, min: u64, max: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map(|value| value.clamp(min, max))
        .unwrap_or(default)
}

fn millis_to_samples(output_rate: u32, millis: usize) -> usize {
    (output_rate as usize)
        .saturating_mul(millis)
        .saturating_add(999)
        / 1_000
}

fn log_playback_metrics(
    metric: &'static str,
    buffers: &PlaybackBuffers,
    arbiter: &SourceArbiter,
    output_rate: u32,
) {
    let counts = buffers.playback_counts();
    let tts = arbiter.tts_stats();
    let dropped_walkie_duration_ms =
        samples_to_millis(counts.dropped_walkie, output_rate).unwrap_or(u64::MAX);
    tracing::info!(
        metric,
        stage = "playback",
        tts_enqueued = counts.tts_enqueued,
        tts_retired = counts.tts_retired,
        tts_cleared = counts.tts_cleared,
        walkie_enqueued = counts.walkie_enqueued,
        monitor_enqueued = counts.monitor_enqueued,
        dropped_tts = counts.dropped_tts,
        dropped_walkie = counts.dropped_walkie,
        dropped_monitor = counts.dropped_monitor,
        stream_errors = counts.stream_errors,
        tts_depth = counts.tts_depth,
        walkie_depth = counts.walkie_depth,
        monitor_depth = counts.monitor_depth,
        pending_tts_frames = tts.pending_frames,
        pending_tts_samples = tts.pending_samples,
        pending_overflows = tts.pending_overflows,
        pending_tts_frames_cleared = tts.pending_frames_cleared,
        pending_tts_samples_cleared = tts.pending_samples_cleared,
        stall_failures = tts.stall_failures,
        sequence_failures = tts.sequence_failures,
        dropped_walkie_duration_ms
    );
}

fn samples_to_millis(samples: u64, sample_rate: u32) -> Option<u64> {
    samples
        .checked_mul(1_000)?
        .checked_div(u64::from(sample_rate))
}

fn handle_arbiter_event(
    event: ArbiterEvent,
    reporter: &mut StateReporter,
    node: &mut DoraNode,
    outputs: &PlaybackOutputs,
) -> Result<()> {
    match event {
        ArbiterEvent::WalkieStarted { interrupted } => {
            reporter.report_walkie_active(node, outputs, interrupted)?
        }
        ArbiterEvent::WalkieEnded => reporter.report_walkie_idle(node, outputs)?,
        ArbiterEvent::TtsRejectedWhileWalkie => {
            tracing::debug!("rejected TTS audio while walkie is active")
        }
        ArbiterEvent::TtsPlaybackCompleted { command_id } => {
            report_tts_result(node, outputs, reporter.entity_id(), command_id, true)?
        }
        ArbiterEvent::TtsPlaybackFailed { command_id } => {
            report_tts_result(node, outputs, reporter.entity_id(), command_id, false)?
        }
    }
    Ok(())
}

fn playback_volume() -> f32 {
    std::env::var("PLAYBACK_VOLUME")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .filter(|value| value.is_finite())
        .map(|value| value.clamp(0.0, 1.0))
        .unwrap_or(1.0)
}

fn is_cycle_clip_boot_mode() -> bool {
    is_cycle_clip_boot_mode_value(std::env::var("POWER_BOOT_MODE").ok().as_deref())
}

fn is_cycle_clip_boot_mode_value(value: Option<&str>) -> bool {
    value == Some(PowerBootMode::CycleClip.as_env_str())
}

fn parse_power_mode_param(key: &str, value: &serde_json::Value) -> Option<NodePowerMode> {
    if key != POWER_MODE_PARAM_KEY {
        return None;
    }
    match value.as_str() {
        Some("active") => Some(NodePowerMode::Active),
        Some("light") => Some(NodePowerMode::Light),
        _ => {
            tracing::warn!(key, ?value, "ignored invalid power_mode parameter");
            None
        }
    }
}

fn close_device_and_reset<D>(
    available: &mut bool,
    device: &mut Option<D>,
    arbiter: &mut SourceArbiter,
    buffers: &PlaybackBuffers,
    playback_monitor: &mut PlaybackMonitor,
    unavailable_failed_command: &mut Option<String>,
) -> Option<ArbiterEvent> {
    let failed_event = arbiter.fail_playback();
    if let Some(ArbiterEvent::TtsPlaybackFailed { command_id }) = &failed_event {
        *unavailable_failed_command = Some(command_id.clone());
    }
    device.take();
    *available = false;
    // Reset consumption/monitor state after the audio stream has stopped so
    // stale TTS tokens or partial monitor frames cannot outlive device closure.
    buffers.publish_consumption(crate::buffers::SOURCE_IDLE, 0);
    let _ = buffers.take_interval_consumption();
    arbiter.prune_command_ids();
    let _ = buffers.drain_monitor_samples(usize::MAX);
    playback_monitor.clear_pending();
    failed_event
}

fn enter_light_sleep<D>(
    power_light_sleep: &mut bool,
    available: &mut bool,
    device: &mut Option<D>,
    arbiter: &mut SourceArbiter,
    buffers: &PlaybackBuffers,
    playback_monitor: &mut PlaybackMonitor,
    unavailable_failed_command: &mut Option<String>,
) -> (bool, Option<ArbiterEvent>) {
    if *power_light_sleep {
        return (false, None);
    }
    *power_light_sleep = true;
    let failed_event = close_device_and_reset(
        available,
        device,
        arbiter,
        buffers,
        playback_monitor,
        unavailable_failed_command,
    );
    (true, failed_event)
}

fn build_pipeline(output_rate: u32) -> (Arc<PlaybackBuffers>, SourceArbiter, PlaybackMonitor) {
    let config = PlaybackRuntimeConfig::from_env(output_rate);
    let buffers = Arc::new(PlaybackBuffers::with_monitor_capacity(
        config.tts_capacity_samples,
        config.walkie_capacity_samples,
        config.monitor_capacity_samples,
    ));
    let arbiter = SourceArbiter::new(output_rate, buffers.clone(), config.tts_stall_timeout);
    let playback_monitor = PlaybackMonitor::new(output_rate);
    (buffers, arbiter, playback_monitor)
}

#[allow(clippy::too_many_arguments)]
fn reopen_device(
    entity_id: &str,
    volume: f32,
    output_rate: &mut u32,
    buffers: &mut Arc<PlaybackBuffers>,
    arbiter: &mut SourceArbiter,
    playback_monitor: &mut PlaybackMonitor,
    device: &mut Option<crate::device::PlaybackDevice>,
    available: &mut bool,
    observed_stream_errors: &mut u64,
    reporter: &mut StateReporter,
    node: &mut DoraNode,
    outputs: &PlaybackOutputs,
) -> Result<()> {
    let plan = match default_output_plan() {
        Ok(plan) => plan,
        Err(error) => {
            tracing::warn!(
                %error,
                "failed to probe audio output plan; remaining unavailable"
            );
            *available = false;
            return reporter.report_unavailable(node, outputs);
        }
    };
    if plan.sample_rate() != *output_rate {
        *output_rate = plan.sample_rate();
        (*buffers, *arbiter, *playback_monitor) = build_pipeline(*output_rate);
    }
    *observed_stream_errors = buffers.stream_errors();
    match plan.open(buffers.clone(), volume) {
        Ok(playback_device) => {
            tracing::info!(
                sample_rate = playback_device.sample_rate,
                channels = playback_device.channels,
                sample_format = ?playback_device.sample_format,
                volume,
                "audio playback resumed"
            );
            *device = Some(playback_device);
            *available = true;
            // Reset reporter so SOURCE_IDLE is not deduplicated against pre-sleep
            // Idle state and downstream consumers reset sequence tracking.
            *reporter = StateReporter::new(entity_id.to_owned());
            reporter.report_consumption(
                node,
                outputs,
                crate::buffers::SOURCE_IDLE,
                0,
                arbiter.command_ids(),
            )
        }
        Err(error) => {
            tracing::warn!(%error, "failed to reopen audio output; remaining unavailable");
            *available = false;
            reporter.report_unavailable(node, outputs)
        }
    }
}

trait OutputPlanPort: Sized {
    type Device;
    fn sample_rate(&self) -> u32;
    fn open(self, buffers: Arc<PlaybackBuffers>, volume: f32) -> Result<Self::Device>;
}

impl OutputPlanPort for crate::device::OutputPlan {
    type Device = crate::device::PlaybackDevice;

    fn sample_rate(&self) -> u32 {
        crate::device::OutputPlan::sample_rate(self)
    }

    fn open(self, buffers: Arc<PlaybackBuffers>, volume: f32) -> Result<Self::Device> {
        crate::device::OutputPlan::open(self, buffers, volume)
    }
}

trait BootStateReporter {
    fn report_idle(&mut self, command_ids: &std::collections::BTreeMap<u64, String>) -> Result<()>;
    fn report_unavailable(&mut self) -> Result<()>;
}

struct DoraBootReporter<'a> {
    reporter: &'a mut StateReporter,
    node: &'a mut DoraNode,
    outputs: &'a PlaybackOutputs,
}

impl BootStateReporter for DoraBootReporter<'_> {
    fn report_idle(&mut self, command_ids: &std::collections::BTreeMap<u64, String>) -> Result<()> {
        self.reporter.report_consumption(
            self.node,
            self.outputs,
            crate::buffers::SOURCE_IDLE,
            0,
            command_ids,
        )
    }

    fn report_unavailable(&mut self) -> Result<()> {
        self.reporter.report_unavailable(self.node, self.outputs)
    }
}

struct BootPlaybackState<D> {
    output_rate: u32,
    buffers: Arc<PlaybackBuffers>,
    arbiter: SourceArbiter,
    playback_monitor: PlaybackMonitor,
    device: Option<D>,
    available: bool,
}

fn boot_playback_with<P, FPlan, R>(
    cycle_clip_boot: bool,
    volume: f32,
    probe_plan: FPlan,
    reporter: &mut R,
) -> Result<BootPlaybackState<P::Device>>
where
    P: OutputPlanPort,
    FPlan: FnOnce() -> Result<P>,
    R: BootStateReporter,
{
    let startup_plan = if cycle_clip_boot {
        None
    } else {
        Some(probe_plan())
    };
    let output_rate = startup_plan
        .as_ref()
        .and_then(|res| res.as_ref().ok())
        .map(OutputPlanPort::sample_rate)
        .unwrap_or(DEFAULT_FALLBACK_OUTPUT_RATE);
    let (buffers, arbiter, playback_monitor) = build_pipeline(output_rate);
    let device = match startup_plan {
        None => {
            tracing::info!(
                boot_mode = PowerBootMode::CycleClip.as_env_str(),
                "skipping audio output device open for cycle_clip boot; entering explicit silent mode"
            );
            reporter.report_unavailable()?;
            None
        }
        Some(plan) => match plan.and_then(|plan| plan.open(buffers.clone(), volume)) {
            Ok(playback_device) => {
                reporter.report_idle(arbiter.command_ids())?;
                Some(playback_device)
            }
            Err(error) => {
                tracing::warn!(%error, "audio output unavailable; entering explicit silent mode");
                reporter.report_unavailable()?;
                None
            }
        },
    };
    let available = device.is_some();
    Ok(BootPlaybackState {
        output_rate,
        buffers,
        arbiter,
        playback_monitor,
        device,
        available,
    })
}

fn should_reopen_on_active<D>(power_light_sleep: &mut bool, device: &Option<D>) -> bool {
    *power_light_sleep = false;
    device.is_none()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffers::SOURCE_TTS;
    use crate::protocol::{AudioSource, SourceFrame};
    use serde_json::json;

    #[test]
    fn parse_power_mode_param_accepts_active_and_light_and_ignores_others() {
        assert_eq!(
            parse_power_mode_param("power_mode", &json!("active")),
            Some(NodePowerMode::Active)
        );
        assert_eq!(
            parse_power_mode_param("power_mode", &json!("light")),
            Some(NodePowerMode::Light)
        );
        assert_eq!(parse_power_mode_param("other_key", &json!("light")), None);
        assert_eq!(
            parse_power_mode_param("power_mode", &json!("standby")),
            None
        );
        assert_eq!(parse_power_mode_param("power_mode", &json!("ACTIVE")), None);
        assert_eq!(parse_power_mode_param("power_mode", &json!(123)), None);
        assert_eq!(parse_power_mode_param("power_mode", &json!(null)), None);
        assert_eq!(parse_power_mode_param("power_mode", &json!(true)), None);
    }

    #[test]
    fn cycle_clip_boot_mode_matches_only_shared_contract_env_str() {
        assert!(is_cycle_clip_boot_mode_value(Some(
            PowerBootMode::CycleClip.as_env_str()
        )));
        assert!(!is_cycle_clip_boot_mode_value(Some(
            PowerBootMode::Awake.as_env_str()
        )));
        assert!(!is_cycle_clip_boot_mode_value(Some(
            PowerBootMode::Standby.as_env_str()
        )));
        assert!(!is_cycle_clip_boot_mode_value(Some("light")));
        assert!(!is_cycle_clip_boot_mode_value(Some("CYCLE_CLIP")));
        assert!(!is_cycle_clip_boot_mode_value(Some("")));
        assert!(!is_cycle_clip_boot_mode_value(None));
    }

    #[test]
    fn light_sleep_fails_active_tts_drops_device_clears_buffers_and_is_idempotent() {
        let buffers = Arc::new(PlaybackBuffers::new(64, 64));
        let mut arbiter = SourceArbiter::new(48_000, buffers.clone(), Duration::from_millis(60));
        let mut playback_monitor = PlaybackMonitor::new(48_000);
        let cmd_id = Uuid::new_v4().to_string();
        arbiter
            .accept(
                SourceFrame {
                    source: AudioSource::Tts,
                    command_id: Some(cmd_id.clone()),
                    frame_id: 0,
                    sample_rate: 48_000,
                    samples: vec![0.25; 8],
                    normalized_samples: 0,
                },
                Instant::now(),
            )
            .unwrap();
        let token = *arbiter.command_ids().keys().next().expect("token recorded");
        buffers.publish_consumption(SOURCE_TTS, token);
        buffers.record_monitor_sample(0.25);

        let mut power_light_sleep = false;
        let mut available = true;
        let mut device = Some(());
        let mut unavailable_failed_command = None;

        let (transitioned, failed_event) = enter_light_sleep(
            &mut power_light_sleep,
            &mut available,
            &mut device,
            &mut arbiter,
            &buffers,
            &mut playback_monitor,
            &mut unavailable_failed_command,
        );

        assert!(transitioned);
        assert_eq!(
            failed_event,
            Some(ArbiterEvent::TtsPlaybackFailed {
                command_id: cmd_id.clone()
            })
        );
        assert!(power_light_sleep);
        assert!(!available);
        assert!(device.is_none());
        assert_eq!(unavailable_failed_command.as_deref(), Some(cmd_id.as_str()));
        assert!(buffers.tts_is_empty());
        assert_eq!(buffers.active_consumption().0, crate::buffers::SOURCE_IDLE);
        assert!(buffers.drain_monitor_samples(16).is_empty());
        assert!(arbiter.command_ids().is_empty());

        let (second_transition, second_event) = enter_light_sleep(
            &mut power_light_sleep,
            &mut available,
            &mut device,
            &mut arbiter,
            &buffers,
            &mut playback_monitor,
            &mut unavailable_failed_command,
        );
        assert!(!second_transition);
        assert_eq!(second_event, None);
    }

    #[test]
    fn active_resume_reopens_only_when_device_is_closed() {
        let mut power_light_sleep = true;
        let closed_device: Option<()> = None;
        assert!(should_reopen_on_active(
            &mut power_light_sleep,
            &closed_device
        ));
        assert!(!power_light_sleep);

        let open_device = Some(());
        assert!(!should_reopen_on_active(
            &mut power_light_sleep,
            &open_device
        ));
        assert!(!power_light_sleep);

        // Even when booting in cycle_clip (power_light_sleep == false, device == None),
        // an explicit active update permits opening the device.
        let mut cycle_clip_sleep = false;
        assert!(should_reopen_on_active(
            &mut cycle_clip_sleep,
            &closed_device
        ));
        assert!(!cycle_clip_sleep);
    }

    #[test]
    fn light_sleep_clears_active_walkie_stream_and_keeps_device_closed() {
        let buffers = Arc::new(PlaybackBuffers::new(64, 64));
        let mut arbiter = SourceArbiter::new(48_000, buffers.clone(), Duration::from_millis(60));
        let mut playback_monitor = PlaybackMonitor::new(48_000);
        arbiter
            .accept(
                SourceFrame {
                    source: AudioSource::Walkie,
                    command_id: None,
                    frame_id: 0,
                    sample_rate: 48_000,
                    samples: vec![0.4; 8],
                    normalized_samples: 0,
                },
                Instant::now(),
            )
            .unwrap();
        assert!(buffers.walkie_is_active());

        let mut power_light_sleep = false;
        let mut available = true;
        let mut device = Some(());
        let mut unavailable_failed_command = None;

        let (transitioned, failed_event) = enter_light_sleep(
            &mut power_light_sleep,
            &mut available,
            &mut device,
            &mut arbiter,
            &buffers,
            &mut playback_monitor,
            &mut unavailable_failed_command,
        );

        assert!(transitioned);
        assert_eq!(failed_event, None);
        assert!(power_light_sleep);
        assert!(!available);
        assert!(device.is_none());
        assert!(!buffers.walkie_is_active());
        assert!(buffers.walkie_is_empty());
    }

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct EnvVarGuard {
        key: &'static str,
        previous: Option<String>,
    }

    impl EnvVarGuard {
        fn set(key: &'static str, value: Option<&str>) -> Self {
            let previous = std::env::var(key).ok();
            match value {
                Some(val) => std::env::set_var(key, val),
                None => std::env::remove_var(key),
            }
            Self { key, previous }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            match &self.previous {
                Some(val) => std::env::set_var(self.key, val),
                None => std::env::remove_var(self.key),
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum BootReport {
        Idle,
        Unavailable,
    }

    #[derive(Default)]
    struct RecordingBootReporter {
        events: Vec<BootReport>,
    }

    impl BootStateReporter for RecordingBootReporter {
        fn report_idle(
            &mut self,
            _command_ids: &std::collections::BTreeMap<u64, String>,
        ) -> Result<()> {
            self.events.push(BootReport::Idle);
            Ok(())
        }

        fn report_unavailable(&mut self) -> Result<()> {
            self.events.push(BootReport::Unavailable);
            Ok(())
        }
    }

    struct FakeOutputPlan {
        sample_rate: u32,
        fail_open: bool,
        open_calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl OutputPlanPort for FakeOutputPlan {
        type Device = ();

        fn sample_rate(&self) -> u32 {
            self.sample_rate
        }

        fn open(self, _buffers: Arc<PlaybackBuffers>, _volume: f32) -> Result<Self::Device> {
            self.open_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_open {
                return Err(eyre::eyre!("simulated audio output open failure"));
            }
            Ok(())
        }
    }

    #[test]
    fn cycle_clip_boot_skips_speaker_open_and_reports_unavailable() {
        let _lock = ENV_LOCK.lock().unwrap();
        let _guard = EnvVarGuard::set(
            "POWER_BOOT_MODE",
            Some(PowerBootMode::CycleClip.as_env_str()),
        );

        let probe_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let open_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut reporter = RecordingBootReporter::default();

        let state = boot_playback_with(
            is_cycle_clip_boot_mode(),
            1.0,
            || {
                probe_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(FakeOutputPlan {
                    sample_rate: 44_100,
                    fail_open: false,
                    open_calls: open_calls.clone(),
                })
            },
            &mut reporter,
        )
        .unwrap();

        assert_eq!(probe_calls.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert_eq!(open_calls.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert!(state.device.is_none());
        assert!(!state.available);
        assert_eq!(state.output_rate, DEFAULT_FALLBACK_OUTPUT_RATE);
        assert_eq!(reporter.events, vec![BootReport::Unavailable]);
    }

    #[test]
    fn normal_boot_opens_speaker_and_handles_open_failure() {
        let _lock = ENV_LOCK.lock().unwrap();

        for env_val in [None, Some(PowerBootMode::Awake.as_env_str())] {
            let _guard = EnvVarGuard::set("POWER_BOOT_MODE", env_val);
            let probe_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let open_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let mut reporter = RecordingBootReporter::default();

            let state = boot_playback_with(
                is_cycle_clip_boot_mode(),
                0.75,
                || {
                    probe_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Ok(FakeOutputPlan {
                        sample_rate: 44_100,
                        fail_open: false,
                        open_calls: open_calls.clone(),
                    })
                },
                &mut reporter,
            )
            .unwrap();

            assert_eq!(probe_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert_eq!(open_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert!(state.device.is_some());
            assert!(state.available);
            assert_eq!(state.output_rate, 44_100);
            assert_eq!(reporter.events, vec![BootReport::Idle]);
        }

        // Normal boot when open fails reports unavailable without crashing.
        let _guard = EnvVarGuard::set("POWER_BOOT_MODE", Some(PowerBootMode::Awake.as_env_str()));
        let open_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut reporter = RecordingBootReporter::default();
        let state = boot_playback_with(
            is_cycle_clip_boot_mode(),
            1.0,
            || {
                Ok(FakeOutputPlan {
                    sample_rate: 44_100,
                    fail_open: true,
                    open_calls: open_calls.clone(),
                })
            },
            &mut reporter,
        )
        .unwrap();
        assert_eq!(open_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(state.device.is_none());
        assert!(!state.available);
        assert_eq!(reporter.events, vec![BootReport::Unavailable]);
    }
}
