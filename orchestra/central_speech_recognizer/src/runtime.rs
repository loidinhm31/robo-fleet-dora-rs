use crate::audio_input::{parse_browser, parse_rover};
use crate::browser_control::handle_control;
use crate::config::SttConfig;
use crate::decoder::{self, DecodeSubmitter, SharedNode, SherpaDecoder, SubmitResult};
use crate::metrics::RuntimeMetrics;
use crate::segmenter::sherpa_factory;
use crate::session::{DecodeJob, SessionManager};
use crate::startup::{
    is_standby_boot_mode, load_stt_models, parse_power_mode_param, wait_for_initialization,
    EventSource, InFlightLoader, LoaderPoll, LoadingOutcome, NodePowerMode,
};
use crate::status::{build_status, emit_status, sanitize_startup_error, startup_profile};
use dora_node_api::{DoraNode, Event};
use eyre::{eyre, Result};
use robo_rover_lib::{SttProfile, SttState, SttStatus};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const STANDBY_LOADER_DRAIN_POLL: Duration = Duration::from_millis(200);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadyOutcome {
    Standby,
    Stop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StandbyOutcome {
    Activate,
    Stop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnavailableOutcome {
    Activate,
    Standby,
    Stop,
}

enum SttLifecycle<T> {
    Loading,
    Ready(T),
    Standby,
    Error(eyre::Report),
}

pub fn run() -> Result<()> {
    let (node, mut events) = DoraNode::init_from_env()?;
    let node = Arc::new(Mutex::new(node));
    let profile = startup_profile();
    let standby_boot = is_standby_boot_mode();

    run_lifecycle(
        &mut events,
        profile,
        standby_boot,
        load_stt_models,
        |status| emit_status(&node, status),
        |events, (config, models)| {
            drop(models.vad);
            let ready = build_status(SttState::Ready, config.models.profile, None);
            run_ready(node.clone(), events, config, models.recognizer, ready)
        },
    )
}

pub(crate) fn run_lifecycle<T, E, L, S, R>(
    events: &mut E,
    profile: SttProfile,
    standby_boot: bool,
    loader: L,
    mut emit: S,
    mut run_ready_fn: R,
) -> Result<()>
where
    T: Send + 'static,
    E: EventSource,
    L: Fn() -> Result<T> + Send + 'static + Clone,
    S: FnMut(&SttStatus) -> Result<()>,
    R: FnMut(&mut E, T) -> Result<ReadyOutcome>,
{
    let mut in_flight_loader: Option<InFlightLoader<Result<T>>> = None;
    let mut state = if standby_boot {
        SttLifecycle::Standby
    } else {
        SttLifecycle::Loading
    };

    let result = loop {
        state = match state {
            SttLifecycle::Loading => {
                let loading = build_status(SttState::Loading, profile, None);
                emit(&loading)?;
                match wait_for_initialization(
                    events,
                    &mut in_flight_loader,
                    loader.clone(),
                    || emit(&loading),
                )? {
                    LoadingOutcome::Initialized(Ok(loaded)) => SttLifecycle::Ready(loaded),
                    LoadingOutcome::Initialized(Err(err)) => SttLifecycle::Error(err),
                    LoadingOutcome::Standby => SttLifecycle::Standby,
                    LoadingOutcome::Stop => break Ok(()),
                }
            }
            SttLifecycle::Ready(loaded) => match run_ready_fn(events, loaded) {
                Ok(ReadyOutcome::Standby) => SttLifecycle::Standby,
                Ok(ReadyOutcome::Stop) => break Ok(()),
                Err(error) => SttLifecycle::Error(error),
            },
            SttLifecycle::Standby => {
                let standby = build_status(SttState::Standby, profile, None);
                match run_standby(events, &mut in_flight_loader, || emit(&standby))? {
                    StandbyOutcome::Activate => SttLifecycle::Loading,
                    StandbyOutcome::Stop => break Ok(()),
                }
            }
            SttLifecycle::Error(error) => {
                let message = sanitize_startup_error(&error);
                tracing::error!(error = %message, "central speech recognizer unavailable");
                let status = build_status(SttState::Error, profile, Some(message));
                emit(&status)?;
                match run_unavailable(events, || emit(&status))? {
                    UnavailableOutcome::Activate => SttLifecycle::Loading,
                    UnavailableOutcome::Standby => SttLifecycle::Standby,
                    UnavailableOutcome::Stop => break Ok(()),
                }
            }
        };
    };

    InFlightLoader::join_and_drop(&mut in_flight_loader);
    result
}

fn run_ready(
    node: SharedNode,
    events: &mut impl EventSource,
    config: SttConfig,
    recognizer: sherpa_onnx::OfflineRecognizer,
    status: SttStatus,
) -> Result<ReadyOutcome> {
    let factory = sherpa_factory(config.clone());
    let mut sessions = SessionManager::new(factory);
    let (submitter, worker) = decoder::spawn(
        config.decode_queue_capacity,
        Box::new(SherpaDecoder::new(recognizer)),
        config.models.profile,
        node.clone(),
    )?;
    if let Err(err) = emit_status(&node, &status) {
        drop(submitter);
        let _ = worker.join();
        return Err(err);
    }
    let mut metrics = RuntimeMetrics::new();
    let mut outcome = ReadyOutcome::Stop;

    while let Some(event) = events.recv_event_timeout(Duration::from_secs(1)) {
        match event {
            Event::Input { id, metadata, data } => {
                let result = match id.as_str() {
                    "audio_rover" => parse_rover(&metadata.parameters, data.as_array().as_ref())
                        .and_then(|input| sessions.accept_rover(input))
                        .map(|frame| record_outcome(frame, &submitter, &mut metrics)),
                    "audio_browser" => {
                        parse_browser(&metadata.parameters, data.as_array().as_ref())
                            .and_then(|input| sessions.accept_browser(input))
                            .map(|frame| record_outcome(frame, &submitter, &mut metrics))
                    }
                    "browser_control" => handle_control(data.as_array().as_ref(), &mut sessions)
                        .map(|frame| record_non_frame_outcome(frame, &submitter, &mut metrics)),
                    "stt_status_request" => emit_status(&node, &status),
                    other => Err(eyre!("unexpected central STT input: {other}")),
                };
                if let Err(error) = result {
                    metrics.validation_errors += 1;
                    tracing::warn!(input = %id, %error, "rejected central STT input");
                }
            }
            Event::ParamUpdate { key, value } => {
                if matches!(
                    parse_power_mode_param(&key, &value),
                    Some(NodePowerMode::Standby | NodePowerMode::Light)
                ) {
                    outcome = ReadyOutcome::Standby;
                    break;
                }
            }
            Event::Stop(_) => break,
            Event::InputClosed { id } => {
                if closes_browser_sessions(id.as_str()) {
                    let jobs = sessions.flush_all_browsers();
                    submit_jobs(jobs, &submitter, &mut metrics);
                }
                tracing::debug!(input = %id, "central STT input closed");
            }
            Event::Error(error) if is_timeout_error(&error) => {}
            Event::Error(error) => tracing::warn!(%error, "central STT event stream error"),
            _ => {}
        }
        metrics.log_if_due();
    }
    submit_jobs(sessions.flush_all_browsers(), &submitter, &mut metrics);
    drop(submitter);
    if worker.join().is_err() {
        tracing::error!("Sherpa decode worker panicked");
    }
    drop(sessions);
    metrics.log_shutdown();
    Ok(outcome)
}

pub(crate) fn run_standby<T, E, S>(
    events: &mut E,
    in_flight_loader: &mut Option<InFlightLoader<T>>,
    mut emit_standby: S,
) -> Result<StandbyOutcome>
where
    E: EventSource,
    S: FnMut() -> Result<()>,
{
    emit_standby()?;
    let mut rejected_audio = 0u64;
    loop {
        drain_completed_loader(in_flight_loader);
        let next_event = if in_flight_loader.is_some() {
            events.recv_event_timeout(STANDBY_LOADER_DRAIN_POLL)
        } else {
            events.recv_event()
        };
        let Some(event) = next_event else {
            return Ok(StandbyOutcome::Stop);
        };
        match event {
            Event::Input { id, .. } if id.as_str() == "stt_status_request" => emit_standby()?,
            Event::Input { id, .. } => {
                rejected_audio += 1;
                tracing::warn!(
                    input = %id,
                    rejected_audio,
                    "speech input rejected while STT in standby"
                );
            }
            Event::ParamUpdate { key, value } => {
                if matches!(
                    parse_power_mode_param(&key, &value),
                    Some(NodePowerMode::Active)
                ) {
                    return Ok(StandbyOutcome::Activate);
                }
            }
            Event::Stop(_) => return Ok(StandbyOutcome::Stop),
            Event::Error(error) if is_timeout_error(&error) => {}
            Event::Error(error) => {
                tracing::warn!(%error, "central STT event stream error in standby")
            }
            _ => {}
        }
    }
}

fn drain_completed_loader<T>(in_flight_loader: &mut Option<InFlightLoader<T>>) {
    if in_flight_loader.is_none() {
        return;
    }
    match InFlightLoader::poll_take(in_flight_loader) {
        LoaderPoll::Pending => {}
        LoaderPoll::Ready(result) => {
            drop(result);
            tracing::debug!("dropped completed Sherpa models while in standby");
        }
        LoaderPoll::Disconnected => {
            tracing::debug!("in-flight Sherpa loader disconnected while in standby");
        }
    }
}

fn closes_browser_sessions(input_id: &str) -> bool {
    matches!(input_id, "audio_browser" | "browser_control")
}

fn is_timeout_error(error: &str) -> bool {
    error.starts_with("Timeout event stream error:")
}

fn run_unavailable<E, S>(events: &mut E, mut emit_error: S) -> Result<UnavailableOutcome>
where
    E: EventSource,
    S: FnMut() -> Result<()>,
{
    let mut rejected_audio = 0u64;
    while let Some(event) = events.recv_event() {
        match event {
            Event::Input { id, .. } if id.as_str() == "stt_status_request" => emit_error()?,
            Event::Input { id, .. } => {
                rejected_audio += 1;
                tracing::warn!(input = %id, rejected_audio, "speech input rejected while STT unavailable");
            }
            Event::ParamUpdate { key, value } => match parse_power_mode_param(&key, &value) {
                Some(NodePowerMode::Active) => return Ok(UnavailableOutcome::Activate),
                Some(NodePowerMode::Standby | NodePowerMode::Light) => {
                    return Ok(UnavailableOutcome::Standby);
                }
                None => {}
            },
            Event::Stop(_) => return Ok(UnavailableOutcome::Stop),
            Event::Error(error) if is_timeout_error(&error) => {}
            Event::Error(error) => {
                tracing::warn!(%error, "central STT event stream error while unavailable")
            }
            _ => {}
        }
    }
    Ok(UnavailableOutcome::Stop)
}

fn record_outcome(
    outcome: crate::session::FrameOutcome,
    submitter: &DecodeSubmitter,
    metrics: &mut RuntimeMetrics,
) {
    metrics.frames += 1;
    metrics.sequence_resets += u64::from(outcome.sequence_reset);
    submit_jobs(outcome.jobs, submitter, metrics);
}

fn record_non_frame_outcome(
    outcome: crate::session::FrameOutcome,
    submitter: &DecodeSubmitter,
    metrics: &mut RuntimeMetrics,
) {
    metrics.sequence_resets += u64::from(outcome.sequence_reset);
    submit_jobs(outcome.jobs, submitter, metrics);
}

fn submit_jobs(jobs: Vec<DecodeJob>, submitter: &DecodeSubmitter, metrics: &mut RuntimeMetrics) {
    for job in jobs {
        metrics.speech_segments += 1;
        match submitter.try_submit(job) {
            SubmitResult::Submitted => {}
            SubmitResult::Full | SubmitResult::Disconnected => {
                metrics.queue_drops += 1;
                tracing::warn!(
                    "dropping newest speech segment because decode queue is unavailable"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests;
