use crate::config::SttConfig;
use crate::native::{self, NativeModels};
use dora_node_api::{Event, EventStream, TryRecvError};
use eyre::{eyre, Result};
use robo_rover_lib::types::PowerBootMode;
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::Duration;

const POWER_BOOT_MODE_ENV: &str = "POWER_BOOT_MODE";
const POWER_MODE_PARAM_KEY: &str = "power_mode";
const LOADING_POLL_INTERVAL: Duration = Duration::from_millis(10);

pub(crate) type Initialization = Result<(SttConfig, NativeModels)>;

/// Runtime power mode accepted via Dora `Event::ParamUpdate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NodePowerMode {
    Active,
    Light,
    Standby,
}

/// Parses `power_mode` runtime parameters (`active|light|standby`), ignoring unknown keys.
pub(crate) fn parse_power_mode_param(
    key: &str,
    value: &serde_json::Value,
) -> Option<NodePowerMode> {
    if key != POWER_MODE_PARAM_KEY {
        return None;
    }
    match value.as_str() {
        Some("active") => Some(NodePowerMode::Active),
        Some("light") => Some(NodePowerMode::Light),
        Some("standby") => Some(NodePowerMode::Standby),
        Some(other) => {
            tracing::warn!(key, value = other, "ignoring unknown power_mode value");
            None
        }
        None => {
            tracing::warn!(key, %value, "ignoring non-string power_mode value");
            None
        }
    }
}

pub(crate) fn is_standby_boot_mode() -> bool {
    is_standby_boot_mode_value(std::env::var(POWER_BOOT_MODE_ENV).ok().as_deref())
}

pub(crate) fn is_standby_boot_mode_value(value: Option<&str>) -> bool {
    value == Some(PowerBootMode::Standby.as_env_str())
}

/// Abstraction over `dora_node_api::EventStream` to allow deterministic lifecycle tests.
pub(crate) trait EventSource {
    fn recv_event(&mut self) -> Option<Event>;
    fn recv_event_timeout(&mut self, dur: Duration) -> Option<Event>;
    fn try_recv_event(&mut self) -> std::result::Result<Event, TryRecvError>;
}

impl EventSource for EventStream {
    fn recv_event(&mut self) -> Option<Event> {
        self.recv()
    }

    fn recv_event_timeout(&mut self, dur: Duration) -> Option<Event> {
        self.recv_timeout(dur)
    }

    fn try_recv_event(&mut self) -> std::result::Result<Event, TryRecvError> {
        self.try_recv()
    }
}

pub(crate) enum LoaderPoll<T> {
    Pending,
    Ready(T),
    Disconnected,
}

/// Single in-flight background model loader handle retained across `Loading <-> Standby` bounces.
pub(crate) struct InFlightLoader<T = Initialization> {
    handle: JoinHandle<()>,
    rx: mpsc::Receiver<T>,
}

impl<T> InFlightLoader<T> {
    /// Spawns `"sherpa-model-loader"` only when no loader is currently retained; returns `true` if spawned.
    pub(crate) fn spawn_or_reuse<F>(slot: &mut Option<Self>, loader: F) -> Result<bool>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        if slot.is_some() {
            tracing::debug!("reusing existing in-flight sherpa-model-loader thread");
            return Ok(false);
        }
        let (sender, receiver) = mpsc::sync_channel(1);
        let handle = std::thread::Builder::new()
            .name("sherpa-model-loader".into())
            .spawn(move || {
                let result = loader();
                let _ = sender.send(result);
            })?;
        *slot = Some(Self {
            handle,
            rx: receiver,
        });
        Ok(true)
    }

    /// Polls the retained loader without blocking and joins its thread once a result or disconnect is observed.
    pub(crate) fn poll_take(slot: &mut Option<Self>) -> LoaderPoll<T> {
        let Some(loader) = slot.as_ref() else {
            return LoaderPoll::Disconnected;
        };
        match loader.rx.try_recv() {
            Ok(result) => {
                let loader = slot.take().expect("loader checked as Some");
                if loader.handle.join().is_err() {
                    tracing::error!("sherpa-model-loader thread panicked");
                }
                LoaderPoll::Ready(result)
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                let loader = slot.take().expect("loader checked as Some");
                if loader.handle.join().is_err() {
                    tracing::error!("sherpa-model-loader thread panicked");
                }
                LoaderPoll::Disconnected
            }
            Err(mpsc::TryRecvError::Empty) => LoaderPoll::Pending,
        }
    }

    /// Drops the receiver and joins any in-flight loader thread before node shutdown.
    pub(crate) fn join_and_drop(slot: &mut Option<Self>) {
        if let Some(loader) = slot.take() {
            drop(loader.rx);
            if loader.handle.join().is_err() {
                tracing::error!("sherpa-model-loader thread panicked");
            }
        }
    }
}

pub(crate) fn load_stt_models() -> Initialization {
    SttConfig::from_env()
        .map_err(eyre::Report::from)
        .and_then(|config| native::load_models(&config).map(|models| (config, models)))
}

pub(crate) enum LoadingOutcome<T> {
    Initialized(Result<T>),
    Standby,
    Stop,
}

pub(crate) fn wait_for_initialization<T, E, F, S>(
    events: &mut E,
    in_flight_loader: &mut Option<InFlightLoader<Result<T>>>,
    loader: F,
    mut emit_loading: S,
) -> Result<LoadingOutcome<T>>
where
    T: Send + 'static,
    E: EventSource,
    F: FnOnce() -> Result<T> + Send + 'static,
    S: FnMut() -> Result<()>,
{
    InFlightLoader::spawn_or_reuse(in_flight_loader, loader)?;
    let mut rejected_audio = 0u64;
    loop {
        match InFlightLoader::poll_take(in_flight_loader) {
            LoaderPoll::Ready(result) => return Ok(LoadingOutcome::Initialized(result)),
            LoaderPoll::Disconnected => {
                return Ok(LoadingOutcome::Initialized(Err(eyre!(
                    "speech model loader stopped unexpectedly"
                ))));
            }
            LoaderPoll::Pending => {}
        }
        match events.try_recv_event() {
            Ok(Event::Input { id, .. }) if id.as_str() == "stt_status_request" => {
                emit_loading()?;
            }
            Ok(Event::Input { id, .. }) => {
                rejected_audio += 1;
                tracing::warn!(input = %id, rejected_audio, "speech input rejected while STT is loading");
            }
            Ok(Event::ParamUpdate { key, value }) => {
                if matches!(
                    parse_power_mode_param(&key, &value),
                    Some(NodePowerMode::Standby | NodePowerMode::Light)
                ) {
                    return Ok(LoadingOutcome::Standby);
                }
            }
            Ok(Event::Stop(_)) | Err(TryRecvError::Closed) => return Ok(LoadingOutcome::Stop),
            Err(TryRecvError::Empty) => std::thread::sleep(LOADING_POLL_INTERVAL),
            Ok(_) => {}
        }
    }
}

#[cfg(test)]
mod tests;
