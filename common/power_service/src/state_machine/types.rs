use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use robo_rover_lib::types::{PowerCommandReply, PowerCommandRequest, PowerStateSnapshot};

/// Rover node IDs accepting `Event::ParamUpdate { key: "power_mode", value: "light"|"active" }`.
pub const ROVER_HEAVY_NODE_IDS: [&str; 4] = [
    "gst-camera",
    "audio-capture",
    "audio-playback",
    "edge-voice",
];

/// Orchestra STT node ID accepting `Event::ParamUpdate { key: "power_mode", value: "standby"|"active" }`.
pub const ORCHESTRA_STT_NODE_ID: &str = "central-speech-recognizer";

/// Dora runtime parameter key for node power mode transitions.
pub const POWER_MODE_PARAM_KEY: &str = "power_mode";
/// JSON string literal `"active"` passed to `dora param set`.
pub const POWER_MODE_ACTIVE_JSON: &str = "\"active\"";
/// JSON string literal `"light"` passed to `dora param set`.
pub const POWER_MODE_LIGHT_JSON: &str = "\"light\"";
/// JSON string literal `"standby"` passed to `dora param set`.
pub const POWER_MODE_STANDBY_JSON: &str = "\"standby\"";

/// Default grace duration passed to `dora stop --grace-duration`.
pub const DEFAULT_STOP_GRACE_DURATION: Duration = Duration::from_secs(20);
/// Hard safety guard duration (seconds) for an in-flight `CycleClip`.
pub const CYCLE_CLIP_GUARD_SECS: u64 = 60;
/// Maximum ahead-of-Orchestra Rover clock skew accepted for pubsub/watermark updates (24 h).
///
/// Tolerates timezone misconfigurations (+/-14 h) while preventing forged `u64::MAX`,
/// unit-mismatch, or far-future timestamps from latching the per-rover watermark.
pub const MAX_ROVER_CLOCK_FUTURE_SKEW_MS: u64 = 24 * 60 * 60 * 1_000;
/// Elapsed Orchestra time without a current-boot heartbeat/reply before an active `boot_id`
/// is treated as stale and may be retired by an older-timestamp unknown `boot_id` (65 s:
/// two 30 s heartbeat intervals plus 5 s jitter margin).
pub const ACTIVE_BOOT_STALE_MS: u64 = 65_000;

/// Wall-clock abstraction injected into the FSM for deterministic unit testing.
pub trait Clock: Send + Sync {
    fn now_ms(&self) -> u64;
}

/// Production [`Clock`] backed by `std::time::SystemTime`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0)
    }
}

/// Controllable [`Clock`] for deterministic FSM and actor tests.
#[derive(Debug, Clone)]
pub struct ManualClock {
    now_ms: Arc<AtomicU64>,
}

impl ManualClock {
    pub fn new(initial_ms: u64) -> Self {
        Self {
            now_ms: Arc::new(AtomicU64::new(initial_ms)),
        }
    }

    pub fn set_ms(&self, ms: u64) {
        self.now_ms.store(ms, Ordering::SeqCst);
    }

    pub fn advance_ms(&self, delta_ms: u64) -> u64 {
        self.now_ms.fetch_add(delta_ms, Ordering::SeqCst) + delta_ms
    }

    pub fn advance_secs(&self, delta_secs: u64) -> u64 {
        self.advance_ms(delta_secs.saturating_mul(1_000))
    }
}

impl Default for ManualClock {
    fn default() -> Self {
        Self::new(1_700_000_000_000)
    }
}

impl Clock for ManualClock {
    fn now_ms(&self) -> u64 {
        self.now_ms.load(Ordering::SeqCst)
    }
}

/// Serialized input events processed by [`crate::state_machine::PowerActor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PowerEvent {
    Command(PowerCommandRequest),
    CycleTick {
        entity_id: String,
        cycle_id: String,
        clip_seconds: u64,
    },
    CycleDone {
        entity_id: String,
        cycle_id: String,
        succeeded: bool,
        detail: Option<String>,
    },
    CycleTimeout {
        entity_id: String,
        cycle_id: String,
    },
    PartitionAutoWake {
        entity_id: String,
    },
    RoverStateReported {
        snapshot: PowerStateSnapshot,
    },
    RoverUnreachable {
        entity_id: String,
        detail: Option<String>,
    },
}

impl PowerEvent {
    /// Target rover `entity_id` for routing and per-entity actor serialization.
    pub fn entity_id(&self) -> &str {
        match self {
            Self::Command(req) => &req.entity_id,
            Self::CycleTick { entity_id, .. }
            | Self::CycleDone { entity_id, .. }
            | Self::CycleTimeout { entity_id, .. }
            | Self::PartitionAutoWake { entity_id }
            | Self::RoverUnreachable { entity_id, .. } => entity_id,
            Self::RoverStateReported { snapshot } => &snapshot.entity_id,
        }
    }
}

/// Result of handling one [`PowerEvent`] inside the serialized FSM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransitionOutcome {
    pub reply: PowerCommandReply,
    pub snapshot: Option<PowerStateSnapshot>,
    pub state_changed: bool,
    pub cycle_guard_deadline_ms: Option<u64>,
    pub cancel_cycle_timer: bool,
}

/// Transport-layer error returned by [`RoverCommandSink`] in Phase 02 / mocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoverTransportError {
    Timeout(String),
    Unreachable(String),
}

impl fmt::Display for RoverTransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout(msg) => write!(f, "rover command timed out: {msg}"),
            Self::Unreachable(msg) => write!(f, "rover unreachable: {msg}"),
        }
    }
}

impl std::error::Error for RoverTransportError {}

/// Phase 02 integration boundary for forwarding commands from Orchestra to a Rover.
#[async_trait]
pub trait RoverCommandSink: Send + Sync {
    async fn send_command(&self, req: &PowerCommandRequest) -> eyre::Result<PowerCommandReply>;
}
