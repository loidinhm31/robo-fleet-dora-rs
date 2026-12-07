//! Centralized tracing initialization for all Dora nodes.
//!
//! Installs ONE process-wide (global) subscriber, the same approach dora's own
//! `dora-tracing` crate uses (`set_global_default`). A thread-local subscriber
//! (`set_default`) would silently drop every log emitted from tokio worker
//! threads and spawned tasks, e.g. the web_bridge Socket.IO server task.

use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::EnvFilter;

/// Marker returned by [`init_tracing`]; keeps call sites (`let _guard = ...`)
/// unchanged. The global subscriber lives for the whole process, so dropping
/// this value has no effect.
#[must_use = "bind to `_guard` at the top of main() for readability"]
pub struct TracingGuard;

/// Initialize tracing with a global subscriber.
///
/// - Respects `RUST_LOG` (defaults to `info`).
/// - Bridges `log` crate records into tracing (via `tracing-log`), so
///   dependencies that use `log::` macros are not lost.
/// - Idempotent: if a global subscriber is already installed (e.g. a second
///   call, or a host that set its own) the existing one is kept.
/// - Output is plain text on stdout; `dora logs` captures it as node stdout.
///
/// # Example
/// ```no_run
/// use robo_rover_lib::init_tracing;
///
/// fn main() {
///     let _guard = init_tracing();
///     // Your node code here
/// }
/// ```
pub fn init_tracing() -> TracingGuard {
    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    let fmt_layer = tracing_subscriber::fmt::layer()
        .with_target(false)
        .with_file(false)
        .with_line_number(false);

    // `try_init` = set_global_default + LogTracer; Err only if already set.
    let _ = tracing_subscriber::registry()
        .with(env_filter)
        .with(fmt_layer)
        .try_init();

    // Automatically configure XDG_RUNTIME_DIR on Unix if not set
    #[cfg(unix)]
    {
        if std::env::var("XDG_RUNTIME_DIR").is_err() {
            extern "C" {
                fn getuid() -> u32;
            }
            let uid = unsafe { getuid() };
            let path = format!("/run/user/{}", uid);
            if std::path::Path::new(&path).exists() {
                std::env::set_var("XDG_RUNTIME_DIR", &path);
                tracing::info!("XDG_RUNTIME_DIR was not set. Automatically configured to '{}' for audio services", path);
            } else {
                tracing::warn!("XDG_RUNTIME_DIR was not set and '{}' does not exist. ALSA/PipeWire/PulseAudio may fail.", path);
            }
        }
    }

    TracingGuard
}
