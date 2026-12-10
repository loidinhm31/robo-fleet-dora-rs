use std::sync::Arc;

use eyre::{eyre, Result};
use power_service::config::PowerConfig;
use power_service::dora_ctl::{DoraCliCtl, DoraCtl};
use power_service::orchestra_runner::{OrchestraRunnerOptions, OrchestraService};
use power_service::pruner::{OutPruner, ScriptOutPruner};
use power_service::rover_runner::{RoverRunnerOptions, RoverService};
use power_service::state_machine::{Clock, SystemClock, DEFAULT_STOP_GRACE_DURATION};
use power_service::zenoh_link::{zenoh_config_path_from_env, ZenohTimeoutConfig};
use robo_rover_lib::{init_tracing, PowerRole};
use tracing::info;

#[tokio::main]
async fn main() -> Result<()> {
    let _tracing_guard = init_tracing();

    let config = PowerConfig::from_env()?;
    let stop_on_exit = parse_stop_on_exit_env()?;
    let zenoh_config_path = zenoh_config_path_from_env();

    let dora_cli = DoraCliCtl::from_config(&config);
    let pruner_cli = ScriptOutPruner::from_config(&config);
    let zenoh_timeouts = ZenohTimeoutConfig::from_dora_bounds(
        &dora_cli,
        DEFAULT_STOP_GRACE_DURATION,
        pruner_cli.timeout,
    );
    let dora: Arc<dyn DoraCtl> = Arc::new(dora_cli);
    let pruner: Arc<dyn OutPruner> = Arc::new(pruner_cli);
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);

    match config.role {
        PowerRole::Orchestra => {
            let options = OrchestraRunnerOptions {
                stop_on_exit,
                zenoh_config_path,
                zenoh_timeouts,
                ..OrchestraRunnerOptions::default()
            };
            let service = OrchestraService::start(config, dora, pruner, clock, options).await?;
            wait_for_shutdown_signal().await;
            info!("shutdown signal received; stopping orchestra power_service");
            service.shutdown().await?;
        }
        PowerRole::Rover => {
            let options = RoverRunnerOptions {
                stop_on_exit,
                zenoh_config_path,
                ..RoverRunnerOptions::default()
            };
            let service = RoverService::start(config, dora, pruner, clock, options).await?;
            wait_for_shutdown_signal().await;
            info!("shutdown signal received; stopping rover power_service");
            service.shutdown().await?;
        }
    }

    Ok(())
}

fn parse_stop_on_exit_env() -> Result<bool> {
    match std::env::var("POWER_STOP_ON_EXIT") {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            other => Err(eyre!("invalid POWER_STOP_ON_EXIT value: '{other}'")),
        },
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(err) => Err(eyre!("failed to read POWER_STOP_ON_EXIT: {err}")),
    }
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        match signal(SignalKind::terminate()) {
            Ok(mut sigterm) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = sigterm.recv() => {}
                }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
