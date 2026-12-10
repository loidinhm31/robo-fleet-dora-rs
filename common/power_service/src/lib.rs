//! Always-on power service: config, Dora CLI adapter, state persistence,
//! log pruning, power state machine, Zenoh control link, HTTP/SSE server, and runners.

pub mod config;
pub mod dora_ctl;
pub mod http_server;
pub mod orchestra_runner;
pub mod persistence;
pub mod pruner;
pub mod rover_runner;
pub mod state_machine;
pub mod zenoh_link;
