//! Always-on power service core: config, Dora CLI adapter, state persistence,
//! log pruning and the power state machine. Zenoh/HTTP wiring lands in Phase 02.

pub mod config;
pub mod dora_ctl;
pub mod persistence;
pub mod pruner;
pub mod state_machine;
