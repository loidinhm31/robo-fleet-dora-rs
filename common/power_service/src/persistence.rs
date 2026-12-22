use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use eyre::WrapErr;
use robo_rover_lib::types::PowerStateSnapshot;
use serde::{Deserialize, Serialize};
use tracing::warn;

/// Schema version for persisted [`PersistedPowerState`] files on disk.
pub const PERSISTED_POWER_STATE_VERSION: u8 = 1;

/// On-disk power state persisted atomically across `power_service` restarts.
///
/// An entity missing from `rovers` implicitly defaults to `PowerMode::Active`
/// when reconciled by the state machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistedPowerState {
    pub version: u8,
    #[serde(default)]
    pub rovers: BTreeMap<String, PowerStateSnapshot>,
}

impl Default for PersistedPowerState {
    fn default() -> Self {
        Self {
            version: PERSISTED_POWER_STATE_VERSION,
            rovers: BTreeMap::new(),
        }
    }
}

impl PersistedPowerState {
    /// Create an empty persisted state at [`PERSISTED_POWER_STATE_VERSION`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Look up the last persisted snapshot for `entity_id`, if present.
    pub fn get(&self, entity_id: &str) -> Option<&PowerStateSnapshot> {
        self.rovers.get(entity_id)
    }

    /// Insert or replace the persisted snapshot keyed by `snapshot.entity_id`.
    pub fn set(&mut self, snapshot: PowerStateSnapshot) {
        self.rovers.insert(snapshot.entity_id.clone(), snapshot);
    }
}

/// Atomic JSON file store for [`PersistedPowerState`].
///
/// Both [`Self::load`] and [`Self::save`] perform synchronous `std::fs` I/O
/// and can be called directly or inside `tokio::task::spawn_blocking`.
#[derive(Debug, Clone)]
pub struct PowerStateStore {
    path: PathBuf,
}

impl PowerStateStore {
    /// Create a store backed by `path`.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Return the configured state file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load persisted state from disk, falling back to [`PersistedPowerState::default`].
    ///
    /// - Missing file -> returns empty default state (`Active` fallback).
    /// - Unparseable JSON or unsupported version -> quarantines the file to
    ///   `<path>.corrupt` (overwriting any older `.corrupt`), logs `warn!`, and
    ///   returns empty default state.
    pub fn load(&self) -> PersistedPowerState {
        let bytes = match fs::read(&self.path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == ErrorKind::NotFound => return PersistedPowerState::default(),
            Err(err) => {
                warn!(
                    path = %self.path.display(),
                    error = %err,
                    "failed to read power state file; falling back to default"
                );
                return PersistedPowerState::default();
            }
        };

        let state: PersistedPowerState = match serde_json::from_slice(&bytes) {
            Ok(state) => state,
            Err(err) => {
                quarantine_corrupt(&self.path, &format!("unparseable JSON: {err}"));
                return PersistedPowerState::default();
            }
        };

        if state.version != PERSISTED_POWER_STATE_VERSION {
            quarantine_corrupt(
                &self.path,
                &format!("unsupported version {}", state.version),
            );
            return PersistedPowerState::default();
        }

        state
    }

    /// Atomically persist `state` via `<path>.tmp.<pid>` + `sync_all()` + `fs::rename`.
    pub fn save(&self, state: &PersistedPowerState) -> eyre::Result<()> {
        if let Some(parent) = non_empty_parent(&self.path) {
            fs::create_dir_all(parent).wrap_err_with(|| {
                format!(
                    "failed to create power state directory {}",
                    parent.display()
                )
            })?;
        }

        let bytes = serde_json::to_vec_pretty(state)
            .wrap_err("failed to serialize persisted power state")?;
        let tmp_path = tmp_path_for(&self.path);

        let write_result = (|| -> eyre::Result<()> {
            let mut file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp_path)
                .wrap_err_with(|| {
                    format!("failed to create temp power state {}", tmp_path.display())
                })?;
            file.write_all(&bytes)
                .wrap_err_with(|| format!("failed to write {}", tmp_path.display()))?;
            file.sync_all()
                .wrap_err_with(|| format!("failed to sync {}", tmp_path.display()))?;
            drop(file);
            fs::rename(&tmp_path, &self.path).wrap_err_with(|| {
                format!(
                    "failed to rename {} -> {}",
                    tmp_path.display(),
                    self.path.display()
                )
            })?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        sync_parent_dir(&self.path);
        Ok(())
    }
}

fn non_empty_parent(path: &Path) -> Option<&Path> {
    path.parent().filter(|p| !p.as_os_str().is_empty())
}

fn tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(format!(".tmp.{}", std::process::id()));
    PathBuf::from(os)
}

fn corrupt_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".corrupt");
    PathBuf::from(os)
}

fn quarantine_corrupt(path: &Path, reason: &str) {
    let corrupt_path = corrupt_path_for(path);
    match fs::rename(path, &corrupt_path) {
        Ok(()) => warn!(
            path = %path.display(),
            corrupt_path = %corrupt_path.display(),
            reason,
            "quarantined corrupt power state file; falling back to default"
        ),
        Err(err) => warn!(
            path = %path.display(),
            corrupt_path = %corrupt_path.display(),
            reason,
            rename_error = %err,
            "failed to quarantine corrupt power state file; falling back to default"
        ),
    }
}

#[cfg(unix)]
fn sync_parent_dir(path: &Path) {
    let dir = non_empty_parent(path).unwrap_or_else(|| Path::new("."));
    if let Ok(handle) = File::open(dir) {
        let _ = handle.sync_all();
    }
}

#[cfg(not(unix))]
fn sync_parent_dir(_path: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;
    use robo_rover_lib::types::{
        PowerMode, PowerReason, PowerRole, DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
        POWER_PROTOCOL_VERSION,
    };
    use tempfile::TempDir;

    fn sample_snapshot(entity_id: &str, mode: PowerMode) -> PowerStateSnapshot {
        PowerStateSnapshot {
            protocol_version: POWER_PROTOCOL_VERSION,
            entity_id: entity_id.to_string(),
            role: PowerRole::Orchestra,
            mode,
            reason: PowerReason::Manual,
            cycle_interval_s: DEFAULT_STANDBY_CYCLE_INTERVAL_SECS,
            next_cycle_at_ms: Some(1_720_000_900_000),
            active_cycle_id: None,
            last_error: None,
            updated_at_ms: 1_720_000_000_000,
            boot_id: None,
        }
    }

    #[test]
    fn missing_file_loads_default_empty_state() {
        let dir = TempDir::new().unwrap();
        let store = PowerStateStore::new(dir.path().join("power-state.json"));

        let loaded = store.load();
        assert_eq!(loaded, PersistedPowerState::default());
        assert_eq!(loaded.version, PERSISTED_POWER_STATE_VERSION);
        assert!(loaded.rovers.is_empty());
        assert!(loaded.get("rover-kiwi").is_none());
    }

    #[test]
    fn save_and_load_round_trip_with_helpers() {
        let dir = TempDir::new().unwrap();
        let store = PowerStateStore::new(dir.path().join("power-state.json"));

        let mut state = PersistedPowerState::new();
        let snap = sample_snapshot("rover-kiwi", PowerMode::Standby);
        state.set(snap.clone());
        assert_eq!(state.get("rover-kiwi"), Some(&snap));

        store.save(&state).unwrap();
        let loaded = store.load();
        assert_eq!(loaded, state);
        assert_eq!(loaded.get("rover-kiwi"), Some(&snap));
    }

    #[test]
    fn corrupt_json_is_quarantined_and_overwrites_older_corrupt() {
        let dir = TempDir::new().unwrap();
        let state_path = dir.path().join("power-state.json");
        let corrupt_path = corrupt_path_for(&state_path);
        fs::write(&corrupt_path, b"old-corrupt").unwrap();
        fs::write(&state_path, b"{not valid json").unwrap();

        let store = PowerStateStore::new(&state_path);
        let loaded = store.load();

        assert_eq!(loaded, PersistedPowerState::default());
        assert!(!state_path.exists());
        assert_eq!(fs::read(&corrupt_path).unwrap(), b"{not valid json");
    }

    #[test]
    fn unsupported_version_is_quarantined() {
        let dir = TempDir::new().unwrap();
        let state_path = dir.path().join("power-state.json");
        let corrupt_path = corrupt_path_for(&state_path);
        let payload = br#"{"version":99,"rovers":{}}"#;
        fs::write(&state_path, payload).unwrap();

        let store = PowerStateStore::new(&state_path);
        let loaded = store.load();

        assert_eq!(loaded, PersistedPowerState::default());
        assert!(!state_path.exists());
        assert_eq!(fs::read(&corrupt_path).unwrap(), payload);
    }

    #[test]
    fn atomic_save_leaves_no_tmp_files_and_replaces_previous() {
        let dir = TempDir::new().unwrap();
        let store = PowerStateStore::new(dir.path().join("power-state.json"));

        let mut first = PersistedPowerState::new();
        first.set(sample_snapshot("rover-kiwi", PowerMode::LightSleep));
        store.save(&first).unwrap();

        let mut second = PersistedPowerState::new();
        second.set(sample_snapshot("rover-kiwi", PowerMode::Standby));
        store.save(&second).unwrap();

        assert_eq!(store.load(), second);

        let entries: Vec<String> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["power-state.json".to_string()]);
    }

    #[test]
    fn save_auto_creates_nested_parent_directories() {
        let dir = TempDir::new().unwrap();
        let nested = dir.path().join("nested/state/dir/power-state.json");
        let store = PowerStateStore::new(&nested);

        let state = PersistedPowerState::new();
        store.save(&state).unwrap();

        assert!(nested.exists());
        assert_eq!(store.load(), state);
    }
}
