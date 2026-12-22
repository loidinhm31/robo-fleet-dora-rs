use std::path::PathBuf;

use eyre::{eyre, Result};
use robo_rover_lib::{
    validate_cycle_clip_seconds, validate_power_entity_id, PowerRole, DEFAULT_CYCLE_CLIP_SECONDS,
    DEFAULT_PARTITION_WAKE_SECS,
};

const DEFAULT_PRUNE_KEEP: usize = 10;

pub(super) fn parse_role(raw: Option<String>) -> Result<PowerRole> {
    let value =
        raw.ok_or_else(|| eyre!("POWER_ROLE is required (expected 'orchestra' or 'rover')"))?;
    match value.trim().to_ascii_lowercase().as_str() {
        "orchestra" => Ok(PowerRole::Orchestra),
        "rover" => Ok(PowerRole::Rover),
        other => Err(eyre!(
            "invalid POWER_ROLE '{other}': expected 'orchestra' or 'rover'"
        )),
    }
}

pub(super) fn parse_entities<F>(role: PowerRole, lookup: &F) -> Result<(String, Vec<String>)>
where
    F: Fn(&str) -> Option<String>,
{
    let raw_entity = lookup("ENTITY_ID");
    match role {
        PowerRole::Rover => {
            let entity = raw_entity
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| eyre!("ENTITY_ID is required when POWER_ROLE=rover"))?;
            validate_power_entity_id(&entity).map_err(|e| eyre!("invalid ENTITY_ID: {e}"))?;
            let managed = vec![entity.clone()];
            Ok((entity, managed))
        }
        PowerRole::Orchestra => {
            let entity_id = match raw_entity {
                Some(raw) => {
                    let trimmed = raw.trim().to_string();
                    if trimmed.is_empty() {
                        return Err(eyre!("ENTITY_ID must not be empty when set"));
                    }
                    validate_power_entity_id(&trimmed)
                        .map_err(|e| eyre!("invalid ENTITY_ID: {e}"))?;
                    trimmed
                }
                None => "orchestra".to_string(),
            };

            let managed_rovers = match lookup("POWER_MANAGED_ROVERS") {
                Some(raw) => parse_rover_list(&raw)?,
                None => match lookup("ENTITY_ID") {
                    Some(raw) => {
                        let fallback = raw.trim().to_string();
                        validate_power_entity_id(&fallback)
                            .map_err(|e| eyre!("invalid ENTITY_ID fallback: {e}"))?;
                        vec![fallback]
                    }
                    None => {
                        return Err(eyre!(
                            "POWER_MANAGED_ROVERS (or fallback ENTITY_ID) is required when POWER_ROLE=orchestra"
                        ))
                    }
                },
            };
            Ok((entity_id, managed_rovers))
        }
    }
}

fn parse_rover_list(raw: &str) -> Result<Vec<String>> {
    if raw.trim().is_empty() {
        return Err(eyre!("POWER_MANAGED_ROVERS must not be empty"));
    }
    let mut rovers = Vec::new();
    for segment in raw.split(',') {
        let id = segment.trim();
        validate_power_entity_id(id)
            .map_err(|e| eyre!("invalid rover entity in POWER_MANAGED_ROVERS: {e}"))?;
        if !rovers.iter().any(|existing| existing == id) {
            rovers.push(id.to_string());
        }
    }
    if rovers.is_empty() {
        return Err(eyre!(
            "POWER_MANAGED_ROVERS must contain at least one entity"
        ));
    }
    Ok(rovers)
}

pub(super) fn parse_non_empty_string(
    raw: Option<String>,
    name: &str,
    default: &str,
) -> Result<String> {
    match raw {
        Some(value) => {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                return Err(eyre!("{name} must not be empty"));
            }
            Ok(trimmed.to_string())
        }
        None => Ok(default.to_string()),
    }
}

pub(super) fn parse_non_empty_path(
    raw: Option<String>,
    name: &str,
    default: &str,
) -> Result<PathBuf> {
    parse_non_empty_string(raw, name, default).map(PathBuf::from)
}

pub(super) fn parse_optional_non_empty(
    raw: Option<String>,
    name: &str,
    default: Option<&str>,
) -> Result<Option<String>> {
    match raw {
        Some(value) => {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                return Err(eyre!("{name} must not be empty when set"));
            }
            Ok(Some(trimmed.to_string()))
        }
        None => Ok(default.map(str::to_string)),
    }
}

pub(super) fn parse_nonzero_u16(raw: Option<String>, name: &str, default: u16) -> Result<u16> {
    match raw {
        Some(value) => parse_nonzero_u16_str(&value, name),
        None => Ok(default),
    }
}

pub(super) fn parse_optional_nonzero_u16(raw: Option<String>, name: &str) -> Result<Option<u16>> {
    match raw {
        Some(value) => parse_nonzero_u16_str(&value, name).map(Some),
        None => Ok(None),
    }
}

fn parse_nonzero_u16_str(raw: &str, name: &str) -> Result<u16> {
    let port: u16 = raw
        .trim()
        .parse()
        .map_err(|e| eyre!("invalid {name} '{raw}': {e}"))?;
    if port == 0 {
        return Err(eyre!("{name} must be >= 1"));
    }
    Ok(port)
}

pub(super) fn parse_bool(raw: Option<String>, name: &str, default: bool) -> Result<bool> {
    match raw {
        Some(value) => match value.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            other => Err(eyre!("invalid boolean for {name}: '{other}'")),
        },
        None => Ok(default),
    }
}

pub(super) fn parse_prune_keep(raw: Option<String>) -> Result<usize> {
    match raw {
        Some(value) => {
            let keep: usize = value
                .trim()
                .parse()
                .map_err(|e| eyre!("invalid POWER_PRUNE_KEEP '{value}': {e}"))?;
            if keep == 0 {
                return Err(eyre!("POWER_PRUNE_KEEP must be >= 1"));
            }
            Ok(keep)
        }
        None => Ok(DEFAULT_PRUNE_KEEP),
    }
}

pub(super) fn parse_cycle_clip_seconds(raw: Option<String>) -> Result<u64> {
    match raw {
        Some(value) => {
            let secs: u64 = value
                .trim()
                .parse()
                .map_err(|e| eyre!("invalid POWER_CYCLE_CLIP_SECONDS '{value}': {e}"))?;
            validate_cycle_clip_seconds(secs)
                .map_err(|e| eyre!("invalid POWER_CYCLE_CLIP_SECONDS: {e}"))?;
            Ok(secs)
        }
        None => Ok(DEFAULT_CYCLE_CLIP_SECONDS),
    }
}

pub(super) fn parse_partition_wake_secs(raw: Option<String>) -> Result<u64> {
    match raw {
        Some(value) => {
            let secs: u64 = value
                .trim()
                .parse()
                .map_err(|e| eyre!("invalid POWER_PARTITION_WAKE_SECS '{value}': {e}"))?;
            if secs == 0 {
                return Err(eyre!("POWER_PARTITION_WAKE_SECS must be >= 1"));
            }
            Ok(secs)
        }
        None => Ok(DEFAULT_PARTITION_WAKE_SECS),
    }
}
