use robo_rover_lib::{TargetedMediaControl, RECORDING_PROTOCOL_VERSION};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MediaResource {
    Camera,
    Jpeg,
    Microphone,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct MediaDemand {
    entity_id: String,
    consumer_id: String,
    resource: MediaResource,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaDemandTransition {
    pub entity_id: String,
    pub resource: MediaResource,
    pub enabled: bool,
}

impl MediaDemandTransition {
    pub fn targeted_control(&self) -> TargetedMediaControl {
        TargetedMediaControl {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            entity_id: self.entity_id.clone(),
            camera_enabled: (self.resource == MediaResource::Camera).then_some(self.enabled),
            jpeg_enabled: (self.resource == MediaResource::Jpeg).then_some(self.enabled),
            microphone_enabled: (self.resource == MediaResource::Microphone)
                .then_some(self.enabled),
            light_sleep_recording_wake: None,
        }
    }
}

pub fn is_recording_consumer(consumer_id: &str) -> bool {
    consumer_id.starts_with("scheduled:")
        || consumer_id.starts_with("recording:")
        || consumer_id.starts_with("cycle_clip:")
}

/// In-memory effective-media state. One consumer can hold each resource once.
#[derive(Debug, Default)]
pub struct MediaDemandRegistry {
    demands: BTreeSet<MediaDemand>,
}

impl MediaDemandRegistry {
    pub fn acquire(
        &mut self,
        entity_id: impl Into<String>,
        consumer_id: impl Into<String>,
        resource: MediaResource,
    ) -> Option<MediaDemandTransition> {
        let demand = MediaDemand {
            entity_id: entity_id.into(),
            consumer_id: consumer_id.into(),
            resource,
        };
        // Target changes must use move_consumer_prefix. An ordinary duplicate
        // acquire never retargets a pinned consumer.
        if self.demands.iter().any(|existing| {
            existing.consumer_id == demand.consumer_id && existing.resource == demand.resource
        }) {
            return None;
        }
        let was_empty = !self.has_demand(&demand.entity_id, resource);
        self.demands
            .insert(demand.clone())
            .then_some(MediaDemandTransition {
                entity_id: demand.entity_id,
                resource,
                enabled: was_empty,
            })
            .filter(|transition| transition.enabled)
    }

    pub fn release(
        &mut self,
        entity_id: &str,
        consumer_id: &str,
        resource: MediaResource,
    ) -> Option<MediaDemandTransition> {
        let demand = MediaDemand {
            entity_id: entity_id.into(),
            consumer_id: consumer_id.into(),
            resource,
        };
        self.demands
            .remove(&demand)
            .then(|| MediaDemandTransition {
                entity_id: entity_id.into(),
                resource,
                enabled: false,
            })
            .filter(|_| !self.has_demand(entity_id, resource))
    }

    pub fn release_consumer(&mut self, consumer_id: &str) -> Vec<MediaDemandTransition> {
        let demands: Vec<_> = self
            .demands
            .iter()
            .filter(|demand| demand.consumer_id == consumer_id)
            .cloned()
            .collect();
        demands
            .into_iter()
            .filter_map(|demand| {
                self.release(&demand.entity_id, &demand.consumer_id, demand.resource)
            })
            .collect()
    }

    pub fn release_consumer_prefix(&mut self, prefix: &str) -> Vec<MediaDemandTransition> {
        let consumers: BTreeSet<_> = self
            .demands
            .iter()
            .filter(|demand| demand.consumer_id.starts_with(prefix))
            .map(|demand| demand.consumer_id.clone())
            .collect();
        consumers
            .into_iter()
            .flat_map(|consumer| self.release_consumer(&consumer))
            .collect()
    }

    /// Release a pinned resource and return the entity it belonged to, even if
    /// another consumer still holds demand for the same resource.
    pub fn release_consumer_resource_entity(
        &mut self,
        consumer_id: &str,
        resource: MediaResource,
    ) -> Option<String> {
        let demand = self
            .demands
            .iter()
            .find(|demand| demand.consumer_id == consumer_id && demand.resource == resource)
            .cloned()?;
        self.demands.remove(&demand);
        Some(demand.entity_id)
    }

    /// Release a pinned resource without consulting mutable fleet selection.
    #[cfg(test)]
    pub fn release_consumer_resource(
        &mut self,
        consumer_id: &str,
        resource: MediaResource,
    ) -> Option<MediaDemandTransition> {
        let entity_id = self.release_consumer_resource_entity(consumer_id, resource)?;
        (!self.has_demand(&entity_id, resource)).then_some(MediaDemandTransition {
            entity_id,
            resource,
            enabled: false,
        })
    }

    /// Selection migration touches only this consumer; recorder demands remain pinned.
    pub fn move_consumer(
        &mut self,
        consumer_id: &str,
        entity_id: &str,
    ) -> Vec<MediaDemandTransition> {
        let resources: Vec<_> = self
            .demands
            .iter()
            .filter(|demand| demand.consumer_id == consumer_id)
            .cloned()
            .collect();
        let mut transitions = Vec::new();
        for demand in resources {
            if demand.entity_id != entity_id {
                if let Some(transition) =
                    self.release(&demand.entity_id, consumer_id, demand.resource)
                {
                    transitions.push(transition);
                }
                if let Some(transition) = self.acquire(entity_id, consumer_id, demand.resource) {
                    transitions.push(transition);
                }
            }
        }
        transitions
    }

    pub fn move_consumer_prefix(
        &mut self,
        prefix: &str,
        entity_id: &str,
    ) -> Vec<MediaDemandTransition> {
        let consumers: BTreeSet<_> = self
            .demands
            .iter()
            .filter(|demand| demand.consumer_id.starts_with(prefix))
            .map(|demand| demand.consumer_id.clone())
            .collect();
        consumers
            .into_iter()
            .flat_map(|consumer| self.move_consumer(&consumer, entity_id))
            .collect()
    }

    pub fn rename_consumer(&mut self, old_id: &str, new_id: &str) {
        let demands: Vec<_> = self
            .demands
            .iter()
            .filter(|demand| demand.consumer_id == old_id)
            .cloned()
            .collect();
        for demand in demands {
            self.demands.remove(&demand);
            self.demands.insert(MediaDemand {
                entity_id: demand.entity_id,
                consumer_id: new_id.to_owned(),
                resource: demand.resource,
            });
        }
    }

    pub fn shutdown(&mut self) -> Vec<MediaDemandTransition> {
        let consumers: BTreeSet<_> = self
            .demands
            .iter()
            .map(|demand| demand.consumer_id.clone())
            .collect();
        consumers
            .into_iter()
            .flat_map(|consumer| self.release_consumer(&consumer))
            .collect()
    }

    #[cfg(test)]
    pub fn has_consumer(&self, consumer_id: &str) -> bool {
        self.demands
            .iter()
            .any(|demand| demand.consumer_id == consumer_id)
    }

    pub fn entities_for_consumer_prefix(&self, prefix: &str) -> BTreeSet<String> {
        self.demands
            .iter()
            .filter(|demand| demand.consumer_id.starts_with(prefix))
            .map(|demand| demand.entity_id.clone())
            .collect()
    }

    pub fn has_demand(&self, entity_id: &str, resource: MediaResource) -> bool {
        self.demands
            .iter()
            .any(|demand| demand.entity_id == entity_id && demand.resource == resource)
    }

    pub fn has_recording_demand(&self, entity_id: &str) -> bool {
        self.demands.iter().any(|demand| {
            demand.entity_id == entity_id && is_recording_consumer(&demand.consumer_id)
        })
    }

    /// Acquire recording resources for `consumer_id`. When an entity transitions
    /// from zero to >=1 recording consumers, emits a single `TargetedMediaControl`
    /// carrying `light_sleep_recording_wake: Some(true)` and full effective demand
    /// so sleeping rover capture nodes wake camera/JPEG/mic even if a browser
    /// already held aggregate demand.
    pub fn acquire_recording_consumer(
        &mut self,
        entity_id: &str,
        consumer_id: &str,
        resources: &[MediaResource],
    ) -> Vec<TargetedMediaControl> {
        let was_recording = self.has_recording_demand(entity_id);
        let transitions: Vec<_> = resources
            .iter()
            .filter_map(|&resource| self.acquire(entity_id, consumer_id, resource))
            .collect();
        let now_recording = self.has_recording_demand(entity_id);
        if !was_recording && now_recording {
            return vec![TargetedMediaControl {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                entity_id: entity_id.to_owned(),
                camera_enabled: Some(self.has_demand(entity_id, MediaResource::Camera)),
                jpeg_enabled: Some(self.has_demand(entity_id, MediaResource::Jpeg)),
                microphone_enabled: Some(self.has_demand(entity_id, MediaResource::Microphone)),
                light_sleep_recording_wake: Some(true),
            }];
        }
        transitions
            .into_iter()
            .map(|transition| transition.targeted_control())
            .collect()
    }

    /// Release all resources owned by `consumer_id`. When an entity transitions
    /// from >=1 to zero recording consumers, emits a single `TargetedMediaControl`
    /// with `light_sleep_recording_wake: Some(false)` and remaining effective
    /// demand so sleeping rover capture nodes close hardware immediately while
    /// preserving any browser viewer intent for a future Wake.
    pub fn release_recording_consumer(&mut self, consumer_id: &str) -> Vec<TargetedMediaControl> {
        let had_recording: BTreeSet<String> = self
            .demands
            .iter()
            .filter(|demand| demand.consumer_id == consumer_id)
            .map(|demand| demand.entity_id.clone())
            .filter(|entity_id| self.has_recording_demand(entity_id))
            .collect();
        let transitions = self.release_consumer(consumer_id);
        let mut wake_cleared_entities = BTreeSet::new();
        let mut controls = Vec::new();
        for entity_id in &had_recording {
            if !self.has_recording_demand(entity_id) {
                wake_cleared_entities.insert(entity_id.clone());
                controls.push(TargetedMediaControl {
                    protocol_version: RECORDING_PROTOCOL_VERSION,
                    entity_id: entity_id.clone(),
                    camera_enabled: Some(self.has_demand(entity_id, MediaResource::Camera)),
                    jpeg_enabled: Some(self.has_demand(entity_id, MediaResource::Jpeg)),
                    microphone_enabled: Some(self.has_demand(entity_id, MediaResource::Microphone)),
                    light_sleep_recording_wake: Some(false),
                });
            }
        }
        for transition in transitions {
            if !wake_cleared_entities.contains(&transition.entity_id) {
                controls.push(transition.targeted_control());
            }
        }
        controls
    }

    /// Release every active consumer and clear `light_sleep_recording_wake` for any
    /// entity that held recording demand at shutdown.
    pub fn shutdown_controls(&mut self) -> Vec<TargetedMediaControl> {
        let recording_entities: BTreeSet<String> = self
            .demands
            .iter()
            .filter(|demand| is_recording_consumer(&demand.consumer_id))
            .map(|demand| demand.entity_id.clone())
            .collect();
        let transitions = self.shutdown();
        let mut controls = Vec::new();
        for entity_id in &recording_entities {
            controls.push(TargetedMediaControl {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                entity_id: entity_id.clone(),
                camera_enabled: Some(false),
                jpeg_enabled: Some(false),
                microphone_enabled: Some(false),
                light_sleep_recording_wake: Some(false),
            });
        }
        for transition in transitions {
            if !recording_entities.contains(&transition.entity_id) {
                controls.push(transition.targeted_control());
            }
        }
        controls
    }

    /// Snapshot currently demanded resources for `entity_id` as a `TargetedMediaControl`
    /// command suitable for replaying after a rover wake or during cycle-clip warmup.
    pub fn snapshot_entity_controls(&self, entity_id: &str) -> Option<TargetedMediaControl> {
        let camera_enabled = self
            .has_demand(entity_id, MediaResource::Camera)
            .then_some(true);
        let jpeg_enabled = self
            .has_demand(entity_id, MediaResource::Jpeg)
            .then_some(true);
        let microphone_enabled = self
            .has_demand(entity_id, MediaResource::Microphone)
            .then_some(true);
        let light_sleep_recording_wake = self.has_recording_demand(entity_id).then_some(true);
        (camera_enabled.is_some()
            || jpeg_enabled.is_some()
            || microphone_enabled.is_some()
            || light_sleep_recording_wake.is_some())
        .then(|| TargetedMediaControl {
            protocol_version: RECORDING_PROTOCOL_VERSION,
            entity_id: entity_id.to_owned(),
            camera_enabled,
            jpeg_enabled,
            microphone_enabled,
            light_sleep_recording_wake,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_entities_and_duplicate_events_are_independent() {
        let mut registry = MediaDemandRegistry::default();
        assert!(registry
            .acquire("rover-a", "recording:a", MediaResource::Jpeg)
            .is_some());
        assert!(registry
            .acquire("rover-b", "recording:b", MediaResource::Jpeg)
            .is_some());
        assert!(registry
            .acquire("rover-a", "recording:a", MediaResource::Jpeg)
            .is_none());
        assert!(registry
            .release("rover-a", "recording:a", MediaResource::Jpeg)
            .is_some());
        assert!(registry
            .release("rover-a", "recording:a", MediaResource::Jpeg)
            .is_none());
    }

    #[test]
    fn scheduled_rollback_releases_only_its_generation_scoped_demand() {
        let mut registry = MediaDemandRegistry::default();
        let resources = [
            MediaResource::Camera,
            MediaResource::Jpeg,
            MediaResource::Microphone,
        ];
        for resource in resources {
            registry.acquire("rover-a", "recording:manual", resource);
            registry.acquire("rover-a", "scheduled:group:7", resource);
        }
        assert!(registry.has_consumer("recording:manual"));
        assert!(registry.has_consumer("scheduled:group:7"));
        registry.release_consumer("scheduled:group:7");
        assert!(registry.has_consumer("recording:manual"));
        assert!(!registry.has_consumer("scheduled:group:7"));
    }

    #[test]
    fn a_consumer_cannot_stop_another_consumers_resource() {
        let mut registry = MediaDemandRegistry::default();
        registry.acquire("rover-a", "browser:one", MediaResource::Camera);
        registry.acquire("rover-a", "recording:one", MediaResource::Camera);
        assert!(registry
            .release("rover-a", "browser:one", MediaResource::Camera)
            .is_none());
        assert!(
            !registry
                .release("rover-a", "recording:one", MediaResource::Camera)
                .unwrap()
                .enabled
        );
    }

    #[test]
    fn selection_migration_keeps_recorder_pinned() {
        let mut registry = MediaDemandRegistry::default();
        registry.acquire("rover-a", "browser:one", MediaResource::Camera);
        registry.acquire("rover-a", "recording:one", MediaResource::Camera);
        let changes = registry.move_consumer("browser:one", "rover-b");
        assert_eq!(
            changes,
            vec![MediaDemandTransition {
                entity_id: "rover-b".into(),
                resource: MediaResource::Camera,
                enabled: true
            }]
        );
        assert!(registry
            .release("rover-a", "recording:one", MediaResource::Camera)
            .is_some());
    }

    #[test]
    fn stop_releases_the_browsers_pinned_entity_after_another_selection_change() {
        let mut registry = MediaDemandRegistry::default();
        registry.acquire("rover-a", "browser:one", MediaResource::Jpeg);
        // The mutable UI selection is now rover-b, but browser:one never migrated.
        let stop = registry
            .release_consumer_resource("browser:one", MediaResource::Jpeg)
            .unwrap();
        assert_eq!(stop.entity_id, "rover-a");
        assert!(!stop.enabled);
    }

    #[test]
    fn duplicate_enable_cannot_retarget_a_pinned_consumer() {
        let mut registry = MediaDemandRegistry::default();
        registry.acquire("rover-a", "browser:one:stream", MediaResource::Jpeg);
        assert!(registry
            .acquire("rover-b", "browser:one:stream", MediaResource::Jpeg)
            .is_none());
        let stop = registry
            .release_consumer_resource("browser:one:stream", MediaResource::Jpeg)
            .unwrap();
        assert_eq!(stop.entity_id, "rover-a");
    }

    #[test]
    fn renaming_request_consumer_preserves_demand_without_upstream_flap() {
        let mut registry = MediaDemandRegistry::default();
        registry.acquire("rover-a", "recording:request", MediaResource::Camera);
        registry.rename_consumer("recording:request", "recording:session");
        assert!(registry
            .release("rover-a", "recording:request", MediaResource::Camera)
            .is_none());
        assert!(
            !registry
                .release("rover-a", "recording:session", MediaResource::Camera)
                .unwrap()
                .enabled
        );
    }

    #[test]
    fn independent_browser_intents_cannot_release_each_other() {
        let mut registry = MediaDemandRegistry::default();
        registry.acquire("rover-a", "browser:one:stream", MediaResource::Camera);
        registry.acquire("rover-a", "browser:one:camera", MediaResource::Camera);
        assert!(registry
            .release_consumer_resource("browser:one:camera", MediaResource::Camera)
            .is_none());
        assert!(registry
            .release_consumer_resource("browser:one:stream", MediaResource::Camera)
            .is_some());
    }

    #[test]
    fn disconnect_rejection_and_shutdown_release_idempotently() {
        let mut registry = MediaDemandRegistry::default();
        registry.acquire("rover-a", "browser:one", MediaResource::Jpeg);
        registry.acquire("rover-b", "recording:one", MediaResource::Microphone);
        assert_eq!(registry.release_consumer("recording:missing"), Vec::new());
        assert_eq!(registry.release_consumer("browser:one").len(), 1);
        let shutdown = registry.shutdown();
        assert_eq!(shutdown.len(), 1);
        assert!(registry.shutdown().is_empty());
    }

    #[test]
    fn transition_serializes_only_the_changed_resource() {
        let transition = MediaDemandTransition {
            entity_id: "rover-a".into(),
            resource: MediaResource::Microphone,
            enabled: true,
        };
        let control = transition.targeted_control();
        assert_eq!(control.camera_enabled, None);
        assert_eq!(control.jpeg_enabled, None);
        assert_eq!(control.microphone_enabled, Some(true));
        control.validate().unwrap();
    }

    #[test]
    fn release_consumer_resource_entity_reports_entity_while_preserving_shared_demand() {
        let mut registry = MediaDemandRegistry::default();
        registry.acquire("rover-a", "browser:one:stream", MediaResource::Camera);
        registry.acquire("rover-a", "recording:one", MediaResource::Camera);

        assert_eq!(
            registry.release_consumer_resource_entity("browser:one:stream", MediaResource::Camera),
            Some("rover-a".to_owned())
        );
        assert!(registry.has_demand("rover-a", MediaResource::Camera));
        assert_eq!(
            registry.release_consumer_resource_entity("browser:one:stream", MediaResource::Camera),
            None
        );
        assert_eq!(
            registry.release_consumer_resource_entity("recording:one", MediaResource::Camera),
            Some("rover-a".to_owned())
        );
        assert!(!registry.has_demand("rover-a", MediaResource::Camera));
    }

    #[test]
    fn snapshot_entity_controls_returns_demanded_resources_only() {
        let mut registry = MediaDemandRegistry::default();
        assert_eq!(registry.snapshot_entity_controls("rover-a"), None);

        registry.acquire("rover-a", "browser:1:stream", MediaResource::Camera);
        registry.acquire("rover-a", "browser:1:stream", MediaResource::Jpeg);
        registry.acquire("rover-b", "browser:2:audio", MediaResource::Microphone);

        let rover_a = registry
            .snapshot_entity_controls("rover-a")
            .expect("rover-a has active demand");
        assert_eq!(rover_a.entity_id, "rover-a");
        assert_eq!(rover_a.camera_enabled, Some(true));
        assert_eq!(rover_a.jpeg_enabled, Some(true));
        assert_eq!(rover_a.microphone_enabled, None);
        rover_a.validate().unwrap();

        let rover_b = registry
            .snapshot_entity_controls("rover-b")
            .expect("rover-b has active demand");
        assert_eq!(rover_b.camera_enabled, None);
        assert_eq!(rover_b.jpeg_enabled, None);
        assert_eq!(rover_b.microphone_enabled, Some(true));
        rover_b.validate().unwrap();

        registry.release_consumer("browser:1:stream");
        assert_eq!(registry.snapshot_entity_controls("rover-a"), None);
    }

    #[test]
    fn recording_consumer_emits_light_sleep_wake_transitions_even_with_browser_demand() {
        let mut registry = MediaDemandRegistry::default();
        let all_resources = [
            MediaResource::Camera,
            MediaResource::Jpeg,
            MediaResource::Microphone,
        ];
        // Browser already holds camera + jpeg.
        registry.acquire("rover-a", "browser:1:stream", MediaResource::Camera);
        registry.acquire("rover-a", "browser:1:stream", MediaResource::Jpeg);
        assert!(!registry.has_recording_demand("rover-a"));

        // Scheduled recording acquires all 3 -> emits single wake=true control with full demand.
        let wake_controls =
            registry.acquire_recording_consumer("rover-a", "scheduled:g1:1", &all_resources);
        assert!(registry.has_recording_demand("rover-a"));
        assert_eq!(
            wake_controls,
            vec![TargetedMediaControl {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                entity_id: "rover-a".into(),
                camera_enabled: Some(true),
                jpeg_enabled: Some(true),
                microphone_enabled: Some(true),
                light_sleep_recording_wake: Some(true),
            }]
        );
        assert_eq!(
            registry
                .snapshot_entity_controls("rover-a")
                .unwrap()
                .light_sleep_recording_wake,
            Some(true)
        );

        // Second overlapping recording consumer does not flap wake.
        assert!(registry
            .acquire_recording_consumer("rover-a", "recording:manual-1", &all_resources)
            .is_empty());

        // Releasing first consumer keeps recording wake active while second remains.
        assert!(registry
            .release_recording_consumer("scheduled:g1:1")
            .is_empty());
        assert!(registry.has_recording_demand("rover-a"));

        // Releasing last recording consumer clears wake=false while preserving browser camera/jpeg.
        let sleep_controls = registry.release_recording_consumer("recording:manual-1");
        assert!(!registry.has_recording_demand("rover-a"));
        assert_eq!(
            sleep_controls,
            vec![TargetedMediaControl {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                entity_id: "rover-a".into(),
                camera_enabled: Some(true),
                jpeg_enabled: Some(true),
                microphone_enabled: Some(false),
                light_sleep_recording_wake: Some(false),
            }]
        );
        assert_eq!(
            registry
                .snapshot_entity_controls("rover-a")
                .unwrap()
                .light_sleep_recording_wake,
            None
        );
    }

    #[test]
    fn shutdown_controls_clears_light_sleep_recording_wake() {
        let mut registry = MediaDemandRegistry::default();
        registry.acquire_recording_consumer(
            "rover-a",
            "scheduled:g1:1",
            &[
                MediaResource::Camera,
                MediaResource::Jpeg,
                MediaResource::Microphone,
            ],
        );
        let controls = registry.shutdown_controls();
        assert_eq!(
            controls,
            vec![TargetedMediaControl {
                protocol_version: RECORDING_PROTOCOL_VERSION,
                entity_id: "rover-a".into(),
                camera_enabled: Some(false),
                jpeg_enabled: Some(false),
                microphone_enabled: Some(false),
                light_sleep_recording_wake: Some(false),
            }]
        );
        assert!(registry.shutdown_controls().is_empty());
    }
}
