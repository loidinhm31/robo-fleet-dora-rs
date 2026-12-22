use super::*;
use dora_node_api::{
    dora_core::{config::DataId, uhlc::HLC},
    IntoArrow, Metadata, StopCause, TryRecvError,
};
use serde_json::json;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    mpsc, Arc, Mutex,
};

struct MockEvents {
    rx: mpsc::Receiver<Event>,
    recv_calls: Arc<AtomicUsize>,
    recv_timeout_calls: Arc<AtomicUsize>,
}

impl MockEvents {
    fn new(rx: mpsc::Receiver<Event>) -> Self {
        Self {
            rx,
            recv_calls: Arc::new(AtomicUsize::new(0)),
            recv_timeout_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl EventSource for MockEvents {
    fn recv_event(&mut self) -> Option<Event> {
        self.recv_calls.fetch_add(1, Ordering::SeqCst);
        self.rx.recv().ok()
    }

    fn recv_event_timeout(&mut self, dur: Duration) -> Option<Event> {
        self.recv_timeout_calls.fetch_add(1, Ordering::SeqCst);
        match self.rx.recv_timeout(dur) {
            Ok(event) => Some(event),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                Some(Event::Error("Timeout event stream error: mock".into()))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => None,
        }
    }

    fn try_recv_event(&mut self) -> std::result::Result<Event, TryRecvError> {
        match self.rx.try_recv() {
            Ok(event) => Ok(event),
            Err(mpsc::TryRecvError::Empty) => Err(TryRecvError::Empty),
            Err(mpsc::TryRecvError::Disconnected) => Err(TryRecvError::Closed),
        }
    }
}

struct TrackedModels {
    dropped: Arc<AtomicUsize>,
}

impl Drop for TrackedModels {
    fn drop(&mut self) {
        self.dropped.fetch_add(1, Ordering::SeqCst);
    }
}

fn input_event(id: &str) -> Event {
    Event::Input {
        id: DataId::from(id.to_owned()),
        metadata: Metadata::new(HLC::default().new_timestamp()),
        data: ().into_arrow(),
    }
}

fn param_event(key: &str, value: serde_json::Value) -> Event {
    Event::ParamUpdate {
        key: key.to_owned(),
        value,
    }
}

fn mock_ready_loop<E: EventSource>(
    events: &mut E,
    models: TrackedModels,
    active_count: &AtomicUsize,
    emit: &mut impl FnMut(SttState) -> Result<()>,
) -> Result<ReadyOutcome> {
    active_count.fetch_add(1, Ordering::SeqCst);
    emit(SttState::Ready)?;
    let mut outcome = ReadyOutcome::Stop;
    while let Some(event) = events.recv_event() {
        match event {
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
            _ => {}
        }
    }
    drop(models);
    active_count.fetch_sub(1, Ordering::SeqCst);
    Ok(outcome)
}

#[test]
fn browser_input_closure_triggers_session_flush() {
    assert!(closes_browser_sessions("audio_browser"));
    assert!(closes_browser_sessions("browser_control"));
    assert!(!closes_browser_sessions("audio_rover"));
}

#[test]
fn only_dora_timeout_errors_are_suppressed() {
    assert!(is_timeout_error(
        "Timeout event stream error: Receiver timed out"
    ));
    assert!(!is_timeout_error("fatal event stream error: disconnected"));
}

#[test]
fn standby_boot_skips_loader_until_active_arrives() {
    let (ev_tx, ev_rx) = mpsc::channel();
    let (st_tx, st_rx) = mpsc::channel();
    let mut events = MockEvents::new(ev_rx);
    let recv_calls = Arc::clone(&events.recv_calls);
    let recv_timeout_calls = Arc::clone(&events.recv_timeout_calls);

    let spawn_count = Arc::new(AtomicUsize::new(0));
    let dropped_count = Arc::new(AtomicUsize::new(0));
    let active_count = Arc::new(AtomicUsize::new(0));

    let controller = {
        let spawn_count = Arc::clone(&spawn_count);
        let active_count = Arc::clone(&active_count);
        std::thread::spawn(move || {
            assert_eq!(st_rx.recv().unwrap(), SttState::Standby);
            assert_eq!(spawn_count.load(Ordering::SeqCst), 0);
            assert_eq!(recv_timeout_calls.load(Ordering::SeqCst), 0);

            ev_tx.send(input_event("audio_rover")).unwrap();
            ev_tx.send(input_event("stt_status_request")).unwrap();
            assert_eq!(st_rx.recv().unwrap(), SttState::Standby);
            assert_eq!(spawn_count.load(Ordering::SeqCst), 0);

            ev_tx
                .send(param_event("power_mode", json!("active")))
                .unwrap();
            assert_eq!(st_rx.recv().unwrap(), SttState::Loading);
            assert_eq!(st_rx.recv().unwrap(), SttState::Ready);
            assert_eq!(spawn_count.load(Ordering::SeqCst), 1);
            assert_eq!(active_count.load(Ordering::SeqCst), 1);
            assert!(recv_calls.load(Ordering::SeqCst) > 0);

            ev_tx.send(Event::Stop(StopCause::Manual)).unwrap();
        })
    };

    let res = run_lifecycle(
        &mut events,
        SttProfile::EnVadOffline,
        true,
        {
            let spawn_count = Arc::clone(&spawn_count);
            let dropped_count = Arc::clone(&dropped_count);
            move || {
                spawn_count.fetch_add(1, Ordering::SeqCst);
                Ok(TrackedModels {
                    dropped: Arc::clone(&dropped_count),
                })
            }
        },
        |status| {
            let _ = st_tx.send(status.state);
            Ok(())
        },
        |events, models| {
            mock_ready_loop(events, models, &active_count, &mut |state| {
                let _ = st_tx.send(state);
                Ok(())
            })
        },
    );
    controller.join().unwrap();
    assert!(res.is_ok());
    assert_eq!(dropped_count.load(Ordering::SeqCst), 1);
    assert_eq!(active_count.load(Ordering::SeqCst), 0);
}

#[test]
fn ready_to_standby_unloads_models_and_active_reloads() {
    let (ev_tx, ev_rx) = mpsc::channel();
    let (st_tx, st_rx) = mpsc::channel();
    let mut events = MockEvents::new(ev_rx);

    let spawn_count = Arc::new(AtomicUsize::new(0));
    let dropped_count = Arc::new(AtomicUsize::new(0));
    let active_count = Arc::new(AtomicUsize::new(0));

    let controller = {
        let spawn_count = Arc::clone(&spawn_count);
        let dropped_count = Arc::clone(&dropped_count);
        let active_count = Arc::clone(&active_count);
        std::thread::spawn(move || {
            assert_eq!(st_rx.recv().unwrap(), SttState::Loading);
            assert_eq!(st_rx.recv().unwrap(), SttState::Ready);
            assert_eq!(spawn_count.load(Ordering::SeqCst), 1);
            assert_eq!(active_count.load(Ordering::SeqCst), 1);

            ev_tx
                .send(param_event("power_mode", json!("standby")))
                .unwrap();
            assert_eq!(st_rx.recv().unwrap(), SttState::Standby);
            assert_eq!(active_count.load(Ordering::SeqCst), 0);
            assert_eq!(dropped_count.load(Ordering::SeqCst), 1);

            ev_tx
                .send(param_event("power_mode", json!("active")))
                .unwrap();
            assert_eq!(st_rx.recv().unwrap(), SttState::Loading);
            assert_eq!(st_rx.recv().unwrap(), SttState::Ready);
            assert_eq!(spawn_count.load(Ordering::SeqCst), 2);
            assert_eq!(active_count.load(Ordering::SeqCst), 1);

            ev_tx.send(Event::Stop(StopCause::Manual)).unwrap();
        })
    };

    let res = run_lifecycle(
        &mut events,
        SttProfile::EnVadOffline,
        false,
        {
            let spawn_count = Arc::clone(&spawn_count);
            let dropped_count = Arc::clone(&dropped_count);
            move || {
                spawn_count.fetch_add(1, Ordering::SeqCst);
                Ok(TrackedModels {
                    dropped: Arc::clone(&dropped_count),
                })
            }
        },
        |status| {
            let _ = st_tx.send(status.state);
            Ok(())
        },
        |events, models| {
            mock_ready_loop(events, models, &active_count, &mut |state| {
                let _ = st_tx.send(state);
                Ok(())
            })
        },
    );
    controller.join().unwrap();
    assert!(res.is_ok());
    assert_eq!(dropped_count.load(Ordering::SeqCst), 2);
}

#[test]
fn rapid_standby_active_bounce_during_load_spawns_only_one_loader() {
    let (ev_tx, ev_rx) = mpsc::channel();
    let (st_tx, st_rx) = mpsc::channel();
    let mut events = MockEvents::new(ev_rx);

    let spawn_count = Arc::new(AtomicUsize::new(0));
    let dropped_count = Arc::new(AtomicUsize::new(0));
    let active_count = Arc::new(AtomicUsize::new(0));

    let (started_tx, started_rx) = mpsc::sync_channel::<()>(1);
    let (release_tx, release_rx) = mpsc::sync_channel::<()>(1);
    let release_rx = Arc::new(Mutex::new(release_rx));

    let controller = {
        let spawn_count = Arc::clone(&spawn_count);
        std::thread::spawn(move || {
            assert_eq!(st_rx.recv().unwrap(), SttState::Loading);
            started_rx.recv().unwrap();
            assert_eq!(spawn_count.load(Ordering::SeqCst), 1);

            ev_tx
                .send(param_event("power_mode", json!("standby")))
                .unwrap();
            assert_eq!(st_rx.recv().unwrap(), SttState::Standby);

            ev_tx
                .send(param_event("power_mode", json!("active")))
                .unwrap();
            assert_eq!(st_rx.recv().unwrap(), SttState::Loading);
            assert_eq!(spawn_count.load(Ordering::SeqCst), 1);

            release_tx.send(()).unwrap();
            assert_eq!(st_rx.recv().unwrap(), SttState::Ready);
            assert_eq!(spawn_count.load(Ordering::SeqCst), 1);

            ev_tx.send(Event::Stop(StopCause::Manual)).unwrap();
        })
    };

    let res = run_lifecycle(
        &mut events,
        SttProfile::EnVadOffline,
        false,
        {
            let spawn_count = Arc::clone(&spawn_count);
            let dropped_count = Arc::clone(&dropped_count);
            let started_tx = started_tx.clone();
            let release_rx = Arc::clone(&release_rx);
            move || {
                spawn_count.fetch_add(1, Ordering::SeqCst);
                let _ = started_tx.send(());
                release_rx.lock().unwrap().recv().unwrap();
                Ok(TrackedModels {
                    dropped: Arc::clone(&dropped_count),
                })
            }
        },
        |status| {
            let _ = st_tx.send(status.state);
            Ok(())
        },
        |events, models| {
            mock_ready_loop(events, models, &active_count, &mut |state| {
                let _ = st_tx.send(state);
                Ok(())
            })
        },
    );
    controller.join().unwrap();
    assert!(res.is_ok());
    assert_eq!(spawn_count.load(Ordering::SeqCst), 1);
    assert_eq!(dropped_count.load(Ordering::SeqCst), 1);
}

#[test]
fn standby_drains_finished_in_flight_loader_and_returns_to_blocking_recv() {
    let (ev_tx, ev_rx) = mpsc::channel();
    let (st_tx, st_rx) = mpsc::channel();
    let mut events = MockEvents::new(ev_rx);
    let recv_calls = Arc::clone(&events.recv_calls);

    let dropped_count = Arc::new(AtomicUsize::new(0));
    let active_count = Arc::new(AtomicUsize::new(0));
    let (started_tx, started_rx) = mpsc::sync_channel::<()>(1);
    let (release_tx, release_rx) = mpsc::sync_channel::<()>(1);
    let release_rx = Arc::new(Mutex::new(release_rx));

    let controller = {
        let dropped_count = Arc::clone(&dropped_count);
        std::thread::spawn(move || {
            assert_eq!(st_rx.recv().unwrap(), SttState::Loading);
            started_rx.recv().unwrap();

            ev_tx
                .send(param_event("power_mode", json!("standby")))
                .unwrap();
            assert_eq!(st_rx.recv().unwrap(), SttState::Standby);

            // Release the in-flight loader while remaining in Standby.
            release_tx.send(()).unwrap();

            // Wait deterministically for the 200ms drain poll to observe completion and drop models.
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while dropped_count.load(Ordering::SeqCst) == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for standby to drop completed loader"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
            // Send status request so we prove standby switched back to blocking recv_event().
            ev_tx.send(input_event("stt_status_request")).unwrap();
            assert_eq!(st_rx.recv().unwrap(), SttState::Standby);
            assert!(recv_calls.load(Ordering::SeqCst) >= 1);

            ev_tx.send(Event::Stop(StopCause::Manual)).unwrap();
        })
    };

    let res = run_lifecycle(
        &mut events,
        SttProfile::EnVadOffline,
        false,
        {
            let dropped_count = Arc::clone(&dropped_count);
            let started_tx = started_tx.clone();
            let release_rx = Arc::clone(&release_rx);
            move || {
                let _ = started_tx.send(());
                release_rx.lock().unwrap().recv().unwrap();
                Ok(TrackedModels {
                    dropped: Arc::clone(&dropped_count),
                })
            }
        },
        |status| {
            let _ = st_tx.send(status.state);
            Ok(())
        },
        |events, models| {
            mock_ready_loop(events, models, &active_count, &mut |state| {
                let _ = st_tx.send(state);
                Ok(())
            })
        },
    );
    controller.join().unwrap();
    assert!(res.is_ok());
    assert_eq!(dropped_count.load(Ordering::SeqCst), 1);
}

#[test]
fn unavailable_recovers_on_active_and_standby_power_mode_updates() {
    let (ev_tx, ev_rx) = mpsc::channel();
    let (st_tx, st_rx) = mpsc::channel();
    let mut events = MockEvents::new(ev_rx);

    let spawn_count = Arc::new(AtomicUsize::new(0));
    let dropped_count = Arc::new(AtomicUsize::new(0));
    let active_count = Arc::new(AtomicUsize::new(0));
    let timeout = Duration::from_secs(2);

    let controller = {
        let spawn_count = Arc::clone(&spawn_count);
        let dropped_count = Arc::clone(&dropped_count);
        let active_count = Arc::clone(&active_count);
        std::thread::spawn(move || {
            assert_eq!(st_rx.recv_timeout(timeout).unwrap(), SttState::Standby);

            // First wake from standby fails model load and enters run_unavailable.
            ev_tx
                .send(param_event("power_mode", json!("active")))
                .unwrap();
            assert_eq!(st_rx.recv_timeout(timeout).unwrap(), SttState::Loading);
            assert_eq!(st_rx.recv_timeout(timeout).unwrap(), SttState::Error);
            assert_eq!(spawn_count.load(Ordering::SeqCst), 1);

            // Audio is rejected and status request reports Error while unavailable.
            ev_tx.send(input_event("audio_rover")).unwrap();
            ev_tx.send(input_event("stt_status_request")).unwrap();
            assert_eq!(st_rx.recv_timeout(timeout).unwrap(), SttState::Error);

            // Direct active ParamUpdate recovers from run_unavailable to Ready.
            ev_tx
                .send(param_event("power_mode", json!("active")))
                .unwrap();
            assert_eq!(st_rx.recv_timeout(timeout).unwrap(), SttState::Loading);
            assert_eq!(st_rx.recv_timeout(timeout).unwrap(), SttState::Ready);
            assert_eq!(spawn_count.load(Ordering::SeqCst), 2);
            assert_eq!(active_count.load(Ordering::SeqCst), 1);

            // Return to standby, fail reload again, then recover via standby -> active.
            ev_tx
                .send(param_event("power_mode", json!("standby")))
                .unwrap();
            assert_eq!(st_rx.recv_timeout(timeout).unwrap(), SttState::Standby);
            assert_eq!(dropped_count.load(Ordering::SeqCst), 1);

            ev_tx
                .send(param_event("power_mode", json!("active")))
                .unwrap();
            assert_eq!(st_rx.recv_timeout(timeout).unwrap(), SttState::Loading);
            assert_eq!(st_rx.recv_timeout(timeout).unwrap(), SttState::Error);
            assert_eq!(spawn_count.load(Ordering::SeqCst), 3);

            ev_tx
                .send(param_event("power_mode", json!("standby")))
                .unwrap();
            assert_eq!(st_rx.recv_timeout(timeout).unwrap(), SttState::Standby);

            ev_tx
                .send(param_event("power_mode", json!("active")))
                .unwrap();
            assert_eq!(st_rx.recv_timeout(timeout).unwrap(), SttState::Loading);
            assert_eq!(st_rx.recv_timeout(timeout).unwrap(), SttState::Ready);
            assert_eq!(spawn_count.load(Ordering::SeqCst), 4);
            assert_eq!(active_count.load(Ordering::SeqCst), 1);

            ev_tx.send(Event::Stop(StopCause::Manual)).unwrap();
        })
    };

    let res = run_lifecycle(
        &mut events,
        SttProfile::EnVadOffline,
        true,
        {
            let spawn_count = Arc::clone(&spawn_count);
            let dropped_count = Arc::clone(&dropped_count);
            move || {
                let attempt = spawn_count.fetch_add(1, Ordering::SeqCst) + 1;
                if attempt == 1 || attempt == 3 {
                    Err(eyre!("transient model load failure"))
                } else {
                    Ok(TrackedModels {
                        dropped: Arc::clone(&dropped_count),
                    })
                }
            }
        },
        |status| {
            let _ = st_tx.send(status.state);
            Ok(())
        },
        |events, models| {
            mock_ready_loop(events, models, &active_count, &mut |state| {
                let _ = st_tx.send(state);
                Ok(())
            })
        },
    );
    controller.join().unwrap();
    assert!(res.is_ok());
    assert_eq!(dropped_count.load(Ordering::SeqCst), 2);
}
