use super::*;
use dora_node_api::{
    dora_core::{config::DataId, uhlc::HLC},
    IntoArrow, Metadata, StopCause,
};
use serde_json::json;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

struct MockEvents {
    rx: mpsc::Receiver<Event>,
}

impl EventSource for MockEvents {
    fn recv_event(&mut self) -> Option<Event> {
        self.rx.recv().ok()
    }

    fn recv_event_timeout(&mut self, dur: Duration) -> Option<Event> {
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

fn input_event(id: &str) -> Event {
    Event::Input {
        id: DataId::from(id.to_owned()),
        metadata: Metadata::new(HLC::default().new_timestamp()),
        data: ().into_arrow(),
    }
}

#[test]
fn parse_power_mode_param_handles_valid_invalid_and_unknown_keys() {
    assert_eq!(
        parse_power_mode_param("power_mode", &json!("active")),
        Some(NodePowerMode::Active)
    );
    assert_eq!(
        parse_power_mode_param("power_mode", &json!("light")),
        Some(NodePowerMode::Light)
    );
    assert_eq!(
        parse_power_mode_param("power_mode", &json!("standby")),
        Some(NodePowerMode::Standby)
    );
    assert_eq!(parse_power_mode_param("power_mode", &json!("sleep")), None);
    assert_eq!(parse_power_mode_param("power_mode", &json!("")), None);
    assert_eq!(parse_power_mode_param("power_mode", &json!(42)), None);
    assert_eq!(parse_power_mode_param("power_mode", &json!(null)), None);
    assert_eq!(parse_power_mode_param("other_key", &json!("active")), None);
}

#[test]
fn standby_boot_mode_matches_only_exact_standby_value() {
    assert!(is_standby_boot_mode_value(Some("standby")));
    assert!(is_standby_boot_mode_value(Some(
        PowerBootMode::Standby.as_env_str()
    )));
    assert!(!is_standby_boot_mode_value(Some("awake")));
    assert!(!is_standby_boot_mode_value(Some("cycle_clip")));
    assert!(!is_standby_boot_mode_value(Some("STANDBY")));
    assert!(!is_standby_boot_mode_value(Some("")));
    assert!(!is_standby_boot_mode_value(None));
}

#[test]
fn in_flight_loader_reuses_single_thread_across_rapid_standby_active_bounce() {
    let (tx, rx) = mpsc::channel();
    let mut events = MockEvents { rx };
    let mut in_flight: Option<InFlightLoader<Result<&'static str>>> = None;

    let spawn_count = Arc::new(AtomicUsize::new(0));
    let (started_tx, started_rx) = mpsc::sync_channel::<()>(1);
    let (release_tx, release_rx) = mpsc::sync_channel::<()>(1);
    let release_rx = Arc::new(std::sync::Mutex::new(release_rx));

    let driver = {
        let tx = tx.clone();
        let spawn_count = Arc::clone(&spawn_count);
        std::thread::spawn(move || {
            started_rx.recv().expect("loader should start");
            assert_eq!(spawn_count.load(Ordering::SeqCst), 1);
            tx.send(input_event("stt_status_request")).unwrap();
            tx.send(Event::ParamUpdate {
                key: "power_mode".into(),
                value: json!("standby"),
            })
            .unwrap();
        })
    };

    let make_loader =
        |spawn_count: Arc<AtomicUsize>,
         started_tx: mpsc::SyncSender<()>,
         release_rx: Arc<std::sync::Mutex<mpsc::Receiver<()>>>| {
            move || {
                spawn_count.fetch_add(1, Ordering::SeqCst);
                let _ = started_tx.send(());
                release_rx
                    .lock()
                    .expect("release lock")
                    .recv()
                    .expect("release signal");
                Ok("loaded-models")
            }
        };

    let mut status_emits = 0usize;
    let first = wait_for_initialization(
        &mut events,
        &mut in_flight,
        make_loader(
            Arc::clone(&spawn_count),
            started_tx.clone(),
            Arc::clone(&release_rx),
        ),
        || {
            status_emits += 1;
            Ok(())
        },
    )
    .expect("first loading wait should succeed");
    driver.join().expect("driver should join");

    assert!(matches!(first, LoadingOutcome::Standby));
    assert_eq!(status_emits, 1);
    assert!(
        in_flight.is_some(),
        "loader must remain retained in standby"
    );
    assert_eq!(spawn_count.load(Ordering::SeqCst), 1);

    // Immediate standby -> active bounce reuses the same in-flight loader thread.
    assert!(!InFlightLoader::spawn_or_reuse(
        &mut in_flight,
        make_loader(
            Arc::clone(&spawn_count),
            started_tx.clone(),
            Arc::clone(&release_rx)
        ),
    )
    .expect("reuse should succeed"));
    assert_eq!(spawn_count.load(Ordering::SeqCst), 1);

    release_tx.send(()).expect("release loader");
    let second = wait_for_initialization(
        &mut events,
        &mut in_flight,
        make_loader(Arc::clone(&spawn_count), started_tx, release_rx),
        || Ok(()),
    )
    .expect("second loading wait should succeed");

    match second {
        LoadingOutcome::Initialized(Ok(val)) => assert_eq!(val, "loaded-models"),
        LoadingOutcome::Initialized(Err(err)) => panic!("unexpected init err: {err}"),
        LoadingOutcome::Standby => panic!("unexpected standby"),
        LoadingOutcome::Stop => panic!("unexpected stop"),
    }
    assert!(in_flight.is_none(), "completed loader must be cleared");
    assert_eq!(
        spawn_count.load(Ordering::SeqCst),
        1,
        "at most one sherpa-model-loader thread may ever be spawned across rapid bounce"
    );

    tx.send(Event::Stop(StopCause::Manual)).unwrap();
    InFlightLoader::join_and_drop(&mut in_flight);
}
