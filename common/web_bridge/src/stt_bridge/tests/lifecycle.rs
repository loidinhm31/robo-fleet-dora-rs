use super::*;

#[test]
fn disconnect_enqueues_stop_after_start_was_delivered() {
    let bridge = bridge(16);
    let id = Uuid::new_v4();
    bridge
        .handle_control("socket-a", start(id), Some("rover-a"), true)
        .unwrap();
    deliver_next(&bridge);
    assert_eq!(bridge.close_owner("socket-a"), 1);
    assert!(matches!(
        deliver_next(&bridge),
        Some(SttDoraMessage::Control(BrowserControlOutput::Stop { stream_id })) if stream_id == id
    ));
}

#[test]
fn delivery_failure_retries_same_message_before_following_audio() {
    let bridge = bridge(16);
    let id = Uuid::new_v4();
    bridge
        .handle_control("socket-a", start(id), Some("rover-a"), true)
        .unwrap();
    bridge.handle_audio("socket-a", audio(id, 0)).unwrap();

    let start_message = bridge.pop_message().unwrap();
    bridge.retry_delivery(start_message.clone());
    assert_eq!(bridge.pop_message(), Some(start_message));
    bridge.complete_delivery();
    assert!(matches!(
        deliver_next(&bridge),
        Some(SttDoraMessage::Audio { .. })
    ));
}

#[test]
fn explicit_stop_preserves_start_audio_stop_order() {
    let bridge = bridge(16);
    let id = Uuid::new_v4();
    bridge
        .handle_control("socket-a", start(id), Some("rover-a"), true)
        .unwrap();
    bridge.handle_audio("socket-a", audio(id, 0)).unwrap();
    assert!(matches!(
        deliver_next(&bridge),
        Some(SttDoraMessage::Control(BrowserControlOutput::Start { .. }))
    ));
    bridge
        .handle_control(
            "socket-a",
            VoiceCommandControl::Stop { stream_id: id },
            None,
            false,
        )
        .unwrap();

    assert!(matches!(
        deliver_next(&bridge),
        Some(SttDoraMessage::Audio { .. })
    ));
    assert!(matches!(
        deliver_next(&bridge),
        Some(SttDoraMessage::Control(BrowserControlOutput::Stop { .. }))
    ));
}

#[test]
fn stop_before_start_delivery_cancels_stream_atomically() {
    let bridge = bridge(16);
    let id = Uuid::new_v4();
    bridge
        .handle_control("socket-a", start(id), Some("rover-a"), true)
        .unwrap();
    bridge.handle_audio("socket-a", audio(id, 0)).unwrap();
    bridge
        .handle_control(
            "socket-a",
            VoiceCommandControl::Stop { stream_id: id },
            None,
            false,
        )
        .unwrap();

    assert_eq!(deliver_next(&bridge), None);
    assert!(bridge
        .handle_control("socket-a", start(id), Some("rover-a"), true)
        .is_ok());
}

#[test]
fn total_closing_ownership_is_bounded() {
    let bridge = bridge(8);
    for _ in 0..8 {
        let id = Uuid::new_v4();
        bridge
            .handle_control("socket-a", start(id), Some("rover-a"), true)
            .unwrap();
        deliver_next(&bridge);
        bridge
            .handle_control(
                "socket-a",
                VoiceCommandControl::Stop { stream_id: id },
                None,
                false,
            )
            .unwrap();
        deliver_next(&bridge);
    }
    assert!(bridge
        .handle_control("socket-a", start(Uuid::new_v4()), Some("rover-a"), true)
        .is_err());
}

#[tokio::test]
async fn close_owner_and_sweep_notify_when_stop_pushed_despite_net_queue_shrink() {
    // 1. close_owner cancels an unstarted stream (Start + Audio = -2) while pushing Stop (+1)
    // for an active stream of the same owner. Net queue shrinks (2 -> 1), yet Stop was pushed.
    let close_bridge = bridge(16);
    let close_notify = close_bridge.notifier();
    let active_id = Uuid::new_v4();
    let unstarted_id = Uuid::new_v4();

    close_bridge
        .handle_control("socket-a", start(active_id), Some("rover-a"), true)
        .unwrap();
    deliver_next(&close_bridge);

    close_bridge
        .handle_control("socket-a", start(unstarted_id), Some("rover-a"), true)
        .unwrap();
    close_bridge
        .handle_audio("socket-a", audio(unstarted_id, 0))
        .unwrap();
    // Consume the permit from unstarted_id's Start/Audio while keeping those 2 items queued.
    tokio::time::timeout(Duration::from_millis(50), close_notify.notified())
        .await
        .expect("setup enqueue should store notify permit");

    assert_eq!(close_bridge.close_owner("socket-a"), 2);
    tokio::time::timeout(Duration::from_millis(50), close_notify.notified())
        .await
        .expect("close_owner must notify when a Stop is pushed even if net queue length shrank");
    assert!(matches!(
        deliver_next(&close_bridge),
        Some(SttDoraMessage::Control(BrowserControlOutput::Stop { stream_id })) if stream_id == active_id
    ));
    assert_eq!(deliver_next(&close_bridge), None);

    // 2. sweep cancels an idle unstarted stream (-2) while pushing Stop (+1) for an idle active stream.
    let sweep_bridge = SttBridge::new(SttBridgeConfig {
        queue_capacity: 16,
        stream_idle_ttl: Duration::from_millis(15),
        closing_ttl: Duration::from_secs(15),
    });
    let sweep_notify = sweep_bridge.notifier();
    let sweep_active = Uuid::new_v4();
    let sweep_unstarted = Uuid::new_v4();

    sweep_bridge
        .handle_control("socket-a", start(sweep_active), Some("rover-a"), true)
        .unwrap();
    deliver_next(&sweep_bridge);

    sweep_bridge
        .handle_control("socket-b", start(sweep_unstarted), Some("rover-a"), true)
        .unwrap();
    sweep_bridge
        .handle_audio("socket-b", audio(sweep_unstarted, 0))
        .unwrap();
    tokio::time::timeout(Duration::from_millis(50), sweep_notify.notified())
        .await
        .expect("setup enqueue should store notify permit");

    tokio::time::sleep(Duration::from_millis(25)).await;
    sweep_bridge.sweep();
    tokio::time::timeout(Duration::from_millis(50), sweep_notify.notified())
        .await
        .expect("sweep must notify when a Stop is pushed even if net queue length shrank");
    assert!(matches!(
        deliver_next(&sweep_bridge),
        Some(SttDoraMessage::Control(BrowserControlOutput::Stop { stream_id })) if stream_id == sweep_active
    ));
    assert_eq!(deliver_next(&sweep_bridge), None);
}
