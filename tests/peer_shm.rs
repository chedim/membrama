//! membrama as a peer over the control rings, protocol v2 (docs/design.md, "The turn, over GraphLink"). The test plays the seat (tests/common).
mod common;
use common::FakeSeat;
use graphlink_core::frame::{Frame, Op, Target};
use graphlink_core::link::Event;
use graphlink_shm::peer::Seen;
use graphlink_shm::v2::V2Params;
use serde_json::json;

#[test]
fn the_peer_answers_the_seats_hello_with_its_namespace() {
    let mut seat = FakeSeat::start("a");
    let mut peer = seat.peer();
    let events = seat.run(&mut peer);
    assert!(events.iter().any(|e| matches!(e, Event::Opened { peer_ns, version: 2, .. } if peer_ns == "membrama")), "the seat should see the peer open in v2: {events:?}");
    assert!(peer.is_open());
}

#[test]
fn the_peers_hello_carries_the_token_the_seat_made_for_it() {
    let mut seat = FakeSeat::start("f");
    let mut peer = seat.peer().with_token("the-token".to_string());
    let events = seat.run(&mut peer);
    assert!(events.iter().any(|e| matches!(e, Event::Opened { peer_token: Some(t), .. } if t == "the-token")), "the seat should see the token: {events:?}");
}

#[test]
fn a_node_the_peer_publishes_is_shown_to_the_seat_and_its_latest_value_wins() {
    let mut seat = FakeSeat::start("b");
    let mut peer = seat.peer();
    seat.run(&mut peer);
    peer.publish("membrama::Reply:7", "state", &json!("running")).unwrap();
    peer.publish("membrama::Reply:7", "state", &json!("done")).unwrap();
    seat.run(&mut peer);
    assert_eq!(seat.reader().get("membrama::Reply:7", "state"), Some(json!("done")));
    peer.retire("membrama::Reply:7").unwrap();
    seat.run(&mut peer);
    assert_eq!(seat.reader().get("membrama::Reply:7", "state"), None, "the seat is told the node is gone");
}

#[test]
fn a_subscription_reaches_the_seat_as_a_sub_op() {
    let mut seat = FakeSeat::start("c");
    let mut peer = seat.peer();
    seat.run(&mut peer);
    peer.subscribe(Target::Id("membrane::LlmRequest:7".into()), None).unwrap();
    let events = seat.run(&mut peer);
    assert!(events.iter().any(|e| matches!(e, Event::Op(Op::Sub { target: Target::Id(id), .. }) if id == "membrane::LlmRequest:7")), "the seat should get the sub: {events:?}");
}

#[test]
fn a_value_the_seat_exports_is_read_by_the_peer_and_a_refusal_is_told_from_absence() {
    let mut seat = FakeSeat::start("d");
    let mut peer = seat.peer();
    seat.run(&mut peer);
    seat.put("membrane::LlmRequest:7", "server", json!("qwen3"));
    seat.run(&mut peer);
    assert_eq!(peer.read("membrane::LlmRequest:7", "server").unwrap(), Some(json!("qwen3")));
    assert_eq!(peer.read("membrane::LlmRequest:7", "nothing").unwrap(), None);
    assert_eq!(peer.seen("membrane::LlmRequest:7", "server").unwrap(), Seen::Live(json!("qwen3")));
    assert_eq!(peer.seen("membrane::LlmRequest:8", "server").unwrap(), Seen::Absent);
    assert_eq!(peer.exists("membrane::LlmRequest:7").unwrap(), Some(true));
    seat.refuse("membrane::LlmRequest:9", "text", "too large");
    seat.run(&mut peer);
    assert_eq!(peer.seen("membrane::LlmRequest:9", "text").unwrap(), Seen::Refused("too large".into()));
    seat.retire("membrane::LlmRequest:7");
    seat.run(&mut peer);
    assert_eq!(peer.exists("membrane::LlmRequest:7").unwrap(), Some(false));
    assert_eq!(peer.read("membrane::LlmRequest:7", "server").unwrap(), None);
}

#[test]
fn scan_lists_the_values_under_a_prefix() {
    let mut seat = FakeSeat::start("e");
    let mut peer = seat.peer();
    seat.run(&mut peer);
    seat.put("membrane::LlmRequest:1", "server", json!("m"));
    seat.put("membrane::LlmRequest:1", "parts", json!(["membrane::LlmPart:1:0"]));
    seat.put("membrane::LlmRequest:2", "server", json!("m"));
    seat.put("membrane::Other:1", "server", json!("x"));
    seat.run(&mut peer);
    let mut got = peer.scan("membrane::LlmRequest:").unwrap();
    got.sort_by(|a, b| (a.0.clone(), a.1.clone()).cmp(&(b.0.clone(), b.1.clone())));
    assert_eq!(got, vec![
        ("membrane::LlmRequest:1".to_string(), "parts".to_string(), json!(["membrane::LlmPart:1:0"])),
        ("membrane::LlmRequest:1".to_string(), "server".to_string(), json!("m")),
        ("membrane::LlmRequest:2".to_string(), "server".to_string(), json!("m")),
    ]);
    assert_eq!(peer.scan_ids("membrane::LlmRequest:").unwrap(), vec!["membrane::LlmRequest:1".to_string(), "membrane::LlmRequest:2".to_string()]);
}

#[test]
fn a_request_and_a_reply_far_beyond_any_table_size_pass_whole() {
    // 3 MiB each way over a 64 KiB ring: the value is cut into pieces on the link and put together again, whatever its size
    let p = V2Params { queue_bytes: 16 << 20, window: 64, stall_s: 60.0, reassembly_bytes: 16 << 20 };
    let mut seat = FakeSeat::start_with("big", p);
    let mut peer = seat.peer_with(p);
    seat.run(&mut peer);
    let text = "ab\u{e9}".repeat(1 << 20);
    seat.put("membrane::LlmPart:1:0", "text", json!(text));
    let mut got = None;
    for _ in 0..2000 { peer.poll().unwrap(); seat.step(); if let Some(v) = peer.read("membrane::LlmPart:1:0", "text").unwrap() { got = Some(v); break; } }
    assert_eq!(got, Some(json!(text)), "the request arrived whole");
    peer.publish("membrama::Chunk:1:0", "text", &json!(text)).unwrap();
    let mut back = None;
    for _ in 0..2000 { peer.poll().unwrap(); if let Some(v) = seat.reader().get("membrama::Chunk:1:0", "text") { back = Some(v); break; } }
    assert_eq!(back, Some(json!(text)), "the reply arrived whole");
}

#[test]
fn a_frame_gap_and_a_bye_stop_the_peer() {
    for (tag, gap) in [("g", true), ("h", false)] {
        let mut seat = FakeSeat::start(tag);
        let mut peer = seat.peer();
        seat.run(&mut peer);
        let f = if gap { Frame { v: 2, n: 999, ack: 0, ops: vec![] } } else { seat.bye("shutdown") };
        seat.send_frame(&f);
        let e = peer.poll().unwrap_err();
        assert!(e.contains(if gap { "gap" } else { "shutdown" }), "{e}");
    }
}

#[test]
fn the_peer_sees_the_seats_end_close() {
    let seat = FakeSeat::start("z");
    let peer = seat.peer();
    assert!(!peer.is_closed(), "open while the seat's end is there");
    drop(seat);
    assert!(peer.is_closed(), "closed once the seat's end is dropped");
}
