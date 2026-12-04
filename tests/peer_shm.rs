//! membrama as a peer over the shared-memory regions (docs/design.md, "The turn, over GraphLink"). The test plays the seat (tests/common).
mod common;
use common::{key, FakeSeat};
use graphlink_core::frame::{Op, Target};
use graphlink_core::link::Event;
use graphlink_shm::cells::CellsReader;
use serde_json::json;

#[test]
fn v2_negotiates_without_cell_regions_and_replicates_values() {
    use graphlink_core::frame::ValBody;
    use graphlink_core::link::{Link, Me};
    use graphlink_core::transport::Transport;
    use graphlink_shm::v2::V2Params;
    use graphlink_shm::{remove_region, Shm};
    use membrama::peer::{Peer, Seen};
    let name = format!("v2m{}a", std::process::id());
    for r in ["ctl", "sc", "pc"] { let _ = remove_region(&format!("/gl-{name}-{r}")); }
    let mut ctl = Shm::create(format!("/gl-{name}-ctl"), 65536).unwrap();
    let mut link = Link::new(Me { ns: "membrane".into(), build: "test".into(), epoch: 1.0, support: vec![1, 2], initiator: true });
    ctl.send(&link.open()).unwrap();
    let p = V2Params { queue_bytes: 8192, window: 128, stall_s: 60.0, reassembly_bytes: 100000 };
    let mut peer = Peer::attach_with(&name, "membrama", &common::NUMBERS, Some(p)).unwrap().with_token("secret".into());
    assert!(CellsReader::attach(format!("/gl-{name}-pc")).is_err());
    peer.poll().unwrap();
    let hello = ctl.recv().unwrap().unwrap();
    let (events, _) = link.receive(hello);
    assert!(events.iter().any(|e| matches!(e, Event::Opened { version: 2, peer_token: Some(t), .. } if t == "secret")));
    assert_eq!(peer.version(), 2);
    assert!(peer.speaks_v2());
    let f = link.send(vec![Op::Val { id: "membrane::X:1".into(), r: 1.0, rid: None, body: ValBody::Props(json!({"a": 7})) }]).unwrap();
    ctl.send(&f).unwrap();
    peer.poll().unwrap();
    assert_eq!(peer.read("membrane::X:1", "a").unwrap(), Some(json!(7)));
    assert_eq!(peer.exists("membrane::X:1").unwrap(), Some(true));
    assert_eq!(peer.scan("membrane::X:").unwrap().len(), 1);
    let f = link.send(vec![Op::Val { id: "membrane::X:1".into(), r: 2.0, rid: None, body: ValBody::Refused("too large".into()) }]).unwrap();
    ctl.send(&f).unwrap(); peer.poll().unwrap();
    assert_eq!(peer.seen("membrane::X:1", "a").unwrap(), Seen::Refused("too large".into()));
    let f = link.send(vec![Op::Val { id: "membrane::X:1".into(), r: 3.0, rid: None, body: ValBody::Gone }]).unwrap();
    ctl.send(&f).unwrap(); peer.poll().unwrap();
    assert_eq!(peer.exists("membrane::X:1").unwrap(), Some(false));
    assert_eq!(peer.read("membrane::X:1", "a").unwrap(), None);
    for r in ["ctl", "sc", "pc"] { let _ = remove_region(&format!("/gl-{name}-{r}")); }
}

#[test]
fn v2_falls_back_after_hello_and_waits_for_the_seats_table() {
    use graphlink_core::link::{Link, Me};
    use graphlink_core::transport::Transport;
    use graphlink_shm::cells::Cells;
    use graphlink_shm::v2::V2Params;
    use graphlink_shm::{remove_region, Shm};
    let name = format!("v2m{}b", std::process::id());
    for r in ["ctl", "sc", "pc"] { let _ = remove_region(&format!("/gl-{name}-{r}")); }
    let mut ctl = Shm::create(format!("/gl-{name}-ctl"), 65536).unwrap();
    let mut link = Link::new(Me { ns: "membrane".into(), build: "test".into(), epoch: 1.0, support: vec![1], initiator: true });
    ctl.send(&link.open()).unwrap();
    let p = V2Params { queue_bytes: 8192, window: 128, stall_s: 60.0, reassembly_bytes: 100000 };
    let mut peer = membrama::peer::Peer::attach_with(&name, "membrama", &common::NUMBERS, Some(p)).unwrap();
    assert!(CellsReader::attach(format!("/gl-{name}-pc")).is_err());
    peer.poll().unwrap();
    let hello = ctl.recv().unwrap().unwrap();
    let (events, _) = link.receive(hello);
    assert!(events.iter().any(|e| matches!(e, Event::Opened { version: 1, .. })));
    assert!(!peer.is_open());
    let table = Cells::create(format!("/gl-{name}-sc"), 64, 128, 4096, 1).unwrap();
    peer.poll().unwrap();
    assert!(peer.is_open());
    assert!(!peer.speaks_v2());
    peer.publish("membrama::Reply:1", "state", &json!("done")).unwrap();
    let reader = CellsReader::attach(format!("/gl-{name}-pc")).unwrap();
    assert_eq!(reader.get(&key("membrama::Reply:1", "state"), 1_000_000, 32).unwrap().unwrap().value, json!("done"));
    drop(table);
    for r in ["ctl", "sc", "pc"] { let _ = remove_region(&format!("/gl-{name}-{r}")); }
}

#[test]
fn v2_gap_and_bye_stop_the_peer() {
    use graphlink_core::frame::Frame;
    use graphlink_core::link::{Link, Me};
    use graphlink_core::transport::Transport;
    use graphlink_shm::v2::V2Params;
    use graphlink_shm::{remove_region, Shm};
    for (tag, gap) in [("g", true), ("h", false)] {
        let name = format!("v2m{}{}", std::process::id(), tag);
        for r in ["ctl", "sc", "pc"] { let _ = remove_region(&format!("/gl-{name}-{r}")); }
        let mut ctl = Shm::create(format!("/gl-{name}-ctl"), 65536).unwrap();
        let mut link = Link::new(Me { ns: "membrane".into(), build: "test".into(), epoch: 1.0, support: vec![1, 2], initiator: true });
        ctl.send(&link.open()).unwrap();
        let p = V2Params { queue_bytes: 8192, window: 128, stall_s: 60.0, reassembly_bytes: 100000 };
        let mut peer = membrama::peer::Peer::attach_with(&name, "membrama", &common::NUMBERS, Some(p)).unwrap();
        peer.poll().unwrap();
        while let Some(f) = ctl.recv().unwrap() { link.receive(f); }
        let f = if gap { Frame { v: 2, n: 99, ack: 0, ops: vec![] } } else { link.bye("shutdown") };
        ctl.send(&f).unwrap();
        let e = peer.poll().unwrap_err();
        assert!(e.contains(if gap { "gap" } else { "shutdown" }), "{e}");
        for r in ["ctl", "sc", "pc"] { let _ = remove_region(&format!("/gl-{name}-{r}")); }
    }
}

#[test]
fn v1_fallback_reports_invalid_seat_region() {
    use graphlink_core::link::{Link, Me};
    use graphlink_core::transport::Transport;
    use graphlink_shm::v2::V2Params;
    use graphlink_shm::{remove_region, Shm};
    let name = format!("v2m{}i", std::process::id());
    for r in ["ctl", "sc", "pc"] { let _ = remove_region(&format!("/gl-{name}-{r}")); }
    let mut ctl = Shm::create(format!("/gl-{name}-ctl"), 65536).unwrap();
    let _junk = graphlink_shm::junk_region_for_test(&format!("/gl-{name}-sc"), 1024).unwrap();
    let mut link = Link::new(Me { ns: "membrane".into(), build: "test".into(), epoch: 1.0, support: vec![1], initiator: true });
    ctl.send(&link.open()).unwrap();
    let p = V2Params { queue_bytes: 8192, window: 128, stall_s: 60.0, reassembly_bytes: 100000 };
    let mut peer = membrama::peer::Peer::attach_with(&name, "membrama", &common::NUMBERS, Some(p)).unwrap();
    assert!(peer.poll().unwrap_err().contains("magic"));
    for r in ["ctl", "sc", "pc"] { let _ = remove_region(&format!("/gl-{name}-{r}")); }
}

#[test]
fn the_peer_answers_the_seats_hello_with_its_namespace() {
    let mut seat = FakeSeat::start("a");
    let mut peer = seat.peer();
    let events = seat.run(&mut peer);
    assert!(events.iter().any(|e| matches!(e, Event::Opened { peer_ns, .. } if peer_ns == "membrama")), "the seat should see the peer open: {events:?}");
    assert!(peer.is_open());
}

#[test]
fn a_node_the_peer_publishes_is_read_by_the_seat_from_the_peers_table() {
    let mut seat = FakeSeat::start("b");
    let mut peer = seat.peer();
    seat.run(&mut peer);
    peer.publish("membrama::Reply:7", "state", &json!("running")).unwrap();
    peer.publish("membrama::Reply:7", "state", &json!("done")).unwrap();
    let reader = CellsReader::attach(format!("/gl-{}-pc", seat.name)).unwrap();
    let cell = reader.get(&key("membrama::Reply:7", "state"), 1_000_000, 32).unwrap().expect("the cell is there");
    assert_eq!(cell.value, json!("done"));
    assert_eq!(cell.rev, 2.0, "each write of the same cell is the next revision");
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
fn a_cell_the_seat_published_is_read_by_the_peer() {
    let mut seat = FakeSeat::start("d");
    let mut peer = seat.peer();
    seat.run(&mut peer);
    seat.table.put(&key("membrane::LlmRequest:7", "server"), 1.0, &json!("qwen3")).unwrap();
    assert_eq!(peer.read("membrane::LlmRequest:7", "server").unwrap(), Some(json!("qwen3")));
    assert_eq!(peer.read("membrane::LlmRequest:7", "nothing").unwrap(), None);
}

#[test]
fn scan_lists_the_live_cells_under_a_prefix() {
    let mut seat = FakeSeat::start("e");
    let mut peer = seat.peer();
    seat.run(&mut peer);
    seat.put("membrane::LlmRequest:1", "server", json!("m"));
    seat.put("membrane::LlmRequest:1", "parts", json!(["membrane::LlmPart:1:0"]));
    seat.put("membrane::LlmRequest:2", "server", json!("m"));
    seat.put("membrane::Other:1", "server", json!("x"));
    let mut got = peer.scan("membrane::LlmRequest:").unwrap();
    got.sort_by(|a, b| (a.0.clone(), a.1.clone()).cmp(&(b.0.clone(), b.1.clone())));
    assert_eq!(got, vec![
        ("membrane::LlmRequest:1".to_string(), "parts".to_string(), json!(["membrane::LlmPart:1:0"])),
        ("membrane::LlmRequest:1".to_string(), "server".to_string(), json!("m")),
        ("membrane::LlmRequest:2".to_string(), "server".to_string(), json!("m")),
    ]);
}

#[test]
fn the_peer_sees_the_seats_end_close() {
    use graphlink_shm::{remove_region, Shm};
    let name = format!("mt{}z", std::process::id() % 100000);
    for r in ["ctl", "sc", "pc"] { let _ = remove_region(&format!("/gl-{name}-{r}")); }
    let ctl = Shm::create(format!("/gl-{name}-ctl"), 65536).unwrap();
    let _table = graphlink_shm::cells::Cells::create(format!("/gl-{name}-sc"), 64, 128, 4096, 1).unwrap();
    let peer = membrama::peer::Peer::attach(&name, "membrama", &common::NUMBERS).unwrap();
    assert!(!peer.is_closed(), "open while the seat's end is there");
    drop(ctl);
    assert!(peer.is_closed(), "closed once the seat's end is dropped");
    for r in ["ctl", "sc", "pc"] { let _ = remove_region(&format!("/gl-{name}-{r}")); }
}

#[test]
fn the_peers_hello_carries_the_token_the_seat_made_for_it() {
    let mut seat = FakeSeat::start("f");
    let mut peer = seat.peer().with_token("the-token".to_string());
    let events = seat.run(&mut peer);
    assert!(events.iter().any(|e| matches!(e, Event::Opened { peer_token: Some(t), .. } if t == "the-token")), "the seat should see the token: {events:?}");
}
