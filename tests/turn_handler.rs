//! The turn handler (docs/design.md, "The turn, over GraphLink"): the seat writes a request node and its part nodes into its table; the handler runs
//! the complete request through a generator and publishes the reply and its chunks in the peer's table. A fake generator stands in for the model.
mod common;
use common::{cell, FakeSeat};
use graphlink_core::frame::{Op, Target};
use graphlink_core::link::Event;
use membrama::peer::Peer;
use membrama::turn::{Generator, Handler, Job, PartKind, Usage};
use serde_json::{json, Value as J};

#[derive(Default)]
struct FakeGen { pieces: Vec<String>, fail: Option<String>, seen: Vec<Vec<String>>, usage: Usage }
impl Generator for FakeGen {
    fn generate(&mut self, job: &Job, on_text: &mut dyn FnMut(&str) -> bool) -> Result<Usage, String> {
        self.seen.push(job.parts.iter().map(|p| p.text.clone()).collect());
        if let Some(f) = &self.fail { return Err(f.clone()); }
        for p in &self.pieces { if !on_text(p) { break; } }
        Ok(self.usage.clone())
    }
}

fn started(tag: &str) -> (FakeSeat, Peer, Handler) {
    let mut seat = FakeSeat::start(tag);
    let mut peer = seat.peer();
    seat.run(&mut peer);
    (seat, peer, Handler::new())
}
fn ticks(h: &mut Handler, peer: &mut Peer, g: &mut FakeGen) { for _ in 0..5 { h.tick(peer, g).unwrap(); } }

/// the seat writes a part node
fn part(seat: &mut FakeSeat, id: &str, n: usize, text: &str) {
    let eid = format!("membrane::LlmPart:{id}:{n}");
    seat.put(&eid, "kind", json!("text"));
    seat.put(&eid, "text", json!(text));
}
/// the seat writes the request node listing `n` parts
fn request(seat: &mut FakeSeat, id: &str, n: usize, settings: J) {
    let eid = format!("membrane::LlmRequest:{id}");
    seat.put(&eid, "server", json!("membrama"));
    seat.put(&eid, "parts", json!((0..n).map(|i| format!("membrane::LlmPart:{id}:{i}")).collect::<Vec<_>>()));
    seat.put(&eid, "settings", settings);
}

#[test]
fn v2_generation_pumps_abort_and_preserves_unrelated_events() {
    use graphlink_core::frame::ValBody;
    use graphlink_core::link::{Link, Me};
    use graphlink_core::replica::{ReaderLimits, Replica};
    use graphlink_core::transport::Transport;
    use graphlink_shm::v2::V2Params;
    use graphlink_shm::{remove_region, Shm};
    let name = format!("v2t{}a", std::process::id());
    for r in ["ctl", "sc", "pc"] { let _ = remove_region(&format!("/gl-{name}-{r}")); }
    let mut ctl = Shm::create(format!("/gl-{name}-ctl"), 65536).unwrap();
    let mut link = Link::new(Me { ns: "membrane".into(), build: "test".into(), epoch: 1.0, support: vec![1, 2], initiator: true });
    ctl.send(&link.open()).unwrap();
    let p = V2Params { queue_bytes: 8192, window: 128, stall_s: 60.0, reassembly_bytes: 100000 };
    let mut peer = Peer::attach(&name, "membrama", p).unwrap();
    peer.poll().unwrap();
    while let Some(f) = ctl.recv().unwrap() { link.receive(f); }
    let sub = link.send(vec![Op::Sub { target: Target::Prefix("membrama::".into()), props: None, limit: None }]).unwrap();
    ctl.send(&sub).unwrap();
    let mut handler = Handler::new();
    handler.tick(&mut peer, &mut FakeGen::default()).unwrap();
    while let Some(f) = ctl.recv().unwrap() { link.receive(f); }
    let vals = vec![
        Op::Val { id: "membrane::LlmPart:1:0".into(), r: 1.0, t: None, rid: None, body: ValBody::Props(json!({"kind":"text", "text":"hello"})) },
        Op::Val { id: "membrane::LlmRequest:1".into(), r: 1.0, t: None, rid: None, body: ValBody::Props(json!({"server":"membrama", "parts":["membrane::LlmPart:1:0"], "settings":{"max_new":10}})) },
    ];
    let f = link.send(vals).unwrap(); ctl.send(&f).unwrap();
    struct During<'a> { ctl: &'a mut Shm, link: &'a mut Link, stopped: bool }
    impl Generator for During<'_> {
        fn generate(&mut self, _: &Job, on_text: &mut dyn FnMut(&str) -> bool) -> Result<Usage, String> {
            let f = self.link.send(vec![
                Op::Val { id: "membrane::LlmRequest:1".into(), r: 2.0, t: None, rid: None, body: ValBody::Props(json!({"abort":true})) },
                Op::Res { wid: "other".into(), refused: None },
            ]).unwrap();
            self.ctl.send(&f).unwrap();
            self.stopped = !on_text("hi");
            Ok(Usage::default())
        }
    }
    let mut generator = During { ctl: &mut ctl, link: &mut link, stopped: false };
    let events = handler.tick(&mut peer, &mut generator).unwrap();
    assert!(generator.stopped);
    assert!(events.iter().any(|e| matches!(e, Event::Op(Op::Res { wid, .. }) if wid == "other")));
    let mut replica = Replica::new(ReaderLimits { reassembly_bytes: 100000 });
    while let Some(f) = ctl.recv().unwrap() {
        let (events, _) = link.receive(f);
        for e in events { if let Event::Op(op) = e { replica.apply(&op); } }
    }
    assert_eq!(replica.get("membrama::Reply:1").unwrap().props["state"], json!("aborted"));
    assert_eq!(replica.get("membrama::Chunk:1:0").unwrap().props["text"], json!("hi"));
    assert_eq!(link.unacked(), 0);
    for r in ["ctl", "sc", "pc"] { let _ = remove_region(&format!("/gl-{name}-{r}")); }
}

#[test]
fn a_complete_request_is_run_and_answered() {
    let (mut seat, mut peer, mut h) = started("t1");
    part(&mut seat, "1", 0, "Context: ");
    part(&mut seat, "1", 1, "Zorvex lives in Lima.");
    request(&mut seat, "1", 2, json!({"max_new": 12}));
    let mut g = FakeGen { pieces: vec!["Li".into(), "ma".into()], usage: Usage { read: 7, loaded: 0, generated: 2 }, ..Default::default() };
    ticks(&mut h, &mut peer, &mut g);
    assert_eq!(g.seen, vec![vec!["Context: ".to_string(), "Zorvex lives in Lima.".to_string()]], "the generator gets the parts as the seat wrote them, in order");
    let r = seat.reader();
    assert_eq!(cell(&r, "membrama::Reply:1", "state"), Some(json!("done")));
    assert_eq!(cell(&r, "membrama::Reply:1", "chunks"), Some(json!(1)));
    assert_eq!(cell(&r, "membrama::Chunk:1:0", "text"), Some(json!("Lima")));
    assert_eq!(cell(&r, "membrama::Reply:1", "usage"), Some(json!({"read": 7, "loaded": 0, "generated": 2})));
}

#[test]
fn a_request_missing_a_part_waits_for_it() {
    let (mut seat, mut peer, mut h) = started("t2");
    part(&mut seat, "1", 0, "Context: ");
    request(&mut seat, "1", 2, json!({"max_new": 12}));
    let mut g = FakeGen { pieces: vec!["ok".into()], ..Default::default() };
    ticks(&mut h, &mut peer, &mut g);
    assert!(g.seen.is_empty(), "not run while a part is missing");
    assert_eq!(cell(&seat.reader(), "membrama::Reply:1", "state"), None);
    part(&mut seat, "1", 1, "the rest");
    ticks(&mut h, &mut peer, &mut g);
    assert_eq!(g.seen.len(), 1);
    assert_eq!(cell(&seat.reader(), "membrama::Reply:1", "state"), Some(json!("done")));
}

#[test]
fn a_request_is_run_once() {
    let (mut seat, mut peer, mut h) = started("t3");
    part(&mut seat, "1", 0, "hi");
    request(&mut seat, "1", 1, json!({"max_new": 12}));
    let mut g = FakeGen { pieces: vec!["x".into()], ..Default::default() };
    ticks(&mut h, &mut peer, &mut g);
    ticks(&mut h, &mut peer, &mut g);
    assert_eq!(g.seen.len(), 1);
}

#[test]
fn a_long_reply_is_one_chunk_that_grows_whatever_its_size() {
    let (mut seat, mut peer, mut h) = started("t4");
    part(&mut seat, "1", 0, "hi");
    request(&mut seat, "1", 1, json!({"max_new": 4000}));
    let mut g = FakeGen { pieces: vec!["\u{e9}".to_string(); 2500], ..Default::default() };   // 5000 bytes
    ticks(&mut h, &mut peer, &mut g);
    seat.run(&mut peer);   // the link has a window: the last values of a long stream wait for the seat's acknowledgement
    let r = seat.reader();
    assert_eq!(cell(&r, "membrama::Chunk:1:0", "text"), Some(json!("\u{e9}".repeat(2500))));
    assert_eq!(cell(&r, "membrama::Chunk:1:1", "text"), None, "no second chunk: the size of a reply is not a reason to cut it");
    assert_eq!(cell(&r, "membrama::Reply:1", "chunks"), Some(json!(1)));
}

#[test]
fn the_reply_streams_while_the_model_writes() {
    // the text so far is shown at every piece (the chunk is rewritten as it grows), not at the end of the request
    struct Watch { seat: FakeSeat, seen: Vec<String> }
    impl Generator for Watch {
        fn generate(&mut self, _job: &Job, on_text: &mut dyn FnMut(&str) -> bool) -> Result<Usage, String> {
            for p in ["a", "b", "c"] {
                on_text(p);
                self.seen.push(cell(&self.seat.reader(), "membrama::Chunk:1:0", "text").and_then(|v| v.as_str().map(String::from)).unwrap_or_default());
            }
            Ok(Usage::default())
        }
    }
    let (mut seat, mut peer, mut h) = started("t4s");
    part(&mut seat, "1", 0, "hi");
    request(&mut seat, "1", 1, json!({"max_new": 4}));
    let mut g = Watch { seat: seat.clone(), seen: vec![] };
    for _ in 0..5 { h.tick(&mut peer, &mut g).unwrap(); }
    assert_eq!(g.seen, vec!["a", "ab", "abc"]);
}

#[test]
fn a_failed_generation_is_an_error_reply() {
    let (mut seat, mut peer, mut h) = started("t5");
    part(&mut seat, "1", 0, "hi");
    request(&mut seat, "1", 1, json!({"max_new": 12}));
    let mut g = FakeGen { fail: Some("boom".into()), ..Default::default() };
    ticks(&mut h, &mut peer, &mut g);
    let r = seat.reader();
    assert_eq!(cell(&r, "membrama::Reply:1", "state"), Some(json!("error")));
    assert!(cell(&r, "membrama::Reply:1", "error").unwrap().as_str().unwrap().contains("boom"));
}

#[test]
fn a_request_aborted_before_it_starts_is_not_run() {
    let (mut seat, mut peer, mut h) = started("t6");
    part(&mut seat, "1", 0, "hi");
    request(&mut seat, "1", 1, json!({"max_new": 12}));
    seat.put("membrane::LlmRequest:1", "abort", json!(true));
    let mut g = FakeGen { pieces: vec!["x".into()], ..Default::default() };
    ticks(&mut h, &mut peer, &mut g);
    assert!(g.seen.is_empty());
    assert_eq!(cell(&seat.reader(), "membrama::Reply:1", "state"), Some(json!("aborted")));
}

#[test]
fn a_request_without_max_new_is_an_error_not_a_guess() {
    let (mut seat, mut peer, mut h) = started("t7");
    part(&mut seat, "1", 0, "hi");
    request(&mut seat, "1", 1, json!({}));
    let mut g = FakeGen { pieces: vec!["x".into()], ..Default::default() };
    ticks(&mut h, &mut peer, &mut g);
    assert!(g.seen.is_empty());
    let r = seat.reader();
    assert_eq!(cell(&r, "membrama::Reply:1", "state"), Some(json!("error")));
    assert!(cell(&r, "membrama::Reply:1", "error").unwrap().as_str().unwrap().contains("max_new"));
}

#[test]
fn an_entity_part_carries_its_id_and_version() {
    let (mut seat, mut peer, mut h) = started("t8");
    let eid = "membrane::LlmPart:1:0";
    seat.put(eid, "kind", json!("entity")); seat.put(eid, "entity", json!("Zorvex")); seat.put(eid, "version", json!("v3")); seat.put(eid, "text", json!("Zorvex lives in Lima."));
    request(&mut seat, "1", 1, json!({"max_new": 12}));
    struct Probe(Option<PartKind>);
    impl Generator for Probe { fn generate(&mut self, job: &Job, _: &mut dyn FnMut(&str) -> bool) -> Result<Usage, String> { self.0 = Some(job.parts[0].kind.clone()); Ok(Usage::default()) } }
    let mut p = Probe(None);
    for _ in 0..5 { h.tick(&mut peer, &mut p).unwrap(); }
    assert_eq!(p.0, Some(PartKind::Entity { eid: "Zorvex".into(), version: "v3".into() }));
}

#[test]
fn the_handler_subscribes_to_requests_and_their_parts() {
    let (mut seat, mut peer, mut h) = started("t9");
    let mut g = FakeGen::default();
    h.tick(&mut peer, &mut g).unwrap();
    let events = seat.run(&mut peer);
    let prefixes: Vec<String> = events.iter().filter_map(|e| match e { Event::Op(Op::Sub { target: Target::Prefix(p), .. }) => Some(p.clone()), _ => None }).collect();
    assert!(prefixes.contains(&"membrane::LlmRequest:".to_string()) && prefixes.contains(&"membrane::LlmPart:".to_string()), "{prefixes:?}");
}
