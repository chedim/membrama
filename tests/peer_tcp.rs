//! membrama as a peer over TCP (`--listen`, docs/design.md "Over TCP"). The test plays the seat's bridge: it dials the peer, speaks the link, answers the peer's `sub`.
use graphlink_core::frame::{Op, Target, ValBody, VERSION};
use graphlink_core::link::{Event, Link, Me};
use graphlink_core::transport::Transport;
use graphlink_net::owner::Listen;
use graphlink_net::Tcp;
use membrama::peer::Peer;
use membrama::turn::{Generator, Handler, Job, Usage};
use serde_json::{json, Value as J};
use std::time::{Duration, Instant};

struct Seat { tcp: Tcp, link: Link, ops: Vec<Op> }

fn listen() -> (Peer, String) {
    let l = Listen { addr: "127.0.0.1:0".into(), ..Listen::default() };
    let peer = Peer::listen("membrama", &l, 4096).unwrap();
    let addr = peer.local_addr().unwrap().to_string();
    (peer, addr)
}

fn dial(peer: &mut Peer, addr: &str) -> Seat {
    let mut tcp = Tcp::connect(addr).unwrap();
    let mut link = Link::new(Me { ns: "membrane".into(), build: "test".into(), epoch: 1.0, support: vec![VERSION], initiator: true });
    tcp.send(&link.open()).unwrap();
    let mut s = Seat { tcp, link, ops: vec![] };
    let end = Instant::now() + Duration::from_secs(5);
    while !(s.link.is_open() && peer.is_open()) { turn(peer, &mut s); assert!(Instant::now() < end, "the link did not open"); }
    s
}

/// one turn of the peer and of the seat
fn turn(peer: &mut Peer, s: &mut Seat) -> Vec<Event> {
    let seen = peer.before();
    let events = peer.poll().unwrap();
    peer.after(seen).unwrap();
    take(s);
    std::thread::sleep(Duration::from_millis(3));
    events
}

fn take(s: &mut Seat) {
    while let Some(f) = s.tcp.recv().unwrap() {
        let (evs, reply) = s.link.receive(f);
        if let Some(x) = reply { s.tcp.send(&x).unwrap(); }
        for e in evs { if let Event::Op(op) = e { s.ops.push(op); } }
    }
}

fn say(s: &mut Seat, ops: Vec<Op>) { let f = s.link.send(ops).unwrap(); s.tcp.send(&f).unwrap(); }
fn val(id: &str, r: f64, props: J) -> Op { Op::Val { id: id.into(), r, rid: None, body: ValBody::Props(props) } }
fn vals(ops: &[Op], id: &str) -> Vec<J> { ops.iter().filter_map(|o| match o { Op::Val { id: i, body: ValBody::Props(p), .. } if i == id => Some(p.clone()), _ => None }).collect() }

#[test]
fn the_peer_reads_what_the_seat_sends_and_asks_for_what_it_wants() {
    let (mut peer, addr) = listen();
    let mut s = dial(&mut peer, &addr);
    assert_eq!(peer.version(), 1);
    assert!(!peer.speaks_v2());
    peer.subscribe(Target::Prefix("membrane::LlmRequest:".into()), None).unwrap();
    let end = Instant::now() + Duration::from_secs(5);
    while !s.ops.iter().any(|o| matches!(o, Op::Sub { target: Target::Prefix(p), .. } if p == "membrane::LlmRequest:")) { turn(&mut peer, &mut s); assert!(Instant::now() < end, "the sub did not reach the seat"); }
    say(&mut s, vec![val("membrane::LlmRequest:1", 1.0, json!({"server": "membrama", "abort": false}))]);
    let end = Instant::now() + Duration::from_secs(5);
    while peer.read("membrane::LlmRequest:1", "server").unwrap().is_none() { turn(&mut peer, &mut s); assert!(Instant::now() < end, "the value did not arrive"); }
    assert_eq!(peer.read("membrane::LlmRequest:1", "server").unwrap(), Some(json!("membrama")));
    assert_eq!(peer.exists("membrane::LlmRequest:1").unwrap(), Some(true));
    assert_eq!(peer.scan_ids("membrane::LlmRequest:").unwrap(), vec!["membrane::LlmRequest:1".to_string()]);
    say(&mut s, vec![Op::Val { id: "membrane::LlmRequest:1".into(), r: 2.0, rid: None, body: ValBody::Gone }]);
    let end = Instant::now() + Duration::from_secs(5);
    while peer.exists("membrane::LlmRequest:1").unwrap() != Some(false) { turn(&mut peer, &mut s); assert!(Instant::now() < end, "the removal did not arrive"); }
}

#[test]
fn what_the_peer_shows_goes_to_a_seat_that_asked_for_it_when_after_is_called() {
    let (mut peer, addr) = listen();
    let mut s = dial(&mut peer, &addr);
    say(&mut s, vec![Op::Sub { target: Target::Prefix("membrama::".into()), props: None, limit: None }]);
    peer.publish("membrama::Reply:1", "state", &json!("running")).unwrap();
    let end = Instant::now() + Duration::from_secs(5);
    while vals(&s.ops, "membrama::Reply:1").is_empty() { turn(&mut peer, &mut s); assert!(Instant::now() < end, "no val"); }
    peer.publish("membrama::Reply:1", "state", &json!("done")).unwrap();
    peer.after(0).unwrap();
    let before = vals(&s.ops, "membrama::Reply:1").len();
    let end = Instant::now() + Duration::from_secs(5);
    while vals(&s.ops, "membrama::Reply:1").len() == before { turn(&mut peer, &mut s); assert!(Instant::now() < end, "the change did not go"); }
    assert_eq!(vals(&s.ops, "membrama::Reply:1").last().unwrap(), &json!({"state": "done"}));
    assert_eq!(peer.val_cap(), 4096);
}

#[test]
fn a_new_connection_holds_none_of_the_old_state() {
    let (mut peer, addr) = listen();
    let mut a = dial(&mut peer, &addr);
    say(&mut a, vec![val("membrane::LlmRequest:old", 1.0, json!({"server": "membrama"}))]);
    let end = Instant::now() + Duration::from_secs(5);
    while peer.read("membrane::LlmRequest:old", "server").unwrap().is_none() { turn(&mut peer, &mut a); assert!(Instant::now() < end, "no value"); }
    peer.publish("membrama::Reply:old", "state", &json!("done")).unwrap();
    let first = peer.connections();
    let mut b = dial(&mut peer, &addr);
    assert!(peer.connections() > first, "a new connection is counted");
    assert_eq!(peer.read("membrane::LlmRequest:old", "server").unwrap(), None, "the replica is emptied");
    say(&mut b, vec![Op::Sub { target: Target::Prefix("membrama::".into()), props: None, limit: None }]);
    for _ in 0..30 { turn(&mut peer, &mut b); }
    assert!(vals(&b.ops, "membrama::Reply:old").is_empty(), "a seat that restarted is not shown the replies of requests it never made: {:?}", b.ops);
}

#[test]
fn a_write_of_the_seat_is_refused() {
    let (mut peer, addr) = listen();
    let mut s = dial(&mut peer, &addr);
    say(&mut s, vec![Op::Wr { wid: "w1".into(), id: "membrama::Reply:1".into(), prop: "state".into(), value: json!("x") }]);
    let end = Instant::now() + Duration::from_secs(5);
    while !s.ops.iter().any(|o| matches!(o, Op::Res { wid, refused: Some(_) } if wid == "w1")) { turn(&mut peer, &mut s); assert!(Instant::now() < end, "no refusal: {:?}", s.ops); }
}

#[derive(Default)]
struct Gen { pieces: Vec<String> }
impl Generator for Gen {
    fn generate(&mut self, _job: &Job, on_text: &mut dyn FnMut(&str) -> bool) -> Result<Usage, String> {
        for p in &self.pieces { if !on_text(p) { break; } }
        Ok(Usage::default())
    }
}

#[test]
fn the_handler_answers_a_request_over_tcp_and_asks_again_after_a_new_connection() {
    let (mut peer, addr) = listen();
    let mut h = Handler::new();
    let mut g = Gen { pieces: vec!["he".into(), "llo".into()] };
    for round in 0..2 {
        let id = format!("r{round}");
        let mut s = dial(&mut peer, &addr);
        say(&mut s, vec![Op::Sub { target: Target::Prefix("membrama::".into()), props: None, limit: None }]);
        // the handler subscribes on every new connection; the test plays the seat that answers the subs
        let end = Instant::now() + Duration::from_secs(10);
        let mut sent = false;
        loop {
            h.tick(&mut peer, &mut g).unwrap();
            take(&mut s);
            if !sent && s.ops.iter().any(|o| matches!(o, Op::Sub { target: Target::Prefix(p), .. } if p == "membrane::LlmRequest:")) {
                say(&mut s, vec![
                    val(&format!("membrane::LlmPart:{id}:0"), 1.0, json!({"kind": "text", "text": "hi"})),
                    val(&format!("membrane::LlmRequest:{id}"), 1.0, json!({"server": "membrama", "parts": [format!("membrane::LlmPart:{id}:0")], "settings": {"max_new": 10}})),
                ]);
                sent = true;
            }
            if vals(&s.ops, &format!("membrama::Reply:{id}")).iter().any(|p| p["state"] == json!("done")) { break; }
            std::thread::sleep(Duration::from_millis(3));
            assert!(Instant::now() < end, "round {round}: no reply: {:?}", s.ops);
        }
        let text: String = (0..2).filter_map(|n| vals(&s.ops, &format!("membrama::Chunk:{id}:{n}")).last().and_then(|p| p["text"].as_str().map(str::to_string))).collect();
        assert!(text.contains("hello") || text == "hello", "round {round}: {text:?}");
    }
}

#[test]
fn replies_live_in_the_peers_namespace_and_a_request_that_names_another_peer_is_not_answered() {
    let l = Listen { addr: "127.0.0.1:0".into(), ..Listen::default() };
    let mut peer = Peer::listen("legion-4b", &l, 4096).unwrap();
    let addr = peer.local_addr().unwrap().to_string();
    let mut h = Handler::new();
    let mut g = Gen { pieces: vec!["ok".into()] };
    let mut s = dial(&mut peer, &addr);
    say(&mut s, vec![Op::Sub { target: Target::Prefix("legion-4b::".into()), props: None, limit: None }]);
    let end = Instant::now() + Duration::from_secs(10);
    let mut sent = false;
    loop {
        h.tick(&mut peer, &mut g).unwrap();
        take(&mut s);
        if !sent && s.ops.iter().any(|o| matches!(o, Op::Sub { target: Target::Prefix(p), .. } if p == "membrane::LlmRequest:")) {
            say(&mut s, vec![
                val("membrane::LlmPart:other:0", 1.0, json!({"kind": "text", "text": "x"})),
                val("membrane::LlmRequest:other", 1.0, json!({"server": "legion-1b", "parts": ["membrane::LlmPart:other:0"], "settings": {"max_new": 10}})),
                val("membrane::LlmPart:mine:0", 1.0, json!({"kind": "text", "text": "y"})),
                val("membrane::LlmRequest:mine", 1.0, json!({"server": "legion-4b", "parts": ["membrane::LlmPart:mine:0"], "settings": {"max_new": 10}})),
            ]);
            sent = true;
        }
        if vals(&s.ops, "legion-4b::Reply:mine").iter().any(|p| p["state"] == json!("done")) { break; }
        std::thread::sleep(Duration::from_millis(3));
        assert!(Instant::now() < end, "no reply: {:?}", s.ops);
    }
    for _ in 0..20 { h.tick(&mut peer, &mut g).unwrap(); take(&mut s); std::thread::sleep(Duration::from_millis(3)); }
    assert!(vals(&s.ops, "legion-4b::Reply:other").is_empty(), "a request for another server is left to that server: {:?}", s.ops);
    assert!(vals(&s.ops, "membrama::Reply:mine").is_empty(), "nothing is published outside the peer's own namespace");
}
