//! Shared by the tests that play the seat: the seat of graphlink's own test kit (`graphlink_shm::testing`, protocol v2: the control rings, the seat's exports and a replica of what the peer shows),
//! behind a handle that the tests can hold twice (a model that reads what the peer shows while the peer generates).
#![allow(dead_code)]
use graphlink_core::frame::{Op, ValBody};
use graphlink_core::link::Event;
use graphlink_core::transport::Transport;
use graphlink_shm::testing::{FakeSeat as Kit, PARAMS};
use graphlink_shm::v2::V2Params;
use membrama::peer::Peer;
use serde_json::Value as J;
use std::cell::RefCell;
use std::rc::Rc;

struct Inner { kit: Kit, queue: Vec<Event> }
impl Inner {
    fn step(&mut self) { let e = self.kit.step(); self.queue.extend(e); }
}

#[derive(Clone)]
pub struct FakeSeat { pub name: String, inner: Rc<RefCell<Inner>> }

impl FakeSeat {
    pub fn start(tag: &str) -> FakeSeat { FakeSeat::start_with(tag, PARAMS) }
    pub fn start_with(tag: &str, p: V2Params) -> FakeSeat {
        let kit = Kit::start_with("mt", tag, p);
        FakeSeat { name: kit.name.clone(), inner: Rc::new(RefCell::new(Inner { kit, queue: Vec::new() })) }
    }
    pub fn peer(&self) -> Peer { self.peer_with(PARAMS) }
    pub fn peer_with(&self, p: V2Params) -> Peer { Peer::attach(&self.name, "membrama", p).expect("peer attaches") }
    /// the events the seat's link produced from what the peer sent, polling both sides a few rounds
    pub fn run(&mut self, peer: &mut Peer) -> Vec<Event> {
        let mut seen = Vec::new();
        for _ in 0..20 {
            peer.poll().unwrap();
            self.step();
            seen.extend(self.take_events());
        }
        seen
    }
    /// the seat's turn: take what the peer sent, send what changed
    pub fn step(&self) { self.inner.borrow_mut().step(); }
    /// the events of the seat's turns since the last call
    pub fn take_events(&self) -> Vec<Event> { std::mem::take(&mut self.inner.borrow_mut().queue) }
    /// The seat publishes one prop of a node of its own (and sends it at once).
    pub fn put(&mut self, eid: &str, prop: &str, value: J) { let mut i = self.inner.borrow_mut(); i.kit.put(eid, prop, value); i.step(); }
    /// The seat's owner side refuses an entity (a value it could not export), as it tells the peer.
    pub fn refuse(&mut self, eid: &str, _prop: &str, why: &str) { self.send(vec![Op::Val { id: eid.into(), r: 1e9, t: None, rid: None, body: ValBody::Refused(why.into()) }]); }
    /// The seat removes a node (retires it): the peer is told it is gone.
    pub fn retire(&mut self, eid: &str) { let mut i = self.inner.borrow_mut(); i.kit.retire(eid); i.step(); }
    /// Ops the seat sends to the peer (answers to writes, for the loop's tests).
    pub fn send(&mut self, ops: Vec<Op>) {
        let mut i = self.inner.borrow_mut();
        let f = i.kit.link.send(ops).expect("the link is open");
        i.kit.ctl.send(&f).unwrap();
    }
    /// A frame of the seat's, as it is (a gap, a bye).
    pub fn send_frame(&mut self, f: &graphlink_core::frame::Frame) { self.inner.borrow_mut().kit.ctl.send(f).unwrap(); }
    pub fn bye(&mut self, why: &str) -> graphlink_core::frame::Frame { self.inner.borrow_mut().kit.link.bye(why) }
    /// What the peer shows now (the seat's turn is taken first).
    pub fn reader(&self) -> Reader { Reader(self.clone()) }
}

pub struct Reader(FakeSeat);
impl Reader {
    pub fn get(&self, eid: &str, prop: &str) -> Option<J> { self.0.step(); self.0.inner.borrow().kit.read(eid, prop) }
}

/// The value of a prop the peer shows (a gone or refused node is `None`).
pub fn cell(r: &Reader, eid: &str, prop: &str) -> Option<J> { r.get(eid, prop) }

/// The path of the model the model tests use: MEMBRAMA_TEST_MODEL names a Qwen3 chat gguf. Without it a test says so and passes, so CI never needs a model.
/// A process may start the backend once and the crate says contexts must not be built in parallel, and a model held in a static outlives the Metal
/// device's cleanup (the process aborts at exit), so a test file with model tests has ONE test that owns the model and runs its scenarios in turn.
pub fn model_path() -> Option<String> {
    let path = std::env::var("MEMBRAMA_TEST_MODEL").ok();
    if path.is_none() { eprintln!("SKIPPED: MEMBRAMA_TEST_MODEL is not set, so this was NOT tested against a model"); }
    path
}
