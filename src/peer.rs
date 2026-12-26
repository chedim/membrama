//! The GraphLink side: membrama as a peer of the seat over the control rings the seat made, protocol v2 only (docs/design.md, "The turn, over GraphLink").
//! The seat makes the rings `/gl-<name>-ctl` and sends its hello first; the peer attaches, answers, shows what it owns as coalesced `val` events and reads
//! what the seat exports from the library's replica. It is the shared peer of `graphlink-shm` with what the turn handler and the loop need on top.
//! Sans-I/O like the library: `poll` is called by whoever owns the thread; nothing here blocks or starts a thread.
use graphlink_core::frame::{Op, QueryBy, Target, ValBody};
use graphlink_core::link::Event;
pub use graphlink_shm::peer::Seen;
use graphlink_shm::v2::V2Params;
use serde_json::Value as J;
use std::collections::HashMap;

pub struct Peer {
    inner: graphlink_shm::peer::Peer,
    ns: String,
    /// what the seat has said of a node: that it exists or that it is gone
    existence: HashMap<String, bool>,
    /// events taken while the model generates, given back by the next `take_deferred`
    deferred: Vec<Event>,
    fault: Option<String>,
    asked: u64,
}

impl Peer {
    /// The namespace this peer's nodes live in: `<ns>::Reply:<id>`, `<ns>::Chunk:<id>:<k>`.
    pub fn ns(&self) -> &str { &self.ns }

    /// The token the seat made for this peer; it goes in the hello (the seat refuses a hello without one).
    pub fn with_token(mut self, token: String) -> Peer { self.inner = self.inner.with_token(token); self }

    /// `name` is the peer's name in the seat's `peers` fact (the rings are `/gl-<name>-ctl`); `ns` is the namespace it owns; `v2` is the owner's four numbers.
    pub fn attach(name: &str, ns: &str, v2: V2Params) -> Result<Peer, String> {
        let build = format!("membrama {}", env!("CARGO_PKG_VERSION"));
        Ok(Peer { inner: graphlink_shm::peer::Peer::attach(name, ns, &build, v2)?, ns: ns.into(), existence: HashMap::new(), deferred: Vec::new(), fault: None, asked: 0 })
    }

    /// Takes the frames that arrived, answers what the link answers, and returns the events (ops from the seat among them). A frame gap, a refused frame, a `bye` or a failed hello stops the peer.
    pub fn poll(&mut self) -> Result<Vec<Event>, String> {
        let mut events = std::mem::take(&mut self.deferred);
        events.extend(self.poll_now()?);
        Ok(events)
    }

    pub fn take_deferred(&mut self) -> Vec<Event> { std::mem::take(&mut self.deferred) }

    /// What changed so far goes out now (a reply streams) and the seat's `abort` is read; the events that arrive are kept for the next `poll`.
    pub fn pump_during_generation(&mut self) -> Result<(), String> {
        let events = self.poll_now()?;
        self.deferred.extend(events);
        Ok(())
    }

    /// Sends what this turn changed (so a change made during the turn does not wait for the next poll).
    pub fn drive(&mut self) -> Result<(), String> { self.inner.drive() }

    fn poll_now(&mut self) -> Result<Vec<Event>, String> {
        if let Some(e) = &self.fault { return Err(e.clone()); }
        let events = self.inner.poll()?;
        for event in &events {
            let reason = match event {
                Event::Gap { expected } => Some(format!("control frame gap: expected {expected}")),
                Event::Closed { why } | Event::Failed { why } => Some(format!("link closed: {why}")),
                Event::Refused { why } => Some(format!("frame refused: {why}")),
                Event::Op(op) => { self.note(op); None }
                _ => None,
            };
            if let Some(reason) = reason { self.fault = Some(reason.clone()); return Err(reason); }
        }
        Ok(events)
    }

    /// What a value of the seat says to what the peer knows exists.
    fn note(&mut self, op: &Op) {
        match op {
            Op::Val { id, body: ValBody::Gone, .. } => { self.existence.insert(id.clone(), false); }
            Op::Val { id, body: ValBody::Props(_), .. } => { self.existence.insert(id.clone(), true); }
            Op::Chunk { id, .. } if self.inner.scan(id).map_or(false, |v| v.iter().any(|(e, _, _)| e == id)) => { self.existence.insert(id.clone(), true); }
            _ => {}
        }
    }

    pub fn is_open(&self) -> bool { self.inner.is_open() }

    /// Whether the seat's end of the control rings has been dropped (the seat stopped): the peer should end.
    pub fn is_closed(&self) -> bool { self.inner.is_closed() }

    /// Sets one prop of a node this peer owns; the seat is pushed it at the next turn (an unchanged value is not a change).
    pub fn publish(&mut self, eid: &str, prop: &str, value: &J) -> Result<(), String> { self.inner.publish(eid, prop, value) }

    /// A node this peer owns goes away (the seat retired the request it answered): the seat is told it is gone.
    pub fn retire(&mut self, eid: &str) -> Result<(), String> { self.inner.retire(eid) }

    /// Retires every node this peer owns whose id starts with `prefix` (the chunk nodes of one reply).
    pub fn retire_prefix(&mut self, prefix: &str) -> Result<(), String> { self.inner.retire_prefix(prefix) }

    /// Asks the seat to publish a node (or a prefix) of its own.
    pub fn subscribe(&mut self, target: Target, props: Option<Vec<String>>) -> Result<(), String> {
        self.inner.send(vec![Op::Sub { target, props, limit: None }])
    }

    /// Tells the seat to stop publishing a node it was asked to.
    pub fn unsubscribe(&mut self, target: Target) -> Result<(), String> {
        self.inner.send(vec![Op::Unsub { target: target.clone() }])?;
        self.existence.retain(|id, _| match &target { Target::Id(i) => id != i, Target::Prefix(p) => !id.starts_with(p) });
        Ok(())
    }

    /// The latest value of a prop the seat exports, or `None` when it is not there (or is gone or refused).
    pub fn read(&self, eid: &str, prop: &str) -> Result<Option<J>, String> { self.inner.read(eid, prop) }

    /// What the seat's replica says, with a refusal told apart from absence: waiting for a refused value would be waiting for ever.
    pub fn seen(&self, eid: &str, prop: &str) -> Result<Seen, String> { self.inner.seen(eid, prop) }

    /// What the seat exports whose node id starts with `prefix`: `(node id, prop, value)`.
    pub fn scan(&self, prefix: &str) -> Result<Vec<(String, String, J)>, String> { self.inner.scan(prefix) }

    pub fn scan_ids(&self, prefix: &str) -> Result<Vec<String>, String> {
        let mut ids: Vec<String> = self.inner.scan(prefix)?.into_iter().map(|(id, _, _)| id).collect();
        ids.dedup();
        Ok(ids)
    }

    /// The next id for an op that gets an answer (`wid`, `rid`, `qid`).
    fn next_id(&mut self, kind: &str) -> String { self.asked += 1; format!("{kind}{}", self.asked) }

    /// Writes a node the seat owns (`wr`); the id of the write, whose answer comes back as an `Op::Res` event.
    pub fn write(&mut self, id: &str, prop: &str, value: &J) -> Result<String, String> {
        let wid = self.next_id("w");
        self.inner.send(vec![Op::Wr { wid: wid.clone(), id: id.into(), prop: prop.into(), value: value.clone() }])?;
        Ok(wid)
    }

    /// Asks the seat for the props of a node (`read`); the id of the ask, whose answer comes back as an `Op::Val` event with that `rid`.
    pub fn read_req(&mut self, id: &str, props: &[String]) -> Result<String, String> {
        let rid = self.next_id("r");
        self.inner.send(vec![Op::Read { id: id.into(), props: props.to_vec(), rid: rid.clone() }])?;
        Ok(rid)
    }

    /// Asks the seat for a page of nodes (`q`); the id of the query, whose answer comes back as an `Op::Page` event.
    pub fn query(&mut self, by: QueryBy, after: Option<String>, limit: Option<u64>) -> Result<String, String> {
        let qid = self.next_id("q");
        self.inner.send(vec![Op::Query { qid: qid.clone(), by, after, limit }])?;
        Ok(qid)
    }

    /// Whether the seat says a node it exports exists: `None` while it has said nothing about it.
    pub fn exists(&self, eid: &str) -> Result<Option<bool>, String> { Ok(self.existence.get(eid).copied()) }
}
