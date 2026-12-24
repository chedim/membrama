//! The GraphLink side: membrama as a peer of the seat over the shared-memory regions the seat made (docs/design.md, "The turn, over GraphLink").
//! The seat makes the control rings `/gl-<name>-ctl` and its cell table `/gl-<name>-sc` and sends its hello first; the peer attaches both, answers,
//! makes its own cell table `/gl-<name>-pc` (it is the only writer; the seat maps it read-only) and reads the seat's cells it subscribed to.
//! Sans-I/O like the library: `poll` is called by whoever owns the thread; nothing here blocks or starts a thread.
use graphlink_core::frame::{Op, QueryBy, Target, ValBody, V2, VERSION};
use graphlink_core::replica::{ReaderLimits, Replica};
use graphlink_core::link::{Event, Link, Me};
use graphlink_core::transport::Transport;
use graphlink_net::owner::{Listen, Owner, TcpOwner};
use graphlink_shm::cells::{CellState, Cells, CellsReader, Reclaim};
use graphlink_shm::v2::{Side, V2Params};
use graphlink_shm::Shm;
use serde_json::Value as J;
use std::collections::{HashMap, HashSet};

/// What a cell of the seat's table says: its value, that it is not there (yet, or gone), or that the seat's table could not store the value and why (a `Refused` cell).
#[derive(Clone, Debug, PartialEq)]
pub enum Seen { Live(J), Absent, Refused(String) }

/// The owner's numbers for the regions (the `peers` fact declares the same ones to the seat).
#[derive(Clone, Debug, PartialEq)]
pub struct Numbers { pub slots: u64, pub key_cap: u32, pub val_cap: u32, pub epoch: u64, pub spins: u64, pub depth: usize }

pub struct Peer {
    /// the control rings; None over TCP (`Peer::listen`), where `tcp` is the link
    ctl: Option<Shm>,
    /// the TCP side (docs/design.md "Over TCP"): one link per connection, held by the owner; `link` above is unused then
    tcp: Option<TcpOwner>,
    /// the connections `tcp` had when the state was last emptied
    conn_seen: u64,
    link: Link,
    own: Option<Cells>,
    seat: Option<CellsReader>,
    name: String,
    ns: String,
    numbers: Numbers,
    params: Option<V2Params>,
    side: Option<Side>,
    replica: Option<Replica>,
    existence: HashMap<String, bool>,
    deferred: Vec<Event>,
    fault: Option<String>,
    revs: HashMap<String, f64>,
    /// the nodes this peer has made a cell for (the node's own cell, which tells the seat's driver the node exists)
    nodes: HashSet<String>,
    reclaim: Reclaim,
    hello_sent: bool,
    spins: u64,
    depth: usize,
    val_cap: u32,
    asked: u64,
}

const SHM: &str = "a shared-memory peer has its control rings";

/// A cell's key: the node id, U+0001, the prop (`docs/graph-link.md`).
fn cell_key(eid: &str, prop: &str) -> String { format!("{eid}\u{1}{prop}") }

impl Peer {
    /// The token the seat made for this peer; it goes in the hello (the seat refuses a hello without one).
    /// The namespace this peer's nodes live in: `<ns>::Reply:<id>`, `<ns>::Chunk:<id>:<k>`.
    pub fn ns(&self) -> &str { &self.ns }
    pub fn with_token(mut self, token: String) -> Peer { self.link = self.link.with_token(token); self }

    /// `name` is the peer's name in the seat's `peers` fact (the regions are `/gl-<name>-ctl`, `-sc`, `-pc`); `ns` is the namespace it owns.
    pub fn attach(name: &str, ns: &str, n: &Numbers) -> Result<Peer, String> { Self::attach_with(name, ns, n, None) }

    pub fn attach_with(name: &str, ns: &str, n: &Numbers, v2: Option<V2Params>) -> Result<Peer, String> {
        let ctl = Some(Shm::attach(format!("/gl-{name}-ctl"))?);
        let (own, seat) = if v2.is_none() {
            let _ = graphlink_shm::remove_region(&format!("/gl-{name}-pc"));
            (Some(Cells::create(format!("/gl-{name}-pc"), n.slots, n.key_cap, n.val_cap, n.epoch)?), Some(CellsReader::attach(format!("/gl-{name}-sc"))?))
        } else { (None, None) };
        let mut link = Link::new(Me { ns: ns.into(), build: format!("membrama {}", env!("CARGO_PKG_VERSION")), epoch: n.epoch as f64, support: vec![VERSION], initiator: false });
        if v2.is_some() { link.offer(vec![VERSION, V2]); }
        Ok(Peer { ctl, tcp: None, conn_seen: 0, link, own, seat, name: name.into(), ns: ns.into(), numbers: n.clone(), params: v2, side: None, replica: None, existence: HashMap::new(), deferred: Vec::new(), fault: None, revs: HashMap::new(), nodes: HashSet::new(), reclaim: Reclaim::new(), hello_sent: false, spins: n.spins, depth: n.depth, val_cap: n.val_cap, asked: 0 })
    }

    fn fallback(&mut self) -> Result<(), String> {
        if self.own.is_none() {
            let name = format!("/gl-{}-pc", self.name);
            let _ = graphlink_shm::remove_region(&name);
            self.own = Some(Cells::create(name, self.numbers.slots, self.numbers.key_cap, self.numbers.val_cap, self.numbers.epoch)?);
        }
        if self.seat.is_none() {
            match CellsReader::attach(format!("/gl-{}-sc", self.name)) {
                Ok(seat) => self.seat = Some(seat),
                Err(e) if e.ends_with(&std::io::Error::from_raw_os_error(2).to_string()) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Takes the frames that arrived, answers what the link answers, and returns the events (ops from the seat among them).
    pub fn poll(&mut self) -> Result<Vec<Event>, String> {
        let mut events = std::mem::take(&mut self.deferred);
        events.extend(self.poll_now()?);
        Ok(events)
    }

    pub fn take_deferred(&mut self) -> Vec<Event> { std::mem::take(&mut self.deferred) }

    pub fn pump_during_generation(&mut self) -> Result<(), String> {
        if self.tcp.is_some() {
            // what was written so far goes out now (a reply streams), and the seat's `abort` is read
            let events = self.poll_tcp()?;
            self.deferred.extend(events);
            return self.tcp.as_mut().expect("a TCP peer has its owner").after(0);
        }
        if self.side.is_some() {
            let events = self.poll_now()?;
            self.deferred.extend(events);
        }
        Ok(())
    }

    fn poll_now(&mut self) -> Result<Vec<Event>, String> {
        if self.tcp.is_some() { return self.poll_tcp(); }
        if let Some(e) = &self.fault { return Err(e.clone()); }
        let mut events = Vec::new();
        let mut took = false;
        while let Some(frame) = self.ctl.as_mut().expect(SHM).recv().map_err(|e| format!("the control rings: {e:?}"))? {
            took |= !frame.ops.is_empty();
            let (evs, reply) = self.link.receive(frame);
            if let Some(r) = reply { self.ctl.as_mut().expect(SHM).send(&r).map_err(|e| format!("the control rings: {e:?}"))?; }
            if !self.hello_sent && evs.iter().any(|e| matches!(e, Event::Opened { .. })) {
                let hello = self.link.open();
                self.ctl.as_mut().expect(SHM).send(&hello).map_err(|e| format!("the control rings: {e:?}"))?;
                self.hello_sent = true;
                if self.link.version() == V2 {
                    let p = self.params.ok_or("version 2 was not offered")?;
                    self.side = Some(Side::new(p, self.ctl.as_mut().expect(SHM).frame_limit(), V2, 0.0));
                    self.replica = Some(Replica::new(ReaderLimits { reassembly_bytes: p.reassembly_bytes }));
                }
            }
            if self.params.is_some() {
                for event in &evs {
                    let reason = match event {
                        Event::Gap { expected } if self.side.is_some() => Some(format!("control frame gap: expected {expected}")),
                        Event::Closed { why } | Event::Failed { why } => Some(format!("link closed: {why}")),
                        Event::Refused { why } if self.side.is_some() => Some(format!("frame refused: {why}")),
                        _ => None,
                    };
                    if let Some(reason) = reason { self.fault = Some(reason.clone()); return Err(reason); }
                }
            }
            for e in &evs {
                if let Event::Op(op) = e {
                    if let Some(side) = &mut self.side { side.on_op(op); }
                    self.note(op);
                }
            }
            events.extend(evs);
        }
        if self.params.is_some() && self.link.is_open() && self.link.version() == VERSION { self.fallback()?; }
        if let Some(side) = &mut self.side { side.drive_now(self.ctl.as_mut().expect(SHM), &mut self.link, took)?; }
        Ok(events)
    }

    /// What a value of the seat says to the replica and to what the peer knows exists.
    fn note(&mut self, op: &Op) {
        let Some(replica) = &mut self.replica else { return };
        replica.apply(op);
        match op {
            Op::Val { id, body: ValBody::Gone, .. } => { self.existence.insert(id.clone(), false); }
            Op::Val { id, body: ValBody::Props(_), .. } => { self.existence.insert(id.clone(), true); }
            Op::Chunk { id, .. } if replica.get(id).is_some_and(|e| e.refused.is_none() && !e.props.is_empty()) => { self.existence.insert(id.clone(), true); }
            _ => {}
        }
    }

    /// Serves the namespace `ns` over TCP as `listen` says (docs/design.md, "Over TCP"): the seat reaches it through `graphlink-bridge connect`. There are no cells: what the seat
    /// writes is read from a replica fed by its `val`s, as in version 2, and `val_cap` is the most bytes one chunk of a reply takes.
    pub fn listen(ns: &str, listen: &Listen, val_cap: u32) -> Result<Peer, String> {
        let owner = listen.open(ns)?;
        let link = Link::new(Me { ns: ns.into(), build: format!("membrama {}", env!("CARGO_PKG_VERSION")), epoch: 0.0, support: vec![VERSION], initiator: false });
        // no limit on a value received whole: over TCP version 1 sends no pieces
        let replica = Some(Replica::new(ReaderLimits { reassembly_bytes: usize::MAX }));
        Ok(Peer { ctl: None, tcp: Some(owner), conn_seen: 0, link, own: None, seat: None, name: ns.into(), ns: ns.into(), numbers: Numbers { slots: 0, key_cap: 0, val_cap, epoch: 0, spins: 0, depth: 0 }, params: None, side: None, replica,
            existence: HashMap::new(), deferred: Vec::new(), fault: None, revs: HashMap::new(), nodes: HashSet::new(), reclaim: Reclaim::new(), hello_sent: false, spins: 0, depth: 0, val_cap, asked: 0 })
    }

    /// The address the TCP side listens on (the port when `--listen` said port 0).
    pub fn local_addr(&self) -> Option<std::net::SocketAddr> { self.tcp.as_ref().and_then(|t| t.local_addr().ok()) }

    /// How many connections the TCP side has accepted (0 over shared memory): a new one is a seat that holds none of this peer's subscriptions, so the handler asks again.
    pub fn connections(&self) -> u64 { self.tcp.as_ref().map_or(0, TcpOwner::connections) }

    fn poll_tcp(&mut self) -> Result<Vec<Event>, String> {
        let tcp = self.tcp.as_mut().expect("a TCP peer has its owner");
        let evs = tcp.poll()?;
        if tcp.connections() != self.conn_seen {
            // a new seat knows nothing of the old one: its values are dropped and what this peer showed is retired
            self.conn_seen = tcp.connections();
            for id in tcp.nodes() { tcp.retire(&id)?; }
            self.replica = Some(Replica::new(ReaderLimits { reassembly_bytes: usize::MAX }));
            self.existence.clear();
        }
        let mut events = Vec::new();
        for e in evs {
            match &e {
                Event::Op(Op::Wr { wid, .. }) => { self.tcp.as_mut().expect("a TCP peer has its owner").reply(wid, Some("membrama takes no writes".into()))?; continue; }
                Event::Op(op) => self.note(op),
                _ => {}
            }
            events.push(e);
        }
        Ok(events)
    }

    pub fn version(&self) -> u32 { if self.tcp.is_some() { VERSION } else { self.link.version() } }
    pub fn speaks_v2(&self) -> bool { self.side.is_some() }
    pub fn is_open(&self) -> bool { if let Some(t) = &self.tcp { return t.is_open(); } self.link.is_open() && (self.side.is_some() || self.seat.is_some()) }

    /// Whether the seat's end of the control rings has been dropped (the seat stopped): the peer should end.
    pub fn is_closed(&self) -> bool { self.ctl.as_ref().map_or(false, Shm::is_closed) }

    /// Writes one cell of this peer's table (the next revision of it); the seat reads it as a replica of a node this namespace owns. The first cell of a node also makes the node's own
    /// cell (the node's id and an empty prop), which is what the seat's driver reads first.
    pub fn publish(&mut self, eid: &str, prop: &str, value: &J) -> Result<(), String> {
        if let Some(t) = &mut self.tcp { return t.publish(eid, prop, value); }
        if let Some(side) = &mut self.side { side.publish(eid, prop, value); return Ok(()); }
        if self.own.is_none() { return Err("the link has not selected a transport yet".into()); }
        if self.nodes.insert(eid.to_string()) {
            if let Err(e) = self.put_cell(&cell_key(eid, ""), &J::Bool(true)) { self.nodes.remove(eid); return Err(e); }
        }
        self.put_cell(&cell_key(eid, prop), value)
    }

    fn put_cell(&mut self, key: &str, value: &J) -> Result<(), String> {
        let rev = self.revs.get(key).copied().unwrap_or(0.0) + 1.0;
        self.own.as_mut().ok_or("the peer's cell table is not ready")?.put(key, rev, value)?;
        self.revs.insert(key.to_string(), rev);
        Ok(())
    }

    /// A node this peer owns goes away (the seat retired the request it answered): the node's own cell and every cell of it become Gone, and their slots can be reused once the seat has acknowledged.
    pub fn retire(&mut self, eid: &str) -> Result<(), String> {
        if let Some(t) = &mut self.tcp { return t.retire(eid); }
        if let Some(side) = &mut self.side { side.retire(eid); return Ok(()); }
        if !self.nodes.remove(eid) { return Ok(()); }
        let prefix = cell_key(eid, "");
        let mut keys: Vec<String> = self.revs.keys().filter(|k| k.starts_with(&prefix)).cloned().collect();
        keys.sort();
        for k in keys {
            let rev = self.revs[&k] + 1.0;
            self.own.as_mut().ok_or("the peer's cell table is not ready")?.mark(&k, rev, CellState::Gone, "")?;
            self.revs.insert(k, rev);
        }
        Ok(())
    }

    /// Retires every node this peer owns whose id starts with `prefix` (the chunk nodes of one reply).
    pub fn retire_prefix(&mut self, prefix: &str) -> Result<(), String> {
        let mut ids: Vec<String> = if let Some(t) = &self.tcp { t.nodes().into_iter().filter(|e| e.starts_with(prefix)).collect() } else { match &self.side { Some(side) => side.nodes().into_iter().filter(|e| e.starts_with(prefix)).collect(), None => self.nodes.iter().filter(|e| e.starts_with(prefix)).cloned().collect() } };
        ids.sort();
        for e in ids { self.retire(&e)?; }
        Ok(())
    }

    /// Before reading the seat's table in a turn: the count of the seat's removals, to acknowledge after the pass.
    pub fn before(&self) -> u64 { self.seat.as_ref().map(Reclaim::before).unwrap_or(0) }

    /// After the pass: say that the seat's removals up to `seen` have been seen, and reuse the slots of this table the seat has acknowledged. An acknowledgement that cannot be written
    /// (this table has no slot left for it) is an error and is tried again next turn.
    pub fn after(&mut self, seen: u64) -> Result<(), String> {
        if let Some(t) = &mut self.tcp { return t.after(seen); }
        if let Some(side) = &mut self.side { return side.drive_now(self.ctl.as_mut().expect(SHM), &mut self.link, false); }
        match (&self.seat, &mut self.own) { (Some(seat), Some(own)) => self.reclaim.after(seen, seat, own, self.spins, self.depth), _ => Ok(()) }
    }

    /// Asks the seat to publish a node (or a prefix) of its own to `/gl-<name>-sc`.
    pub fn subscribe(&mut self, target: Target, props: Option<Vec<String>>) -> Result<(), String> {
        self.send_ops(vec![Op::Sub { target, props, limit: None }])
    }

    /// Tells the seat to stop publishing a node it was asked to.
    pub fn unsubscribe(&mut self, target: Target) -> Result<(), String> {
        self.send_ops(vec![Op::Unsub { target: target.clone() }])?;
        if let Some(replica) = &mut self.replica {
            replica.unsub(&target);
            self.existence.retain(|id, _| match &target { Target::Id(i) => id != i, Target::Prefix(p) => !id.starts_with(p) });
        }
        Ok(())
    }

    /// The latest value of a cell the seat published, or `None` when it is not there (or is gone or refused).
    pub fn read(&self, eid: &str, prop: &str) -> Result<Option<J>, String> {
        if let Some(replica) = &self.replica {
            return Ok(replica.get(eid).filter(|e| e.refused.is_none()).and_then(|e| e.props.get(prop).cloned()));
        }
        Ok(self.seat()?.get(&cell_key(eid, prop), self.spins, self.depth)?.filter(|c| c.state == CellState::Live).map(|c| c.value))
    }

    /// What the seat's cell says, with a refusal told apart from absence: a value that did not fit the seat's table is a `Refused` cell, and waiting for it would be waiting for ever.
    pub fn seen(&self, eid: &str, prop: &str) -> Result<Seen, String> {
        if let Some(replica) = &self.replica {
            return Ok(match replica.get(eid) {
                Some(e) if e.refused.is_some() => Seen::Refused(e.refused.clone().unwrap()),
                Some(e) => e.props.get(prop).cloned().map(Seen::Live).unwrap_or(Seen::Absent),
                None => Seen::Absent,
            });
        }
        Ok(match self.seat()?.get(&cell_key(eid, prop), self.spins, self.depth)? {
            Some(c) if c.state == CellState::Live => Seen::Live(c.value),
            Some(c) if c.state == CellState::Refused => Seen::Refused(c.value.as_str().unwrap_or("refused").to_string()),
            _ => Seen::Absent,
        })
    }

    /// The most bytes a cell's value can take (the CBOR item as a whole, its header included).
    fn seat(&self) -> Result<&CellsReader, String> { self.seat.as_ref().ok_or_else(|| "the seat's cell table is not ready".into()) }

    pub fn val_cap(&self) -> u32 { self.val_cap }

    /// The live cells of the seat's table whose node id starts with `prefix`: `(node id, prop, value)`.
    pub fn scan(&self, prefix: &str) -> Result<Vec<(String, String, J)>, String> {
        let mut out = Vec::new();
        if let Some(replica) = &self.replica {
            for eid in replica.ids_under(prefix) {
                if let Some(e) = replica.get(eid).filter(|e| e.refused.is_none()) {
                    for (prop, value) in &e.props { out.push((eid.to_string(), prop.clone(), value.clone())); }
                }
            }
            return Ok(out);
        }
        for (key, cell) in self.seat()?.scan(prefix, self.spins, self.depth)? {
            if cell.state != CellState::Live { continue; }
            if let Some((eid, prop)) = key.split_once('\u{1}') { out.push((eid.to_string(), prop.to_string(), cell.value)); }
        }
        Ok(out)
    }

    pub fn scan_ids(&self, prefix: &str) -> Result<Vec<String>, String> {
        if let Some(replica) = &self.replica { return Ok(replica.ids_under(prefix).into_iter().map(str::to_string).collect()); }
        Ok(self.scan(prefix)?.into_iter().map(|(id, _, _)| id).collect())
    }

    /// The next id for an op that gets an answer (`wid`, `rid`, `qid`).
    fn next_id(&mut self, kind: &str) -> String { self.asked += 1; format!("{kind}{}", self.asked) }

    fn send_ops(&mut self, ops: Vec<Op>) -> Result<(), String> {
        if let Some(t) = &mut self.tcp { return t.send(ops); }
        let frame = self.link.send(ops)?;
        self.ctl.as_mut().expect(SHM).send(&frame).map_err(|e| format!("the control rings: {e:?}"))
    }

    /// Writes a node the seat owns (`wr`); the id of the write, whose answer comes back as an `Op::Res` event.
    pub fn write(&mut self, id: &str, prop: &str, value: &J) -> Result<String, String> {
        let wid = self.next_id("w");
        self.send_ops(vec![Op::Wr { wid: wid.clone(), id: id.into(), prop: prop.into(), value: value.clone() }])?;
        Ok(wid)
    }

    /// Asks the seat for the props of a node (`read`); the id of the ask, whose answer comes back as an `Op::Val` event with that `rid`.
    pub fn read_req(&mut self, id: &str, props: &[String]) -> Result<String, String> {
        let rid = self.next_id("r");
        self.send_ops(vec![Op::Read { id: id.into(), props: props.to_vec(), rid: rid.clone() }])?;
        Ok(rid)
    }

    /// Asks the seat for a page of nodes (`q`); the id of the query, whose answer comes back as an `Op::Page` event.
    pub fn query(&mut self, by: QueryBy, after: Option<String>, limit: Option<u64>) -> Result<String, String> {
        let qid = self.next_id("q");
        self.send_ops(vec![Op::Query { qid: qid.clone(), by, after, limit }])?;
        Ok(qid)
    }

    /// Whether the seat says a node it published exists: `None` while it has said nothing about it.
    pub fn exists(&self, eid: &str) -> Result<Option<bool>, String> {
        if self.replica.is_some() { return Ok(self.existence.get(eid).copied()); }
        Ok(self.seat()?.get(&cell_key(eid, ""), self.spins, self.depth)?.map(|c| c.state == CellState::Live))
    }
}
