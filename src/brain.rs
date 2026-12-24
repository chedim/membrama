//! The loop (docs/design.md, "The loop"): membrama as an always-on co-processor on its own clock. It reads the seat's boundary log through the seat's LogView
//! (it asks by writing its own `membrama::LogAsk:main`, and reads `rows`: pointers, never values), builds its own step prompt (the doctrine, a node of the seat's
//! that the operator can edit, and the delta rows), calls its model, and acts with four tools over the link: write (`wr`), read (from the cells the seat publishes), alarm and run_cliff.
//! Sans-I/O like the rest of the peer: `tick` is called by whoever owns the thread. A step is a few model calls (a round each, bounded by the owner) and
//! nothing is kept from one step to the next: doctrine + delta is the whole contract.
use crate::peer::{Peer, Seen};
use crate::template::{render, Options};
use crate::toolcall::{detect_format, parse, visible, ToolCall};
use crate::turn::{Generator, Job, Part, PartKind};
use graphlink_core::frame::{Op, Target};
use graphlink_core::link::Event;
use serde_json::{json, Value as J};
use std::collections::HashMap;

/// Where the loop starts reading the log when it connects. The owner chooses (no default): at the head, what happened while membrama was away is not read;
/// at the beginning, the whole history is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Start { Head, Beginning }

/// The owner's numbers. None has a default (docs/design.md, "The loop").
#[derive(Clone, Debug, PartialEq)]
pub struct BrainConfig {
    /// The most log lines in one step's delta (and the most held waiting for a step).
    pub delta_cap: usize,
    /// The most tokens the model writes in one call.
    pub max_new: usize,
    /// The most model calls in one step (a call that asks for tools is followed by one that has their results).
    pub max_rounds: usize,
    /// How often the loop asks the seat for the log, in milliseconds (the seat caches an answer by its arguments, so a new ask is how a new line shows).
    pub ask_every_ms: u64,
    pub start: Start,
    /// Carry the conversation across steps — a constant window — instead of a fresh doctrine + delta each step. Off by default: the step is stateless.
    pub history: bool,
    /// With `history`: the most turns (any role but the system) carried in full; the oldest fold into a summary (the cold tier). 0 means unbounded.
    pub history_window: usize,
    /// With `history`: a file to save the window to and restore it from, so a restart continues where it left off (a path; none = no snapshot).
    pub history_state: Option<String>,
    /// A JSONL file to append c1f pass/fail training pairs to (the local mind's `run_cliff`/`read` calls and their outcomes); none = no dataset.
    pub dataset: Option<String>,
}

/// What the model said: its words and the tools it asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct Reply { pub text: String, pub tool_calls: Vec<ToolCall> }

/// Whatever turns a step's messages (OpenAI shape) and tools into a reply: the real one is `TemplateModel`; a test uses a stub.
pub trait Model {
    fn step(&mut self, messages: &[J], tools: &[J]) -> Result<Reply, String>;
    /// The same call, handing each piece of text to `on_text` as the model writes it (the loop shows the round's text so far); a model that cannot stream hands nothing.
    fn step_live(&mut self, messages: &[J], tools: &[J], _on_text: &mut dyn FnMut(&str)) -> Result<Reply, String> { self.step(messages, tools) }
}

/// The seat's node holding the doctrine (its `text` is the words a step starts with). The operator edits it there; membrama writes the first draft only when the node does not exist.
pub const DOCTRINE_ID: &str = "membrane::Doctrine:membrama";
/// The first draft of the doctrine: domain-neutral, for the operator to reword.
pub const DOCTRINE_DRAFT: &str = include_str!("brain/doctrine.md");
/// The loop's own node in membrama's namespace: `cursor`, `steps`, `said` (the last words of a step) and `error` (what last went wrong, in plain words; null when the last step was clean).
pub const LOOP_ID: &str = "membrama::Loop:main";
/// With `--loop-history`: the seat's `Window:main` the loop keeps up to date with its bounded window (`summary`, `recent`, `at`), for a second mind to read. `membrane/packs/window.c1f` declares the class.
pub const WINDOW_ID: &str = "Window:main";
/// The most banner text a step carries (the reactor's banner can be huge; the memory loop must fit its context). Only the head is kept.
const BANNER_CAP: usize = 400;
/// The most summary text `Window:main` carries (the reactor reads it every turn; the full summary stays in the snapshot). Only the tail is kept.
const PUB_SUMMARY_CAP: usize = 1200;
/// The most carried turns `Window:main.recent` shows (the newest).
const PUB_RECENT: usize = 6;
const ASK_ID: &str = "membrama::LogAsk:main";
/// The seat's banners, read from their cells: the main one is `membrane::Banner:admin:main` (`text`), the others are `membrane::Banner:<name>` (their `text` shows their `words`).
const BANNERS: &str = "membrane::Banner:";
const MAIN_BANNER: &str = "membrane::Banner:admin:main";
/// The result of a write to a node and property this step has already written.
const SKIPPED: &str = "skipped: this node and property were already written in this step";
const ALARM: &str = "membrama::Alarm:";
/// The seat's node a clifflet is run on: `membrane::Cliff:<ns>:<call id>` (the peer writes `code`; the seat's runner writes `result` or `error`).
const CLIFF: &str = "membrane::Cliff:";
/// The names of the two packs written to the seat on connect.
pub const VIEWER_PACK: &str = "membrama_logview";
pub const GUARD_PACK: &str = "membrama_logguard";

fn fill(text: &str, ns: &str) -> String { text.replace("@NS@", ns).replace("@VIEWER@", VIEWER_PACK).replace("@GUARD@", GUARD_PACK) }
/// The log tab's pack for the namespace of this peer.
pub fn viewer_pack(ns: &str) -> String { fill(include_str!("brain/logview.c1f"), ns) }
/// The seat-side guard: removes both packs when `Vm:<ns>.link` is not up.
pub fn guard_pack(ns: &str) -> String { fill(include_str!("brain/logguard.c1f"), ns) }

/// The words a step ends with, as published: a leading `<think>...</think>` block is the model's own reasoning and is left out. Only the published `said` is cut; the conversation is not.
pub fn strip_thinking(text: &str) -> String {
    match text.trim_start().strip_prefix("<think>") {
        // a leading block with no close (a truncated reply) is all reasoning: drop it; a closed one keeps what follows
        Some(rest) => rest.split_once("</think>").map(|(_, a)| a.trim().to_string()).unwrap_or_default(),
        None => text.to_string(),
    }
}

/// The tools of a step, as the model is shown them.
pub fn tool_specs() -> Vec<J> {
    let f = |name: &str, description: &str, parameters: J| json!({"type": "function", "function": {"name": name, "description": description, "parameters": parameters}});
    vec![
        f("write", "Set one property of a node.", json!({"type": "object", "properties": {"id": {"type": "string"}, "prop": {"type": "string"}, "value": {}}, "required": ["id", "prop", "value"]})),
        f("read", "Read some properties of a node.", json!({"type": "object", "properties": {"id": {"type": "string"}, "props": {"type": "array", "items": {"type": "string"}}}, "required": ["id", "props"]})),
        f("alarm", "Wake yourself after a number of seconds, with a note. Time reaches you only this way.", json!({"type": "object", "properties": {"after_seconds": {"type": "number"}, "note": {"type": "string"}}, "required": ["after_seconds", "note"]})),
        f("run_cliff", "Run a clifflet (cliffhanger code) on the seat and get its value back, or the error. Use it to program a behaviour onto the graph.", json!({"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]})),
    ]
}

/// One line of the boundary log: a pointer to what changed, never the value.
#[derive(Clone, Debug)]
struct Row { n: u64, eid: String, prop: String, op: String, writer: String, size: u64, own: bool }

impl Row {
    fn line(&self) -> String {
        format!("{} {}.{} {} by {}, {} bytes{}", self.n, self.eid, self.prop, self.op, self.writer, self.size, if self.own { " (yours)" } else { "" })
    }
}

struct Alarm { id: u64, at_ms: u64, note: String }

/// What an op waiting for the seat's answer is, so the answer can be told in the right words.
enum Inflight { Write { id: String, prop: String }, System(String), Cliff, Quiet }

/// A tool call of the current round: its result, or the id of the op that will bring it.
enum Pend { Done(String), Wait { id: String, what: String }, Cliff { node: String, wid: String, call: ToolCall, prompt: Vec<J> } }

/// `slots`: for each pending call, the place of its entry in the trail.
struct Step { messages: Vec<J>, round: usize, pending: Vec<Pend>, slots: Vec<usize>, failed: bool, wrote: Vec<(String, String)>, turns: Vec<(String, String, Vec<String>)>, call_ids: Vec<String>, issued: Vec<String> }


pub struct Brain {
    cfg: BrainConfig,
    ns: String,
    writer: String,
    tools: Vec<J>,
    now: u64,
    subscribed: bool,
    seeded: bool,
    cursor: Option<u64>,
    asks: u64,
    next_ask: Option<u64>,
    backlog: Vec<Row>,
    alarms: Vec<Alarm>,
    alarm_seq: u64,
    fired: Vec<(u64, String)>,
    inflight: HashMap<String, Inflight>,
    answers: HashMap<String, String>,
    step: Option<Step>,
    steps: u64,
    error: Option<String>,
    published_cursor: Option<u64>,
    /// the wall clock at construction, in milliseconds, in hex: part of every call id so a restart (the step counter starts at 0 again) cannot repeat one
    run: String,
    waiting: Option<String>,
    /// the last step's trail: for each round the model's visible text, for each tool call `{step, round, tool, args, result}`
    trail: Vec<J>,
    published_trail: Option<String>,
    /// the raw chat with the model, as `Loop:main.chat` shows it: every step's prompt, each reply as the model wrote it (thinking included), each call and its result; the oldest text goes first
    chat: String,
    published_chat: Option<String>,
    /// `--loop-history`: the doctrine the carried window is pinned to (empty until the first step); a changed doctrine starts a new window.
    pinned: String,
    /// `--loop-history`: how the turns that scrolled out of `carried` read back — the oldest first, bounded (the cold tier).
    summary: String,
    /// `--loop-history`: the turns carried across steps (OpenAI messages, any role but the system), so the model sees its prior turns (a constant window). Empty in the stateless mode.
    carried: Vec<J>,
}

/// The writer the seat records for a write this peer makes (`link:<namespace>`): the lines in the log with it are the loop's own.
pub fn own_writer(ns: &str) -> String { format!("link:{ns}") }

impl Brain {
    /// Whether no step is in flight (so the adapter may be hot-swapped, e.g.).
    pub fn idle(&self) -> bool { self.step.is_none() }

    pub fn new(cfg: BrainConfig, ns: &str) -> Brain {
        let mut brain = Brain {
            cfg, ns: ns.into(), writer: own_writer(ns), tools: tool_specs(), now: 0, subscribed: false, seeded: false, cursor: None, asks: 0, next_ask: None,
            backlog: vec![], alarms: vec![], alarm_seq: 0, fired: vec![], inflight: HashMap::new(), answers: HashMap::new(), step: None, steps: 0, error: None, published_cursor: None, run: format!("{:x}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0)), waiting: None, trail: vec![], published_trail: None, chat: String::new(), published_chat: None, pinned: String::new(), summary: String::new(), carried: vec![],
        };
        brain.load_state_from_disk();
        brain
    }

    /// One turn: take the answers that came, connect (once), read the log, fire alarms, and run or continue a step. `events` are what the peer's `poll` returned.
    pub fn tick(&mut self, peer: &mut Peer, model: &mut dyn Model, events: &[Event], now_ms: u64) -> Result<(), String> {
        self.now = now_ms;
        self.absorb(peer, events);
        if !peer.is_open() { return Ok(()); }
        self.connect(peer)?;
        self.read_log(peer)?;
        self.fire_alarms(peer)?;
        self.run(peer, model)
    }

    /// Records what the seat answered: the result of a write, in words for the model.
    fn absorb(&mut self, peer: &mut Peer, events: &[Event]) {
        for e in events {
            let Event::Op(op) = e else { continue };
            let (id, text) = match op {
                Op::Res { wid, refused } => (wid.clone(), match refused { None => "ok".to_string(), Some(why) => format!("refused: {why}") }),
                _ => continue,
            };
            match self.inflight.remove(&id) {
                Some(Inflight::System(what)) => { if let Some(why) = text.strip_prefix("refused: ") { self.fail(peer, &format!("the seat refused {what}: {why}")); } }
                Some(Inflight::Write { id: eid, prop }) => {
                    if let Some(why) = text.strip_prefix("refused: ") { self.fail(peer, &format!("write to {eid}.{prop} refused: {why}")); }
                    self.answers.insert(id, text);
                }
                // the write of a cliff's code: an ok says nothing (the result comes on the node), a refusal ends the call
                Some(Inflight::Cliff) => { if text.starts_with("refused: ") { self.answers.insert(id, text); } }
                Some(Inflight::Quiet) => {}
                None => {}
            }
        }
    }

    /// Shows what went wrong, in plain words, on the loop's own node (and on stderr); the step in hand is marked as not clean.
    fn fail(&mut self, peer: &mut Peer, text: &str) {
        if let Some(s) = &mut self.step { s.failed = true; }
        if self.error.as_deref() == Some(text) { return; }
        eprintln!("membrama: {text}");
        self.error = Some(text.to_string());
        let _ = peer.publish(LOOP_ID, "error", &json!(text));
    }

    /// Once: subscribe to what the loop reads, write the two packs and, when the seat has no doctrine, the first draft.
    fn connect(&mut self, peer: &mut Peer) -> Result<(), String> {
        if !self.subscribed {
            peer.subscribe(Target::Id(format!("membrane::LogView:{}", self.ns)), None)?;
            peer.subscribe(Target::Id(DOCTRINE_ID.into()), None)?;
            if peer.speaks_v2() { peer.read_req(DOCTRINE_ID, &[])?; }
            peer.subscribe(Target::Prefix(BANNERS.into()), None)?;
            for (pack, text, what) in [(GUARD_PACK, guard_pack(&self.ns), "the guard pack"), (VIEWER_PACK, viewer_pack(&self.ns), "the log tab pack")] {
                let wid = peer.write(&format!("Pack:{pack}"), "text", &json!(text))?;
                self.inflight.insert(wid, Inflight::System(what.into()));
            }
            peer.publish(LOOP_ID, "steps", &json!(0))?;
            self.subscribed = true;
        }
        if !self.seeded && peer.exists(DOCTRINE_ID)? == Some(false) {
            let wid = peer.write(DOCTRINE_ID, "text", &json!(DOCTRINE_DRAFT))?;
            self.inflight.insert(wid, Inflight::System("the first draft of the doctrine".into()));
            self.seeded = true;
        }
        Ok(())
    }

    /// Takes the lines of the log from the cursor on that the last answer holds, then asks again when it is time. A line is taken once: the cursor moves past it.
    fn read_log(&mut self, peer: &mut Peer) -> Result<(), String> {
        let view = format!("membrane::LogView:{}", self.ns);
        if self.cursor.is_none() && self.cfg.start == Start::Beginning { self.cursor = Some(0); }
        if self.cursor.is_none() {
            // at the head: the first answer tells where the log ends, and nothing before that is a change
            if let Seen::Live(head) = peer.seen(&view, "head")? { self.cursor = Some(head.as_u64().map(|h| h + 1).unwrap_or(0)); }
        } else {
            match peer.seen(&view, "rows")? {
                Seen::Live(rows) => {
                    let cursor = self.cursor.unwrap_or(0);
                    for r in rows.as_array().into_iter().flatten() {
                        if self.backlog.len() >= self.cfg.delta_cap {
                            // a full backlog is drained by a step, and only an outside line wakes one: held lines that are all its own are context, so the oldest makes room
                            if self.backlog.iter().any(|b| !b.own) { break; }
                            self.backlog.remove(0);
                        }
                        let Some(n) = r.get("n").and_then(J::as_u64) else { continue };
                        if n < cursor { continue; }
                        let text = |k: &str| r.get(k).and_then(J::as_str).unwrap_or("").to_string();
                        let writer = text("writer");
                        self.backlog.push(Row { n, eid: text("eid"), prop: text("prop"), op: text("op"), own: writer == self.writer, writer, size: r.get("size").and_then(J::as_u64).unwrap_or(0) });
                        self.cursor = Some(n + 1);
                    }
                }
                Seen::Refused(_) => self.fail(peer, "the log page could not be read: it is larger than this peer accepts"),
                Seen::Absent => {}
            }
        }
        if self.cursor != self.published_cursor { if let Some(c) = self.cursor { peer.publish(LOOP_ID, "cursor", &json!(c))?; self.published_cursor = Some(c); } }
        if self.next_ask.map_or(true, |t| self.now >= t) {
            self.asks += 1;
            peer.publish(ASK_ID, "from", &json!(self.cursor.unwrap_or(0)))?;
            peer.publish(ASK_ID, "n", &json!(self.asks))?;
            self.next_ask = Some(self.now + self.cfg.ask_every_ms);
        }
        Ok(())
    }

    /// The banner as the chat shows it to the model: the main banner's `text`, then the other banners' `text` in the order of their ids, the non-empty ones, one per line. Read from the cells
    /// the seat publishes, so the model's own edits of its banner show in the next step.
    fn banner(&self, peer: &Peer) -> Result<String, String> {
        let mut main = String::new();
        let mut more: Vec<(String, String)> = vec![];
        for (eid, prop, v) in peer.scan(BANNERS)? {
            let Some(t) = v.as_str().map(str::trim).filter(|t| !t.is_empty()) else { continue };
            if prop != "text" { continue; }
            if eid == MAIN_BANNER { main = t.to_string(); } else { more.push((eid, t.to_string())); }
        }
        more.sort();
        let parts: Vec<String> = std::iter::once(main).chain(more.into_iter().map(|(_, t)| t)).filter(|t| !t.is_empty()).collect();
        Ok(parts.join("\n"))
    }

    fn fire_alarms(&mut self, peer: &mut Peer) -> Result<(), String> {
        let (due, later): (Vec<Alarm>, Vec<Alarm>) = std::mem::take(&mut self.alarms).into_iter().partition(|a| a.at_ms <= self.now);
        self.alarms = later;
        for a in due { peer.retire(&format!("{ALARM}{}", a.id))?; self.fired.push((a.id, a.note)); }
        Ok(())
    }

    /// A step starts on an outside change (a line that is not the loop's own) or an alarm, and only then.
    fn wakes(&self) -> bool { !self.fired.is_empty() || self.backlog.iter().any(|r| !r.own) }

    fn run(&mut self, peer: &mut Peer, model: &mut dyn Model) -> Result<(), String> {
        if self.step.is_none() {
            if !self.wakes() { return Ok(()); }
            let doctrine = match peer.seen(DOCTRINE_ID, "text")? {
                Seen::Live(J::String(t)) => t,
                Seen::Live(_) => { self.fail(peer, &format!("the doctrine ({DOCTRINE_ID}.text) is not text; a step waits for it")); return Ok(()); }
                Seen::Refused(_) => { self.fail(peer, &format!("the doctrine ({DOCTRINE_ID}.text) could not be read: it is larger than this peer accepts")); return Ok(()); }
                Seen::Absent => { self.fail(peer, &format!("there is no doctrine on the seat ({DOCTRINE_ID}.text); a step waits for it")); return Ok(()); }
            };
            let mut delta = String::new();
            // the banner is the reactor's continuity and can be huge; the memory loop's window is its doctrine, its own turns and the change lines — it does not carry the banner
            if !self.cfg.history {
                let banner = cap_head(&self.banner(peer)?, BANNER_CAP);
                if !banner.is_empty() { delta.push_str(&format!("<banner>\n{banner}\n</banner>\n\n")); }
            }
            // the person's chat shows a step's calls under the turn of each chat message the step was shown (a line for the message's own `text` that is not the loop's)
            let mut turns: Vec<(String, String, Vec<String>)> = vec![];
            for r in self.backlog.iter().filter(|r| !r.own && r.prop == "text") {
                if let Some(m) = message_eid(&r.eid) { if r.eid == m && !turns.iter().any(|(x, _, _)| *x == m) { turns.push((m.clone(), format!("{m}:turn"), vec![])); } }
            }
            if !self.backlog.is_empty() {
                delta.push_str("Graph changes since your last step (pointers only; read a node to see its value):\n");
                for r in self.backlog.drain(..) { delta.push_str(&r.line()); delta.push('\n'); }
            }
            if !self.fired.is_empty() {
                delta.push_str("Alarms that went off:\n");
                for (id, note) in self.fired.drain(..) { delta.push_str(&format!("alarm {id}: {note}\n")); }
            }
            // the messages the step starts with: stateless (doctrine + this delta) by default, or with `--loop-history` the prior turns carried and this delta appended
            let messages = if self.cfg.history {
                // a changed doctrine (or the first step) starts a new window: drop the carried turns and the summary
                if self.pinned != doctrine { self.pinned = doctrine.clone(); self.carried.clear(); self.summary.clear(); }
                let mut messages: Vec<J> = Vec::with_capacity(self.carried.len() + 3);
                messages.push(json!({"role": "system", "content": doctrine.clone()}));
                if !self.summary.is_empty() { messages.push(json!({"role": "system", "content": format!("Earlier context (a summary of the turns that scrolled out of the window):\n{}", self.summary)})); }
                messages.extend(self.carried.iter().cloned());
                messages.push(json!({"role": "user", "content": delta}));
                messages
            } else {
                vec![json!({"role": "system", "content": doctrine}), json!({"role": "user", "content": delta})]
            };
            self.step = Some(Step { messages, round: 0, pending: vec![], slots: vec![], failed: false, wrote: vec![], turns, call_ids: vec![], issued: vec![] });
            self.trail.clear();
            return self.round(peer, model);
        }
        self.settle(peer, model)
    }

    /// The current round's tool results, once every one has come: they go into the conversation and the model is called again.
    fn settle(&mut self, peer: &mut Peer, model: &mut dyn Model) -> Result<(), String> {
        let dataset = self.cfg.dataset.clone();
        let Some(step) = &mut self.step else { return Ok(()) };
        let mut retire: Vec<String> = vec![];
        for p in step.pending.iter_mut() {
            match p {
                Pend::Wait { id, .. } => { if let Some(t) = self.answers.remove(id.as_str()) { *p = Pend::Done(t); } }
                Pend::Cliff { node, wid, call, prompt } => {
                    let done = if let Some(t) = self.answers.remove(wid.as_str()) { Some((t, false)) } else {
                        match (peer.seen(node, "result")?, peer.seen(node, "error")?) {
                            (Seen::Live(v), _) => Some((match v { J::String(t) => t, other => other.to_string() }, true)),
                            (_, Seen::Live(J::Null)) | (_, Seen::Absent) => None,
                            (_, Seen::Live(e)) => Some((format!("error: {}", match e { J::String(t) => t, other => other.to_string() }), true)),
                            (_, Seen::Refused(why)) => Some((format!("error: the answer could not be read: {why}"), true)),
                        }
                    };
                    if let Some((t, answered)) = done {
                        if let Some(path) = &dataset {
                            if !c1f_junk(call, &t) {
                                let rec = json!({"messages": prompt, "call": {"name": call.name.clone(), "arguments": call.arguments.clone()}, "result": t.clone(), "pass": c1f_pass(&t)});
                                append_jsonl(path, &rec);
                            }
                        }
                        if answered { retire.push(node.clone()); }
                        *p = Pend::Done(t);
                    }
                }
                _ => {}
            }
        }
        for node in retire {
            // the runner retires the node when the peer retires it (a write of `retire`); this peer stops reading it
            let wid = peer.write(&node, "retire", &json!(true))?;
            self.inflight.insert(wid, Inflight::Quiet);
            peer.unsubscribe(Target::Id(node))?;
        }
        self.show_waiting(peer)?;
        self.record_results(peer)?;
        let Some(step) = &mut self.step else { return Ok(()) };
        if step.pending.iter().any(|p| matches!(p, Pend::Wait { .. } | Pend::Cliff { .. })) { return Ok(()); }
        let done: Vec<String> = std::mem::take(&mut step.pending).into_iter().filter_map(|p| if let Pend::Done(t) = p { Some(t) } else { None }).collect();
        for t in &done { step.messages.push(json!({"role": "tool", "content": t})); }
        for t in &done { self.chat_add(peer, &format!("[tool]\n{t}\n"))?; }
        self.round(peer, model)
    }

    /// One call of the model; the tools it asks for are started (their results are waited for on later ticks), or the step ends.
    fn round(&mut self, peer: &mut Peer, model: &mut dyn Model) -> Result<(), String> {
        let (round, head) = {
            let Some(step) = &mut self.step else { return Ok(()) };
            step.round += 1;
            let head = (step.round == 1).then(|| step.messages.iter().map(|m| format!("[{}]\n{}\n", m["role"].as_str().unwrap_or(""), m["content"].as_str().unwrap_or(""))).collect::<String>());
            (step.round, head)
        };
        if let Some(h) = head { self.chat_add(peer, &format!("\u{2500}\u{2500} step {} \u{2500}\u{2500}\n{h}", self.steps + 1))?; }
        let Some(step) = &mut self.step else { return Ok(()) };
        // the round so far goes to `live` with every piece the model writes (as the chat turn handler publishes each chunk, src/turn.rs), the tail kept when it would not fit the peer's cell
        let cap = peer.val_cap() as usize;
        let mut live = String::new();
        let mut live_err: Option<String> = None;
        let mut pump_err: Option<String> = None;
        let result = model.step_live(&step.messages, &self.tools, &mut |piece: &str| {
            live.push_str(piece);
            if live_err.is_none() { if let Err(e) = peer.publish(LOOP_ID, "live", &json!(live_tail(&live, cap))) { live_err = Some(e); } }
            if pump_err.is_none() { if let Err(e) = peer.pump_during_generation() { pump_err = Some(e); } }
        });
        if let Some(e) = pump_err { return Err(e); }
        if !live.is_empty() || live_err.is_some() { peer.publish(LOOP_ID, "live", &json!(""))?; }
        if let Some(e) = live_err { self.fail(peer, &format!("the live view of the round could not be written: {e}")); }
        let reply = match result {
            Ok(r) => r,
            Err(e) => { self.fail(peer, &format!("the model call failed: {e}")); return self.finish(peer, None); }
        };
        let said_raw = format!("[assistant]\n{}\n{}", reply.text, reply.tool_calls.iter().map(|c| format!("[call] {} {}\n", c.name, c.arguments)).collect::<String>());
        self.chat_add(peer, &said_raw)?;
        let seen = visible(&reply.text);
        let no = self.steps + 1;
        if !seen.is_empty() { eprintln!("membrama: step {no} round {round} said {seen}"); self.trail.push(json!({"step": no, "round": round, "text": seen})); }
        if reply.tool_calls.is_empty() { self.show_trail(peer)?; return self.finish(peer, Some(reply.text)); }
        if round >= self.cfg.max_rounds {
            for c in &reply.tool_calls { self.trail_call(no, round, c, "not run: the step ended at the round limit"); }
            self.show_trail(peer)?;
            self.fail(peer, &format!("the step ended after {} rounds with the model still asking for tools; those calls were not run", self.cfg.max_rounds));
            return self.finish(peer, Some(reply.text));
        }
        let prompt: Vec<J> = self.step.as_ref().map(|s| s.messages.clone()).unwrap_or_default();
        let calls: Vec<J> = reply.tool_calls.iter().enumerate().map(|(i, c)| json!({"id": self.call_id(round, i), "type": "function", "function": {"name": c.name, "arguments": c.arguments}})).collect();
        if let Some(step) = &mut self.step { step.messages.push(json!({"role": "assistant", "content": reply.text, "tool_calls": calls})); }
        let mut pending = Vec::new();
        let mut slots = Vec::new();
        let mut call_ids = Vec::new();
        for (i, c) in reply.tool_calls.iter().enumerate() {
            slots.push(self.trail.len());
            call_ids.push(self.call_id(round, i));
            let skip = self.skipped(c);
            if !skip {
                if let (Some(step), "write", Some(id), Some(prop)) = (&mut self.step, c.name.as_str(), c.arguments.get("id").and_then(J::as_str), c.arguments.get("prop").and_then(J::as_str)) { step.wrote.push((id.to_string(), prop.to_string())); }
                self.show_call(peer, &self.call_id(round, i), c)?;
            }
            self.trail.push(json!({"step": no, "round": round, "tool": c.name, "args": c.arguments}));
            pending.push(if skip { Pend::Done(SKIPPED.to_string()) } else { self.call(peer, c, &self.call_id(round, i), &prompt)? });
        }
        if let Some(step) = &mut self.step { step.pending = pending; step.slots = slots; step.call_ids.extend(call_ids); }
        self.record_results(peer)?;
        self.show_waiting(peer)
    }

    /// Writes one property of the tool row of call `id` under each turn the step was shown (nothing when it was shown none). The seat's answer to a refused write is in `error`.
    fn write_rows(&mut self, peer: &mut Peer, id: &str, prop: &str, value: J, what: &str) -> Result<(), String> {
        let turns: Vec<String> = self.step.as_ref().map(|s| s.turns.iter().filter(|(_, _, ids)| ids.iter().any(|i| i == id)).map(|(_, t, _)| t.clone()).collect()).unwrap_or_default();
        for t in turns {
            let wid = peer.write(&format!("{t}:tool:{id}"), prop, &value)?;
            self.inflight.insert(wid, Inflight::System(format!("the tool row of a call under {t} ({what})")));
        }
        Ok(())
    }

    /// The call as the person's chat shows it, at the moment it is issued: a row `<turn>:tool:<call id>` with `name` and `input` under each turn of the step, and the messages' `tool_ids`
    /// (the ids in the order called, which is how the chat lists a message's tools, packs/chat.c1f `tool_keys`). The turns of a step are those of the chat messages it was shown as change lines, and the
    /// turn named by a write to a `...:turn:response` (from that call on).
    fn show_call(&mut self, peer: &mut Peer, id: &str, c: &ToolCall) -> Result<(), String> {
        let Some(step) = &mut self.step else { return Ok(()) };
        if let Some(t) = (c.name == "write").then(|| c.arguments.get("id").and_then(J::as_str)).flatten().and_then(|e| e.strip_suffix(":response")) {
            if let Some(m) = t.strip_suffix(":turn") { if !step.turns.iter().any(|(x, _, _)| x == m) { step.turns.push((m.to_string(), t.to_string(), vec![])); } }
        }
        if step.turns.is_empty() { return Ok(()); }
        for (_, _, ids) in step.turns.iter_mut() { ids.push(id.to_string()); }
        step.issued.push(id.to_string());
        let lists: Vec<(String, String)> = step.turns.iter().map(|(m, _, ids)| (m.clone(), ids.join(" "))).collect();
        self.write_rows(peer, id, "name", json!(c.name), "its name")?;
        self.write_rows(peer, id, "input", c.arguments.clone(), "its input")?;
        for (m, ids) in lists {
            let wid = peer.write(&m, "tool_ids", &json!(ids))?;
            self.inflight.insert(wid, Inflight::System(format!("the list of the tools of {m}")));
        }
        Ok(())
    }

    /// A second write to the same node and property in one step is not sent: the first stands for the step.
    fn skipped(&self, c: &ToolCall) -> bool {
        let (Some(step), "write") = (&self.step, c.name.as_str()) else { return false };
        let a = &c.arguments;
        let (Some(id), Some(prop)) = (a.get("id").and_then(J::as_str), a.get("prop").and_then(J::as_str)) else { return false };
        step.wrote.iter().any(|(i, p)| i == id && p == prop)
    }

    /// Adds to the raw chat and publishes it (`chat`) when it changed: all of it, or its tail after a marker line when it would not fit the peer's cell. What is kept in memory is bounded by the cell too.
    fn chat_add(&mut self, peer: &mut Peer, text: &str) -> Result<(), String> {
        let cap = peer.val_cap() as usize;
        self.chat.push_str(text);
        if self.chat.len() > cap * 2 {
            let mut from = self.chat.len() - cap;
            while !self.chat.is_char_boundary(from) { from += 1; }
            self.chat.drain(..from);
        }
        let shown = live_tail(&self.chat, cap);
        if self.published_chat.as_deref() != Some(shown.as_str()) { peer.publish(LOOP_ID, "chat", &json!(shown))?; self.published_chat = Some(shown); }
        Ok(())
    }

    /// A call that was not run: its entry in the trail, with the reason as its result.
    fn trail_call(&mut self, no: u64, round: usize, c: &ToolCall, result: &str) {
        eprintln!("membrama: step {no} round {round} {} {} -> {result}", c.name, c.arguments);
        self.trail.push(json!({"step": no, "round": round, "tool": c.name, "args": c.arguments, "result": result}));
    }

    /// Puts the result of each call that has one into its trail entry (and on stderr), once.
    fn record_results(&mut self, peer: &mut Peer) -> Result<(), String> {
        let Some(step) = &self.step else { return Ok(()) };
        let no = self.steps + 1;
        let mut rows: Vec<(String, String)> = vec![];
        let first = step.call_ids.len().saturating_sub(step.pending.len());
        for (k, (p, slot)) in step.pending.iter().zip(step.slots.iter()).enumerate() {
            let Pend::Done(t) = p else { continue };
            let Some(e) = self.trail.get_mut(*slot) else { continue };
            if e.get("result").is_some() { continue; }
            if let Some(id) = step.call_ids.get(first + k).filter(|id| step.issued.contains(id)) { rows.push((id.clone(), t.clone())); }
            eprintln!("membrama: step {no} round {} {} {} -> {t}", e["round"], e["tool"].as_str().unwrap_or(""), e["args"]);
            e["result"] = json!(t);
        }
        for (id, t) in rows { self.write_rows(peer, &id, "result", json!(t), "its result")?; }
        self.show_trail(peer)
    }

    /// Publishes the trail when it changed. A trail the peer's cells cannot hold gives up its oldest entries, and says how many (`{dropped: n}`).
    fn show_trail(&mut self, peer: &mut Peer) -> Result<(), String> {
        let cap = peer.val_cap() as usize;
        let fits = |v: &[J]| serde_json::to_string(v).map_or(false, |t| t.len() <= cap);
        let mut shown = self.trail.clone();
        for k in 1..=self.trail.len() {
            if fits(&shown) { break; }
            shown = std::iter::once(json!({"dropped": k})).chain(self.trail[k..].iter().cloned()).collect();
        }
        let text = serde_json::to_string(&shown).unwrap_or_default();
        if self.published_trail.as_deref() != Some(text.as_str()) { peer.publish(LOOP_ID, "trail", &J::Array(shown))?; self.published_trail = Some(text); }
        Ok(())
    }

    /// A tool call's id: letters and digits only (the seat's runner makes it part of pack names and refuses anything else), and different for each run of the process, step, round and call.
    fn call_id(&self, round: usize, i: usize) -> String { format!("c{}s{}r{round}n{i}", self.run, self.steps) }

    /// Says on the loop's node what the step in hand is waiting for (null when it waits for nothing): a wait has no timeout, so it must be seen.
    fn show_waiting(&mut self, peer: &mut Peer) -> Result<(), String> {
        let now: Option<String> = self.step.as_ref().and_then(|s| {
            let w: Vec<String> = s.pending.iter().filter_map(|p| match p {
                Pend::Wait { what, .. } => Some(what.clone()),
                Pend::Cliff { node, .. } => Some(format!("run_cliff on {node} (`result` or `error` from the seat's runner)")),
                Pend::Done(_) => None,
            }).collect();
            if w.is_empty() { None } else { Some(format!("waiting for the answer to: {}", w.join("; "))) }
        });
        if now != self.waiting { peer.publish(LOOP_ID, "waiting", &now.as_ref().map_or(J::Null, |t| json!(t)))?; self.waiting = now; }
        Ok(())
    }

    fn finish(&mut self, peer: &mut Peer, said: Option<String>) -> Result<(), String> {
        // `--loop-history`: carry this step's turns into the next (the constant window), with its answer as the final assistant turn
        if self.cfg.history {
            if let Some(msgs) = self.step.as_ref().map(|s| s.messages.clone()) {
                let mut body: Vec<J> = msgs.into_iter().filter(|m| m["role"] != "system").collect();
                if let Some(t) = &said {
                    let already = body.last().map(|m| m["role"] == "assistant" && m["content"].as_str() == Some(t.as_str())).unwrap_or(false);
                    if !t.is_empty() && !already { body.push(json!({"role": "assistant", "content": t})); }
                }
                // the window is signal, not raw reasoning: each assistant turn keeps its visible answer (no ` thinking` block)
                body = body.into_iter().filter_map(|mut m| {
                    if m["role"] == "assistant" {
                        let s = m["content"].as_str().map(strip_thinking).unwrap_or_default();
                        if s.trim().is_empty() { return None; }   // a turn that was only reasoning (or cut inside it) is not carried
                        m["content"] = json!(s);
                    }
                    Some(m)
                }).collect();
                // bound the window: the oldest turns scroll out into the summary (the cold tier)
                if self.cfg.history_window > 0 && body.len() > self.cfg.history_window {
                    let overflow = body.len() - self.cfg.history_window;
                    for m in body.drain(..overflow) { self.fold(&m); }
                }
                self.carried = body;
                self.save_state();
                self.publish_window(peer)?;
            }
        }
        let failed = self.step.take().map(|s| s.failed).unwrap_or(false);
        self.show_waiting(peer)?;
        self.steps += 1;
        peer.publish(LOOP_ID, "steps", &json!(self.steps))?;
        if let Some(t) = said { peer.publish(LOOP_ID, "said", &json!(live_tail(&strip_thinking(&t), peer.val_cap() as usize)))?; }   // without its thinking block; longer than the cell: its tail, as `live` does; a write that cannot fit must not end the loop
        if !failed && self.error.is_some() { self.error = None; peer.publish(LOOP_ID, "error", &J::Null)?; }
        Ok(())
    }

    /// Folds one turn that scrolled out of the window into the summary (the cold tier): a compact line per turn, the oldest first; the summary itself is bounded.
    fn fold(&mut self, m: &J) {
        let role = m["role"].as_str().unwrap_or("?");
        let content = m["content"].as_str().unwrap_or("");
        const LINE: usize = 240;
        let mut line: String = format!("{role}: {content}");
        if line.chars().count() > LINE { line = line.chars().take(LINE).collect(); line.push('…'); }
        if !self.summary.is_empty() { self.summary.push('\n'); }
        self.summary.push_str(&line);
        const CAP: usize = 4000;
        let chars = self.summary.chars().count();
        if chars > CAP {
            let tail: String = self.summary.chars().skip(chars - (CAP - 30)).collect();
            self.summary = format!("[…earlier summary dropped]\n{tail}");
        }
    }

    /// The carried window as data, for the snapshot: the doctrine it is pinned to, the summary and the turns.
    fn state_json(&self) -> J {
        json!({"v": 1, "pinned": self.pinned, "summary": self.summary, "carried": self.carried})
    }

    /// Reads a `state_json` value back (the system messages are rebuilt from the doctrine and the summary, so only the carried turns are taken).
    fn load_state_json(&mut self, v: &J) -> Result<(), String> {
        if let Some(p) = v["pinned"].as_str() { self.pinned = p.to_string(); }
        if let Some(s) = v["summary"].as_str() { self.summary = s.to_string(); }
        if let Some(c) = v["carried"].as_array() { self.carried = c.iter().filter(|m| m["role"] != "system").cloned().collect(); }
        Ok(())
    }

    /// Writes the window to `--loop-state` (a temp file, then a rename, so a crash never leaves half of one). A failed write is ignored: a snapshot is a convenience, not the truth.
    fn save_state(&self) {
        if !self.cfg.history { return; }
        let Some(path) = self.cfg.history_state.as_deref() else { return };
        let tmp = format!("{path}.tmp");
        if std::fs::write(&tmp, self.state_json().to_string()).is_ok() { let _ = std::fs::rename(&tmp, path); }
    }

    /// Restores the window from `--loop-state` at start (best effort: a missing or unreadable file starts empty, and a changed doctrine still resets it).
    fn load_state_from_disk(&mut self) {
        if !self.cfg.history { return; }
        let Some(path) = self.cfg.history_state.as_deref() else { return };
        let Ok(text) = std::fs::read_to_string(path) else { return };
        if let Ok(v) = serde_json::from_str::<J>(&text) { let _ = self.load_state_json(&v); }
    }

    /// Publishes the bounded window to the seat's `Window:main` (an outside write whose writer is `link:<ns>`, so a second mind reads it and this loop does not wake on it).
    fn publish_window(&mut self, peer: &mut Peer) -> Result<(), String> {
        let summary = cap_tail(&self.summary, PUB_SUMMARY_CAP);
        let recent: Vec<String> = self.carried.iter().rev().take(PUB_RECENT).rev().map(window_line).collect();
        peer.write(WINDOW_ID, "summary", &json!(summary))?;
        peer.write(WINDOW_ID, "recent", &json!(recent))?;
        peer.write(WINDOW_ID, "at", &json!(self.now))?;
        Ok(())
    }

    /// Runs a clifflet on the seat's runner (babyseat): writes its code to `membrane::Cliff:<ns>:<call id>`; the answer is `result` or `error` on that node.
    fn start_cliff(&mut self, peer: &mut Peer, code: &str, call_id: &str, call: &ToolCall, prompt: &[J]) -> Result<Pend, String> {
        let node = format!("{CLIFF}{}:{call_id}", self.ns);
        peer.subscribe(Target::Id(node.clone()), None)?;
        let wid = peer.write(&node, "code", &json!(code))?;
        self.inflight.insert(wid.clone(), Inflight::Cliff);
        Ok(Pend::Cliff { node, wid, call: call.clone(), prompt: prompt.to_vec() })
    }

    /// Starts one tool call. A call that cannot be made says why, in words the model reads as the result.
    fn call(&mut self, peer: &mut Peer, c: &ToolCall, call_id: &str, prompt: &[J]) -> Result<Pend, String> {
        let a = &c.arguments;
        let text = |k: &str| a.get(k).and_then(J::as_str).map(String::from);
        let missing = |k: &str| Ok(Pend::Done(format!("error: {} needs `{k}`", c.name)));
        match c.name.as_str() {
            "write" => {
                let Some(id) = text("id") else { return missing("id") };
                let Some(prop) = text("prop") else { return missing("prop") };
                let Some(value) = a.get("value") else { return missing("value") };
                let wid = peer.write(&id, &prop, value)?;
                let what = format!("write of {id}.{prop}");
                self.inflight.insert(wid.clone(), Inflight::Write { id, prop });
                Ok(Pend::Wait { id: wid, what })
            }
            "read" => {
                let Some(id) = text("id") else { return missing("id") };
                let Some(props) = a.get("props").and_then(J::as_array) else { return missing("props") };
                let props: Vec<String> = props.iter().filter_map(J::as_str).map(String::from).collect();
                // a clifflet: one dict of `prop` reads; a missing prop or node reads as null. The names go inside single quotes, and no escape is known for the others, so those are refused.
                let plain = |t: &str| !t.chars().any(|c| c == '\'' || c == '\\' || c.is_control());
                if !plain(&id) || !props.iter().all(|p| plain(p)) {
                    return Ok(Pend::Done("error: read cannot take a node id or property with a single quote, a backslash or a control character (they are written inside quotes with no escape); use run_cliff with your own code".into()));
                }
                let entries: Vec<String> = props.iter().map(|p| format!("'{p}': prop('{id}', '{p}')")).collect();
                self.start_cliff(peer, &format!("{{{}}}", entries.join(", ")), call_id, c, prompt)
            }
            "run_cliff" => {
                let Some(code) = text("code") else { return missing("code") };
                self.start_cliff(peer, &code, call_id, c, prompt)
            }
            "alarm" => {
                let Some(secs) = a.get("after_seconds").and_then(J::as_f64).filter(|s| *s >= 0.0) else { return missing("after_seconds") };
                let Some(note) = text("note") else { return missing("note") };
                self.alarm_seq += 1;
                let id = self.alarm_seq;
                let at = self.now + (secs * 1000.0) as u64;
                let eid = format!("{ALARM}{id}");
                peer.publish(&eid, "at", &json!(at))?;
                peer.publish(&eid, "note", &json!(note))?;
                self.alarms.push(Alarm { id, at_ms: at, note });
                Ok(Pend::Done(format!("alarm {id} set for {secs} seconds from now")))
            }
            other => Ok(Pend::Done(format!("error: there is no tool named `{other}`; the tools are write, read, alarm and run_cliff"))),
        }
    }
}

/// Whether a c1f result is a pass: the seat answered a value, not an `error:`/`refused:`/"not run" (the training signal).
fn c1f_pass(result: &str) -> bool {
    !(result.starts_with("error") || result.starts_with("refused") || result.starts_with("not run"))
}

/// Junk for training: evaluating a NODE REFERENCE (a `{"$ref": ...}` result) rather than a program, or a read that
/// returned only nulls. Excluded from the dataset so the learner is not taught to scribble on reactor shell nodes.
fn c1f_junk(call: &ToolCall, result: &str) -> bool {
    let t = result.trim();
    match call.name.as_str() {
        "run_cliff" => t.starts_with('{') && t.contains("\"$ref\""),
        "read" => {
            if t == "null" { return true; }
            if let Ok(v) = serde_json::from_str::<J>(t) {
                if let Some(o) = v.as_object() { return !o.is_empty() && o.values().all(|x| x.is_null()); }
            }
            false
        }
        _ => false,
    }
}

/// Appends one JSON record as a line of `path` (the dataset); a failed write is ignored, a dataset is a convenience.
fn append_jsonl(path: &str, v: &J) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) { let _ = writeln!(f, "{v}"); }
}

/// The first `n` chars, its tail marked with `…` when cut (a banner fed to the memory loop must not fill its context).
fn cap_head(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { let mut t: String = s.chars().take(n.saturating_sub(1)).collect(); t.push('…'); t }
}
/// The last `n` chars, its head marked with `…` when cut (the newest part of a summary is the news).
fn cap_tail(s: &str, n: usize) -> String {
    let c = s.chars().count();
    if c <= n { s.to_string() } else { let mut t: String = s.chars().skip(c - (n.saturating_sub(1))).collect(); t.insert(0, '…'); t }
}
/// One carried turn as a line of `Window:main.recent` (bounded: a long turn keeps its head).
fn window_line(m: &J) -> String {
    let role = m["role"].as_str().unwrap_or("?");
    let content = m["content"].as_str().unwrap_or("");
    let mut s: String = format!("{role}: {content}");
    if s.chars().count() > 200 { s = s.chars().take(200).collect(); s.push('…'); }
    s
}

/// What shows of the round's text so far in a cell of `cap` bytes (its JSON text, a bound on the cell's size): all of it, or its tail after a marker line.
fn live_tail(text: &str, cap: usize) -> String {
    let fits = |t: &str| serde_json::to_string(t).map_or(false, |j| j.len() <= cap);
    if fits(text) { return text.to_string(); }
    const MARK: &str = "[\u{2026}earlier text dropped]\n";
    let mut start = text.len().saturating_sub(cap.saturating_sub(MARK.len() + 2));
    loop {
        while start < text.len() && !text.is_char_boundary(start) { start += 1; }
        let shown = format!("{MARK}{}", &text[start..]);
        if fits(&shown) || start >= text.len() { return shown; }
        start += (serde_json::to_string(&shown).map_or(0, |j| j.len()) - cap).max(1);
    }
}

/// The real model of the loop: a `Generator` with the model's own chat template. The step is rendered with it, run with the owner's `max_new`, and the tool calls are read out of the reply.
pub struct TemplateModel<'a> { pub generator: &'a mut dyn Generator, pub max_new: usize }

impl Model for TemplateModel<'_> {
    fn step(&mut self, messages: &[J], tools: &[J]) -> Result<Reply, String> { self.step_live(messages, tools, &mut |_| {}) }
    fn step_live(&mut self, messages: &[J], tools: &[J], on_text: &mut dyn FnMut(&str)) -> Result<Reply, String> {
        let template = self.generator.chat_template().ok_or("the model has no chat template, so a step cannot be rendered")?;
        let format = detect_format(&template);
        if !tools.is_empty() && format.is_none() { return Err("tools are not supported for this model: the format its replies use for tool calls is not known".into()); }
        let text = render(&template, messages, tools, &Options { add_generation_prompt: true, enable_thinking: None })?;
        let job = Job { id: "loop".into(), server: String::new(), parts: vec![Part { kind: PartKind::Text, text }], max_new: self.max_new, chat: Some(format), schema: None };
        let mut said = String::new();
        self.generator.generate(&job, &mut |piece: &str| { said.push_str(piece); on_text(piece); true })?;
        match format {
            Some(f) => { let p = parse(&said, f)?; Ok(Reply { text: p.content, tool_calls: p.tool_calls }) }
            None => Ok(Reply { text: said.trim().to_string(), tool_calls: vec![] }),
        }
    }
}

/// The chat message an entity id belongs to (`<...>:message:<id>` and what is under it), or none.
fn message_eid(eid: &str) -> Option<String> {
    let at = eid.find(":message:")? + ":message:".len();
    let end = eid[at..].find(':').map_or(eid.len(), |i| at + i);
    (end > at).then(|| eid[..end].to_string())
}

#[cfg(test)]
mod history_state_tests {
    use super::*;
    use serde_json::json;
    fn cfg(state: Option<String>) -> BrainConfig {
        BrainConfig { delta_cap: 1, max_new: 1, max_rounds: 1, ask_every_ms: 1, start: Start::Head, history: true, history_window: 4, history_state: state, dataset: None }
    }
    #[test]
    fn a_window_round_trips_through_json() {
        let mut b = Brain::new(cfg(None), "m");
        b.pinned = "D".into(); b.summary = "S".into();
        b.carried = vec![json!({"role": "user", "content": "x"}), json!({"role": "assistant", "content": "y"})];
        let v = b.state_json();
        let mut c = Brain::new(cfg(None), "m");
        c.load_state_json(&v).unwrap();
        assert_eq!(c.pinned, "D"); assert_eq!(c.summary, "S"); assert_eq!(c.carried, b.carried);
    }
    #[test]
    fn a_fresh_brain_is_idle() { assert!(Brain::new(cfg(None), "membrama").idle()); }
    #[test]
    fn junk_c1f_is_excluded_a_node_ref_and_an_all_null_read() {
        let rc = ToolCall { name: "run_cliff".into(), arguments: json!({"code": "react:sh1"}) };
        assert!(c1f_junk(&rc, "{\"$ref\":\"react:sh1\"}"));
        let rd = ToolCall { name: "read".into(), arguments: json!({"id": "X", "props": ["p"]}) };
        assert!(c1f_junk(&rd, "{\"p\": null}"));
        assert!(c1f_junk(&rd, "null"));
        assert!(!c1f_junk(&rc, "2"), "a real value is not junk");
        assert!(!c1f_junk(&rd, "{\"p\": \"hi\"}"), "a real read is not junk");
    }
    #[test]
    fn cap_head_keeps_the_head_and_cap_tail_keeps_the_tail() {
        assert_eq!(cap_head("abc", 5), "abc"); assert_eq!(cap_tail("abc", 5), "abc");
        assert!(cap_head("abcdef", 4).ends_with('…') && cap_head("abcdef", 4).chars().count() == 4);
        assert!(cap_tail("abcdef", 4).starts_with('…') && cap_tail("abcdef", 4).chars().count() == 4);
    }
    #[test]
    fn the_window_saves_and_restores_from_the_state_file() {
        let p = std::env::temp_dir().join(format!("membrama-state-{}.json", std::process::id())).to_string_lossy().to_string();
        let _ = std::fs::remove_file(&p);
        let mut a = Brain::new(cfg(Some(p.clone())), "m");
        a.pinned = "D".into(); a.summary = "S".into(); a.carried = vec![json!({"role": "user", "content": "x"})];
        a.save_state();
        let b = Brain::new(cfg(Some(p.clone())), "m");   // a fresh start: new() restores the file
        assert_eq!(b.pinned, "D"); assert_eq!(b.summary, "S"); assert_eq!(b.carried, a.carried);
        let _ = std::fs::remove_file(&p);
    }
}
