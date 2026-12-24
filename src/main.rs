//! `membrama serve <options>`: the program the seat starts from its `peers` fact (docs/design.md). It attaches the regions the seat made, loads the model,
//! and answers the seat's requests until the seat's end of the rings is gone (or the process that started it is).
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use membrama::brain::{Brain, TemplateModel};
use membrama::cli::{parse, Config};
use membrama::engine::{EngineGenerator, Runner};
use membrama::peer::Peer;
use membrama::turn::Handler;
use std::process::exit;
use std::time::Duration;

fn fail(why: &str) -> ! { eprintln!("membrama: {why}"); exit(1) }

fn serve(cfg: Config) {
    // the process that must outlive this one: GRAPHLINK_PARENT names it (the seat sets it), else the one that started us
    let parent = if cfg.die_with_parent {
        std::env::var("GRAPHLINK_PARENT").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or_else(std::os::unix::process::parent_id)
    } else { 0 };
    let mut peer = match &cfg.listen {
        Some(l) => Peer::listen(&cfg.ns, l, cfg.numbers.val_cap).unwrap_or_else(|e| fail(&e)),   // the token file is the listener's own option
        None => Peer::attach_with(&cfg.peer, &cfg.ns, &cfg.numbers, cfg.v2).unwrap_or_else(|e| fail(&format!("cannot attach the seat's regions: {e}"))),
    };
    if let (None, Some(path)) = (&cfg.listen, &cfg.token_file) {
        let token = std::fs::read_to_string(path).unwrap_or_else(|e| fail(&format!("cannot read the token file {path}: {e}")));
        peer = peer.with_token(token.trim().to_string());   // the token is never printed
    }
    let backend = LlamaBackend::init().unwrap_or_else(|e| fail(&format!("llama.cpp: {e}")));
    let mut model = LlamaModel::load_from_file(&backend, &cfg.model, &LlamaModelParams::default().with_n_gpu_layers(99)).unwrap_or_else(|e| fail(&format!("cannot load {}: {e}", cfg.model)));
    // a corrective LoRA adapter is extra weights on the model; initialized before the runner borrows the model, applied to its context below
    let lora = match &cfg.lora {
        Some(path) => match model.lora_adapter_init(path) { Ok(a) => Some(a), Err(e) => { eprintln!("membrama: cannot load the lora adapter {path}: {e:?}; using the base model"); None } },
        None => None,
    };
    let runner = Runner::new(&model, &backend, cfg.n_ctx).unwrap_or_else(|e| fail(&e));
    let mut generator = EngineGenerator::new(runner, &cfg.model, cfg.bank_cap, cfg.max_banks);
    if let Some(a) = lora { if let Err(e) = generator.set_lora(a, cfg.lora_scale) { eprintln!("membrama: the lora adapter could not be applied: {e}; using the base model"); } }
    let mut handler = Handler::new();
    let mut brain = cfg.brain.clone().map(|b| Brain::new(b, &cfg.ns));
    let mut lora_mtime = cfg.lora.as_ref().and_then(|p| std::fs::metadata(p).ok()).and_then(|m| m.modified().ok());
    let started = std::time::Instant::now();
    eprintln!("membrama: serving {} as {} (model {})", cfg.listen.as_ref().map_or(cfg.peer.as_str(), |l| l.addr.as_str()), cfg.ns, cfg.model);
    loop {
        // hot-swap the corrective adapter between steps: when its file changed and no step is in flight, load the new weights and reset the KV
        if let Some(path) = &cfg.lora {
            let m = std::fs::metadata(path).ok().and_then(|md| md.modified().ok());
            let idle = brain.as_ref().map_or(true, |b| b.idle());
            if m.is_some() && m != lora_mtime && idle {
                match generator.reload_lora(std::path::Path::new(path), cfg.lora_scale) {
                    Ok(()) => { lora_mtime = m; eprintln!("membrama: swapped the lora adapter ({path})"); }
                    Err(e) => { eprintln!("membrama: lora swap failed: {e}; keeping the current adapter"); lora_mtime = m; }   // record the failed version so it is not retried every tick
                }
            }
        }
        let events = match handler.tick(&mut peer, &mut generator) { Ok(e) => e, Err(e) => fail(&e) };
        if let (Some(brain), Some(b)) = (brain.as_mut(), cfg.brain.as_ref()) {
            let mut model = TemplateModel { generator: &mut generator, max_new: b.max_new };
            if let Err(e) = brain.tick(&mut peer, &mut model, &events, started.elapsed().as_millis() as u64) { fail(&e); }
        }
        if peer.is_closed() { exit(0); }
        if parent != 0 && std::os::unix::process::parent_id() != parent { exit(0); }
        std::thread::sleep(Duration::from_millis(5));   // the same nap as graphlink-bridge; the seat itself notices a change within 50 ms
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("serve") => serve(parse(&args[1..]).unwrap_or_else(|e| fail(&e))),
        _ => fail("usage: membrama serve (--peer <name> | --listen <addr> [--tls-dir <dir> [--tls-san <name>]...] [--secret-file <path>]) --ns <namespace> --model <gguf> --n-ctx <n> --val-cap <n> [--slots <n> --key-cap <n> --epoch <n> --spins <n> --depth <n> (not with --listen)] --bank-cap <bytes> [--max-banks <n>] [--token-file <path>] [--die-with-parent] [--queue-bytes <bytes> --window <n> --stall-s <seconds> --reassembly-bytes <bytes>] [--lora <path> [--lora-scale <s>]] [--loop --loop-delta-cap <n> --loop-max-new <n> --loop-max-rounds <n> --loop-ask-ms <n> --loop-start head|beginning [--loop-history --loop-history-window <n> --loop-state <path>]]"),
    }
}
