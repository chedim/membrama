//! The command line of `membrama serve`: every number is required (the owner's, no default), an unknown option or a bad number is refused and named.
use membrama::cli::{parse, Config};
use membrama::peer::Numbers;

fn full() -> Vec<String> {
    "--peer membrama --ns membrama --model /m/qwen3.gguf --n-ctx 2048 --slots 256 --key-cap 128 --val-cap 4096 --epoch 1 --spins 1000000 --depth 32 --bank-cap 2000000000 --max-banks 1 --die-with-parent"
        .split(' ').map(String::from).collect()
}
fn without(opt: &str) -> Vec<String> {
    let mut a = full();
    if let Some(i) = a.iter().position(|x| x == opt) { a.remove(i); if opt != "--die-with-parent" { a.remove(i); } }
    a
}

#[test]
fn a_full_command_line_is_the_config() {
    assert_eq!(parse(&full()), Ok(Config {
        peer: "membrama".into(), ns: "membrama".into(), model: "/m/qwen3.gguf".into(), n_ctx: 2048,
        numbers: Numbers { slots: 256, key_cap: 128, val_cap: 4096, epoch: 1, spins: 1_000_000, depth: 32 },
        bank_cap: 2_000_000_000, max_banks: 1, die_with_parent: true, token_file: None, lora: None, lora_scale: 1.0, brain: None, v2: None, listen: None,
    }));
}

#[test]
fn every_number_is_required_and_the_error_names_it() {
    for opt in ["--peer", "--ns", "--model", "--n-ctx", "--slots", "--key-cap", "--val-cap", "--epoch", "--spins", "--depth", "--bank-cap"] {
        let e = parse(&without(opt)).unwrap_err();
        assert!(e.contains(opt), "{opt}: {e}");
    }
}

#[test]
fn die_with_parent_is_a_flag_and_may_be_left_out() {
    assert!(!parse(&without("--die-with-parent")).unwrap().die_with_parent);
}

#[test]
fn an_unknown_option_is_refused() {
    let mut a = full(); a.push("--turbo".into()); a.push("1".into());
    assert!(parse(&a).unwrap_err().contains("--turbo"));
}

#[test]
fn a_value_that_is_not_a_number_is_refused_and_the_option_named() {
    let mut a = full();
    let i = a.iter().position(|x| x == "--n-ctx").unwrap(); a[i + 1] = "lots".into();
    assert!(parse(&a).unwrap_err().contains("--n-ctx"));
}

#[test]
fn a_token_file_is_optional_and_named_when_given() {
    let mut a = full(); a.push("--token-file".into()); a.push("/d/peers/membrama.token".into());
    assert_eq!(parse(&a).unwrap().token_file.as_deref(), Some("/d/peers/membrama.token"));
    assert_eq!(parse(&full()).unwrap().token_file, None);
}

#[test]
fn v2_requires_all_four_valid_owner_numbers() {
    assert!(parse(&full()).unwrap().v2.is_none());
    let opts = [("--queue-bytes", "4096"), ("--window", "16"), ("--stall-s", "60"), ("--reassembly-bytes", "100000")];
    let mut a = full();
    for (k, v) in opts { a.extend([k.into(), v.into()]); }
    let p = parse(&a).unwrap().v2.unwrap();
    assert_eq!((p.queue_bytes, p.window, p.stall_s, p.reassembly_bytes), (4096, 16, 60.0, 100000));
    for (k, _) in opts {
        let mut missing = a.clone();
        let i = missing.iter().position(|v| v == k).unwrap();
        missing.drain(i..i + 2);
        assert!(parse(&missing).unwrap_err().contains(k));
    }
    for (k, _) in opts {
        let mut bad = a.clone();
        let i = bad.iter().position(|v| v == k).unwrap();
        bad[i + 1] = "0".into();
        assert!(parse(&bad).unwrap_err().contains(k));
    }
}

#[test]
fn banks_are_on_by_default_with_the_measured_limit_of_one_and_zero_turns_them_off() {
    // the owner's choice (2026-11-18): a request with one entity part is served from its bank unless the limit says otherwise
    assert_eq!(parse(&without("--max-banks")).unwrap().max_banks, 1);
    let mut off = without("--max-banks"); off.push("--max-banks".into()); off.push("0".into());
    assert_eq!(parse(&off).unwrap().max_banks, 0);
}

#[test]
fn a_lora_adapter_and_its_scale_are_optional() {
    let c = parse(&full()).unwrap();
    assert_eq!(c.lora, None); assert_eq!(c.lora_scale, 1.0);
    let mut a = full();
    a.extend(["--lora".into(), "/m/adapter.gguf".into(), "--lora-scale".into(), "0.5".into()]);
    let c = parse(&a).unwrap();
    assert_eq!(c.lora.as_deref(), Some("/m/adapter.gguf")); assert_eq!(c.lora_scale, 0.5);
}

fn listening() -> Vec<String> {
    "--listen 127.0.0.1:7011 --ns membrama --model /m/qwen3.gguf --n-ctx 2048 --val-cap 4096 --bank-cap 2000000000 --die-with-parent".split(' ').map(String::from).collect()
}

#[test]
fn listen_replaces_the_shared_memory_options_and_keeps_val_cap() {
    let c = parse(&listening()).unwrap();
    assert_eq!(c.listen.as_ref().map(|l| l.addr.as_str()), Some("127.0.0.1:7011"));
    assert_eq!(c.numbers.val_cap, 4096);
    assert_eq!(c.ns, "membrama");
    for opt in ["--peer", "--slots", "--key-cap", "--epoch", "--spins", "--depth", "--queue-bytes", "--window", "--stall-s", "--reassembly-bytes"] {
        let mut a = listening(); a.push(opt.into()); a.push("1".into());
        let e = parse(&a).unwrap_err();
        assert!(e.contains(opt), "{opt}: {e}");
    }
    let mut a = listening(); let i = a.iter().position(|x| x == "--val-cap").unwrap(); a.remove(i); a.remove(i);
    assert!(parse(&a).unwrap_err().contains("--val-cap"));
}

#[test]
fn listen_takes_the_bridges_transport_options_and_a_public_address_needs_a_secret() {
    let mut a = listening(); a.extend("--tls-dir /t --tls-san a.example --tls-san b.example --secret-file /s --token-file /k".split(' ').map(String::from));
    let l = parse(&a).unwrap().listen.unwrap();
    assert_eq!((l.tls_dir.as_deref(), l.tls_sans.clone(), l.secret_file.as_deref(), l.token_file.as_deref()), (Some("/t"), vec!["a.example".to_string(), "b.example".to_string()], Some("/s"), Some("/k")));
    let mut p = listening(); let i = p.iter().position(|x| x == "--listen").unwrap(); p[i + 1] = "0.0.0.0:7011".into();
    assert!(parse(&p).unwrap_err().contains("--secret-file"));
    let mut q = full(); q.push("--tls-dir".into()); q.push("/t".into());
    assert!(parse(&q).unwrap_err().contains("--listen"), "a TLS option is for --listen");
}

#[test]
fn the_loop_is_for_the_shared_memory_link() {
    let mut a = listening(); a.push("--loop".into());
    assert!(parse(&a).unwrap_err().contains("--loop"));
}
