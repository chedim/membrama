//! The command line of `membrama serve`: every number is required (the owner's, no default), an unknown option or a bad number is refused and named.
use membrama::cli::{parse, Config};
use graphlink_shm::v2::V2Params;

fn full() -> Vec<String> {
    "--peer membrama --ns membrama --model /m/qwen3.gguf --n-ctx 2048 --bank-cap 2000000000 --max-banks 1 --queue-bytes 1048576 --window 64 --stall-s 60 --reassembly-bytes 1048576 --die-with-parent"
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
        bank_cap: 2_000_000_000, max_banks: 1, die_with_parent: true, token_file: None, lora: None, lora_scale: 1.0, brain: None, v2: V2Params { queue_bytes: 1_048_576, window: 64, stall_s: 60.0, reassembly_bytes: 1_048_576 },
    }));
}

#[test]
fn every_number_is_required_and_the_error_names_it() {
    for opt in ["--peer", "--ns", "--model", "--n-ctx", "--bank-cap", "--queue-bytes", "--window", "--stall-s", "--reassembly-bytes"] {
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
fn the_four_numbers_of_v2_must_be_positive() {
    for k in ["--queue-bytes", "--window", "--stall-s", "--reassembly-bytes"] {
        for bad in ["0", "-1", "lots"] {
            let mut a = full();
            let i = a.iter().position(|v| v == k).unwrap();
            a[i + 1] = bad.into();
            assert!(parse(&a).unwrap_err().contains(k), "{k} {bad}");
        }
    }
}

#[test]
fn the_cell_table_options_and_the_tcp_listener_are_gone() {
    for opt in ["--slots", "--key-cap", "--val-cap", "--epoch", "--spins", "--depth", "--listen", "--tls-dir", "--tls-san", "--secret-file"] {
        let mut a = full(); a.push(opt.into()); a.push("1".into());
        let e = parse(&a).unwrap_err();
        assert!(e.contains("unknown option") && e.contains(opt), "{opt}: {e}");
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
