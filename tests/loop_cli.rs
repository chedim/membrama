//! The loop's numbers on the command line: `--loop` turns the loop on and then every number is required (the owner's, no default).
use membrama::brain::{BrainConfig, Start};
use membrama::cli::parse;

fn base() -> Vec<String> {
    "--peer membrama --ns membrama --model /m/qwen3.gguf --n-ctx 2048 --slots 256 --key-cap 128 --val-cap 4096 --epoch 1 --spins 1000000 --depth 32 --bank-cap 2000000000"
        .split(' ').map(String::from).collect()
}
fn with_loop(skip: Option<&str>) -> Vec<String> {
    let mut a = base();
    for (o, v) in [("--loop-delta-cap", "40"), ("--loop-max-new", "512"), ("--loop-max-rounds", "6"), ("--loop-ask-ms", "250"), ("--loop-start", "head")] {
        if Some(o) != skip { a.push(o.into()); a.push(v.into()); }
    }
    a.push("--loop".into());
    a
}

#[test]
fn without_the_flag_there_is_no_loop() {
    assert_eq!(parse(&base()).unwrap().brain, None);
}

#[test]
fn the_flag_turns_the_loop_on_with_the_owners_numbers() {
    assert_eq!(parse(&with_loop(None)).unwrap().brain, Some(BrainConfig { delta_cap: 40, max_new: 512, max_rounds: 6, ask_every_ms: 250, start: Start::Head, history: false, history_window: 0, history_state: None, dataset: None }));
}

fn with_history(window: &str) -> Vec<String> {
    let mut a = with_loop(None);
    a.push("--loop-history".into());
    a.push("--loop-history-window".into());
    a.push(window.into());
    a
}

#[test]
fn history_is_off_unless_asked_and_the_flag_turns_it_on() {
    assert!(!parse(&with_loop(None)).unwrap().brain.unwrap().history);
    let b = parse(&with_history("3")).unwrap().brain.unwrap();
    assert!(b.history);
    assert_eq!(b.history_window, 3);
}

#[test]
fn history_requires_its_window_and_a_window_without_history_is_refused() {
    // --loop-history without --loop-history-window: the window is the owner's number, no default
    let mut a = with_loop(None);
    a.push("--loop-history".into());
    assert!(parse(&a).unwrap_err().contains("--loop-history-window"));
    // a window of 0 is meaningless
    assert!(parse(&with_history("0")).unwrap_err().contains("at least 1"));
    // --loop-history-window without --loop-history is refused, not ignored
    let mut b = with_loop(None);
    b.extend(["--loop-history-window".to_string(), "3".to_string()]);
    assert!(parse(&b).unwrap_err().contains("--loop-history"));
}

#[test]
fn history_can_save_its_window_to_a_state_file() {
    let mut a = with_history("4");
    a.extend(["--loop-state".to_string(), "/tmp/m.state".to_string()]);
    assert_eq!(parse(&a).unwrap().brain.unwrap().history_state.as_deref(), Some("/tmp/m.state"));
}

#[test]
fn loop_history_without_the_flag_is_refused_not_ignored() {
    let mut a = base();
    a.push("--loop-history".into());
    assert!(parse(&a).unwrap_err().contains("--loop"));
}

#[test]
fn every_loop_number_is_required_and_the_error_names_it() {
    for o in ["--loop-delta-cap", "--loop-max-new", "--loop-max-rounds", "--loop-ask-ms", "--loop-start"] {
        let e = parse(&with_loop(Some(o))).unwrap_err();
        assert!(e.contains(o) && e.contains("no default"), "{o}: {e}");
    }
}

#[test]
fn the_start_is_head_or_beginning_and_nothing_else() {
    let mut a = with_loop(None);
    let i = a.iter().position(|x| x == "head").unwrap();
    a[i] = "beginning".into();
    assert_eq!(parse(&a).unwrap().brain.unwrap().start, Start::Beginning);
    a[i] = "yesterday".into();
    assert!(parse(&a).unwrap_err().contains("--loop-start"));
}

#[test]
fn loop_numbers_without_the_flag_are_refused_not_ignored() {
    let mut a = base();
    a.extend(["--loop-delta-cap".to_string(), "40".to_string()]);
    assert!(parse(&a).unwrap_err().contains("--loop"));
}

#[test]
fn the_dataset_path_is_optional_and_parsed() {
    assert_eq!(parse(&with_loop(None)).unwrap().brain.unwrap().dataset, None);
    let mut a = with_loop(None);
    a.extend(["--loop-dataset".into(), "/tmp/d.jsonl".into()]);
    assert_eq!(parse(&a).unwrap().brain.unwrap().dataset.as_deref(), Some("/tmp/d.jsonl"));
}
