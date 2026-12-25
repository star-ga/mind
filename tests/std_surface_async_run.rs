// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `std.async` as a program sees it, built and run on MLIR: a `then` leaves the
//! sender that it starts from as it was, `into_receiver` makes the handle that
//! `recv_value` reads, and the trace hash of a replay scheduler is the hash of
//! the event values alone. Each program returns the number of its first wrong
//! check, or the value named by its test.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

#[path = "common/blocker_support.rs"]
mod blocker_support;
mod common;

use blocker_support::{build_project, output_text};
use std::process::Command;

fn assert_exit(source: &str, name: &str, wanted: i32) {
    let (build, _dir, artifact) = build_project(source, name);
    assert!(build.status.success(), "{}", output_text(&build));
    let run = Command::new(&artifact).output().expect("run");
    assert_eq!(run.status.code(), Some(wanted), "{}", output_text(&run));
}

/// Two `then` on one handle: the second one does not reach the first.
const FORK: &str = r#"
import std.async;
fn main() -> i64 {
    let s = sync_scheduler();
    let a = then(submit(s, 10), 1);
    let b = then(a, 2);
    let c = then(a, 5);
    if run(s, a) != 11 {
        return 1;
    }
    if run(s, c) != 16 {
        return 2;
    }
    return run(s, b);
}
"#;

/// The same after five `then`, so the delta array has grown before the fork.
const FORK_AFTER_GROWTH: &str = r#"
import std.async;
fn main() -> i64 {
    let s = sync_scheduler();
    let mut a: i64 = submit(s, 10);
    let mut i: i64 = 0;
    while i < 5 {
        a = then(a, 1);
        i = i + 1;
    }
    let b = then(a, 100);
    let c = then(a, 2);
    let d = then(b, 7);
    let e = then(b, 9);
    if run(s, b) != 115 {
        return 1;
    }
    if run(s, c) != 17 {
        return 2;
    }
    if run(s, d) != 122 {
        return 3;
    }
    if run(s, e) != 124 {
        return 4;
    }
    return run(s, a);
}
"#;

const FORK_OF_A_FORK: &str = r#"
import std.async;
fn main() -> i64 {
    let s = sync_scheduler();
    let a = then(submit(s, 1), 2);
    let b = then(a, 4);
    let c = then(a, 8);
    let d = then(b, 16);
    let e = then(b, 32);
    let f = then(c, 64);
    let g = then(c, 100);
    if run(s, a) != 3 {
        return 1;
    }
    if run(s, b) != 7 {
        return 2;
    }
    if run(s, c) != 11 {
        return 3;
    }
    if run(s, d) != 23 {
        return 4;
    }
    if run(s, e) != 39 {
        return 5;
    }
    if run(s, f) != 75 {
        return 6;
    }
    return run(s, g);
}
"#;

/// A long chain on one handle at a time appends in place. A copy of the array
/// at each `then` would take far more memory than a machine has.
const LONG_CHAIN: &str = r#"
import std.async;
fn main() -> i64 {
    let s = replay_scheduler();
    let mut a: i64 = submit(s, 0);
    let mut i: i64 = 0;
    while i < 200000 {
        a = then(a, 1);
        i = i + 1;
    }
    return run(s, a) - 199900;
}
"#;

const RECEIVER: &str = r#"
import std.async;
fn main() -> i64 {
    let s = sync_scheduler();
    return recv_value(into_receiver(s, then(submit(s, 7), 30)));
}
"#;

/// A program's own `run` and `into_receiver` keep their meaning, and the
/// module's `into_receiver` still calls the module's `run`.
const OWN_RUN: &str = r#"
import std.async;
fn run(a: i64, b: i64) -> i64 {
    return 99;
}
fn main() -> i64 {
    let s = sync_scheduler();
    return recv_value(into_receiver(s, submit(s, 7)));
}
"#;

const OWN_PRODUCER: &str = r#"
import std.async;
fn into_receiver(a: i64) -> i64 {
    return a + 11;
}
fn main() -> i64 {
    let s = sync_scheduler();
    return into_receiver(run(s, submit(s, 1)));
}
"#;

#[test]
fn a_second_then_leaves_the_first_sender() {
    assert_exit(FORK, "fork", 13);
}

#[test]
fn a_fork_after_the_array_grew() {
    assert_exit(FORK_AFTER_GROWTH, "grown", 15);
}

#[test]
fn a_fork_of_a_fork() {
    assert_exit(FORK_OF_A_FORK, "forkfork", 111);
}

#[test]
fn a_long_chain_stays_in_place() {
    assert_exit(LONG_CHAIN, "long", 100);
}

#[test]
fn into_receiver_makes_the_handle_of_recv_value() {
    assert_exit(RECEIVER, "receiver", 37);
}

#[test]
fn own_names_of_a_program_stay() {
    assert_exit(OWN_RUN, "own_run", 7);
    assert_exit(OWN_PRODUCER, "own_producer", 12);
}

/// The hash of `std/async.mind` over an event log, as a MIND expression.
fn hash_of(events: &[i64]) -> String {
    let start: i64 = -3_750_763_034_362_895_579;
    let hash = events
        .iter()
        .fold(start, |h, e| (h ^ e).wrapping_mul(1_099_511_628_211));
    if hash < 0 {
        format!("(0 - {})", hash.unsigned_abs())
    } else {
        hash.to_string()
    }
}

/// A chain without a fork: its events and so its hash are those of the values.
#[test]
fn the_trace_hash_of_a_chain() {
    let source = format!(
        r#"
import std.async;
fn main() -> i64 {{
    let s = replay_scheduler();
    let a = then(then(then(then(then(submit(s, 7), 3), 4), 5), 6), 8);
    if run(s, a) != 33 {{
        return 1;
    }}
    if trace_hash(s) != {} {{
        return 2;
    }}
    return 0;
}}
"#,
        hash_of(&[7, 3, 4, 5, 6, 8])
    );
    assert_exit(&source, "chain_hash", 0);
}

/// Each branch of a fork records its own events, and `into_receiver` records
/// what `run` records.
#[test]
fn the_trace_hash_of_a_fork() {
    let source = format!(
        r#"
import std.async;
fn main() -> i64 {{
    let s = replay_scheduler();
    let a = then(submit(s, 10), 1);
    let b = then(a, 2);
    let c = then(a, 5);
    if run(s, b) + recv_value(into_receiver(s, c)) != 29 {{
        return 1;
    }}
    if trace_hash(s) != {} {{
        return 2;
    }}
    return 0;
}}
"#,
        hash_of(&[10, 1, 2, 10, 1, 5])
    );
    assert_exit(&source, "fork_hash", 0);
}
