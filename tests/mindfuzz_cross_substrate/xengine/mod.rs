// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Cross-engine differential legs of the determinism fuzzer (lane B1).
//!
//! The fuzzer already ran each generated program through the MLIR build (the
//! `--emit-shared` `.so`, oracle 2) and the mic@3 VM (oracle 3). This module adds
//! the other three engines, so every generated program runs on FIVE engines and
//! each result is compared with the one in-test reference (`eval_program`):
//!
//!   1. native ELF   — `mindc build --backend native`, run as a process.
//!   2. MLIR build   — oracle 2 of the fuzzer (counted here, checked there).
//!   3. mic@3 VM     — oracle 3 of the fuzzer (counted here, checked there).
//!   4. IR interpreter — `eval::ir_interp`, on the straight-line subset only: the
//!      preview interpreter models no `If`, `While`, `Call` or `Return`.
//!   5. `mindc test` evaluator — a `#[test]` per probe asserting `f(p) == ref`.
//!
//! A sixth leg, the pure-MIND oracle `libmindc_mind.so`, is NOT run: no built
//! artifact is committed and building one is a build step, which this lane may
//! not add. Its rows are listed as NOT_HIT in `known_divergence.tsv`.
//!
//! A program an engine refuses by name (native exit 3) or cannot express counts
//! as not-applicable for THAT engine and is tallied, never hidden. A divergence
//! is collected, staged, and fails the run after the report is printed.

use std::collections::BTreeMap;
use std::path::Path;

mod eval_legs;
mod known;
mod proc_legs;

pub const ENGINES: [&str; 5] = [
    "native-elf",
    "mlir-build",
    "mic3-vm",
    "ir-interp",
    "mindc-test",
];
pub const NATIVE: usize = 0;
pub const MLIR: usize = 1;
pub const VM: usize = 2;
pub const IR: usize = 3;
pub const TEST: usize = 4;

/// What one engine did for one program at one probe input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Out {
    /// The engine returned this value.
    Val(i64),
    /// The engine ran and the `f(p) == ref` assertion held (no value is shown).
    Ok,
    /// The process was killed by this signal (a hardware trap).
    Sig(i32),
    /// The process exited with this nonzero status.
    Exit(i32),
    /// An in-process engine panicked.
    Panic,
    /// The engine reported an error, or its result was not usable.
    Err(String),
    /// The engine refused the program by name (native exit 3).
    Refused(String),
    /// The engine does not apply to this program or host.
    Na(String),
}

impl Out {
    /// The short token pinned in `known_divergence.tsv`.
    pub fn token(&self) -> String {
        match self {
            Out::Val(v) => format!("v:{v}"),
            Out::Ok => "ok".to_string(),
            Out::Sig(s) => format!("sig:{s}"),
            Out::Exit(c) => format!("exit:{c}"),
            Out::Panic => "panic".to_string(),
            Out::Err(_) => "err".to_string(),
            Out::Refused(_) => "refused".to_string(),
            Out::Na(_) => "na".to_string(),
        }
    }

    /// The token plus the engine's own words, for the log.
    pub fn detail(&self) -> String {
        match self {
            Out::Err(m) | Out::Refused(m) | Out::Na(m) => format!("{}({m})", self.token()),
            other => other.token(),
        }
    }

    fn not_applicable(&self) -> bool {
        matches!(self, Out::Refused(_) | Out::Na(_))
    }
}

/// A MIND integer literal that parses on every path (a negative one is spelled
/// as a subtraction, so no engine depends on its unary minus).
pub fn lit(v: i64) -> String {
    if v < 0 {
        format!("(0 - {})", v.unsigned_abs())
    } else {
        v.to_string()
    }
}

/// Per-engine counts over one run.
#[derive(Default)]
pub struct Tally {
    ran: [usize; 5],
    not_applicable: [usize; 5],
    why: BTreeMap<String, usize>,
    divergences: Vec<String>,
}

impl Tally {
    fn record(&mut self, engine: usize, outs: &[Out]) {
        if outs.iter().all(Out::not_applicable) {
            self.not_applicable[engine] += 1;
            let first = outs.first().map_or(String::new(), Out::detail);
            *self
                .why
                .entry(format!("{}: {first}", ENGINES[engine]))
                .or_insert(0) += 1;
        } else {
            self.ran[engine] += 1;
        }
    }
}

/// The first probe where `outs` differs from `want`, or nothing when the engine
/// did not apply to the program at all.
fn first_divergence(outs: &[Out], want: &[Out], probes: &[i64]) -> Option<String> {
    let applies = !outs.iter().all(Out::not_applicable);
    probes
        .iter()
        .zip(outs)
        .zip(want)
        .find(|((_, o), w)| applies && o != w)
        .map(|((p, o), w)| format!("f({p}): engine={} reference={}", o.detail(), w.detail()))
}

/// Run the three NEW legs on one generated program and compare each with the
/// reference. The MLIR build and the mic@3 VM were compared by the caller just
/// before this call, so they are counted here.
pub fn check_program(
    t: &mut Tally,
    bin: &Path,
    dir: &Path,
    idx: usize,
    prog: &crate::Program,
    src: &str,
    expected: &[i64],
) {
    let probes = crate::PROBE_INPUTS;
    let want: Vec<Out> = expected.iter().map(|&v| Out::Val(v)).collect();
    let refs: Vec<Option<i64>> = expected.iter().map(|&v| Some(v)).collect();
    let work = dir.join(format!("x{idx:03}"));
    std::fs::create_dir_all(&work).unwrap_or_else(|e| panic!("create {}: {e}", work.display()));
    t.ran[MLIR] += 1;
    t.ran[VM] += 1;
    let legs = [
        (
            NATIVE,
            proc_legs::run_driver(bin, proc_legs::NATIVE_BACKEND, &work, src, probes),
        ),
        (IR, eval_legs::ir_interp(prog, probes)),
        (
            TEST,
            eval_legs::mindc_test(bin, &work, "prog", src, probes, &refs),
        ),
    ];
    for (engine, outs) in &legs {
        t.record(*engine, outs);
        if let Some(o) = outs.first().filter(|o| o.not_applicable()) {
            println!(
                "xengine:   PROG {idx:03} {} {}",
                ENGINES[*engine],
                o.detail()
            );
        }
        let found = first_divergence(outs, &want, probes);
        let repro = found.as_ref().map(|d| {
            crate::stage_reproducer(
                idx,
                &format!("CROSS-ENGINE DIVERGENCE ({}): {d}", ENGINES[*engine]),
                src,
            )
        });
        if let (Some(d), Some(r)) = (found, repro) {
            t.divergences.push(format!(
                "PROG {idx} (seed 0x{:08X}): engine {} disagrees with the in-test reference.\n  \
                 {d}\n  reproducer staged at {}\n--- source ---\n{src}",
                crate::FUZZ_SEED,
                ENGINES[*engine],
                r.display()
            ));
        }
    }
}

/// Print the engine report, then fail on any divergence or any engine that did
/// not run at all.
pub fn finish(t: &Tally, iters: usize, known_summary: &str) {
    println!(
        "\nxengine: engines={} programs={iters} (program count = MINDFUZZ_ITERS, default {})",
        ENGINES.len(),
        crate::mindfuzz_corpus_floor::DEFAULT_ITERS
    );
    for (e, name) in ENGINES.iter().enumerate() {
        println!(
            "xengine:   {name:<11} programs_run={:<4} not_applicable={}",
            t.ran[e], t.not_applicable[e]
        );
    }
    for (why, n) in &t.why {
        println!("xengine:   not applicable x{n}: {why}");
    }
    println!("{known_summary}");
    println!(
        "xengine: divergences={} (every one is staged and listed below)",
        t.divergences.len()
    );
    assert!(
        t.divergences.is_empty(),
        "MIND-Fuzz cross-engine: {} unexplained divergence(s):\n{}",
        t.divergences.len(),
        t.divergences.join("\n")
    );
    for (e, name) in ENGINES.iter().enumerate() {
        let host_runs_it = e != NATIVE || cfg!(target_arch = "x86_64");
        assert!(
            !host_runs_it || t.ran[e] > 0,
            "engine {name} ran 0 of {iters} programs: a leg that ran nothing proves nothing \
             (native-ELF is x86_64 only; every other engine runs on every host)"
        );
    }
}

pub use known::check_all as check_known_rows;
