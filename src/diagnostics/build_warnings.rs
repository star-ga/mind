// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warnings that the compiler gave about the program. A build keeps their words with its cache
//! object, so that the next build gives them again without a compile.
//!
//! A warning that a diagnostic renders is counted here by itself. One that is printed as a plain
//! line calls [`say`]. A place that counts with [`note`] and prints by itself keeps no words: such
//! a build writes no object, and the next one compiles again and gives the warning again. A warning
//! that each run prints before the cache is read needs no count.
// Rust today; the MIND replacement is the diagnostics of the self-hosted checker.

use std::cell::RefCell;
use std::sync::{Arc, Mutex, PoisonError};

use super::{Diagnostic, DiagnosticEmitter, DiagnosticFormat, Severity};

/// What a run said, never cleared: it is read before a compile and after it.
#[derive(Default)]
struct Run {
    /// Its warnings.
    given: u64,
    /// The warnings of `given` whose words are in `said`.
    kept: u64,
    said: Vec<String>,
}

/// A point of a run ([`mark`]).
pub(crate) struct Mark {
    given: u64,
    kept: u64,
    said: usize,
}

thread_local! {
    /// The run that this thread works for. A thread starts with a run of its own, so two runs in one
    /// process do not see the warnings of each other. A thread that a run starts takes the run of it
    /// ([`of_this_run`]).
    static RUN: RefCell<Arc<Mutex<Run>>> = RefCell::default();
}

fn with_run<R>(ask: impl FnOnce(&mut Run) -> R) -> R {
    RUN.with_borrow(|run| ask(&mut run.lock().unwrap_or_else(PoisonError::into_inner)))
}

/// A warning about what the build makes is given.
pub(crate) fn note() {
    with_run(|run| run.given += 1);
}

/// Print `words`, those of a warning that is counted, and keep them.
pub(crate) fn print(words: String) {
    with_run(|run| {
        eprint!("{words}");
        run.kept += 1;
        run.said.push(words);
    });
}

/// A warning that is counted and not printed a second time. Without its words in this run an
/// earlier run of the process said it, so this one does not have them all.
pub(crate) fn again(words: &str) {
    with_run(|run| run.kept += u64::from(run.said.iter().any(|said| said == words)));
}

pub(crate) fn mark() -> Mark {
    with_run(|run| Mark {
        given: run.given,
        kept: run.kept,
        said: run.said.len(),
    })
}

/// The words of all warnings since `mark`, or `None` when those of one are missing.
pub(crate) fn said_since(mark: &Mark) -> Option<Vec<String>> {
    with_run(|run| {
        let all = run.given - mark.given == run.kept - mark.kept;
        all.then(|| run.said[mark.said..].to_vec())
    })
}

/// `work` for a thread that this run starts: a warning there counts for this run.
#[cfg(any(feature = "std-surface", test))]
pub(crate) fn of_this_run<R>(work: impl FnOnce() -> R) -> impl FnOnce() -> R {
    let run = RUN.with_borrow(Arc::clone);
    move || {
        RUN.set(run);
        work()
    }
}

/// Print a warning that is a plain line, and count it.
pub(crate) fn say(line: &str) {
    note();
    print(format!("{line}\n"));
}

/// The warnings counted in this run so far.
#[cfg(any(feature = "std-surface", test))]
pub(crate) fn given() -> u64 {
    with_run(|run| run.given)
}

impl DiagnosticEmitter {
    pub fn emit_all(&self, diags: &[Diagnostic], source: Option<&str>) {
        for diag in diags {
            let words = self.words(diag, source);
            match diag.severity {
                Severity::Warning => print(words),
                Severity::Error => eprint!("{words}"),
            }
        }
    }

    /// What [`Self::emit`] writes. A warning is counted, and its words are to be kept.
    pub(crate) fn words(&self, diag: &Diagnostic, source: Option<&str>) -> String {
        if self.format == DiagnosticFormat::Json {
            seen(diag.severity);
        }
        let mut words = Vec::new();
        self.emit(diag, source, &mut words);
        String::from_utf8_lossy(&words).into_owned()
    }
}

/// The name of the severity of a diagnostic that is rendered. A warning is counted.
pub(super) fn seen(severity: Severity) -> &'static str {
    if severity == Severity::Warning {
        note();
    }
    severity.as_str()
}

#[cfg(test)]
mod tests {
    use super::{again, given, mark, note, of_this_run, said_since, say};
    use std::collections::BTreeSet;

    #[test]
    fn a_warning_counts_for_the_run_that_started_its_thread() {
        let before = given();
        std::thread::scope(|scope| {
            scope.spawn(of_this_run(note));
        });
        assert_eq!(given(), before + 1, "a thread of this run");
        std::thread::scope(|scope| {
            scope.spawn(note);
        });
        assert_eq!(given(), before + 1, "a thread of another run");
    }

    #[test]
    fn the_words_are_there_only_when_each_warning_has_its_own() {
        say("before");
        let start = mark();
        assert_eq!(
            said_since(&start),
            Some(vec![]),
            "a build without a warning"
        );
        std::thread::scope(|scope| {
            scope.spawn(of_this_run(|| say("one")));
        });
        say("two");
        note();
        again("one\n");
        note();
        again("before\n");
        let both = vec!["one\n".to_string(), "two\n".to_string()];
        assert_eq!(said_since(&start), Some(both));
        note();
        again("of another run\n");
        assert_eq!(said_since(&start), None, "one is counted without its words");
        assert_eq!(said_since(&mark()), Some(vec![]));
    }

    /// Each file that starts a thread. A thread that can warn is wrapped in `of_this_run`; the work of
    /// the others gives no warning about a program that is built. A new file is judged here first.
    #[test]
    fn each_thread_of_the_compiler_is_known() {
        const WRAPPED: [&str; 2] = [
            "build/native_bridge/oracle_note.rs",
            "project/single_file_scope/world_reach.rs",
        ];
        const SILENT: [&str; 12] = [
            "build/cache/compiler_identity.rs",
            "build/native_bridge/child.rs",
            "build/native_bridge/early.rs",
            "deps/git_cmd.rs",
            "eval/mlir_build_overlap.rs",
            "eval/mlir_build_pipe.rs",
            "eval/mlir_build_proc.rs",
            "eval/mlir_run.rs",
            "parser/limits.rs",
            "project/build_lock/lock_file.rs",
            "project/substrate_link/parts.rs",
            "test/worker.rs",
        ];
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let (mut folders, mut found, mut wrapped) =
            (vec![root.clone()], BTreeSet::new(), BTreeSet::new());
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(folder).expect("src").flatten() {
                let path = entry.path();
                let name = path.strip_prefix(&root).expect("below src");
                let name = name.to_string_lossy().replace('\\', "/");
                if path.is_dir() {
                    folders.push(path);
                } else if name == "test/worker.rs"
                    || (name.ends_with(".rs") && !name.contains("test"))
                {
                    let text = std::fs::read_to_string(&path).expect("a source");
                    let text = text.split("#[cfg(test)]\nmod ").next().unwrap_or_default();
                    if ["thread::spawn", "thread::scope", "thread::Builder"]
                        .iter()
                        .any(|start| text.contains(start))
                    {
                        found.insert(name.clone());
                    }
                    if text.contains("of_this_run(") {
                        wrapped.insert(name);
                    }
                }
            }
        }
        wrapped.remove("diagnostics/build_warnings.rs");
        let known = |names: &[&str]| names.iter().map(|name| name.to_string()).collect();
        assert_eq!(wrapped, known(&WRAPPED));
        let all: BTreeSet<String> = known(&[&WRAPPED[..], &SILENT[..]].concat());
        assert_eq!(found, all);
    }
}
