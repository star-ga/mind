// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Whether the compiler gave a warning about the program. A build that gave one writes no cache
//! object, so that the next build compiles again and gives the warning again.
//!
//! A warning that a diagnostic renders is counted here by itself. One that is printed as a plain
//! line, or that a run says only one time, calls [`note`]. A warning that each run prints before
//! the cache is read needs no count.
// Rust today; the MIND replacement is the diagnostics of the self-hosted checker.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::Severity;

thread_local! {
    /// The count of the run that this thread works for, never cleared: it is read before a compile
    /// and after it. A thread starts with a count of its own, so two runs in one process do not see
    /// the warnings of each other. A thread that a run starts takes the count of it ([`of_this_run`]).
    static GIVEN: RefCell<Arc<AtomicU64>> = RefCell::default();
}

/// A warning about what the build makes is given.
pub(crate) fn note() {
    GIVEN.with_borrow(|given| given.fetch_add(1, Ordering::SeqCst));
}

/// `work` for a thread that this run starts: a warning there counts for this run.
#[cfg(any(feature = "std-surface", test))]
pub(crate) fn of_this_run<R>(work: impl FnOnce() -> R) -> impl FnOnce() -> R {
    let given = GIVEN.with_borrow(Arc::clone);
    move || {
        GIVEN.set(given);
        work()
    }
}

/// Print a warning that is a plain line, and count it.
pub(crate) fn say(line: &str) {
    note();
    eprintln!("{line}");
}

/// The warnings counted in this run so far.
pub(crate) fn given() -> u64 {
    GIVEN.with_borrow(|given| given.load(Ordering::SeqCst))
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
    use super::{given, note, of_this_run};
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
