// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The objects of the std modules that a build links, made side by side. std.detmath alone gives ten
//! of them, and each one asks three tools. The link takes them in the order of their modules, and an
//! error is the one of the first module in that order, as if they were made one after the other.
//
// Rust today; the MIND replacement is the build driver of the self-hosted compiler.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use anyhow::{Error, Result, anyhow};

use crate::eval::mlir_build::{self, BuildOptions, BuildTools};
use crate::mlir::nobuiltin::{install_namespace, installed_namespace};

/// The most objects that are made at one time, also on a machine with more processors.
const MOST: usize = 8;

/// One module, lowered, and the place of its object.
pub(crate) struct Part {
    pub(crate) module: &'static str,
    pub(crate) mlir: String,
    pub(crate) object: PathBuf,
}

impl Part {
    fn build(&self, tools: &BuildTools, target_triple: Option<&str>) -> Result<()> {
        let options = BuildOptions {
            preset: mlir_build::preset_for_mlir(&self.mlir),
            emit_mlir_file: None,
            emit_llvm_file: None,
            emit_obj_file: Some(&self.object),
            emit_shared: None,
            opt_pipeline: None,
            target_triple,
        };
        let built = mlir_build::build_all(&self.mlir, tools, &options);
        built.map_err(|e| anyhow!("substrate object build for {}: {e}", self.module))?;
        Ok(())
    }
}

/// The objects of `parts` in their order, each one finished by `finish`. The parts end where the
/// module behind them has the error `lowered`, which counts when none of them has one.
pub(crate) fn objects(
    parts: Vec<Part>,
    lowered: Result<()>,
    tools: &BuildTools,
    target_triple: Option<&str>,
    finish: impl Fn(&Part) -> Result<()> + Sync,
) -> Result<Vec<PathBuf>> {
    let processors = std::thread::available_parallelism().map_or(1, |n| n.get());
    let make = |at: usize| {
        parts[at].build(tools, target_triple)?;
        finish(&parts[at])
    };
    side_by_side(parts.len(), processors.min(MOST), |_| {}, make)?;
    lowered?;
    Ok(parts.into_iter().map(|part| part.object).collect())
}

/// Run `make` for each number below `count`, at most `threads` at one time. The numbers are taken in
/// their order. None starts behind a failed one, and one in front of it still does, so the error is
/// the first one in that order. No `make` runs any more when this returns. A further thread has the
/// symbol namespace of this one. `taken` hears each number before it starts: a test stops a thread there.
fn side_by_side(
    count: usize,
    threads: usize,
    taken: impl Fn(usize) + Sync,
    make: impl Fn(usize) -> Result<()> + Sync,
) -> Result<()> {
    let next = AtomicUsize::new(0);
    let failed: Mutex<Option<(usize, Error)>> = Mutex::new(None);
    let lock = || failed.lock().unwrap_or_else(PoisonError::into_inner);
    let work = || {
        loop {
            let at = next.fetch_add(1, Ordering::Relaxed);
            taken(at);
            if at >= count || lock().as_ref().is_some_and(|(first, _)| *first < at) {
                break;
            }
            if let Err(error) = make(at) {
                let mut first = lock();
                if first.as_ref().is_none_or(|(other, _)| at < *other) {
                    *first = Some((at, error));
                }
            }
        }
    };
    let names = installed_namespace();
    let further = || {
        let _names = names.clone().map(install_namespace);
        work();
    };
    std::thread::scope(|scope| {
        for _ in 1..threads.min(count) {
            // Without a further thread the others do its work.
            if std::thread::Builder::new()
                .spawn_scoped(scope, further)
                .is_err()
            {
                break;
            }
        }
        work();
    });
    let failed = failed.into_inner().unwrap_or_else(PoisonError::into_inner);
    failed.map_or(Ok(()), |(_, error)| Err(error))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Condvar;
    use std::time::Duration;

    #[test]
    fn each_number_runs_one_time_and_no_more_than_the_threads_at_once() {
        for threads in [0, 1, 3, 8, 40] {
            let (runs, now, most) = (
                Mutex::new(Vec::new()),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
            );
            let make = |at| {
                most.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(2));
                now.fetch_sub(1, Ordering::SeqCst);
                runs.lock().expect("the runs").push(at);
                Ok(())
            };
            side_by_side(20, threads, |_| {}, make).expect("no error");
            let mut runs = runs.into_inner().expect("the runs");
            runs.sort_unstable();
            assert_eq!(runs, (0..20).collect::<Vec<_>>());
            assert!(most.into_inner() <= threads.max(1), "{threads} threads");
        }
    }

    /// Something that has happened. No clock: the limit ends a test whose second thread never came.
    #[derive(Default)]
    struct Signal(Mutex<bool>, Condvar);

    impl Signal {
        fn give(&self) {
            *self.0.lock().expect("the signal") = true;
            self.1.notify_all();
        }

        fn wait(&self) {
            let given = self.0.lock().expect("the signal");
            let limit = Duration::from_secs(120);
            let end = self.1.wait_timeout_while(given, limit, |given| !*given);
            assert!(!end.expect("the signal").1.timed_out(), "no second thread");
        }
    }

    /// The error of 30 parts on two threads, and the parts that started. Part 1 fails, or part 0, or both
    /// (`fails`). `late` is the one of the two that goes on when the error of the other one is known, which
    /// is when the thread of that one takes its next number, 2. It waits before it starts, or in its work.
    fn two_parts(fails: [bool; 2], late: usize, before: bool) -> (String, Vec<usize>) {
        let (known, begun, started) = (Signal::default(), Signal::default(), Mutex::default());
        let taken = |at| match at {
            2 => known.give(),
            _ if at == late && before => {
                begun.give();
                known.wait();
            }
            _ => {}
        };
        let make = |at| {
            Vec::push(&mut started.lock().expect("the parts"), at);
            match at {
                0 | 1 if at != late => begun.wait(),
                0 | 1 if !before => {
                    begun.give();
                    known.wait();
                }
                _ => {}
            }
            match fails.get(at) {
                Some(true) => Err(anyhow!("part {at}")),
                _ => Ok(()),
            }
        };
        let error = side_by_side(30, 2, taken, make).expect_err("an error");
        let mut started = started.into_inner().expect("the parts");
        started.sort_unstable();
        (error.to_string(), started)
    }

    /// The error is the one of the first failed part, whichever error is known first, and no part starts
    /// behind it. A signal gives each order of the two threads, so a loaded machine changes nothing.
    // Mutants: a known error stops a part in front of it (red: the first line); each part starts; the error
    // that comes last counts; the error that is known first counts.
    #[test]
    fn the_error_is_the_first_one_in_the_order_and_no_part_starts_behind_it() {
        let both = |error: &str| (error.to_string(), vec![0, 1]);
        assert_eq!(two_parts([true, true], 0, true), both("part 0"), "taken");
        assert_eq!(two_parts([true, true], 0, false), both("part 0"), "running");
        assert_eq!(two_parts([true, true], 1, false), both("part 0"), "behind");
        assert_eq!(two_parts([false, true], 0, false), both("part 1"), "right");
        assert_eq!(two_parts([true, false], 1, false), both("part 0"), "behind");
    }

    #[test]
    fn all_work_has_ended_behind_an_error() {
        for threads in [1, 2, 8] {
            let (started, ended) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let make = |at| {
                started.fetch_add(1, Ordering::SeqCst);
                std::thread::yield_now();
                ended.fetch_add(1, Ordering::SeqCst);
                match at {
                    3 | 4 => Err(anyhow!("part {at}")),
                    _ => Ok(()),
                }
            };
            let error = side_by_side(30, threads, |_| {}, make).expect_err("an error");
            assert_eq!(error.to_string(), "part 3", "{threads} threads");
            let started = started.into_inner();
            assert_eq!(started, ended.into_inner());
            assert!(threads > 1 || started == 4, "{started} started");
        }
    }

    #[test]
    fn each_thread_has_the_names_of_the_caller() {
        let names = std::collections::BTreeSet::from(["main".to_string()]);
        for names in [None, Some(names)] {
            let _names = names.clone().map(install_namespace);
            let make = |_| {
                std::thread::sleep(Duration::from_millis(2));
                assert_eq!(installed_namespace(), names);
                Ok(())
            };
            side_by_side(16, 8, |_| {}, make).expect("no error");
            assert_eq!(installed_namespace(), names, "the caller keeps its own");
        }
    }

    #[test]
    fn no_part_is_no_error() {
        side_by_side(0, 8, |_| {}, |_| Err(anyhow!("none"))).expect("nothing to do");
    }
}
