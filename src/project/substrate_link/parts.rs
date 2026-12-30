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
    side_by_side(parts.len(), processors.min(MOST), |at| {
        parts[at].build(tools, target_triple)?;
        finish(&parts[at])
    })?;
    lowered?;
    Ok(parts.into_iter().map(|part| part.object).collect())
}

/// Run `make` for each number below `count`, at most `threads` at one time. The numbers start in
/// their order, and none starts behind a failed one, so the error is the first one in that order.
/// No `make` runs any more when this returns. A further thread has the symbol namespace of this one.
fn side_by_side(
    count: usize,
    threads: usize,
    make: impl Fn(usize) -> Result<()> + Sync,
) -> Result<()> {
    let next = AtomicUsize::new(0);
    let failed: Mutex<Option<(usize, Error)>> = Mutex::new(None);
    let lock = || failed.lock().unwrap_or_else(PoisonError::into_inner);
    let work = || {
        loop {
            let at = next.fetch_add(1, Ordering::Relaxed);
            if at >= count || lock().is_some() {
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
    use std::time::Duration;

    #[test]
    fn each_number_runs_one_time_and_no_more_than_the_threads_at_once() {
        for threads in [0, 1, 3, 8, 40] {
            let (runs, now, most) = (
                Mutex::new(Vec::new()),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
            );
            side_by_side(20, threads, |at| {
                most.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(2));
                now.fetch_sub(1, Ordering::SeqCst);
                runs.lock().expect("the runs").push(at);
                Ok(())
            })
            .expect("no error");
            let mut runs = runs.into_inner().expect("the runs");
            runs.sort_unstable();
            assert_eq!(runs, (0..20).collect::<Vec<_>>());
            assert!(most.into_inner() <= threads.max(1), "{threads} threads");
        }
    }

    #[test]
    fn the_error_is_the_first_one_in_the_order_and_all_work_has_ended() {
        for threads in [1, 2, 8] {
            let (started, ended) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let error = side_by_side(30, threads, |at| {
                started.fetch_add(1, Ordering::SeqCst);
                // The later one of two errors comes first.
                std::thread::sleep(Duration::from_millis(if at == 3 { 30 } else { 1 }));
                ended.fetch_add(1, Ordering::SeqCst);
                match at {
                    3 | 4 => Err(anyhow!("part {at}")),
                    _ => Ok(()),
                }
            });
            assert_eq!(error.expect_err("an error").to_string(), "part 3");
            let started = started.into_inner();
            assert_eq!(started, ended.into_inner());
            assert!(started < 30, "{started} started behind an error");
        }
    }

    #[test]
    fn each_thread_has_the_names_of_the_caller() {
        let names = std::collections::BTreeSet::from(["main".to_string()]);
        for names in [None, Some(names)] {
            let _names = names.clone().map(install_namespace);
            side_by_side(16, 8, |_| {
                std::thread::sleep(Duration::from_millis(2));
                assert_eq!(installed_namespace(), names);
                Ok(())
            })
            .expect("no error");
            assert_eq!(installed_namespace(), names, "the caller keeps its own");
        }
    }

    #[test]
    fn no_part_is_no_error() {
        side_by_side(0, 8, |_| Err(anyhow!("none"))).expect("nothing to do");
    }
}
