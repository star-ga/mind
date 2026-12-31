// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The comparisons of the fixtures side by side. One after the other they took 39 minutes with a
//! compiler that is not optimized. The rows keep the order of the fixtures, so the report is the same.

use super::Outcome;
use std::{
    path::{Path, PathBuf},
    sync::Mutex,
    sync::atomic::{AtomicUsize, Ordering},
};

/// More workers than this wait for the disk and not for a processor.
const MOST: usize = 8;

/// The outcome of `run` for each fixture. A panic of one worker is a panic of the test.
pub(super) fn outcomes(
    fixtures: &[PathBuf],
    run: impl Fn(&Path) -> Outcome + Sync,
) -> Vec<(PathBuf, Outcome)> {
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(MOST));
    let next = AtomicUsize::new(0);
    let found: Vec<_> = fixtures.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(fixture) = fixtures.get(at) else {
                        return;
                    };
                    let outcome = run(fixture);
                    *found[at].lock().expect("one worker for each row") = Some(outcome);
                }
            });
        }
    });
    let outcome = |slot: Mutex<Option<Outcome>>| {
        let slot = slot.into_inner().expect("no worker is left");
        slot.expect("each fixture has an outcome")
    };
    let found = found.into_iter().map(outcome);
    fixtures.iter().cloned().zip(found).collect()
}

#[test]
fn each_fixture_keeps_its_own_outcome_and_its_place() {
    let fixtures: Vec<_> = (0..500).map(|n| PathBuf::from(n.to_string())).collect();
    let calls = AtomicUsize::new(0);
    let rows = outcomes(&fixtures, |path| {
        calls.fetch_add(1, Ordering::Relaxed);
        let reason = path.display().to_string();
        Outcome::RustOnly { reason }
    });
    assert_eq!(calls.into_inner(), fixtures.len(), "each one once");
    assert!(rows.iter().map(|(path, _)| path).eq(&fixtures), "the order");
    for (path, outcome) in &rows {
        let own = path.display().to_string();
        assert!(matches!(outcome, Outcome::RustOnly { reason } if *reason == own));
    }
}
