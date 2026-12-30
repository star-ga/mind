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

use std::sync::atomic::{AtomicU64, Ordering};

use super::Severity;

/// A count, never cleared: it is read before a compile and after it, so each thread is seen.
static GIVEN: AtomicU64 = AtomicU64::new(0);

/// A warning about what the build makes is given.
pub(crate) fn note() {
    GIVEN.fetch_add(1, Ordering::SeqCst);
}

/// Print a warning that is a plain line, and count it.
pub(crate) fn say(line: &str) {
    note();
    eprintln!("{line}");
}

/// The warnings counted in this process so far.
pub(crate) fn given() -> u64 {
    GIVEN.load(Ordering::SeqCst)
}

/// The name of the severity of a diagnostic that is rendered. A warning is counted.
pub(super) fn seen(severity: Severity) -> &'static str {
    if severity == Severity::Warning {
        note();
    }
    severity.as_str()
}
