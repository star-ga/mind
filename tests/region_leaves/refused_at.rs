// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The refusal of a value that leaves its `region`, at the line where it leaves.

use crate::common::project_parity::{assert_refused, check};

/// `mindc check` and the build refuse `main` with `safety::region_escape`; the check names the one
/// line of `main` that holds `marker`. `wanted` is what the program gives once it is lowered.
pub fn assert_leaves_refused(stem: &str, main: &str, marker: &str, wanted: i64) {
    let lines: Vec<usize> = (1..)
        .zip(main.lines())
        .filter(|(_, text)| text.contains(marker))
        .map(|(line, _)| line)
        .collect();
    assert_eq!(lines.len(), 1, "{stem}: one line holds {marker:?}\n{main}");
    let place = format!("main.mind:{}:", lines[0]);
    let (status, log) = check(stem, main, &[]);
    assert_eq!(status, 1, "{stem}: refused (wanted later: {wanted})\n{log}");
    assert!(
        log.lines()
            .any(|l| l.contains(&place) && l.contains("safety::region_escape")),
        "{stem}: safety::region_escape at {place} (wanted later: {wanted})\n{log}"
    );
    assert_refused(stem, main, &[], &["safety::region_escape"]);
}
