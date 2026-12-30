// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The known name that is closest to a misspelled one, for a "did you mean" hint.

use super::TypeEnv;

/// Levenshtein edit distance between two identifiers (for "did you mean" hints).
fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        curr[0] = i;
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

/// The nearest of `known` to `name` within a small edit distance: the smallest distance, and of
/// two equal ones the first name in the order of the letters, so the order of `known` has no part.
pub(super) fn nearest<'a>(name: &str, known: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let length = name.chars().count();
    let max_dist = (length / 2).clamp(1, 2);
    // The distance is never below the difference of the lengths. A name has no more letters than
    // bytes, and as many when it is ASCII: most names of a large program go here unread.
    let letters = |known: &str| match known.is_ascii() {
        true => known.len(),
        false => known.chars().count(),
    };
    let long = known.filter(|known| known.len() + max_dist >= length);
    let near = long.filter(|known| letters(known).abs_diff(length) <= max_dist);
    let at = near.map(|known| (levenshtein(name, known), known));
    at.filter(|(d, _)| (1..=max_dist).contains(d))
        .min()
        .map(|(_, known)| known)
}

/// The nearest name of `env`.
pub(super) fn closest_identifier(name: &str, env: &TypeEnv) -> Option<String> {
    nearest(name, env.keys().map(String::as_str)).map(str::to_string)
}
