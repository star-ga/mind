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

/// The letters that stand in `name`, each as one of 64 bits.
fn bits_of(name: &str) -> u64 {
    name.chars()
        .fold(0, |bits, letter| bits | 1 << (u32::from(letter) % 64))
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
    // One edit takes one letter away and brings one: two bits at the most.
    let own = bits_of(name);
    let near = near.filter(|known| (bits_of(known) ^ own).count_ones() as usize <= 2 * max_dist);
    let at = near.map(|known| (levenshtein(name, known), known));
    at.filter(|(d, _)| (1..=max_dist).contains(d))
        .min()
        .map(|(_, known)| known)
}

/// The nearest name of `env`.
pub(super) fn closest_identifier(name: &str, env: &TypeEnv) -> Option<String> {
    nearest(name, env.keys().map(String::as_str)).map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::{levenshtein, nearest};

    /// No name that a look at its length and its letters leaves out is the nearest one.
    // Mutant: `bits_of` takes a name with one bit of difference for each edit.
    #[test]
    fn the_nearest_name_is_that_of_a_look_at_all_names() {
        let letters: Vec<char> = "abcxyz_019éß".chars().collect();
        let mut state = 7u64;
        let mut next = |below: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize % below
        };
        let mut name = |longest: usize| -> String {
            let length = 1 + next(longest);
            (0..length).map(|_| letters[next(letters.len())]).collect()
        };
        let known: Vec<String> = (0..400).map(|_| name(6)).collect();
        let (mut found, mut none) = (0, 0);
        for _ in 0..600 {
            let asked = name(7);
            let limit = (asked.chars().count() / 2).clamp(1, 2);
            let all = known.iter().map(|k| (levenshtein(&asked, k), k.as_str()));
            let near = all.filter(|(d, _)| (1..=limit).contains(d));
            let want = near.min().map(|(_, k)| k);
            assert_eq!(
                nearest(&asked, known.iter().map(String::as_str)),
                want,
                "{asked}"
            );
            *if want.is_some() {
                &mut found
            } else {
                &mut none
            } += 1;
        }
        assert!(found > 50 && none > 50, "{found} found, {none} not");
    }
}
