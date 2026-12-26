// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Whether the arms of a `match` take every value of an enum.

use std::collections::BTreeSet;

use super::{TypeErrSpan, enum_variants_of, split_enum_variant_path};
use crate::ast::{Literal, MatchArm, Pattern, Span};

/// Check a `match`'s arms for exhaustiveness over a sum/enum type.
///
/// Returns `Err` only when the match is provably non-exhaustive on an enum:
///   * no arm is a catch-all (`_` wildcard or a bare `Ident` binding), AND
///   * every non-catch-all arm is an `EnumVariant` of a SINGLE known enum, AND
///   * the covered variants are a strict subset of that enum's full variant set.
///
/// Anything outside that shape is accepted (returns `Ok`): integer / float /
/// bool / string literal matches (which can't be exhaustive without a wildcard
/// and legitimately rely on a `_` arm — and main.mind's 51 tag-matches are all
/// of this kind), matches mixing variants of different enums, matches whose
/// enum isn't in the registry, and matches that already include a catch-all.
/// This keeps the check sound and false-positive-free on the existing corpus.
///
/// Two forms are refused beside it. A `match` without an arm takes no value. And a number arm beside
/// variant arms covers the variant at its place, no other value: the enum is judged as a whole.
pub(super) fn check(arms: &[MatchArm], span: Span) -> Result<(), TypeErrSpan> {
    if arms.is_empty() {
        let msg = "non-exhaustive `match`: it has no arm, so no value is taken; write an arm for \
                   each value, or `_ => ..`";
        return Err(TypeErrSpan {
            msg: msg.to_string(),
            span,
        });
    }
    // An UNGUARDED wildcard or bare-ident arm makes any match exhaustive. A
    // GUARDED irrefutable arm (`_ if g`, `x if g`) does NOT: its guard can fail,
    // leaving the value uncovered (the Rust rule; pattern-guards W1.5a / drift
    // #131). So a guarded arm never satisfies exhaustiveness.
    let has_catch_all = arms
        .iter()
        .any(|a| a.guard.is_none() && matches!(a.pattern, Pattern::Wildcard | Pattern::Ident(_)));
    if has_catch_all {
        return Ok(());
    }
    // Collect the enum name + covered variants from the EnumVariant arms. If
    // any arm is not an EnumVariant (e.g. a literal), this is not a pure-enum
    // match and exhaustiveness is not enforced here.
    let mut enum_name: Option<String> = None;
    let mut covered: BTreeSet<String> = BTreeSet::new();
    let mut places: Vec<i64> = Vec::new();
    let mut last_span = Span::new(0, 0);
    for arm in arms {
        last_span = arm.span;
        match &arm.pattern {
            Pattern::EnumVariant { path, .. } => {
                let Some((e, v)) = split_enum_variant_path(path) else {
                    return Ok(());
                };
                match &enum_name {
                    None => enum_name = Some(e),
                    // Variants of two different enums in one match -> not a
                    // single-enum exhaustiveness question; defer.
                    Some(existing) if *existing != e => return Ok(()),
                    _ => {}
                }
                // A GUARDED variant arm does NOT cover its variant — the guard
                // can fail, leaving that variant unmatched (drift #131). Only an
                // unguarded variant arm marks the variant covered.
                if arm.guard.is_none() {
                    covered.insert(v);
                }
            }
            Pattern::Literal(Literal::Int(place)) => {
                places.extend(arm.guard.is_none().then_some(*place));
            }
            // Any other pattern -> not enforced.
            _ => return Ok(()),
        }
    }
    let Some(enum_name) = enum_name else {
        // No arms at all, or no enum arms — nothing to check.
        return Ok(());
    };
    // Only enforce when the enum is actually declared (registry hit); an
    // unknown enum name means we can't know the full variant set, so defer.
    let Some(all_variants) = enum_variants_of(&enum_name) else {
        return Ok(());
    };
    let missing: Vec<String> = all_variants
        .iter()
        .zip(0..)
        .filter(|(v, place)| !covered.contains(*v) && !places.contains(place))
        .map(|(v, _)| v.clone())
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(TypeErrSpan {
        msg: format!(
            "non-exhaustive `match` on enum `{enum_name}`: missing variant(s) {}; \
             add the missing arm(s) or a wildcard `_` arm",
            missing
                .iter()
                .map(|v| format!("`{enum_name}::{v}`"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        span: last_span,
    })
}
