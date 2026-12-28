// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Whether the arms of a `match` on an enum take every variant, where the type checker does not look.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use std::collections::BTreeSet;

use super::super::Variants;
use super::Pass;
use crate::ast::{Literal, MatchArm, Pattern, Span};

impl Pass<'_, '_, '_> {
    /// The text of the type checker, where it does not look: a variant without an open arm.
    pub(super) fn coverage(&mut self, arms: &[MatchArm], span: Span) {
        let (mut named, mut covered) = (BTreeSet::new(), BTreeSet::new());
        let mut owners = Vec::new();
        let mut open = false;
        let mut numbers = BTreeSet::new();
        for arm in arms {
            let spelled = match &arm.pattern {
                Pattern::EnumStruct { path, .. } if self.of_struct(path) => return,
                Pattern::EnumVariant { path, .. } | Pattern::EnumStruct { path, .. } => path,
                Pattern::Ident(name) if name == "None" || self.enums.is_variant(name) => name,
                Pattern::Ident(_) | Pattern::Wildcard if arm.guard.is_none() => {
                    open = true;
                    continue;
                }
                _ if arm.guard.is_some() => continue,
                // It takes the variant at its place, no other value.
                Pattern::Literal(Literal::Int(number)) => {
                    numbers.insert(*number);
                    continue;
                }
                _ => return,
            };
            let variant = match self.enums.split(spelled) {
                Some((owner, variant, _)) => {
                    owners.push(owner);
                    variant
                }
                None => spelled.clone(),
            };
            if arm.guard.is_none() {
                covered.insert(variant.clone());
            }
            named.insert(variant);
        }
        // Numbers beside a bare name: the name can be the one of a constant.
        if owners.is_empty() && !numbers.is_empty() {
            return;
        }
        let enums = self.enums;
        let takes = |owner: &str, variant: &String| {
            covered.contains(variant)
                || (enums.place(owner, variant)).is_some_and(|place| numbers.contains(&place))
        };
        let first = match owners.first() {
            Some(owner) => match enums.variants(owner) {
                Some(all) => Some((owner, all)),
                None => return,
            },
            None => None,
        };
        // The type check refuses a number for an enum with values or with numbers of its own.
        let placed = |(owner, all): (&String, &Variants)| {
            (all.keys()).all(|variant| enums.place(owner, variant).is_some())
        };
        if !numbers.is_empty() && !first.is_some_and(placed) {
            return;
        }
        if let Some((owner, all)) = first {
            let other = owners
                .iter()
                .find(|o| enums.variants(o).is_some_and(|v| v != all));
            if let Some(other) = other {
                let message = format!(
                    "the arms of this `match` name variants of `{owner}` and of `{other}`; name \
                     the variants of one enum"
                );
                return self.refuse(span, "E2008", message);
            }
        }
        if let Some((owner, all)) = first {
            if let Some(declared) = self.names.typed.get(&span.start()) {
                let other = enums.variants(declared).is_some_and(|own| own != all);
                if other && !enums.meant(declared, owner) {
                    let message = format!(
                        "the value of this `match` is a `{declared}` and the arms name variants of \
                 `{owner}`; name the variants of `{declared}`"
                    );
                    return self.refuse(span, "E2008", message);
                }
            }
        }
        if open || named.is_empty() {
            return;
        }
        let mut candidates: Vec<_> = enums
            .owners
            .iter()
            .filter_map(|(owner, all)| Some((owner, all.as_ref()?)))
            .filter(|(_, all)| first.is_none_or(|(_, own)| own == *all))
            .filter(|(_, all)| named.iter().all(|v| all.contains_key(v)))
            .collect();
        candidates.sort_by_key(|(owner, _)| !enums.local.contains(*owner));
        if candidates
            .iter()
            .any(|(owner, all)| all.keys().all(|v| takes(owner, v)))
        {
            return;
        }
        let Some(&(found, all)) = candidates.first() else {
            return;
        };
        let owner = first.map_or(found, |(owner, _)| owner);
        // The type checker reports this shape itself.
        let seen = self.names.tails.contains(&span.start())
            && enums.local.contains(owner)
            && !owner.contains("::")
            && arms.iter().all(|arm| {
                matches!(&arm.pattern, Pattern::EnumVariant { path, .. } if path.contains("::"))
                    || matches!(&arm.pattern, Pattern::Literal(_))
            });
        if seen {
            return;
        }
        let missing: Vec<String> = all
            .keys()
            .filter(|v| !takes(owner, v))
            .map(|v| format!("`{owner}::{v}`"))
            .collect();
        let message = format!(
            "non-exhaustive `match` on enum `{owner}`: missing variant(s) {}; add the missing \
             arm(s) or a wildcard `_` arm",
            missing.join(", ")
        );
        self.refuse(span, "match::non_exhaustive", message);
    }
}
