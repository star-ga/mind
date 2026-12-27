// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Every `match`, its patterns and every construction of a variant, at every place.
//!
//! Such a match ran no arm or the wrong one, and such a value had a wrong or a missing part,
//! without a message. The pass refuses what it can see in the tree; it never guesses a type.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use std::collections::BTreeSet;

use super::{BUILT_IN, Enums, Refusal, place};
use crate::ast::{Literal, MatchArm, Node, Pattern, Span};
use crate::type_checker::constant_arms;

mod construct;
mod names;
mod numbers;
#[cfg(feature = "std-surface")]
mod records;
use construct::values;
use names::reads;

pub(super) use names::Names;
pub(super) use numbers::check as numbers;
#[cfg(feature = "std-surface")]
pub(super) use records::release as record_calls;

/// The checks of one node.
pub(super) fn check(
    enums: &Enums<'_, '_>,
    names: &Names,
    src: &str,
    node: &mut Node,
    out: &mut Vec<Refusal>,
) {
    let mut pass = Pass {
        enums,
        names,
        src,
        out,
    };
    match node {
        Node::Match { arms, span, .. } => pass.one_match(arms, *span),
        Node::Call { callee, args, span } => pass.call(callee, args, *span),
        Node::MethodCall {
            receiver,
            method,
            args,
            span,
        } => {
            if let Node::Lit(Literal::Ident(owner), _) = &**receiver {
                let spelled = format!("{owner}.{method}");
                pass.variant_call(&spelled, args, *span);
            }
        }
        Node::StructLit { name, fields, span } => {
            let given: Vec<&str> = fields.iter().map(|f| f.name.as_str()).collect();
            pass.literal(name, &given, *span);
        }
        // A value `E::V`: no variant with named fields stands without them.
        // `E::V { a, b }` reads as that value with a set behind it.
        Node::Lit(Literal::Ident(name), span) if name.contains("::") => {
            if let Some((owner, variant)) = pass.resolve(name) {
                if let Some((_, own)) = enums
                    .variants(&owner)
                    .and_then(|all| all.get(&variant))
                    .filter(|(_, own)| !own.is_empty())
                {
                    let form = own.join(": value, ");
                    let message = format!(
                        "`{owner}::{variant}` has named fields; write `{owner}::{variant} \
                     {{ {form}: value }}`, also where a field has the name of its value"
                    );
                    pass.refuse(*span, "E2005", message);
                }
            }
        }
        _ => {}
    }
}

struct Pass<'e, 'p, 'a> {
    enums: &'e Enums<'p, 'a>,
    names: &'e Names,
    src: &'e str,
    out: &'e mut Vec<Refusal>,
}

impl Pass<'_, '_, '_> {
    fn refuse(&mut self, span: Span, code: &'static str, message: String) {
        self.out.push((span, code, message));
    }

    /// The enum and the variant of a spelling with an owner that is surely an enum.
    fn resolve(&self, spelled: &str) -> Option<(String, String)> {
        let (owner, variant, named) = self.enums.split(spelled)?;
        self.enums.variants(&owner)?;
        let built_in = BUILT_IN.iter().any(|(e, ..)| *e == owner);
        let local = self.enums.local.contains(&owner);
        let known = named || built_in || local || self.enums.p.is_enum_name(&owner);
        known.then_some((owner, variant))
    }

    /// The number of values and the field names; an unknown variant is refused here.
    fn shape(&mut self, owner: &str, variant: &str, span: Span) -> Option<(usize, Vec<String>)> {
        let shape = self.enums.variants(owner)?.get(variant).cloned();
        if shape.is_none() && !self.enums.imported(owner) {
            let message = format!("unknown variant `{variant}` of enum `{owner}`");
            self.refuse(span, "E2008", message);
        }
        shape
    }

    /// The enum of this file or of the project that has `name` as a variant.
    fn user_owner(&self, name: &str) -> Option<String> {
        let enums = self.enums;
        let mut owners = enums.owners.iter().filter(|(owner, all)| {
            let built_in = BUILT_IN.iter().any(|(e, ..)| e == owner);
            (!built_in || enums.local.contains(*owner))
                && all.as_ref().is_some_and(|all| all.contains_key(name))
        });
        owners.next().map(|(owner, _)| owner.clone())
    }

    fn one_match(&mut self, arms: &mut [MatchArm], span: Span) {
        let last = arms.len().wrapping_sub(1);
        let numbers = (arms.iter()).any(|arm| matches!(arm.pattern, Pattern::Literal(_)));
        for (at, arm) in arms.iter_mut().enumerate() {
            self.braced_none(&mut arm.pattern);
            // An open bare variant name is judged by `coverage` as the last arm, where no arm is a
            // number, and refused by the checker and the lowering before it.
            if let Pattern::Ident(name) = &arm.pattern {
                let variant = self.user_owner(name).is_some();
                // A constant that hides no arm keeps its value: the checker warns of it.
                let kept = self.names.consts.contains(name) && (arm.guard.is_some() || at == last);
                let judged = arm.guard.is_none() && !(numbers && at == last);
                if name != "None" && (variant && judged || !variant && kept) {
                    continue;
                }
            }
            let none = matches!(&arm.pattern, Pattern::Ident(name) if name == "None");
            if none && arm.guard.is_some() {
                self.guarded_none(&mut arm.pattern, arm.span);
            } else {
                self.pattern(&arm.pattern, arm, false);
            }
        }
        self.coverage(arms, span);
    }

    /// A guarded bare `None` took every value; the form with its enum takes `None` only.
    fn guarded_none(&mut self, pattern: &mut Pattern, span: Span) {
        let owner = self.user_owner("None");
        let others = self.enums.owners.iter().filter(|(e, all)| {
            *e != "Option" && all.as_ref().is_some_and(|all| all.contains_key("None"))
        });
        if others.count() > 1 {
            let message = "`None` is a variant of more than one enum; write `E::None`";
            return self.refuse(span, "E2301", message.to_string());
        }
        *pattern = Pattern::EnumVariant {
            path: format!("{}::None", owner.as_deref().unwrap_or("Option")),
            args: Vec::new(),
        };
    }

    fn pattern(&mut self, pattern: &Pattern, arm: &MatchArm, nested: bool) {
        let before = self.out.len();
        match pattern {
            // A part that the arm reads is meant as a binding, and is one.
            Pattern::Ident(name)
                if nested
                    && name != "None"
                    && (reads(&arm.body, name)
                        || arm.guard.as_ref().is_some_and(|g| reads(g, name))) => {}
            Pattern::Ident(name) => self.bare(name, arm.span, nested),
            Pattern::EnumVariant { path, args } => self.parts(path, args.len(), arm.span),
            Pattern::EnumStruct { path, fields } => self.fields(path, fields, arm.span),
            Pattern::Tuple(_) | Pattern::Literal(_) | Pattern::Wildcard => {}
        }
        // What is refused of a part inside another pattern is named where that part stands.
        if nested && self.out.len() > before {
            let at = place::of(&crate::parser::blank_comments(self.src), pattern, arm);
            self.out[before..].iter_mut().for_each(|r| r.0 = at);
        }
        match pattern {
            Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
                parts.iter().for_each(|p| self.pattern(p, arm, true));
            }
            Pattern::EnumStruct { fields, .. } => {
                for (field, part) in fields {
                    // The short form `{ f }` binds the field under its own name.
                    if !matches!(part, Pattern::Ident(name) if name == field) {
                        self.pattern(part, arm, true);
                    }
                }
            }
            _ => {}
        }
    }

    /// A bare name binds any value, also when it is meant as a variant or a constant.
    fn bare(&mut self, name: &str, span: Span, nested: bool) {
        if name.contains(['.', ':']) {
        } else if name == "None" {
            if nested {
                let message = "`None` inside a pattern takes every value; bind the part with a \
                               name and `match` it: `None => ..`, `Some(v) => ..`";
                self.refuse(span, "E2301", message.to_string());
            }
        } else if let Some(owner) = self.user_owner(name) {
            let message = format!(
                "`{name}` is a variant of `{owner}`, and a bare name in a pattern binds every \
                 value; write `{owner}::{name}`"
            );
            self.refuse(span, "E2301", message);
        } else if !nested && self.names.consts.contains(name) {
            // Inside a variant the name is a binding, as the text has it.
            self.refuse(span, "E2301", constant_arms::message(name));
        }
    }

    /// The number of parts of a variant pattern.
    fn parts(&mut self, path: &str, given: usize, span: Span) {
        let counts: Vec<(String, usize)> = if let Some((owner, variant)) = self.resolve(path) {
            let Some(shape) = self.shape(&owner, &variant, span) else {
                return;
            };
            vec![(format!("{owner}::{variant}"), shape.0)]
        } else if self.enums.split(path).is_none() {
            let all = self.enums.owners.iter().filter_map(|(owner, all)| {
                let shape = all.as_ref()?.get(path)?;
                Some((format!("{owner}::{path}"), shape.0))
            });
            all.collect()
        } else {
            return;
        };
        // A name of several enums has no number of parts of its own: the matched value selects
        // the enum, and the check of the types counts it or refuses the name (E2002).
        if counts.len() > 1 && !matches!(path, "Some" | "Ok" | "Err") {
            return;
        }
        // A variant without parts in the pattern takes each of its values.
        let fits = |(key, count): &(String, usize)| *count == given || self.enums.unknown(key);
        if given == 0 || counts.iter().any(fits) {
            return;
        }
        if let Some((key, count)) = counts.first() {
            let form = match count {
                0 => key.clone(),
                _ => format!("{key}({})", values(*count)),
            };
            let message =
                format!("`{key}` has {count} value(s), the pattern has {given}; write `{form}`");
            self.refuse(span, "E2001", message);
        }
    }

    /// The pattern `P { x }` of a struct is judged where its fields are read, not here.
    fn of_struct(&self, path: &str) -> bool {
        let enums = self.enums;
        enums.split(path).is_none() && enums.types.contains(path) && !enums.local.contains(path)
    }

    /// The fields of a pattern with braces.
    fn fields(&mut self, path: &str, fields: &[(String, Pattern)], span: Span) {
        if self.of_struct(path) {
            return;
        }
        let Some((owner, variant)) = self.resolve(path) else {
            return;
        };
        let Some((_, own)) = self.shape(&owner, &variant, span) else {
            return;
        };
        let mut seen = BTreeSet::new();
        for (field, _) in fields {
            let message = if !own.contains(field) {
                format!(
                    "`{owner}::{variant}` has no field `{field}`; its fields are: {}",
                    own.join(", ")
                )
            } else if !seen.insert(field) {
                format!("field `{field}` of `{owner}::{variant}` is named twice; name it once")
            } else {
                continue;
            };
            self.refuse(span, "E2008", message);
        }
    }

    /// The text of the type checker, where it does not look: a variant without an open arm.
    fn coverage(&mut self, arms: &[MatchArm], span: Span) {
        let (mut named, mut covered) = (BTreeSet::new(), BTreeSet::new());
        let mut owners = Vec::new();
        let mut open = false;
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
        let enums = self.enums;
        let first = match owners.first() {
            Some(owner) => match enums.variants(owner) {
                Some(all) => Some((owner, all)),
                None => return,
            },
            None => None,
        };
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
            .any(|(_, all)| all.keys().all(|v| covered.contains(v)))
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
            });
        if seen {
            return;
        }
        let missing: Vec<String> = all
            .keys()
            .filter(|v| !covered.contains(*v))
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
