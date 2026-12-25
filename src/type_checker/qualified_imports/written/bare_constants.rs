// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare name in a pattern that is a constant of an imported module.
//!
//! The parser knows no other module, so it reads the name as a new binding, and the arm takes
//! each value. Where the name is the whole pattern, the arm does not use it and a later arm can
//! never run, a binding was not meant: the arm is refused, as the parser refuses the same pattern
//! with a constant of the file. Else a binding can be meant, and the program stays as it is. It
//! gets a warning where the name hides an arm, or is the whole pattern and is not used.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use std::collections::BTreeSet;

use super::super::{Member, PATTERN_BINDS_CODE, PATTERN_CODE, constant_message};
use super::{Written, report};
use crate::ast::{Literal, MatchArm, Node, Pattern};
use crate::diagnostics::{Diagnostic, Severity};
use crate::type_checker::diag_from_span;
use crate::type_checker::nerve_walk::{any, walk};

/// Refuse, or warn of, each arm of `item` that has the name of an imported constant.
pub(super) fn check(
    file: &Written,
    item: &Node,
    src: &str,
    path: Option<&str>,
    errors: &mut Vec<Diagnostic>,
) {
    let locals = locals(item);
    walk(item, &mut |node| {
        let Node::Match { arms, .. } = node else {
            return;
        };
        for (at, arm) in arms.iter().enumerate() {
            // A guarded arm takes not each value, so it hides no arm.
            let mut later = arms[at + 1..].iter();
            let hides = arm.guard.is_none() && later.any(|l| covers(&arm.pattern, &l.pattern));
            // A variant of the matched enum is that variant, not a constant of an import.
            if arm.guard.is_none() && file.variant_beside(&arm.pattern, arms) {
                continue;
            }
            let Some(name) = constant(file, &locals, arm, &arm.pattern, false) else {
                continue;
            };
            let whole = matches!(arm.pattern, Pattern::Ident(_));
            let used = uses(&arm.body, name) || arm.guard.iter().any(|guard| uses(guard, name));
            if !hides && (used || !whole) {
                continue;
            }
            let text = constant_message(name, hides);
            let mut found = diag_from_span(src, path, text, arm.span, PATTERN_CODE);
            if !(hides && whole && !used) {
                found.code = PATTERN_BINDS_CODE;
                found.severity = Severity::Warning;
                let other = "; if a binding is meant, give it another name";
                found.message.push_str(other);
            }
            report(found, errors);
        }
    });
}

/// The names that `item` binds with a parameter, a `let` or a loop: there the bare name is not
/// the constant.
fn locals(item: &Node) -> BTreeSet<&str> {
    let mut out = BTreeSet::new();
    walk(item, &mut |node| match node {
        Node::FnDef(f, _) => out.extend(f.params.iter().map(|p| p.name.as_str())),
        Node::Let { name, .. } => {
            out.insert(name.as_str());
        }
        Node::LetTuple { names, .. } => out.extend(names.iter().map(String::as_str)),
        Node::For { var, .. } | Node::ForEach { var, .. } => {
            out.insert(var.as_str());
        }
        _ => {}
    });
    out
}

/// The first name of `pattern` that is a constant of an import and that nothing uses as a binding.
fn constant<'p>(
    file: &Written,
    locals: &BTreeSet<&str>,
    arm: &MatchArm,
    pattern: &'p Pattern,
    nested: bool,
) -> Option<&'p str> {
    match pattern {
        Pattern::Ident(name) => {
            // A part that the arm uses is meant as a binding, as for a constant of the file.
            let bound = nested && uses(&arm.body, name);
            (!bound && file.imported_constant(name, locals)).then_some(name.as_str())
        }
        Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => parts
            .iter()
            .find_map(|part| constant(file, locals, arm, part, true)),
        Pattern::EnumStruct { fields, .. } => fields.iter().find_map(|(field, part)| {
            // The short form `{ f }` binds the field under its own name.
            let short = matches!(part, Pattern::Ident(name) if name == field);
            (!short)
                .then(|| constant(file, locals, arm, part, true))
                .flatten()
        }),
        Pattern::Literal(_) | Pattern::Wildcard => None,
    }
}

/// Does `body` read or assign `name`?
fn uses(body: &Node, name: &str) -> bool {
    any(body, &|node| match node {
        Node::Lit(Literal::Ident(read), _) => read == name,
        Node::Assign { name: target, .. } => target == name,
        _ => false,
    })
}

/// Does `first` take each value that `later` takes? `false` where the patterns alone do not say.
fn covers(first: &Pattern, later: &Pattern) -> bool {
    match (first, later) {
        (Pattern::Wildcard, _) => true,
        (Pattern::Ident(name), _) => name != "None" && !name.contains(['.', ':']),
        // A tuple has one shape: a tuple of names takes each value.
        (Pattern::Tuple(parts), Pattern::Wildcard | Pattern::Ident(_)) => {
            parts.iter().all(|part| covers(part, &Pattern::Wildcard))
        }
        (Pattern::Tuple(a), Pattern::Tuple(b)) => all_cover(a, b),
        (Pattern::EnumVariant { path: p, args: a }, Pattern::EnumVariant { path: q, args: b }) => {
            p == q && all_cover(a, b)
        }
        (
            Pattern::EnumStruct { path: p, fields: a },
            Pattern::EnumStruct { path: q, fields: b },
        ) => {
            let takes = |(field, part): &(String, Pattern)| {
                let other = b.iter().find(|(name, _)| name == field);
                covers(part, other.map_or(&Pattern::Wildcard, |(_, other)| other))
            };
            p == q && a.iter().all(takes)
        }
        (Pattern::Literal(a), Pattern::Literal(b)) => a == b,
        _ => false,
    }
}

fn all_cover(first: &[Pattern], later: &[Pattern]) -> bool {
    first.len() == later.len() && first.iter().zip(later).all(|(a, b)| covers(a, b))
}

impl Written {
    /// Is `pattern` a variant of an enum of the file, and does another of `arms` name a variant
    /// with parts of that enum? Then the `match` is one on that enum.
    fn variant_beside(&self, pattern: &Pattern, arms: &[MatchArm]) -> bool {
        let Pattern::Ident(name) = pattern else {
            return false;
        };
        arms.iter().any(|other| {
            let path = match &other.pattern {
                Pattern::EnumVariant { path, args } if !args.is_empty() => path,
                Pattern::EnumStruct { path, fields } if !fields.is_empty() => path,
                _ => return false,
            };
            let (owner, variant) = match path.rsplit_once("::") {
                Some((owner, variant)) => (Some(owner), variant),
                None => (None, path.as_str()),
            };
            self.variants.iter().any(|(declared, held)| {
                held == variant
                    && owner.is_none_or(|owner| owner == declared)
                    && self.variants.contains(&(declared.clone(), name.clone()))
            })
        })
    }

    /// Is the bare `name` a constant that an import of the file gives, with no declaration or
    /// binding of this file in its place?
    fn imported_constant(&self, name: &str, locals: &BTreeSet<&str>) -> bool {
        let own = |kind: Member| self.own.contains(&(name.to_string(), kind));
        !name.contains(['.', ':'])
            && name != "None"
            && !locals.contains(name)
            && !self.constants.contains(name)
            && !own(Member::Function)
            && !own(Member::Type)
            && self
                .imports
                .keys()
                .any(|import| self.has(import, name, Member::Constant))
    }
}
