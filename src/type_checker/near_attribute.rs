// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warning `unknown_attribute`: an attribute that is a misspelling of a known one has no
//! effect.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::{Pretty, diag_from_span, nerve_walk};
use crate::ast::{Attribute, Module, Node};
use crate::diagnostics::{Severity, UNKNOWN_ATTRIBUTE_CODE};

/// The attributes that the compiler reads.
const ATTRIBUTES: [&str; 8] = [
    "bimap",
    "collapse",
    "protection",
    "raw_memory",
    "reap_threshold",
    "repr",
    "target",
    "test",
];

/// Is `a` one letter or one swap of neighbors away from `b`?
fn near(a: &[u8], b: &[u8]) -> bool {
    let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let (a, b) = (&a[same..], &b[same..]);
    let rest = |s: &[u8], n: usize| s.get(n..).map(<[u8]>::to_vec);
    a != b
        && (rest(a, 1).is_some_and(|a| a == b)
            || rest(b, 1).is_some_and(|b| a == b)
            || rest(a, 1).is_some_and(|a| Some(a) == rest(b, 1))
            || a.len() >= 2 && b.len() >= 2 && [a[1], a[0]] == b[..2] && a[2..] == b[2..])
}

pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errors: &mut Vec<Pretty>) {
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            let attrs = match node {
                Node::FnDef(function, _) => &function.attrs,
                Node::For { attrs, .. }
                | Node::StructDef { attrs, .. }
                | Node::EnumDef { attrs, .. }
                | Node::TypeAlias { attrs, .. }
                | Node::Const { attrs, .. }
                | Node::ExternConst { attrs, .. } => attrs,
                _ => return,
            };
            // Each at its own place: two at one item are two warnings.
            for attribute in attrs {
                let Some((name, meant)) = misspelled(attribute) else {
                    continue;
                };
                let words = format!("unknown attribute `#[{name}]`: write `#[{meant}]`");
                let code = UNKNOWN_ATTRIBUTE_CODE;
                let mut warning = diag_from_span(src, file, words, attribute.span, code);
                warning.severity = Severity::Warning;
                errors.push(warning);
            }
        });
    }
}

/// The name of `attribute` and the known one that it is a misspelling of.
fn misspelled(attribute: &Attribute) -> Option<(&str, &'static str)> {
    let name = attribute.name.as_str();
    if ATTRIBUTES.contains(&name) {
        return None;
    }
    let mut known = ATTRIBUTES.into_iter();
    let meant = known.find(|known| near(name.as_bytes(), known.as_bytes()))?;
    Some((name, meant))
}
