// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Type aliases, payload-free enums and `match` on their qualified variants,
//! admitted only for a compiler carrying the `nbtyen01` mark (seat ruling row
//! 183, sections 2.3 and 4.1).
//!
//! The bridge first proves that each owner-bearing name has ONE declaration in
//! the image (`src/build/native_scope/owner_names.rs`), so the one bare-name
//! table here is exact for every owner. An alias has exactly the type of its
//! resolved target (alias of an alias allowed), and that target must be one the
//! marked compiler lowers under an alias: `i64` or `bool`. The compiler refuses
//! a float alias (`alias_resolve_idx`, state 4), so `f64` stays
//! `lane.type.named`; a narrow target keeps its own key. An enum value travels
//! as its tag word (`ent_resolve` in examples/mindc_mind/main.mind): a `Ty::I64`.
//! Without the mark nothing is installed and every old refusal stands.
//!
//! MIND replacement: the key-25 rule family of
//! examples/mindc_mind/nb_lane_types.mind is the authority; this is its mirror.

use super::names;
use super::types::{Check, LaneProfileRejection, Ty, reject, unify};
use crate::ast::{MatchArm, Node, Pattern, TypeAnn};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

/// The image's top-level aliases (name -> target) and payload-free enums.
#[derive(Default)]
struct TypeNames {
    aliases: BTreeMap<String, TypeAnn>,
    enums: BTreeMap<String, Vec<String>>,
}

thread_local! {
    static NAMES: RefCell<Option<Rc<TypeNames>>> = const { RefCell::new(None) };
}

/// Restores the table that was installed before it, when dropped.
pub struct TypeNamesGuard(Option<Rc<TypeNames>>);

impl Drop for TypeNamesGuard {
    fn drop(&mut self) {
        NAMES.with(|n| *n.borrow_mut() = self.0.take());
    }
}

/// Install the table of `items` for the lane check of one image, when the
/// compiler is `marked`. Unmarked: no table, so the profile keeps its old keys.
pub fn install_type_names(items: &[Node], marked: bool) -> TypeNamesGuard {
    let table = marked.then(|| {
        let mut t = TypeNames::default();
        for item in items {
            match item {
                Node::TypeAlias { name, target, .. } => {
                    t.aliases.insert(name.clone(), target.clone());
                }
                Node::EnumDef { name, variants, .. } => {
                    let names = variants.iter().map(|v| v.name.clone()).collect();
                    t.enums.insert(name.clone(), names);
                }
                _ => {}
            }
        }
        Rc::new(t)
    });
    TypeNamesGuard(NAMES.with(|n| n.replace(table)))
}

fn table() -> Option<Rc<TypeNames>> {
    NAMES.with(|n| n.borrow().clone())
}

/// The type of a named type under the installed table: `None` when no table is
/// installed or the name is neither an alias nor an enum of the image.
pub(super) fn named(name: &str) -> Option<Check<Ty>> {
    let t = table()?;
    if t.enums.contains_key(name) {
        return Some(Ok(Ty::I64));
    }
    let mut target = t.aliases.get(name)?;
    // A chain longer than the table has a cycle.
    for _ in 0..=t.aliases.len() {
        match target {
            TypeAnn::Named(next) if t.aliases.contains_key(next) => target = &t.aliases[next],
            TypeAnn::Named(next) if t.enums.contains_key(next) => break,
            _ => {
                return Some(match names::scalar_named(target) {
                    Ok(Ty::I64) => Ok(Ty::I64),
                    Ok(Ty::Bool) => Ok(Ty::Bool),
                    Ok(_) => reject("lane.type.named"),
                    Err(r) => Err(r),
                });
            }
        }
    }
    Some(reject("lane.type.named"))
}

/// `(enum, variant)` of a qualified variant spelling (`E::V`; the parser reads
/// `E.V` as `E::V`) of an enum in the installed table.
fn variant(path: &str) -> Option<(String, String)> {
    let (e, v) = path.split_once("::")?;
    let t = table()?;
    t.enums
        .get(e)
        .filter(|vs| vs.iter().any(|x| x == v))
        .map(|_| (e.to_string(), v.to_string()))
}

/// The value type of a qualified variant read as a value: its tag word.
pub(super) fn variant_value(path: &str) -> Option<Ty> {
    variant(path).map(|_| Ty::I64)
}

/// A top-level alias or enum declaration under the installed table: `None` for
/// any other item or without a table. An enum is payload-free, with no explicit
/// discriminant and no attribute: the marked compiler numbers variants from 0
/// and ignores `= N`, so an explicit value would be read as another one.
pub(super) fn declaration(node: &Node) -> Option<Check<()>> {
    table()?;
    match node {
        Node::TypeAlias { name, .. } => Some(named(name)?.map(|_| ())),
        Node::EnumDef {
            variants, attrs, ..
        } => {
            let plain = variants.iter().all(|v| {
                v.payload.is_empty()
                    && v.field_names.is_empty()
                    && v.paired.is_none()
                    && v.paired_raw.is_none()
            });
            Some(if plain && attrs.is_empty() {
                Ok(())
            } else {
                reject("lane.source.enum")
            })
        }
        _ => None,
    }
}

/// A `match` under the installed table: `None` without one. The scrutinee is a
/// value, each arm a qualified variant of ONE enum or `_`, with no guard and no
/// binding; `walk` types one node (scrutinee or arm body, each in a fresh scope).
pub(super) fn match_type(
    scrutinee: &Node,
    arms: &[MatchArm],
    walk: &mut dyn FnMut(&Node) -> Check<Ty>,
) -> Option<Check<Ty>> {
    table()?;
    Some((|| {
        let mut owner: Option<String> = None;
        for arm in arms {
            let named = match (&arm.pattern, &arm.guard) {
                (Pattern::Wildcard, None) => None,
                (Pattern::EnumVariant { path, args }, None) if args.is_empty() => {
                    Some(variant(path).ok_or_else(match_refusal)?.0)
                }
                _ => return reject("lane.source.match"),
            };
            if let Some(e) = named {
                if owner.get_or_insert_with(|| e.clone()) != &e {
                    return reject("lane.source.match");
                }
            }
        }
        if owner.is_none() || super::types::value(walk(scrutinee)?) != Ty::I64 {
            return reject("lane.source.match");
        }
        let mut result: Option<Ty> = None;
        for arm in arms {
            let ty = walk(&arm.body).map_err(|r| r.located(arm.body.span().start()))?;
            result = Some(match result {
                None => ty,
                Some(_) if ty == Ty::Unit => Ty::Unit,
                Some(Ty::Unit) => Ty::Unit,
                Some(prev) => unify(prev, ty)?,
            });
        }
        Ok(result.unwrap_or(Ty::Unit))
    })())
}

fn match_refusal() -> LaneProfileRejection {
    LaneProfileRejection::new("lane.source.match")
}

#[cfg(test)]
#[path = "owner_types_tests.rs"]
mod tests;
