// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A place of a record type takes only a value of that record name, and a list has one element
//! type (see [`super`]).
//!
//! The place is an argument, a field, a result, an element, a payload, a `let` with a written type
//! or an assignment. The names of the types decide, not their layout: two records with the same
//! fields are two types. `x as P` is the one way from an `i64` that holds the address of a `P`. A
//! type that is not known is no reason for a refusal.

use std::slice::from_ref;

use crate::ast::{Node, TypeAnn};

use super::super::RefusedKind;
use super::super::borders::{refused, shown};
use super::super::facts::{CLOSURE_RECORD, Decls, Env, Fact};
use super::super::kinds::{Family, Num, SCALAR_NAMES};
use super::super::slots::struct_key;
use super::super::sums::Variant;
use super::layout_class::{product_and_tagged, surely_apart};
use super::{bare, inside};

/// The records of std that are the handle of a collection: a list or a map stands for them.
const COLLECTIONS: &[&str] = &["Vec", "Map", "Set"];

/// What a place asks of the type of a value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum Judge {
    /// The name of each record, and the element type of each list.
    Names,
    /// The kind of the value too: a text, a list, a tuple.
    Kinds,
}

/// Does `item` declare a type, or a function whose parameters or result have another type than a
/// number? A value of another type can stand at a place of it.
pub(in super::super) fn has_typed_places(item: &Node) -> bool {
    let typed = |ty: &TypeAnn| match ty {
        TypeAnn::Named(name) => !SCALAR_NAMES.contains(&name.as_str()),
        TypeAnn::Generic { .. }
        | TypeAnn::Array { .. }
        | TypeAnn::Slice { .. }
        | TypeAnn::Ref { .. }
        | TypeAnn::Tuple { .. } => true,
        _ => false,
    };
    match item {
        Node::EnumDef { .. } | Node::Import { .. } | Node::StructDef { .. } => true,
        Node::FnDef(fd, _) => fd
            .params
            .iter()
            .map(|p| &p.ty)
            .chain(&fd.ret_type)
            .any(typed),
        _ => false,
    }
}

/// Is `fact` one of the facts of a value whose type is not known?
fn is_open(fact: &Fact) -> bool {
    matches!(
        fact,
        Fact::Unknown | Fact::Any | Fact::MaybeStr | Fact::Never
    )
}

/// Are `a` and `b` surely two number types with another width, or one with a point? Two of one
/// width and two signs have a warning of their own (`sign_change`).
fn other_number(a: Num, b: Num) -> bool {
    let class = |num: Num| match num {
        Num::Is("i64" | "u64" | "usize" | "isize") => Some("i64"),
        Num::Is("i32" | "u32") => Some("i32"),
        Num::Is("i16" | "u16") => Some("i16"),
        Num::Is("i8" | "u8") => Some("i8"),
        Num::Is(name) => Some(name),
        _ => None,
    };
    class(a).zip(class(b)).is_some_and(|(a, b)| a != b)
}

/// Is `want` a type with parts or a text, and `found` surely a value of another kind? A tuple or a
/// record beside a tagged value, and two tagged values, have a warning of their own.
fn is_other_kind(want: &Fact, found: &Fact) -> bool {
    let judged = match want {
        Fact::Elems(element, _) => **element != Fact::Never,
        Fact::Tuple(parts, _) => parts.len() > 1,
        Fact::Str(_) | Fact::Vec(_) | Fact::Map(..) | Fact::Sum(..) | Fact::Boxed(_) => true,
        _ => false,
    };
    // `{}` is an empty set too.
    let empty = matches!(found, Fact::Map(of, _) if **of == Fact::Unknown);
    // A list for a map, and a map for a list, have a rule of their own.
    let list = |fact: &Fact| matches!(fact, Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..));
    // A number there may be a handle of std: the rules of the numbers judge it.
    judged
        && !found.is_number()
        && !empty
        && !(list(want) && list(found))
        && surely_apart(want, found)
        && !product_and_tagged(want, found)
}

fn is_collection(name: &str) -> bool {
    COLLECTIONS.contains(&struct_key(name))
}

/// How a program writes the type of a value with `fact`.
fn written(fact: &Fact) -> String {
    let of = |parts: &[Fact]| parts.iter().map(written).collect::<Vec<_>>().join(", ");
    match fact {
        Fact::Str(_) => "String".to_string(),
        Fact::NotStr(_) => match fact.num() {
            Num::Is(name) => name.to_string(),
            Num::Float => "f64".to_string(),
            Num::NoValue(_) => "()".to_string(),
            _ => "i64".to_string(),
        },
        Fact::Record(name) if name.starts_with(CLOSURE_RECORD) => "closure".to_string(),
        Fact::Record(name) | Fact::Boxed(name) => shown(name),
        Fact::Enum(of, _) => shown(&of.name),
        Fact::Elems(element, _) if **element == Fact::Never => "bytes".to_string(),
        Fact::Elems(element, _) => format!("array<{}>", written(element)),
        Fact::Vec(element) => format!("Vec<{}>", written(element)),
        Fact::Map(value, key) => format!("map<{}, {}>", written(&key.0), written(value)),
        Fact::Tuple(parts, _) => format!("({})", of(parts)),
        Fact::Sum(ok, err, family) => match family.0.0 {
            Family::Result => format!("Result<{}, {}>", written(ok), written(err)),
            _ => format!("Option<{}>", written(ok)),
        },
        Fact::Pointer(_) => "fn".to_string(),
        _ => "_".to_string(),
    }
}

impl Decls {
    /// Do `a` and `b` name one record? A bare name stands for the record of this module, or for
    /// the one record of that name that it sees.
    fn one_record(&self, a: &str, b: &str) -> bool {
        if bare(a) != bare(b) {
            return false;
        }
        let (a, b) = (a.replace("::", "."), b.replace("::", "."));
        let within = |a: &str, b: &str| a == b || a.ends_with(&format!(".{b}"));
        if within(&a, &b) || within(&b, &a) {
            let (short, long) = if a.len() < b.len() {
                (&a, &b)
            } else {
                (&b, &a)
            };
            // The record of this module beside one of another module.
            let own = short != long && self.structs.contains_key(short);
            let here = super::super::segments::entry_owner();
            return !own || here.is_none_or(|here| *long == format!("{here}.{short}"));
        }
        false
    }

    /// Is a value with `found` surely no value of the declared type `want`, by the name of a
    /// record in it or by the element type of a list?
    fn is_other_type(&self, want: &Fact, found: &Fact, judge: Judge) -> bool {
        if is_open(found) || found.is_elsewhere() {
            return false;
        }
        let parts = |a: &Fact, b: &Fact| self.is_other_type(a, b, judge);
        let element = |a: &Fact, b: &Fact| self.is_other_element(a, b);
        match (want, found) {
            (Fact::Record(name), _) if name.starts_with(CLOSURE_RECORD) => false,
            // A literal of a record that nothing declares has a refusal of its own.
            (Fact::Record(a), Fact::Record(b)) => {
                let known = self.knows_struct(b) || b.starts_with(CLOSURE_RECORD);
                known && !self.one_record(a, b)
            }
            (Fact::Record(name), _) if is_collection(name) => {
                !found.is_number()
                    && !matches!(found, Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..))
            }
            (Fact::Record(_), _) => !matches!(found.num(), Num::NoValue(_)),
            // A new collection of std has no written element type.
            (Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..), Fact::Record(name))
                if is_collection(name) =>
            {
                false
            }
            (Fact::Elems(a, _) | Fact::Vec(a), Fact::Elems(b, _) | Fact::Vec(b)) => element(a, b),
            (Fact::Map(a, k), Fact::Map(b, l)) => element(a, b) || element(&k.0, &l.0),
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) => a.iter().zip(b).any(|(a, b)| parts(a, b)),
            (Fact::Sum(a, e, _), Fact::Sum(b, f, _)) => parts(a, b) || parts(e, f),
            _ => judge == Judge::Kinds && is_other_kind(want, found),
        }
    }

    /// [`Self::is_other_type`] for the elements of two lists: each other type counts there, for
    /// the function that takes the list reads and stores elements of its own type in it.
    fn is_other_element(&self, want: &Fact, found: &Fact) -> bool {
        if is_open(want) || is_open(found) {
            return false;
        }
        let element = |a: &Fact, b: &Fact| self.is_other_element(a, b);
        let list = |fact: &Fact| match fact {
            Fact::Record(name) => is_collection(name),
            fact => matches!(fact, Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..)),
        };
        match (want, found) {
            (Fact::NotStr(_), Fact::NotStr(_)) => other_number(want.num(), found.num()),
            (Fact::Str(_), Fact::Str(_)) => false,
            (Fact::Enum(a, _), Fact::Enum(b, _)) => bare(&a.name) != bare(&b.name),
            (Fact::Boxed(a), Fact::Boxed(b)) => bare(a) != bare(b),
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) => {
                a.len() != b.len() || a.iter().zip(b).any(|(a, b)| element(a, b))
            }
            (Fact::Sum(a, e, f), Fact::Sum(b, g, h)) => {
                let families = [f.0.0, h.0.0];
                families[0] != families[1] && !families.contains(&Family::Open)
                    || element(a, b)
                    || element(e, g)
            }
            (Fact::Pointer(_), _) | (_, Fact::Pointer(_)) => false,
            (Fact::Enums | Fact::Mixed, _) => false,
            (Fact::NotStr(_), _) if matches!(want.num(), Num::Open) => false,
            (_, Fact::NotStr(_)) if matches!(found.num(), Num::Open | Num::Literal(..)) => false,
            _ if list(want) && list(found) => self.is_other_type(want, found, Judge::Names),
            (Fact::Record(_), Fact::Record(_)) => self.is_other_type(want, found, Judge::Names),
            _ => true,
        }
    }

    /// Refuse `value`, with the fact `found`, where it is no value of the declared type `want` by
    /// the names of the types: at the arm of an `if` or a `match`, at the entry of a literal, or
    /// at the value itself. `true` when something is refused.
    pub(in super::super) fn refuses_other_type(
        &self,
        want: &Fact,
        (value, found): (&Node, &Fact),
        env: &Env,
        judge: Judge,
    ) -> bool {
        let mixed = matches!(found, Fact::Mixed | Fact::Enums | Fact::MaybeStr);
        if !mixed && !self.is_other_type(want, found, judge) {
            return false;
        }
        // Where only some calls give the type parameter a record, that has a warning of its own.
        if !matches!(want, Fact::Record(_)) && self.is_mixed_param(value, env) {
            return false;
        }
        let arm = |body: &[Node], env: &Env| {
            self.tail_of(body, env).is_some_and(|(last, found, env)| {
                self.refuses_other_type(want, (last, &found), &env, judge)
            })
        };
        let part = |want: &Fact, node: &Node, judge: Judge| {
            let found = self.value_for(want, node, env);
            self.refuses_other_type(want, (node, &found), env, judge)
        };
        // The entries of a collection have rules of their own (see [`super`]).
        let each = |want: &Fact, node: &Node| part(want, node, Judge::Names);
        let inner = match (value, want) {
            (Node::Paren(inner, _), _) => return arm(from_ref(&**inner), env),
            (Node::Block { stmts, .. }, _) => arm(stmts, env),
            (
                Node::If {
                    then_branch,
                    else_branch: Some(other),
                    ..
                },
                _,
            ) => arm(then_branch, env) | arm(other, env),
            (
                Node::Match {
                    scrutinee, arms, ..
                },
                _,
            ) => {
                let matched = self.value_fact(scrutinee, env);
                arms.iter().fold(false, |bad, one| {
                    let mut env = env.clone();
                    self.bind_pattern(&one.pattern, matched.clone(), &mut env);
                    arm(from_ref(&one.body), &env) | bad
                })
            }
            // What is written out here has no type of its own: each part is judged at its place.
            (Node::Tuple { elements, .. }, Fact::Tuple(parts, _)) => {
                let parts = parts.iter().zip(elements);
                return parts.fold(false, |bad, (want, node)| part(want, node, judge) | bad);
            }
            (
                Node::ArrayLit { elements, .. } | Node::SetLit { elements, .. },
                Fact::Elems(of, _) | Fact::Vec(of),
            ) => return (elements.iter()).fold(false, |bad, node| each(of, node) | bad),
            (Node::MapLit { entries, .. }, Fact::Map(of, key)) => {
                return (entries.iter())
                    .fold(false, |bad, (k, v)| each(&key.0, k) | each(of, v) | bad);
            }
            (Node::Call { callee, args, .. }, Fact::Sum(ok, err, _)) => {
                let of = match self.builtin_variant(callee) {
                    Some(Variant::Some | Variant::Ok) => Some(ok),
                    Some(Variant::Err) => Some(err),
                    _ => None,
                };
                let given = of.zip(args.first());
                given.is_some_and(|(of, arg)| part(of, arg, judge))
            }
            _ => false,
        };
        if !inner && self.is_other_type(want, found, judge) {
            let at = inside(value).span();
            self.report(refused(RefusedKind::Type, at, self.other_text(want, found)));
            return true;
        }
        inner
    }

    /// The two types, and the form to write.
    fn other_text(&self, want: &Fact, found: &Fact) -> String {
        let (name, given) = (written(want), written(found));
        let way = match want {
            Fact::Record(of) if !is_collection(of) => {
                let fields = self.layout(of).unwrap_or_default();
                let mut fields: Vec<_> = (fields.iter().take(3))
                    .map(|(field, _)| format!("{field}: .."))
                    .collect();
                if self.layout(of).is_some_and(|all| all.len() > 3) {
                    fields.push("..".to_string());
                }
                let literal = format!("write `{name} {{ {} }}`", fields.join(", "));
                match found.num() {
                    Num::Literal(low, high) if low == high => {
                        format!("{literal}, or `0 as {name}` for no record")
                    }
                    num if found.is_number() && num.is_wide() => format!(
                        "{literal}, or the cast `x as {name}` where the number is the address of \
                         a `{name}`"
                    ),
                    _ => literal,
                }
            }
            Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..) => format!(
                "a collection has one element type: declare this one as `{name}`, or write each \
                 element into a new `{name}` in a loop"
            ),
            Fact::Str(_) if found.is_number() && found.num().is_wide() => {
                "write a text, or the cast `x as String` \
                 where the number is the handle of a text"
                    .to_string()
            }
            _ => format!("a type is the same by its name, so make a value of the type `{name}`"),
        };
        format!("the type `{name}` here, and this is the type `{given}`: {way}")
    }
}
