// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A place of a record type takes only a value of that record name, and a list has one element
//! type (see [`super`]). A record with another layout is refused, whatever is read of it. One whose
//! fields stand where the declared ones do gets a warning until release 0.11.
//!
//! The place is an argument, a field, a result, an element, a payload, a `let` with a written type
//! or an assignment. The names of the types decide, not their layout: two records with the same
//! fields are two types. `x as P` is the one way from an `i64` that holds the address of a `P`. A
//! type that is not known is no reason for a refusal.

use std::slice::from_ref;

use crate::ast::{Node, TypeAnn};

use super::super::RefusedKind;
use super::super::borders::refused;
use super::super::facts::{CLOSURE_RECORD, Decls, Env, Fact};
use super::super::kinds::{Family, Num, SCALAR_NAMES};
use super::super::members::is_store;
use super::super::refusals::LAYOUT_IS_REFUSED;
use super::super::slots::struct_key;
use super::super::sums::Variant;
use super::declared::Read;
use super::layout_class::{product_and_tagged, surely_apart};
use super::unseen::is_unseen;
use super::{bare, inside};

/// The records of std that are the handle of a collection: a list or a map stands for them.
const COLLECTIONS: &[&str] = &["Vec", "Map", "Set"];

/// How a value of another layout is read: a field of it may be read rightly, or by nobody.
const OTHER_LAYOUT: Read = match LAYOUT_IS_REFUSED {
    true => Read::Wrong,
    false => Read::Warned,
};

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
        | TypeAnn::ScalarBool
        | TypeAnn::Tuple { .. } => true,
        _ => false,
    };
    match item {
        // A number in the place of a `bool` has a warning of its own.
        Node::Let { ann: Some(ty), .. } => typed(ty),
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
pub(super) fn is_open(fact: &Fact) -> bool {
    matches!(
        fact,
        Fact::Unknown | Fact::Any | Fact::MaybeStr | Fact::Never
    )
}

/// The verdict on an element of the number type `b` in a list of `a`. A slot holds each whole number
/// in the same way, and either width of a float; a float is no whole number.
fn other_number(a: Num, b: Num) -> Read {
    let class = |num: Num| match num {
        Num::Is("i64" | "u64" | "usize" | "isize") => Some("i64"),
        Num::Is("i32" | "u32") => Some("i32"),
        Num::Is("i16" | "u16") => Some("i16"),
        Num::Is("i8" | "u8") => Some("i8"),
        Num::Is(name) => Some(name),
        _ => None,
    };
    let float = |name: &str| matches!(name, "f32" | "f64");
    match class(a).zip(class(b)) {
        Some((a, b)) if float(a) != float(b) => Read::Wrong,
        Some((a, b)) if a != b => Read::Warned,
        _ => Read::Right,
    }
}

/// Is `want` a type with parts or a text, and `found` surely a value of another kind? A text, a list
/// and a map are read as nothing else; a tuple, a record and a tagged value may be read rightly.
fn other_kind(want: &Fact, found: &Fact) -> Read {
    let judged = match want {
        Fact::Elems(element, _) => **element != Fact::Never,
        Fact::Tuple(parts, _) => parts.len() > 1,
        Fact::Str(_) | Fact::Vec(_) | Fact::Map(..) | Fact::Sum(..) | Fact::Boxed(_) => true,
        _ => false,
    };
    // `{}` is an empty set too.
    let empty = matches!(found, Fact::Map(of, _) if **of == Fact::Unknown);
    // A list for a map, and a map for a list, have a rule of their own. A number there may be a
    // handle of std: the rules of the numbers judge it.
    let both = is_list(want) && is_list(found);
    let other = judged && !found.is_number() && !empty && !both && surely_apart(want, found);
    if !other || product_and_tagged(want, found) {
        return Read::Right;
    }
    match [want, found].iter().any(|fact| is_whole_value(fact)) {
        true => Read::Wrong,
        false => Read::Warned,
    }
}

fn is_list(fact: &Fact) -> bool {
    matches!(fact, Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..))
}

/// A text or a collection.
fn is_whole_value(fact: &Fact) -> bool {
    matches!(fact, Fact::Str(_)) || is_list(fact)
}

/// A text and a record with the name of the text type: which of the two the name means is not
/// decided here.
pub(super) fn may_be_text(a: &Fact, b: &Fact) -> bool {
    let named = |fact: &Fact| matches!(fact, Fact::Record(name) if matches!(bare(name), "String" | "string"));
    matches!(a, Fact::Str(_)) && named(b) || matches!(b, Fact::Str(_)) && named(a)
}

pub(super) fn is_collection(name: &str) -> bool {
    COLLECTIONS.contains(&struct_key(name))
}

impl Decls {
    /// Do `a` and `b` name one record? A bare name stands for the record of this module, or for
    /// the one record of that name that it sees.
    pub(super) fn one_record(&self, a: &str, b: &str) -> bool {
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
            // The record of this module beside one of another module. Where the module has no name
            // here, the declarations decide.
            let own = short != long && self.structs.contains_key(short);
            return !own
                || match super::super::segments::entry_owner() {
                    Some(here) => *long == format!("{here}.{short}"),
                    None => self.layout(short) == self.layout(long),
                };
        }
        false
    }

    /// How a value with `found` is read as one of the declared type `want`, by the names of the
    /// records in it, their layout and the element type of a list. Two records with one layout are
    /// read rightly and are two types: [`Read::Warned`].
    fn other_type(&self, want: &Fact, found: &Fact, judge: Judge) -> Read {
        let unit = matches!(found, Fact::Tuple(parts, _) if parts.is_empty());
        if is_open(found) || found.is_elsewhere() || unit || may_be_text(want, found) {
            return Read::Right;
        }
        let parts = |a: &Fact, b: &Fact| self.other_type(a, b, judge);
        let element = |a: &Fact, b: &Fact| self.other_element(a, b);
        match (want, found) {
            (Fact::Record(name), _) if name.starts_with(CLOSURE_RECORD) => Read::Right,
            // A literal of a record that nothing declares has a refusal of its own.
            (Fact::Record(a), Fact::Record(b)) if is_unseen(b) => match is_unseen(a) {
                true => Read::Right,
                false => Read::Wrong,
            },
            (Fact::Record(a), Fact::Record(b)) => {
                let known = self.knows_struct(b) || b.starts_with(CLOSURE_RECORD);
                match known && !self.one_record(a, b) {
                    true if self.other_field(a, b).is_some() => OTHER_LAYOUT,
                    true => Read::Warned,
                    false => Read::Right,
                }
            }
            (Fact::Record(name), _) if is_collection(name) => {
                match found.is_number() || is_list(found) {
                    true => Read::Right,
                    false => Read::Wrong,
                }
            }
            (Fact::Record(a), Fact::Tuple(b, _)) if b.len() > 1 && self.other_parts(a, b) => {
                Read::Wrong
            }
            (Fact::Record(_), _) => match found.num() {
                Num::NoValue(_) => Read::Right,
                num if num.is_float() => Read::Wrong,
                // A written number is the address of no record; 0 and -1 are marks for none.
                Num::Literal(low, high) if low == high && !matches!(low, -1 | 0) => Read::Wrong,
                _ if is_whole_value(found) => Read::Wrong,
                _ => Read::Warned,
            },
            // A tuple has 8 bytes for each part, and a record keeps each field in its own width.
            (Fact::Tuple(a, _), Fact::Record(b)) if a.len() > 1 => {
                match is_unseen(b) || self.knows_struct(b) {
                    true if self.has_the_parts(b, a) => OTHER_LAYOUT,
                    true => Read::Wrong,
                    false => Read::Right,
                }
            }
            // A new collection of std has no written element type.
            (Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..), Fact::Record(name))
                if is_collection(name) =>
            {
                Read::Right
            }
            (Fact::Elems(a, _) | Fact::Vec(a), Fact::Elems(b, _) | Fact::Vec(b)) => element(a, b),
            (Fact::Map(a, k), Fact::Map(b, l)) => element(a, b).max(element(&k.0, &l.0)),
            // A read of a part that is not there is a read behind the value.
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) if a.len() > b.len() && b.len() > 1 => {
                Read::Wrong
            }
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) => {
                let each = a.iter().zip(b).map(|(a, b)| parts(a, b));
                each.max().unwrap_or(Read::Right)
            }
            (Fact::Sum(a, e, _), Fact::Sum(b, f, _)) => parts(a, b).max(parts(e, f)),
            _ if judge != Judge::Names => other_kind(want, found),
            _ => Read::Right,
        }
    }

    /// [`Self::other_type`] for the elements of two lists: each other type counts there, for the
    /// function that takes the list reads and stores elements of its own type in it.
    fn other_element(&self, want: &Fact, found: &Fact) -> Read {
        if is_open(want) || is_open(found) || may_be_text(want, found) {
            return Read::Right;
        }
        let element = |a: &Fact, b: &Fact| self.other_element(a, b);
        let list = |fact: &Fact| match fact {
            Fact::Record(name) => is_collection(name),
            fact => is_list(fact),
        };
        let named = |other: bool| if other { Read::Warned } else { Read::Right };
        match (want, found) {
            (Fact::NotStr(_), Fact::NotStr(_)) => other_number(want.num(), found.num()),
            (Fact::Str(_), Fact::Str(_)) => Read::Right,
            (Fact::Enum(a, _), Fact::Enum(b, _)) => named(bare(&a.name) != bare(&b.name)),
            (Fact::Boxed(a), Fact::Boxed(b)) => named(bare(a) != bare(b)),
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) if a.len() == b.len() => {
                let each = a.iter().zip(b).map(|(a, b)| element(a, b));
                each.max().unwrap_or(Read::Right)
            }
            (Fact::Tuple(..), Fact::Tuple(..)) => Read::Wrong,
            (Fact::Sum(a, e, f), Fact::Sum(b, g, h)) => {
                let families = [f.0.0, h.0.0];
                let other = families[0] != families[1] && !families.contains(&Family::Open);
                named(other).max(element(a, b)).max(element(e, g))
            }
            (Fact::Pointer(_), _) | (_, Fact::Pointer(_)) => Read::Right,
            (Fact::Enums | Fact::Mixed, _) => Read::Right,
            (Fact::NotStr(_), _) if matches!(want.num(), Num::Open) => Read::Right,
            (_, Fact::NotStr(_)) if matches!(found.num(), Num::Open | Num::Literal(..)) => {
                Read::Right
            }
            _ if list(want) && list(found) => self.other_type(want, found, Judge::Names),
            (Fact::Record(_), Fact::Record(_)) => self.other_type(want, found, Judge::Names),
            (Fact::Tuple(..), Fact::Record(_)) => {
                self.other_type(want, found, Judge::Names).max(Read::Warned)
            }
            (Fact::Str(_), _) | (_, Fact::Str(_)) => Read::Wrong,
            // An `i64` may hold the address of a list or a record.
            _ if want.num().is_float() || found.num().is_float() => Read::Wrong,
            (Fact::NotStr(_), _) | (_, Fact::NotStr(_)) => Read::Warned,
            _ if list(want) != list(found) => Read::Wrong,
            _ => Read::Warned,
        }
    }

    /// Judge `value`, with the fact `found`, at a place of the declared type `want` by the names of
    /// the types: at the arm of an `if` or a `match`, at the entry of a literal, or at the value
    /// itself. `true` when something is refused; a value that may be read rightly gets a warning.
    pub(in super::super) fn refuses_other_type(
        &self,
        want: &Fact,
        value: (&Node, &Fact),
        env: &Env,
        judge: Judge,
    ) -> bool {
        self.judge_type(want, value, env, judge) == Read::Wrong
    }

    fn judge_type(
        &self,
        want: &Fact,
        (value, found): (&Node, &Fact),
        env: &Env,
        judge: Judge,
    ) -> Read {
        let mixed = matches!(found, Fact::Mixed | Fact::Enums | Fact::MaybeStr);
        let mut read = self.other_type(want, found, judge);
        if matches!(value, Node::MethodCall { method, .. } if is_store(method)) {
            // A function may end with `v.push(1)` whatever result it declares: a call can drop it.
            read = read.min(Read::Warned);
        }
        if !mixed && read == Read::Right {
            return read;
        }
        // Where only some calls give the type parameter a record, that has a warning of its own.
        if !matches!(want, Fact::Record(_)) && self.is_mixed_param(value, env) {
            return Read::Right;
        }
        let arm = |body: &[Node], env: &Env| {
            let last = self.tail_of(body, env);
            last.map_or(Read::Right, |(last, found, env)| {
                self.judge_type(want, (last, &found), &env, judge)
            })
        };
        let part = |want: &Fact, node: &Node, judge: Judge| {
            let found = self.value_for(want, node, env);
            self.judge_type(want, (node, &found), env, judge)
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
            ) => arm(then_branch, env).max(arm(other, env)),
            (
                Node::Match {
                    scrutinee, arms, ..
                },
                _,
            ) => {
                let matched = self.value_fact(scrutinee, env);
                arms.iter().fold(Read::Right, |read, one| {
                    let mut env = env.clone();
                    self.bind_pattern(&one.pattern, matched.clone(), &mut env);
                    arm(from_ref(&one.body), &env).max(read)
                })
            }
            // What is written out here has no type of its own: each part is judged at its place.
            (Node::Tuple { elements, .. }, Fact::Tuple(parts, _))
                if read != Read::Wrong || parts.len() == elements.len() =>
            {
                let parts = parts.iter().zip(elements);
                return parts.fold(Read::Right, |read, (want, node)| {
                    part(want, node, judge).max(read)
                });
            }
            (
                Node::ArrayLit { elements, .. } | Node::SetLit { elements, .. },
                Fact::Elems(of, _) | Fact::Vec(of),
            ) => {
                let all = elements.iter();
                return all.fold(Read::Right, |read, node| each(of, node).max(read));
            }
            (Node::MapLit { entries, .. }, Fact::Map(of, key)) => {
                return (entries.iter()).fold(Read::Right, |read, (k, v)| {
                    each(&key.0, k).max(each(of, v)).max(read)
                });
            }
            (Node::Call { callee, args, .. }, Fact::Sum(ok, err, _)) => {
                let of = match self.builtin_variant(callee) {
                    Some(Variant::Some | Variant::Ok) => Some(ok),
                    Some(Variant::Err) => Some(err),
                    _ => None,
                };
                let given = of.zip(args.first());
                given.map_or(Read::Right, |(of, arg)| part(of, arg, judge))
            }
            _ => Read::Right,
        };
        if inner != Read::Right || mixed {
            return inner;
        }
        let kind = match read {
            Read::Wrong => RefusedKind::Type,
            _ => RefusedKind::TypeLater,
        };
        let at = inside(value).span();
        self.report(refused(kind, at, self.other_text(want, found)));
        read
    }
}
