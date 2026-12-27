// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A place of a record type takes only a value of that record name, and a list has one element
//! type (see [`super`]). A value that is surely read as another word is refused. One that may be
//! read rightly, as a record with the same fields, gets a warning until release 0.11.
//!
//! The place is an argument, a field, a result, an element, a payload, a `let` with a written type
//! or an assignment. The names of the types decide, not their layout: two records with the same
//! fields are two types. `x as P` is the one way from an `i64` that holds the address of a `P`. A
//! type that is not known is no reason for a refusal.

use std::slice::from_ref;

use crate::ast::{Node, TypeAnn};
use crate::eval::lower::fixed_array_struct::struct_field_width;

use super::super::RefusedKind;
use super::super::borders::{refused, shown};
use super::super::facts::{CLOSURE_RECORD, Decls, Env, Fact};
use super::super::kinds::{Family, Num, SCALAR_NAMES};
use super::super::slots::struct_key;
use super::super::sums::Variant;
use super::declared::Read;
use super::layout_class::{product_and_tagged, surely_apart};
use super::{bare, inside};

/// The records of std that are the handle of a collection: a list or a map stands for them.
const COLLECTIONS: &[&str] = &["Vec", "Map", "Set"];

/// How far the records in the fields of two records are compared.
const DEPTH: usize = 4;

/// What a place asks of the type of a value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum Judge {
    /// The name of each record, and the element type of each list.
    Names,
    /// The kind of the value too: a text, a list, a tuple. A record of another layout gets a
    /// warning: the rules of the layout refuse it where the next lines surely misread it.
    Kinds,
    /// As [`Self::Kinds`], for a part of an `Option` or a `Result`: no rule follows its reads.
    Parts,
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
fn may_be_text(a: &Fact, b: &Fact) -> bool {
    let named = |fact: &Fact| matches!(fact, Fact::Record(name) if matches!(bare(name), "String" | "string"));
    matches!(a, Fact::Str(_)) && named(b) || matches!(b, Fact::Str(_)) && named(a)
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

    /// Is a field of the record `a` surely read as another word in a record `b`: at another place,
    /// behind the end of `b`, or as a value of another kind?
    fn other_layout(&self, a: &str, b: &str, depth: usize) -> bool {
        let (Some(x), Some(y)) = (self.layout(a), self.layout(b)) else {
            return false;
        };
        let width = |ty: &TypeAnn| struct_field_width(&self.resolve(ty)).0;
        depth < DEPTH
            && x.iter().enumerate().any(|(at, (_, t))| {
                // The field that starts at the same byte and has no other place by its name.
                let Some(there) = self.read_for(&x, &y, at) else {
                    return true;
                };
                let u = &y[there].1;
                let (want, found) = (self.typed_fact(t), self.typed_fact(u));
                // The word that is read also holds what is behind a narrower field.
                let next = y.get(there + 1).map(|(_, ty)| width(ty).min(8));
                let covers = next.is_some_and(|next| next < width(t).min(8));
                self.is_inline(t) != self.is_inline(u)
                    || self.is_inline(t) && width(u) < width(t)
                    || width(u) < width(t) && covers
                    || self.other_type(&want, &found, Judge::Parts, depth + 1) == Read::Wrong
                    || want.is_number()
                        && found.is_number()
                        && other_number(want.num(), found.num()) == Read::Wrong
            })
    }

    /// How a value with `found` is read as one of the declared type `want`, by the names of the
    /// records in it, their layout and the element type of a list. Two records with one layout are
    /// read rightly and are two types: [`Read::Warned`].
    fn other_type(&self, want: &Fact, found: &Fact, judge: Judge, depth: usize) -> Read {
        let unit = matches!(found, Fact::Tuple(parts, _) if parts.is_empty());
        if is_open(found) || found.is_elsewhere() || unit || may_be_text(want, found) {
            return Read::Right;
        }
        let parts = |a: &Fact, b: &Fact| self.other_type(a, b, judge, depth);
        let element = |a: &Fact, b: &Fact| self.other_element(a, b, depth);
        match (want, found) {
            (Fact::Record(name), _) if name.starts_with(CLOSURE_RECORD) => Read::Right,
            // A literal of a record that nothing declares has a refusal of its own.
            (Fact::Record(a), Fact::Record(b)) => {
                let known = self.knows_struct(b) || b.starts_with(CLOSURE_RECORD);
                match known && !self.one_record(a, b) {
                    true if self.other_layout(a, b, depth) => Read::Wrong,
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
            (Fact::Record(_), _) => match found.num() {
                Num::NoValue(_) => Read::Right,
                num if num.is_float() => Read::Wrong,
                _ if is_whole_value(found) => Read::Wrong,
                _ => Read::Warned,
            },
            // A new collection of std has no written element type.
            (Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..), Fact::Record(name))
                if is_collection(name) =>
            {
                Read::Right
            }
            (Fact::Elems(a, _) | Fact::Vec(a), Fact::Elems(b, _) | Fact::Vec(b)) => element(a, b),
            (Fact::Map(a, k), Fact::Map(b, l)) => element(a, b).max(element(&k.0, &l.0)),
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
    fn other_element(&self, want: &Fact, found: &Fact, depth: usize) -> Read {
        if is_open(want) || is_open(found) || may_be_text(want, found) {
            return Read::Right;
        }
        let element = |a: &Fact, b: &Fact| self.other_element(a, b, depth);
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
            _ if list(want) && list(found) => self.other_type(want, found, Judge::Names, depth),
            (Fact::Record(_), Fact::Record(_)) => self.other_type(want, found, Judge::Names, depth),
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
        let records = matches!((want, found), (Fact::Record(_), Fact::Record(_)));
        let read = match self.other_type(want, found, judge, 0) {
            read if records && judge == Judge::Kinds => read.min(Read::Warned),
            read => read,
        };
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
            (Node::Tuple { elements, .. }, Fact::Tuple(parts, _)) => {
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
                given.map_or(Read::Right, |(of, arg)| part(of, arg, Judge::Parts))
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
