// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The elements of lists, sets and maps.
//!
//! The kind of a value that goes into one, by a method, a call of std, an index assignment or a
//! literal: a value of another kind than the declared element (or key) is refused at the place of
//! the value. A type that is not surely known is no reason for a refusal, and the numbers of a
//! number element are judged as each other number place is.
//!
//! The `i64` parameter of `vec_push`, `vec_set` and `map_insert` holds the element of the
//! container: what the first argument holds decides which value may stand there.

use std::mem::discriminant;

use crate::ast::{Literal, Node};
pub(super) use crate::eval::truth::written;

use super::facts::{Decls, Env, Fact};
use super::flows::STORE_METHODS;
use super::kinds::Num;
use super::slots::stores_nothing;
use super::sums::Variant;

mod certain;
mod clash;
mod declared;
pub(super) mod element_reads;
mod followed;
mod layout_class;
mod names;
mod number_ways;
pub(super) mod open_lists;
mod other;
mod printed;
mod same_layout;
pub(super) mod type_names;
mod type_text;
mod unread;
pub(super) mod unseen;

use clash::{A_NUMBER, A_STRING};
use declared::Read;
pub(super) use same_layout::holds_record;
use type_names::Judge;

/// Does `node` put a value into a list, a set or a map, where the kind of the value is judged?
/// A list of plain numbers has nothing to judge here.
pub(super) fn is_store(node: &Node) -> bool {
    let number = |n: &Node| matches!(n, Node::Lit(Literal::Int(_) | Literal::Float(_), _));
    match node {
        Node::MethodCall { method, .. } => STORE_METHODS.contains(&method.as_str()),
        Node::Call { callee, .. } => {
            let name = callee.rsplit(['.', ':']).next();
            matches!(name, Some("vec_push" | "vec_set" | "map_insert"))
        }
        Node::IndexAssign { value, .. } => !number(value),
        Node::ArrayLit { elements, .. } | Node::SetLit { elements, .. } => {
            !elements.iter().all(number)
        }
        Node::MapLit { entries, .. } => !entries
            .iter()
            .all(|(key, value)| number(key) && number(value)),
        _ => false,
    }
}

/// The value inside the brackets of `node`. The type check names that place, so a report at it
/// and one of the type check there are one.
fn inside(mut node: &Node) -> &Node {
    while let Node::Paren(inner, _) = node {
        node = inner;
    }
    node
}

/// The two operands of `&&` and `||`, each as it runs.
pub(super) fn operands<'a>(left: &'a Node, right: &'a Node) -> [Option<&'a Node>; 2] {
    [Some(written(left)), Some(written(right))]
}

/// Does the std function `callee` store its argument `at` as an element?
pub(super) fn stores_element(callee: &str, at: usize) -> bool {
    let name = callee.rsplit_once('.').map_or(callee, |(_, tail)| tail);
    matches!((name, at), ("vec_push", 1) | ("vec_set" | "map_insert", 2))
}

/// Is the argument `at` of the std function `callee`, with `value`, an element that the
/// container `of` holds?
pub(super) fn is_element(callee: &str, at: usize, of: &Fact, value: &Fact) -> bool {
    if !stores_element(callee, at) {
        return false;
    }
    match of {
        Fact::Vec(element) | Fact::Elems(element, _) | Fact::Map(element, _) => {
            holds(element, value)
        }
        // The handle of std and a container of no written type name no element.
        Fact::Record(owner) => matches!(owner.rsplit('.').next(), Some("Vec" | "Map")),
        Fact::Unknown | Fact::Any => true,
        _ => false,
    }
}

/// Is `value` of the shape of an element of `element`?
fn holds(element: &Fact, value: &Fact) -> bool {
    match (element, value) {
        (Fact::Never, _) | (_, Fact::Never | Fact::Unknown | Fact::Any) => true,
        (Fact::Tuple(a, _), Fact::Tuple(b, _)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| holds(a, b))
        }
        (Fact::Sum(a, e, _), Fact::Sum(b, f, _)) => holds(a, b) && holds(e, f),
        (Fact::Enum(a, _), Fact::Enum(b, _)) => a == b,
        _ => discriminant(element) == discriminant(value),
    }
}

/// Is `node` a name, as it is written?
fn is_name(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_name(inner),
        Node::Lit(Literal::Ident(_), _) => true,
        _ => false,
    }
}

/// The name of a type without its module or owner.
pub(super) fn bare(name: &str) -> &str {
    name.rsplit(['.', ':']).next().unwrap_or(name)
}

impl Decls {
    /// A tuple or a tagged value that is not of the shape of the element, where no rule named it.
    /// Silent for what an `i64` place takes so: a unit, an address, and a call of a function of
    /// another module that gives no value.
    pub(super) fn warns_unnamed(&self, found: &Fact, value: &Node) {
        let unit = matches!(found, Fact::Tuple(parts, _) if parts.is_empty());
        if unit || found.is_elsewhere() || self.is_address(value) {
            return;
        }
        if let Some(found) = self.kind_name(found) {
            let text = format!(
                "the element type in this collection, and this is {found} with another part"
            );
            self.report_other(Read::Warned, false, text, inside(value).span());
        }
    }

    /// [`Self::place`], after the entries of a literal that stands at a list, a set or a map.
    pub(super) fn place_stored(&self, declared: &Fact, fact: &Fact, value: &Node, env: &Env) {
        self.note_list(fact);
        self.note_untyped(declared, fact);
        if !self.refuses_entries(declared, value, env) {
            self.place(declared, fact, value, env);
        }
    }

    /// Judge `value`, and for a map the key, stored into the collection `receiver` with the fact
    /// `of`. A collection whose element type nobody writes takes what it took, but for a record of
    /// another layout than the one that each read takes.
    pub(super) fn refuses_store(
        &self,
        receiver: &Node,
        of: &Fact,
        key: Option<&Node>,
        value: &Node,
        env: &Env,
    ) -> bool {
        let (element, keyed) = match of {
            Fact::Elems(element, _) | Fact::Vec(element) => (element, None),
            Fact::Map(element, keyed) => (element, Some(&keyed.0)),
            _ => return self.refuses_untyped_store(receiver, None, value, env),
        };
        let Some(sure) = self.written_type(receiver, env) else {
            return self.refuses_untyped_store(receiver, Some(element), value, env);
        };
        let judge = || {
            let key = keyed.zip(key);
            let key = key.is_some_and(|(want, key)| {
                let refused = self.refuses_element(want, key, env);
                if want.is_number() && !refused {
                    self.fits(want, &self.value_fact(key, env), key, env);
                }
                refused
            });
            self.refuses_element(element, value, env) || key
        };
        // `u = []` leaves no type of an element in the fact of `u`.
        let unseen =
            || !holds_record(element) && self.refuses_untyped_store(receiver, None, value, env);
        if sure {
            return judge() || unseen();
        }
        self.only_warns(|| {
            judge();
        });
        unseen()
    }

    /// [`Self::refuses_store`] by `method`, for a name that holds no collection by its fact.
    pub(super) fn stores_unseen(&self, receiver: &Node, method: &str, args: &[Node], env: &Env) {
        if let (true, Some(value)) = (STORE_METHODS.contains(&method), args.last()) {
            self.refuses_untyped_store(receiver, None, value, env);
        }
    }

    /// Judge `value` as an entry of a collection whose entries are `want`; `true` when refused.
    fn refuses_element(&self, want: &Fact, value: &Node, env: &Env) -> bool {
        if self.refuses_entries(want, value, env) {
            return true;
        }
        // `[]` and `{}` store nothing: `{}` is an empty set or list too.
        if stores_nothing(want, value) {
            return false;
        }
        if self.refuses_written_part(want, value, true) {
            return true;
        }
        let found = self.value_for(want, value, env);
        let seen = found.by().is_own();
        let clash = match (want, value) {
            (Fact::Str(_), Node::ArrayLit { .. }) => {
                Some(("a string".to_string(), "an array".to_string()))
            }
            _ if !seen => None,
            _ if !matches!(want, Fact::Enum(..))
                && self.is_number_of_the_source(&found, value, env) =>
            {
                let want = self.kind_name(want);
                want.map(|want| (want, "a number".to_string()))
            }
            _ => self.clash(want, &found, Read::Wrong, false),
        };
        let Some((want, found)) = clash else {
            if self.refuses_other_type(want, (value, &found), env, Judge::Names) {
                return true;
            }
            let warned = seen.then(|| self.clash(want, &found, Read::Warned, false));
            if let Some((want, found)) = warned.flatten() {
                let held = found == A_STRING && want == A_NUMBER;
                let text = format!("{want} in this collection, and this is {found}");
                self.report_other(Read::Warned, held, text, inside(value).span());
            }
            return false;
        };
        let text = format!("{want} in this collection, and this is {found}");
        // A record that only some calls give is no certain value: 0.10.6 builds the program.
        let read = match self.is_mixed_param(value, env) {
            true => Read::Warned,
            false => Read::Wrong,
        };
        self.report_other(read, false, text, inside(value).span());
        read == Read::Wrong
    }

    /// Judge what is written inside an entry: a number literal in a part of a tuple or in `Some`,
    /// `Ok`, `Err`, where that part is of another kind. An integer above zero in a part of a tuple
    /// (`sure`) is refused; the other cases get a warning. A text there has its own fact.
    fn refuses_written_part(&self, want: &Fact, value: &Node, mut sure: bool) -> bool {
        let pairs: Vec<(&Fact, &Node)> = match (want, value) {
            (_, Node::Paren(inner, _)) => return self.refuses_written_part(want, inner, false),
            (Fact::Tuple(parts, _), Node::Tuple { elements, .. }) => {
                parts.iter().zip(elements).collect()
            }
            (Fact::Sum(ok, err, _), Node::Call { callee, args, .. }) => {
                let part = match self.builtin_variant(callee) {
                    Some(Variant::Some | Variant::Ok) => ok,
                    Some(Variant::Err) => err,
                    _ => return false,
                };
                sure = false;
                args.iter().take(1).map(|arg| (&**part, arg)).collect()
            }
            _ => return false,
        };
        let mut bad = false;
        for (want, node) in pairs {
            bad |= self.refuses_written_part(want, node, sure);
            let level = match node {
                Node::Lit(Literal::Int(n), _) if *n > 0 && sure => Read::Wrong,
                Node::Lit(Literal::Int(n), _) if *n > 0 => Read::Warned,
                Node::Lit(Literal::Float(_), _) => Read::Warned,
                _ => continue,
            };
            let skipped = match want {
                Fact::Enum(..) => true,
                Fact::Tuple(parts, _) => parts.is_empty(),
                _ => false,
            };
            if skipped {
                continue;
            }
            if let Some(want) = self.kind_name(want) {
                let text = format!("{want} in this collection, and this is a number");
                self.report_other(level, false, text, node.span());
                bad |= level == Read::Wrong;
            }
        }
        bad
    }

    /// Judge each entry of a literal that stands where `want` is declared.
    fn refuses_entries(&self, want: &Fact, value: &Node, env: &Env) -> bool {
        let each = |want: &Fact, node: &Node| self.refuses_element(want, node, env);
        match (want, value) {
            (_, Node::Paren(inner, _)) => self.refuses_entries(want, inner, env),
            (Fact::Elems(of, _) | Fact::Vec(of), Node::ArrayLit { elements, .. })
            | (Fact::Elems(of, _), Node::SetLit { elements, .. }) => elements
                .iter()
                .fold(false, |bad, node| each(of, node) | bad),
            (Fact::Map(of, key), Node::MapLit { entries, .. }) => entries
                .iter()
                .fold(false, |bad, (k, v)| each(&key.0, k) | each(of, v) | bad),
            (Fact::Tuple(parts, _), Node::Tuple { elements, .. }) => {
                let pairs = parts.iter().zip(elements);
                pairs.fold(false, |bad, (want, node)| {
                    self.refuses_entries(want, node, env) | bad
                })
            }
            _ => false,
        }
    }

    /// Is `value` a number that the source fixes, so no handle of anything? `0` is the null handle,
    /// and a negative number is a mark that no read takes for one.
    fn is_number_of_the_source(&self, found: &Fact, value: &Node, env: &Env) -> bool {
        if !found.is_number() {
            return false;
        }
        match found.num() {
            Num::Address | Num::NoValue(_) => false,
            Num::Float | Num::Is("bool" | "f32" | "f64") => true,
            // A name may be a mark that the program compares: only a written number is seen.
            _ => !is_name(value) && self.constant(value, env).is_some_and(|n| n > 0),
        }
    }

    /// Judge the argument `at` of the std function `callee` that stores it in a collection; the
    /// call form of `list.push(value)`.
    pub(super) fn stored_by_std(
        &self,
        callee: &str,
        at: usize,
        args: &[&Node],
        facts: &[Fact],
        env: &Env,
    ) -> bool {
        let name = callee.rsplit_once('.').map_or(callee, |(_, tail)| tail);
        let (Some(of), Some(first), Some(value)) = (facts.first(), args.first(), args.get(at))
        else {
            return false;
        };
        match (name, at) {
            ("vec_push", 1) | ("vec_set", 2) => {
                let refused = self.refuses_store(first, of, None, value, env);
                if !refused {
                    self.warns_text_by_call(first, of, value, env);
                }
                refused
            }
            ("map_insert", 2) => {
                let refused = self.refuses_store(first, of, args.get(1).copied(), value, env);
                if !refused {
                    self.warns_text_by_call(first, of, value, env);
                }
                refused
            }
            _ => false,
        }
    }

    /// A call of std takes an `i64`, so the type check sees no text there: a text in a written
    /// collection of numbers gets a warning.
    fn warns_text_by_call(&self, receiver: &Node, of: &Fact, value: &Node, env: &Env) {
        let (Fact::Elems(element, _) | Fact::Vec(element) | Fact::Map(element, _)) = of else {
            return;
        };
        let found = self.value_fact(value, env);
        let text = matches!(found, Fact::Str(_))
            && found.by().is_own()
            && element.is_number()
            && self.written_type(receiver, env).is_some();
        if !text {
            return;
        }
        if let Some((want, found)) = self.clash(element, &found, Read::Warned, true) {
            let held = want == A_NUMBER;
            let text = format!("{want} in this collection, and this is {found}");
            self.report_other(Read::Warned, held, text, inside(value).span());
        }
    }
}
