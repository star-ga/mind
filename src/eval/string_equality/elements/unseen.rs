// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value whose record nobody can tell: the module that writes the type sees no record of that
//! name, and the program has several. The value comes from a third module, so the record of the
//! module that reads it is another one. A read of a field is refused, and so is a place that has a
//! known record. The value itself may be stored and handed on, and a cast gives the number of an
//! enum value.

use std::collections::BTreeSet;

use crate::ast::Node;
#[cfg(feature = "cross-module-imports")]
use crate::project::std_struct_schema::choices;
use crate::project::std_struct_schema::unseen_parts;

use super::super::borders::{is_struct, plain, refused};
use super::super::facts::{Decls, Env, Fact, Units, join};
#[cfg(feature = "cross-module-imports")]
use super::super::kinds::{Aside, By};
use super::super::misfit::shown;
use super::super::{Refused, RefusedKind};
use super::same_layout::{MANY, OTHER, holds_record};

/// The most records that a value of several types names.
const NAMED: usize = 4;

/// Is `name` the name of such a record?
pub(in super::super) fn is_unseen(name: &str) -> bool {
    unseen_parts(name).is_some()
}

/// The fact of a value that is `a` on one path and `b`, of another kind, on the other one: where one
/// of them is such a record, nobody can tell what it is, and a read of it is refused.
pub(in super::super) fn of_two(a: Fact, b: Fact) -> Fact {
    if let Some(list) = one_list(&a, &b) {
        return list;
    }
    let (one, other) = if first_own(&a).is_some() {
        (a, b)
    } else {
        (b, a)
    };
    let Some((written, _)) = first_own(&one).and_then(unseen_parts) else {
        let ways = [&one, &other].into_iter().flat_map(records);
        return Fact::Mixed(few(ways.map(str::to_string).collect()));
    };
    match &other {
        // It is one of the types that the name may mean.
        Fact::Record(name) | Fact::Boxed(name) | Fact::Enum(Units { name, .. }, _)
            if called(name) == written =>
        {
            one
        }
        _ => without_number(one),
    }
}

/// The one list that `a` and `b` are. A `Vec<T>` and an `array<T>` hold their elements in the same
/// way. A list whose type says no element, beside one with records, may hold any record.
fn one_list(a: &Fact, b: &Fact) -> Option<Fact> {
    let of_std = |fact: &Fact, std: &str| matches!(fact, Fact::Record(name) if name == std);
    let (list, open) = match (a, b) {
        (Fact::Elems(x, _) | Fact::Vec(x), Fact::Elems(y, _) | Fact::Vec(y)) => {
            return Some(Fact::Vec(Box::new(join((**x).clone(), (**y).clone()))));
        }
        (list @ (Fact::Elems(..) | Fact::Vec(_)), open)
        | (open, list @ (Fact::Elems(..) | Fact::Vec(_)))
            if of_std(open, "std.vec.Vec") =>
        {
            (list, open)
        }
        (map @ Fact::Map(..), open) | (open, map @ Fact::Map(..))
            if of_std(open, "std.map.Map") =>
        {
            (map, open)
        }
        _ => return None,
    };
    let empty = matches!(list, Fact::Elems(of, _) | Fact::Vec(of) if **of == Fact::Never);
    let one = if empty || holds_record(list) {
        open
    } else {
        list
    };
    Some(one.clone())
}

/// The records that a value with `fact` is itself, on one path or on every one, and [`OTHER`] for a
/// list, a map, a tuple or a tagged value.
fn records(fact: &Fact) -> impl Iterator<Item = &str> {
    let (one, ways) = match fact {
        Fact::Record(name) => (Some(name.as_str()), None),
        Fact::Mixed(ways) => (None, Some(ways)),
        Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..) | Fact::Tuple(..) | Fact::Sum(..) => {
            (Some(OTHER), None)
        }
        _ => (None, None),
    };
    one.into_iter()
        .chain(ways.into_iter().flatten().map(String::as_str))
}

/// `ways`, or [`MANY`] for more than [`NAMED`] records: each new name costs one more walk.
fn few(ways: BTreeSet<String>) -> BTreeSet<String> {
    match ways.contains(MANY) || ways.len() > NAMED {
        true => BTreeSet::from([MANY.to_string()]),
        false => ways,
    }
}

/// The names of `ways`, of the module `owner`, as any module writes them. One that nobody else can
/// write is another type there.
#[cfg(feature = "cross-module-imports")]
pub(in super::super) fn pinned(ways: BTreeSet<String>, owner: &str) -> BTreeSet<String> {
    let pin = |way: String| match way.as_str() {
        OTHER | MANY => way,
        _ => match super::super::facts::enums::pin_records(Fact::Record(way), owner) {
            Some(Fact::Record(name)) => name,
            _ => OTHER.to_string(),
        },
    };
    ways.into_iter().map(pin).collect()
}

/// Such a record as a value without a number: it stands as an enum with values, which has no cast
/// and no operator.
fn without_number(fact: Fact) -> Fact {
    match fact {
        Fact::Record(name) => Fact::Boxed(name),
        fact => fact,
    }
}

/// The bare name that a program writes for the type `name`.
pub(in super::super) fn called(name: &str) -> &str {
    let written = unseen_parts(name).map_or(name, |(written, _)| written);
    written.rsplit(['.', ':']).next().unwrap_or(written)
}

/// The name of such a record when a value with `fact` is one itself.
fn first_own(fact: &Fact) -> Option<&str> {
    match fact {
        Fact::Record(name) | Fact::Boxed(name) => is_unseen(name).then_some(name),
        _ => None,
    }
}

/// The first such record in `fact`.
fn first(fact: &Fact) -> Option<&str> {
    match fact {
        Fact::Record(_) | Fact::Boxed(_) => first_own(fact),
        Fact::Elems(of, _) | Fact::Vec(of) => first(of),
        Fact::Map(value, key) => first(&key.0).or_else(|| first(value)),
        Fact::Sum(ok, err, _) => first(ok).or_else(|| first(err)),
        Fact::Tuple(parts, _) => parts.iter().find_map(first),
        _ => None,
    }
}

/// What to write so that the record in one of `facts` is known.
pub(super) fn way(facts: [&Fact; 2]) -> Option<String> {
    way_of(facts.into_iter().find_map(first)?)
}

/// [`way`] for the name of such a record.
fn way_of(unseen: &str) -> Option<String> {
    let (name, module) = unseen_parts(unseen)?;
    #[cfg(feature = "cross-module-imports")]
    let (all, main) = crate::ir::with_global_enums(|g| choices(g, name));
    #[cfg(not(feature = "cross-module-imports"))]
    let (all, main) = (Vec::<String>::new(), false);
    let one = shown(all.first()?);
    let lib = all[0].rsplit_once('.')?.0;
    let lib = lib.strip_prefix("crate.").unwrap_or(lib);
    let all: Vec<String> = all.iter().map(|key| shown(key)).collect();
    let all = all.join("`, `");
    let of_main = match main {
        true => format!(
            "; where the `{name}` of `main` is the right one, move it into a module of its own \
             that `{module}` and `main` import"
        ),
        false => String::new(),
    };
    Some(format!(
        "`{module}` writes `{name}`, neither declares nor imports a type of that name, and the \
         program has several. In `{module}`, import the module of the right one and write its name \
         with the module (`{all}`): `import {lib};` and `{one}`{of_main}"
    ))
}

/// `text` of a refusal, with the way to write the type where it names such a value and does not
/// say it yet.
pub(in super::super) fn with_way(text: String) -> String {
    let named = text.split('`').find(|part| is_unseen(part));
    match named.and_then(way_of).filter(|way| !text.contains(way)) {
        Some(way) => format!("{text}: {way}"),
        None => text,
    }
}

/// What the types are that such a record in `fact` can be; `None` for any other value.
#[cfg(feature = "cross-module-imports")]
fn kinds(fact: &Fact) -> Option<crate::qualified_enums::Kinds> {
    let Fact::Record(name) = fact else {
        return None;
    };
    let (written, _) = unseen_parts(name)?;
    Some(crate::ir::with_global_enums(|g| {
        g.qualified.kinds_of(written)
    }))
}

impl Fact {
    /// The fact of an operand: a value whose type is not seen has no operator, as an enum has none,
    /// unless it can be a record, whose address calculates, or is a number in any case.
    pub(in super::super) fn operand(self) -> Fact {
        #[cfg(feature = "cross-module-imports")]
        if kinds(&self).is_some_and(|kinds| kinds.has_no_operator()) {
            return without_number(self);
        }
        self
    }

    /// Is it an enum value that no operator takes, also not in an address?
    pub(in super::super) fn is_no_operand(&self) -> bool {
        match self {
            Fact::Enum(..) => plain(self).is_none(),
            Fact::Boxed(name) => is_unseen(name),
            _ => false,
        }
    }

    /// Does a place of 64 bits take the value as it runs: the address of a struct, but no tag of an
    /// enum that is another number?
    pub(in super::super) fn runs_wide(&self) -> bool {
        #[cfg(feature = "cross-module-imports")]
        if kinds(self).is_some_and(|kinds| kinds.is_no_number()) {
            return false;
        }
        is_struct(self)
    }

    /// Can it be the address of a struct?
    pub(in super::super) fn may_be_struct(&self) -> bool {
        #[cfg(feature = "cross-module-imports")]
        if kinds(self).is_some_and(|kinds| !kinds.is_record()) {
            return false;
        }
        is_struct(self)
    }

    /// The fact of a value that meets `other`, a value or a pattern of an enum: it is of that enum
    /// where the unseen name can be no other one.
    pub(in super::super) fn beside(self, other: &Fact) -> Fact {
        #[cfg(feature = "cross-module-imports")]
        if let (Fact::Record(name), Fact::Enum(of, _)) = (&self, other) {
            let one = called(name) == called(&of.name);
            if one && kinds(&self).is_some_and(|kinds| kinds.is_one_enum()) {
                return Fact::Enum(of.clone(), Aside(By::Itself));
            }
        }
        #[cfg(not(feature = "cross-module-imports"))]
        let _ = other;
        self
    }
}

impl Decls {
    /// The facts of the operands of `symbol`, each as [`Fact::operand`]. A comparison is no
    /// calculation: a variant beside the value says what it is, and a tag that is its number meets
    /// a number as before.
    pub(in super::super) fn operand_facts(
        &self,
        symbol: &str,
        operands: [Option<&Node>; 2],
        env: &Env,
    ) -> [Option<Fact>; 2] {
        let [a, b] = operands.map(|of| of.map(|node| self.value_fact(node, env)));
        let equality = matches!(symbol, "==" | "!=");
        let [a, b] = match (a, b) {
            (Some(a), Some(b)) if equality => {
                let (left, right) = (a.clone().beside(&b), b.beside(&a));
                [Some(left), Some(right)]
            }
            (a, b) => [a, b],
        };
        let variant = |fact: &Option<Fact>| matches!(fact, Some(Fact::Enum(..)));
        let kept = equality && (variant(&a) || variant(&b));
        [a, b].map(|fact| match fact {
            Some(fact) if kept || (equality && fact.runs_wide()) => Some(fact),
            fact => fact.map(Fact::operand),
        })
    }

    /// `fact` of a value that a cast reads: where the unseen name can only be an enum without values
    /// or a number, the value is an enum value and no address.
    pub(in super::super) fn of_cast(&self, fact: Fact) -> Fact {
        #[cfg(feature = "cross-module-imports")]
        if let Fact::Record(name) = &fact {
            use crate::qualified_enums::CastOf;
            let known = |(written, _): (&str, String)| {
                crate::ir::with_global_enums(|g| g.qualified.cast_of(written))
            };
            let (name, run) = (name.clone(), None);
            return match unseen_parts(&name).map(known) {
                Some(CastOf::Number) => Fact::Enum(Units { name, run }, Aside(By::Itself)),
                Some(CastOf::Several) => Fact::Boxed(name),
                Some(CastOf::Address) | None => fact,
            };
        }
        fact
    }

    /// The refusal of `node` when it reads or stores a field of such a value, or prints the value.
    pub(in super::super) fn unseen_read(&self, node: &Node, env: &Env) -> Option<Refused> {
        let (read, span, wanted) = match node {
            Node::FieldAccess { receiver, span, .. } | Node::FieldAssign { receiver, span, .. } => {
                (
                    std::slice::from_ref(&**receiver),
                    *span,
                    "a record with known fields",
                )
            }
            Node::Print { args, span } => (&args[..], *span, "a value of a known type"),
            _ => return None,
        };
        #[cfg(feature = "cross-module-imports")]
        if crate::ir::with_global_enums(|g| g.owned_layouts.is_empty()) {
            return None;
        }
        let facts = read.iter().map(|value| self.value_fact(value, env));
        let name = facts.into_iter().find_map(|fact| match fact {
            Fact::Record(name) | Fact::Boxed(name) if is_unseen(&name) => Some(name),
            _ => None,
        })?;
        let text = format!("{wanted} here, and this is a `{name}`: {}", way_of(&name)?);
        Some(refused(RefusedKind::Type, span, text))
    }
}
