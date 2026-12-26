// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An enum, a struct, a tuple, an `Option` and a `Result` are no number types.
//!
//! A value of an enum without values runs as the place of its variant in the list, and each other
//! value of these types runs as the address of a record. So an operator, a cast or a place that
//! expects a number calculated with a place or with an address, without a message. The rule stands
//! here for all of them: an operator is E2005, a cast E2016, a place that expects a number E2001,
//! and a comparison of an enum with another type E2004.
//!
//! In 0.10 a plain enum is the exception: its values are right as numbers, so a number type and
//! every operator take them, and a place and a cast of the enum take a number. Another enum passes
//! where its places give for each value what its numbers give: `e == 0` with `Ok = 0, Bad = 5`.
//! The address of a struct is another one: `p + 8` is the place of a part, for a function that
//! loads from it, so it is refused only where it is certainly no address. deferred: 0.11 asks for a
//! cast (`E::A as i64`).

use std::collections::BTreeMap;

use super::facts::{CLOSURE_RECORD, Class, Decls, Env, Fact, Units, fact_class, generic};
use super::kinds::{By, Num, has_float_arrays};
use super::parts::{Why, is_compound, is_unit};
use super::refusals::{is_exact, taken_by_none, with_way};
use super::slots::{is_record, struct_key};
use super::{Refused, RefusedKind, elements as one};
#[cfg(feature = "std-surface")]
use crate::ast::BitOp;
use crate::ast::{BinOp, Module, Node, Span, TypeAnn};
use crate::type_checker::binop_display;

/// Can a border stand in `module`? It needs an operator, a condition, a `match`, a type of its own, ..
pub(super) fn may_have_borders(module: &Module) -> bool {
    let stands = |node: &Node| {
        operator(node).is_some()
            || super::null_test::is_condition(node)
            || matches!(
                node,
                Node::As { .. }
                    | Node::Match { .. }
                    | Node::Tuple { .. }
                    | Node::StructLit { .. }
                    | Node::ForEach { .. }
                    | Node::For { .. }
                    | Node::IndexAccess { .. }
            )
    };
    module.items.iter().any(|item| {
        matches!(item, Node::EnumDef { .. } | Node::Import { .. })
            || crate::type_checker::nerve_walk::any(item, &stands)
    })
}

pub(super) type Operator<'a> = (&'static str, Span, [Option<&'a Node>; 2]);

/// The symbol, the place and the operands of the operator of `node`.
pub(super) fn operator(node: &Node) -> Option<Operator<'_>> {
    let two = |symbol, left: &'_ Node, right: &'_ Node| (symbol, between(left, right));
    let ((symbol, span), operands) = match node {
        Node::Binary {
            op, left, right, ..
        } => (
            two(binop_display(op), left, right),
            [Some(&**left), Some(&**right)],
        ),
        Node::Logical {
            op, left, right, ..
        } => {
            let symbol = match op {
                crate::ast::LogicalOp::And => "&&",
                crate::ast::LogicalOp::Or => "||",
            };
            (two(symbol, left, right), one::operands(left, right))
        }
        #[cfg(feature = "std-surface")]
        Node::Bitwise {
            op, left, right, ..
        } => {
            let symbol = match op {
                BitOp::Or => "|",
                BitOp::And => "&",
                BitOp::Xor => "^",
                BitOp::Shl => "<<",
                BitOp::Shr => ">>",
            };
            (two(symbol, left, right), [Some(&**left), Some(&**right)])
        }
        Node::Neg { operand, span } => (("-", *span), [Some(&**operand), None]),
        Node::Not { operand, span } => (("!", *span), [Some(one::written(operand)), None]),
        Node::BitNot { operand, span } => (("~", *span), [Some(&**operand), None]),
        _ => return None,
    };
    Some((symbol, span, operands))
}

/// Is `node` an operator? A refused one is not decided as a comparison of strings again.
pub(super) fn is_operator(node: &Node) -> bool {
    operator(node).is_some()
}

pub(super) fn is_equality(node: &Node) -> bool {
    matches!(
        node,
        Node::Binary {
            op: BinOp::Eq | BinOp::Ne,
            ..
        }
    )
}

/// How many variants the enum of `fact` has when it is plain: no variant holds a value, and the
/// number of each one is its place, which is what the value runs as.
pub(super) fn plain(fact: &Fact) -> Option<i64> {
    match fact {
        Fact::Enum(
            Units {
                run: Some((0, count)),
                ..
            },
            _,
        ) => Some(*count),
        _ => None,
    }
}

/// The refusal of the comparison `node` for the reason `why`.
pub(super) fn refused_at(node: &Node, why: Why) -> Option<Refused> {
    let (symbol, span, _) = operator(node)?;
    let (kind, what) = why.refusal(symbol);
    Some(refused(kind, span, what))
}

/// The name of an enum or a struct as a program writes it: `a.P`, and `P` in its own module.
fn shown(name: &str) -> String {
    if is_exact(&Fact::Record(name.to_string())) {
        return name.to_string();
    }
    let name = name.replace("::", ".");
    let mut parts = name.rsplit('.');
    match (parts.next(), parts.next()) {
        (Some(bare), Some(module)) => format!("{module}.{bare}"),
        _ => name,
    }
}

/// How a message names a value with `fact` that is no number; `None` for another one.
pub(super) fn named(fact: &Fact) -> Option<String> {
    Some(match fact {
        Fact::Record(name) | Fact::Boxed(name) | Fact::Enum(Units { name, .. }, _) => {
            format!("the type `{}`", shown(name))
        }
        Fact::Vec(_) => "the type `Vec`".to_string(),
        Fact::Map(..) => "a map".to_string(),
        Fact::Enums | Fact::Mixed => "two types".to_string(),
        Fact::Tuple(..) => "a tuple".to_string(),
        Fact::Sum(..) => "an `Option` or a `Result`".to_string(),
        // The elements of a tensor and of `bytes` are `Never`: a tensor has operators of its own,
        // and `bytes` is an address that the standard library counts on.
        Fact::Elems(element, _) if **element != Fact::Never => "an array".to_string(),
        _ => return None,
    })
}

/// Does the enum `to` take a number or a value of an enum with `from`, at a place and in a cast? In
/// 0.10 a plain one does. `Err` holds a constant that is the number of no variant.
fn takes(to: &Fact, from: &Fact, constant: Option<i64>) -> Result<bool, i64> {
    let Some(count) = plain(to) else {
        return Ok(false);
    };
    // A type that is not known is no reason for a refusal.
    if !from.is_number() && fact_class(from) != Class::Unknown {
        return Ok(plain(from).is_some_and(|from| from <= count));
    }
    let literal = match from.num() {
        Num::Literal(low, high) if low == high => Some(low),
        _ => None,
    };
    match constant.or(literal) {
        Some(value) if !(0..count).contains(&value) => Err(value),
        _ => Ok(true),
    }
}

/// Is a value with `fact` the address of a struct? A program may count on it as on a number. A
/// closure is a record too, and each number made of one was wrong; an exact number has functions.
pub(super) fn is_struct(fact: &Fact) -> bool {
    match fact {
        Fact::Record(name) => !is_exact(fact) && !struct_key(name).starts_with(CLOSURE_RECORD),
        fact => matches!(fact, Fact::Vec(_)),
    }
}

/// Is a value with `fact` a string on every path? It runs as the address of its record. A type
/// parameter is another type in another call.
pub(super) fn is_text(fact: &Fact) -> bool {
    *fact == Fact::STR && fact.by() < By::Parameter
}

/// Does `symbol` on operands with `facts` calculate with the address of a string? `s + 8` is the
/// place of a part, `s > 0` asks for the null, and a number that no declaration gives may be an
/// address too.
fn uses_text(symbol: &str, facts: &[Option<Fact>; 2], null: bool) -> bool {
    let mut all = facts.iter().flatten();
    let number = |fact: &Fact| {
        fact.is_number() && !is_unit(fact) && !matches!(fact.num(), Num::Open | Num::Address)
    };
    match symbol {
        "+" | "==" | "!=" | "!" | "&&" | "||" => false,
        "-" => all.all(is_text),
        "<" | "<=" | ">" | ">=" => !null && all.clone().any(is_text) && all.any(number),
        _ => all.any(is_text),
    }
}

/// The fact of a number declared as `declared` that gets a value with `fact`: an `i64` made of
/// the address of a struct stays one, and so does the place of a variant out of a list.
pub(super) fn kept_address(declared: Fact, fact: &Fact) -> Fact {
    let address = fact.num() == Num::Address || is_struct(fact);
    match fact.by() {
        _ if declared.num() != Num::Is("i64") => declared,
        _ if address => Fact::number(Num::Address),
        By::Kept => declared.marked(By::Kept),
        _ => declared,
    }
}

/// The type of `left + right` and of `left - right` with the address of a struct or a string: the
/// address of a part, or the distance of two of them. Two such values have neither.
pub(super) fn address_sum(symbol: &str, left: &Fact, right: &Fact) -> Option<Num> {
    let whole = |fact: &Fact| is_struct(fact) || is_text(fact);
    let address = |fact: &Fact| fact.num() == Num::Address || whole(fact);
    let number = |fact: &Fact| {
        fact.is_number() || plain(fact).is_some() || fact_class(fact) == Class::Unknown
    };
    match (symbol, address(left), address(right)) {
        ("+" | "-", true, false) if number(right) => Some(Num::Address),
        ("+", false, true) if number(left) => Some(Num::Address),
        ("+" | "-", true, true) if !(whole(left) && whole(right)) => Some(Num::Is("i64")),
        _ => None,
    }
}

/// The first part of a value with `fact` that does not fit where `declared` is declared: an enum
/// or a record where a number is, and a number or another enum where an enum is.
fn misfit(declared: &Fact, fact: &Fact, constant: Option<i64>) -> Option<(String, bool)> {
    let part = |declared: &Fact, fact: &Fact| misfit(declared, fact, None);
    let (number, most) = match declared.num().most() {
        1 => match fact {
            Fact::Enum(of, _) => {
                let name = shown(&of.name);
                let text = format!("a `bool`, as `e == {name}::A` or a `match` gives");
                (text, 1)
            }
            _ => ("a `bool`".to_string(), 1),
        },
        i64::MAX => ("a number".to_string(), i64::MAX),
        most => (format!("a number of at most {most}"), most),
    };
    match (declared, fact) {
        // The result of a function declared `-> ()` is read as what it gives, as before.
        (Fact::NotStr(_), Fact::Tuple(parts, _)) if parts.is_empty() => None,
        (_, fact) if fact.is_elsewhere() => None,
        (to, _) if to.is_number() && plain(fact).is_some_and(|count| count - 1 <= most) => None,
        (Fact::NotStr(_), fact) if declared.num().is_wide() && is_struct(fact) => None,
        (
            Fact::NotStr(_),
            Fact::Enum(..)
            | Fact::Record(_)
            | Fact::Boxed(_)
            | Fact::Tuple(..)
            | Fact::Sum(..)
            | Fact::Enums
            | Fact::Mixed,
        ) => {
            let text = format!("{number}, and this is a value of {}", named(fact)?);
            Some((text, matches!(fact, Fact::Enum(..)) && most > 1))
        }
        (Fact::Enum(a, _), Fact::Enum(b, _)) if a == b => None,
        (Fact::Enum(..), _) => {
            let found = match (takes(declared, fact, constant), fact) {
                (Ok(true), _) => return None,
                (Err(value), _) => format!("{value} is the number of no variant"),
                (_, Fact::NotStr(_) | Fact::Str(_)) => "this is none".to_string(),
                _ => format!("this is one of {}", named(fact)?),
            };
            Some((
                format!("a value of {}, and {found}", named(declared)?),
                false,
            ))
        }
        (Fact::Elems(d, _), Fact::Elems(f, _)) if **d != Fact::Never => part(d, f),
        (Fact::Map(d, _), Fact::Map(f, _)) | (Fact::Vec(d), Fact::Vec(f)) => part(d, f),
        (Fact::Sum(d, e, _), Fact::Sum(f, g, _)) => part(d, f).or_else(|| part(e, g)),
        (Fact::Tuple(d, _), Fact::Tuple(f, _)) => d.iter().zip(f).find_map(|(d, f)| part(d, f)),
        _ => None,
    }
}

impl Decls {
    /// Record a value with `fact` that stands where `declared` is declared and does not fit.
    pub(super) fn place(&self, declared: &Fact, fact: &Fact, value: &Node, env: &Env) {
        self.note_open(declared, fact);
        self.fits(declared, fact, value, env);
    }

    /// The same for an argument of a function of std, which hands a list on or not.
    pub(super) fn fits(&self, declared: &Fact, fact: &Fact, value: &Node, env: &Env) {
        self.place_payload(declared, value, env);
        let built = self.wanted_variant(declared, value, env);
        let fact = built.as_ref().unwrap_or(fact);
        let number = self.as_number(declared, fact, value, env);
        let fact = number.as_ref().unwrap_or(fact);
        self.note_shape(declared, fact);
        if self.is_place(declared, fact) {
            return;
        }
        if !(self.is_address(value) && is_record(fact)) {
            let constant = plain(declared).and_then(|_| self.constant(value, env));
            let found = misfit(declared, fact, constant);
            let to_bool = declared.is_number() && declared.num().most() == 1;
            if found.is_some()
                && (self.keeps(declared, fact, value, env) || to_bool && self.is_truth(fact, 1))
            {
                return;
            }
            self.misplace(found, self.holder(value, fact, env).span());
        }
    }

    /// What each value of `node`, an enum or one constant, runs as, with its number.
    fn runs(&self, fact: &Fact, node: &Node, env: &Env) -> Option<BTreeMap<i64, i64>> {
        match fact {
            Fact::Enum(of, _) => self.tags(&of.name),
            fact if fact.is_number() => self.constant(node, env).map(|n| BTreeMap::from([(n, n)])),
            _ => None,
        }
    }

    /// Has each value of `node` the same place and the same number in the enum `to`?
    pub(super) fn keeps(&self, to: &Fact, fact: &Fact, node: &Node, env: &Env) -> bool {
        let Fact::Enum(of, _) = to else {
            return false;
        };
        let both = self.tags(&of.name).zip(self.runs(fact, node, env));
        both.is_some_and(|(to, from)| from.iter().all(|(tag, number)| to.get(tag) == Some(number)))
    }

    /// Is the place of each value of the enum 0 where its number is, and at most `most`? Then the
    /// place is the right answer to "is it 0?".
    pub(super) fn is_truth(&self, fact: &Fact, most: i64) -> bool {
        let Fact::Enum(of, _) = fact else {
            return false;
        };
        let right = |(tag, number): (&i64, &i64)| (*tag == 0) == (*number == 0) && *tag <= most;
        self.tags(&of.name).is_some_and(|all| all.iter().all(right))
    }

    /// Does `symbol` give for the places of its operands what it gives for their numbers, for each
    /// pair of values?
    fn right_by_place(
        &self,
        symbol: &str,
        facts: &[Option<Fact>; 2],
        node: &Node,
        env: &Env,
    ) -> bool {
        let mut enums = facts
            .iter()
            .flatten()
            .filter(|f| matches!(f, Fact::Enum(..)));
        if matches!(symbol, "!" | "&&" | "||") {
            return enums.all(|fact| self.is_truth(fact, i64::MAX));
        }
        let ([Some(a), Some(b)], Some((_, _, [Some(left), Some(right)]))) = (facts, operator(node))
        else {
            return false;
        };
        let both = self.runs(a, left, env).zip(self.runs(b, right, env));
        both.is_some_and(|(a, b)| a.iter().all(|x| b.iter().all(|y| same(symbol, x, y))))
    }

    pub(super) fn misplace(&self, found: Option<(String, bool)>, span: Span) {
        if let Some((text, plain)) = found {
            self.report(refused(RefusedKind::Place(plain), span, text));
        }
    }

    /// The function that holds the values at a wrong place which were found last.
    pub(super) fn own_misplaced(&self, owner: Option<&str>) {
        let mut found = self.misplaced.borrow_mut();
        let new = found.values_mut().filter(|r| r.function.is_none());
        new.for_each(|refused| refused.function = owner.map(str::to_string));
    }

    /// The refusal of `node` itself, when it is a border that its operand does not pass.
    pub(super) fn border(&self, node: &Node, env: &Env) -> Option<Refused> {
        let number =
            |node: &Node| self.place(&Fact::NUMBER, &self.value_fact(node, env), node, env);
        match node {
            Node::As { expr, ty, span } => self.cast(expr, ty, *span, env),
            Node::Const { ty, value, .. } => {
                self.let_fact(ty.as_ref(), value, env);
                self.constant_parts(value, env)
            }
            Node::If { cond, .. } | Node::While { cond, .. } | Node::Assert { cond, .. } => {
                self.condition(cond, env);
                None
            }
            Node::For { start, end, .. } => {
                number(start);
                number(end);
                None
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                let fact = self.value_fact(scrutinee, env);
                for arm in arms {
                    self.check_pattern(&arm.pattern, fact.clone(), scrutinee, env);
                    self.guard(arm, fact.clone(), env);
                }
                None
            }
            Node::IndexAccess {
                receiver, index, ..
            }
            | Node::IndexAssign {
                receiver, index, ..
            } => self.index(receiver, index, env),
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } if matches!(&**method, "get" | "set") => self.index(receiver, args.first()?, env),
            _ => self.on_operands(node, env),
        }
    }

    pub(super) fn operator(&self, node: &Node, env: &Env) -> Option<Refused> {
        let (symbol, span, operands) = operator(node)?;
        let equality = matches!(symbol, "==" | "!=");
        if self.table_result(node, env).is_some() {
            return None;
        }
        let facts = operands.map(|operand| operand.map(|node| self.value_fact(node, env)));
        let facts = self.meeting(operands, facts, env);
        if has_float_arrays(symbol, facts.iter().flatten()) {
            return None;
        }
        if let Some((kind, what)) = taken_by_none(symbol, &facts) {
            return Some(refused(kind, span, what));
        }
        // `c != 0` and `!c` ask for the null that ends a list; an address is no number else.
        let null = operands
            .iter()
            .flatten()
            .any(|node| super::slots::is_null(node));
        let record = |fact: &Fact| matches!(fact, Fact::Record(_) | Fact::Vec(_));
        let handle = |fact: &Fact| match fact {
            Fact::Sum(..) => fact.by() < By::Path,
            _ => record(fact) || matches!(fact, Fact::Map(..)),
        };
        let asks_null = symbol == "!" || (equality && null);
        // `c != end` asks for a number that a list ends with, or for the address in an integer, and
        // `c > 0` for the null again. A type that is not known is no reason for a refusal.
        let number = |fact: &Fact| {
            (fact.is_number() && !is_unit(fact)) || fact_class(fact) == Class::Unknown
        };
        let asks = |is: &dyn Fn(&Fact) -> bool| facts.iter().flatten().any(is);
        let orders = matches!(symbol, "<" | "<=" | ">" | ">=");
        let asks_number = asks(&record) && ((equality && asks(&number)) || (orders && null));
        let unit = |fact: &Fact| matches!(fact, Fact::Enum(..)) && plain(fact).is_none();
        if asks_number
            || (asks_null && facts.iter().flatten().any(handle))
            || (self.is_address(node) && !facts.iter().flatten().any(unit))
        {
            return None;
        }
        if matches!(&facts, [Some(left), Some(right)] if address_sum(symbol, left, right).is_some())
        {
            return None;
        }
        if uses_text(symbol, &facts, null) {
            return Some(refused(RefusedKind::Text(symbol), span, String::new()));
        }
        if let (true, [Some(left), Some(right)]) = (equality, operands) {
            if let Some(shape) = self.compared(left, right, env) {
                let found = shape.err().and_then(|why| refused_at(node, why));
                return found.map(|refused| with_way(refused, &facts));
            }
        }
        // A value of one of two enums is this variant or it is not.
        let one_of = |a: &Option<Fact>, b: &Option<Fact>| {
            matches!((a, b), (Some(Fact::Enums), Some(Fact::Enum(..))))
        };
        if equality && (one_of(&facts[0], &facts[1]) || one_of(&facts[1], &facts[0])) {
            return None;
        }
        // The variants of one enum stand in order, unless their numbers do not rise.
        let two = matches!(&facts, [Some(Fact::Enum(a, _)), Some(Fact::Enum(b, _))] if a != b);
        let orders = orders && !two;
        for fact in facts.iter().flatten() {
            // A result declared `-> ()` that is a number is calculated with, as before.
            if matches!(fact, Fact::Tuple(parts, _) if parts.is_empty()) && !equality {
                continue;
            }
            let takes = match (fact, &facts) {
                _ if plain(fact).is_some() => true,
                (Fact::Enum(..), _) if equality => true,
                // Each value of a record without fields runs as the number 0.
                (Fact::Record(name), [Some(a), Some(b)])
                    if a == b || a.is_number() || b.is_number() =>
                {
                    self.has_no_field(name)
                }
                (Fact::Enum(a, _), [Some(Fact::Enum(..)), Some(Fact::Enum(..))]) if orders => {
                    a.run.is_some() || self.rises(&a.name)
                }
                (Fact::Enum(..), _) => self.right_by_place(symbol, &facts, node, env),
                // Two units, or two tuples of one element, which run as their elements.
                _ => equality && (is_compound(fact) || self.are_fieldless(&facts)),
            };
            if let (Some(name), false) = (named(fact), takes) {
                let later = equality && matches!(fact, Fact::Elems(_, _));
                let refused = refused(RefusedKind::Operator(symbol, later), span, name);
                return Some(with_way(refused, &facts));
            }
        }
        // A type that is not known is no reason for a refusal: the operator stays.
        let [Some(a), Some(b)] = &facts else {
            return None;
        };
        let enums = matches!(a, Fact::Enum(..)) || matches!(b, Fact::Enum(..));
        let number =
            |a: &Fact, b: &Fact| (a.is_number() || plain(a).is_some()) && plain(b).is_some();
        if !equality || !enums || a == b || number(a, b) || number(b, a) {
            return None;
        }
        if self.is_place(a, b) || self.is_place(b, a) {
            return None;
        }
        if self.right_by_place(symbol, &facts, node, env) {
            return None;
        }
        let other = |fact: &Fact| match fact {
            Fact::NotStr(_) => Some("a number".to_string()),
            Fact::Str(_) => Some("a string".to_string()),
            fact => named(fact),
        };
        let names = format!("{} and {}", other(a)?, other(b)?);
        Some(refused(RefusedKind::Compare(symbol), span, names))
    }

    fn cast(&self, expr: &Node, ty: &TypeAnn, span: Span, env: &Env) -> Option<Refused> {
        let from = self.value_fact(expr, env);
        self.note_cast(&from, &self.typed_fact(ty));
        // A type parameter hides a type of its name.
        if !matches!(ty, TypeAnn::Named(name) if env.contains_key(&generic("", name))) {
            if let TypeAnn::Named(name) = self.resolve(ty) {
                if let Some(to) = self.enum_fact(&name) {
                    let name = named(&to)?;
                    let name = match takes(&to, &from, self.constant(expr, env)) {
                        Ok(true) => return None,
                        _ if self.keeps(&to, &from, expr, env) => return None,
                        Ok(false) => name,
                        Err(value) => {
                            format!("{name} from {value}, which is the number of no variant")
                        }
                    };
                    return Some(refused(RefusedKind::CastTo, span, name));
                }
            }
        }
        let to = self.fact_in(ty, env);
        // An `i64` may hold the address of a struct; a number that the source gives is none.
        let given = self.constant(expr, env).is_some_and(|number| number != 0);
        if matches!(to, Fact::Record(_)) && from.is_number() && given {
            return Some(refused(RefusedKind::CastTo, span, named(&to)?));
        }
        // The address of a record is a number of 64 bits: `(p as i64) + 8` is the one of a part.
        let address = match from {
            Fact::Record(_) => is_struct(&from),
            _ => !matches!(from, Fact::Boxed(_) | Fact::Enums | Fact::Mixed),
        };
        let holds = self.is_address(expr) || (address && to.num().is_wide());
        let whole = !holds && is_record(&from) && to.is_number();
        let ty = self.resolve(ty);
        let float = matches!(ty, TypeAnn::ScalarF64 | TypeAnn::ScalarF32) && plain(&from).is_some();
        let unit = matches!(from, Fact::Enum(..)) && !is_integer(&ty) && !float;
        (whole || unit)
            .then(|| named(&from))?
            .map(|name| refused(RefusedKind::CastFrom, span, name))
    }

    fn index(&self, receiver: &Node, index: &Node, env: &Env) -> Option<Refused> {
        let of = self.value_fact(receiver, env);
        let fact = self.value_fact(index, env);
        let counts = matches!(of, Fact::Elems(_, _) | Fact::Vec(_) | Fact::Str(_));
        let unit = matches!(fact, Fact::Enum(..)) && plain(&fact).is_none();
        (counts && (unit || is_record(&fact)))
            .then(|| named(&fact))?
            .map(|name| refused(RefusedKind::Index(unit), index.span(), name))
    }

    /// Record a pattern of `declared` for a value with `fact`. Two enums of one name in two modules
    /// have other tags, so an arm of the other one never matches: it is no wrong value.
    pub(super) fn pattern_place(&self, declared: &Fact, fact: &Fact, span: Span) {
        let found = match (declared, fact) {
            (
                Fact::Record(a) | Fact::Boxed(a) | Fact::Enum(Units { name: a, .. }, _),
                Fact::Record(b) | Fact::Boxed(b) | Fact::Enum(Units { name: b, .. }, _),
            ) if a.rsplit('.').next() == b.rsplit('.').next() => None,
            // An arm of the enum that the value has not is not taken.
            (Fact::Enum(..), Fact::Enums) => None,
            // Nor is one that a number has not.
            (Fact::Enum(..), other) if other.is_number() && plain(declared).is_some() => None,
            // An integer of 64 bits may be the address of the value (`vec_get`).
            (Fact::Record(_) | Fact::Boxed(_), other)
                if other.is_number() && !other.num().is_wide() && !is_unit(other) =>
            {
                Some("a number".to_string())
            }
            (
                Fact::Record(_) | Fact::Boxed(_),
                Fact::Record(_) | Fact::Boxed(_) | Fact::Enum(..),
            ) if declared != fact => named(fact),
            (Fact::Enum(a, _), Fact::Enum(b, _)) if a != b => named(fact),
            _ => return self.misplace(misfit(declared, fact, None), span),
        };
        let texts = named(declared).zip(found);
        let text = texts.map(|(a, b)| (format!("a value of {a}, and this is {b}"), false));
        self.misplace(text, span);
    }
}

/// Does `symbol` give one value for two places and for their two numbers? `x` and `y` are a place
/// and its number.
fn same(symbol: &str, x: (&i64, &i64), y: (&i64, &i64)) -> bool {
    let gives = |x: &i64, y: &i64| match symbol {
        "==" | "!=" => Some(i64::from(x == y)),
        "<" | ">=" => Some(i64::from(x < y)),
        ">" | "<=" => Some(i64::from(x > y)),
        "-" => Some(x.wrapping_sub(*y)),
        _ => None,
    };
    let places = gives(x.0, y.0);
    places.is_some() && places == gives(x.1, y.1)
}

fn is_integer(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI32 | TypeAnn::ScalarI64 | TypeAnn::ScalarU32 => true,
        TypeAnn::Named(name) => matches!(
            name.as_str(),
            "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "usize" | "isize"
        ),
        _ => false,
    }
}

pub(super) fn refused(kind: RefusedKind, span: Span, what: String) -> Refused {
    Refused {
        op: BinOp::Eq,
        kind,
        span,
        function: None,
        what,
    }
}

/// The text between two operands, which holds the operator.
fn between(left: &Node, right: &Node) -> Span {
    Span::new(left.span().end(), right.span().start())
}
