// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The operators that two strings and an exact number of std do not have, and the code, the message
//! and the help of each refusal of the pass.

use super::borders::{is_struct, named};
use super::facts::Fact;
use super::forms;
use super::kinds::two_kinds;
use super::{Refused, RefusedKind, truths};
use crate::ast::BinOp;

mod later;
pub(crate) use later::{LATER, LATER_IS_REFUSED, refusal_message};
#[cfg(feature = "std-surface")]
mod float_prints;
#[cfg(feature = "std-surface")]
pub(super) use float_prints::float_prints;

/// How the refusal of the print of a stored text ends (see `elements`).
pub(super) const PRINTED: &str = "a string that is printed";

/// The exact numbers of the standard library, by their full names.
const EXACT: [&str; 2] = ["std.bignum.BigInt", "std.rational.Rat"];

/// Is it a `BigInt` or a `Rat`? They take no operator, also not beside a number: they are new,
/// with functions.
pub(super) fn is_exact(fact: &Fact) -> bool {
    matches!(fact, Fact::Record(name) if EXACT.contains(&name.as_str()))
}

/// The refusal of `symbol` on operands with `facts` that no number beside them allows. Two strings
/// have `==` and `!=` only: the others used their addresses.
pub(super) fn taken_by_none(
    symbol: &'static str,
    facts: &[Option<Fact>; 2],
) -> Option<(RefusedKind, String)> {
    let joins = matches!(symbol, "+" | "<" | "<=" | ">" | ">=");
    if joins && facts.iter().all(|fact| *fact == Some(Fact::STR)) {
        return Some((RefusedKind::Strings(symbol), String::new()));
    }
    let exact = facts.iter().flatten().find(|fact| is_exact(fact))?;
    Some((RefusedKind::Operator(symbol, false), named(exact)?))
}

/// `refused`, whose message names the way for the same record: the addresses were compared, and a
/// cast to `i64` says so. A value of an enum has no such cast. Of an array the elements are meant.
pub(super) fn with_way(refused: Refused, facts: &[Option<Fact>; 2]) -> Refused {
    let address = |fact: &Fact| match fact {
        Fact::Tuple(parts, _) => !parts.is_empty(),
        Fact::Elems(element, _) => **element != Fact::Never,
        fact => is_struct(fact) || matches!(fact, Fact::Map(..) | Fact::Sum(..)),
    };
    match refused.kind {
        RefusedKind::Operator(symbol @ ("==" | "!="), later)
            if facts.iter().flatten().all(address) =>
        {
            let kind = RefusedKind::Same(symbol, later);
            Refused { kind, ..refused }
        }
        _ => refused,
    }
}

impl RefusedKind {
    /// Whether this refuses a `print` operand. Only a runnable artifact
    /// refuses one (see `print_blockers`): the interpreter prints every value.
    pub(crate) fn is_print(self) -> bool {
        matches!(
            self,
            Self::PrintAggregate(_) | Self::PrintUntyped | Self::PrintNumber(_)
        )
    }
}

impl Refused {
    /// Whether this is a warning: the program is built as it would be without it.
    pub(crate) fn warns(&self) -> bool {
        matches!(
            self.kind,
            RefusedKind::ReadAs(_)
                | RefusedKind::AddressLeaves
                | RefusedKind::Said(_)
                | RefusedKind::Soon(_)
        ) || !LATER_IS_REFUSED && self.is_later()
    }
}

/// The `E2038` message for `refused`, naming the byte-wise std function.
fn message(refused: &Refused) -> String {
    let symbol = if refused.op == BinOp::Eq { "==" } else { "!=" };
    let operands = match refused.kind {
        RefusedKind::Mixed => "a string with an operand not known to be a string",
        RefusedKind::Untyped => {
            "two operands whose types are not known at compile time, so both may be strings"
        }
        RefusedKind::Pattern => {
            return "a string literal `match` pattern is compared with a scrutinee not known \
                    to be a string; it would compare a handle or read an integer as a \
                    string record — use `string_eq(s, \"...\")` for byte-wise equality"
                .to_string();
        }
        RefusedKind::Member => {
            return "`.length` reads a member of a string, which no string record has, and \
                    no backend lowers the read — use `string_len(s)` for the byte length"
                .to_string();
        }
        RefusedKind::Cast => {
            return "`as string` casts an integer other than the null handle `0`; no string \
                    record is at that address, and `==` or a std.string function would read \
                    one through it"
                .to_string();
        }
        RefusedKind::PrintAggregate(kind) => {
            return format!(
                "`print` of {kind}: a runnable artifact would write its handle as an \
                 integer, not its contents"
            );
        }
        RefusedKind::PrintUntyped => {
            return "`print` of a value whose type is not known at compile time: it may be \
                    a string, and a runnable artifact would write its handle as an integer"
                .to_string();
        }
        RefusedKind::PrintNumber(name) => {
            return format!(
                "`{name}` of this value is not supported in a runnable artifact: `print` and \
                 `println` write a string or an `i64`, `eprint` and `eprintln` a string"
            );
        }
        RefusedKind::Operator(symbol, later) | RefusedKind::Same(symbol, later) => {
            let name = &refused.what;
            let text = match later {
                true => format!("`{symbol}` on {name} is not built yet"),
                false => format!("the operator `{symbol}` does not take a value of {name}"),
            };
            return match refused.kind {
                RefusedKind::Same(..) if name == "an array" => {
                    format!("{text}; compare the elements in a loop")
                }
                RefusedKind::Same(..) => {
                    format!("{text}; for the same record write `a as i64 {symbol} b as i64`")
                }
                _ if name == "an array" && !matches!(symbol, "<" | "<=" | ">" | ">=") => {
                    format!("{text}; write a loop over the indexes, or fixed arrays `[T; N]`")
                }
                _ => text,
            };
        }
        RefusedKind::Strings("+") => {
            return "the operator `+` does not join two strings; use `string_push_str(a, b)` \
                    from std.string"
                .to_string();
        }
        RefusedKind::Strings(symbol) => {
            return format!(
                "the operator `{symbol}` does not order two strings: a string has `==` and \
                 `!=` only; order the bytes with `string_cmp(a, b)` from std.string_text"
            );
        }
        RefusedKind::Text("*") => return forms::TIMES.to_string(),
        RefusedKind::Text(symbol) => {
            return format!(
                "the operator `{symbol}` takes numbers and not a text (`String`): it would use the \
                 address of the text — `big_to_i64(big_parse(s).value)` from std.bignum and \
                 std.bignum_text gives the number in a text"
            );
        }
        RefusedKind::OperatorUnknown(symbol) => {
            return format!(
                "the type of an operand of `{symbol}` is not known, so it may be the address of a \
                 record"
            );
        }
        RefusedKind::Compare(symbol) => {
            let name = &refused.what;
            return format!("`{symbol}` compares two types: {name}");
        }
        RefusedKind::Parts(symbol) => {
            let name = &refused.what;
            return format!("`{symbol}` compares values of two types: {name}");
        }
        RefusedKind::OpenPayload(symbol) => {
            return format!("no operand of `{symbol}` gives the type of a payload");
        }
        RefusedKind::NoValue(symbol) => {
            return format!("`{symbol}` compares the results of two functions without a value");
        }
        RefusedKind::Place(_) | RefusedKind::Type | RefusedKind::TypeLater => {
            let name = &refused.what;
            return format!("expected {name}");
        }
        RefusedKind::UnknownType => return later::unknown_type(&refused.what),
        RefusedKind::AddressLeaves => {
            return "an address leaves here as a number, and it differs from run to run".into();
        }
        RefusedKind::Said(_) => return refused.what.clone(),
        RefusedKind::Truth
        | RefusedKind::OnTruth(_)
        | RefusedKind::Soon(_)
        | RefusedKind::Arity
        | RefusedKind::IndexKind => return truths::message(refused),
        RefusedKind::ReadAs(false) => {
            let name = &refused.what;
            return format!(
                "expected {name}: a value of another type is stored here, and a read of it as \
                 the declared type can give a wrong value"
            );
        }
        RefusedKind::ReadAs(true) => {
            let name = &refused.what;
            return format!(
                "expected {name}: the place holds the handle of the text, not the number that is \
                 written in it"
            );
        }
        RefusedKind::Index(_) => {
            let name = &refused.what;
            return format!("an index is a number, and this is a value of {name}");
        }
        RefusedKind::Names(names, parts) => {
            return format!(
                "tuple destructuring binds {names} name(s) but the value is a {parts}-element \
                 tuple; the binder count must match the tuple arity"
            );
        }
        RefusedKind::Constant => {
            return crate::type_checker::resolve::name_rules::constant_changes(&refused.what);
        }
        RefusedKind::CastFrom => {
            let name = &refused.what;
            return format!("there is no cast of a value of {name} to this type");
        }
        RefusedKind::CastTo => {
            let name = &refused.what;
            return format!("there is no cast to {name}");
        }
        RefusedKind::Callee("E2038") => {
            let callee = refused.function.as_deref().unwrap_or("?");
            return format!(
                "`{callee}`, defined in another module of this project, compares two \
                 operands that may be strings or have no value (refused there with E2038); it \
                 would compare handles, not bytes — use `string_eq(a, b)` for byte-wise equality"
            );
        }
        RefusedKind::Callee(code) => {
            let callee = refused.function.as_deref().unwrap_or("?");
            return format!(
                "`{callee}`, defined in another module of this project, is refused there with {code}"
            );
        }
    };
    format!(
        "`{symbol}` compares {operands}; it would compare handles, not bytes, and \
         report equal text as unequal — use `string_eq(a, b)` for byte-wise equality"
    )
}

/// The diagnostic code of `refused`: `E6009` for a string member read, the print key for a `print`
/// operand, the code of a border of `super::borders` or `E2620`, and `E2038` for a comparison.
pub(crate) fn refusal_code(refused: &Refused) -> &'static str {
    match refused.kind {
        _ if refused.is_later() && refused.warns() => crate::diagnostics::NARROWING_CODE,
        RefusedKind::Member => crate::type_checker::lowering_refusals::E_STRING_MEMBER,
        kind if kind.is_print() => crate::type_checker::lowering_refusals::E_PRINT_OPERAND,
        RefusedKind::Operator(..)
        | RefusedKind::Same(..)
        | RefusedKind::Strings(_)
        | RefusedKind::Text(_)
        | RefusedKind::OperatorUnknown(_)
        | RefusedKind::Index(_) => "E2005",
        RefusedKind::OnTruth(_) | RefusedKind::Arity | RefusedKind::IndexKind => "E2005",
        RefusedKind::Callee(code) => code,
        RefusedKind::Compare(_) | RefusedKind::Parts(_) => "E2004",
        RefusedKind::OpenPayload(_) => "E2003",
        RefusedKind::Place(_) | RefusedKind::Type | RefusedKind::TypeLater | RefusedKind::Truth => {
            "E2001"
        }
        RefusedKind::UnknownType => "E2002",
        RefusedKind::ReadAs(_) => crate::diagnostics::NARROWING_CODE,
        RefusedKind::Said(code) => code,
        RefusedKind::AddressLeaves | RefusedKind::Soon(_) => crate::diagnostics::VALUE_CHANGE_CODE,
        RefusedKind::Names(..) => "E2620",
        RefusedKind::CastFrom | RefusedKind::CastTo => "E2016",
        RefusedKind::Constant => crate::type_checker::resolve::UNDECLARED_ASSIGN_CODE,
        _ => crate::type_checker::lowering_refusals::E_STRING_EQUALITY_OPERAND,
    }
}

/// The `E2038` help text for `refused`.
pub(crate) fn refusal_help(refused: &Refused) -> &'static str {
    match refused.kind {
        RefusedKind::Mixed => {
            "give the other operand a `string` type (parameter, annotated binding, \
             field or function return) and store only strings (or the null handle \
             `0`) where `string` is declared, or compare bytes explicitly with \
             `string_eq(a, b)` from std.string"
        }
        RefusedKind::Untyped | RefusedKind::OperatorUnknown(_) => {
            "a declared type holds only while each value that is stored there has it: declare the \
             type where the value comes from, as in `let mut v: array<i64> = []`, \
             `let mut v: array<string> = []` or `let a: Option<i64> = Some(1)`, and store only \
             values of that type there; `string_eq(a, b)` from std.string compares two strings"
        }
        RefusedKind::Pattern => {
            "give the scrutinee a `string` type (parameter, annotated binding, \
             field or function return) and store only strings there, or test \
             it with `string_eq(s, \"...\")` from std.string"
        }
        RefusedKind::Member => {
            "call `string_len(s)` from std.string; std.string is a set of free \
             functions, and a string has no `.length` member"
        }
        RefusedKind::Cast => {
            "cast only a string or the null handle `0` to `string`; write text as a \
             string literal, or build it with the std.string functions"
        }
        RefusedKind::PrintAggregate(_) => {
            "print each scalar or string part on its own (`print(p.x)`), or run the \
             program with the `mind` interpreter"
        }
        RefusedKind::PrintUntyped => {
            "a declared type holds only while each value that is stored there has it: declare the \
             type where the value comes from, as in `let mut v: array<i64> = []` or, for text, \
             `let mut v: array<string> = []`, and store only values of that type there; an \
             integer of a type parameter is printed with a cast: `print(x as i64)`"
        }
        RefusedKind::Place(true) | RefusedKind::Index(true) => {
            "write the number of the variant with a cast: `E::A as i64`"
        }
        RefusedKind::Place(false) if refused.what.ends_with(PRINTED) => {
            "declare the list or the map with `string` elements"
        }
        RefusedKind::Type | RefusedKind::TypeLater => {
            "a place takes only a value of its declared type, and a record type is the same only by \
             its name: two records with the same fields are two types"
        }
        RefusedKind::Place(false) if two_kinds::help(&refused.what).is_some() => {
            two_kinds::help(&refused.what).unwrap_or_default()
        }
        RefusedKind::Place(false) | RefusedKind::Index(false) => {
            "read the value that this place needs: a field, an element, or a `match`"
        }
        RefusedKind::ReadAs(false) => {
            "write the value in the form of the declared type, such as `Some(..)` for an \
             `Option` or `P { .. }` for a record, or change the declared type"
        }
        RefusedKind::ReadAs(true) => {
            "read the text back with `x as string`; for the number that is written in it use \
             `big_to_i64(big_parse(s).value)` from std.bignum and std.bignum_text"
        }
        RefusedKind::UnknownType => "a name that no declaration gives a type is not an `i64`",
        RefusedKind::AddressLeaves => "write a number, as a field or an element of the value",
        RefusedKind::Said(crate::diagnostics::NARROWING_CODE) => {
            "write the field or call the function by name"
        }
        RefusedKind::Said(_) => "write one type: a cast, as `x as i64`, or the number itself",
        RefusedKind::Compare(_) => {
            "compare two values of one enum, or the number of a variant: `e as i64 == 6`"
        }
        RefusedKind::Parts(_) => {
            "both sides need one type, in each part: convert a part with `as`, or declare the \
             type of the other value (`let v: (i32, bool) = ...`)"
        }
        RefusedKind::OpenPayload(_) => {
            "declare the type of one value: `let v: Option<i64> = None;`"
        }
        RefusedKind::Names(..) => {
            "write one name for each element of the tuple, or read one element: `t.0`"
        }
        RefusedKind::CastFrom => {
            "only an enum without a value in any variant has a cast, and only to an integer type; \
             read the parts of any other value with a field or a `match`"
        }
        RefusedKind::NoValue(_) => "declare a result (`-> i64`) and return a value on every path",
        RefusedKind::Text("*") => forms::TIMES_HELP,
        RefusedKind::Text(_) => {
            "keep the value as a number (`let n: i64 = 5`), or read it out of the text; `ok` of \
             `big_parse(s)` is 0 for a text that is no number"
        }
        RefusedKind::Constant => "a constant keeps its value: change a `let mut`",
        RefusedKind::CastTo => "write the variant (`E::A`), or choose it with a `match`",
        RefusedKind::Operator(..) | RefusedKind::Same(..) => {
            "write the operator on the parts (`a.x == b.x && a.y == b.y`), or read the parts with \
             a `match`"
        }
        RefusedKind::PrintNumber(_) => {
            "write text, or write an integer to stdout with a cast: `println(x as i64)`"
        }
        RefusedKind::Strings(_) => {
            "`string_push_str(a, b)` returns the joined text; compare strings with `==` or \
             `string_eq(a, b)` from std.string"
        }
        kind @ (RefusedKind::Truth
        | RefusedKind::OnTruth(_)
        | RefusedKind::Soon(_)
        | RefusedKind::Arity
        | RefusedKind::IndexKind) => truths::help(kind),
        RefusedKind::Callee(code) if code != "E2038" => {
            "`mindc check` of that module shows the place"
        }
        RefusedKind::Callee(_) => {
            "declare the compared slots `string` where strings are passed, or \
             compare bytes there with `string_eq(a, b)` from std.string; \
             `mindc build` reports the comparison in its own module"
        }
    }
}
