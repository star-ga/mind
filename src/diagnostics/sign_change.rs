// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warnings for a value that its place takes and a later release refuses without a cast: the
//! width of the place and the other sign, a C parameter of another integer type, or a narrower
//! place for an integer of a `let` without a written type. And `push_alias`, two names for the one
//! value that a push changed; `lost_change`, a `&mut` parameter with a new value;
//! `infinite_float`, a literal above the largest `f64`; an imported constant as a bare pattern
//! name that its arm uses; `unknown_attribute`, a misspelled name; `statement_word`, a `print`
//! beside the one of an import; `below_zero`, `x < 0` or `x >= 0` of an unsigned `x`; `no_value`,
//! a function that can come to its end without a value, and a read of one that may; `one_value`,
//! `{ a }` that is no set; `two_records`, a record of the file and one of an import with one name
//! and one method; `private_item`, an item without `pub` of another file; `print_order`, a `print`
//! that 0.10.8 wrote in another order. They refuse nothing.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::collections::BTreeSet;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Mutex;

use super::Severity;
use super::{ColorChoice, Diagnostic, DiagnosticEmitter, DiagnosticFormat};
use crate::type_checker::qualified_imports::PATTERN_BINDS_CODE;

pub(crate) const SIGN_CHANGE_CODE: &str = "sign_change";
pub(crate) const VALUE_CHANGE_CODE: &str = "value_change";
pub(crate) const NARROWING_CODE: &str = "narrowing";
pub(crate) const PUSH_ALIAS_CODE: &str = "push_alias";
pub(crate) const LOST_CHANGE_CODE: &str = "lost_change";
pub(crate) const NOT_MUTABLE_CODE: &str = "not_mutable";
pub(crate) const NO_VALUE_CODE: &str = "no_value";
pub(crate) const INFINITE_FLOAT_CODE: &str = "infinite_float";
pub(crate) const BELOW_ZERO_CODE: &str = "below_zero";
pub(crate) const UNKNOWN_ATTRIBUTE_CODE: &str = "unknown_attribute";
pub(crate) const STATEMENT_WORD_CODE: &str = "statement_word";
pub(crate) const ONE_VALUE_CODE: &str = "one_value";
pub(crate) const TWO_RECORDS_CODE: &str = "two_records";
pub(crate) const PRIVATE_ITEM_CODE: &str = "private_item";
pub(crate) const HIDDEN_CALL_CODE: &str = "hidden_call";
pub(crate) const PRINT_ORDER_CODE: &str = "print_order";

/// Is a form refused where the check cannot decide whether its value is right? This release
/// refuses what is surely wrong and warns of the rest; release 0.11 refuses both.
#[cfg(feature = "std-surface")]
const REFUSES_UNDECIDED: bool = false;

/// The report `message` with the code `code` for a value that is surely wrong (`sure`), or that
/// the check cannot decide.
#[cfg(feature = "std-surface")]
pub(crate) fn judged(sure: bool, message: String, code: &'static str) -> (String, &'static str) {
    if sure || REFUSES_UNDECIDED {
        (message, code)
    } else {
        let later = "; it is a warning now, and release 0.11 refuses it";
        (message + later, VALUE_CHANGE_CODE)
    }
}

/// What a report says of a number that a place would follow as an address.
#[cfg(feature = "std-surface")]
pub(crate) const READ_AS_ADDRESS: &str =
    " cannot hold a number: it would be read as the address of ";

/// How the warning for the value begins that a `main` without a result type ends in: the native
/// build tells it too.
#[cfg(feature = "std-surface")]
pub(crate) const LOST_STATUS: &str =
    "`fn main` has no result type, so the status of the program is 0";

/// What the warning says of a number above the largest `i64` whose 64 bits the program calculates
/// with: the native build tells it too.
#[cfg(feature = "std-surface")]
pub(crate) const HIGH_BITS: &str = "from 0.11 on it is the number";

/// What that warning says where a loop counts to the number. A native loop counts with signed
/// numbers, so the native build refuses the program.
#[cfg(feature = "std-surface")]
pub(crate) const LOOP_BOUND: &str = "is the bound of a loop over";

/// Whether `code` is one of these warnings.
pub(crate) fn only_warns(code: &str) -> bool {
    matches!(
        code,
        SIGN_CHANGE_CODE
            | VALUE_CHANGE_CODE
            | NARROWING_CODE
            | PUSH_ALIAS_CODE
            | STATEMENT_WORD_CODE
    ) || matches!(
        code,
        LOST_CHANGE_CODE
            | NOT_MUTABLE_CODE
            | NO_VALUE_CODE
            | INFINITE_FLOAT_CODE
            | PATTERN_BINDS_CODE
            | UNKNOWN_ATTRIBUTE_CODE
            | BELOW_ZERO_CODE
            | ONE_VALUE_CODE
            | TWO_RECORDS_CODE
            | PRIVATE_ITEM_CODE
            | HIDDEN_CALL_CODE
            | PRINT_ORDER_CODE
    )
}

/// The severity of a diagnostic with `code`.
pub(crate) fn severity_of(code: &str) -> Severity {
    if only_warns(code) {
        Severity::Warning
    } else {
        Severity::Error
    }
}

/// Drop each warning that stands at the place of an error, or of an earlier warning. Then drop
/// the report of a value that is no number (E2001) in an expression that E2036 refuses already:
/// that one names the element and its type.
#[cfg(feature = "std-surface")]
pub(crate) fn settle(found: &mut Vec<Diagnostic>) {
    let whole = |d: &Diagnostic| d.span.as_ref().map(|at| (at.line, at.column, at.length));
    // A number in the place of an address: the rule of the place names the form to write, and the
    // flow of the addresses says it a second time.
    let told = found
        .iter()
        .filter(|d| !only_warns(d.code) && d.message.contains(READ_AS_ADDRESS));
    let told: BTreeSet<_> = told.filter_map(whole).collect();
    found.retain(|d| {
        !d.message.starts_with("type mismatch: expected a ")
            || whole(d).is_none_or(|at| !told.contains(&at))
    });
    let elements = found.iter().filter(|d| d.code == "E2036");
    let elements: BTreeSet<_> = elements.filter_map(whole).collect();
    let within = |at: &(usize, usize, usize)| {
        let holds =
            |e: &(usize, usize, usize)| e.0 == at.0 && e.1 <= at.1 && at.1 + at.2 <= e.1 + e.2;
        elements.iter().any(holds)
    };
    let of_value = |text: &str| {
        text.starts_with("expected a number") || text.contains(" gets the address of ")
    };
    // The other way of a value whose first way is no element.
    let lines: BTreeSet<_> = elements.iter().map(|at| at.0).collect();
    let of_way = |d: &Diagnostic| {
        d.message.starts_with("expected one type on each way")
            && d.span.as_ref().is_some_and(|at| lines.contains(&at.line))
    };
    found.retain(|d| {
        let said = of_value(&d.message) && whole(d).is_some_and(|at| within(&at));
        d.code != "E2001" || !(said || of_way(d))
    });
    // A tuple of one where its element is meant is named at its own place; the rule about
    // numbers says it a second time about the value around it.
    let ones = found.iter().filter(|d| d.message.contains("tuple of one"));
    let ones: Vec<_> = ones.filter_map(whole).collect();
    found.retain(|d| {
        d.code != "E2001"
            || !d.message.starts_with("expected a number")
            || whole(d).is_none_or(|(line, column, length)| {
                let inside = |at: &(usize, usize, usize)| {
                    at.0 == line && (column..column + length).contains(&at.1)
                };
                !ones.iter().any(inside)
            })
    });
    // A value in parentheses that a list element cannot hold: the rule of the elements names it at
    // the parenthesis, so the report about the value inside says it a second time.
    let stored = found.iter().filter(|d| d.code == "E2001");
    let stored = stored.filter(|d| d.message.contains("in this collection, and this is"));
    let stored: Vec<_> = stored.filter_map(whole).collect();
    found.retain(|d| {
        !d.message.starts_with("an array element of type")
            || whole(d).is_none_or(|(line, column, _)| {
                let around = |at: &(usize, usize, usize)| {
                    at.0 == line && at.1 < column && column < at.1 + at.2
                };
                !stored.iter().any(around)
            })
    });
    let place = |d: &Diagnostic| d.span.as_ref().map(|at| (at.line, at.column));
    // A number at a name of a record type and a slice argument have a rule of their own.
    let own = |d: &&Diagnostic| matches!(d.code, "E2026" | "E2032" | "E2034");
    let own: BTreeSet<_> = found.iter().filter(own).filter_map(place).collect();
    let by_name =
        |d: &Diagnostic| d.code == "E2001" && d.message.starts_with("expected the type `");
    found.retain(|d| !by_name(d) || place(d).is_none_or(|at| !own.contains(&at)));
    let errors = found.iter().filter(|d| !only_warns(d.code));
    let mut taken: BTreeSet<_> = errors.filter_map(place).collect();
    found.retain(|d| !only_warns(d.code) || place(d).is_none_or(|at| taken.insert(at)));
}

/// Is `source` a module of std that this compiler carries? A program that imports it can not repair
/// it, so it gets no warning of it: `mindc check` of the file itself gives them.
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
fn is_carried(found: &[Diagnostic], source: &str) -> bool {
    let file = found.iter().find_map(|d| d.span.as_ref()?.file.as_deref());
    let module = file.filter(|name| name.starts_with("std."));
    module.and_then(crate::project::stdlib::std_source) == Some(source)
}

#[cfg(not(any(feature = "cross-module-imports", feature = "std-surface")))]
fn is_carried(_: &[Diagnostic], _: &str) -> bool {
    false
}

/// The list of the type check without these warnings, which are printed: a program that has only
/// them is built and run. Each value of a source is named one time in a process, however many
/// passes and modules read it.
pub(crate) fn report_sign_changes(found: Vec<Diagnostic>, source: &str) -> Vec<Diagnostic> {
    static SEEN: Mutex<BTreeSet<(u64, usize, usize)>> = Mutex::new(BTreeSet::new());
    // The printer below asks the system if there is a terminal: not in each compile.
    if !found.iter().any(|d| only_warns(d.code)) {
        return found;
    }
    let (mut warnings, rest): (Vec<_>, Vec<_>) =
        found.into_iter().partition(|d| only_warns(d.code));
    if is_carried(&warnings, source) {
        return rest;
    }
    if !warnings.is_empty() {
        super::build_warnings::note(); // before the drop: an earlier build of this run may have said it
    }
    let mut text = DefaultHasher::new();
    source.hash(&mut text);
    let mut seen = SEEN.lock().unwrap_or_else(|held| held.into_inner());
    warnings.retain(|d| {
        d.span
            .as_ref()
            .is_none_or(|at| seen.insert((text.finish(), at.line, at.column)))
    });
    let emitter = DiagnosticEmitter::new(DiagnosticFormat::Human, ColorChoice::Auto);
    emitter.emit_all(&warnings, Some(source));
    rest
}
