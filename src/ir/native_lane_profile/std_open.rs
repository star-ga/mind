// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The functions of std that a program may call although a record of std stands behind them.
//!
//! The records of std are closed: a program makes none, reads no field of one, and a function
//! whose body makes one or takes one is refused in its own text (`lane.source.struct`,
//! `lane.type.named`), except below a function of this list. `String` is a type of the language;
//! its functions need the list only where a body makes a text by `String { .. }`.
//!
//! A function stands here when
//! - it changes none of its arguments and keeps none of them,
//! - a text that it gives back is a new one, and
//! - rows of `examples/mindc_mind/testdata/native_record_rows/ROWS.txt` (`std_open`, `std_open_text`)
//!   give one value on both back ends.

/// Module and name: a function of the program with such a name is another one.
pub(super) const OPEN: [(&str, &str); 8] = [
    ("cli", "args_from_os"),
    ("cli", "args_get"),
    ("cli", "args_len"),
    ("string", "string_slice_from"),
    ("string_edit", "string_from_i64"),
    ("string_edit", "string_pad_left"),
    ("string_edit", "string_parse_i64"),
    ("string_f64", "string_from_f64_places"),
];

/// The refusal of a call that changes its first argument at another place than the root of its own
/// name (`type_checker/push_alias/strict/roots.rs`).
#[cfg_attr(not(feature = "std-surface"), allow(dead_code))]
pub(crate) const CHANGED_ARGUMENT: &str = "lane.call.changed_argument";

pub(super) fn is_open(module: &str, name: &str) -> bool {
    OPEN.contains(&(module, name))
}

/// Is `name` a function of the list? For a rule that asks only about functions of std: what the
/// list says about each of them.
#[cfg_attr(not(feature = "std-surface"), allow(dead_code))]
pub(crate) fn is_open_std(name: &str) -> bool {
    OPEN.iter().any(|(_, open)| *open == name)
}
