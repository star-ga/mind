// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the compiler itself needs of std, whatever the text of a program says.
//!
//! Smallest repair in the host: the reader of reach in the self-hosted front end replaces it (`examples/mindc_mind/nb_std_trim.mind`).
//!
//! Each row has an owner on the side of the compiler, and a test reads the owner: the lowering of a
//! list (`LIST_HELPERS`), the lowering of a `print`, the parts that know a function of std by its name,
//! and the trim of the compiler (`nb_std_trim_scan.mind`).

use crate::ir::native_lane_profile::LIST_HELPERS;

/// Functions of std that a lowering calls, or that a part of the compiler knows by name.
const NAMED: [&str; 7] = [
    "now_ns",
    "print_bytes",
    "push",
    "string",
    "string_get_byte",
    "string_len",
    "vec_zeroed",
];

/// The functions of std that stay in each build.
pub(super) fn own_calls() -> impl Iterator<Item = &'static str> {
    LIST_HELPERS.iter().map(|(name, _)| *name).chain(NAMED)
}

/// The methods of a list. The compiler has its own functions for them and for those of an `Option` and
/// a `Result`, so `v.push(x)` names no function of std.
const LIST_METHODS: [&str; 6] = ["get", "len", "length", "pop", "push", "set"];

pub(super) fn is_own_method(name: &[u8]) -> bool {
    let name = std::str::from_utf8(name).unwrap_or_default();
    LIST_METHODS.contains(&name) || crate::eval::sum_methods::is_sum_method(name)
}

/// The words for which the compiler reads a whole function of std in each build: its trim does not
/// take such a body apart (`nbst_odd`), and `u64` or `usize` starts a pass over the module.
pub(super) const FORMS: [&str; 17] = [
    "const", "enum", "extern", "fn", "for", "impl", "import", "match", "mod", "module", "static",
    "struct", "trait", "type", "u64", "use", "usize",
];
