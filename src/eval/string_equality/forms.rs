// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `s * n` on a string had no value: it multiplied the address of the record (the build crashed).
//! The rule on texts of `super::borders` refuses it; the text of the refusal stands here.

pub(super) const TIMES: &str = "the operator `*` takes numbers and not a text (`String`); to \
     repeat one, join it in a loop with `string_push_str(a, b)` from std.string";
pub(super) const TIMES_HELP: &str =
    "`string_push_str(out, s)` appends `s` to `out`; call it once for each copy";
