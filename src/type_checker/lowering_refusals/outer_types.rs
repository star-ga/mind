// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `type` of a function that a function inside of it reads. The parser writes the target in the
//! place of the name (`parser/unit_variants/scoped_names/block_names.rs`), so the program has its
//! value. A function inside sees no other name of the function around, and release 0.11 refuses
//! this one too.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use super::Refusal;
use crate::ast::{Module, Span};
use crate::diagnostics::judged;

pub(super) fn warnings(module: &Module) -> Vec<Refusal> {
    let one = |(&(start, end), name): (&(usize, usize), &String)| {
        let message = format!(
            "`{name}` is a `type` of this function, and a function inside of it reads it: \
             declare it in the function inside or in the file"
        );
        let (message, code) = judged(false, message, "E2001");
        let help = "a function inside a function sees the names of the file and its own ones";
        let span = Span::new(start, end);
        Refusal {
            code,
            message,
            help,
            span,
        }
    };
    module.spelling.outer_types.iter().map(one).collect()
}
