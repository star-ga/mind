// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Did the formatter of 0.10.6 lay out a source in another way, or not at all?
//!
//! Its `mindc check` passed such a file as it was, so until 0.11 the drift of the file is a
//! warning. The list is wide on purpose: it names each form by its tokens, wherever it stands,
//! so a file that 0.10.6 failed can get the warning too.
//!
//! deferred: in 0.11 the drift is an error for each file. Delete this module and its one caller,
//! `src/check/fmt_pass.rs`, then.

use super::tokens::source_tokens;
use crate::parser::blank_comments;

/// Does `src` have a form that 0.10.6 laid out in another way or not at all?
pub(crate) fn other_layout_or_none_in_0_10_6(src: &str) -> bool {
    let code = blank_comments(src);
    let toks: Vec<(usize, &str)> = source_tokens(&code).collect();
    let at = |k: usize| toks.get(k).map_or("", |tok| tok.1);
    let mut open: Vec<&str> = Vec::new();
    for (k, &(start, tok)) in toks.iter().enumerate() {
        let back = |n: usize| k.checked_sub(n).map_or("", at);
        let (last, next, second) = (back(1), at(k + 1), at(k + 2));
        match tok {
            "(" | "[" | "{" => open.push(tok),
            ")" | "]" | "}" => _ = open.pop(),
            _ => {}
        }
        let is_listed = match tok {
            // `pub const K`, `pub type A`, `pub export`, `pub module m`
            "pub" => {
                let kept = ["import", "use", "struct", "enum", "fn", "trait"];
                !kept.contains(&next) && second != ":"
            }
            // `loop {`
            "loop" => next == "{",
            // `invariant iv {`, `type P {`
            "invariant" | "type" => second == "{",
            // `module q;` or `module q {` in a block
            "module" => !open.is_empty(),
            // `fn id<T>(x: T)`
            "<" => back(2) == "fn",
            // `map<K, V>.new()`
            "." => last == ">",
            // the transpose `t.T`
            "T" => last == ".",
            // `b"abc"`
            "b" => next.starts_with('"') && toks[k + 1].0 == start + 1,
            // `Tensor[f32, (2)]`
            "Tensor" => next == "[",
            // `Tensor<F32, [2]>`
            "BF16" | "F16" | "F32" | "F64" | "I32" | "I64" | "Q16" => true,
            // `extern "C" callconv(.c) {`
            "callconv" => true,
            // `extern "C" {` or `trait T {` in a function
            "extern" | "trait" => !open.is_empty(),
            // `#[inline]` before a statement
            "#" => !open.is_empty(),
            // `fn f(self: T)`
            "self" => next == ":",
            // `true =>`, `Some(false) =>`, `true if c =>`, `P { f: f } =>`
            "=>" => {
                let mut depth = 0;
                let mut arm = toks[..k].iter().rev().take_while(|before| {
                    match before.1 {
                        ")" | "]" | "}" => depth += 1,
                        "(" | "[" | "{" => depth -= 1,
                        "," if depth == 0 => depth = -1,
                        _ => {}
                    }
                    depth >= 0
                });
                arm.any(|before| matches!(before.1, "true" | "false" | ":"))
            }
            // `f(x=1)`
            "=" => open.last() == Some(&"(") && matches!(back(2), "(" | ",") && next != "=",
            // `|x| {` or `|x| -> i64 {`: the body of a closure in braces
            "|" => next == "{" || next == "->",
            // `'a'`, `'\n'`
            _ if tok.starts_with('\'') => true,
            // `0 .. n`, `0u64..n`: a number and `..` with a blank or a suffix
            _ => {
                let is_range = tok.starts_with(|c: char| c.is_ascii_digit())
                    && matches!(next, "." | ".." | "..=");
                let tight = start + tok.len() + next.len();
                let is_blank = toks.get(k + 2).is_some_and(|word| word.0 > tight);
                is_range && (is_blank || !tok.bytes().all(|c| c.is_ascii_digit()))
            }
        };
        if is_listed {
            return true;
        }
    }
    false
}
