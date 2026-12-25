// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The lines of a `print` statement in the evaluator, as a compiled program
//! writes them: a text goes out with no line end, every other value ends its
//! line.

use super::{Value, format_value_human, unsigned};
use crate::ast::Node;

/// The position of the mark of a `println`: no source text stands there.
const LINE_END: usize = usize::MAX;

/// What stands before the operand of a `println`, which a `print` node alone does not say.
#[cfg(feature = "std-surface")]
pub(crate) fn line_end() -> Node {
    let text = crate::ast::Literal::Str("\n".to_string());
    Node::Lit(text, crate::ast::Span::new(LINE_END, LINE_END))
}

/// Write the values of `print(args)`.
pub(super) fn write(args: &[Node], values: &[Value]) {
    // `println(x)`: the value and one line end, whatever the value is.
    if let [Node::Lit(_, mark), _] = args {
        if mark.start() == LINE_END {
            if let Some(value) = values.get(1) {
                eprintln!("{}", format_value_human(value));
            }
            return;
        }
    }
    let mut out = String::new();
    for (arg, value) in args.iter().zip(values) {
        out.push_str(&format_value_human(value));
        // A `u64` is shown as a text, and it is a number.
        if !matches!(value, Value::Str(_)) || unsigned::is_u64(arg) {
            out.push('\n');
        }
    }
    if args.is_empty() {
        return;
    }
    eprint!("{out}");
}
