// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The runtime calls of one `print`.
//!
//! A call evaluates its arguments from left to right and runs after them, so every argument of a
//! `print` has its value before the first byte is written. Where no argument behind the first
//! one can be seen to run, each value is made just before its bytes: the output is the same.
//!
//! The value of a text is the address of its record, and a later argument can change the bytes
//! behind it, or move them. So such a text is copied when it has its turn.

use crate::ast::{Literal, Node};
use crate::eval::operand_order::run_once::{changes, seen};
use crate::eval::string_equality::print_text;
use crate::eval::unsigned::print_function;
use crate::ir::{BinOp, IRModule, Instr, ValueId};

/// `print(args)`; `value` lowers one argument. The result is the unit placeholder.
pub(super) fn lower(
    args: &[Node],
    ir: &mut IRModule,
    mut value: impl FnMut(&Node, &mut IRModule) -> ValueId,
) -> ValueId {
    let operand = |arg| print_text(arg).unwrap_or(arg);
    let mut early = Vec::new();
    if args.iter().skip(1).any(|arg| seen(operand(arg))) {
        for (at, arg) in args.iter().enumerate() {
            let later = || args[at + 1..].iter().any(|arg| changes(operand(arg)));
            let copy = print_text(arg).filter(|text| !is_literal(text) && later());
            early.push(match copy.and_then(copied) {
                Some(copy) => (value(&copy, ir), true),
                None => (value(operand(arg), ir), false),
            });
        }
    }
    let mut early = early.into_iter();
    for arg in args {
        let made = early.next();
        let (id, copy) = made.unwrap_or_else(|| (value(operand(arg), ir), false));
        if print_text(arg).is_some() {
            text(id, ir);
            if copy {
                call("__mind_free", vec![id], ir);
            }
        } else {
            // One number for each line.
            call(&print_function(arg), vec![id], ir);
            call("printNewline", vec![], ir);
        }
    }
    constant(0, ir)
}

fn is_literal(text: &Node) -> bool {
    matches!(text, Node::Lit(Literal::Str(_), _))
}

/// The record of a new text with the bytes that `0` has at this moment, behind the record.
const COPY: &str = "fn copy() -> i64 {
    let __print_of = 0;
    let __print_from: i64 = __mind_load_i64(__print_of);
    let __print_length: i64 = __mind_load_i64(__print_of + 8);
    let __print_copy: i64 = __mind_alloc(__print_length + 24);
    __mind_store_i64(__print_copy, __print_copy + 24);
    __mind_store_i64(__print_copy + 8, __print_length);
    let mut __print_at: i64 = 0;
    while __print_at < __print_length {
        __mind_store_i8(__print_copy + 24 + __print_at, __mind_load_i8(__print_from + __print_at));
        __print_at = __print_at + 1;
    }
    __print_copy
}
";

/// [`COPY`] of `text`: one allocation, which ends behind the write.
fn copied(text: &Node) -> Option<Node> {
    let module = crate::parser::parse(COPY).ok()?;
    let Some(Node::FnDef(copy, span)) = module.items.into_iter().next() else {
        return None;
    };
    let mut stmts = copy.body;
    if let Some(Node::Let { value, .. }) = stmts.first_mut() {
        *value = Box::new(text.clone());
    }
    Some(Node::Block { stmts, span })
}

/// The operand itself behind the mark that says it is a text. A value that runs before the `print`
/// goes into a `let`, and the mark stays with the name.
pub(in crate::eval) fn operand_mut(arg: &mut Node) -> &mut Node {
    if print_text(arg).is_none() {
        return arg;
    }
    match arg {
        Node::Call { args, .. } => &mut args[0],
        whole => whole,
    }
}

/// The bytes of the text `record`, `{ addr, len, cap }`, with no line end. No pointer bits reach
/// the output.
fn text(record: ValueId, ir: &mut IRModule) {
    let address = call("__mind_load_i64", vec![record], ir);
    let offset = constant(8, ir);
    let place = ir.fresh();
    ir.instrs.push(Instr::BinOp {
        dst: place,
        op: BinOp::Add,
        lhs: record,
        rhs: offset,
    });
    let length = call("__mind_load_i64", vec![place], ir);
    call("print_bytes", vec![address, length], ir);
}

fn constant(value: i64, ir: &mut IRModule) -> ValueId {
    let id = ir.fresh();
    ir.instrs.push(Instr::ConstI64(id, value));
    id
}

fn call(name: &str, args: Vec<ValueId>, ir: &mut IRModule) -> ValueId {
    let id = ir.fresh();
    ir.instrs
        .push(Instr::legacy_call(id, name.to_string(), args));
    id
}
