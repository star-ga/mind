// Copyright 2026 STARGA Inc. Licensed under the Apache License, Version 2.0.
//
//! Gradients through counted loops. `testdata/autodiff_loop_rows.tsv` holds each
//! program with its value, its gradient (worked out by hand, with the central
//! quotient in exact numbers beside it) or the reason of its refusal.

#![cfg(all(feature = "autodiff", feature = "std-surface"))]

#[allow(dead_code)]
#[path = "autodiff_gradient_values/dense.rs"]
mod dense;

use std::collections::BTreeMap;

use dense::{Dense, Values, known, run};
use libmind::ir::compact::v3::emit_mic3;
use libmind::ir::{BinOp, IRModule, Instr, ValueId, ir_trace_hash};
use libmind::types::{DType, ShapeDim};
use libmind::{CompileOptions, CompileProducts, differentiate_function};

/// The rows up to this slice are checked.
const SLICE: u8 = 3;

struct Row {
    id: &'static str,
    kind: &'static str,
    refusal: &'static str,
    value: &'static str,
    gradient: &'static str,
    program: &'static str,
}

fn rows() -> Vec<Row> {
    let table = include_str!("testdata/autodiff_loop_rows.tsv");
    let row = |line: &'static str| {
        let cells: Vec<&str> = line.split('\t').collect();
        let [id, from, kind, refusal, value, gradient, _, program] = cells[..] else {
            panic!("a row has eight cells: {line}");
        };
        let from: u8 = from.parse().expect("a slice number");
        (from <= SLICE).then_some(Row {
            id,
            kind,
            refusal,
            value,
            gradient,
            program,
        })
    };
    let rows: Vec<Row> = table.lines().skip(1).filter_map(row).collect();
    assert!(
        rows.len() >= 233,
        "the table holds each row: {}",
        rows.len()
    );
    let ids: std::collections::BTreeSet<&str> = rows.iter().map(|row| row.id).collect();
    assert_eq!(ids.len(), rows.len(), "each row has an id of its own");
    rows
}

fn compiled(source: &str, enable_autodiff: bool) -> Result<CompileProducts, String> {
    let opts = CompileOptions {
        func: Some("main".to_string()),
        enable_autodiff,
        ..Default::default()
    };
    libmind::compile_source(source, &opts).map_err(|e| format!("{e}\n{e:?}"))
}

/// The value of the input that each `let name: Tensor` of the program declares.
fn inputs(source: &str, module: &IRModule) -> BTreeMap<String, ValueId> {
    let names = source.split("let ").skip(1).filter_map(|part| {
        let part = part.strip_prefix("mut ").unwrap_or(part);
        let (name, rest) = part.split_once(':')?;
        let (kind, _) = rest.split_once('=')?;
        let tensor = !name.contains('=') && kind.trim_start().starts_with("Tensor[");
        tensor.then(|| name.to_string())
    });
    let body = module.instrs.iter().find_map(|instr| match instr {
        Instr::FnDef { name, body, .. } if name == "main" => Some(body),
        _ => None,
    });
    let leaves = body
        .unwrap_or(&module.instrs)
        .iter()
        .filter_map(|instr| match instr {
            Instr::ConstTensor(id, ..) | Instr::ConstDenseTensor { dst: id, .. } => Some(*id),
            _ => None,
        });
    names.zip(leaves).collect()
}

/// The data of the dense literals of `module`, which the evaluator takes as leaves.
fn literals(module: &IRModule) -> Values {
    let leaf = |instr: &Instr| {
        let Instr::ConstDenseTensor {
            dst,
            dtype,
            shape,
            data,
        } = instr
        else {
            return None;
        };
        assert_eq!(*dtype, DType::F32, "a dense literal of f32");
        let mut leaf = Dense::build(known(shape), |_| 0.0);
        for (slot, bits) in leaf.data.iter_mut().zip(data) {
            *slot = f64::from(f32::from_bits(*bits as u32));
        }
        Some((*dst, leaf))
    };
    module.instrs.iter().filter_map(leaf).collect()
}

fn output(module: &IRModule) -> ValueId {
    let last = module.instrs.iter().rev().find_map(|i| match i {
        Instr::Output(id) => Some(*id),
        _ => None,
    });
    last.expect("an output")
}

fn number(text: &str) -> f64 {
    text.parse().unwrap_or_else(|_| panic!("a number: {text}"))
}

/// The primal is as it is without a gradient: the same mic@3 bytes and trace hash.
fn gradient_of(row: &Row) -> Result<(IRModule, libmind::GradientResult), String> {
    let plain = compiled(row.program, false)?.ir;
    let products = compiled(row.program, true)?;
    if emit_mic3(&plain) != emit_mic3(&products.ir) {
        return Err("the primal has other mic@3 bytes with a gradient".to_string());
    }
    if ir_trace_hash(&plain) != ir_trace_hash(&products.ir) {
        return Err("the primal has another trace hash with a gradient".to_string());
    }
    let grad = products.grad.ok_or("no gradient")?;
    Ok((products.ir, grad))
}

/// Value and gradient of one row on the evaluator.
fn check_row(row: &Row) -> Result<(), String> {
    let (primal, result) = gradient_of(row)?;
    let mut straight = result.gradient_module.clone();
    // A loop that no gradient reaches stays; the evaluator does not run loops.
    straight
        .instrs
        .retain(|i| !matches!(i, Instr::While { .. }));
    let values = run(&straight, &literals(&straight));
    let value: f64 = values[&output(&straight)].data.iter().sum();
    if value != number(row.value) {
        return Err(format!("value {value}, expected {}", row.value));
    }
    // The keys are values of the caller's module, not of the copies.
    let main = |i: &Instr| matches!(i, Instr::FnDef { name, .. } if name == "main");
    if !primal.instrs.iter().any(main) && result.gradients.keys().any(|k| k.0 >= primal.next_id) {
        return Err("a key that the primal does not have".to_string());
    }
    let names = inputs(row.program, &primal);
    for part in row.gradient.split(';') {
        let (name, want) = part.split_once('=').ok_or("name=value")?;
        let id = names.get(name).ok_or(format!("no input {name}"))?;
        let grad = result
            .gradients
            .get(id)
            .ok_or(format!("no key for {name}"))?;
        let got = &values[grad].data;
        let want: Vec<f64> = want.split(',').map(number).collect();
        if *got != want {
            return Err(format!("gradient of {name} is {got:?}, expected {want:?}"));
        }
    }
    Ok(())
}

/// The whole text of the refusal that a row names: the cause and what to write.
fn refusal_text(reason: &str) -> String {
    let through = |what: &str| {
        format!(
            "autodiff cannot differentiate through {what}: it lies on the path from an input to the output and the reverse pass has no rule for it (refusing instead of returning an empty or partial gradient map)"
        )
    };
    let data = |what: &str| {
        format!(
            "its body contains {what}; write a condition that reads only the counter and fixed numbers"
        )
    };
    let why = match reason {
        "call" => return through("a function call"),
        "tensor.index" => return through("a tensor.index that may leave a part out"),
        "mod" => return "unsupported operation for autodiff: mod".to_string(),
        "check" => return "E2001".to_string(),
        "intdiv" => {
            return "unsupported operation for autodiff: integer division (its result is truncated)"
                .to_string();
        }
        "counter" => "it has no counter; write `for i in a..b`, or `while i < n` with one `i = i + 1` in each iteration".to_string(),
        "bound" => "its start or end is not a fixed number; write both as numbers, as in `for i in 0..8`, and do not change them in the body".to_string(),
        "names" => "two names that it changes start as one value; write `+ 0`, or `+ 0.0` for a float, behind one of them, as in `let mut y = x + 0`".to_string(),
        "return" => "its body contains return; write the `return` behind the loop".to_string(),
        "array" => "its body writes to an array defined outside the loop; move that write out of the loop".to_string(),
        "body-call" => "its body calls a function, reads an element or a field, or converts a number to another type; write the body of the function or the value in its place, and keep numbers i64".to_string(),
        "body-rule" => "its body contains an instruction without an autodiff rule; write the body with tensor operations and scalar arithmetic".to_string(),
        "limit" => "unrolling it would exceed the limit of 65536 instructions; write a smaller range or a shorter body".to_string(),
        "if" => data("an if/else"),
        "break" => data("break"),
        "continue" => data("continue"),
        other => panic!("no text for the reason {other}"),
    };
    format!(
        "autodiff cannot differentiate through a while/for loop: {why} (refusing instead of returning an empty or partial gradient map)"
    )
}

fn check_refusal(row: &Row) -> Result<(), String> {
    // A row whose program the check refuses has no primal.
    if row.refusal != "check" {
        compiled(row.program, false).map_err(|e| format!("the primal must compile: {e}"))?;
    }
    let want = refusal_text(row.refusal);
    match compiled(row.program, true) {
        Ok(_) => Err(format!("accepted, expected: {want}")),
        Err(got) if got.contains(&want) => Ok(()),
        Err(got) => Err(format!("refused with: {got}\n    expected: {want}")),
    }
}

#[test]
fn each_row_has_its_value_and_gradient_or_its_refusal() {
    let rows = rows();
    let failed: Vec<String> = rows
        .iter()
        .filter_map(|row| {
            let checked = match row.kind {
                "REFUSE" => check_refusal(row),
                _ => check_row(row),
            };
            checked.err().map(|why| format!("{}: {why}", row.id))
        })
        .collect();
    assert!(
        failed.is_empty(),
        "{} of {} rows:\n{}",
        failed.len(),
        rows.len(),
        failed.join("\n")
    );
}

/// The range of a loop is held fixed: a name that a loop starts or ends at gets no gradient
/// from it, also where the body or the code behind the loop reads the counter; a loop
/// without a round leaves the name itself. A named step is a part of the counter
/// in each round: `a^4 * 3 * z` and `a + a * (z + 2 * z + 3 * z)`. So is a name that an
/// arm sets the counter to: `a + a * z + a * z + a * 2`.
#[test]
fn a_whole_number_that_a_loop_counts_with_has_its_gradient() {
    let rows = [
        (2, "for i in z..4 { x = x + a * i }; tensor.sum(x)", 0.0),
        (2, "for i in 0..z { x = x + a * i }; tensor.sum(x)", 0.0),
        (
            2,
            "let mut i = z; while i < 5 { i = i + 1 }; tensor.sum(x * i)",
            0.0,
        ),
        (
            2,
            "let mut i = z; while i < 5 { if i < 9 { break }; i = i + 1 }; tensor.sum(x * i)",
            0.0,
        ),
        (
            2,
            "let mut i = z; while i < 2 { i = i + 1 }; tensor.sum(x * i)",
            2.0,
        ),
        (
            1,
            "let mut i = 0; while i < 3 { x = x * a; i = i + z }; tensor.sum(x * i)",
            48.0,
        ),
        (
            1,
            "let mut i = 0; while i < 3 { let t = i + z; x = x + a * t; i = t }; tensor.sum(x)",
            12.0,
        ),
        (
            1,
            "let mut i = 0; while i < 2 { x = x + a * i; if i == 0 { i = z } else { i = 2 }; x = x + a * i }; tensor.sum(x)",
            4.0,
        ),
    ];
    for (number, rest, want) in rows {
        let program =
            format!("let a: Tensor[f32,(1,1)] = 2; let z = {number}; let mut x = a; {rest}");
        let products = compiled(&program, true).expect("a counted loop");
        let grad = products.grad.expect("a gradient");
        let values = run(&grad.gradient_module, &literals(&grad.gradient_module));
        let z = products.ir.instrs.iter().find_map(|instr| match instr {
            Instr::ConstI64(id, value) if *value == number => Some(*id),
            _ => None,
        });
        let of = grad.gradients.get(&z.expect("the number z"));
        let got: f64 = values[of.expect("an entry for z")].data.iter().sum();
        assert_eq!(got, want, "the gradient of z in {program}");
    }
}

/// What a function inside of `main` holds is no part of `main`: its loops, branches and
/// returns change neither a gradient nor the value numbers of the gradient module.
#[test]
fn a_function_inside_of_main_does_not_change_the_gradient() {
    let bodies = [
        "n + n",
        "return n + n;",
        "if n > 1 { return 1; } return 0;",
        "let mut s = 0; for i in 0..n { if i == 2 { return s; }; s = s + i }; return s;",
        "let mut s = 0; while s < n { s = s + 1; if s > 5 { break } }; s",
    ];
    for rest in [
        "return a * a;",
        "let mut x = a; for i in 0..3 { x = x * a }; return x;",
    ] {
        let text = |body: &str| {
            let program = format!(
                "fn main() -> Tensor[f32,(1,1)] {{ fn f(n: i64) -> i64 {{ {body} }} let a: Tensor[f32,(1,1)] = 2; {rest} }}"
            );
            let products = compiled(&program, true).unwrap_or_else(|e| panic!("{program}: {e}"));
            products
                .grad
                .expect("a gradient")
                .gradient_module
                .to_string()
        };
        let plain = text(bodies[0]);
        assert!(plain.contains("mul"), "a gradient: {plain}");
        for body in bodies {
            assert_eq!(text(body), plain, "{body} beside {rest}");
        }
    }
}

/// A loop of hand built IR: `while i < 3 { x = x * a; i = i + 1 }` whose condition id is
/// not the result of the comparison.
#[test]
fn a_condition_id_that_is_not_the_comparison_is_not_counted() {
    let mut ir = IRModule::new();
    let [
        a,
        start,
        step,
        bound,
        flag,
        less,
        next,
        grown,
        one,
        exit_x,
        exit_i,
    ] = std::array::from_fn(|_| ir.fresh());
    let shape = vec![ShapeDim::Known(1), ShapeDim::Known(1)];
    ir.instrs
        .push(Instr::ConstTensor(a, DType::F32, shape, Some(2.0)));
    ir.instrs.push(Instr::ConstI64(start, 0));
    ir.instrs.push(Instr::ConstI64(step, 1));
    let cond = |cond_id| Instr::While {
        cond_id,
        cond_instrs: vec![
            Instr::ConstI64(flag, 0),
            Instr::ConstI64(bound, 3),
            Instr::BinOp {
                dst: less,
                op: BinOp::Lt,
                lhs: start,
                rhs: bound,
            },
        ],
        body: vec![
            Instr::BinOp {
                dst: grown,
                op: BinOp::Mul,
                lhs: a,
                rhs: a,
            },
            Instr::ConstI64(one, 1),
            Instr::BinOp {
                dst: next,
                op: BinOp::Add,
                lhs: start,
                rhs: one,
            },
        ],
        live_vars: vec![("x".to_string(), grown), ("i".to_string(), next)],
        init_ids: vec![a, start],
        exit_ids: vec![exit_x, exit_i],
    };
    // The counted loop first, so that the refusal below is a refusal of the id.
    for (cond_id, counted) in [(less, true), (flag, false)] {
        let mut module = ir.clone();
        module.instrs.push(cond(cond_id));
        module.instrs.push(Instr::Output(exit_x));
        match differentiate_function(&module, "main") {
            Ok(_) => assert!(counted, "a condition that is a constant"),
            Err(e) => {
                assert!(!counted, "the counted form: {e}");
                assert_eq!(e.to_string(), refusal_text("counter"));
            }
        }
    }
}
