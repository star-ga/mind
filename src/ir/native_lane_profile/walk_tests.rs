// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The walk takes back what a branch or a loop wrote. The control is the same walk with a copy of
//! all types at each mark: both give one answer and one set of types, for lowered programs and for
//! their modules with a wrong value in an operand.
//!
//! Mutants, each one turns this file red: `leave` that keeps what the part wrote, `leave` that puts
//! no older type back, `leave` that gives the first write of a value and not the last one, `behind`
//! without the part.

use super::*;
use crate::ir::BinOp;

/// The scope of a walk with copies.
pub(super) fn of_copies() -> Scope {
    Scope {
        copies: Some(Vec::new()),
        ..Scope::default()
    }
}

fn lower(source: &str) -> Option<(ast::Module, IRModule)> {
    let ast = crate::parser::parse(source).ok()?;
    let ir = crate::eval::lower_to_ir(&ast).ok()?;
    Some((ast, ir))
}

/// What the walk of the body of `f` says, and the types behind it. Both ways give the same.
fn walked(ast: &ast::Module, ir: &IRModule) -> Check<Values> {
    let no_seed = Functions::new();
    let facts = source_facts(ast, &no_seed, false, &NO_RECORDS)?;
    let found = ir.instrs.iter().find_map(|i| match i {
        Instr::FnDef {
            name, params, body, ..
        } if name == "f" => Some((params, body)),
        _ => None,
    });
    let (params, body) = found.expect("the function f");
    let sig = &facts.user["f"];
    let walk = |mut env: Scope| -> Check<Values> {
        for ((_, id), ty) in params.iter().zip(&sig.params) {
            put(&mut env, *id, word(*ty))?;
        }
        let mut walk = Ir {
            callees: facts.callees(&no_seed),
            result: word(sig.result),
            loops: vec![],
            params,
            arrays: arrays::Arrays::new(),
        };
        walk.walk(body, &mut env)?;
        Ok(env.types)
    };
    let said = walk(Scope::default());
    assert_eq!(said, walk(of_copies()), "the walk with copies");
    said
}

/// A small generator: the same programs in each run.
struct Made {
    seed: u64,
    names: usize,
}

impl Made {
    fn pick(&mut self, below: u64) -> u64 {
        let next = self.seed.wrapping_mul(6364136223846793005);
        self.seed = next.wrapping_add(1442695040888963407);
        (self.seed >> 33) % below
    }

    fn number(&mut self) -> String {
        match self.pick(5) {
            0 => "a".to_string(),
            1 => "b".to_string(),
            2 => "s".to_string(),
            3 => format!("(s + {})", self.pick(9)),
            _ => self.pick(90).to_string(),
        }
    }

    fn block(&mut self, depth: usize, in_loop: bool) -> String {
        let count = 1 + self.pick(3);
        (0..count).map(|_| self.statement(depth, in_loop)).collect()
    }

    fn statement(&mut self, depth: usize, in_loop: bool) -> String {
        let (x, y) = (self.number(), self.number());
        self.names += 1;
        let n = self.names;
        match self.pick(if depth == 0 { 4 } else { 11 }) {
            0 => format!("s = s * 3 + {x}; "),
            1 => format!("let v{n} = {x} - {y}; s = s + v{n}; "),
            // The branch gives the name `t` of the function another type.
            2 => format!("if {x} > {y} {{ let t = 1.5 * ({x} as f64); s = s + (t as i64); }} "),
            3 => format!("t = t + {x}; "),
            4 => format!("if {x} > {y} {{ return {x}; }} "),
            5 if in_loop => format!("if {x} > {y} {{ break; }} "),
            6 if in_loop => format!("if {x} > {y} {{ s = s + 1; continue; }} "),
            7 => {
                let (then, other) = (self.block(depth - 1, in_loop), self.number());
                format!(
                    "let v{n} = if {x} < {y} {{ {then}{x} }} else {{ {other} }}; s = s + v{n}; "
                )
            }
            8 => {
                let body = self.block(depth - 1, true);
                format!("for i{n} in 0..4 {{ s = s + i{n}; {body}}} ")
            }
            _ => {
                let (then, other) = (
                    self.block(depth - 1, in_loop),
                    self.block(depth - 1, in_loop),
                );
                format!("if {x} < {y} {{ {then}}} else {{ {other}}} ")
            }
        }
    }

    fn program(&mut self) -> String {
        let body = self.block(4, false) + &self.block(4, false);
        format!(
            "fn f(a: i64, b: i64) -> i64 {{ let mut s = a; let mut t = b; {body}return s + t; }}"
        )
    }
}

/// Call `change` with each value that an instruction of `body` reads or writes.
fn each_value(body: &mut [Instr], change: &mut dyn FnMut(&mut ValueId)) {
    for instr in body {
        match instr {
            Instr::BinOp { dst, lhs, rhs, .. } => {
                [dst, lhs, rhs].into_iter().for_each(&mut *change)
            }
            Instr::Return { value: Some(value) } => change(value),
            Instr::If {
                cond_id,
                cond_instrs,
                then_instrs,
                then_result,
                else_instrs,
                else_result,
                dst,
                branch_bindings,
                merges,
            } => {
                let ids = [cond_id, then_result, else_result, dst];
                ids.into_iter().for_each(&mut *change);
                branch_bindings.iter_mut().for_each(|(_, id)| change(id));
                for (id, left, right) in merges {
                    [id, left, right].into_iter().for_each(&mut *change);
                }
                for part in [cond_instrs, then_instrs, else_instrs] {
                    each_value(part, change);
                }
            }
            Instr::While {
                cond_id,
                cond_instrs,
                body,
                live_vars,
                init_ids,
                exit_ids,
            } => {
                change(cond_id);
                live_vars.iter_mut().for_each(|(_, id)| change(id));
                init_ids.iter_mut().chain(exit_ids).for_each(&mut *change);
                each_value(cond_instrs, change);
                each_value(body, change);
            }
            _ => {}
        }
    }
}

fn body_of(ir: &mut IRModule) -> &mut Vec<Instr> {
    let body = ir.instrs.iter_mut().find_map(|i| match i {
        Instr::FnDef { name, body, .. } if name == "f" => Some(body),
        _ => None,
    });
    body.expect("the function f")
}

#[test]
fn a_walk_that_takes_back_says_what_a_walk_with_copies_says() {
    let mut made = Made { seed: 7, names: 0 };
    let (mut taken, mut refused) = (0, 0);
    for _ in 0..200 {
        let source = made.program();
        let (ast, ir) = lower(&source).unwrap_or_else(|| panic!("does not lower: {source}"));
        assert_eq!(walked(&ast, &ir).map(drop), Ok(()), "{source}");
        let mut ids = Vec::new();
        each_value(body_of(&mut ir.clone()), &mut |id| ids.push(*id));
        // A value of another place, in each of ten operands: most are in no scope there.
        for _ in 0..10 {
            let (at, other) = (made.pick(ids.len() as u64), made.pick(ids.len() as u64));
            let (mut wrong, mut k) = (ir.clone(), 0);
            each_value(body_of(&mut wrong), &mut |id| {
                if k == at {
                    *id = ids[other as usize];
                }
                k += 1;
            });
            match walked(&ast, &wrong) {
                Ok(_) => taken += 1,
                Err(_) => refused += 1,
            }
        }
    }
    // Both answers come, so the control has both to compare.
    assert!(
        taken > 200 && refused > 200,
        "{taken} taken, {refused} refused"
    );
}

/// `if a { x = 1 } else { y = PLACE }` and an operand behind it, in a function `f(a: i64)`.
fn branches(
    in_else: ValueId,
    behind: ValueId,
    merges: Vec<(ValueId, ValueId, ValueId)>,
) -> Check<Values> {
    let (ast, mut ir) = lower("fn f(a: i64) -> i64 { return a; }").expect("the function");
    let mut params = Vec::new();
    for i in &ir.instrs {
        if let Instr::FnDef { params: of, .. } = i {
            params.extend(of.iter().map(|(_, id)| *id));
        }
    }
    let add = |dst, lhs| Instr::BinOp {
        dst: ValueId(dst),
        op: BinOp::Add,
        lhs,
        rhs: params[0],
    };
    *body_of(&mut ir) = vec![
        Instr::If {
            cond_id: params[0],
            cond_instrs: vec![],
            then_instrs: vec![Instr::ConstI64(ValueId(101), 1)],
            then_result: ValueId(101),
            else_instrs: vec![add(102, in_else)],
            else_result: ValueId(102),
            dst: ValueId(103),
            branch_bindings: vec![],
            merges,
        },
        add(104, behind),
    ];
    walked(&ast, &ir)
}

#[test]
fn a_value_of_a_branch_is_seen_in_no_other_place() {
    let merge = || vec![(ValueId(105), ValueId(101), ValueId(102))];
    let first = ValueId(103);
    let of_function = lower("fn f(a: i64) -> i64 { return a; }").and_then(|(_, ir)| {
        ir.instrs.iter().find_map(|i| match i {
            Instr::FnDef { params, .. } => params.first().map(|(_, id)| *id),
            _ => None,
        })
    });
    let a = of_function.expect("the parameter");
    // The controls: the result of the `if` and a merge are seen behind it.
    let types = branches(a, first, vec![]).expect("the result of the if");
    assert!(types.contains_key(&first) && !types.contains_key(&ValueId(101)));
    let types = branches(a, ValueId(105), merge()).expect("a merge");
    assert_eq!(types.get(&ValueId(105)), Some(&Ty::I64));
    // A value of one branch, in the other one and behind the `if`.
    for (in_else, behind, merges) in [
        (ValueId(101), first, vec![]),
        (a, ValueId(101), vec![]),
        (a, ValueId(102), vec![]),
        (a, ValueId(101), merge()),
        (a, ValueId(105), vec![]),
    ] {
        let said = branches(in_else, behind, merges).map(drop);
        assert_eq!(said, Err(UNTYPED), "{in_else:?} {behind:?}");
    }
}

#[test]
fn what_a_part_wrote_is_taken_back() {
    let (one, two) = (ValueId(1), ValueId(2));
    for mut scope in [Scope::default(), of_copies()] {
        scope.insert(one, Ty::I64);
        let start = scope.mark();
        scope.insert(one, Ty::F64);
        scope.insert(two, Ty::I64);
        let inner = scope.mark();
        scope.insert(two, Ty::F64);
        scope.insert(two, Ty::Unit);
        // The part is asked before what stands in front of it, and its last write counts.
        let part = scope.leave(inner);
        assert_eq!(scope.behind(&part, &two), Some(Ty::Unit));
        assert_eq!(scope.behind(&part, &one), Some(Ty::F64));
        assert_eq!(scope.types.get(&two), Some(&Ty::I64));
        // The same mark twice, as the two branches of an `if` use it.
        scope.insert(two, Ty::Never);
        let part = scope.leave(inner);
        assert_eq!(scope.behind(&part, &two), Some(Ty::Never));
        let part = scope.leave(start);
        assert_eq!(scope.behind(&part, &one), Some(Ty::F64));
        assert_eq!(scope.types.get(&one), Some(&Ty::I64));
        assert_eq!(scope.types.get(&two), None);
    }
}

#[test]
fn fifty_branches_in_each_other_and_the_ways_out_of_a_loop() {
    let deep = "if a > s { s = s + 1; ".repeat(50) + &"} else { s = s + 2; } ".repeat(50);
    let loops = "while s < 90 { s = s + 1; if s > b { break; } if s > a { continue; } \
                 if s == 7 { return s; } let k = s * 2; s = k; } ";
    for body in [deep.as_str(), loops] {
        let source = format!("fn f(a: i64, b: i64) -> i64 {{ let mut s = b; {body}return s; }}");
        let (ast, ir) = lower(&source).expect("the program");
        assert!(walked(&ast, &ir).is_ok(), "{body}");
        assert_eq!(profile_lane_admits(&ast, &ir, true), Ok(()), "{body}");
    }
}
