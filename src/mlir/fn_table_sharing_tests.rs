// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The function tables of the lowering are shared by every block of every function: a context
//! holds a pointer, and a write in one context is not seen in its parent or its sibling.

use super::*;
use crate::ast::TypeAnn;

fn parent() -> LoweringContext {
    let mut ctx = LoweringContext::new();
    declare(&mut ctx, "known", "f32", ValueKind::ScalarF32);
    ctx.fn_ret_abi = Some("i32".into());
    ctx
}

/// Write the three tables with the call that the module entry uses.
fn declare(ctx: &mut LoweringContext, name: &str, abi: &str, kind: ValueKind) {
    let signature = (vec![abi.to_string()], Some(abi.to_string()));
    Rc::make_mut(&mut ctx.fn_signatures).insert(name.to_string(), signature);
    Rc::make_mut(&mut ctx.fn_param_kinds).insert(name.to_string(), vec![kind.clone()]);
    Rc::make_mut(&mut ctx.fn_ret_kind).insert(name.to_string(), kind);
}

fn block_of(ctx: &LoweringContext) -> LoweringContext {
    let mut sub = LoweringContext::new();
    ctx.inherit_fn_abi(&mut sub);
    sub
}

/// Which of the three tables know `name`.
fn knows(ctx: &LoweringContext, name: &str) -> [bool; 3] {
    [
        ctx.fn_signatures.contains_key(name),
        ctx.fn_param_kinds.contains_key(name),
        ctx.fn_ret_kind.contains_key(name),
    ]
}

/// Addresses of one entry of each table and of the declared return slot.
fn addresses(ctx: &LoweringContext) -> [usize; 4] {
    [
        std::ptr::from_ref(&ctx.fn_signatures["known"]) as usize,
        std::ptr::from_ref(&ctx.fn_param_kinds["known"]) as usize,
        std::ptr::from_ref(&ctx.fn_ret_kind["known"]) as usize,
        ctx.fn_ret_abi.as_deref().expect("return slot").as_ptr() as usize,
    ]
}

/// Red when a table is copied into a block.
#[test]
fn a_block_points_at_the_tables_of_its_function() {
    let function = parent();
    let block = block_of(&function);
    let nested = block_of(&block);
    assert_eq!(addresses(&block), addresses(&function));
    assert_eq!(addresses(&nested), addresses(&function));
}

/// Red when the tables are shared without copy on write.
#[test]
fn a_function_declared_in_one_block_is_not_seen_in_another() {
    let function = parent();
    let (mut then_block, else_block) = (block_of(&function), block_of(&function));
    declare(&mut then_block, "inner", "f64", ValueKind::ScalarF64);
    assert_eq!(knows(&then_block, "inner"), [true; 3], "control: written");
    assert_eq!(knows(&then_block, "known"), [true; 3], "control: kept");
    assert_eq!(knows(&function, "inner"), [false; 3], "seen in the parent");
    assert_eq!(knows(&else_block, "inner"), [false; 3], "seen in a sibling");
    let later_block = block_of(&function);
    assert_eq!(knows(&later_block, "inner"), [false; 3], "seen later");

    // The same name with another type stays the type of its own block.
    declare(&mut then_block, "known", "i32", ValueKind::ScalarI32);
    assert_eq!(then_block.fn_signatures["known"].0, ["i32"]);
    assert_eq!(function.fn_signatures["known"].0, ["f32"]);
    assert_eq!(else_block.fn_ret_kind["known"], ValueKind::ScalarF32);
}

/// Red when the return slot of a nested function replaces the slot of the function around it.
#[test]
fn a_nested_function_keeps_its_return_slot_to_itself() {
    let mut module = IRModule::new();
    let ids: Vec<ValueId> = (0..8).map(|_| module.fresh()).collect();
    let mut declare = |name: &str, ty: TypeAnn| {
        let signature = (vec![ty.clone()], Some(ty));
        module.fn_signatures.insert(name.to_string(), signature);
    };
    declare("outer", TypeAnn::ScalarI32);
    declare("inner", TypeAnn::ScalarF64);
    let function = |name: &str, param: ValueId, body: Vec<Instr>| Instr::FnDef {
        name: name.to_string(),
        params: vec![("x".to_string(), param)],
        ret_id: None,
        body,
        reap_threshold: None,
        semantic_types: None,
        value_types: BTreeMap::new(),
    };
    let give = |id: ValueId| Instr::Return { value: Some(id) };
    let inner = function("inner", ids[1], vec![give(ids[1])]);
    let branch = Instr::If {
        cond_id: ids[2],
        cond_instrs: vec![Instr::ConstI64(ids[2], 1)],
        then_instrs: vec![Instr::ConstI64(ids[3], 7), give(ids[3])],
        then_result: ids[3],
        else_instrs: vec![Instr::ConstI64(ids[4], 9), give(ids[4])],
        else_result: ids[4],
        dst: ids[5],
        branch_bindings: Vec::new(),
        merges: Vec::new(),
    };
    let body = vec![inner, branch, Instr::ConstI64(ids[6], 1), give(ids[6])];
    module.instrs.push(function("outer", ids[0], body));

    let text = lower_ir_to_mlir(&module).expect("lower").text;
    // `inner` gives its own f64, through the step that gives one NaN to a host.
    let given = format!("arith.bitcast %{} : f64 to i64", ids[1].0);
    let inner = text.split("func.func @inner(").nth(1).expect("inner");
    assert!(inner.contains(&given), "{text}");
    assert!(inner.contains("return %nanret0 : f64"), "{text}");
    for id in [ids[3], ids[4], ids[6]] {
        let narrowed = format!("return %nret{} : i32", id.0);
        assert!(text.contains(&narrowed), "missing `{narrowed}`:\n{text}");
    }
}
