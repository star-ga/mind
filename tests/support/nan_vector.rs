// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The vector instructions of a decoded module: no source program makes them.

use libmind::ast::TypeAnn;
use libmind::ir::{IRModule, Instr, ValueId};

/// `moved(from, to)`: eight f32 go from one address to the other, and their sum
/// is the result, as f32 bits. The module entry holds a constant with a payload.
pub fn module() -> IRModule {
    let mut m = IRModule::new();
    let ids: Vec<ValueId> = (0..6).map(|_| m.fresh()).collect();
    let [from, to, offset, v, sum, nan] = ids[..] else {
        unreachable!()
    };
    let param = |dst, index, name: &str| Instr::Param {
        dst,
        name: name.to_string(),
        index,
    };
    let body = vec![
        param(from, 0, "from"),
        param(to, 1, "to"),
        Instr::ConstI64(offset, 0),
        Instr::VecLoad {
            dst: v,
            base: from,
            offset,
            lanes: 8,
        },
        Instr::VecStore {
            src: v,
            base: to,
            offset,
            lanes: 8,
        },
        Instr::VecReduceAdd {
            dst: sum,
            src: v,
            lanes: 8,
        },
        Instr::Return { value: Some(sum) },
    ];
    m.instrs.push(Instr::FnDef {
        name: "moved".to_string(),
        params: vec![("from".to_string(), from), ("to".to_string(), to)],
        ret_id: Some(sum),
        body,
        reap_threshold: None,
        semantic_types: None,
        value_types: Default::default(),
    });
    let i64s = vec![TypeAnn::ScalarI64; 2];
    m.fn_signatures
        .insert("moved".to_string(), (i64s, Some(TypeAnn::ScalarI64)));
    // Its text is the canonical NaN.
    let payload = f64::from_bits(0xFFFA_0000_0000_0123);
    m.instrs.push(Instr::ConstF64(nan, payload));
    m.instrs.push(Instr::Output(nan));
    m
}
