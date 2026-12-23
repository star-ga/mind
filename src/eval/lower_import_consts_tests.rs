// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! In which scope a constant is lowered.

/// `M` reads the constant `N`: the loop, the parameter or the `let` of that name is no part of it.
#[test]
fn a_constant_is_lowered_in_the_scope_of_its_module() {
    let sevens = |body: &str| {
        let source = format!("const N: i64 = 7;\nconst M: i64 = N * N;\n{body}\n");
        let module = crate::parser::parse(&source).expect("parse");
        let ir = crate::eval::lower_to_ir(&module).expect("lower");
        let text = format!("{:?}", ir.instrs);
        text.matches(", 7)").count()
    };
    assert_eq!(sevens("fn f() -> i64 { return M; }"), 2, "the control");
    assert_eq!(sevens("fn f(N: i64) -> i64 { return M; }"), 2);
    assert_eq!(
        sevens("fn f(c: i64) -> i64 { let N: i64 = c; return M; }"),
        2
    );
    assert_eq!(sevens("fn f(N: i64) -> i64 { return N; }"), 0);
}
