// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A constant that is written with other constants is worked out from the names of its own module.
//!
//! The place that reads it may have a parameter, a `let`, a pattern, a loop variable or a closure
//! parameter of such a name, or a constant of its own: that changes nothing. Every right value is
//! worked out from the source.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test constant_scope_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "common/scope_rows.rs"]
mod scope_rows;

use common::project_parity::{assert_both, assert_build};
use scope_rows::values;

/// `M` is 49, `P` 7, `O` 2401, `Q` 56, `D` 14, `G` 6.25, `V` 44 and `W` 2000000000.
const DECLS: &str = "const N: i64 = 7;\nconst M: i64 = N * N;\nconst P: i64 = N;\nconst O: i64 = M * M;\n\
    const Q: i64 = M + N;\nfn twice(n: i64) -> i64 { return n * 2; }\nconst D: i64 = twice(N);\n\
    const F: f64 = 2.5;\nconst G: f64 = F * F;\nconst U: u8 = 200;\nconst V: u8 = U + U - 100;\n\
    const X: u32 = 4000000000;\nconst W: u32 = X / 2;\n\
    const S: String = \"abc\";\nconst R: String = S;\n";

#[test]
fn a_constant_reads_the_constants_of_its_module() {
    values(
        DECLS,
        "
// No name in the way: the control.
3 49 return M;
3 147 let mut s: i64 = 0; for N in 0..c { s = s + M; } return s;
3 49 let N: i64 = c; return M;
3 2401 let M: i64 = c; return O;
3 10 let N: i64 = c; return P + N;
3 49 let mut N: i64 = c; N = N + 1; return M;
3 56 let N: i64 = c; let M: i64 = c; return Q;
3 2401 let N: i64 = c; let M: i64 = c; return O;
3 14 let N: i64 = c; return D;
3 44 let U: i64 = c; return V as i64;
3 2000000000 let X: i64 = c; return W as i64;
5 3 let S: i64 = c; let r: String = R; return r.len();
3 52 let k: i64 = c; let f = |k; N: i64| -> i64 { N + M }; return f(c);
3 55 let N: i64 = c; let f = |N; x: i64| -> i64 { x + M + N }; return f(c);
3 52 let (N, k) = (c, c); return M + k;
5 5 let F: f64 = 9.0; if G == 6.25 { return c; } return 0;
3 52 let o: Option<i64> = Some(c); match o { Some(N) => { return M + N; } None => { return 1; } }
3 147 let mut s: i64 = 0; let mut i: i64 = 0; while i < c { let N: i64 = i; s = s + M; i = i + 1; } return s;
3 98 let mut s: i64 = 0; let xs: array<i64> = [2, c]; for N in xs { s = s + M; } return s;
3 49 let mut s: i64 = 0; for N in 0..c { s = 0; for j in 0..M { s = s + 1; } } return s;
",
    );
}

#[test]
fn an_imported_constant_reads_the_constants_of_its_module() {
    let lib: &[(&str, &str)] = &[(
        "lib_a",
        "pub const K: i64 = 7;\npub const J: i64 = K * K;\n",
    )];
    let id = "import lib_a;\nfn id(n: i64) -> i64 { return n; }\n";
    for (name, main, right) in [
        (
            "constant",
            "const K: i64 = 9;\nfn score() -> i64 { return lib_a.J + K * id(1); }",
            58,
        ),
        (
            "parameter",
            "fn w(K: i64) -> i64 { return J + K; }\nfn score() -> i64 { return w(id(3)); }",
            52,
        ),
        (
            "own",
            "const L: i64 = K * K;\nfn w(K: i64) -> i64 { return L + K; }\n\
             fn score() -> i64 { return w(id(3)); }",
            52,
        ),
    ] {
        assert_both(
            &format!("constant_{name}"),
            &format!("{id}{main}"),
            lib,
            right,
        );
    }
}

/// `lib_a.K` in the value of a constant is the constant of `lib_a`, also in a module with a `K` of
/// its own, and also for a third module that reads the value.
#[test]
fn a_name_that_is_written_with_its_module_keeps_it() {
    let lib = "import lib_c;\npub const K: i64 = 9;\npub const B: i64 = 1;\n\
        pub const S: i64 = lib_c.B + B;\npub const F: f64 = 2.5;\n";
    let mid = "import lib_a;\npub const K: i64 = 5;\npub const B: i64 = 2;\npub const F: f64 = 1.5;\n\
        pub const M: i64 = lib_a.K;\npub const P: i64 = lib_a.K + K;\npub const S2: i64 = lib_a.S;\n\
        pub const O: i64 = K;\npub const G: f64 = lib_a.F + F;\n\
        pub fn inside() -> i64 { return lib_a.K; }\n";
    let low = ("lib_c", "pub const B: i64 = 8;\n");
    let main = "import mid;\nfn score() -> i64 {\n    if mid.M != 9 { return 2; }\n    \
        if mid.P != 14 { return 3; }\n    if mid.S2 != 9 { return 4; }\n    if mid.O != 5 { return 5; }\n    \
        if mid.G != 4.0 { return 6; }\n    if mid.inside() != 9 { return 7; }\n    return 1;\n}";
    assert_both(
        "constant_of_module",
        main,
        &[("lib_a", lib), ("mid", mid), low],
        1,
    );
    let renamed = "import lib_a as a;\npub const K: i64 = 5;\npub const M: i64 = a.K;\n";
    let main = "import mid;\nfn score() -> i64 { return mid.M; }";
    assert_build(
        "constant_of_alias",
        main,
        &[("lib_a", lib), ("mid", renamed), low],
        9,
    );
}

/// A local whose type has the fields of the constant in another order: the constant of the
/// constant reads its own type.
#[test]
fn a_field_of_a_constant_is_read_by_the_type_of_the_constant() {
    let main = "struct A { x: i64, y: i64 }\nstruct B { y: i64, x: i64 }\n\
        const P: A = A { x: 1, y: 2 };\nconst Q: i64 = P.x;\n\
        fn mk(k: i64) -> B { return B { y: 30, x: 40 }; }\n\
        fn score() -> i64 { let P: B = mk(1); return Q + P.x; }";
    assert_both("constant_field_order", main, &[], 41);
}
