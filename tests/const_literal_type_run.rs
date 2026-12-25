// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A literal in the value of a constant takes the type of the constant beside it.
//!
//! Every right value is worked out from the source. Two types that meet stay refused.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test const_literal_type_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{
    Outcome, assert_both, assert_both_true, assert_build, assert_refused, assert_wrong_program,
    build_outcome, can_build, check, eval_outcome, eval_passes,
};

/// `score()` is 1 when each row `name value` holds, else 2 plus the number of the wrong row.
fn program(consts: &str, rows: &[(&str, i64)]) -> String {
    let mut body = String::new();
    for (at, (name, value)) in rows.iter().enumerate() {
        body += &format!("    if {name} != {value} {{ return {}; }}\n", at + 2);
    }
    format!("{consts}fn score() -> i64 {{\n{body}    return 1;\n}}\n")
}

const ROWS: &[(&str, i64)] = &[
    ("(A as i64)", 8),
    ("(B as i64)", 8),
    ("(C as i64)", 5),
    ("(D as i64)", 3),
    ("(E as i64)", 3),
    ("(F as i64)", 9),
    ("(G as i64)", 1),
    ("(H as i64)", 0),
];

/// Eight constants of the type `ty` with `K`, which is 7.
fn table(ty: &str) -> String {
    let consts = format!(
        "const K: {ty} = 7;\nconst A: {ty} = K + 1;\nconst B: {ty} = 1 + K;\n\
         const C: {ty} = K * 2 + 1 - (3 + K);\nconst D: {ty} = K % 4;\nconst E: {ty} = K / 2;\n\
         const F: {ty} = A + 1;\nconst G: bool = K > 1;\nconst H: bool = 6 >= K;\n"
    );
    program(&consts, ROWS)
}

#[test]
fn a_literal_takes_the_type_of_the_constant() {
    assert_both("const_lit_i64", &table("i64"), &[], 1);
    for ty in [
        "i8", "i16", "i32", "u8", "u16", "u32", "u64", "usize", "isize",
    ] {
        assert_both_true(&format!("const_lit_{ty}"), &table(ty), &[]);
    }
}

#[test]
fn a_literal_takes_the_type_of_an_imported_constant() {
    let lib: &[(&str, &str)] = &[(
        "limits",
        "pub const M: i64 = 6;\npub const N: i64 = M + 1;\npub const S: i32 = 40;\n\
         pub type Small = i32;\npub const W: Small = 7;\n",
    )];
    let consts = "import limits;\nconst A: i64 = limits.N + 1;\nconst B: i64 = 2 * limits.N;\n\
        const C: i32 = limits.S + 2;\nconst D: i64 = M + 1;\n\
        const E: limits.Small = limits.W + 1;\n";
    let rows = [
        ("A", 8),
        ("B", 14),
        ("(C as i64)", 42),
        ("D", 7),
        ("(E as i64)", 8),
    ];
    assert_both("const_lit_lib", &program(consts, &rows), lib, 1);
}

/// `limits.K` has the type of the constant of `limits`, also below an own `K` of another type.
#[test]
fn a_constant_of_a_module_keeps_its_type_beside_an_own_one() {
    let lib: &[(&str, &str)] = &[(
        "limits",
        "export { K, S, V, F }\npub const K: i64 = 9;\npub const S: i32 = 9;\n\
         pub const V: u8 = 200;\npub const F: f64 = 7.5;\nconst P: i64 = 4;\n",
    )];
    let own = "import limits;\nconst K: i64 = 5;\nconst S: i64 = 5;\nconst V: i64 = 5;\n\
        const F: i64 = 5;\nconst P: i64 = 5;\n";
    let consts = format!(
        "{own}const A: i64 = limits.K + 1;\nconst B: i64 = limits.K + K + 1;\n\
         const C: i32 = limits.S + 1;\nconst D: u8 = (limits.V + 100) / 2;\n"
    );
    let rows = [("A", 10), ("B", 15), ("(C as i64)", 10), ("(D as i64)", 22)];
    assert_both("const_lit_own", &program(&consts, &rows), lib, 1);
    for (at, wrong) in [
        "const X: i64 = limits.K + 1.5;",
        "const X: i32 = limits.K + 1;",
        "const X: i64 = limits.P + 1;",
    ]
    .iter()
    .enumerate()
    {
        let main = program(&format!("{own}{wrong}\n"), &[("K", 5)]);
        assert_wrong_program(&format!("const_lit_own_wrong_{at}"), &main, lib, "E2001");
    }
    // Known limit: an `f64` of a module in an `i64` constant passes `check` (0.10.6 refused it with
    // E2001, which would be right). `mindc test` runs it and gives 17 for `X * 2`, and the build
    // takes the program while nothing reads `X`; a read stops the build with a text of `mlir-opt`.
    let float = format!("{own}const X: i64 = limits.F + 1;\n");
    let main = program(&float, &[("X", 8)]);
    assert_eq!(check("const_lit_own_float_check", &main, lib).0, 0);
    let needles = ["expects different type than prior uses"];
    assert_refused("const_lit_own_float", &main, lib, &needles);
    let main = format!("{float}fn score() -> i64 {{ let y: i64 = X * 2; return y; }}\n");
    let (ok, log) = eval_passes("const_lit_own_float_test", &main, lib, 17);
    assert!(ok, "{log}");
    let main = format!("{float}fn score() -> i64 {{ return 1; }}\n");
    assert_build("const_lit_own_float_unread", &main, lib, 1);
}

/// A literal that the type beside it does not hold, and an operand of a wider type: a constant
/// does what a function does, in each engine.
#[test]
fn a_constant_and_a_function_have_one_answer() {
    let answer = |outcome: Outcome| match outcome {
        Outcome::Score(score) => format!("score {score}"),
        Outcome::Refused(_) => "refused".to_string(),
        Outcome::Crash(log) => panic!("no typed answer\n{log}"),
    };
    for (at, (ty, value, right)) in [
        ("u8", "K + 300", 51),
        ("u8", "300 + K", 51),
        ("i32", "K + S", 307),
    ]
    .into_iter()
    .enumerate()
    {
        let decls = "const K: u8 = 7;\nconst S: i32 = 300;\n";
        let score = format!("if (X as i64) == {right} {{ return 1; }}\n    return 0;\n}}\n");
        let constant =
            format!("{decls}const X: {ty} = {value};\nfn score() -> i64 {{\n    {score}");
        let function =
            format!("{decls}fn score() -> i64 {{\n    let X: {ty} = {value};\n    {score}");
        let (c, f) = (format!("const_as_fn_{at}_c"), format!("const_as_fn_{at}_f"));
        let want = answer(eval_outcome(&f, &function, &[]));
        assert_ne!(want, "score 0", "{function}");
        assert_eq!(answer(eval_outcome(&c, &constant, &[])), want, "{constant}");
        if can_build() {
            let want = answer(build_outcome(&f, &function, &[]));
            assert_ne!(want, "score 0", "{function}");
            assert_eq!(
                answer(build_outcome(&c, &constant, &[])),
                want,
                "{constant}"
            );
        }
    }
}

/// The last operation of each row shows the bits that are lost before it.
#[test]
fn a_constant_wraps_in_its_declared_width() {
    for (ty, k, [sum, half, third]) in [
        ("i8", 100_i64, [-56, -28, 22]),
        ("i16", 32_700, [-32_736, -16_368, 16_282]),
        (
            "i32",
            2_147_483_600,
            [-2_147_483_596, -1_073_741_798, 1_073_741_752],
        ),
        (
            "i64",
            9_223_372_036_854_775_800,
            [
                -9_223_372_036_854_775_716,
                -4_611_686_018_427_387_858,
                4_611_686_018_427_387_892,
            ],
        ),
        ("u8", 200, [44, 22, 44]),
        ("u16", 65_500, [64, 32, 32_714]),
        ("u32", 4_294_967_200, [4, 2, 2_147_483_504]),
        (
            "u64",
            9_223_372_036_854_775_800,
            [
                -9_223_372_036_854_775_716,
                4_611_686_018_427_387_950,
                4_611_686_018_427_387_892,
            ],
        ),
    ] {
        let consts = format!(
            "const K: {ty} = {k};\nconst A: {ty} = K + 100;\nconst B: {ty} = (K + 100) / 2;\n\
             const C: {ty} = (3 * K) / 2;\n"
        );
        let rows = [
            ("(A as i64)", sum),
            ("(B as i64)", half),
            ("(C as i64)", third),
        ];
        assert_both_true(&format!("const_wrap_{ty}"), &program(&consts, &rows), &[]);
    }
}

/// A plain literal and one with a suffix give one value. A value that divides by zero is no
/// constant: the check refuses it. The suffix alone is still accepted there, as before: the program
/// stops where the constant is read, and nowhere else.
#[test]
fn a_literal_with_a_suffix_and_a_plain_one_are_equal() {
    let consts = "const K: i64 = 7;\nconst A: i64 = K + 1i64;\nconst B: i64 = K + 1;\n";
    let main = program(consts, &[("A", 8), ("B", 8)]);
    assert_both("const_lit_suffix", &main, &[], 1);
    for (read, value, status) in [("read", "A", 79), ("unread", "1", 1)] {
        let main = format!(
            "const Z: i64 = 0;\nconst A: i64 = 5i64 / Z;\n\
             fn score() -> i64 {{ return {value}; }}\n"
        );
        let stem = format!("const_div_suffix_{read}");
        assert_build(&stem, &main, &[], status);
        let (ok, log) = eval_passes(&stem, &main, &[], status);
        assert!(!ok, "{stem}: mindc test refuses the constant\n{log}");
    }
}

#[test]
fn a_constant_that_divides_by_zero_is_refused() {
    let decls = "import limits;\nconst Z: i64 = 0;\nconst K: i64 = 7;\nconst Y: i64 = K - 7;\n";
    let lib: &[(&str, &str)] = &[("limits", "pub const O: i64 = 0;\npub const N: i64 = 2;\n")];
    for (at, wrong) in [
        "const X: i64 = 7 % Z;",
        "const X: i64 = 7 / Z;",
        "const X: i64 = K / 0;",
        "const X: i64 = 1 + 7 / (Z * 2);",
        "const X: i64 = -(K % -Z);",
        "const X: i64 = 7 / Y;",
        "const X: i64 = 7 / limits.O;",
        "const X: bool = 7 / Z == 1;",
        "const X: [i64; 2] = [K, 7 / Z];",
    ]
    .iter()
    .enumerate()
    {
        let main = format!("{decls}{wrong}\nfn score() -> i64 {{ return 1; }}\n");
        let stem = format!("const_div_zero_{at}");
        assert_wrong_program(&stem, &main, lib, "divides by zero");
    }
    let right = format!(
        "{decls}const X: i64 = 7 / (Z + 1);\nconst V: i64 = 7 % limits.N;\n\
         const B: bool = false && 7 / 0 == 1;\nfn score() -> i64 {{\n    if B {{ return 0; }}\n    \
         if X * 10 + V == 71 {{ return 1; }}\n    return 2;\n}}\n"
    );
    assert_build("const_div_right", &right, lib, 1);
}

#[test]
fn two_types_stay_refused() {
    let decls = "const K: i64 = 7;\nconst S: i32 = 7;\nconst F: f64 = 7.0;\nconst Z: usize = 7;\n";
    for (at, wrong) in [
        "const X: i64 = K + 1.5;",
        "const X: f64 = F + 1;",
        "const X: i64 = S + K;",
        "const X: i32 = K + 1;",
        "const X: bool = K + 1;",
        "const X: i64 = K > 1;",
        "const X: i64 = -(K + 1.5);",
        "const X: [i64; 2] = [K + 1, K + 1.5];",
        "const X: usize = Z + 1.5;",
    ]
    .iter()
    .enumerate()
    {
        let main = program(&format!("{decls}{wrong}\n"), &[("K", 7)]);
        assert_wrong_program(&format!("const_two_types_{at}"), &main, &[], "E2001");
    }
}

/// A name of a constant in a narrower place is judged by its value, as a literal is: own and
/// imported, in a binding, a field, an element, an argument, a result and an assignment.
#[test]
fn a_constant_that_fits_a_narrower_place_is_taken() {
    let lib: &[(&str, &str)] = &[(
        "limits",
        "pub const K: i64 = 7;\npub const GONE: i32 = -1;\n",
    )];
    let main = "import limits;\nconst NONE: i32 = -1;\nconst WIDE: usize = 3;\nconst SEVEN: i64 = 7;\nconst NEXT: i64 = SEVEN + 1;\n\
        struct B { v: u8 }\nfn low(x: u8) -> i64 { return x as i64; }\n\
        fn give() -> u8 { return SEVEN; }\n\
        fn score() -> i64 {\n    let a: u8 = SEVEN;\n    let b = B { v: SEVEN };\n    \
        let xs: array<u8> = [SEVEN, limits.K];\n    let mut c: u8 = 0;\n    c = NEXT;\n    \
        let d: i32 = limits.K;\n    \
        let e: i8 = NONE;\n    let f: i8 = limits.GONE;\n    let g: i32 = limits.GONE;\n    \
        let h: u8 = WIDE;\n    \
        let less = e as i64 + f as i64 + g as i64 + h as i64;\n    \
        if less != 0 { return 3; }\n    \
        let sum = a as i64 + b.v as i64 + xs[0] as i64 + xs[1] as i64 + c as i64 + d as i64;\n    \
        if sum + low(SEVEN) + give() as i64 == 57 { return 1; }\n    return 2;\n}\n";
    assert_both("const_fits_narrow", main, lib, 1);
}

/// A value that the place does not hold, and a name that is no constant, stay refused.
#[test]
fn a_constant_that_does_not_fit_stays_refused() {
    let lib: &[(&str, &str)] = &[(
        "limits",
        "pub const K: i64 = 300;\npub const GONE: i32 = -1;\n",
    )];
    for (at, (decls, body)) in [
        ("const K: i64 = 300;\n", "let x: u8 = K;"),
        ("const K: i64 = -1;\n", "let x: u8 = K;"),
        ("const K: i32 = -1;\n", "let x: u8 = K;"),
        ("import limits;\n", "let x: u8 = limits.GONE;"),
        ("const K: i64 = 128;\n", "let x: i8 = K;"),
        (
            "import limits;\nconst K: i64 = 7;\n",
            "let x: u8 = limits.K;",
        ),
        (
            "const K: i64 = 7;\n",
            "let K: i64 = 300;\n    let x: u8 = K;",
        ),
    ]
    .iter()
    .enumerate()
    {
        let main = format!("{decls}fn score() -> i64 {{\n    {body}\n    return x as i64;\n}}\n");
        assert_wrong_program(&format!("const_no_fit_{at}"), &main, lib, "E2001");
    }
}
