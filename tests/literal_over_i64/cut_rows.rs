// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The rows of `literal_over_i64_run` whose literal goes into a place with a written type:
//! the name, the items, the body of `main` and what the program prints.

/// A place with a written integer type keeps the low bits of the literal, with a warning.
pub const CUT: &[(&str, &str, &str, &str)] = &[
    (
        "let",
        "",
        "let a: i64 = @;\nprint(a);",
        "-9223372036854775808",
    ),
    (
        "separators",
        "",
        "let a: i64 = 9_223_372_036_854_775_808;\nprint(a);",
        "-9223372036854775808",
    ),
    (
        "paren",
        "",
        "let a: i64 = (@);\nprint(a);",
        "-9223372036854775808",
    ),
    ("narrow", "", "let a: i32 = @;\nprint(a);", "0"),
    (
        "alias",
        "type W = i64;",
        "let a: W = @;\nprint(a);",
        "-9223372036854775808",
    ),
    (
        "argument",
        "fn f(x: i64) { print(x); }",
        "f(@);",
        "-9223372036854775808",
    ),
    (
        "result",
        "fn f() -> i64 { return @; }",
        "print(f());",
        "-9223372036854775808",
    ),
    (
        "tail",
        "fn f() -> i64 { @ }",
        "print(f());",
        "-9223372036854775808",
    ),
    (
        "constant",
        "const K: i64 = @;",
        "print(K);",
        "-9223372036854775808",
    ),
    (
        "constant_use",
        "const K = @;",
        "let a: i64 = K;\nprint(a);",
        "-9223372036854775808",
    ),
    (
        "typed_minus",
        "",
        "let a: i64 = @ - 1;\nprint(a);",
        "9223372036854775807",
    ),
    (
        "array",
        "",
        "let a: [i64; 2] = [@, 1];\nprint(a[0]);",
        "-9223372036854775808",
    ),
    (
        "tuple",
        "",
        "let t: (i64, i64) = (@, 1);\nprint(t.0);",
        "-9223372036854775808",
    ),
    (
        "field",
        "struct S { x: i64 }",
        "let s = S { x: @ };\nprint(s.x);",
        "-9223372036854775808",
    ),
    (
        "payload",
        "enum E { A(i64) }",
        "let e = E::A(@);\nlet r = match e { E::A(v) => v };\nprint(r);",
        "-9223372036854775808",
    ),
    (
        "some",
        "",
        "let o: Option<i64> = Some(@);\nlet r = match o { Some(v) => v, None => 0 };\nprint(r);",
        "-9223372036854775808",
    ),
    (
        "assign",
        "",
        "let mut a: i64 = 0;\na = @;\nprint(a);",
        "-9223372036854775808",
    ),
    (
        "assign_untyped",
        "",
        "let mut a = 0;\na = @;\nprint(a);",
        "-9223372036854775808",
    ),
    (
        "element_store",
        "",
        "let mut a: [i64; 2] = [0, 1];\na[0] = @;\nprint(a[0]);",
        "-9223372036854775808",
    ),
    (
        "field_store",
        "struct S { x: i64 }",
        "let mut s = S { x: 0 };\ns.x = @;\nprint(s.x);",
        "-9223372036854775808",
    ),
    (
        "arm",
        "",
        "let c: i64 = 1;\nlet a: i64 = match c { 1 => @, _ => 0 };\nprint(a);",
        "-9223372036854775808",
    ),
    (
        "operand_add",
        "",
        "let a: i64 = 1;\nprint(a + @);",
        "-9223372036854775807",
    ),
    (
        "operand_add_left",
        "",
        "let a: i64 = 1;\nprint(@ + a);",
        "-9223372036854775807",
    ),
    (
        "operand_sub",
        "",
        "let a: i64 = 1;\nprint(a - @);",
        "-9223372036854775807",
    ),
    (
        "operand_sub_left",
        "",
        "let a: i64 = 1;\nprint(@ - a);",
        "9223372036854775807",
    ),
    (
        "operand_mul",
        "",
        "let a: i64 = 3;\nprint(a * @);",
        "-9223372036854775808",
    ),
    (
        "operand_mul_left",
        "",
        "let a: i64 = 3;\nprint(@ * a);",
        "-9223372036854775808",
    ),
    (
        "operand_and",
        "",
        "let a: i64 = -1;\nprint(a & @);",
        "-9223372036854775808",
    ),
    (
        "operand_and_left",
        "",
        "let a: i64 = -1;\nprint(@ & a);",
        "-9223372036854775808",
    ),
    (
        "operand_or",
        "",
        "let a: i64 = 1;\nprint(a | @);",
        "-9223372036854775807",
    ),
    (
        "operand_or_left",
        "",
        "let a: i64 = 1;\nprint(@ | a);",
        "-9223372036854775807",
    ),
    (
        "operand_xor",
        "",
        "let a: i64 = 1;\nprint(a ^ @);",
        "-9223372036854775807",
    ),
    (
        "operand_xor_left",
        "",
        "let a: i64 = 1;\nprint(@ ^ a);",
        "-9223372036854775807",
    ),
    (
        "operand_eq",
        "",
        "let a: i64 = -9223372036854775808;\nif a == @ { print(1); } else { print(0); }",
        "1",
    ),
    (
        "operand_eq_left",
        "",
        "let a: i64 = -9223372036854775808;\nif @ == a { print(1); } else { print(0); }",
        "1",
    ),
    (
        "operand_ne",
        "",
        "let a: i64 = 1;\nif a != @ { print(1); } else { print(0); }",
        "1",
    ),
    (
        "operand_ne_left",
        "",
        "let a: i64 = 1;\nif @ != a { print(1); } else { print(0); }",
        "1",
    ),
    (
        "operand_narrow",
        "",
        "let a: u8 = 1;\nprint((a + @) as i64);",
        "1",
    ),
];
