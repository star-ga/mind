// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Programs with a tuple of one element, or with parentheses beside one: `(exit status, source)`.

#[rustfmt::skip]
pub const PROGRAMS: &[(i32, &str)] = &[
    (43, "fn main() -> i64 {\n    let t: (i64,) = (43,);\n    return t.0;\n}\n"), // w01_base
    (43, "fn f(t: (i64,)) -> i64 { return t.0; }\nfn main() -> i64 {\n    return f((43,));\n}\n"), // w02_param
    (43, "struct P { t: (i64,), }\nfn main() -> i64 {\n    let p = P { t: (43,) };\n    return p.t.0;\n}\n"), // w03_field
    (43, "fn main() -> i64 {\n    let t: ((i64,),) = ((43,),);\n    return t.0.0;\n}\n"), // w04_nested
    (43, "fn main() -> i64 {\n    let t: ((i64,), i64) = ((40,), 3);\n    return t.0.0 + t.1;\n}\n"), // w05_in_pair
    (43, "fn main() -> i64 {\n    let t: ((i64, i64),) = ((40, 3),);\n    return t.0.0 + t.0.1;\n}\n"), // w06_pair_in_one
    (43, "fn main() -> i64 {\n    let k: i64 = 1;\n    let g = |k; a: i64| -> i64 {\n        let t: (i64,) = (a,);\n        k + t.0\n    };\n    return g(42);\n}\n"), // w07_closure
    (43, "struct S { n: i64, }\ntrait T { fn get(self) -> i64 }\nimpl T for S {\n    fn get(self) -> i64 {\n        let t: (i64,) = (self.n,);\n        return t.0;\n    }\n}\nfn main() -> i64 {\n    let s = S { n: 43 };\n    return s.get();\n}\n"), // w08_method
    (43, "const C: (i64,) = (43,);\nfn main() -> i64 {\n    return C.0;\n}\n"), // w09_const
    (43, "fn main() -> i64 {\n    let t: (i64,) = ( // one\n        43, // two\n    );\n    return t.0;\n}\n"), // w10_comment
    (43, "fn main() -> i64 {\n    let t: (i64\n        ,) = (43\n        ,);\n    return t.0;\n}\n"), // w11_two_lines
    (43, "fn mk() -> (i64,) { return (43,); }\nfn main() -> i64 {\n    return mk().0;\n}\n"), // w12_result
    (43, "fn main() -> i64 {\n    let t = (43,);\n    return t.0;\n}\n"), // w13_no_annotation
    (43, "fn main() -> i64 {\n    return (43,).0;\n}\n"), // w14_literal_index
    (43, "type One = (i64,);\nfn main() -> i64 {\n    let t: One = (43,);\n    return t.0;\n}\n"), // w15_alias
    (43, "fn main() -> i64 {\n    let t: (u64,) = (18446744073709551615,);\n    if t.0 > 5 { return 43; }\n    return 1;\n}\n"), // w16_u64
    (43, "fn main() -> i64 {\n    let mut t: (i64,) = (1,);\n    t = (43,);\n    return t.0;\n}\n"), // w17_assign
    (43, "fn main() -> i64 {\n    let c: i64 = 1;\n    let t: (i64,) = if c == 1 { (43,) } else { (2,) };\n    return t.0;\n}\n"), // w18_block_value
    (43, "fn main() -> i64 {\n    let o: Option<(i64,)> = Some((43,));\n    match o {\n        Some(t) => return t.0,\n        None => return 1,\n    }\n    return 2;\n}\n"), // w19_payload
    (43, "fn main() -> i64 {\n    let a: [(i64,); 2] = [(40,), (3,)];\n    return a[0].0 + a[1].0;\n}\n"), // w20_element
    (43, "fn main() -> i64 {\n    let t: (((i64, i64), i64),) = (((7, 8), 43),);\n    return t.0.1;\n}\n"), // w23_address_no_signal
    (43, "fn main() -> i64 {\n    return (43);\n}\n"), // r01_paren
    (43, "fn main() -> i64 {\n    let x: i64 = ((43));\n    return x;\n}\n"), // r02_double_paren
    (43, "fn main() -> i64 {\n    let a: i64 = 20;\n    return (a + 1) * 2 + 1;\n}\n"), // r03_paren_product
    (43, "fn main() -> i64 {\n    let x: i64 = (43\n    );\n    return x;\n}\n"), // r04_paren_two_lines
    (43, "fn main() -> i64 {\n    let t: (i64, i64) = (40, 3);\n    return t.0 + t.1;\n}\n"), // r05_pair
    (43, "fn main() -> i64 {\n    let t: (i64, i64,) = (40, 3,);\n    return t.0 + t.1;\n}\n"), // r06_pair_trailing
    (43, "fn main() -> i64 {\n    let (a, b) = (40, 3);\n    return a + b;\n}\n"), // r07_bind_pair
    (43, "fn main() -> i64 {\n    let (a,) = (43,);\n    return a;\n}\n"), // r08_bind_one
    (43, "fn f(a: i64,) -> i64 { return a; }\nfn main() -> i64 {\n    return f(43,);\n}\n"), // r09_call_comma
    (43, "fn main() -> i64 {\n    let a: [i64; 2] = [40, 3,];\n    return a[0] + a[1];\n}\n"), // r10_array_comma
    (43, "struct P { x: i64, }\nfn main() -> i64 {\n    let p = P { x: 43, };\n    return (p).x;\n}\n"), // r11_record_comma
    (43, "enum E { A(i64,), B, }\nfn main() -> i64 {\n    let e = E::A(43,);\n    match e {\n        E::A(v,) => return (v),\n        E::B => return 1,\n    }\n    return 2;\n}\n"), // r12_variant_comma
    (43, "fn main() -> i64 {\n    let x: i64 = 1;\n    assert(x == 1, \"one\");\n    return 43;\n}\n"), // r13_assert_msg
    (43, "fn main() -> i64 {\n    let x: i64 = 1;\n    assert (x == 1);\n    return 43;\n}\n"), // r14_assert_paren
    (43, "fn main() -> i64 {\n    let x: i64 = 1;\n    if (x > 0) { return 43; }\n    return 1;\n}\n"), // r15_if_paren
    (43, "fn main() -> i64 {\n    let mut i: i64 = 40;\n    while (i < 43) { i = (i + 1); }\n    return (i);\n}\n"), // r16_while_paren
    (43, "fn main() -> i64 {\n    let x: u8 = 43;\n    return (x) as i64;\n}\n"), // r17_cast
    (43, "fn main() -> i64 {\n    let x: i64 = 43;\n    let b: bool = false;\n    if !(b) { return -(-(x)); }\n    return 1;\n}\n"), // r18_unary
    (3, "fn main() -> i64 {\n    let t: (i64,) = (1,);\n    return 3;\n}\n"), // r19_one_never_read
    (3, "fn main() -> i64 {\n    if (1,) == (1,) { return 3; }\n    return 4;\n}\n"), // r20_one_equal
    (3, "fn main() -> i64 {\n    let a: (i64,) = (1,);\n    let b: (i64,) = (2,);\n    if a != b { return 3; }\n    return 4;\n}\n"), // r21_one_not_equal
    (43, "fn main() -> i64 {\n    let s: String = \"a\";\n    if (s) == (\"a\") { return 43; }\n    return 1;\n}\n"), // r22_string_eq_paren
    (43, "fn main() -> i64 {\n    let a: [i64; 2] = [1, 43];\n    return (a)[(1)];\n}\n"), // r23_index_paren
    (43, "fn main() -> i64 {\n    let t: (i64, i64) = ((40, 3));\n    return t.0 + (t).1;\n}\n"), // r24_tuple_in_paren
    (43, "fn id(t: (i64,)) -> (i64,) { return t; }\nfn main() -> i64 {\n    let a: (i64,) = (1,);\n    let b: (i64,) = id(a);\n    return 43;\n}\n"), // r26_one_to_one
    (43, "fn f() -> i64 { return 43; }\nfn main() -> i64 {\n    return (f());\n}\n"), // r27_call_in_paren
    (3, "fn main() -> i64 {\n    if (\"x\",) == (\"x\",) { return 3; }\n    return 4;\n}\n"), // r29_string_one_equal
    (3, "fn main() -> i64 {\n    let a = (\"x\",);\n    let b = (\"x\",);\n    if a == b { return 3; }\n    return 4;\n}\n"), // r30_string_names_equal
    (3, "fn main() -> i64 {\n    if (1.5,) == (1.5,) { return 3; }\n    return 4;\n}\n"), // r31_float_one_equal
    (43, "fn main() -> i64 {\n    let t: (i64,) = (43,);\n    let (a,) = t;\n    return a;\n}\n"), // r32_bind_one_name
    (43, "fn f(t: (i64,)) -> i64 { let (a,) = t; return a; }\nfn main() -> i64 {\n    return f((43,));\n}\n"), // r33_bind_one_param
    (43, "fn main() -> i64 {\n    let t: (i64,) = (1,);\n    match t {\n        (a,) => return a + 42,\n    }\n    return 2;\n}\n"), // r34_match_one
    (43, "fn main() -> i64 {\n    let x: i64 = 1;\n    match (x) {\n        1 => return 43,\n        _ => return 2,\n    }\n    return 3;\n}\n"), // r28_match_paren
    (43, "fn main() -> i64 {\n    let t: ([i64; 2],) = ([40, 3],);\n    return t.0[0] + t.0[1];\n}\n"), // e01 an array in one
    (43, "struct P { x: i64, }\nfn main() -> i64 {\n    let (a,) = (P { x: 43 },);\n    return a.x;\n}\n"), // e03 a record bound from one
    (4, "fn main() -> i64 {\n    let t: (u8,) = (250,);\n    let u = t.0;\n    let w = u + 10;\n    return w as i64;\n}\n"), // e04 narrow arithmetic wraps
    (43, "fn main() -> i64 {\n    let o: Option<(i64,)> = Some((43,));\n    match o {\n        Some((a,)) => return a,\n        None => return 1,\n    }\n    return 2;\n}\n"), // e05 in a payload pattern
    (43, "fn main() -> i64 {\n    let t: ((i64, i64),) = ((40, 3),);\n    match t {\n        (a,) => return a.0 + a.1,\n    }\n    return 2;\n}\n"), // e06 a pair bound by a pattern
    (43, "fn main() -> i64 {\n    let t: ((i64, i64),) = ((40, 3),);\n    let (a,) = t;\n    return a.0 + a.1;\n}\n"), // e07 a pair bound by a let
    (43, "fn id<T>(x: T) -> T { return x; }\nfn main() -> i64 {\n    let t = id((43,));\n    return 43;\n}\n"), // e09 through a type parameter
    (43, "fn id<T>(x: T) -> T { return x; }\nfn main() -> i64 {\n    let t = id((43,));\n    return t.0;\n}\n"), // e10 back from a type parameter
    (43, "fn main() -> i64 {\n    let (s,) = (\"x\",);\n    if s == \"x\" { return 43; }\n    return 2;\n}\n"), // e12 a string
    (43, "fn main() -> i64 {\n    let mut i: i64 = 0;\n    let mut s: i64 = 0;\n    while i < 2 {\n        let (a,) = (i + 1,);\n        if a == 1 { let (b,) = (40,); s = s + b; } else { let (c,) = (a + 1,); s = s + c; }\n        i = i + 1;\n    }\n    return s;\n}\n"), // e13 in branches of a loop
    (43, "fn f(x: i64) -> (i64,) { return (x,); }\nfn main() -> i64 {\n    let (a,) = f(43);\n    return a;\n}\n"), // e14 the result of a call
    (43, "fn main() -> i64 {\n    let k: i64 = 1;\n    let g = |k; t: (i64,)| -> i64 { k + t.0 };\n    return g((42,));\n}\n"), // e15 a closure parameter
    (43, "struct P { x: i64, }\ntrait A { fn add(self, t: (i64,)) -> i64 }\nimpl A for P {\n    fn add(self, t: (i64,)) -> i64 { return self.x + t.0; }\n}\nfn main() -> i64 {\n    let p = P { x: 40 };\n    return p.add((3,));\n}\n"), // e16 a method parameter
    (43, "fn main() -> i64 {\n    let t: (bool,) = (true,);\n    if t.0 { return 43; }\n    return 1;\n}\n"), // e17 bool
    (43, "fn main() -> i64 {\n    let t: (u64,) = (18446744073709551615,);\n    let (a,) = t;\n    if a > 5 { return 43; }\n    return 1;\n}\n"), // e18 u64 by a let
    (43, "fn main() -> i64 {\n    let t: (u64,) = (18446744073709551615,);\n    match t {\n        (a,) => { if a > 5 { return 43; } return 1; },\n    }\n    return 2;\n}\n"), // e19 u64 by a pattern
    (43, "fn main() -> i64 {\n    let t: (i64, (i64,)) = (40, (3,));\n    return t.0 + t.1.0;\n}\n"), // e21 last of a pair
    (43, "enum E { A((i64,)), B, }\nfn main() -> i64 {\n    let e = E::A((43,));\n    match e {\n        E::A(t) => return t.0,\n        E::B => return 1,\n    }\n    return 2;\n}\n"), // e23 in a variant
    (43, "enum E { A((i64,)), B, }\nfn main() -> i64 {\n    let e = E::A((43,));\n    match e {\n        E::A((a,)) => return a,\n        E::B => return 1,\n    }\n    return 2;\n}\n"), // e24 in a variant pattern
    (43, "fn main() -> i64 {\n    let t = (40, 3);\n    let (a,) = (t,);\n    return a.0 + a.1;\n}\n"), // e25 a named pair
    (43, "fn main() -> i64 {\n    let mut v: Vec<(i64,)> = vec_new();\n    vec_push(v, (43,));\n    return 43;\n}\n"), // e26 kept by a vector
    (43, "fn main() -> i64 {\n    let t = (1,);\n    let t = 42;\n    return t + 1;\n}\n"), // e31 shadowed by an integer
    (43, "fn main() -> i64 {\n    let t: i64 = 42;\n    if t > 1 { let t = (1,); }\n    return t + 1;\n}\n"), // e32 shadowed in an inner scope
    (43, "fn g(t: i64) -> i64 { return t; }\nfn main() -> i64 {\n    let t = (42,);\n    let u = g(t.0);\n    return u + 1;\n}\n"), // e33 handed on
    (43, "fn f() -> i64 { (43,).0 }\nfn main() -> i64 { return f(); }\n"), // e35 a tail value
    (43, "fn f() -> (i64,) { (43,) }\nfn main() -> i64 { return f().0; }\n"), // e36 a tail tuple
    (43, "fn main() -> i64 {\n    let mut t = (0,);\n    while t.0 < 43 { t = (t.0 + 1,); }\n    return t.0;\n}\n"), // e38 written in a loop
    (43, "fn main() -> i64 {\n    let mut a: [(i64,); 2] = [(1,), (3,)];\n    a[0] = (40,);\n    return a[0].0 + a[1].0;\n}\n"), // e39 written into an array
    (43, "fn main() -> i64 {\n    let t: (i64,) = ((43),);\n    let u: (i64,) = (t);\n    return (u).0;\n}\n"), // e52 in parentheses
    (43, "fn f(a: i64) -> (i64,) {\n    if a > 9 { return (1,); }\n    let r = (a,);\n    r\n}\nfn main() -> i64 {\n    let t = f(7);\n    if t.0 == 7 { return 43; }\n    return 1;\n}\n"), // e54 two ways out
    (43, "fn main() -> i64 {\n    let r: Result<(i64,), i64> = Ok((43,));\n    match r { Ok((a,)) => return a, Err(e) => return e, }\n    return 2;\n}\n"), // e55 in a result
    (43, "struct Q { a: (i64,), b: (i64, i64), }\nfn main() -> i64 {\n    let s = Q { a: (40,), b: (1, 3) };\n    return s.a.0 + s.b.1;\n}\n"), // e56 beside a pair field
    (43, "fn main() -> i64 {\n    let o: Option<(i64,)> = Some((43,));\n    let t = o.unwrap();\n    return t.0;\n}\n"), // e57 unwrapped
    (43, "fn f(t: (u32,)) -> i64 {\n    let (x,) = t;\n    if x > 5 { return 43; }\n    return 1;\n}\nfn main() -> i64 {\n    return f((4294967295,));\n}\n"), // k02 u32 of a parameter
    (43, "enum E { A(i64), B, }\nfn main() -> i64 {\n    let t = (E::A(43),);\n    match t {\n        (E::A(v),) => return v,\n        (E::B,) => return 1,\n    }\n    return 2;\n}\n"), // k06 variants in a pattern
    (43, "fn main() -> i64 {\n    let t = (2,);\n    match t {\n        (1,) => return 1,\n        (2,) => return 43,\n        _ => return 3,\n    }\n    return 4;\n}\n"), // k07 literals in patterns
    (43, "fn main() -> i64 {\n    let t = (\"b\",);\n    match t {\n        (\"a\",) => return 1,\n        (\"b\",) => return 43,\n        _ => return 3,\n    }\n    return 4;\n}\n"), // k09 strings in patterns
    (43, "fn main() -> i64 {\n    let t: (i32,) = (43,);\n    return t.0 as i64;\n}\n"), // k11 a cast of an i32
    (43, "fn main() -> i64 {\n    let t: (i32,) = (43,);\n    let a: i32 = t.0;\n    return a as i64;\n}\n"), // k12 i32
    (43, "fn main() -> i64 {\n    let v: Vec<i64> = vec_new();\n    let t = (v,);\n    let (w,) = t;\n    return 43 + vec_len(w);\n}\n"), // k13 a vector in one
    (43, "fn main() -> i64 {\n    let t: ([i64; 2],) = ([40, 3],);\n    let (a,) = t;\n    return a[0] + a[1];\n}\n"), // k14 an array bound by a let
    (43, "struct P { x: i64, }\nfn g(p: &P) -> i64 { return p.x; }\nfn main() -> i64 {\n    let p = P { x: 43 };\n    let t = (&p,);\n    return g(t.0);\n}\n"), // k16 a reference in one
    (43, "fn f(t: (i64,),) -> (i64,) {\n    let (a,) = t;\n    return (a + 1,);\n}\nfn main() -> i64 {\n    let t = f((42,),);\n    return t.0;\n}\n"), // k17 last commas everywhere
    (43, "fn h() -> Option<(i64,)> { return Some((43,)); }\nfn g() -> Option<i64> {\n    let t = h()?;\n    return Some(t.0);\n}\nfn main() -> i64 {\n    return g().unwrap_or(1);\n}\n"), // k18 through `?`
    (43, "fn main() -> i64 {\n    let t = (1, (2,), (40,));\n    let (a, b, c) = t;\n    return a + b.0 + c.0;\n}\n"), // k19 parts of three
    (43, "fn main() -> i64 {\n    let (a, b) = ((40,), (3,));\n    return a.0 + b.0;\n}\n"), // k20 two ones bound
    (43, "fn main() -> i64 {\n    let t = (-43,);\n    return -t.0;\n}\n"), // k21 negative
    (43, "fn main() -> i64 {\n    let t = (true,);\n    if !(t.0) { return 1; }\n    return 43;\n}\n"), // k22 not
    (43, "fn main() -> i64 {\n    let mut i: i64 = 0;\n    let mut t = (0, (0,));\n    while i < 43 { t = (i, (t.1.0 + 1,)); i = i + 1; }\n    return t.1.0;\n}\n"), // k24 in a pair, written in a loop
    (43, "fn main() -> i64 {\n    let t: (i8,) = (-1,);\n    if t.0 < 0 { return 43; }\n    return 1;\n}\n"), // k25 i8
    (43, "struct P { x: i64, }\nfn main() -> i64 {\n    let t = (43,);\n    let s = t.0;\n    let c = P { x: t.0 };\n    return c.x;\n}\n"), // k27 into a field
    (43, "fn id<T>(x: T) -> T {\n    let (y,) = (x,);\n    return y;\n}\nfn main() -> i64 {\n    let t: (i64,) = id((43,));\n    return t.0;\n}\n"), // k30 in a generic body
    (43, "fn main() -> i64 {\n    let t = (1.5,);\n    let (x,) = t;\n    if x > 1.0 { return 43; }\n    return 1;\n}\n"), // k31 f64 by a let
    (43, "fn main() -> i64 {\n    let o: Option<(u64,)> = Some((18446744073709551615,));\n    match o {\n        Some((x,)) => { if x > 5 { return 43; } return 1; },\n        None => return 2,\n    }\n    return 3;\n}\n"), // k32 u64 in a payload pattern
    (43, "fn main() -> i64 {\n    let t = (40,);\n    let u = (3,);\n    return t.0 + u.0;\n}\n"), // k34 two of them
];

/// A tuple of one that leaves its `region`: refused by the build, run by `mindc test`.
#[rustfmt::skip]
pub const LEAVES: (i32, &str) = (43, "fn main() -> i64 {\n    let t = (40, 3);\n    let r = region { (t.0 + t.1,) };\n    return r.0;\n}\n");
