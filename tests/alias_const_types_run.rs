// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An alias or a constant has the type of its declaration at every place, and no more.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test alias_const_types_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_refused, eval_passes};

/// An imported alias with the name of a type parameter does not take its place. Red when the
/// bare alias is read without a look at the type parameters.
#[test]
fn a_type_parameter_is_not_an_imported_alias() {
    let dep = "type T = u8\npub fn f() -> i64 { return 0; }\n";
    assert_both(
        "param_over_alias",
        "import dep;\nfn id<T>(x: T) -> T { return x; }\n\
         fn score() -> i64 { let r: i64 = id(300) + dep.f(); return r - 200; }\n",
        &[("dep", dep)],
        100,
    );
    assert_both(
        "param_over_float_alias",
        "import dep;\nfn id<T>(x: T) -> T { return x; }\n\
         fn score() -> i64 { let v: f64 = id(1.5) + 0.0; if v == 1.5 { return 1 + dep.f(); } return 2; }\n",
        &[("dep", "type T = f32\npub fn f() -> i64 { return 0; }\n")],
        1,
    );
    // The neighbour that stays: a name that is no type parameter is the imported alias.
    assert_both(
        "alias_beside_param",
        "import dep;\nfn id<T>(x: T) -> T { return x; }\n\
         fn score() -> i64 { let b: Byte = 200 + 100; let r: i64 = b as i64; return r + id(0) + dep.f(); }\n",
        &[(
            "dep",
            "pub type Byte = u8\npub fn f() -> i64 { return 0; }\n",
        )],
        44,
    );
}

/// A type parameter hides an imported alias only inside its function. Red when a parameter of
/// any function of the module or of an import hides the alias in the whole module.
#[test]
fn an_alias_beside_a_type_parameter_of_its_name_stays_the_alias() {
    let score = "fn score() -> i64 {\n    let a: i64 = 300\n    let k: Key = a as Key\n    \
                 if k == 44 && util.pairs(3) == 3 { return 1 }\n    return 0\n}\n";
    let same = "fn same<Key>(a: Key, b: Key) -> Key { return a }\n";
    let pairs = "pub fn pairs(n: i64) -> i64 { return same(n, 1) }\n";
    let main = format!("import types\nimport util\n{score}");
    let far = format!("{same}{pairs}");
    let types = "pub type Key = u8\n";
    assert_both(
        "alias_far_param",
        &main,
        &[("types", types), ("util", &far)],
        1,
    );
    let own = "import types\nfn pick<Key>(a: Key, b: Key) -> Key { return a }\n\
               fn make(n: i64) -> Key { return n as Key }\n\
               fn score() -> i64 {\n    let a: Key = make(300)\n    \
               if a == 44 && pick(1, 2) == 1 { return 1 }\n    return 0\n}\n";
    assert_both("alias_and_own_param", own, &[("types", types)], 1);
    let text = "import nums\nfn hi(w: Name) -> bool { return w == \"ann\" }\n\
                fn score() -> i64 { if hi(\"ann\") { return 1 + nums.pairs(0) } return 0 }\n";
    let nums = "pub type Name = String\npub fn same<Name>(a: Name, b: Name) -> Name { return a }\n\
                pub fn pairs(n: i64) -> i64 { return n }\n";
    assert_both("alias_of_a_text", text, &[("nums", nums)], 1);
}

/// A constant without a type that computes with a `u64` is a `u64`, in both engines. Red when only
/// a bare name of a constant of the module gives its type.
#[test]
fn a_constant_of_an_unsigned_computation_is_unsigned() {
    let max = "const A: u64 = 18446744073709551615;\n";
    for (stem, second) in [
        ("const_minus", "const B = A - 1;\n"),
        ("const_shift", "const B = A >> 1;\n"),
        (
            "const_of_cast",
            "const C = 18446744073709551615 as u64;\nconst B = C;\n",
        ),
    ] {
        let main =
            format!("{max}{second}fn score() -> i64 {{ if B > 5 {{ return 1; }} return 2; }}\n");
        assert_both(stem, &main, &[], 1);
    }
    assert_both(
        "const_imported",
        "import dep;\nconst B = dep.A;\nfn score() -> i64 { if B > 5 { return 1; } return 2; }\n",
        &[("dep", "pub const A: u64 = 18446744073709551615;\n")],
        1,
    );
    // The neighbour that stays signed.
    assert_both(
        "const_signed",
        "const A: i64 = 3;\nconst B = A - 4;\nfn score() -> i64 { if B < 0 { return 1; } return 2; }\n",
        &[],
        1,
    );
}

/// Such a constant with a number that an `i64` holds has the type of its place: an `i64` beside it
/// keeps its sign. Red when each constant that computes with a `u64` is a `u64`.
#[test]
fn a_constant_of_a_small_unsigned_number_keeps_the_sign_of_its_place() {
    let minutes = "fn minutes(d: i64) -> i64 { return d / MINUTE }\n\
                   fn score() -> i64 { return minutes(-120000) + 3 }\n";
    let own = format!("const SECOND: u64 = 1000\nconst MINUTE = SECOND * 60\n{minutes}");
    assert_both("small_product", &own, &[], 1);
    let far = format!("import dep\nconst MINUTE = dep.SECOND * 60\n{minutes}");
    let dep: &[(&str, &str)] = &[("dep", "pub const SECOND: u64 = 1000\n")];
    assert_both("small_product_imported", &far, dep, 1);
    let lanes = "const LANES: usize = 4\nconst BLOCK = LANES * 2\n\
                 fn score() -> i64 {\n    let n: i64 = 20\n    let mut c: i64 = 0\n    \
                 let mut left = n - BLOCK\n    while left >= 0 { left = left - BLOCK\n        \
                 c = c + 1 }\n    return c * 10 + n % BLOCK + (3 - BLOCK) / 2 }\n";
    assert_both("small_loop", lanes, &[], 22);
    let big = "import dep\nconst B = dep.A - 1\nfn half(x: i64) -> bool { return B / 2 > 5 }\n\
               fn score() -> i64 { if half(0) { return 1 } return 2 }\n";
    let dep: &[(&str, &str)] = &[("dep", "pub const A: u64 = 18446744073709551615\n")];
    assert_both("large_difference_imported", big, dep, 1);
}

/// A constant that a division, a remainder or a shift makes of a `u64` is its number beside an
/// `i64`, and unsigned beside a `u64`. Red when the build takes the sign of the parts.
#[test]
fn a_quotient_of_an_unsigned_constant_keeps_the_sign_of_its_place() {
    let head = "const T: u64 = 16\nconst P = T / 4\nconst Q = P - 8\nconst R = T % 9\n\
                const S = T >> 2\nconst BIG: u64 = 9223372036854775808\nconst HALF = BIG / 1\n";
    let main = format!(
        "{head}fn dist(x: i64) -> i64 {{ let d = x - P\n    return if d < 0 {{ 0 - d }} else {{ d }} }}\n\
         fn high(u: u64) -> i64 {{ return (u / P) as i64 }}\n\
         fn below(u: u64) -> bool {{ return u < HALF && u - P > 100 }}\n\
         fn score() -> i64 {{\n    let d: i64 = -12\n    let e: i64 = -3\n    let g: i64 = e * P\n    \
         if d / P != -3 {{ return 2 }}\n    if d / Q != 3 {{ return 3 }}\n    \
         if d / R != -1 {{ return 4 }}\n    if d / S != -3 {{ return 5 }}\n    \
         if g / 2 != -6 {{ return 6 }}\n    if dist(2) != 2 {{ return 7 }}\n    \
         if high(9223372036854775808) != 2305843009213693952 {{ return 8 }}\n    \
         if !(e < P) || e > S || !below(2) {{ return 9 }}\n    return 1 }}\n"
    );
    assert_both("quotient", &main, &[], 1);
    let far = "import dep\nconst P = dep.TOTAL / 4\nfn score() -> i64 { let d: i64 = -12\n    return d / P + 4 }\n";
    let dep: &[(&str, &str)] = &[("dep", "pub const TOTAL: u64 = 16\n")];
    assert_both("quotient_imported", far, dep, 1);
}

/// `main` compares an unsigned value with a mark below 0: it is refused. With `cast` in the place of
/// `mark` it compares the word that `as u64` makes of the mark, and `score()` is `expected`.
fn mark_with_a_cast(
    stem: &str,
    main: &str,
    (mark, cast): (&str, &str),
    dep: &[(&str, &str)],
    expected: i64,
) {
    assert!(main.contains(mark), "{stem}: positive control");
    assert_refused(stem, main, dep, &["E2001", "is never below 0"]);
    assert_both(
        &format!("{stem}_cast"),
        &main.replace(mark, cast),
        dep,
        expected,
    );
}

/// `-1` is a mark for "none" in an unsigned place: the program writes the cast where it asks for it,
/// for the number is below 0 and no `u64` is. A signed variable compares as a number.
#[test]
fn a_mark_below_zero_is_found_in_an_unsigned_place() {
    let find = |ty: &str| {
        format!("fn find(n: i64) -> {ty} {{ if n > 3 {{ return 7 }} return NONE as {ty} }}\n")
    };
    for ty in ["u64", "usize"] {
        let main = format!(
            "const NONE = -1\n{}fn score() -> i64 {{ let r = find(1)\n    \
             if r != NONE {{ return 2 }}\n    if find(9) == NONE {{ return 3 }}\n    \
             if r == NONE {{ return 1 }}\n    return 0 }}\n",
            find(ty)
        );
        let cast = format!("NONE as {ty} {{");
        mark_with_a_cast(&format!("mark_{ty}"), &main, ("NONE {", &cast), &[], 1);
        let main = main
            .replace("const NONE = -1", "import marks")
            .replace("NONE", "marks.NONE");
        let marks: &[(&str, &str)] = &[("marks", "pub const NONE = -1\n")];
        let cast = format!("marks.NONE as {ty} {{");
        let forms = ("marks.NONE {", cast.as_str());
        mark_with_a_cast(&format!("mark_{ty}_imported"), &main, forms, marks, 1);
        let main = format!(
            "const NONE = -1\n{}fn score() -> i64 {{ match find(1) {{ -1 => 1, _ => 0 }} }}\n",
            find(ty)
        );
        let forms = ("{ -1 =>", "{ 18446744073709551615 =>");
        mark_with_a_cast(&format!("mark_{ty}_pattern"), &main, forms, &[], 1);
    }
    for (stem, test, forms) in [
        (
            "mark_written",
            "if r == -1 { return 1 }",
            ("-1 {", "-1 as u64 {"),
        ),
        (
            "mark_typed",
            "if r == TYPED { return 1 }",
            ("TYPED {", "TYPED as u64 {"),
        ),
        (
            "mark_not_equal",
            "if r != -1 { return 2 }\n    return 1",
            ("-1 {", "-1 as u64 {"),
        ),
        (
            "mark_first",
            "if TYPED == r { return 1 }",
            ("TYPED ==", "TYPED as u64 =="),
        ),
    ] {
        let main = format!(
            "const NONE = -1\nconst TYPED: i64 = -1\n{}fn score() -> i64 {{ let r = find(1)\n    \
             {test}\n    return 2 }}\n",
            find("u64")
        );
        mark_with_a_cast(stem, &main, forms, &[], 1);
    }
    let local = format!(
        "const NONE = -1\n{}fn score() -> i64 {{ let r = find(1)\n    let m: i64 = -1\n    \
         if r == m {{ return 1 }}\n    if r == m as u64 {{ return 2 }}\n    return 3 }}\n",
        find("u64")
    );
    assert_both("mark_local", &local, &[], 2);
    let down = "const END = -1\nfn score() -> i64 {\n    let a: array<i64> = [1, 2, 3, 4]\n    \
                let mut i: usize = 3\n    let mut s: i64 = 0\n    \
                while i != END { s = s + a[i]\n        i = i - 1 }\n    return s }\n";
    mark_with_a_cast(
        "mark_ends_a_loop",
        down,
        ("END {", "END as usize {"),
        &[],
        10,
    );
}

/// The `u64` result of a C function that an imported module declares. Red when the evaluator looks
/// at the declarations of the module that runs alone.
#[test]
fn a_foreign_result_of_an_imported_module_has_its_sign() {
    let dep = "extern \"C\" { fn lseek(fd: i32, off: i64, whence: i32) -> u64; }\n\
               pub fn f(n: i64) -> i64 { if lseek(-1, 0, 0) > 5 { return 1; } return 2; }\n";
    assert_both(
        "foreign_of_import",
        "import dep;\nfn score() -> i64 { return dep.f(1); }\n",
        &[("dep", dep)],
        1,
    );
}

/// A borrow of a `u64` is that number where it is cast and where it is an argument of a generic
/// parameter.
#[test]
fn a_borrow_of_an_unsigned_number_keeps_its_sign() {
    assert_both(
        "borrow_cast",
        "fn f(p: &u64) -> i64 { if (p as f64) > 5.0 { return 1; } return 2; }\n\
         fn score() -> i64 { let x: u64 = 0 - 1; return f(&x); }\n",
        &[],
        1,
    );
    let generic = "fn big<T>(x: T) -> i64 { if x > 5 { return 1; } return 2; }\n\
                   fn f(p: &u64) -> i64 { return big(p); }\n\
                   fn score() -> i64 { let b: u64 = 0 - 1; return f(&b); }\n";
    // The build refuses the call by name; `mindc test` runs it.
    let (ok, log) = eval_passes("borrow_generic", generic, &[], 1);
    assert!(ok, "a generic call with a borrow: {log}");
}

/// Two tensors with no dimension compare by their values. The build refuses the program, so the
/// evaluator is the only answer.
#[test]
fn two_scalar_tensors_compare_by_value() {
    let main = "fn score() -> i64 { let f = tensor.ones(f64, (2, 3)); let g = tensor.ones(f64, (2, 2)); \
                if tensor.sum(f) == tensor.sum(g) { return 1; } if tensor.sum(f) > tensor.sum(g) { return 2; } return 3; }\n";
    let (ok, log) = eval_passes("scalar_tensors", main, &[], 2);
    assert!(ok, "{log}");
}

/// `println` of a text ends the line under `mindc test`, as `print` of a text does not.
#[test]
fn println_ends_its_line_under_mindc_test() {
    let (ok, log) = eval_passes(
        "println_lines",
        "fn score() -> i64 { println(\"a\"); println(5); print(\"c\"); println(\"d\"); return 1; }\n",
        &[],
        1,
    );
    assert!(ok, "{log}");
    assert!(log.contains("a\n5\ncd\n"), "the lines: {log:?}");
}

/// An imported alias written by its name is its target in a struct field and as the element of a
/// list. Red when only the outer type of an annotation is read through the imports.
#[test]
fn an_imported_alias_is_its_target_in_a_field_and_an_element() {
    let dep: &[(&str, &str)] = &[("dep", "pub type Byte = u8\n")];
    assert_both(
        "alias_field",
        "import dep;\nstruct S { x: Byte }\n\
         fn score() -> i64 { let s = S { x: 200 + 100 }; return s.x as i64; }\n",
        dep,
        44,
    );
    assert_both(
        "alias_element",
        "import dep;\n\
         fn score() -> i64 { let a: array<Byte> = [200, 100]; return (a[0] + a[1]) as i64; }\n",
        dep,
        44,
    );
}

/// A search index that starts at -1 stays signed when the function asks for "not found" with
/// `at >= 0` or `at < 0`, although the loop variable that it gets is a `u64`. A `-1` that stands
/// for the largest number is asked nothing like that and becomes a `u64`. Red when such a `let`
/// takes the type of the assignment, or never does.
#[test]
fn a_search_index_that_starts_below_zero_stays_signed() {
    let find = |ask: &str| {
        format!(
            "fn find(v: array<i64>, n: usize, x: i64) -> i64 {{\n    let mut at = -1\n    \
             for i in 0..n {{ if v[i] == x {{ at = i }} }}\n    if {ask} {{ return 5 }}\n    \
             return at + 1 }}\nfn score() -> i64 {{\n    let mut v: array<i64> = []\n    \
             v.push(8)\n    v.push(9)\n    return find(v, 2, 7) * 10 + find(v, 2, 9) }}\n"
        )
    };
    for (stem, ask) in [
        ("at_below", "at < 0"),
        ("at_least", "!(at >= 0)"),
        ("at_mark", "at <= -1"),
    ] {
        assert_both(stem, &find(ask), &[], 52);
    }
    assert_both("at_word", &find("at == -1"), &[], 52);
    // The largest one: `-1` is below each number, whatever is asked first.
    for (stem, ask) in [
        ("most_above", "x > best"),
        ("most_below", "best < x"),
        ("most_equal", "x >= best"),
    ] {
        let most = format!(
            "fn most(n: u64) -> i64 {{\n    let mut best = -1\n    \
             for x in 0..n {{ if {ask} {{ best = x }} }}\n    return best as i64 }}\n\
             fn of(v: array<u64>) -> i64 {{\n    let mut best = -1\n    \
             for x in v {{ if {ask} {{ best = x }} }}\n    return best as i64 }}\n\
             fn score() -> i64 {{\n    let v: array<u64> = [3, 9, 4]\n    \
             if most(3) == 2 && of(v) == 9 && most(0) == -1 {{ return 1 }}\n    return 0 }}\n"
        );
        assert_both(stem, &most, &[], 1);
    }
    let least = "fn least(a: usize, b: usize) -> i64 {\n    let mut m = -1\n    \
                 if a < m { m = a }\n    if b < m { m = b }\n    return m as i64 }\n\
                 fn score() -> i64 { return least(9, 4) }\n";
    assert_both("least_of_all", least, &[], 4);
}
