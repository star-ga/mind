// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The rule reads the declaration behind a name: the innermost binding, the struct of the
//! receiver, the type of a payload, the module of a call. Each `RIGHT` row gives 4 on the
//! compiler before the rule and with it. Each `REFUSED` row gave a wrong value.

use super::{TARGET, all_ok, all_run, refused, runs};
use crate::common::{legs, project_parity};

const ITEMS: &str = "struct S { n: i64 }\nstruct T { n: unit, k: i64 }\n\
    enum E { A(unit), B(i64), C { u: unit, k: i64 } }\ntype R = Result<(), i64>;\n\
    fn none() { print(1); }\n\
    fn ok(v: i64) -> Result<(), i64> { if v > 9 { return Err(v); } return Ok({ print(v); }); }\n\
    fn same() -> R { return Ok({ none(); }); }\n\
    fn both(t: (unit, i64)) -> i64 { return t.1; }\n\
    fn pair() -> (unit, i64) { ({ none(); }, 4) }\n\
    fn far(x: &unit) -> i64 { return 4; }\n\
    fn show(v: i64) { print(v); }\n";

const RIGHT: &[(&str, &str)] = &[
    // The innermost binding of a name counts.
    (
        "loop_name",
        "let u = { none(); };\n    let mut a: i64 = 1;\n    for u in 0..3 { a = a + u; }\n    return a;",
    ),
    (
        "inner_let",
        "let u = { none(); };\n    let mut a: i64 = 1;\n    { let u: i64 = 4; a = u; }\n    return a;",
    ),
    (
        "pattern_name",
        "let u = { none(); };\n    return match p { u => u };",
    ),
    (
        "payload_name",
        "let u = { none(); };\n    let o: Option<i64> = Some(4);\n    return match o { Some(u) => u, None => 0 };",
    ),
    (
        "other_branch",
        "let u: i64 = 4;\n    if p > 9 { let u = { none(); }; } else { return u; }\n    return 9;",
    ),
    ("statement", "let u = { none(); };\n    u;\n    return 4;"),
    (
        "a_value_after_it",
        "let mut u = { none(); };\n    u = 4;\n    return u;",
    ),
    (
        "a_unit_after_it",
        "let mut u = { none(); };\n    u = { print(2); };\n    return 4;",
    ),
    // Two units are equal.
    (
        "equal_names",
        "let a = { none(); };\n    let b = { print(2); };\n    return if a == b { 4 } else { 5 };",
    ),
    (
        "equal_blocks",
        "return if { none(); } == { none(); } { 4 } else { 5 };",
    ),
    // The written type of the place, also inside of a tuple, an array, a payload, a reference.
    (
        "field_of_its_struct",
        "let mut t = T { n: none(), k: 4 };\n    t.n = { none(); };\n    return t.k;",
    ),
    (
        "payload",
        "let e = E.A({ none(); });\n    return match e { E.A(_) => 4, E.B(v) => v, E.C { u, k } => k };",
    ),
    (
        "payload_field",
        "let e = E.C { u: { none(); }, k: 4 };\n    return match e { E.A(_) => 1, E.B(v) => v, E.C { u, k } => k };",
    ),
    ("ok", "return match ok(1) { Ok(_) => 4, Err(e) => e };"),
    (
        "ok_by_an_alias",
        "return match same() { Ok(_) => 4, Err(e) => e };",
    ),
    (
        "some",
        "let o: Option<unit> = Some({ none(); });\n    return match o { Some(_) => 4, None => 0 };",
    ),
    (
        "tuple",
        "let t: (unit, i64) = ({ none(); }, 4);\n    return t.1;",
    ),
    ("tuple_argument", "return both(({ none(); }, 4));"),
    ("tuple_result", "let (u, k) = pair();\n    return k;"),
    (
        "array",
        "let t: [unit; 2] = [{ none(); }, none()];\n    return 4;",
    ),
    ("reference", "let u = { none(); };\n    return far(&u);"),
];

const REFUSED: &[(&str, &str)] = &[
    (
        "read_after_the_inner_scope",
        "let u = ~{ p = 5; };\n    for u in 0..3 { p = u; }\n    return u;",
    ),
    (
        "copy_of_the_name",
        "let u = ~{ p = 5; };\n    let w = u;\n    return w;",
    ),
    (
        "set_in_a_branch",
        "let mut u = ~{ p = 5; };\n    if p > 9 { u = 4; }\n    return u;",
    ),
    (
        "unit_beside_a_value",
        "return if ~{ p = 5; } ^== 5 { 4 } else { 5 };",
    ),
    (
        "value_beside_a_unit",
        "return if 5 ^== ~{ p = 5; } { 4 } else { 5 };",
    ),
    (
        "unit_unlike_a_value",
        "return if ~{ p = 5; } ^!= p { 4 } else { 5 };",
    ),
    (
        "field_of_the_other_struct",
        "let mut s = S { n: 4 };\n    s.n = ~{ none(); };\n    return s.n;",
    ),
    (
        "payload_with_a_value",
        "let e = E.B(~{ none(); });\n    return match e { E.A(_) => 4, E.B(v) => v, E.C { u, k } => k };",
    ),
    (
        "payload_field_with_a_value",
        "let e = E.C { u: none(), k: ~{ p = 5; } };\n    return match e { E.C { u, k } => k, _ => 0 };",
    ),
    (
        "some_with_a_value",
        "let o: Option<i64> = Some(~{ p = 5; });\n    return match o { Some(v) => v, None => 0 };",
    ),
    (
        "err_with_a_value",
        "let r: Result<(), i64> = Err(~{ p = 5; });\n    return match r { Ok(_) => 4, Err(e) => e };",
    ),
    (
        "tuple_part_with_a_value",
        "let t: (i64, unit) = (~{ p = 5; }, none());\n    return t.0;",
    ),
    (
        "element_with_a_value",
        "let t: [i64; 2] = [~{ p = 5; }, 4];\n    return t[0];",
    ),
    // A plain call where the type of the place is written.
    ("call", "let a: i64 = ~none();\n    return a;"),
    // A closure: its result type, not the one of the function around it.
    (
        "closure_return",
        "let f = |p; v: i64| -> i64 { return ~{ print(v); }; };\n    return f(1);",
    ),
    (
        "closure_with_no_result",
        "let f = |p; v: i64| { if v > 1 { print(v); } };\n    let a: i64 = ~{ f(5) };\n    return a;",
    ),
    (
        "closure_that_ends_in_a_binding",
        "let f = |p; v: i64| -> i64 { if v > 1 { return v; } ~let x: i64 = v + p; };\n    return f(4);",
    ),
    (
        "closure_argument",
        "let f = |p; v: i64| -> i64 { return v + p; };\n    return f(~{ none(); });",
    ),
];

/// The evaluator of `mindc test` has no closures: these rows run in the executable only.
const CLOSURES: &[(&str, &str)] = &[
    // A function with such a body is accepted, so a closure with it is too.
    (
        "closure_end_that_is_an_if_with_a_value",
        "let f = |p; v: i64| -> i64 { if v > 1 { v } };\n    return f(4);",
    ),
    (
        "closure_end_that_is_an_if_with_no_value",
        "let f = |p; v: i64| -> i64 { if v > 1 { print(v); } };\n    let a: i64 = f(5);\n    return 4;",
    ),
    (
        "closure_name",
        "let u = { none(); };\n    let f = |p; u: i64| -> i64 { return u + p; };\n    return f(0);",
    ),
    (
        "closure_return",
        "let f = |p; v: i64| { return { print(v); }; };\n    f(1);\n    return 4;",
    ),
    (
        "closure_that_returns",
        "let f = |p; v: i64| -> i64 { if v > 1 { return v; } if v < 2 { return 1; } };\n    return f(4);",
    ),
    // A closure ends as a function does: the `return` that the lowering adds is not judged.
    (
        "closure_that_falls_off",
        "let f = |p; v: i64| -> i64 { if v > 1 { return v; } };\n    return f(4);",
    ),
    (
        "closure_that_ends_in_a_while",
        "let f = |p; v: i64| -> i64 { let mut s: i64 = 0; while s < 9 { s = s + 1; if s >= v { return s; } } };\n    return f(4);",
    ),
    (
        "closure_that_ends_in_a_for",
        "let f = |p; v: i64| -> i64 { for i in 0..9 { if i >= v { return i; } } };\n    return f(4);",
    ),
    (
        "closure_that_ends_in_an_inner_if",
        "let f = |p; v: i64| -> i64 { if v > 9 { return v; } else if v > 1 { return p; } };\n    return f(5);",
    ),
    (
        "closure_with_the_name_of_a_function",
        "let show = |p; v: i64| -> i64 { return v + p; };\n    let a: i64 = { show(0) };\n    return a;",
    ),
];

const METHODS: &str = "trait Say {\n    fn say(self) -> unit\n    fn get(self) -> i64\n    \
    fn take(self, u: unit) -> i64\n    fn num(self, u: i64) -> i64\n}\nstruct Q { n: i64 }\n\
    impl Say for Q {\n    fn say(self) -> unit { print(self.n); }\n    \
    fn get(self) -> i64 { return self.n; }\n    fn take(self, u: unit) -> i64 { return self.n; }\n    \
    fn num(self, u: i64) -> i64 { return u; }\n}\nfn say(v: i64) -> i64 { return v; }\n";

const LIB: &str = "pub fn show(v: i64) -> i64 { return v + 1; }\n\
    pub fn quiet(v: i64) { print(v); }\npub fn hush(v: i64) -> unit { print(v); }\n\
    pub fn twice(v: i64) { return v + v; }\n\
    pub fn takes(u: unit, v: i64) -> i64 { return v; }\n\
    pub fn number(u: i64, v: i64) -> i64 { return u; }\n\
    pub struct W { n: unit, k: i64 }\npub enum E { A(unit), B(i64) }\n";

fn program(body: &str) -> String {
    format!("{ITEMS}fn run() -> i64 {{\n    let mut p: i64 = 4;\n    {body}\n}}\n")
}

#[test]
fn a_right_program_stays_right() {
    let row = |(name, body): &(&str, &str)| runs(&format!("name_{name}"), &program(body), 4);
    all_ok(RIGHT.iter().map(row).collect());
    let all = RIGHT.iter().chain(CLOSURES);
    let bodies: Vec<(String, i64)> = all.map(|(_, b)| (b.to_string(), 4)).collect();
    all_run("names", ITEMS, "    let mut p: i64 = 4;\n", &bodies);
}

#[test]
fn the_declaration_behind_the_place_refuses_it() {
    let row = |(name, body): &(&str, &str)| refused(&format!("name_bad_{name}"), &program(body));
    all_ok(REFUSED.iter().map(row).collect());
}

#[test]
fn a_method_is_read_by_the_type_of_its_receiver() {
    let run = |body: &str| {
        format!("{METHODS}fn run() -> i64 {{\n    let q = Q {{ n: 4 }};\n    {body}\n}}\n")
    };
    // `mindc test` reads no `impl` block: these rows run in the executable only.
    let right = [
        ("method_value", "let a: i64 = { q.get() };\n    return a;"),
        ("method_unit", "return q.take({ q.say(); });"),
        (
            "method_branches",
            "return q.take(if q.n > 1 { q.say() } else { q.say(); });",
        ),
        (
            "function_of_the_same_name",
            "let a: i64 = { say(4) };\n    return a;",
        ),
        ("method_as_argument", "return say(q.num(q.get()));"),
        (
            "method_of_an_element",
            "let qs: [Q; 1] = [Q { n: 4 }];\n    let a: i64 = qs[0].get();\n    return a;",
        ),
    ];
    for (stem, body) in right {
        let (status, text) = legs::check(TARGET, stem, &run(body));
        assert_eq!(status, 0, "{stem}: {text}");
    }
    let rows: Vec<(String, i64)> = right.iter().map(|(_, b)| (b.to_string(), 4)).collect();
    all_run("methods", METHODS, "    let q = Q { n: 4 };\n", &rows);
    all_ok(vec![
        refused(
            "method_end",
            &run("let a: i64 = ~{ q.say() };\n    return a;"),
        ),
        refused("method_argument", &run("return q.num(~{ q.say(); });")),
        refused("method_as_argument", &run("return q.num(~q.say());")),
        refused("method_in_a_call", &run("return say(~q.say());")),
        refused(
            "method_of_an_element",
            &run("let qs: [Q; 1] = [Q { n: 4 }];\n    let a: i64 = ~qs[0].say();\n    return a;"),
        ),
    ]);
}

/// The type of `q` is one of another module, or not written: the method alone tells its parameter.
#[test]
fn a_method_of_an_imported_type_takes_unit() {
    let lib = "pub trait Say {\n    fn take(self, u: unit) -> i64\n    fn num(self, u: i64) -> i64\n}\n\
               pub struct Q { n: i64 }\nimpl Say for Q {\n    \
               fn take(self, u: unit) -> i64 { return self.n; }\n    \
               fn num(self, u: i64) -> i64 { return u; }\n}\n\
               pub fn make(n: i64) -> Q { return Q { n: n }; }\n";
    let main = |body: &str| format!("import limb;\nfn score() -> i64 {{\n    {body}\n}}\n");
    let branches = "if q.n > 1 { print(1) } else { print(2) }";
    let written = format!("let q: limb.Q = limb.make(4);\n    return q.take({branches});");
    let inferred = format!("let q = limb.make(4);\n    return q.take({branches});");
    let literal = "let q = limb.Q { n: 4 };\n    return q.take({ print(1); });";
    for (name, body) in [
        ("literal", literal),
        ("result", &inferred),
        ("written", &written),
    ] {
        let stem = format!("unit_import_method_{name}");
        let (rc, out) = project_parity::check(&stem, &main(body), &[("limb", lib)]);
        assert_eq!(rc, 0, "{name}: {out}");
        project_parity::assert_build(&stem, &main(body), &[("limb", lib)], 4);
    }
    let wrong = main("let q = limb.make(4);\n    return q.num({ print(1); });");
    let (rc, out) = project_parity::check("unit_import_method_bad", &wrong, &[("limb", lib)]);
    assert_eq!(rc, 1, "{out}");
    assert!(out.contains("this has no value"), "{out}");
}

/// A name behind a module is a declaration of that module, whatever the file declares.
#[test]
fn an_import_is_read_by_its_own_declaration() {
    let main = |body: &str| format!("import limb;\nfn score() -> i64 {{\n    {body}\n}}\n");
    let hidden = "fn show(v: i64) { print(v); }\nfn takes(u: i64, v: i64) -> i64 { return u; }\n";
    let right = [
        (
            "value",
            main("let a: i64 = { limb.show(3) };\n    return a;"),
        ),
        (
            "inferred",
            main("let a: i64 = { limb.twice(2) };\n    return a;"),
        ),
        (
            "unit_argument",
            main("return limb.takes({ print(1); }, 4);"),
        ),
        (
            "struct",
            main("let w = limb.W { n: { print(1); }, k: 4 };\n    return w.k;"),
        ),
        (
            "variant",
            main(
                "let e = limb.E.A({ print(1); });\n    return match e { limb.E.A(_) => 4, limb.E.B(v) => v };",
            ),
        ),
    ];
    for (name, main) in &right {
        let stem = format!("unit_import_{name}");
        project_parity::assert_both(&stem, main, &[("limb", LIB)], 4);
        let (rc, out) = project_parity::check(&stem, main, &[("limb", LIB)]);
        assert_eq!(rc, 0, "{name}: {out}");
    }
    // The build has no module names for two functions of one name: `mindc test` only.
    let own = main("let a: i64 = { limb.show(2) };\n    return limb.takes({ show(1); }, a + 1);");
    let (ok, out) = project_parity::eval_passes(
        "unit_import_own",
        &(hidden.to_string() + &own),
        &[("limb", LIB)],
        4,
    );
    assert!(ok, "own_name: {out}");
    let wrong = [
        (
            "no_result",
            main("let a: i64 = { limb.quiet(3) };\n    return a;"),
        ),
        (
            "unit_result",
            main("let a: i64 = { limb.hush(3) };\n    return a;"),
        ),
        ("argument", main("return limb.number({ print(1); }, 4);")),
        (
            "struct",
            main("let w = limb.W { n: limb.quiet(1), k: { print(1); } };\n    return w.k;"),
        ),
        (
            "variant",
            main(
                "let e = limb.E.B({ print(1); });\n    return match e { limb.E.A(_) => 4, limb.E.B(v) => v };",
            ),
        ),
    ];
    for (name, main) in &wrong {
        let stem = format!("unit_import_bad_{name}");
        let (rc, out) = project_parity::check(&stem, main, &[("limb", LIB)]);
        assert_eq!(rc, 1, "{name}: {out}");
        assert_eq!(out.matches("this has no value").count(), 1, "{name}: {out}");
        assert!(out.contains("E2001"), "{name}: {out}");
    }
}
