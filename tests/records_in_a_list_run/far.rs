// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record that a function of another file makes, at a place of another record.

use super::assert_right;
use super::common::project_parity::{
    Modules, assert_build, assert_refused, assert_unread_element, assert_unread_own,
    assert_wrong_layout, check,
};

/// `Q` has the fields of `P` at other places, `T` has a text in the place of a number, `S` has one
/// field less, `L` has one more behind them, `N` has other names.
pub(super) const FAR: &[(&str, &str)] = &[(
    "far",
    "pub struct Q { y: i64, x: i64 }\npub struct T { a: string, b: i64 }\npub struct S { x: i64 }\n\
     pub struct L { x: i64, y: i64, z: i64 }\npub struct N { a: i64, b: i64 }\npub type A = Q;\n\
     pub struct W { n: i64, q: A }\n\
     pub fn q() -> A { return Q { y: 20, x: 10 }; }\npub fn t() -> T { return T { a: \"abc\", b: 1 }; }\n\
     pub fn s() -> S { return S { x: 10 }; }\npub fn l() -> L { return L { x: 10, y: 20, z: 5 }; }\n\
     pub fn n() -> N { return N { a: 10, b: 20 }; }\npub fn w() -> W { return W { n: 1, q: q() }; }\n\
     pub fn list() -> array<A> { return [q()]; }\npub fn some() -> Option<A> { return Some(q()); }\n\
     pub fn first(v: array<Q>) -> i64 { let e = v[0]; return e.x; }\npub fn one(p: Q) -> i64 { return p.x; }\n",
)];

/// The program with the record of its place where `far` makes another one.
pub(super) fn own_records(program: &str) -> String {
    let own = "P { x: 10, y: 20 }";
    let list = format!("{program}fn mine() -> array<P> {{ return [{own}]; }}\n");
    ["far.q()", "far.t()", "far.s()"]
        .iter()
        .fold(list.replace("far.list()", "mine()"), |text, call| {
            text.replace(call, own)
        })
}

/// The lines of another file are not followed. A record that they make has the layout of the place,
/// or the program gets a warning that names both types. `v[i].x`, `v.pop().x` and `m.get(1).x` read
/// a field of an element that has no name. 0.10.8 refused such a read, and it stays refused with the
/// record of its place too. What 0.10.8 built is built.
#[test]
fn a_record_of_another_file_has_the_layout_of_its_place() {
    let own = "import far;\nstruct P { x: i64, y: i64 }\nstruct H { p: P }\n\
        fn gx(p: P) -> i64 { return p.x; }\nfn two() -> i64 { return 2; }\nstruct All { v: array<P> }\n";
    let score = |body: &str| format!("{own}fn score() -> i64 {{ {body} }}\n");
    assert_right("far_head", &score("return 10;"), FAR, 10, false);
    for (name, body) in [
        (
            "push",
            "let mut v: array<P> = []; v.push(far.q()); return v[0].x;",
        ),
        (
            "pop",
            "let mut v: array<P> = []; v.push(far.q()); return v.pop().x;",
        ),
        (
            "popped",
            "let mut v: array<P> = []; v.push(far.q()); let e = v.pop(); return e.x;",
        ),
        (
            "nested",
            "let v: array<P> = [far.q()]; let w = [v]; return w[0][0].x;",
        ),
        (
            "map",
            "let mut m: map<i64, P> = {}; m.insert(1, far.q()); return m.get(1).x;",
        ),
        ("list", "let v: array<P> = far.list(); return v[0].x;"),
        (
            "text",
            "let mut v: array<P> = []; v.push(far.t()); return v[0].x;",
        ),
        (
            "shorter",
            "let mut v: array<P> = []; v.push(far.s()); return v[0].y;",
        ),
        (
            "second_name",
            "let v: array<P> = []; let w = v; w.push(far.q()); return v[0].x;",
        ),
        (
            "field_of_a_list",
            "let a = All { v: far.list() }; let e = a.v[0]; return e.x;",
        ),
        (
            "match_of_two",
            "let p = match two() { 1 => P { x: 1, y: 2 }, _ => far.q() };\n\
             let mut v: array<P> = []; v.push(p); return v[0].x;",
        ),
        (
            "field_of_an_element",
            "let mut v: array<H> = []; v.push(H { p: far.q() }); return v[0].p.x;",
        ),
        (
            "name_of_a_match",
            "let mut v: array<P> = []; v.push(far.q()); return match v.pop() { e => e.x };",
        ),
    ] {
        let name = format!("far_{name}");
        // `mindc test` runs no map and no `pop`, and it finds no field of that name or a text in it.
        let not_run = ["map<", ".pop()", "far.s()", "far.t()"];
        let value = (!not_run.iter().any(|part| body.contains(part))).then_some(10);
        assert_unread_element(&name, &score(body), FAR, value);
        let own_not_run = ["map<", ".pop()"].iter().any(|part| body.contains(part));
        let right = if body.contains(".y") { 20 } else { 10 };
        let own = own_records(&score(body));
        assert_unread_own(
            &format!("{name}_own"),
            &own,
            FAR,
            (!own_not_run).then_some(right),
        );
    }
    let set = "fn set(v: array<P>) -> i64 { v.push(far.q()); return 0; }\n";
    let parameter = score("let v: array<P> = []; set(v); return v[0].x;") + set;
    assert_unread_element("far_parameter", &parameter, FAR, Some(10));
    let both = ["`P`", "`far.Q`"];
    let longer = ["`P`", "`far.L`"];
    for (name, body, value, words) in [
        ("argument", "return gx(far.q());", 20, both),
        ("let", "let p: P = far.q(); return p.x;", 20, both),
        (
            "field",
            "let h: H = H { p: far.q() }; return h.p.x;",
            20,
            both,
        ),
        (
            "name",
            "let v = far.q(); let p: P = v; return p.x;",
            20,
            both,
        ),
        (
            "assign",
            "let mut p = P { x: 1, y: 2 }; p = far.q(); return p.x;",
            20,
            both,
        ),
        (
            "if_of_two",
            "let p = if two() == 1 { P { x: 1, y: 2 } } else { far.q() }; return gx(p);",
            20,
            ["`P`", "`P` or `far.Q`"],
        ),
        (
            "option",
            "let o: Option<P> = far.some(); match o { Some(p) => gx(p), None => 0 }",
            20,
            ["`Option<P>`", "`Option<far.Q>`"],
        ),
        ("longer", "let p: P = far.l(); return p.x;", 10, longer),
        (
            "longer_push",
            "let mut v: array<P> = []; v.push(far.l()); return v[0].x;",
            10,
            longer,
        ),
        (
            "beside",
            "let n = gx(far.l()); let mut v: array<P> = []; v.push(P { x: n, y: 2 }); return v[0].x;",
            10,
            longer,
        ),
        (
            "known_reads",
            "let v: array<P> = [P { x: 1, y: 2 }]; let e = v[0]; let mut s = v[0].y + e.y + e.x;\n\
             for p in v { s = s + p.x; } return s + gx(far.l()) - 6;",
            10,
            longer,
        ),
        (
            "other_names",
            "let p: P = far.n(); return p.x;",
            10,
            ["`P`", "`far.N`"],
        ),
        (
            "length",
            "let v: array<P> = far.list(); return v.length + 9;",
            10,
            ["`array<P>`", "`array<far.Q>`"],
        ),
        (
            "not_read",
            "let p = if two() == 1 { P { x: 1, y: 2 } } else { far.q() }; let r: P = p; return 10;",
            10,
            ["`P`", "`P` or `far.Q`"],
        ),
    ] {
        let (stem, program) = (format!("far_{name}"), score(body));
        let (status, log) = check(&format!("{stem}_check"), &program, FAR);
        assert_eq!(status, 0, "{name}:\n{log}");
        for word in words.iter().chain(&["refused from 0.11 on"]) {
            assert!(log.contains(word), "{name}: {word}\n{log}");
        }
        match name {
            // A read of an element that has no name, as above.
            "longer_push" | "beside" => assert_unread_element(&stem, &program, FAR, Some(value)),
            _ => assert_build(&stem, &program, FAR, value),
        }
    }
    // The other file reads a moved field of the record of this one.
    for (name, body) in [
        ("way_back", "return far.one(P { x: 10, y: 20 });"),
        (
            "list_back",
            "let v: array<P> = [P { x: 10, y: 20 }]; return far.first(v);",
        ),
    ] {
        assert_wrong_layout(&format!("far_{name}"), &score(body), FAR, 10);
    }
    // The read of any file of the program counts.
    let reads = "import far;\npub fn first(v: array<far.Q>) -> i64 { return v[0].x; }\n";
    let program = score("let p: P = far.q(); return 10;");
    let program = program.replacen("import far;", "import far;\nimport reads;", 1);
    let modules: Modules = &[FAR[0], ("reads", reads)];
    assert_unread_element("far_other_file", &program, modules, Some(10));
    for (name, body) in [
        ("the_same", "let p: far.Q = far.q(); return p.x;"),
        ("the_cast", "let p: P = far.l() as P; return p.x;"),
    ] {
        assert_right(&format!("far_{name}"), &score(body), FAR, 10, false);
    }
    let alias = score("let v: array<far.Q> = far.list(); return v[0].x;");
    assert_unread_own("far_the_same_alias", &alias, FAR, Some(10));
}

/// A program keeps several kinds of a record as the short record that they begin with. It reads the
/// kind, and then the whole record again. 0.10.8 built it, and it is right.
#[test]
fn a_record_that_begins_with_the_fields_of_another_one_builds() {
    let far = "pub struct Shape { kind: i64, id: i64 }\npub struct Circle { kind: i64, id: i64, r: i64 }\n\
        pub fn circle() -> Circle { return Circle { kind: 1, id: 5, r: 10 }; }\n";
    let modules: Modules = &[("shapes", far)];
    let own = "fn area(s: far.Shape) -> i64 { if s.kind == 1 { let c: far.Circle = s; return c.r; } return 0; }\n";
    for (name, body, later) in [
        ("argument", "return area(far.circle());", true),
        (
            "list",
            "let mut v: array<far.Shape> = []; v.push(far.circle()); return area(v[0]);",
            true,
        ),
        ("cast", "return area(far.circle() as far.Shape);", true),
    ] {
        let program = format!("import shapes;\n{own}fn score() -> i64 {{ {body} }}\n");
        let program = program.replace("far.", "shapes.");
        assert_right(&format!("begins_{name}"), &program, modules, 10, later);
    }
}

/// `ka` writes the name `P` and does not declare it: 0.10.8 gave it the own `P` of the program, so
/// its values were right there. Now it has the `P` of `kd`, whose fields have other places.
#[test]
fn a_third_module_with_the_name_of_an_own_record_is_refused_where_it_reads_or_makes_one() {
    let kd = "pub struct P { y: i64, x: i64 }\npub fn z() -> P { return P { y: 1, x: 2 }; }\n";
    let made = "use kd.P;\npub fn mk() -> P { return P { x: 10, y: 20 }; }\n\
        pub fn all() -> array<P> { return [mk()]; }\n";
    let read = "use kd.P;\nuse kd.z;\npub struct Box { p: P }\npub fn b() -> Box { return Box { p: z() }; }\n\
        pub fn take(b: Box) -> i64 { return b.p.x; }\n";
    let taken = "use kd.P;\nuse kd.z;\npub struct Box { p: P }\npub fn b() -> Box { return Box { p: z() }; }\n\
        pub fn take(b: Box) -> i64 { return match b.p { P { x, y } => x }; }\n";
    let other = "use kd.P;\nuse kd.z;\npub struct Box { p: P }\npub struct Vec2 { x: i64, y: i64 }\n\
        pub fn b() -> Box { return Box { p: z() }; }\nfn vx(v: Vec2) -> i64 { return v.x; }\n\
        pub fn take(b: Box) -> i64 { return vx(Vec2 { x: 10, y: 4 }); }\n";
    let score = |body: &str| {
        format!("import ka;\nstruct P {{ x: i64, y: i64 }}\nfn score() -> i64 {{ {body} }}\n")
    };
    for (name, ka, body) in [
        ("let", made, "let p: P = ka.mk(); return p.x;"),
        (
            "list",
            made,
            "let v: array<P> = ka.all(); for e in v { return e.x; } return 0;",
        ),
        (
            "hidden_name",
            made,
            "let q: P = ka.mk(); if q.y == 0 { let q = P { x: 10, y: 20 }; return q.x; } return q.x;",
        ),
        (
            "read",
            read,
            "let mut b = ka.b(); b.p = P { x: 10, y: 20 }; return ka.take(b);",
        ),
        (
            "pattern",
            taken,
            "let mut b = ka.b(); b.p = P { x: 10, y: 20 }; return ka.take(b);",
        ),
    ] {
        let modules: Modules = &[("kd", kd), ("ka", ka)];
        assert_wrong_layout(&format!("third_{name}"), &score(body), modules, 10);
    }
    let modules: Modules = &[("kd", kd), ("ka", other)];
    let another = score("let mut b = ka.b(); b.p = P { x: 10, y: 20 }; return ka.take(b);");
    assert_right("third_other_record", &another, modules, 10, true);
    let modules: Modules = &[("kd", kd), ("ka", made)];
    let length =
        score("let v: array<P> = ka.all(); let p = P { x: 10, y: 20 }; return v.length + p.x - 1;");
    assert_right("third_length", &length, modules, 10, true);
    let beside = "let a: array<P> = [P { x: 10, y: 20 }]; let n = a[0].x; let v: array<P> = ka.all(); \
        return v.length + n - 1;";
    assert_right("third_length_beside", &score(beside), modules, 10, true);
}

/// A pattern of a third module reads the fields at the places of the record that it names. 0.10.8
/// refused that pattern on each value, and here `x` is read at the place of `y`.
#[test]
fn a_third_module_that_takes_another_record_apart_is_refused() {
    let kc = "pub struct Q { x: i64, y: i64 }\npub type P = Q;\n";
    let whole = "match p { P { x, y } => x * 100 + y }";
    for (name, apart) in [
        ("match", format!("return {whole};")),
        (
            "renamed",
            "return match p { P { x: a, y: b } => a * 100 + b };".into(),
        ),
        ("let", "let P { x, y } = p; return x * 100 + y;".into()),
        (
            "statement",
            "match p { P { x, y } => { return x * 100 + y; } } return 0;".into(),
        ),
    ] {
        let kz = format!("import kc;\npub fn apart(p: P) -> i64 {{ {apart} }}\n");
        for (place, body) in [
            ("argument", "return kz.apart(P { x: 10, y: 20 });"),
            ("name", "let p: P = P { x: 10, y: 20 }; return kz.apart(p);"),
            (
                "element",
                "let v: array<P> = [P { x: 10, y: 20 }]; return kz.apart(v[0]);",
            ),
            (
                "field",
                "let h = H { p: P { x: 10, y: 20 } }; return kz.apart(h.p);",
            ),
        ] {
            let main = format!(
                "import kz;\nstruct P {{ y: i64, x: i64 }}\nstruct H {{ p: P }}\n\
                 fn score() -> i64 {{ {body} }}\n"
            );
            let modules: Modules = &[("kc", kc), ("kz", &kz)];
            assert_refused(&format!("apart_{name}_{place}"), &main, modules, &["E2001"]);
        }
    }
}

/// 0.10.8 refused the bare name of a record that two imported modules have. It is one of them now:
/// a line that reads a moved field refuses the record of the other module, else there is a warning.
#[test]
fn the_bare_name_of_two_modules_is_one_record() {
    let hidden = "struct Grant { b: i64, a: i64 }\n\
        pub fn hid() -> Grant { return Grant { a: 1, b: 2 }; }\n";
    let base = "pub struct Grant { pub a: i64, pub b: i64 }\n\
        pub fn make() -> Grant { return Grant { a: 40, b: 2 }; }\n";
    let modules = [("base", base), ("hidden", hidden)];
    let program = |body: &str| {
        format!(
            "import base;\nimport hidden;\nfn first(g: Grant) -> i64 {{ return 7; }}\n\
             fn score() -> i64 {{ {body} }}\n"
        )
    };
    let wrong = program("let g: Grant = hidden.hid(); return g.a;");
    assert_wrong_layout("border_bare_let", &wrong, &modules, 1);
    let literal = "import base;\nuse hidden.Grant;\n\
        fn score() -> i64 { let g: base.Grant = Grant { a: 1, b: 2 }; return g.a; }\n";
    assert_wrong_layout("border_bare_literal", literal, &modules, 1);
    let right = program("let g: Grant = base.make(); return first(g) + g.a - 5;");
    assert_right("border_bare_right", &right, &modules, 42, false);
}
