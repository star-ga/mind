// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Structs and private functions of one name in several modules: each value is read with the
//! layout of the module that declares it, and each module calls its own private function.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

#[path = "struct_owner/alias_names.rs"]
mod alias_names;
mod common;
#[path = "struct_owner/unseen_casts.rs"]
mod unseen_casts;
#[path = "struct_owner/unseen_names.rs"]
mod unseen_names;
#[path = "struct_owner/unseen_operators.rs"]
mod unseen_operators;

use common::project_parity::{
    Modules, Outcome, assert_both, assert_build, build_outcome, can_build,
};
use unseen_names::warned;

/// A struct of the program with the name of a private struct of std, in another field order.
#[test]
fn a_std_value_is_read_with_the_std_layout() {
    let main = "import std.tui;
struct Box { width: i64, height: i64, row: i64, col: i64, }
fn score() -> i64 {
    let b = tui.tui_box_new(2, 3, 40, 10);
    let c = Box { width: 7, height: 8, row: 1, col: 1 };
    if tui.tui_box_width(b) != 40 {
        return 0;
    }
    return b.width + b.row * 100 + c.width;
}";
    assert_both("owner_std", main, &[], 247);
}

/// `Row` is written the same in both modules, the `Item` that it holds is not.
#[test]
fn a_struct_field_has_the_layout_of_its_own_module() {
    let main = "import lib_a;
import lib_b;
fn score() -> i64 {
    let p = lib_a.mka();
    let q = lib_b.mkb();
    return p.it.y * 10 + q.it.y;
}";
    let a = "pub struct Item { x: i64, y: i64 }
pub struct Row { n: i64, it: Item }
pub fn mka() -> Row {
    return Row { n: 1, it: Item { x: 1, y: 5 } };
}
";
    let b = "pub struct Item { y: i64, x: i64 }
pub struct Row { n: i64, it: Item }
pub fn mkb() -> Row {
    return Row { n: 2, it: Item { y: 7, x: 9 } };
}
";
    let modules: Modules = &[("lib_a", a), ("lib_b", b)];
    assert_both("owner_nested", main, modules, 57);
}

/// A type written with its module is the struct of that module, not the local one.
#[test]
fn a_qualified_struct_type_is_the_struct_of_that_module() {
    let main = "import geo.shapes;
struct Point { x: i64, y: i64 }
fn gety(p: shapes.Point) -> i64 {
    return p.y;
}
fn score() -> i64 {
    let o = Point { x: 1, y: 2 };
    return gety(shapes.mk()) * 10 + o.y;
}";
    let shapes = "pub struct Point { y: i64, x: i64 }
pub fn mk() -> Point {
    return Point { y: 7, x: 9 };
}
";
    assert_both("owner_qualified", main, &[("geo/shapes", shapes)], 72);
}

/// A struct that a module keeps out of its export list is not what a bare name means elsewhere.
#[test]
fn a_bare_name_means_the_exported_struct() {
    let main = "import lib_a;
import lib_b;
fn gety(p: Point) -> i64 {
    return p.y;
}
fn score() -> i64 {
    let p = gety(lib_a.mka());
    let q = lib_a.geta(Point { x: 1, y: 5 });
    return p + q * 10 + lib_b.area(4) * 10;
}";
    let a = "pub struct Point { x: i64, y: i64 }
pub fn mka() -> Point {
    return Point { x: 1, y: 5 };
}
pub fn geta(p: Point) -> i64 {
    return p.y;
}
";
    let b = "export { area }
struct Point { y: i64, x: i64 }
fn area(w: i64) -> i64 {
    let p = Point { y: w, x: 3 };
    return p.y * p.x;
}
";
    let modules: Modules = &[("lib_a", a), ("lib_b", b)];
    assert_both("owner_exported", main, modules, 175);
}

/// The one struct of a name is still found when its module does not export it.
#[test]
fn a_struct_that_only_one_import_declares_is_found() {
    let main = "import kept;
fn gety(p: P) -> i64 {
    return p.y;
}
fn score() -> i64 {
    return gety(kept.make());
}";
    let kept = "export { make }
struct P { x: i64, y: i64 }
fn make() -> P {
    return P { x: 1, y: 5 };
}
";
    let far = "struct P { y: i64, x: i64 }
pub fn unused() -> i64 {
    let p = P { y: 2, x: 3 };
    return p.x;
}
";
    let modules: Modules = &[("kept", kept), ("far", far)];
    assert_both("owner_unexported", main, modules, 5);
}

const CALLS: &str = "import a;
import b;
fn score() -> i64 {
    return a.fa(1) + b.fb(2);
}";

/// `helper` of two modules, each with an attribute that exports nothing.
#[test]
fn private_functions_with_an_annotation_do_not_collide() {
    let a = "#[deterministic]
fn helper(x: i64) -> i64 {
    return x + 1;
}
pub fn fa(x: i64) -> i64 {
    return helper(x);
}
";
    let b = "#[deterministic]
fn helper(x: i64) -> i64 {
    return x * 10;
}
pub fn fb(x: i64) -> i64 {
    return helper(x);
}
";
    assert_both("owner_annotated_fn", CALLS, &[("a", a), ("b", b)], 22);
}

/// The instances of a private generic function of two modules are private too.
#[test]
fn private_generic_functions_do_not_collide() {
    let a = "fn id<T>(x: T) -> T {
    return x;
}
pub fn fa(x: i64) -> i64 {
    return id(x) + 1;
}
";
    let b = "fn id<T>(x: T) -> T {
    return x;
}
pub fn fb(x: i64) -> i64 {
    return id(x) * 10;
}
";
    assert_both("owner_generic_fn", CALLS, &[("a", a), ("b", b)], 22);
}

/// The records of a far module `ka`, beside a `P` of the reader or of `kb` with the fields in
/// another order. `READ` reads `x` of the first record `w[0]`. The programs in `BUILT` give the
/// right value, and each other one is refused with E6009. Release 0.10.8 refused the same ones,
/// and read another field in three of the six.
#[test]
fn a_record_of_another_module_keeps_its_layout() {
    if !can_build() {
        return;
    }
    const FAR: &str = "import ka;\n";
    const KA: &str = "pub struct P { y: i64, x: i64 }\n\
        pub struct R { n: i64, v: LIST<P> }\npub type Ps = LIST<P>;\n\
        pub enum E { V(LIST<P>), S { w: LIST<P>, k: i64 }, L(LIST<LIST<P>>), T(R), A(Ps), O(Option<LIST<P>>), One(P), N }\n\
        pub fn ls() -> LIST<P> { return [P { y: 20, x: 10 }]; }\n\
        pub fn r() -> R { return R { n: 1, v: ls() }; }\npub fn o() -> Option<LIST<P>> { return Some(ls()); }\n\
        pub fn m() -> map<i64, P> { let mut z: map<i64, P> = map_new(); z.insert(1, P { y: 20, x: 10 }); return z; }\n\
        pub fn e(k: i64) -> E { if k == 0 { return E::V(ls()); } if k == 1 { return E::S { w: ls(), k: 1 }; } \
        if k == 2 { return E::L([ls()]); } if k == 3 { return E::T(r()); } if k == 4 { return E::A(ls()); } \
        if k == 5 { return E::O(o()); } if k == 6 { return E::One(P { y: 20, x: 10 }); } return E::N; }\n";
    const OWN: &str = "struct P { x: i64, y: i64 }\n";
    const KB: &str =
        "pub struct P { x: i64, y: i64 }\npub fn sum(p: P) -> i64 { return p.x + p.y; }\n";
    #[rustfmt::skip]
    const WAYS: &[(&str, &str)] = &[
        ("payload", "match ka.e(0) { ka.E::V(w) => { READ } _ => {} }"),
        ("named_payload", "match ka.e(1) { ka.E::S { w, k } => { READ } _ => {} }"),
        ("list_in_a_list", "match ka.e(2) { ka.E::L(q) => { let w = q[0]; READ } _ => {} }"),
        ("field_of_a_payload", "match ka.e(3) { ka.E::T(q) => { let w = q.v; READ } _ => {} }"),
        ("alias", "match ka.e(4) { ka.E::A(w) => { READ } _ => {} }"),
        ("option_in_a_payload", "match ka.e(5) { ka.E::O(q) => { match q { Some(w) => { READ } None => {} } } _ => {} }"),
        ("option", "match ka.o() { Some(w) => { READ } None => {} }"),
        ("field", "let b = ka.r(); let w = b.v; READ"),
        ("result", "let w = ka.ls(); READ"),
    ];
    #[rustfmt::skip]
    const READS: &[(&str, &str)] = &[
        ("read", "if w[0].x == 10 { return 1; }"),
        ("store", "w[0].x = 99; if w[0].y == 20 && w[0].x == 99 { return 1; }"),
        ("name", "let q = w[0]; if q.x == 10 { return 1; }"),
        ("each", "for q in w { if q.x == 10 { return 1; } }"),
    ];
    #[rustfmt::skip]
    let direct = [
        ("nested_index", "match ka.e(2) { ka.E::L(w) => { if w[0][0].x == 10 { return 1; } } _ => {} }"),
        ("nested_field", "match ka.e(3) { ka.E::T(w) => { if w.v[0].x == 10 { return 1; } } _ => {} }"),
        ("one_record", "match ka.e(6) { ka.E::One(w) => { if w.x == 10 { return 1; } } _ => {} }"),
        ("map_value", "let z = ka.m(); let q = z.get(1); if q.x == 10 { return 1; }"),
    ];
    #[rustfmt::skip]
    const BUILT: &[&str] = &[
        "payload_name", "named_payload_each", "alias_name", "field_each", "result_name", "result_each",
    ];
    let mut rows: Vec<(String, String)> = Vec::new();
    for (way, open) in WAYS {
        for (read, text) in READS {
            rows.push((format!("{way}_{read}"), open.replace("READ", text)));
        }
    }
    rows.extend(direct.map(|(stem, text)| (stem.to_string(), text.to_string())));
    for (i, (stem, body)) in rows.iter().enumerate() {
        // Each program runs with one name of the list and one owner of the other `P`: the
        // names and the owners take turns.
        let list = ["array", "Vec"][(i / 4 + i) % 2];
        let score = format!("fn score() -> i64 {{ {body} return 2; }}\n");
        let ka = KA.replace("LIST", list);
        let own = format!("{FAR}{OWN}{score}");
        let import = ["import ka;\nimport kb;\n", "import kb;\nimport ka;\n"][(i / 4 + i / 2) % 2];
        let two = format!("{import}{score}");
        let built = BUILT.contains(&stem.as_str());
        for (of, main, modules) in [
            ("own", own, &[("ka", ka.as_str())][..]),
            ("two", two, &[("ka", ka.as_str()), ("kb", KB)][..]),
        ] {
            match build_outcome(&format!("{of}_{stem}"), &main, modules) {
                Outcome::Score(1) => assert!(built, "{of}_{stem}: 0.10.8 refused it"),
                Outcome::Refused(log) => {
                    assert!(!built, "{of}_{stem}: must build\n{log}");
                    assert!(log.contains("E6009"), "{of}_{stem}: {log}");
                }
                Outcome::Score(value) => panic!("{of}_{stem}: a wrong field, score {value}"),
                Outcome::Crash(log) => panic!("{of}_{stem}: {log}"),
            }
        }
    }
}

/// The module `ka` writes the name `P` and sees no such record, and the program has several. The value
/// comes from a third module, so a read is never one of the `P` of the reader: it is refused, and the
/// text names the module and the way to write it.
#[test]
fn a_record_that_the_module_of_the_type_does_not_see_is_not_read() {
    if !can_build() {
        return;
    }
    const OWN: &str = "struct P { x: i64, y: i64 }\n";
    const KC: &str = "pub struct P { y: i64, x: i64 }\n\
        pub fn p() -> P { return P { y: 20, x: 10 }; }\n\
        pub fn ls() -> array<P> { return [P { y: 20, x: 10 }]; }\n\
        pub fn gx(p: P) -> i64 { return p.x; }\n";
    const KB: &str = "pub struct P { x: i64, y: i64 }\npub fn b() -> i64 { return 0; }\n";
    const KZ: &str = "import ka;\nimport kc;\n\
        pub fn e() -> ka.E { return ka.E::V(kc.ls()); }\n\
        pub fn r() -> ka.R { return ka.R { n: 10, v: kc.p() }; }\n";
    const TYPES: &str = "pub enum E { V(array<P>), N }\npub struct R { n: i64, v: P }\n";
    #[rustfmt::skip]
    const READS: [(&str, &str); 7] = [
        ("payload", "match kz.e() { ka.E::V(w) => { if w[0].x == 10 { return 1; } } ka.E::N => {} } return 2;"),
        ("each", "match kz.e() { ka.E::V(w) => { for q in w { if q.x == 10 { return 1; } } } ka.E::N => {} } return 2;"),
        ("store", "match kz.e() { ka.E::V(w) => { w[0].x = 9; } ka.E::N => {} } return 2;"),
        ("field", "let r = kz.r(); if r.v.x == 10 { return 1; } return 2;"),
        ("parts", "let ka.R { n, v } = kz.r(); if v.x == 10 { return 1; } return 2;"),
        ("typed", "let r = kz.r(); let q: P = r.v; if q.x == 10 { return 1; } return 2;"),
        ("handed", "let r = kz.r(); if gx(r.v) == 10 { return 1; } return 2;"),
    ];
    // What `ka` imports, and whether it then sees one `P`. An import of an import gives no name.
    let kd = "import kc;\npub fn d() -> i64 { return kc.gx(kc.p()); }\n";
    for (imports, sees) in [
        ("", false),
        ("import kd;\n", false),
        ("import kc;\n", true),
        ("use kc.P;\n", true),
    ] {
        let ka = format!("{imports}{TYPES}");
        let modules: Modules = &[("ka", &ka), ("kb", KB), ("kc", KC), ("kd", kd), ("kz", KZ)];
        for (name, read) in READS {
            // A place with a type of the reader takes no `kc.P`, whatever `ka` imports. For the own
            // record of the reader that is a warning, as in 0.10.8.
            for (of, head) in [("own", OWN), ("kb", "import kb;\n")] {
                let own = matches!(name, "typed" | "handed");
                let gx = "fn gx(p: P) -> i64 { return p.x; }\n";
                let main =
                    format!("import ka;\nimport kz;\n{head}{gx}fn score() -> i64 {{ {read} }}\n");
                let stem = format!("unseen_{of}_{name}_{}", imports.len());
                if own && sees && of == "own" {
                    warned(&stem, &main, modules, 2);
                    continue;
                }
                match build_outcome(&stem, &main, modules) {
                    // An element of the list in the payload: as in 0.10.8, no build reads it.
                    Outcome::Refused(log) if sees && matches!(name, "payload" | "store") => {
                        assert!(log.contains("E6009"), "{stem}: {log}");
                    }
                    Outcome::Score(1) if sees && !own => {}
                    Outcome::Refused(log) if own && sees => assert!(log.contains("E2001"), "{log}"),
                    Outcome::Refused(log) if !sees => {
                        let way = ["E2001", "`P (not seen in ka)`", "`import kb;` and `kb.P`"];
                        assert!(way.iter().all(|part| log.contains(part)), "{stem}: {log}");
                    }
                    Outcome::Refused(log) => panic!("{stem}: must build\n{log}"),
                    Outcome::Score(value) => panic!("{stem}: a wrong field, score {value}"),
                    Outcome::Crash(log) => panic!("{stem}: {log}"),
                }
            }
        }
    }
}

/// What does not ask for the layout stays: a value that is only held, a type parameter of the name,
/// and a name that has one layout in the program.
#[test]
fn a_name_that_its_module_does_not_see_may_be_written() {
    const KC: &str =
        "pub struct P { y: i64, x: i64 }\npub fn p() -> P { return P { y: 20, x: 10 }; }\n";
    const KA: &str = "pub struct R { n: i64, v: P }\nfn id<P>(x: P) -> P { return x; }\n\
        pub fn same(n: i64) -> i64 { return id(n); }\n";
    let score = |read: &str| {
        format!("fn score() -> i64 {{ let r = ka.R {{ n: 7, v: kc.p() }}; return {read}; }}\n")
    };
    let head = "import ka;\nimport kc;\n";
    let other = format!(
        "{head}struct P {{ x: i64, y: i64 }}\n{}",
        score("ka.same(r.n)")
    );
    let same = format!("{head}struct P {{ y: i64, x: i64 }}\n{}", score("r.v.x"));
    let one = format!("{head}{}", score("r.v.x"));
    let modules: Modules = &[("ka", KA), ("kc", KC)];
    assert_build("unseen_held", &other, modules, 7);
    assert_build("unseen_same", &same, modules, 10);
    assert_build("unseen_one", &one, modules, 10);
}
