// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `point.x` where `point` is a local and also the import `point`: a module that declares no `x`
//! leaves the path to the local. A module that declares one, public or not, keeps `E2730`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_refused, check, eval_passes};
use common::{gate, require_mindc, scratch_dir};

use std::process::Command;

const ORIGIN: &str = "pub fn origin() -> i64 { return 40; }\n";
const HEAD: &str = "import point;\nstruct P { x: i64, y: i64 }\n";

/// The check, `mindc test` and the MLIR executable read the local.
fn gives(stem: &str, body: &str, expected: i64) {
    let (stem, main) = (format!("local_wins_{stem}"), format!("{HEAD}{body}"));
    let stem = stem.as_str();
    let modules = [("point", ORIGIN)];
    let (status, said) = check(stem, &main, &modules);
    assert_eq!(status, 0, "{stem}: check:\n{said}");
    assert_both(stem, &main, &modules, expected);
}

/// Each route refuses the binding.
fn refused(stem: &str, module: &str, body: &str) {
    refused_as(stem, module, body, "E2730");
}

/// The check and the build name `E2730`; `mindc test` names `tested`.
fn refused_as(stem: &str, module: &str, body: &str, tested: &str) {
    let (stem, main) = (format!("local_wins_{stem}"), format!("{HEAD}{body}"));
    let stem = stem.as_str();
    let modules = [("point", module)];
    let (status, said) = check(stem, &main, &modules);
    assert!(status != 0 && said.contains("E2730"), "{stem}: {said}");
    let (ok, said) = eval_passes(stem, &main, &modules, 0);
    assert!(!ok && said.contains(tested), "{stem}: mindc test: {said}");
    assert_refused(stem, &main, &modules, &["E2730"]);
}

#[test]
fn a_field_of_a_parameter_is_read() {
    gives(
        "param_read",
        "fn shift(point: P, x: i64) -> i64 {\n    return point.x * 10 + x;\n}\nfn score() -> i64 {\n    let q: P = P { x: 7, y: 9 };\n    return shift(q, 3) + point.origin();\n}\n",
        113,
    );
}

#[test]
fn a_field_of_a_local_is_written() {
    gives(
        "write",
        "fn score() -> i64 {\n    let mut point = P { x: 7, y: 9 };\n    point.x = 4;\n    return point.x * 10 + point.y;\n}\n",
        49,
    );
    gives(
        "compound",
        "fn score() -> i64 {\n    let mut point = P { x: 7, y: 9 };\n    point.x += 2;\n    return point.x * 10 + point.y;\n}\n",
        99,
    );
}

#[test]
fn a_method_and_a_nested_field_of_a_local_are_reached() {
    gives(
        "method",
        "fn p_twice(p: P) -> i64 { return p.x * 2; }\nfn score() -> i64 {\n    let point = P { x: 7, y: 9 };\n    return point.twice();\n}\n",
        14,
    );
    gives(
        "nested",
        "struct In { x: i64 }\nstruct Out { a: In }\nfn score() -> i64 {\n    let mut point = Out { a: In { x: 5 } };\n    let before: i64 = point.a.x;\n    point.a.x = 8;\n    return before * 10 + point.a.x;\n}\n",
        58,
    );
}

#[test]
fn a_loop_variable_and_a_pattern_name_are_locals() {
    gives(
        "bound",
        "fn score() -> i64 {\n    let mut r: i64 = 0;\n    for point in [P { x: 1, y: 0 }, P { x: 2, y: 0 }] {\n        r = r * 10 + point.x;\n    }\n    return r;\n}\n",
        12,
    );
    // The build does not lower a field read of a payload binding and refuses it by name.
    let main = format!(
        "{HEAD}enum O {{ S(P), N }}\nfn score() -> i64 {{\n    let o = O.S(P {{ x: 3, y: 0 }});\n    return match o {{ O.S(point) => point.x, O.N => 0, }};\n}}\n"
    );
    let (stem, modules) = ("local_wins_pattern", [("point", ORIGIN)]);
    let (status, said) = check(stem, &main, &modules);
    assert_eq!(status, 0, "{stem}: check:\n{said}");
    let (ok, said) = eval_passes(stem, &main, &modules, 3);
    assert!(ok, "{stem}: mindc test:\n{said}");
    let (ok, said) = eval_passes(stem, &main, &modules, 4);
    assert!(!ok, "{stem}: a wrong score must fail:\n{said}");
    assert_refused(stem, &main, &modules, &["E6009"]);
}

/// The function of the module is still called, beside a field of the local in the same scope.
#[test]
fn the_function_of_the_module_stays_beside_the_local() {
    gives(
        "mixed",
        "fn score() -> i64 {\n    let point = P { x: 7, y: 9 };\n    return point.x + point.origin();\n}\n",
        47,
    );
}

#[test]
fn a_module_that_declares_the_member_keeps_the_refusal() {
    let body = "fn score() -> i64 {\n    let point = P { x: 7, y: 9 };\n    return point.x;\n}\n";
    // Where the module's `x` can not be read, `mindc test` names the path and not the binding.
    let modules = [
        ("public_const", "pub const x: i64 = 1;\n", "E2730"),
        ("private_const", "const x: i64 = 1;\n", "E2730"),
        ("private_fn", "fn x() -> i64 { return 1; }\n", "E2730"),
        (
            "left_out",
            "export { origin }\nconst x: i64 = 1;\n",
            "E2002",
        ),
        ("type_name", "struct x { a: i64 }\n", "E2730"),
        ("variant", "enum K { x, z }\n", "E2002"),
    ];
    for (stem, member, tested) in modules {
        refused_as(stem, &format!("{member}{ORIGIN}"), body, tested);
    }
}

/// Two forms stay refused: a store that is the body of a match arm, and `sum()`, which names a
/// tensor reduction on a local.
#[test]
fn a_form_that_is_not_read_from_the_local_stays_refused() {
    refused(
        "arm_store",
        ORIGIN,
        "fn score() -> i64 {\n    let mut point = P { x: 7, y: 9 };\n    let c: i64 = 1;\n    match c { 1 => point.x = 4, _ => point.x = 5, }\n    return point.x;\n}\n",
    );
    refused(
        "sum_method",
        ORIGIN,
        "fn p_sum(p: P) -> i64 { return p.x + p.y; }\nfn score() -> i64 {\n    let point = P { x: 7, y: 9 };\n    return point.sum();\n}\n",
    );
}

const SHAPES: &str = "pub const K: i64 = 3;\npub fn f() -> i64 { return 4; }\n";
const GEO: &str = "import geo.shapes;\nstruct S { K: i64, z: i64 }\nstruct Geo { shapes: S }\n";

/// `import geo.shapes` holds the word `shapes` and not `geo`: a local `geo` is read.
#[test]
fn a_local_named_as_the_first_part_of_an_import_is_read() {
    let rows = [
        (
            "own",
            9,
            "fn score() -> i64 {\n    let geo = Geo { shapes: S { K: 9, z: 1 } };\n    return geo.shapes.K;\n}\n",
        ),
        (
            "param",
            9,
            "fn rd(geo: Geo) -> i64 { return geo.shapes.K; }\nfn score() -> i64 {\n    return rd(Geo { shapes: S { K: 9, z: 1 } });\n}\n",
        ),
        (
            "store",
            12,
            "fn score() -> i64 {\n    let mut geo = Geo { shapes: S { K: 9, z: 1 } };\n    geo.shapes.K = 12;\n    return geo.shapes.K;\n}\n",
        ),
        (
            "no_member",
            9,
            "fn score() -> i64 {\n    let geo = Geo { shapes: S { K: 1, z: 9 } };\n    return geo.shapes.z;\n}\n",
        ),
    ];
    let modules = [("geo/shapes", SHAPES)];
    for (stem, expected, body) in rows {
        let (stem, main) = (format!("local_wins_geo_{stem}"), format!("{GEO}{body}"));
        let (status, said) = check(&stem, &main, &modules);
        assert_eq!(status, 0, "{stem}: check:\n{said}");
        assert_both(&stem, &main, &modules, expected);
    }
}

/// A local `shapes` takes the word that the import holds: it stays refused.
#[test]
fn a_local_named_as_the_last_part_of_an_import_is_refused() {
    let body = "fn score() -> i64 {\n    let shapes = S { K: 9, z: 1 };\n    return shapes.K;\n}\n";
    let (stem, main) = ("local_wins_geo_last", format!("{GEO}{body}"));
    let modules = [("geo/shapes", SHAPES)];
    let (status, said) = check(stem, &main, &modules);
    assert!(status != 0 && said.contains("E2730"), "{stem}: {said}");
    assert_refused(stem, &main, &modules, &["E2730"]);
}

/// The program that gave 303 in silence: it prints 703 and 0.
#[test]
fn a_parameter_beside_a_module_prints_its_own_field() {
    let dir = scratch_dir("local_wins_run").join("shift");
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let put = |name: &str, text: &str| std::fs::write(dir.join(name), text).expect("write");
    put(
        "Mind.toml",
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\nbackend = \"mlir\"\n",
    );
    put("point.mind", "pub fn origin() -> i64 { 0 }\n");
    put(
        "main.mind",
        &format!(
            "{HEAD}fn shift(point: P, x: i64) -> i64 {{\n    point.x * 100 + x\n}}\npub fn main() -> i64 {{\n    let q: P = P {{ x: 7, y: 9 }};\n    print(shift(q, 3));\n    print(point.origin());\n    0\n}}\n"
        ),
    );
    let out = Command::new(require_mindc())
        .arg("run")
        .current_dir(&dir)
        .output()
        .expect("spawn mindc run");
    let said =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    if gate::is_capability_gap(&said) {
        return gate::skipped("local_wins_run", "no MLIR tools");
    }
    let lines: Vec<&str> = said.lines().filter(|l| *l == "703" || *l == "0").collect();
    assert!(out.status.success() && lines == ["703", "0"], "{said}");
}
