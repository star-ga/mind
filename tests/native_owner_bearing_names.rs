// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Owner-bearing names (type alias, enum, struct) across an import, on the
//! native backend (seat ruling row 183, sections 2 and 3).
//!
//! Both compilers keep ONE bare-name table per image (`LocalTypeAliases` in
//! Rust lowering, `alias_find` in the frozen compiler: the last definition
//! wins). So the bridge admits an owner-bearing name only when it has ONE
//! declaration in the whole image (entry, imports, std seed modules, transparent
//! module blocks) and refuses every duplicate, equal or not, in either order,
//! before any lowering: `scope.owner_bearing_name_collision`. An imported struct
//! stays `scope.owner_sensitive_imported_body`. Every refusal: exit status not
//! 0, no artifact, the named key. Moved here from
//! `native_module_bridge_controls.rs` and split as the ruling (section 3) says.

#![cfg(all(unix, feature = "std-surface", feature = "cross-module-imports"))]

mod native_bridge_support;

use native_bridge_support::{Project, assert_native_result};

const COLLISION: &str = "scope.owner_bearing_name_collision";
const IMPORTED: &str = "scope.owner_sensitive_imported_body";

/// Build `files` natively and assert the refusal `key`; its stderr line.
fn refused(name: &str, files: &[(&str, &str)], key: &str) -> String {
    let p = Project::new(name);
    for (rel, text) in files {
        p.write(rel, text);
    }
    let (code, err, artifact) = p.build_native("src/main.mind");
    assert_ne!(code, 0, "{name}: must refuse: {err}");
    assert!(
        artifact.is_none(),
        "{name}: a refusal must write no artifact"
    );
    let line = err.lines().find(|l| l.contains(key));
    line.unwrap_or_else(|| panic!("{name}: want {key}: {err}"))
        .to_string()
}

/// The same two modules with their texts swapped refuse with one equal line.
fn refused_both_orders(name: &str, one: &str, two: &str, main: &str) -> String {
    let a = refused(
        name,
        &[
            ("src/a.mind", one),
            ("src/z.mind", two),
            ("src/main.mind", main),
        ],
        COLLISION,
    );
    let z = refused(
        name,
        &[
            ("src/a.mind", two),
            ("src/z.mind", one),
            ("src/main.mind", main),
        ],
        COLLISION,
    );
    assert_eq!(a, z, "{name}: the two orders must give one refusal line");
    a
}

const MAIN_AZ: &str = "import a;\nimport z;\n\nfn main() -> i64 {\n    return 7;\n}\n";

/// The measured silent wrong answer: one `LocalTypeAliases` over the merged
/// AST let a later sibling's `Word = u8` mask `f()` from 300 to 44 in a valid
/// artifact. The `main` returns a BOOLEAN because a masked 300 is 44.
///
/// MUTATION (M1, M11): remove the uniqueness proof, or run it after lowering,
/// and the lane refuses `Word = i16` as `lane.type.int_width` instead.
#[test]
fn an_imported_type_alias_is_refused_before_merged_lowering() {
    let main = "import a;\nimport z;\n\nfn main() -> i64 {\n    if f() == 300 {\n        \
                return 1;\n    }\n    return 0;\n}\n";
    let a = "export { f }\n\ntype Word = i16;\n\npub fn f() -> Word {\n    return 300;\n}\n";
    let z = "export { g }\n\ntype Word = u8;\n\npub fn g() -> i64 {\n    return 1;\n}\n";
    let line = refused(
        "aliasown",
        &[
            ("src/a.mind", a),
            ("src/z.mind", z),
            ("src/main.mind", main),
        ],
        COLLISION,
    );
    assert!(line.contains("`Word` (crate.a, crate.z)"), "{line}");
}

/// The SAME program with the module names swapped: path order is no semantic
/// authority, so both orderings give one equal refusal line.
#[test]
fn the_imported_alias_refusal_does_not_depend_on_module_path_order() {
    let main = "import z;\nimport a;\n\nfn main() -> i64 {\n    if f() == 300 {\n        \
                return 1;\n    }\n    return 0;\n}\n";
    let i16_word = "export { f }\n\ntype Word = i16;\n\npub fn f() -> Word {\n    return 300;\n}\n";
    let u8_word = "export { g }\n\ntype Word = u8;\n\npub fn g() -> i64 {\n    return 1;\n}\n";
    refused_both_orders("aliasrev", i16_word, u8_word, main);
}

/// POSITIVE: an imported enum binds to its own (one) declaration. The `::`
/// spelling of a variant binds the one image-wide enum. Native exit 9, the
/// MLIR value (`native_imported_alias_enum_run.rs` holds the MLIR leg).
#[test]
fn an_imported_enum_binds_to_its_own_declaration() {
    let p = Project::new("ownerlower");
    p.write(
        "src/palette.mind",
        "export { pick, green }\n\nenum Color {\n    Red,\n    Green,\n}\n\n\
         pub fn pick(c: Color) -> i64 {\n    match c {\n        \
         Color::Red => { return 7; }\n        Color::Green => { return 9; }\n    }\n}\n\n\
         pub fn green() -> i64 {\n    return pick(Color::Green);\n}\n",
    );
    p.write(
        "src/main.mind",
        "import palette;\n\nfn main() -> i64 {\n    return green();\n}\n",
    );
    let (code, err, artifact) = p.build_native("src/main.mind");
    assert_eq!(
        code, 0,
        "an imported enum with no collision must build: {err}"
    );
    assert_native_result(&p, &artifact.expect("artifact"), 9, "Color::Green");
}

/// Two enums of one name, variants in opposite order: refused in both orders.
///
/// MUTATION (M6): pick the first or the last declaration and one order binds
/// `Red` to 0, the other to 1.
#[test]
fn two_enums_of_one_name_refuse_in_either_order() {
    let red_first =
        "pub enum Color {\n    Red,\n    Green,\n}\n\npub fn r() -> i64 {\n    return 1;\n}\n";
    let green_first =
        "pub enum Color {\n    Green,\n    Red,\n}\n\npub fn q() -> i64 {\n    return 2;\n}\n";
    let line = refused_both_orders("enumswap", red_first, green_first, MAIN_AZ);
    assert!(line.contains("`Color` (crate.a, crate.z)"), "{line}");
    let same = refused_both_orders(
        "enumsame",
        red_first,
        &red_first.replace("r()", "q()"),
        MAIN_AZ,
    );
    assert!(same.contains("`Color`"), "equal enums refuse in v1: {same}");
}

/// A duplicate hidden in a transparent module block is found; the second
/// declaration of its source collides (lane-admitted targets: i64 against f64).
///
/// MUTATION (M3): do not enter the block. (M5): stop at the first declaration
/// of a source (`Unit` in z.mind). (M1): remove the proof.
#[test]
fn a_duplicate_in_a_transparent_module_block_is_refused() {
    let nested = "export { f }\n\nmodule inner {\n    type Word = i64;\n}\n\n\
                  pub fn f() -> i64 {\n    return 1;\n}\n";
    let flat = "export { g }\n\ntype Unit = i64;\ntype Word = f64;\n\n\
                pub fn g(x: Word) -> Word {\n    return x;\n}\n";
    let line = refused_both_orders("aliasnest", nested, flat, MAIN_AZ);
    assert!(line.contains("`Word` (crate.a, crate.z)"), "{line}");
}

/// The original nested fixture has NO collision: it must not give any
/// `scope.owner_*` key. Its one measured outcome is the lane refusal of the
/// top-level module block.
#[test]
fn an_unused_private_alias_in_an_imported_module_block_is_no_owner_refusal() {
    let a = "export { f }\n\nmodule inner {\n    type Word = u8;\n}\n\n\
             pub fn f() -> i64 {\n    return 1;\n}\n";
    let main = "import a;\n\nfn main() -> i64 {\n    return f();\n}\n";
    let line = refused(
        "aliasnest_ok",
        &[("src/a.mind", a), ("src/main.mind", main)],
        "lane.source.top_level",
    );
    assert!(!line.contains("scope.owner_"), "{line}");
}

/// Equal targets, an alias against an enum, the entry against an import, and a
/// user name against a std seed name all collide.
///
/// MUTATION (M4): key by (kind, name). (M2): leave the entry out. (M7): leave
/// the std seed modules out.
#[test]
fn every_other_duplicate_of_one_name_refuses() {
    let word = "pub fn g() -> i64 {\n    return 1;\n}\n\ntype Word = i64;\n";
    let line = refused_both_orders("equal", word, &word.replace("g()", "h()"), MAIN_AZ);
    assert!(line.contains("`Word` (crate.a, crate.z)"), "{line}");
    let colour = "pub enum Word {\n    A,\n}\n\npub fn h() -> i64 {\n    return 2;\n}\n";
    refused_both_orders("aliasenum", word, colour, MAIN_AZ);
    let entry = "import z;\n\ntype Word = i64;\n\nfn main() -> i64 {\n    return g();\n}\n";
    let line = refused(
        "entry",
        &[("src/z.mind", word), ("src/main.mind", entry)],
        COLLISION,
    );
    assert!(line.contains("`Word` (crate, crate.z)"), "{line}");
    let std = "type Value = i64;\n\nfn main() -> i64 {\n    let v: Value = 3;\n    return v;\n}\n";
    let line = refused("stdname", &[("src/main.mind", std)], COLLISION);
    assert!(line.contains("`Value` (crate, std.json)"), "{line}");
}

/// An imported struct keeps its refusal under the marked compiler.
///
/// MUTATION (M12): re-admit an imported struct.
#[test]
fn an_imported_struct_is_still_refused() {
    let s = "export { area }\n\nstruct Rect {\n    w: i64,\n    h: i64,\n}\n\n\
             pub fn area() -> i64 {\n    return 6;\n}\n";
    let main = "import shapes;\n\nfn main() -> i64 {\n    return area();\n}\n";
    let line = refused(
        "structown",
        &[("src/shapes.mind", s), ("src/main.mind", main)],
        IMPORTED,
    );
    assert!(line.contains("crate.shapes (struct)"), "{line}");
}
