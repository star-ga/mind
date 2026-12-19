// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the native lane still refuses around aliases, enums and `match` (seat
//! ruling row 183, section 2.4), each with exit status not 0, no artifact and
//! a named key. An alias never opens a type the lane refuses under its plain
//! spelling, a lookup that fails is a refusal, and a compiler without the
//! `nbtyen01` mark keeps every old key.

#![cfg(all(unix, feature = "std-surface", feature = "cross-module-imports"))]

mod native_bridge_support;

use native_bridge_support::Project;

/// Build one file natively (marked or not); assert the refusal `key`.
fn refuses(name: &str, src: &str, key: &str, marked: bool) {
    let p = Project::new(name);
    p.write("src/main.mind", src);
    let (code, err, artifact) = if marked {
        p.build_native("src/main.mind")
    } else {
        p.build_native_without_type_names("src/main.mind")
    };
    assert_ne!(code, 0, "{name}: must refuse: {err}");
    assert!(
        artifact.is_none(),
        "{name}: a refusal must write no artifact"
    );
    assert!(err.contains(key), "{name}: want {key}: {err}");
}

const ENUM3: &str = "enum Boundary {\n    Reflective,\n    Periodic,\n    Zero,\n}\n\n";

fn with_main(decls: &str, body: &str) -> String {
    format!("{decls}fn main() -> i64 {{\n{body}\n}}\n")
}

/// The target of an alias decides; a narrow or aggregate target keeps its own
/// key, `f64` is refused by name (the marked compiler refuses a float alias).
///
/// MUTATION (M9): read an unresolved or narrow alias target as i64.
#[test]
fn an_alias_of_a_type_the_lane_refuses_keeps_that_refusal() {
    let use_word = "    return 0;";
    for (target, key) in [
        ("i16", "lane.type.int_width"),
        ("i32", "lane.type.int_width"),
        ("u8", "lane.type.int_width"),
        ("&[i64]", "lane.type.slice"),
        ("f64", "lane.type.named"),
    ] {
        let decls =
            format!("type Word = {target};\n\nfn f(w: Word) -> i64 {{\n    return 0;\n}}\n\n");
        let src = with_main(&decls, use_word);
        refuses(&format!("alias_{}", target.len()), &src, key, true);
    }
}

/// A lookup that fails is a refusal: an alias with no resolution.
#[test]
fn an_unresolved_alias_is_refused() {
    let src = with_main(
        "type Word = Missing;\n\n",
        "    let w: Word = 3;\n    return w;",
    );
    let p = Project::new("alias_missing");
    p.write("src/main.mind", &src);
    let (code, err, artifact) = p.build_native("src/main.mind");
    assert_ne!(code, 0, "{err}");
    assert!(artifact.is_none());
    assert!(
        err.contains("lane.type.named") || err.contains("error[E"),
        "{err}"
    );
}

/// Only a payload-free enum with no explicit discriminant is admitted: the
/// compiler numbers variants from 0 and ignores `= N`.
#[test]
fn an_enum_with_a_payload_or_a_discriminant_is_refused() {
    let payload = "enum Shape {\n    Dot,\n    Square(i64),\n}\n\n";
    refuses(
        "enum_payload",
        &with_main(payload, "    return 0;"),
        "lane.source.enum",
        true,
    );
    let explicit = "enum Level {\n    Low = 5,\n    High,\n}\n\n";
    let src = with_main(explicit, "    return 0;");
    refuses("enum_discriminant", &src, "lane.source.enum", true);
}

/// `match` is admitted only on a value of an admitted enum, each arm a qualified
/// variant of that enum or `_`, with no guard and no binding.
#[test]
fn every_other_match_is_refused() {
    let int_match =
        "    let x: i64 = 2;\n    return match x {\n        1 => 10,\n        _ => 30,\n    };";
    refuses(
        "match_int",
        &with_main("", int_match),
        "lane.source.match",
        true,
    );
    let arm = |pat: &str| {
        format!(
            "    let b: Boundary = Boundary::Zero;\n    return match b {{\n        {pat} => 1,\n        _ => 2,\n    }};"
        )
    };
    for (name, pat) in [
        ("match_guard", "Boundary::Zero if 1 == 1"),
        ("match_binding", "x"),
    ] {
        refuses(
            name,
            &with_main(ENUM3, &arm(pat)),
            "lane.source.match",
            true,
        );
    }
    // An unqualified variant parses as a binding; the checker refuses it first.
    refuses(
        "match_bare_variant",
        &with_main(ENUM3, &arm("Zero")),
        "E2301",
        true,
    );
}

/// A named type that is no alias and no admitted enum keeps `lane.type.named`.
#[test]
fn a_struct_type_name_stays_refused() {
    let src = "struct P {\n    x: i64,\n}\n\nfn f(p: P) -> i64 {\n    return 1;\n}\n\n\
               fn main() -> i64 {\n    return 0;\n}\n";
    refuses("struct_name", src, "lane.type.named", true);
}

/// A compiler without the `nbtyen01` mark keeps each old refusal.
///
/// MUTATION (M8): drop the mark condition.
#[test]
fn a_compiler_without_the_mark_keeps_the_old_keys() {
    let alias = "type Word = i64;\n\nfn twice(x: Word) -> Word {\n    return x + x;\n}\n\n";
    refuses(
        "unmarked_alias",
        &with_main(alias, "    return twice(21);"),
        "lane.type.named",
        false,
    );
    let code = "fn code(b: Boundary) -> i64 {\n    return 1;\n}\n\n";
    let src = with_main(&format!("{ENUM3}{code}"), "    return code(Boundary.Zero);");
    refuses("unmarked_enum", &src, "lane.type.named", false);
    let p = Project::new("unmarked_import");
    p.write("src/units.mind", alias);
    p.write(
        "src/main.mind",
        "import units;\n\nfn main() -> i64 {\n    return twice(21);\n}\n",
    );
    let (code, err, artifact) = p.build_native_without_type_names("src/main.mind");
    assert_ne!(code, 0, "{err}");
    assert!(artifact.is_none());
    assert!(err.contains("scope.owner_sensitive_imported_body"), "{err}");
}
