// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Struct-variant enum RUNTIME gate — declaration, construction, named match.
//!
//! A struct variant `enum E { V { f: T, g: U } }` lowers to the SAME boxed heap
//! record as a tuple variant `V(T, U)` — `[tag @ +0, f @ +8, g @ +16]` — with
//! the field NAMES recorded so a construction `E.V { g: y, f: x }` and a match
//! `E.V { f, g }` resolve each name to its declared positional slot (independent
//! of the order written). A `{ field, .. }` rest pattern binds the listed fields
//! and ignores the rest. This compiles a program to a `.so`, dlopen-calls it, and
//! asserts the values — including deliberately REORDERED construction/match
//! fields, so a name->slot mapping bug cannot pass.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports"
//!                   --test enum_struct_variant_run`

#![cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]

mod common;
use common::{legs, mindc_bin};

use std::process::Command;

const SRC: &str = r#"
enum Shape {
    Circle { r: i64 },
    Rect { w: i64, h: i64 }
}

// Construct + match by name, fields in declared order.
pub fn area_rect() -> i64 {
    let s = Shape.Rect { w: 6, h: 7 }
    match s {
        Shape.Circle { r } => 0,
        Shape.Rect { w, h } => w * h,
    }
}

pub fn circle_radius() -> i64 {
    let s = Shape.Circle { r: 42 }
    match s {
        Shape.Circle { r } => r,
        Shape.Rect { w, h } => 0,
    }
}

// Construction fields written in REVERSE order — `w` must still land in slot 0.
pub fn ctor_reorder() -> i64 {
    let s = Shape.Rect { h: 7, w: 6 }
    match s {
        Shape.Circle { r } => 0,
        Shape.Rect { w, h } => w * 100 + h,
    }
}

// MATCH fields written in REVERSE order — `w`/`h` must bind by NAME, not text
// position.
pub fn match_reorder() -> i64 {
    let s = Shape.Rect { w: 6, h: 7 }
    match s {
        Shape.Circle { r } => 0,
        Shape.Rect { h, w } => w * 100 + h,
    }
}

enum Tagged {
    A { v: i64, tag: i64 },
    B { x: i64 }
}

// `{ field, .. }` rest pattern — bind `v`, ignore `tag`.
pub fn rest_pattern() -> i64 {
    let t = Tagged.A { v: 9, tag: 5 }
    match t {
        Tagged.A { v, .. } => v,
        Tagged.B { .. } => 0,
    }
}

enum Wide {
    Narrow { x: i64 },
    Big { x: i64, y: i64, z: i64 }
}

// Construct a WIDER sibling variant inside a control-flow body — the boxed
// record must be sized for the enum's max arity (1+3 slots), and the construction
// inside the `if` must still be recognised as a variant (carry the tag). A bug
// where the control-flow sub-IR dropped the enum metadata made this match fail.
pub fn ctor_in_branch(flag: i64) -> i64 {
    let mut w = Wide.Narrow { x: 1 }
    if flag > 0 {
        w = Wide.Big { x: 10, y: 20, z: 30 }
    }
    match w {
        Wide.Narrow { x } => x,
        Wide.Big { x, y, z } => x + y + z,
    }
}
"#;

// mindc_bin() provided by tests/common (CARGO_BIN_EXE_mindc — staleness-free)

#[test]
fn enum_struct_variant_runs() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "enum_struct_variant_run",
            "enum-struct-variant-run: mindc not found; skipping",
        );
        return;
    }
    let dir = crate::common::scratch_dir("enum_struct_variant_run");
    let src = dir.join("mind_enum_struct_variant_run.mind");
    let so = dir.join("mind_enum_struct_variant_run.so");
    std::fs::write(&src, SRC).expect("write src");

    let out = Command::new(&mindc)
        .args([src.to_str().unwrap(), "--emit-shared", so.to_str().unwrap()])
        .output()
        .expect("run mindc");
    if !crate::common::gate::compiled("enum_struct_variant_run", &out) {
        return;
    }

    let py = format!(
        "import ctypes\n\
         lib = ctypes.CDLL(r'{}')\n\
         for _n in ('area_rect','circle_radius','ctor_reorder','match_reorder','rest_pattern'): getattr(lib,_n).restype = ctypes.c_int64\n\
         lib.ctor_in_branch.restype = ctypes.c_int64; lib.ctor_in_branch.argtypes = [ctypes.c_int64]\n\
         r = lib.area_rect(); assert r == 42, 'area_rect=' + str(r)\n\
         r = lib.circle_radius(); assert r == 42, 'circle_radius=' + str(r)\n\
         r = lib.ctor_reorder(); assert r == 607, 'ctor_reorder=' + str(r)\n\
         r = lib.match_reorder(); assert r == 607, 'match_reorder=' + str(r)\n\
         r = lib.rest_pattern(); assert r == 9, 'rest_pattern=' + str(r)\n\
         r = lib.ctor_in_branch(1); assert r == 60, 'ctor_in_branch(1)=' + str(r)\n\
         r = lib.ctor_in_branch(0); assert r == 1, 'ctor_in_branch(0)=' + str(r)\n\
         print('ok')\n",
        so.to_string_lossy()
    );
    let out = Command::new("python3")
        .args(["-c", &py])
        .output()
        .expect("python3");
    assert!(
        out.status.success(),
        "enum-struct-variant-run value check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

const BRACES: &str = "enum C { Red, Green, Blue }\n\
    fn rank(c: C) -> i64 {\n    match c { C::Red => 1, C::Green => 2, C::Blue => 3 }\n}\n\
    struct P { c: C }\n";

/// `C::Blue { }` of a variant without a value is the variant. It was a record with no field, so
/// the value was not the variant and nothing said so.
#[test]
fn empty_braces_on_a_variant_without_a_value_are_the_variant() {
    let t = "enum_empty_braces";
    for (case, value, body) in [
        ("bound", 3, "let c: C = C::Blue { }; return rank(c);"),
        ("dotted", 3, "let c: C = C.Blue { }; return rank(c);"),
        ("argument", 3, "return rank(C::Blue { });"),
        (
            "field",
            3,
            "let p = P { c: C::Blue { } }; return rank(p.c);",
        ),
        (
            "equal",
            5,
            "let c: C = C::Blue; let same = c == C::Blue { }; if same { return 5; } return 6;",
        ),
        (
            "arm",
            3,
            "let c: C = match 1 { 1 => C::Blue { }, _ => C::Red }; return rank(c);",
        ),
    ] {
        let source = format!(
            "{BRACES}fn f() -> i64 {{\n    {body}\n}}\nfn main() -> i64 {{\n    return f();\n}}\n\
             #[test]\nfn t() {{\n    assert f() == {value}, \"v\";\n}}\n"
        );
        if let Some(status) = legs::mlir_exit(t, &format!("{case}_mlir"), &source) {
            assert_eq!(status, value, "{case}");
        }
        let (status, text) = legs::eval_test(t, &format!("{case}_test"), &source);
        assert_eq!(status, 0, "{case}: {text}");
    }
    // The MLIR build refuses an array of variants, also without braces: the evaluator only.
    let element = format!(
        "{BRACES}#[test]\nfn t() {{\n    let a = [C::Red, C::Blue {{ }}];\n    \
         assert rank(a[1]) == 3, \"v\";\n}}\n"
    );
    let (status, text) = legs::eval_test(t, "element_test", &element);
    assert_eq!(status, 0, "{text}");
    let none = "let o: Option<i64> = @; return match o { Some(v) => v, None => 9, };";
    for (case, value, decls, body) in [
        ("built_in", 9, "", none.replace('@', "None { }")),
        (
            "built_in_path",
            9,
            "",
            none.replace('@', "Option::None { }"),
        ),
        (
            "alias",
            3,
            "type X = C;\n",
            "return rank(X::Blue { });".to_string(),
        ),
        (
            "block",
            3,
            "module m {\n    enum D { A, B }\n}\n",
            "let d = m::D::B { }; return match d { D::A => 1, D::B => 3, };".to_string(),
        ),
    ] {
        let source = format!(
            "{BRACES}{decls}fn f() -> i64 {{\n    {body}\n}}\nfn main() -> i64 {{\n    return f();\n}}\n"
        );
        if let Some(status) = legs::mlir_exit(t, case, &source) {
            assert_eq!(status, value, "{case}");
        }
    }
    let native = format!("{BRACES}fn main() -> i64 {{\n    return rank(C::Blue {{ }});\n}}\n");
    let refused = legs::Native::Refused("lane.type.named".to_string());
    assert_eq!(legs::native(t, "native", &native), refused);
    // A record of a module path stays a record.
    let record = "module m {\n    struct S {}\n}\nfn main() -> i64 {\n    let s = m::S { };\n    return 4;\n}\n";
    if let Some(status) = legs::mlir_exit(t, "record_mlir", record) {
        assert_eq!(status, 4);
    }
}

/// A literal with braces that names a variant gives what the variant takes, or it is refused.
#[test]
fn braces_that_do_not_fit_the_variant_are_refused() {
    let t = "enum_wrong_braces";
    let head = "enum E { A, T(i64), N { x: i64 } }\nmodule m {\n    enum D { A }\n}\n";
    for (case, value, code, way) in [
        ("no_value", "E::T { }", "E2005", "write `E::T(value)`"),
        (
            "named_on_tuple",
            "E::T { x: 8 }",
            "E2005",
            "write `E::T(value)`",
        ),
        ("built_in", "Some { }", "E2005", "write `Some(value)`"),
        (
            "built_in_path",
            "Option::Some { }",
            "E2005",
            "write `Option::Some(value)`",
        ),
        (
            "built_in_result",
            "Result::Ok { }",
            "E2005",
            "write `Result::Ok(value)`",
        ),
        (
            "block",
            "m::D::Pink { }",
            "E2008",
            "unknown variant `Pink` of enum `m::D`",
        ),
        ("field_on_unit", "E::A { x: 1 }", "E2005", "write `E::A`"),
        (
            "no_variant",
            "E::Pink { }",
            "E2008",
            "unknown variant `Pink` of enum `E`",
        ),
        (
            "no_variant_dotted",
            "E.Pink { }",
            "E2008",
            "unknown variant `Pink` of enum `E`",
        ),
        // The field that is not there read as 0, and the unknown one was dropped.
        (
            "no_field",
            "E::N { }",
            "E2005",
            "misses the field(s) x; write `E::N { x }`",
        ),
        (
            "unknown_field",
            "E::N { z: 1 }",
            "E2005",
            "has no field `z`; write `E::N { x }`",
        ),
    ] {
        let source =
            format!("{head}fn main() -> i64 {{\n    let e = {value};\n    return 0;\n}}\n");
        let (status, text) = legs::check(t, case, &source);
        assert_ne!(status, 0, "{case}: {text}");
        assert!(text.contains(code), "{case}: no {code} in {text}");
        assert!(text.contains(way), "{case}: no {way} in {text}");
        let native = legs::native(t, case, &source);
        assert!(
            !matches!(native, legs::Native::Ran(_)),
            "{case}: {native:?}"
        );
    }
    // The control: the same enum, written as it is meant.
    let right = format!(
        "{head}fn main() -> i64 {{\n    let e = E::N {{ x: 7 }};\n    match e {{ E::N {{ x }} => x, E::T(v) => v, E::A => 1 }}\n}}\n"
    );
    let (status, text) = legs::check(t, "right", &right);
    assert_eq!(status, 0, "{text}");
}

/// The same with an enum of another module: its variant, and a name that is none.
#[cfg(feature = "cross-module-imports")]
#[test]
fn braces_on_an_imported_enum() {
    let t = "enum_imported_braces";
    let build = |case: &str, body: &str| {
        let dir = crate::common::scratch_dir(t).join(case);
        std::fs::create_dir_all(dir.join("src")).expect("make the project");
        let main = format!(
            "import lib_a;\n\nfn f(c: C) -> i64 {{\n    match c {{ C::Red => 1, C::Blue => 3 }}\n}}\n\nfn main() -> i64 {{\n    {body}\n}}\n"
        );
        for (name, text) in [
            (
                "Mind.toml",
                "[package]\nname = \"p\"\nversion = \"0.1.0\"\n",
            ),
            ("src/lib_a.mind", "pub enum C { Red, Blue }\n"),
            ("src/main.mind", &main),
        ] {
            std::fs::write(dir.join(name), text).expect("write the project");
        }
        let out = dir.join("program");
        let _ = std::fs::remove_file(&out);
        let run = Command::new(mindc_bin())
            .args(["build", "--backend", "mlir", "--no-cache"])
            .arg(format!("--out={}", out.display()))
            .current_dir(&dir)
            .output()
            .expect("start mindc");
        (run, out)
    };
    let (right, out) = build("right", "return f(C::Blue { }) * 10 + f(lib_a.C.Blue { });");
    if crate::common::gate::compiled(t, &right) {
        let run = Command::new(&out).status().expect("start the program");
        assert_eq!(run.code(), Some(33));
    }
    for (case, value) in [("path", "C::Pink { }"), ("dotted", "lib_a.C.Pink { }")] {
        let (run, _) = build(case, &format!("return f({value});"));
        assert!(!run.status.success(), "{case} was accepted");
        let text = [run.stdout, run.stderr].concat();
        let text = String::from_utf8_lossy(&text);
        assert!(text.contains("E2008"), "{case}: {text}");
    }
}
