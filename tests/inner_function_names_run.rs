// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names inside a function inside a function, and of the types declared there.
//!
//! * A name written with a module, and a constant or a unit variant of the file, is no name of
//!   the function around. A function that nothing names is not judged for such a name.
//! * A name that stands nowhere is unknown there as in any other function.
//! * A `struct` inside a function that its function does not name takes no other type away.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test inner_function_names_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{legs, mindc_bin, project_parity, scratch_dir};

const T: &str = "inner_function_names_run";

const SHAPES: &str = "pub const side: i64 = 4;\npub fn area(x: i64) -> i64 { return x * x; }\n";

/// `mindc check` accepts the text, and the executable ends with `want`.
fn gives(stem: &str, src: &str, want: i32) {
    let (code, said) = legs::check(T, stem, src);
    assert_eq!(code, 0, "{stem}: {said}");
    if let Some(got) = legs::mlir_exit(T, stem, src) {
        assert_eq!(got, want, "{stem}");
    }
}

/// `mindc check` refuses the text and says `part`.
fn refused(stem: &str, src: &str, part: &str) {
    let (code, said) = legs::check(T, stem, src);
    assert_eq!(code, 1, "{stem}: want a refusal:\n{said}");
    assert!(said.contains(part), "{stem}: no {part:?} in:\n{said}");
}

/// `mindc check` accepts the text, and the build refuses it with `part` and writes no image.
fn not_built(stem: &str, src: &str, part: &str) {
    let (code, said) = legs::check(T, stem, src);
    assert_eq!(code, 0, "{stem}: {said}");
    let path = scratch_dir(T).join(format!("{stem}_build.mind"));
    std::fs::write(&path, src).expect("write the source");
    let exe = path.with_extension("out");
    let out = std::process::Command::new(mindc_bin())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", exe.display()))
        .arg(&path)
        .output()
        .expect("spawn mindc build");
    let built = out.status.success() || exe.exists();
    assert!(!built, "{stem}: it builds now, so ask for its value");
    let said = [out.stdout, out.stderr].concat();
    let said = String::from_utf8_lossy(&said);
    assert!(said.contains(part), "{stem}: no {part:?} in:\n{said}");
}

/// The same as `gives` for a `score()` of a project with the module `shapes`.
fn with_module(stem: &str, main: &str, want: i64) {
    let modules = [("shapes", SHAPES)];
    let (code, said) = project_parity::check(stem, main, &modules);
    assert_eq!(code, 0, "{stem}: {said}");
    project_parity::assert_build(stem, main, &modules, want);
}

#[test]
fn an_unused_function_reads_what_it_likes_of_the_function_around() {
    let src = "const K: i64 = 5;\npub fn main() -> i64 { let K: i64 = 7; \
               fn helper(a: i64) -> i64 { return K + a; } return K; }\n";
    gives("unused_const", src, 7);
    let src = "pub fn main() -> i64 { let k: i64 = 7; fn helper() -> i64 { return k; } \
               return k; }\n";
    // deferred: the right value is 7, but the build lowers the function that nobody calls too, and
    // finds no `k` in it. It refuses by name, as 0.10.6 did, so no wrong value comes out.
    not_built("unused_local", src, "lower.refused_construct");
    // The control: the function is called, and no name of the file is meant.
    let src = "pub fn main() -> i64 { let k: i64 = 7; fn helper() -> i64 { return k; } \
               return helper(); }\n";
    refused("used_local", src, "of the function around");
}

#[test]
fn a_constant_of_the_file_is_not_the_local_that_hides_it_outside() {
    let src = "const K: i64 = 5;\npub fn main() -> i64 { let K: i64 = 7; \
               fn helper(a: i64) -> i64 { return K + a; } return helper(1) * 10 + K; }\n";
    gives("file_const_beside_local", src, 67);
    let src = "enum Color { red, blue }\npub fn main() -> i64 { let red: i64 = 9; \
               fn inn(c: Color) -> i64 { if c == red { return 1; } return 2; } \
               return inn(Color.red); }\n";
    gives("file_variant_beside_local", src, 1);
}

#[test]
fn a_name_with_a_module_is_the_one_of_the_module() {
    for (stem, main, want) in [
        (
            "const_beside_local",
            "import shapes;\nfn score() -> i64 { let side: i64 = 3; \
             fn inn(x: i64) -> i64 { return shapes.side + x; } return inn(side); }",
            7,
        ),
        (
            "const_beside_function",
            "import shapes;\nfn score() -> i64 { fn side() -> i64 { return 3; } \
             return shapes.side + side(); }",
            7,
        ),
    ] {
        with_module(stem, main, want);
    }
}

/// deferred: the right value is 25, but an own `area` of the file, one inside of a function and
/// the one of the module are one name for the linker. Refused by name, as in 0.10.6.
#[test]
fn three_functions_of_one_name_are_refused_by_the_build() {
    let main = "import shapes;\nfn area(x: i64) -> i64 { return 100 * x; }\n\
                fn score() -> i64 { fn area(x: i64) -> i64 { return x; } \
                return shapes.area(3) + area(16) + area(0); }";
    let modules = [("shapes", SHAPES)];
    let part = "lower::imported_local_fn_collision";
    project_parity::assert_refused("call_beside_inner", main, &modules, &[part]);
}

#[test]
fn a_name_that_stands_nowhere_is_unknown_there_too() {
    for (stem, src, part) in [
        (
            "no_name",
            "pub fn main() -> i64 { fn h() -> i64 { return zz; } return h(); }\n",
            "unknown identifier `zz`",
        ),
        (
            "file_let",
            "let g: i64 = 4\npub fn main() -> i64 { fn h() -> i64 { return g; } return h(); }\n",
            "unknown identifier `g`",
        ),
    ] {
        refused(stem, src, part);
    }
    // The controls: each name that such a function has.
    let src = "const C: i64 = 1;\nfn twice(x: i64) -> i64 { return 2 * x; }\n\
               pub fn main() -> i64 {\n    fn one() -> i64 { return 1; }\n    \
               fn h(p: i64) -> i64 {\n        let q: i64 = p + C;\n        \
               return twice(q) + one();\n    }\n    return h(2);\n}\n";
    gives("own_names", src, 7);
}

#[test]
fn an_inner_struct_that_nothing_names_takes_no_type_away() {
    let src = "struct P { x: i64 }\nfn b() -> i64 { struct P { y: i64, z: i64 } return 0; }\n\
               pub fn main() -> i64 { let p = P { x: 40 }; return p.x + b(); }\n";
    gives("beside_file_struct", src, 40);
    let src = "fn a() -> i64 { struct Row { x: i64 } return 1; }\n\
               fn b() -> i64 { struct Row { y: i64 } return 2; }\n\
               pub fn main() -> i64 { return a() * 10 + b(); }\n";
    gives("two_unused", src, 12);
    let src = "enum Kind { A, B }\nfn f() -> i64 { struct Kind { y: i64 } return 0; }\n\
               pub fn main() -> i64 { let k: i64 = match Kind::B { Kind::A => 1, Kind::B => 5 }; \
               return k + f(); }\n";
    gives("beside_file_enum", src, 5);
    // The controls: the function names the inner one, by a value or by a type alone.
    for (stem, body) in [
        ("built", "let q = P { y: 1, z: 2 }; return 0;"),
        ("annotated", "fn g(q: P) -> i64 { return 0; } return 0;"),
    ] {
        let src = format!(
            "struct P {{ x: i64 }}\nfn b() -> i64 {{ struct P {{ y: i64, z: i64 }} {body} }}\n\
             pub fn main() -> i64 {{ return b(); }}\n"
        );
        refused(stem, &src, "`struct P` is declared inside a function");
    }
}
