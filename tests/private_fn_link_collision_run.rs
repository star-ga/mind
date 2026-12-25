// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two modules may each define a non-`pub` fn of the same name.
//!
//! A multi-module executable compiles each source to its own object, and every
//! fn was a global symbol, so `a.mind` and `b.mind` each defining
//! `fn helper` failed to link with "multiple definition of `helper`". The
//! build now gives such colliding module-private fns internal linkage
//! (`src/project/private_linkage.rs`) when no other module refers to them.
//!
//! The control keeps the other half of the contract: a non-`pub` fn that
//! another module calls stays a global symbol, because `check` accepts that
//! call today and internal linkage would leave it undefined.
//!
//! A function of the program with the name of a std function stays a second function
//! (`src/project/link_names.rs`): it used to answer the calls that mean the one of std.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::Path;
use std::process::{Command, Output};

const A: &str = "fn helper(x: i64) -> i64 {\n    return x + 1;\n}\n\npub fn fa(x: i64) -> i64 {\n    return helper(x);\n}\n";
const B: &str = "fn helper(x: i64) -> i64 {\n    return x * 10;\n}\n\npub fn fb(x: i64) -> i64 {\n    return helper(x);\n}\n";

/// Write a project whose sources are `files`, build it, and run the binary.
/// `None` when the build was routed through the capability-skip gate.
fn build_and_run(dir: &Path, files: &[(&str, &str)]) -> Option<i32> {
    let out = build(dir, files, &[]);
    if !common::gate::compiled("private_fn_link_collision_run", &out) {
        return None;
    }
    let run = Command::new(dir.join("target").join("debug").join("prv"))
        .output()
        .expect("run the built executable");
    // `None` is a signal: no value of a program here.
    Some(run.status.code().unwrap_or(-1))
}

/// Write the project of `files` to `dir` and build it with `extra` arguments.
fn build(dir: &Path, files: &[(&str, &str)], extra: &[&str]) -> Output {
    let sources: Vec<String> = files.iter().map(|(n, _)| format!("\"{n}\"")).collect();
    std::fs::write(
        dir.join("Mind.toml"),
        format!(
            "[package]\nname = \"prv\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\noutput = \"prv\"\ntarget = \"cpu\"\n\n[targets.cpu]\nbackend = \"cpu\"\nsources = [{}]\n",
            sources.join(", ")
        ),
    )
    .expect("write Mind.toml");
    for (name, text) in files {
        std::fs::write(dir.join(name), text).expect("write source");
    }
    Command::new(common::mindc_bin())
        .args(["build", "--backend", "mlir"])
        .args(extra)
        .current_dir(dir)
        .output()
        .expect("run mindc build")
}

#[test]
fn same_private_fn_name_in_two_modules_links_and_each_module_calls_its_own() {
    let dir = common::scratch_dir("private_fn_link_collision");
    let main = "import a;\nimport b;\n\nfn main() -> i64 {\n    return a.fa(1) + b.fb(2);\n}\n";
    let Some(code) = build_and_run(&dir, &[("main.mind", main), ("a.mind", A), ("b.mind", B)])
    else {
        return;
    };
    // a.helper(1) = 2, b.helper(2) = 20.
    assert_eq!(code, 22, "each module must call its own `helper`");
}

#[test]
fn test_fns_of_the_same_name_in_two_modules_link() {
    // `#[test]` fns are run by `mindc test`, never by symbol, so a name two
    // modules share must not fail the executable's link.
    let dir = common::scratch_dir("private_fn_link_test_fns");
    let main = "import a;\nimport b;\n\nfn main() -> i64 {\n    return a.fa(1) + b.fb(2);\n}\n";
    let a = format!("{A}\n#[test]\nfn t_one() {{\n    assert fa(1) == 2;\n}}\n");
    let b = format!("{B}\n#[test]\nfn t_one() {{\n    assert fb(2) == 20;\n}}\n");
    let Some(code) = build_and_run(&dir, &[("main.mind", main), ("a.mind", &a), ("b.mind", &b)])
    else {
        return;
    };
    assert_eq!(code, 22);
}

#[test]
fn a_private_fn_called_from_another_module_still_links() {
    let dir = common::scratch_dir("private_fn_link_cross_call");
    let main = "import a;\n\nfn main() -> i64 {\n    return a.helper(4);\n}\n";
    let Some(code) = build_and_run(&dir, &[("main.mind", main), ("a.mind", A)]) else {
        return;
    };
    assert_eq!(code, 5);
}

const OWN: &str = "fn vec_len(v: i64) -> i64 {\n    return 77;\n}\n";

/// `(name, files, value)`: `files` are `util.mind`, when it is not empty, and `main.mind`.
const STD_NAMES: [(&str, &str, &str, i32); 13] = [
    (
        "private function of another module",
        "fn vec_len(v: i64) -> i64 { return 77; }\npub fn u() -> i64 { return vec_len(0); }\n",
        "import std.vec;\nimport util;\nfn main() -> i64 { return vec_len(vec_new()) + util.u() - 70; }\n",
        7,
    ),
    (
        "both written with the module",
        "pub fn vec_len(v: i64) -> i64 { return 77; }\n",
        "import std.vec;\nimport util;\nfn main() -> i64 { return util.vec_len(0) - 70 + std.vec.vec_len(vec_new()); }\n",
        7,
    ),
    (
        "a private function written with its module",
        "fn vec_len(v: i64) -> i64 { return 77; }\n",
        "import std.vec;\nimport util;\nfn main() -> i64 { return util.vec_len(0) - 70; }\n",
        7,
    ),
    (
        "the function of main and std in another module",
        "import std.vec;\npub fn u() -> i64 { let v = vec_push(vec_new(), 5); return vec_len(v); }\n",
        "import util;\nfn vec_len(v: i64) -> i64 { return 77; }\nfn main() -> i64 { return vec_len(0) - 70 + util.u(); }\n",
        8,
    ),
    (
        "a call that the compiler makes",
        "",
        "fn vec_len(v: i64) -> i64 { return 77; }\nfn main() -> i64 { let v: array<i64> = [5]; return vec_len(0) - 70 + v.len(); }\n",
        8,
    ),
    (
        "another signature",
        "",
        "fn vec_len(x: f64) -> f64 { return x * 3.0; }\nfn main() -> i64 { let v: array<i64> = [5]; let f = vec_len(2.5); if f > 6.0 { return 6 + v.len(); } return 1; }\n",
        7,
    ),
    (
        // Here the bare name also has the signature of std, which must not become the own one.
        "another signature beside the import of the std module",
        "",
        "import std.vec;\nfn vec_len(x: f64) -> f64 { return x * 3.0; }\nfn main() -> i64 { let v: array<i64> = [5]; let f = vec_len(2.5); if f > 6.0 { return 6 + v.len(); } return 1; }\n",
        7,
    ),
    (
        // `return [..]` follows the declared type: the own one, not the one of std.
        "a fixed array result beside the import of the std module",
        "",
        "import std.vec;\nfn vec_len(x: i64) -> [i64; 2] { return [x, 2]; }\nfn main() -> i64 { let a = vec_len(5); return a[0] + a[1]; }\n",
        7,
    ),
    (
        // The first byte of the HMAC of RFC 4231, test case 2, is 0x5b.
        "a call inside of std",
        "",
        "import std.hkdf;\npub fn sha256(a: i64, n: i64, o: i64) -> i64 { return 0; }\nfn main() -> i64 { let k = \"Jefe\"; let m = \"what do ya want for nothing?\"; let o = __mind_alloc(32); hkdf.hmac_sha256(string_addr(k), 4, string_addr(m), 28, o); return __mind_load_i8(o) & 255; }\n",
        91,
    ),
    (
        "a method of an own type and one of std",
        "",
        "struct Vec { v: i64 }\ntrait L { fn len(self) -> i64 }\nimpl L for Vec { fn len(self) -> i64 { return self.v + 5; } }\nfn main() -> i64 { let w = Vec { v: 1 }; let a: array<i64> = [5]; return w.len() + a.len(); }\n",
        7,
    ),
    (
        // `.split` of the runtime support calls its own `vec_new` and `vec_push`.
        "the pushes of a split of the runtime support",
        "",
        "import std.string;\nimport std.vec;\nfn vec_push(v: i64, x: i64) -> i64 { return 4; }\nfn main() -> i64 { let s: String = \"a,b,c\"; let p = s.split(\",\"); return vec_push(0, 0) + p.len(); }\n",
        7,
    ),
    (
        // `string.from_utf8_bytes` of the runtime support asks its own `vec_len` for the length.
        "a call inside of the runtime support",
        "",
        "fn vec_len(v: i64) -> i64 { return 77; }\nfn main() -> i64 {\n    let mut buf: bytes = []\n    buf.push(72)\n    buf.push(73)\n    let s = string.from_utf8_bytes(buf)\n    return string_len(s) + vec_len(0) - 70\n}\n",
        9,
    ),
    (
        "control: another name",
        "fn my_len(v: i64) -> i64 { return 77; }\npub fn u() -> i64 { return my_len(0); }\n",
        "import std.vec;\nimport util;\nfn main() -> i64 { return vec_len(vec_new()) + util.u() - 70; }\n",
        7,
    ),
];

#[test]
fn a_function_with_a_name_of_std_does_not_replace_the_one_of_std() {
    let mut wrong = Vec::new();
    for (i, (what, util, main, want)) in STD_NAMES.into_iter().enumerate() {
        let dir = common::scratch_dir(&format!("std_name_{i}"));
        let mut files = vec![("main.mind", main)];
        if !util.is_empty() {
            files.push(("util.mind", util));
        }
        let Some(code) = build_and_run(&dir, &files) else {
            return;
        };
        if code != want {
            wrong.push(format!("{what}: {code}, right {want}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_bare_call_that_two_modules_answer_means_the_program_function_as_before() {
    let dir = common::scratch_dir("std_name_two_readings");
    // 77 - 70 from the bare call, 1 from `v.len()`, which means std.
    let main = "import std.vec;\nimport util;\nfn main() -> i64 {\n    let v: array<i64> = [5];\n    return vec_len(vec_new()) - 70 + v.len();\n}\n";
    let util = format!("pub {OWN}");
    let Some(code) = build_and_run(&dir, &[("main.mind", main), ("util.mind", &util)]) else {
        return;
    };
    assert_eq!(code, 8);
}

/// `src/shapes.mind`: a function with a name of std, in a module that the build compiles.
const SHAPES: &str = "pub fn vec_len(x: i64) -> i64 {\n    return x * 30;\n}\n";

/// `(name, main.mind, the imports of mid.mind)`: `main` returns 7 when the call means the function
/// that is written. Nothing imports `shapes` but the last row.
const BESIDE_SHAPES: [(&str, &str, &str); 6] = [
    (
        "through a module that imports std.vec",
        "import mid;\nfn main() -> i64 { if mid.vec_len(vec_new()) == 0 { return 7; } return 1; }\n",
        "import std.vec;\n",
    ),
    (
        "through that module, one element",
        "import mid;\nfn main() -> i64 { if mid.vec_len(vec_push(vec_new(), 5)) == 1 { return 7; } return 1; }\n",
        "import std.vec;\n",
    ),
    (
        "a bare call with the import of std.vec",
        "import std.vec;\nfn main() -> i64 { if vec_len(vec_push(vec_new(), 5)) == 1 { return 7; } return 1; }\n",
        "",
    ),
    (
        "a bare call with a second importer of std.vec",
        "import mid;\nimport std.vec;\nfn main() -> i64 { if vec_len(vec_push(vec_new(), 5)) == 1 { return 7; } return 1; }\n",
        "import std.vec;\n",
    ),
    (
        "the call written with std.vec",
        "import std.vec;\nfn main() -> i64 { if std.vec.vec_len(vec_push(vec_new(), 5)) == 1 { return 7; } return 1; }\n",
        "",
    ),
    (
        "control: the module is imported and written",
        "import mid;\nimport shapes;\nfn main() -> i64 { if shapes.vec_len(2) == 60 { return 7; } return 1; }\n",
        "import std.vec;\n",
    ),
];

#[test]
fn a_module_that_nothing_imports_does_not_answer_a_call_that_means_std() {
    let mut wrong = Vec::new();
    for (i, (what, main, imports)) in BESIDE_SHAPES.into_iter().enumerate() {
        let dir = common::scratch_dir(&format!("std_name_beside_{i}"));
        let mid = format!("{imports}pub fn z() -> i64 {{\n    return 1;\n}}\n");
        let files = [
            ("main.mind", main),
            ("mid.mind", &mid),
            ("shapes.mind", SHAPES),
        ];
        let Some(code) = build_and_run(&dir, &files) else {
            return;
        };
        if code != 7 {
            wrong.push(format!("{what}: {code}, right 7"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The value of `k()` of the library `so`.
fn call_k(so: &Path) -> i64 {
    let lib = unsafe { libloading::Library::new(so) }.expect("open the library");
    let k: libloading::Symbol<unsafe extern "C" fn() -> i64> =
        unsafe { lib.get(b"k") }.expect("k is exported");
    // The function of the program keeps its exported name.
    let own: libloading::Symbol<unsafe extern "C" fn(i64) -> i64> =
        unsafe { lib.get(b"vec_len") }.expect("vec_len is exported");
    assert_eq!(unsafe { own(0) }, 77, "vec_len of the library");
    unsafe { k() }
}

#[test]
fn a_library_exports_the_own_function_and_std_keeps_its_own() {
    // 77 - 70 + 1: the own function and the one that `v.len()` means.
    let main = format!(
        "pub {OWN}\npub fn k() -> i64 {{\n    let v: array<i64> = [5];\n    return vec_len(0) - 70 + v.len();\n}}\n"
    );
    let files = [("main.mind", main.as_str())];
    let dir = common::scratch_dir("std_name_cdylib");
    let so = dir.join("x.so");
    let path = so.to_str().expect("utf-8 path");
    let out = build(&dir, &files, &["--emit", "cdylib", "--out", path]);
    if !common::gate::compiled("private_fn_link_collision_run", &out) {
        return;
    }
    assert_eq!(call_k(&so), 8, "mindc build --emit cdylib");
    // The flat route, in the project and alone.
    for alone in [false, true] {
        let dir = common::scratch_dir(&format!("std_name_flat_{alone}"));
        let so = dir.join("y.so");
        let file = dir.join("main.mind");
        std::fs::write(&file, &main).expect("write source");
        if !alone {
            let manifest = "[package]\nname = \"prv\"\nversion = \"0.1.0\"\n";
            std::fs::write(dir.join("Mind.toml"), manifest).expect("write Mind.toml");
        }
        let out = Command::new(common::mindc_bin())
            .arg(&file)
            .arg("--emit-shared")
            .arg(&so)
            .output()
            .expect("run mindc");
        let text = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "alone {alone}: {text}");
        assert_eq!(call_k(&so), 8, "mindc FILE --emit-shared, alone {alone}");
    }
}
