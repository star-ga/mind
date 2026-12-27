// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which function a name gets when the program and std both define it.
//!
//! * A call inside std gets the std function, for each visibility, attribute and module of the
//!   function of the program.
//! * A call of the program gets its own function, then the public function of a module that it
//!   imports, then std.
//! * A source that is in the folder and that nothing imports gives no name to std callers.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test std_name_binding`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::process::Command;

use common::project_parity::{assert_both, assert_build};

/// The first byte of HMAC-SHA256('', ''): 182. std.hkdf calls `sha256`.
const HMAC: &str = "fn hmac() -> i64 {
    let a: i64 = __mind_alloc(8);
    let out: i64 = __mind_alloc(32);
    hmac_sha256(a, 0, a, 0, out);
    return __mind_load_i8(out);
}
";

/// The first byte of SHA-256(''): 227.
fn direct(call: &str) -> String {
    format!(
        "fn direct() -> i64 {{
    let a: i64 = __mind_alloc(8);
    let out: i64 = __mind_alloc(32);
    {call}(a, 0, out);
    return __mind_load_i8(out);
}}
"
    )
}

/// A function with the name and the type of `std.sha256.sha256`; its first byte is 77.
fn own_sha256(head: &str) -> String {
    format!(
        "{head} sha256(in_addr: i64, in_len: i64, out_addr: i64) -> i64 {{
    __mind_store_i8(out_addr, 77);
    return 0;
}}
pub fn helper_zero() -> i64 {{ return 0; }}
"
    )
}

#[test]
fn a_std_call_gets_the_std_function_beside_a_public_one_of_the_entry() {
    let main = format!(
        "import std.hkdf;\n{}{HMAC}fn score() -> i64 {{ return hmac(); }}",
        own_sha256("pub fn")
    );
    assert_both("entry_pub", &main, &[], 182);
}

#[test]
fn a_std_call_gets_the_std_function_beside_one_of_an_imported_module() {
    let main = format!(
        "import std.hkdf;\nimport helper;\n{HMAC}fn score() -> i64 {{ return hmac() + helper_zero(); }}"
    );
    for (name, head) in [
        ("module_pub", "pub fn"),
        ("module_attribute", "#[inline]\nfn"),
        ("module_private", "fn"),
    ] {
        assert_both(name, &main, &[("helper", &own_sha256(head))], 182);
    }
}

/// The helper is not public, so the call of the entry means the std module that it imports.
#[test]
fn a_program_call_gets_the_std_module_that_it_imports() {
    let main = |result: &str| {
        format!(
            "import std.hkdf;\nimport std.sha256;\nimport helper;\n{HMAC}{}fn score() -> i64 {{ return {result} + helper_zero(); }}",
            direct("sha256")
        )
    };
    let helper = own_sha256("fn");
    assert_both("direct", &main("direct()"), &[("helper", &helper)], 227);
    assert_both("inner", &main("hmac()"), &[("helper", &helper)], 182);
}

#[test]
fn a_module_name_selects_the_function() {
    let main = |call: &str| {
        format!(
            "import std.sha256;\nimport helper;\n{}fn score() -> i64 {{ return direct() + helper_zero(); }}",
            direct(call)
        )
    };
    let helper = own_sha256("pub fn");
    let modules: [(&str, &str); 1] = [("helper", &helper)];
    assert_build("by_std", &main("std.sha256.sha256"), &modules, 227);
    assert_build("by_helper", &main("helper.sha256"), &modules, 77);
    // Two imported modules have the name: the one of the program goes first.
    assert_both("by_none", &main("sha256"), &modules, 77);
}

const LEN: &str = "fn score() -> i64 {
    let s: String = \"abc\";
    return string_len(s) + 4;
}";
const MAP: &str = "fn score() -> i64 {
    let m: Map = map_new();
    let n: Map = map_insert(m, 1, 2);
    return map_len(n) + 4;
}";

#[test]
fn a_source_that_nothing_imports_does_not_supply_a_runtime_name() {
    let side = "fn string_len(s: String) -> i64 { return 50; }";
    assert_both("len_beside", LEN, &[("side", side)], 7);
    let side = "pub fn string_len(s: String) -> i64 { return 50; }";
    assert_both("len_beside_pub", LEN, &[("side", side)], 7);
    let side = "fn map_len(m: Map) -> i64 { return 50; }";
    assert_both("map_beside", MAP, &[("side", side)], 5);
}

#[test]
fn a_private_function_of_an_imported_module_does_not_supply_a_runtime_name() {
    let side = "fn string_len(s: String) -> i64 { return 50; }\npub fn z() -> i64 { return 0; }";
    let main = format!("use side;\n{LEN}");
    assert_both("len_private", &main, &[("side", side)], 7);
    let side = "fn map_len(m: Map) -> i64 { return 50; }\npub fn z() -> i64 { return 0; }";
    let main = format!("use side;\n{MAP}");
    assert_both("map_private", &main, &[("side", side)], 5);
}

/// A public function of a module that the file imports is the one it calls.
#[test]
fn an_imported_public_function_goes_before_a_runtime_name() {
    let side = "pub fn string_len(s: String) -> i64 { return 50; }";
    let main = format!("use side;\n{LEN}");
    assert_build("len_public", &main, &[("side", side)], 54);
}

/// `std.posix` has symbols of its own.
#[test]
fn a_posix_name_keeps_its_function() {
    let zero = "\npub fn zero() -> i64 { return 0; }";
    let side = format!("fn umask(mask: i64) -> i64 {{ return 50; }}{zero}");
    let main = "import std.posix;\nimport side;\nfn score() -> i64 {
    let first: i64 = umask(18);
    return umask(first) + zero();
}";
    assert_build("posix", main, &[("side", &side)], 18);
}

/// `split` pushes its parts with the runtime's own `vec_push`.
#[test]
fn the_runtime_calls_its_own_functions() {
    let main = "fn vec_push(a: i64, b: i64) -> i64 { return a; }
fn score() -> i64 {
    let s: String = \"a+bb+c\";
    let mut total: i64 = 0;
    for p in s.split(\"+\") {
        total = total + string_len(p);
    }
    return total + vec_push(30, 2);
}";
    assert_build("runtime_inner", main, &[], 34);
}

/// A program that calls a function of a file beside it with no import keeps that function, though
/// a std module that another file imports has the name.
#[test]
fn a_std_module_of_another_file_does_not_take_the_name() {
    let main = "import lib_a;\nfn score() -> i64 { return depth() + run(1); }";
    let modules = [
        (
            "lib_a",
            "import std.async;\npub fn depth() -> i64 { return 0; }",
        ),
        ("lib_b", "pub fn run(a: i64) -> i64 { return a + 11; }"),
    ];
    assert_build("other_file", main, &modules, 12);
}

/// The same rules hold in a shared library, whose own functions keep their exported names.
#[test]
fn a_shared_library_keeps_its_names_and_std_keeps_its_functions() {
    let dir = common::scratch_dir("std_name_binding_shared");
    let source = format!(
        "import std.hkdf;\n{}{HMAC}
pub fn vec_push(a: i64, b: i64) -> i64 {{ return a; }}
pub fn inner() -> i64 {{ return hmac(); }}
pub fn parts() -> i64 {{
    let s: String = \"a+bb+c\";
    let mut total: i64 = 0;
    for p in s.split(\"+\") {{ total = total + string_len(p); }}
    return total;
}}
",
        own_sha256("pub fn")
    );
    std::fs::write(dir.join("lib.mind"), source).expect("write source");
    let so = dir.join("lib.so");
    let out = Command::new(common::require_mindc())
        .arg(dir.join("lib.mind"))
        .arg("--emit-shared")
        .arg(&so)
        .output()
        .expect("run mindc --emit-shared");
    if !common::gate::compiled("std_name_binding_shared", &out) {
        return;
    }
    let script = "import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
for name, want in (('inner', 182), ('parts', 4)):
    fn = getattr(lib, name)
    fn.restype = ctypes.c_int64
    got = fn()
    assert got == want, (name, got)
lib.vec_push.restype = ctypes.c_int64
assert lib.vec_push(ctypes.c_int64(9), ctypes.c_int64(1)) == 9
buf = ctypes.create_string_buffer(32)
lib.sha256(buf, ctypes.c_int64(0), buf)
assert buf.raw[0] == 77, buf.raw[0]
";
    let ran = Command::new("python3")
        .args(["-I", "-c", script])
        .arg(&so)
        .output()
        .expect("run python3");
    assert!(ran.status.success(), "{ran:?}");
}
