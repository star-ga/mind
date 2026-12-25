// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function of the program must not stand in for a function of std or of the runtime.
//!
//! Each row of `TAKEN` is a program whose own function has the name of a std or runtime
//! function that the program, std or `print` calls. Each row of `KEPT` is a right program
//! near to it, which a repair must not refuse or change.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::process::Command;

/// Name, files (`*.mind` below `src/`, `*.c` beside the manifest), exit status, standard output.
type Row = (
    &'static str,
    &'static [(&'static str, &'static str)],
    i32,
    &'static str,
);

const F1: &str = "fn main() -> i64 {\n    print(\"abc\");\n    return 0;\n}\n";
const F2: &str = "fn print_bytes(a: i64, n: i64) -> i64 { return 0; }\n";
const F3: &str = "import util;\nfn main() -> i64 {\n    print(\"abc\");\n    return 0;\n}\n";
const F4: &str = "import std.hkdf;\nfn main() -> i64 {\n    let k: i64 = __mind_alloc(16);\n    __mind_store_i64(k, 7955819);\n    let o: i64 = __mind_alloc(32);\n    let r: i64 = hmac_sha256(k, 3, k, 3, o);\n    if __mind_load_i64(o) == 4221061295484979637 { return 42; }\n    return 13;\n}\n";
const F5: &str = "pub fn sha256(a: i64, n: i64, o: i64) -> i64 { return 1; }\n";
const F6: &str = "import std.sha256;\nfn main() -> i64 {\n    let o: i64 = __mind_alloc(32);\n    let r: i64 = sha256(o, 0, o);\n    if __mind_load_i64(o) == 1449310910991872227 { return 42; }\n    return 13;\n}\n";
const F7: &str = "fn sha256(a: i64, n: i64, o: i64) -> i64 { return 1; }\n";
const F8: &str = "fn main() -> i64 {\n    let mut v: Vec<i64> = vec_new();\n    v = vec_push(v, 5);\n    if vec_len(v) == 1 { return 42; }\n    return 13;\n}\n";
const F9: &str = "fn main() -> i64 {\n    return 42;\n}\n";
const F10: &str = "fn jv_n_int(h: i64) -> i64 { return 7; }\n";
const F11: &str = "import a;\nimport b;\nfn main() -> i64 {\n    return a.fa(1) + b.fb(2);\n}\n";
const F12: &str =
    "#include <stdint.h>\nint64_t mind_cb(int64_t);\nint64_t c_go(void) { return mind_cb(41); }\n";

#[rustfmt::skip]
const TAKEN: &[Row] = &[
    ("print_bytes_private_only_file", &[("main.mind", "fn print_bytes(a: i64, n: i64) -> i64 { return 0; }\nfn main() -> i64 {\n    print(\"abc\");\n    return 0;\n}\n")], 0, "abc"),
    ("print_bytes_pub_only_file", &[("main.mind", "pub fn print_bytes(a: i64, n: i64) -> i64 { return 0; }\nfn main() -> i64 {\n    print(\"abc\");\n    return 0;\n}\n")], 0, "abc"),
    ("print_bytes_unimported", &[("main.mind", F1), ("other.mind", F2)], 0, "abc"),
    ("print_bytes_pub_imported", &[("main.mind", F3), ("util.mind", "pub fn print_bytes(a: i64, n: i64) -> i64 { return 0; }\npub fn one() -> i64 { return 1; }\n")], 0, "abc"),
    ("print_bytes_private_imported", &[("main.mind", F3), ("util.mind", "fn print_bytes(a: i64, n: i64) -> i64 { return 0; }\npub fn one() -> i64 { return 1; }\n")], 0, "abc"),
    ("print_inside_imported_module", &[("main.mind", "import util;\nfn main() -> i64 {\n    return util.say();\n}\n"), ("other.mind", F2), ("util.mind", "pub fn say() -> i64 { print(\"abc\"); return 0; }\n")], 0, "abc"),
    ("print_bytes_in_module_block", &[("main.mind", F1), ("other.mind", "module m {\n    fn print_bytes(a: i64, n: i64) -> i64 { return 0; }\n}\n")], 0, "abc"),
    ("print_bytes_after_comment_two_lines", &[("main.mind", F1), ("other.mind", "// fn print_bytes is only a comment here\npub fn\n    print_bytes\n    (a: i64,\n     n: i64) -> i64 {\n    return 0;\n}\n")], 0, "abc"),
    ("print_bytes_test_attr", &[("main.mind", F1), ("other.mind", "#[test]\nfn print_bytes() {\n    assert 1 == 1;\n}\n")], 0, "abc"),
    ("print_bytes_other_arity", &[("main.mind", F1), ("other.mind", "fn print_bytes(a: i64) -> i64 { return a; }\n")], 0, "abc"),
    ("print_in_closure", &[("main.mind", "fn main() -> i64 {\n    let n: i64 = 1;\n    let f = |n; x: i64| -> i64 { print(\"abc\"); x - n };\n    return f(1);\n}\n"), ("other.mind", F2)], 0, "abc"),
    ("print_in_method", &[("main.mind", "struct S { v: i64 }\ntrait T {\n    fn say(self) -> i64\n}\nimpl T for S {\n    fn say(self) -> i64 { print(\"abc\"); return 0; }\n}\nfn main() -> i64 {\n    let s: S = S { v: 1 };\n    return s.say();\n}\n"), ("other.mind", F2)], 0, "abc"),
    ("hmac_sha256_pub_unimported", &[("main.mind", F4), ("other.mind", F5)], 42, ""),
    ("hmac_sha256_pub_imported", &[("main.mind", "import util;\nimport std.hkdf;\nfn main() -> i64 {\n    let k: i64 = __mind_alloc(16);\n    __mind_store_i64(k, 7955819);\n    let o: i64 = __mind_alloc(32);\n    let r: i64 = hmac_sha256(k, 3, k, 3, o);\n    if __mind_load_i64(o) == 4221061295484979637 { return 42; }\n    return 13;\n}\n"), ("util.mind", "pub fn sha256(a: i64, n: i64, o: i64) -> i64 { return 1; }\npub fn one() -> i64 { return 1; }\n")], 42, ""),
    ("direct_sha256_private_other_file", &[("main.mind", F6), ("other.mind", F7)], 42, ""),
    ("direct_sha256_pub_other_file", &[("main.mind", F6), ("other.mind", F5)], 42, ""),
    ("qualified_json_kind_bool_unimported", &[("main.mind", "import std.json;\nfn main() -> i64 {\n    if json.jv_kind_bool() == 1 { return 42; }\n    return 13;\n}\n"), ("other.mind", "pub fn jv_kind_bool() -> i64 { return 99; }\n")], 42, ""),
    ("qualified_json_kind_bool_imported", &[("main.mind", "import util;\nimport std.json;\nfn main() -> i64 {\n    if json.jv_kind_bool() == 1 { return 42; }\n    return 13;\n}\n"), ("util.mind", "pub fn jv_kind_bool() -> i64 { return 99; }\npub fn one() -> i64 { return 1; }\n")], 42, ""),
    ("vec_len_unimported", &[("main.mind", F8), ("other.mind", "fn vec_len(v: i64) -> i64 { return 99; }\n")], 42, ""),
    ("map_get_pub_imported", &[("main.mind", "import util;\nfn main() -> i64 {\n    let mut m: Map<i64, i64> = map_new();\n    m = map_insert(m, 1, 5);\n    if map_get(m, 1) == 99 { return 42; }\n    return 13;\n}\n"), ("util.mind", "pub fn map_get(m: i64, k: i64) -> i64 { return 99; }\npub fn one() -> i64 { return 1; }\n")], 42, ""),
    ("vec_len_pub_imported", &[("main.mind", "import util;\nfn main() -> i64 {\n    let mut v: Vec<i64> = vec_new();\n    v = vec_push(v, 5);\n    if vec_len(v) == 99 { return 42; }\n    return 13;\n}\n"), ("util.mind", "pub fn vec_len(v: i64) -> i64 { return 99; }\n")], 42, ""),
    ("string_len_unimported", &[("main.mind", "fn main() -> i64 {\n    let s: String = \"abc\";\n    if string_len(s) == 3 { return 42; }\n    return 13;\n}\n"), ("other.mind", "fn string_len(s: i64) -> i64 { return 99; }\n")], 42, ""),
    ("detmath_cos_private_unimported", &[("main.mind", "import std.detmath;\nfn main() -> i64 {\n    let c: f64 = cos(0.0);\n    if c == 1.0 { return 42; }\n    return 13;\n}\n"), ("other.mind", "fn cos(x: f64) -> f64 { return 0.5; }\n")], 42, ""),
    ("json_private_helper_used_by_toml", &[("main.mind", "import std.toml;\nimport util;\nfn main() -> i64 {\n    if tv_kind_tbl() == 4 { return 42; }\n    return 13;\n}\n"), ("other.mind", "fn tv_kind_tbl() -> i64 { return 2; }\n"), ("util.mind", "pub fn one() -> i64 { return 1; }\n")], 42, ""),
    ("own_vec_get_captures_index", &[("main.mind", "fn vec_get(v: i64, i: i64) -> i64 { return 99; }\nfn main() -> i64 {\n    let v: array<i64> = [5, 6];\n    if v[0] == 5 { return 42; }\n    return 13;\n}\n")], 42, ""),
    ("own_vec_get_captures_for_each", &[("main.mind", "fn vec_get(v: i64, i: i64) -> i64 { return 99; }\nfn main() -> i64 {\n    let mut v: Vec<i64> = vec_new();\n    v = vec_push(v, 5);\n    let mut t: i64 = 0;\n    for x in v { t = t + x; }\n    if t == 5 { return 42; }\n    return 13;\n}\n")], 42, ""),
    ("own_vec_get_in_imported_captures_index", &[("main.mind", "fn main() -> i64 {\n    let v: array<i64> = [5, 6];\n    if v[0] == 5 { return 42; }\n    return 13;\n}\n"), ("other.mind", "fn vec_get(v: i64, i: i64) -> i64 { return 99; }\n")], 42, ""),
    ("two_weak_names_one_unused_file", &[("main.mind", "fn main() -> i64 {\n    let s: String = \"a\";\n    if string_len(s) == 1 { return 42; }\n    return 13;\n}\n"), ("other.mind", "fn string_len(s: i64) -> i64 { return 99; }\nfn map_len(m: i64) -> i64 { return 99; }\n")], 42, ""),
    ("string_push_byte_unimported", &[("main.mind", "fn main() -> i64 {\n    let mut s: String = \"ab\";\n    s = string_push_byte(s, 99);\n    if string_len(s) == 3 { return 42; }\n    return 13;\n}\n"), ("other.mind", "fn string_push_byte(s: i64, b: i64) -> i64 { return 0; }\n")], 42, ""),
    ("vec_push_pub_unimported", &[("main.mind", F8), ("other.mind", "pub fn vec_push(v: i64, x: i64) -> i64 { return v; }\n")], 42, ""),
    ("entry_pub_sha256_taken_by_hkdf", &[("main.mind", "import std.hkdf;\npub fn sha256(a: i64, n: i64, o: i64) -> i64 { return 7; }\nfn main() -> i64 {\n    if sha256(0, 0, 0) != 7 { return 14; }\n    let k: i64 = __mind_alloc(16);\n    __mind_store_i64(k, 7955819);\n    let o: i64 = __mind_alloc(32);\n    let r: i64 = hmac_sha256(k, 3, k, 3, o);\n    if __mind_load_i64(o) == 4221061295484979637 { return 42; }\n    return 13;\n}\n")], 42, ""),
    ("direct_sha256_private_imported", &[("main.mind", "import std.sha256;\nimport util;\nfn main() -> i64 {\n    let o: i64 = __mind_alloc(32);\n    let r: i64 = sha256(o, 0, o);\n    if __mind_load_i64(o) == 1449310910991872227 { return 42; }\n    return 13;\n}\n"), ("util.mind", "fn sha256(a: i64, n: i64, o: i64) -> i64 { return 1; }\npub fn one() -> i64 { return 1; }\n")], 42, ""),
    ("c_calls_runtime_print_bytes_own_print_bytes", &[("main.mind", "extern \"C\" { fn c_say() -> i64; }\nfn main() -> i64 {\n    let r: i64 = c_say();\n    print(\"abc\");\n    return 0;\n}\n"), ("other.mind", "pub fn print_bytes(a: i64, n: i64) -> i64 { return 0; }\n"), ("c0.c", "#include <stdint.h>\nint64_t c_say(void) { return 0; }\nextern int64_t print_bytes(int64_t, int64_t);\nint64_t c_unused(void) { return print_bytes(0, 0); }\n")], 0, "abc"),
    ("c_calls_own_pub_sha256_and_hmac", &[("main.mind", "extern \"C\" { fn c_sha() -> i64; }\nimport std.hkdf;\nfn main() -> i64 {\n    if c_sha() != 7 { return 14; }\n    let k: i64 = __mind_alloc(16);\n    __mind_store_i64(k, 7955819);\n    let o: i64 = __mind_alloc(32);\n    let r: i64 = hmac_sha256(k, 3, k, 3, o);\n    if __mind_load_i64(o) == 4221061295484979637 { return 42; }\n    return 13;\n}\n"), ("other.mind", "pub fn sha256(a: i64, n: i64, o: i64) -> i64 { return 7; }\n"), ("c0.c", "#include <stdint.h>\nint64_t sha256(int64_t, int64_t, int64_t);\nint64_t c_sha(void) { return sha256(0, 0, 0); }\n")], 42, ""),
    ("printI64_own_unimported", &[("main.mind", "fn main() -> i64 {\n    print(7);\n    return 0;\n}\n"), ("other.mind", "fn printI64(x: i64) -> i64 { return 0; }\n")], 0, "7"),
    ("printNewline_own_unimported", &[("main.mind", F1), ("other.mind", "fn printNewline() -> i64 { return 0; }\n")], 0, "abc"),
    ("is_dir_fd_own_unimported", &[("main.mind", F9), ("other.mind", "fn is_dir_fd(x: i64) -> i64 { return 0; }\n")], 42, ""),
    ("printI64_own_only_file", &[("main.mind", "fn printI64(x: i64) -> i64 { return 5; }\nfn main() -> i64 {\n    print(7);\n    if printI64(1) == 5 { return 42; }\n    return 13;\n}\n")], 42, "7"),
    ("own_vec_set_captures_index_assignment", &[("main.mind", "fn vec_set(v: i64, i: i64, x: i64) -> i64 { return 0; }\nfn main() -> i64 {\n    let mut v: array<i64> = [5, 6];\n    v[0] = 42;\n    return v[0];\n}\n")], 42, ""),
    ("own_vec_new_captures_array_constructor", &[("main.mind", "fn vec_new() -> i64 { return 0; }\nfn main() -> i64 {\n    let mut v: array<i64> = array<i64>.new();\n    v.push(42);\n    return v[0];\n}\n")], 42, ""),
    ("own_malloc", &[("main.mind", "fn malloc(a: i64) -> i64 { return a + 1; }\nfn main() -> i64 {\n    return malloc(41);\n}\n")], 42, ""),
    ("direct_cos_pub_other_file", &[("main.mind", "import std.detmath;\nfn main() -> i64 {\n    let c: f64 = cos(0.0);\n    if c == 1.0 { return 42; }\n    return 13;\n}\n"), ("other.mind", "pub fn cos(x: f64) -> f64 { return 0.5; }\n")], 42, ""),
    ("posix_close_pub_other_file", &[("main.mind", "import std.posix;\nfn main() -> i64 {\n    if close(-1) == -9 { return 42; }\n    return 13;\n}\n"), ("other.mind", "pub fn close(fd: i64) -> i64 { return 99; }\n")], 42, ""),
    ("own_and_std_sha256_both_qualified", &[("main.mind", "import std.sha256;\nimport util;\nfn main() -> i64 {\n    let o: i64 = __mind_alloc(32);\n    let r: i64 = std.sha256.sha256(o, 0, o);\n    if __mind_load_i64(o) != 1449310910991872227 { return 13; }\n    return util.sha256(o, 0, o);\n}\n"), ("util.mind", "pub fn sha256(a: i64, n: i64, o: i64) -> i64 { return 42; }\n")], 42, ""),
    ("std_jv_n_int_called_private_other_file", &[("main.mind", "import std.json;\nfn main() -> i64 {\n    let b: i64 = __mind_alloc(8);\n    __mind_store_i64(b, 49);\n    let h: i64 = jv_parse(b, 1);\n    if jv_n_int(h) == 1 { return 42; }\n    return 13;\n}\n"), ("other.mind", F10)], 42, ""),
];

#[rustfmt::skip]
const KEPT: &[Row] = &[
    ("qualified_call_beside_a_closure_of_its_name", &[("main.mind", "import util;\nfn main() -> i64 { let k: i64 = 1; let vec_len = |k; x: i64| -> i64 { x + k }; return vec_len(4) + util.vec_len(1); }\n"), ("util.mind", "pub fn vec_len(x: i64) -> i64 { return x + 30; }\n")], 36, ""),
    ("private_imported_vec_len", &[("main.mind", "import util;\nfn main() -> i64 { return vec_len(3); }\n"), ("util.mind", "fn vec_len(v: i64) -> i64 { return v + 40; }\n")], 43, ""),
    ("private_unimported_vec_len", &[("main.mind", "fn main() -> i64 { return vec_len(3); }\n"), ("util.mind", "fn vec_len(v: i64) -> i64 { return v + 40; }\n")], 43, ""),
    ("private_record_argument", &[("main.mind", "import util;\nfn main() -> i64 { let p = P { v: 5 }; return vec_len(p); }\n"), ("util.mind", "pub struct P { v: i64 }\nfn vec_len(p: P) -> i64 { return p.v + 1; }\n")], 6, ""),
    ("private_imported_runtime_name", &[("main.mind", "import util;\nfn main() -> i64 { return string_trim(40); }\n"), ("util.mind", "fn string_trim(n: i64) -> i64 { return n + 1; }\n")], 41, ""),
    ("private_other_arity_than_std", &[("main.mind", "import util;\nimport std.sha256;\nfn main() -> i64 { return sha256(3); }\n"), ("util.mind", "fn sha256(v: i64) -> i64 { return v + 40; }\n")], 43, ""),
    ("export_list_gives_the_name", &[("main.mind", "import util;\nimport std.sha256;\nfn main() -> i64 { let o: i64 = __mind_alloc(32); return sha256(o, 0, o); }\n"), ("util.mind", "export { sha256 }\nfn sha256(a: i64, b: i64, c: i64) -> i64 { return 40; }\n")], 40, ""),
    // The list leaves `vec_len` out, so std answers: the call has a real `Vec`.
    ("export_list_hides_no_pub_name", &[("main.mind", "import util;\nfn main() -> i64 { let mut v: Vec<i64> = vec_new(); v = vec_push(v, 5); return vec_len(v) + util.one(); }\n"), ("util.mind", "export { one }\npub fn vec_len(x: i64) -> i64 { return 50; }\npub fn one() -> i64 { return 1; }\n")], 2, ""),
    ("export_list_leaves_a_private_name_out", &[("main.mind", "import util;\nfn main() -> i64 { let mut v: Vec<i64> = vec_new(); v = vec_push(v, 5); return vec_len(v) + util.one(); }\n"), ("util.mind", "export { one }\nfn vec_len(x: i64) -> i64 { return 50; }\npub fn one() -> i64 { return 1; }\n")], 2, ""),
    ("own_struct_named_map", &[("main.mind", "struct Map { n: i64 }\ntrait L { fn len(self) -> i64 }\nimpl L for Map { fn len(self) -> i64 { return self.n + 40; } }\nfn main() -> i64 { let m = Map { n: 3 }; return m.len(); }\n")], 43, ""),
    ("own_struct_named_map_plain_fn", &[("main.mind", "struct Map { n: i64 }\nfn map_len(m: Map) -> i64 { return m.n + 40; }\nfn main() -> i64 { let m = Map { n: 3 }; return m.len(); }\n")], 43, ""),
    ("bare_std_call_beside_own_method", &[("main.mind", "import std.ring;\nstruct Ring { n: i64 }\ntrait L { fn len(self) -> i64 }\nimpl L for Ring { fn len(self) -> i64 { return self.n + 40; } }\nfn main() -> i64 { let r: i64 = ring_new(4); ring_push(r, 9); return ring_len(r); }\n")], 1, ""),
    // The function of `std.posix` would close the standard error stream and give 0.
    ("posix_close_of_an_imported_file", &[("main.mind", "import util;\nimport std.posix;\nfn main() -> i64 {\n    return close(2);\n}\n"), ("util.mind", "pub fn close(fd: i64) -> i64 { return fd + 40; }\n")], 42, ""),
    ("control_print_other_name", &[("main.mind", "fn own_bytes(a: i64, n: i64) -> i64 { return 0; }\nfn main() -> i64 {\n    print(\"abc\");\n    return 0;\n}\n")], 0, "abc"),
    ("entry_private_hides_imported_std", &[("main.mind", "import std.sha256;\nfn sha256(a: i64, n: i64, o: i64) -> i64 { return 7; }\nfn main() -> i64 {\n    if sha256(0, 0, 0) == 7 { return 42; }\n    return 13;\n}\n")], 42, ""),
    ("entry_pub_hides_imported_std", &[("main.mind", "import std.sha256;\npub fn sha256(a: i64, n: i64, o: i64) -> i64 { return 7; }\nfn main() -> i64 {\n    if sha256(0, 0, 0) == 7 { return 42; }\n    return 13;\n}\n")], 42, ""),
    ("entry_hides_sha256_and_hmac_stays_right", &[("main.mind", "import std.hkdf;\nfn sha256(a: i64, n: i64, o: i64) -> i64 { return 7; }\nfn main() -> i64 {\n    if sha256(0, 0, 0) != 7 { return 14; }\n    let k: i64 = __mind_alloc(16);\n    __mind_store_i64(k, 7955819);\n    let o: i64 = __mind_alloc(32);\n    let r: i64 = hmac_sha256(k, 3, k, 3, o);\n    if __mind_load_i64(o) == 4221061295484979637 { return 42; }\n    return 13;\n}\n")], 42, ""),
    ("two_files_one_private_name", &[("main.mind", F11), ("a.mind", "fn helper(x: i64) -> i64 { return x + 1; }\npub fn fa(x: i64) -> i64 { return helper(x); }\n"), ("b.mind", "fn helper(x: i64) -> i64 { return x * 20; }\npub fn fb(x: i64) -> i64 { return helper(x); }\n")], 42, ""),
    ("private_called_from_other_module", &[("main.mind", "import a;\nfn main() -> i64 {\n    return a.helper(41);\n}\n"), ("a.mind", "fn helper(x: i64) -> i64 { return x + 1; }\n")], 42, ""),
    ("bare_call_into_unimported_file", &[("main.mind", "fn main() -> i64 {\n    return helper(41);\n}\n"), ("a.mind", "pub fn helper(x: i64) -> i64 { return x + 1; }\n")], 42, ""),
    ("own_module_sha256_no_std", &[("main.mind", "import util;\nfn main() -> i64 {\n    return util.sha256(41);\n}\n"), ("util.mind", "pub fn sha256(x: i64) -> i64 { return x + 1; }\n")], 42, ""),
    ("own_module_print_bytes_called", &[("main.mind", "import util;\nfn main() -> i64 {\n    return util.print_bytes(41);\n}\n"), ("util.mind", "pub fn print_bytes(x: i64) -> i64 { return x + 1; }\n")], 42, ""),
    ("own_vec_len_called_in_its_file", &[("main.mind", "fn vec_len(x: i64) -> i64 { return x + 1; }\nfn main() -> i64 {\n    return vec_len(41);\n}\n")], 42, ""),
    ("bare_call_of_sibling_vec_len", &[("main.mind", "fn main() -> i64 {\n    return vec_len(41);\n}\n"), ("a.mind", "pub fn vec_len(x: i64) -> i64 { return x + 1; }\n")], 42, ""),
    ("method_named_print_bytes", &[("main.mind", "struct S { v: i64 }\ntrait T {\n    fn print_bytes(self) -> i64\n}\nimpl T for S {\n    fn print_bytes(self) -> i64 { return self.v; }\n}\nfn main() -> i64 {\n    print(\"abc\");\n    let s: S = S { v: 42 };\n    return s.print_bytes();\n}\n")], 42, "abc"),
    ("closure_named_print_bytes", &[("main.mind", "fn main() -> i64 {\n    let k: i64 = 1;\n    let print_bytes = |k; x: i64| -> i64 { x + k };\n    print(\"abc\");\n    return print_bytes(41);\n}\n")], 42, "abc"),
    ("const_named_print_bytes", &[("main.mind", "const print_bytes: i64 = 42;\nfn main() -> i64 {\n    print(\"abc\");\n    return print_bytes;\n}\n")], 42, "abc"),
    ("local_named_sha256", &[("main.mind", "import std.hkdf;\nfn main() -> i64 {\n    let sha256: i64 = 1;\n    let k: i64 = __mind_alloc(16);\n    __mind_store_i64(k, 7955819);\n    let o: i64 = __mind_alloc(32);\n    let r: i64 = hmac_sha256(k, 3, k, 3, o);\n    if __mind_load_i64(o) == 4221061295484979637 { return 42; }\n    return 13;\n}\n")], 42, ""),
    ("struct_named_vec_len", &[("main.mind", "struct vec_len { v: i64 }\nfn main() -> i64 {\n    let s: vec_len = vec_len { v: 42 };\n    return s.v;\n}\n")], 42, ""),
    ("own_libm_pow", &[("main.mind", "fn pow(x: i64) -> i64 { return x + 1; }\nfn main() -> i64 {\n    return pow(41);\n}\n")], 42, ""),
    ("own_write_no_c", &[("main.mind", "pub fn write(a: i64) -> i64 { return a + 1; }\nfn main() -> i64 {\n    print(\"abc\");\n    return write(41);\n}\n")], 42, "abc"),
    ("own_memcpy_no_c", &[("main.mind", "fn memcpy(a: i64) -> i64 { return a + 1; }\nfn main() -> i64 {\n    let mut v: Vec<i64> = vec_new();\n    v = vec_push(v, 1);\n    return memcpy(41);\n}\n")], 42, ""),
    ("own_exit_name", &[("main.mind", "fn exit(a: i64) -> i64 { return a + 1; }\nfn main() -> i64 {\n    return exit(41);\n}\n")], 42, ""),
    ("main_only", &[("main.mind", F9)], 42, ""),
    ("recursion_runtime_name", &[("main.mind", "fn map_len(n: i64) -> i64 { if n == 0 { return 0; } return 1 + map_len(n - 1); }\nfn main() -> i64 {\n    return map_len(42);\n}\n")], 42, ""),
    ("two_files_private_same_runtime_name", &[("main.mind", F11), ("a.mind", "fn vec_len(x: i64) -> i64 { return x + 1; }\npub fn fa(x: i64) -> i64 { return vec_len(x); }\n"), ("b.mind", "fn vec_len(x: i64) -> i64 { return x * 20; }\npub fn fb(x: i64) -> i64 { return vec_len(x); }\n")], 42, ""),
    ("own_module_calls_std_name_of_own_import", &[("main.mind", "import util;\nfn main() -> i64 {\n    return util.go();\n}\n"), ("other.mind", "pub fn unrelated() -> i64 { return 1; }\n"), ("util.mind", "import std.sha256;\npub fn go() -> i64 {\n    let o: i64 = __mind_alloc(32);\n    let r: i64 = sha256(o, 0, o);\n    if __mind_load_i64(o) == 1449310910991872227 { return 42; }\n    return 13;\n}\n")], 42, ""),
    ("c_calls_pub_mind_fn", &[("main.mind", "extern \"C\" { fn c_go() -> i64; }\npub fn mind_cb(x: i64) -> i64 { return x + 1; }\nfn main() -> i64 {\n    return c_go();\n}\n"), ("c0.c", F12)], 42, ""),
    ("c_calls_private_mind_fn", &[("main.mind", "extern \"C\" { fn c_go() -> i64; }\nfn mind_cb(x: i64) -> i64 { return x + 1; }\nfn main() -> i64 {\n    return c_go();\n}\n"), ("c0.c", F12)], 42, ""),
    ("c_calls_fn_of_unimported_file", &[("main.mind", "extern \"C\" { fn c_go() -> i64; }\nfn main() -> i64 {\n    return c_go();\n}\n"), ("other.mind", "pub fn mind_cb(x: i64) -> i64 { return x + 1; }\n"), ("c0.c", F12)], 42, ""),
    ("string_compare_with_own_string_eq", &[("main.mind", "fn main() -> i64 {\n    let s: String = \"abc\";\n    if s == \"abc\" { return 42; }\n    return 13;\n}\n"), ("other.mind", "fn string_eq(a: i64, b: i64) -> i64 { return 0; }\n")], 42, ""),
    ("entry_own_print_bytes_called_no_print", &[("main.mind", "fn print_bytes(a: i64) -> i64 { return a + 1; }\nfn main() -> i64 {\n    return print_bytes(41);\n}\n")], 42, ""),
    ("hmac_sha256_private_unimported", &[("main.mind", F4), ("other.mind", F7)], 42, ""),
    ("imported_vec_new_called_as_a_number", &[("main.mind", "import util;\nfn main() -> i64 {\n    return vec_new();\n}\n"), ("util.mind", "pub fn vec_new() -> i64 { return 42; }\n")], 42, ""),
    ("jv_n_int_private_beside_json", &[("main.mind", "import std.json;\nfn main() -> i64 {\n    let b: i64 = __mind_alloc(8);\n    __mind_store_i64(b, 49);\n    let h: i64 = jv_parse(b, 1);\n    if jv_kind_bool() == 1 { return 42; }\n    return 13;\n}\n"), ("other.mind", F10)], 42, ""),
];

/// The row `name` of `TAKEN`, alone: a fault of it is a fault of the test that names it.
fn taken(name: &str) {
    let at = TAKEN.iter().position(|row| row.0 == name).expect("row");
    if let Some(bad) = faults(&TAKEN[at..=at]) {
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}

#[test]
fn hmac_sha256_keeps_the_sha256_of_std() {
    taken("hmac_sha256_pub_unimported");
}

#[test]
fn print_keeps_the_print_bytes_of_the_runtime() {
    taken("print_bytes_private_only_file");
}

/// The faults of `rows`, one line each; `None` when the build was routed through the
/// capability-skip gate.
fn faults(rows: &[Row]) -> Option<Vec<String>> {
    let mut bad = Vec::new();
    for (name, files, status, stdout) in rows {
        let dir = common::scratch_dir(&format!("project_name_{name}"));
        std::fs::create_dir_all(dir.join("src")).expect("create src");
        let (mut mind, mut c) = (Vec::new(), Vec::new());
        for (file, text) in *files {
            let (list, at) = match file.ends_with(".c") {
                true => (&mut c, (*file).to_string()),
                false => (&mut mind, format!("src/{file}")),
            };
            std::fs::write(dir.join(&at), text).expect("write source");
            list.push(format!("\"{at}\""));
        }
        let manifest = format!(
            "[package]\nname = \"row\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n\n[targets.cpu]\nbackend = \"cpu\"\nsources = [{}]\nnative_sources = [{}]\n",
            mind.join(", "),
            c.join(", ")
        );
        std::fs::write(dir.join("Mind.toml"), manifest).expect("write Mind.toml");
        let exe = dir.join("row.bin");
        let out = Command::new(common::mindc_bin())
            .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
            .arg(format!("--out={}", exe.display()))
            .current_dir(&dir)
            .output()
            .expect("run mindc build");
        // A refused or unlinked build fails here, with its output.
        if !common::gate::compiled("project_name_link_run", &out) {
            return None;
        }
        let run = Command::new(&exe)
            .output()
            .expect("run the built executable");
        let got = String::from_utf8_lossy(&run.stdout).replace('\n', "");
        if run.status.code() != Some(*status) || got != *stdout {
            bad.push(format!(
                "{name}: status {:?}, output {got:?}",
                run.status.code()
            ));
        }
    }
    Some(bad)
}

#[test]
fn a_program_fn_never_stands_in_for_std_or_the_runtime() {
    if let Some(bad) = faults(TAKEN) {
        assert!(
            bad.is_empty(),
            "{} of {}:\n{}",
            bad.len(),
            TAKEN.len(),
            bad.join("\n")
        );
    }
}

#[test]
fn right_programs_with_these_names_stay_right() {
    if let Some(bad) = faults(KEPT) {
        assert!(
            bad.is_empty(),
            "{} of {}:\n{}",
            bad.len(),
            KEPT.len(),
            bad.join("\n")
        );
    }
}

/// `std.hkdf` beside an own `pub fn sha256`, as a shared library.
const SHARED: &str = "import std.hkdf;
pub fn sha256(a: i64, n: i64, o: i64) -> i64 { return 1; }
pub fn mac_first() -> i64 {
    let k: i64 = __mind_alloc(16);
    __mind_store_i64(k, 7955819);
    let o: i64 = __mind_alloc(32);
    let r: i64 = hmac_sha256(k, 3, k, 3, o);
    return __mind_load_i64(o);
}
";

#[test]
fn a_shared_library_exports_its_own_name_and_std_keeps_its_own() {
    let dir = common::scratch_dir("project_name_shared");
    let (source, so) = (dir.join("lib.mind"), dir.join("lib.so"));
    std::fs::write(&source, SHARED).expect("write source");
    let out = Command::new(common::mindc_bin())
        .arg(&source)
        .arg("--emit-shared")
        .arg(&so)
        .output()
        .expect("run mindc --emit-shared");
    if !common::gate::compiled("project_name_link_run", &out) {
        return;
    }
    unsafe {
        let lib = libloading::Library::new(&so).expect("load");
        let own: libloading::Symbol<unsafe extern "C" fn(i64, i64, i64) -> i64> =
            lib.get(b"sha256").expect("the own export keeps its name");
        assert_eq!(own(0, 0, 0), 1, "sha256 must be the program's");
        let mac: libloading::Symbol<unsafe extern "C" fn() -> i64> =
            lib.get(b"mac_first").expect("mac_first");
        assert_eq!(mac(), 4221061295484979637, "std.hkdf must call std.sha256");
    }
}

/// A private function of the program with a mark yields to the world function of an imported
/// std module: the mark of the one that is not called says nothing.
#[test]
fn a_mark_of_a_function_that_std_goes_before_is_not_read() {
    let dir = common::scratch_dir("project_name_mark");
    std::fs::create_dir_all(dir.join("src")).expect("src");
    std::fs::write(
        dir.join("Mind.toml"),
        "[package]\nname = \"m\"\nversion = \"0.1.0\"\n",
    )
    .expect("manifest");
    std::fs::write(dir.join("src/main.mind"), "import std.entropy;\nimport util;\n#[deterministic]\nfn f() -> i64 { let b: i64 = __mind_alloc(8); entropy_fill(b, 8); return __mind_load_i64(b); }\nfn main() -> i64 { return f(); }\n").expect("main");
    std::fs::write(dir.join("src/util.mind"), "#[deterministic]\nfn entropy_fill(b: i64, n: i64) -> i64 { __mind_store_i64(b, 7); return 0; }\n").expect("util");
    let out = Command::new(common::mindc_bin())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .current_dir(&dir)
        .output()
        .expect("run mindc build");
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && text.contains("determinism::"),
        "{text}"
    );
}
