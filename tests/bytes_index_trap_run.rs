// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The index of a fixed `bytes[N]` buffer in the MLIR build: an index outside
//! `0..N` is the bounds stop of a fixed array (exit status 77), and no later step
//! of the program runs. The index comes from stdin, so nothing can be folded.
//!
//! The check stands in the MLIR text alone. The IR of the program, and so its
//! canonical bytes, name no check.

#![cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]

mod common;
use common::mindc_bin;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const OOB_CODE: i32 = 77;

/// Name, declarations, and the body of `f(i)`. Each buffer has four bytes, holds
/// 40 at its two ends, and each access gives 40 for the index 0 and 3.
const FORMS: [(&str, &str, &str); 13] = [
    (
        "read of a parameter",
        "fn g(b: bytes[4], i: i64) -> i64 { return b[i]; }",
        "return g(buffer(), i);",
    ),
    (
        "read whose value is not used",
        "fn g(b: bytes[4], i: i64) -> i64 { let q: i64 = b[i]; return 40; }",
        "return g(buffer(), i);",
    ),
    (
        "store",
        "fn g(b: bytes[4], i: i64) -> i64 { b[i] = 9; return 40; }",
        "return g(buffer(), i);",
    ),
    (
        "compound store",
        "fn g(b: bytes[4], i: i64) -> i64 { b[i] += 2; return b[i] - 2; }",
        "return g(buffer(), i);",
    ),
    (
        "read and store in a branch",
        "fn g(b: bytes[4], i: i64) -> i64 {\n    let mut s: i64 = 0;\n    \
         if i > -1000 { b[i] = 40; s = b[i]; } else { s = b[i]; }\n    return s;\n}",
        "return g(buffer(), i);",
    ),
    (
        "read in a loop up to the index",
        "fn g(b: bytes[4], i: i64) -> i64 {\n    if i < 0 { return b[i]; }\n    \
         let mut s: i64 = 0;\n    let mut k: i64 = 0;\n    \
         while k <= i { s = b[k]; k = k + 1; }\n    return s;\n}",
        "return g(buffer(), i);",
    ),
    (
        "second name of a parameter",
        "fn g(b: bytes[4], i: i64) -> i64 { let c = b; return c[i]; }",
        "return g(buffer(), i);",
    ),
    (
        "index of the type u64",
        "fn g(b: bytes[4], i: u64) -> i64 { return b[i]; }",
        "return g(buffer(), i as u64);",
    ),
    (
        "the shorter one of two buffers",
        "fn g(a: bytes[90], b: bytes[4], i: i64) -> i64 { return a[i + 1] + b[i]; }",
        "if i > 80 { return g(bytes[90].zero(), buffer(), 80); }\n    \
         return g(bytes[90].zero(), buffer(), i);",
    ),
    (
        "read of a field",
        "struct S { t: i64, h: bytes[4], z: i64 }",
        "let s = S { t: 1, h: buffer(), z: 7 };\n    return s.h[i];",
    ),
    (
        "store in a field",
        "struct S { t: i64, h: bytes[4], z: i64 }",
        "let mut s = S { t: 1, h: buffer(), z: 7 };\n    s.h[i] = 40;\n    return s.h[i];",
    ),
    ("index of a call", "", "return buffer()[i];"),
    (
        "element of an array in a field",
        "struct A { v: array<bytes[4]> }",
        "let mut v: array<bytes[4]> = [];\n    v.push(buffer());\n    \
         let a = A { v: v };\n    return a.v[0][i];",
    ),
];

fn program(declarations: &str, body: &str) -> String {
    format!(
        "{declarations}\nfn buffer() -> bytes[4] {{\n    let h = bytes[4].zero();\n    \
         __mind_store_i8(h, 40);\n    __mind_store_i8(h + 3, 40);\n    return h;\n}}\n\
         fn f(i: i64) -> i64 {{\n    {body}\n}}\n\
         fn main() -> i64 {{\n    let w: i64 = __mind_alloc(8);\n    \
         if __mind_read(0, w, 8, 0 - 1) != 8 {{ return 9; }}\n    \
         print(111);\n    let r: i64 = f(__mind_load_i64(w));\n    print(666);\n    return r;\n}}\n"
    )
}

/// Build `src` with the MLIR back end; `None` when no compiler is there.
fn build(name: &str, src: &str) -> Option<PathBuf> {
    let mindc = mindc_bin();
    if !mindc.exists() {
        common::gate::skipped("bytes_index_trap_run", "mindc not found; skipping");
        return None;
    }
    let dir = common::scratch_dir("bytes_index_trap_run").join(name.replace(' ', "_"));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let (file, exe) = (dir.join("main.mind"), dir.join("p.bin"));
    std::fs::write(&file, src).expect("write source");
    let out = Command::new(&mindc)
        .args(["build", "--backend=mlir", "--emit=binary"])
        .arg(format!("--out={}", exe.display()))
        .arg(&file)
        .output()
        .expect("run mindc build");
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && exe.exists(), "{name}: {src}\n{log}");
    Some(exe)
}

/// Exit status and stdout of `exe` with the index on stdin.
fn run(exe: &Path, index: i64) -> (Option<i32>, String) {
    let mut child = Command::new(exe)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("run artifact");
    let mut stdin = child.stdin.take().expect("stdin");
    stdin.write_all(&index.to_le_bytes()).expect("write index");
    drop(stdin);
    let out = child.wait_with_output().expect("artifact output");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

#[test]
fn an_index_outside_a_fixed_byte_buffer_stops() {
    for (name, declarations, body) in FORMS {
        let Some(exe) = build(name, &program(declarations, body)) else {
            return;
        };
        for index in [0, 3] {
            let (code, out) = run(&exe, index);
            assert_eq!(code, Some(40), "{name}: index {index}");
            assert!(out.contains("666"), "{name}: index {index}: {out}");
        }
        for index in [4, 5, 12, -1, i64::MIN, i64::MAX, 1 << 32, 1 << 61] {
            let (code, out) = run(&exe, index);
            assert_eq!(code, Some(OOB_CODE), "{name}: index {index}: {out}");
            assert!(out.contains("111"), "{name}: index {index}: {out}");
            assert!(!out.contains("666"), "{name}: index {index}: {out}");
        }
    }
}

/// A buffer of 250 bytes that holds 40 in each.
const BIG: &str = "fn big() -> bytes[250] {\n    let h = bytes[250].zero();\n    \
                   let mut k: i64 = 0;\n    \
                   while k < 250 { __mind_store_i8(h + k, 40); k = k + 1; }\n    return h;\n}";

/// Name, the statements before a match, and its value: the buffer `c` in each form.
const MATCHED: [(&str, &str, &str); 8] = [
    ("name", "", "c"),
    ("name in parentheses", "", "(c)"),
    ("second name", "let e = c;", "e"),
    ("call", "", "same(c)"),
    ("name of a call", "let e = same(c);", "e"),
    ("field", "let s = S { t: 1, h: c };", "s.h"),
    ("branch", "", "if i > -1000 { c } else { c }"),
    ("match", "", "match i { 0 => c, _ => c }"),
];

/// The name of a catch-all arm is a new binding: N is the length of the value of
/// the match, not of an older buffer with that name. After the arm the older one
/// is seen again.
#[test]
fn the_name_of_an_arm_has_the_length_of_its_value() {
    let big = BIG;
    for (name, before, value) in MATCHED {
        for (older, newer, inside, outside) in [
            (4, 250, [0, 4, 199, 249], [250, -1]),
            (250, 4, [0, 0, 3, 3], [4, 249]),
        ] {
            let declarations = format!(
                "{big}\nstruct S {{ t: i64, h: bytes[{newer}] }}\n\
                 fn same(x: bytes[{newer}]) -> bytes[{newer}] {{ return x; }}\n\
                 fn g(b: bytes[{older}], c: bytes[{newer}], i: i64) -> i64 {{\n    {before}\n    \
                 match {value} {{ b => {{ let r = b[i]; b[i] = 7; return r; }} }}\n}}"
            );
            let body = if older == 4 {
                "return g(buffer(), big(), i);"
            } else {
                "return g(big(), buffer(), i);"
            };
            let name = format!("{name} {older} {newer}");
            let Some(exe) = build(&name, &program(&declarations, body)) else {
                return;
            };
            for index in inside {
                assert_eq!(run(&exe, index).0, Some(40), "{name}: index {index}");
            }
            for index in outside {
                assert_eq!(run(&exe, index).0, Some(OOB_CODE), "{name}: index {index}");
            }
        }
    }
    // The length of a block with statements is not known: the older N does not bound it.
    let block = format!(
        "{big}\nfn g(b: bytes[4], c: bytes[250], i: i64) -> i64 {{\n    \
         match {{ let q = c; q }} {{ b => {{ return b[i]; }} }}\n}}"
    );
    if let Some(exe) = build("block", &program(&block, "return g(buffer(), big(), i);")) {
        assert_eq!(run(&exe, 249).0, Some(40));
        assert_eq!(run(&exe, -1).0, Some(OOB_CODE));
    }
    let after = "fn g(b: bytes[4], c: bytes[4], i: i64) -> i64 {\n    let mut r: i64 = 0;\n    \
                 match c { b => { r = b[0]; } }\n    return r + b[i] - 40;\n}";
    if let Some(exe) = build("after", &program(after, "return g(buffer(), buffer(), i);")) {
        assert_eq!(run(&exe, 3).0, Some(40));
        assert_eq!(run(&exe, 4).0, Some(OOB_CODE));
    }
}

/// A parameter whose type is a `type` alias: an arm name that hides an older name
/// of the real type has the type behind the alias.
#[test]
fn the_name_of_an_arm_has_the_type_behind_an_alias() {
    for (older, newer, inside, outside) in [
        (4, 250, [0, 4, 199, 249], [250, -1]),
        (250, 4, [0, 0, 3, 3], [4, 249]),
    ] {
        let (first, second) = if older == 4 {
            ("buffer()", "big()")
        } else {
            ("big()", "buffer()")
        };
        for (form, value) in [("name", "c"), ("call", "same(c)")] {
            let declarations = format!(
                "type Inner = bytes[{newer}]\ntype Buf = Inner\n{BIG}\n\
                 fn same(x: Buf) -> Buf {{ return x; }}\n\
                 fn g(b: bytes[{older}], c: Buf, i: i64) -> i64 {{\n    \
                 match {value} {{ b => {{ let r = b[i]; b[i] = 7; return r; }} }}\n}}"
            );
            let name = format!("alias {form} {older} {newer}");
            let body = format!("return g({first}, {second}, i);");
            let Some(exe) = build(&name, &program(&declarations, &body)) else {
                return;
            };
            for index in inside {
                assert_eq!(run(&exe, index).0, Some(40), "{name}: index {index}");
            }
            for index in outside {
                assert_eq!(run(&exe, index).0, Some(OOB_CODE), "{name}: index {index}");
            }
        }
    }
    let cases = [
        (
            "alias of a record",
            "struct P { a: i64, z: i64 }\ntype P2 = P\n\
             fn g(x: P, q: P2) -> i64 { match q { x => { return x.z; } } }",
            "return g(P { a: 1, z: 2 }, P { a: 3, z: 40 });",
        ),
        (
            "alias of a string",
            "type St = string\n\
             fn g(b: string, c: St) -> i64 { match c { b => { return b.len() + 34; } } }",
            "return g(\"ab\", \"abcdef\");",
        ),
    ];
    for (name, declarations, body) in cases {
        let Some(exe) = build(name, &program(declarations, body)) else {
            return;
        };
        assert_eq!(run(&exe, 0).0, Some(40), "{name}");
    }
}

/// A constant index outside stops when the program reaches it, not before; a
/// length of 0 has no index inside, and a loop over it does not run.
#[test]
fn a_constant_outside_and_an_empty_buffer_stop_when_they_are_reached() {
    let cases = [
        (
            "constant outside",
            "fn g(b: bytes[4], i: i64) -> i64 { let k = 4; if i == 0 { return 40; } return b[k]; }",
            "return g(buffer(), i);",
        ),
        (
            "empty buffer",
            "fn g(b: bytes[0], i: i64) -> i64 {\n    let mut k: i64 = 0;\n    \
             while k < 0 { k = k + b[k]; }\n    if i == 0 { return 40; }\n    return b[0];\n}",
            "return g(bytes[0].zero(), i);",
        ),
    ];
    for (name, declarations, body) in cases {
        let Some(exe) = build(name, &program(declarations, body)) else {
            return;
        };
        assert_eq!(run(&exe, 0).0, Some(40), "{name}");
        assert_eq!(run(&exe, 1).0, Some(OOB_CODE), "{name}");
    }
}

fn emit(name: &str, src: &str, flag: &str) -> String {
    let dir = common::scratch_dir("bytes_index_trap_run");
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let file = dir.join(format!("{name}.mind"));
    std::fs::write(&file, src).expect("write source");
    let out = Command::new(mindc_bin())
        .arg(&file)
        .arg(flag)
        .output()
        .expect("run mindc");
    assert!(out.status.success(), "{flag}: {out:?}");
    String::from_utf8(out.stdout).expect("text output")
}

/// An index of each integer type: the check takes the value that the address takes.
#[test]
fn a_narrow_index_is_checked_with_its_own_value() {
    for (ty, outside) in [
        ("i8", [4, 127, -1, -128]),
        ("u8", [4, 127, 128, 255]),
        ("i16", [4, 300, -1, -300]),
        ("u16", [4, 300, 40000, 65535]),
        ("i32", [4, 1 << 20, -1, -(1 << 20)]),
        ("u32", [4, 1 << 20, 1 << 31, (1 << 32) - 1]),
    ] {
        let g = format!(
            "fn g(b: bytes[4], i: {ty}) -> i64 {{ let r: i64 = b[i]; b[i] = 1; return r; }}"
        );
        let src = program(&g, &format!("return g(buffer(), i as {ty});"));
        let Some(exe) = build(ty, &src) else {
            return;
        };
        for index in [0, 3] {
            assert_eq!(run(&exe, index).0, Some(40), "{ty}: index {index}");
        }
        for index in outside {
            assert_eq!(run(&exe, index).0, Some(OOB_CODE), "{ty}: index {index}");
        }
    }
    let g = "fn g(b: bytes[4], i: i64) -> i64 { return b[i > 9] + 40; }";
    if let Some(exe) = build("comparison", &program(g, "return g(bytes[4].zero(), i);")) {
        assert_eq!(run(&exe, 3).0, Some(40));
        assert_eq!(run(&exe, 12).0, Some(40));
    }
}

/// The IR names the access and no check; the MLIR text has the check for an index
/// that is not known, and none for a constant index inside of the buffer.
#[test]
fn the_check_stands_in_the_mlir_text_alone() {
    let read = "fn g(b: bytes[4], i: i64) -> i64 { return b[i]; }\n";
    let constant = "fn g(b: bytes[4]) -> i64 { let k = 3; return b[k]; }\n";
    let mlir = emit("read", read, "--emit-mlir");
    assert!(mlir.contains("call @__mind_oob_check("), "{mlir}");
    let mlir = emit("constant", constant, "--emit-mlir");
    assert!(mlir.contains("func.func @g("), "{mlir}");
    assert!(!mlir.contains("__mind_oob_check"), "{mlir}");

    let module = libmind::parser::parse(read).expect("parses");
    let ir = libmind::eval::lower::lower_to_ir(&module).expect("lowers");
    assert_eq!(ir.byte_index["g"].len(), 1);
    let bytes = libmind::ir::compact::v3::emit_mic3(&ir);
    let holds = |name: &[u8]| bytes.windows(name.len()).any(|w| w == name);
    assert!(holds(b"__mind_load_i8"));
    assert!(!holds(b"__mind_oob_check"));
}

/// N stays out of the name that a method call on a buffer gets in the IR.
#[test]
fn the_length_is_no_part_of_a_method_name() {
    let src = "fn g(b: bytes[4], i: i64) -> i64 { return b.first(i); }\n";
    let module = libmind::parser::parse(src).expect("parses");
    let ir = libmind::eval::lower::lower_to_ir(&module).expect("lowers");
    let bytes = libmind::ir::compact::v3::emit_mic3(&ir);
    let holds = |name: &[u8]| bytes.windows(name.len()).any(|w| w == name);
    assert!(holds(b"_first"));
    assert!(!holds(b"[4]_first"));
}
