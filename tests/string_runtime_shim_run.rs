// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Runtime-support std.string gate for standalone `--emit-shared`.
//!
//! The single-file shared-library path lowers imported std.string calls as
//! external `string_*` symbols and relies on `runtime-support/mind_intrinsics.c`
//! to make the `.so` self-contained. Pre-fix, that shim defined only part of
//! the std.string surface: a program using `string_eq`, `string_slice_from`,
//! `string_starts_with`, `string_push_str`, or `string_push_i64` compiled with
//! EXIT=0 but failed at `dlopen` with an undefined `string_*` symbol. This gate
//! proves the artifact is dlopen-able and returns byte-oracle values.
//!
//! Gate: `cargo test --release --features "std-surface mlir-build cross-module-imports"
//!                   --test string_runtime_shim_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::mindc_bin;

use std::process::Command;

const SRC: &str = r#"
import std.string

fn mk_n(n: i64) -> string {
    let mut s = string_new()
    let mut i = 0
    while i < n {
        s = string_push_byte(s, 65 + i)
        i = i + 1
    }
    return s
}

pub fn push17_sum() -> i64 {
    let s = mk_n(17)
    let mut i = 0
    let mut sum = string_len(s) * 1000
    while i < string_len(s) {
        sum = sum + string_get_byte(s, i)
        i = i + 1
    }
    return sum
}

pub fn slice_push_alias() -> i64 {
    let s = mk_n(3)
    let v = string_slice_from(s, 1)
    let w = string_push_byte(v, 90)
    return string_get_byte(s, 1) * 10000 + string_get_byte(w, 0) * 100 + string_get_byte(w, 2)
}

pub fn eq_diff() -> i64 {
    let mut a = string_new()
    a = string_push_byte(a, 65)
    a = string_push_byte(a, 66)
    let mut b = string_new()
    b = string_push_byte(b, 65)
    b = string_push_byte(b, 67)
    return string_eq(a, b)
}

pub fn starts() -> i64 {
    let a = mk_n(4)
    let n = mk_n(2)
    return string_starts_with(a, n)
}

pub fn concat_sum() -> i64 {
    let a = mk_n(18)
    let b = mk_n(3)
    let c = string_push_str(a, b)
    let mut i = 0
    let mut sum = string_len(c) * 1000
    while i < string_len(c) {
        sum = sum + string_get_byte(c, i)
        i = i + 1
    }
    return sum
}

pub fn itoa_probe() -> i64 {
    let s = string_push_i64(string_new(), -42)
    return string_len(s) * 1000000 + string_get_byte(s, 0) * 10000 + string_get_byte(s, 1) * 100 + string_get_byte(s, 2)
}
"#;

#[test]
fn standalone_shared_links_full_string_runtime_surface() {
    let mindc = mindc_bin();
    let dir = std::env::temp_dir();
    let src = dir.join("mind_string_runtime_shim_run.mind");
    let so = dir.join("mind_string_runtime_shim_run.so");
    std::fs::write(&src, SRC).expect("write src");

    let out = Command::new(&mindc)
        .args([src.to_str().unwrap(), "--emit-shared", so.to_str().unwrap()])
        .output()
        .expect("run mindc");
    assert!(
        out.status.success(),
        "string-runtime-shim-run: mindc --emit-shared failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );

    let py = format!(
        r#"import ctypes
lib = ctypes.CDLL(r'{}')
expect = {{
    'push17_sum': 18241,
    'slice_push_alias': 666690,
    'eq_diff': 0,
    'starts': 1,
    'concat_sum': 22521,
    'itoa_probe': 3455250,
}}
bad = []
for name, want in expect.items():
    f = getattr(lib, name)
    f.restype = ctypes.c_int64
    got = f()
    if got != want:
        bad.append((name, got, want))
assert not bad, 'mismatches: ' + str(bad)
print('ok')
"#,
        so.to_string_lossy()
    );
    let out = Command::new("python3")
        .args(["-c", &py])
        .output()
        .expect("python3");
    assert!(
        out.status.success(),
        "string-runtime-shim-run check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

/// The runtime C that the closed-form test compiles: `mind_string_cap_for`
/// against the loop it replaced, for each n from 0 to 65536 over a grid of
/// (len, cap), plus the counts that the loop cannot reach (n up to 2^62).
const CAP_FOR_C: &str = r#"
#include MIND_RT_C
#include <stdio.h>
#include <unistd.h>
#define M INT64_MAX
int main(void) {
    alarm(100);
    const int64_t lens[] = {0, 1, 2, 15, 16, 17, 31, 32, 33, 100, 4095, 65535, 65536, 65537, 1000000,
        (int64_t)1 << 40, M / 2 - 3, M / 2, M / 2 + 1, M / 2 + 2, M - 70000, M - 65537, M - 65536,
        M - 3, M - 1, M, -1, -5};
    const int64_t caps[] = {0, 1, 2, 3, 15, 16, 17, 32, 33, 1000, 65536, (int64_t)1 << 40, M / 4,
        M / 2, M / 2 + 1, M - 100000, M - 70000, M - 1, M, -1};
    long checked = 0;
    for (size_t i = 0; i < sizeof lens / sizeof *lens; i++) {
        for (size_t j = 0; j < sizeof caps / sizeof *caps; j++) {
            int64_t len = lens[i], cap = caps[j], st = cap;
            int dead = 0;
            for (int64_t n = 0; n <= 65536; n++) {
                // The old loop after n steps: each step is string_push_capacity.
                if (n > 0 && !dead) { st = string_push_capacity(len + (n - 1), st); dead = st == 0; }
                int64_t want = dead ? 0 : st, got = mind_string_cap_for(len, cap, n);
                if (got != want) {
                    printf("len=%lld cap=%lld n=%lld want=%lld got=%lld\n", (long long)len, (long long)cap,
                           (long long)n, (long long)want, (long long)got);
                    return 1;
                }
                checked++;
            }
        }
    }
    if (mind_string_cap_for(5, 7, -1) != 7 || mind_string_cap_for(5, 7, INT64_MIN) != 7) return 2;
    if (mind_string_cap_for(0, 0, (int64_t)1 << 40) != (int64_t)1 << 40) return 3;
    if (mind_string_cap_for(0, 16, (int64_t)1 << 40) != (int64_t)1 << 40) return 4;
    if (mind_string_cap_for(5, 0, (int64_t)1 << 62) != ((int64_t)1 << 62) + 5) return 5;
    if (mind_string_cap_for(0, 0, M) != M || mind_string_cap_for(1, 0, M) != 0) return 6;
    printf("checked=%ld\n", checked);
    return 0;
}
"#;

#[test]
fn string_cap_for_closed_form_equals_the_old_loop() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let src = tmp.path().join("cap_for.c");
    let bin = tmp.path().join("cap_for");
    std::fs::write(&src, CAP_FOR_C).expect("write C");
    let rt = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime-support");
    // A shift by an amount outside 0..63 traps (no runtime library needed): the
    // closed form shifts by k - 1, and only the early exit keeps k at 1 or more.
    let build = Command::new("clang")
        .args([
            "-O2",
            "-fno-builtin",
            "-fsanitize=shift",
            "-fsanitize-trap=shift",
            "-I",
        ])
        .arg(&rt)
        .arg(format!(
            "-DMIND_RT_C=\"{}\"",
            rt.join("mind_intrinsics.c").display()
        ))
        .arg(&src)
        .arg("-o")
        .arg(&bin)
        .output()
        .expect("run clang");
    assert!(
        build.status.success(),
        "clang failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let run = Command::new(&bin).output().expect("run cap_for");
    let out = String::from_utf8_lossy(&run.stdout);
    // 28 lens x 20 caps x 65537 counts: a run that compared nothing is a failure.
    assert_eq!(
        (run.status.code(), out.trim()),
        (Some(0), "checked=36700720"),
        "cap_for: {out}"
    );
}

/// The text of the C function `name` in `src` (its definition line to the
/// closing `}` at column 0), with each `//` comment cut off.
fn c_function_body(src: &str, name: &str) -> String {
    let lines: Vec<&str> = src.lines().collect();
    let def = lines
        .iter()
        .position(|l| {
            (l.starts_with("MIND_") || l.starts_with("static ")) && l.contains(&format!("{name}("))
        })
        .unwrap_or_else(|| panic!("the C function {name} is not in the runtime"));
    let end = def
        + lines[def..]
            .iter()
            .position(|l| *l == "}")
            .expect("function end");
    lines[def..=end]
        .iter()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Whether the C text holds a loop word: `while`, `for`, `do` or `goto`.
fn has_loop_word(c: &str) -> bool {
    c.split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .any(|w| matches!(w, "while" | "for" | "do" | "goto"))
}

/// The names that the C text calls: each identifier followed by `(`, but not
/// the keywords `if`, `return`, `sizeof` and `switch`. A cast or a macro
/// constant is followed by `)` or an operator and is not a call.
fn called_names(c: &str) -> Vec<String> {
    let b = c.as_bytes();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < b.len() {
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let mut j = i;
            while j < b.len() && b[j] == b' ' {
                j += 1;
            }
            let word = &c[start..i];
            if b.get(j) == Some(&b'(') && !matches!(word, "if" | "return" | "sizeof" | "switch") {
                out.push(word.to_string());
            }
        } else if b[i].is_ascii_digit() {
            while i < b.len() && b[i].is_ascii_alphanumeric() {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    out
}

/// The calls of a C function body: its text after the opening brace, so the
/// function's own name in its signature is not one.
fn body_calls(body: &str) -> Vec<String> {
    called_names(&body[body.find('{').expect("function body") + 1..])
}

/// N11: the capacity helper costs the same for each n. A loop in it, or in the
/// helper it calls, makes the count of steps grow with n. A recursion or a call
/// of a macro or another helper hides a loop from the word scan, so each body
/// may call only the helpers named here.
#[test]
fn string_cap_for_has_no_loop() {
    let text = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime-support/mind_string_push.h"),
    )
    .expect("read mind_string_push.h");
    // Positive controls: the scans find the loop that the closed form replaced,
    // a self-recursion and a call that is not on the list.
    assert!(has_loop_word("while (c < need) c = c * 2;"));
    assert!(!has_loop_word("return need <= c ? c : need;"));
    let recursive = "int64_t f(int64_t n) { return n ? f (n - 1) : g(n); }";
    assert_eq!(body_calls(recursive), ["f", "g"]);
    assert!(body_calls("int f(int q) { return (int)q + (q >> 1); }").is_empty());
    for (name, allowed) in [
        ("mind_string_cap_for", &["mind_bit_length_u64"][..]),
        ("mind_bit_length_u64", &[][..]),
    ] {
        let body = c_function_body(&text, name);
        assert!(body.contains("return"), "{name}: body not found: {body}");
        assert!(!has_loop_word(&body), "{name} holds a loop:\n{body}");
        for callee in body_calls(&body) {
            assert!(
                allowed.contains(&callee.as_str()),
                "{name} calls {callee}, which is not a closed-form helper:\n{body}"
            );
        }
    }
}

/// The slim x86 intrinsics header (`mind_x86_intrin.h`) must give the object that
/// `<immintrin.h>` gives. It cuts more than a third of the clang -O2 step of a cold
/// compile, and it may not change one byte of the runtime object, so no image
/// moves. The same source path and flags are used for both, so the file symbol
/// matches. Positive control: the slim branch is taken in one build and not in
/// the other (`-dM -E` shows `MIND_X86_INTRIN_SLIM`).
#[cfg(target_arch = "x86_64")]
#[test]
fn slim_x86_intrinsics_header_gives_the_immintrin_object() {
    let rt = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime-support");
    let src = rt.join("mind_intrinsics.c");
    let tmp = tempfile::tempdir().expect("tempdir");
    let flags = ["-fPIC", "-O2", "-ffp-contract=off", "-I"];
    let mut objs = Vec::new();
    for (name, full) in [("slim", false), ("full", true)] {
        let obj = tmp.path().join(format!("{name}.o"));
        let mut cmd = Command::new("clang");
        cmd.args(["-x", "c", "-c"]).arg(&src).args(flags).arg(&rt);
        if full {
            cmd.arg("-DMIND_X86_INTRIN_FULL");
        }
        let out = cmd.arg("-o").arg(&obj).output().expect("run clang");
        assert!(
            out.status.success(),
            "{name}: clang failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let mut pre = Command::new("clang");
        pre.args(["-dM", "-E"]).arg(&src).args(flags).arg(&rt);
        if full {
            pre.arg("-DMIND_X86_INTRIN_FULL");
        }
        let defs = String::from_utf8_lossy(&pre.output().expect("clang -E").stdout).to_string();
        assert_eq!(
            defs.contains("MIND_X86_INTRIN_SLIM"),
            !full,
            "{name}: wrong include branch"
        );
        objs.push(std::fs::read(&obj).expect("read object"));
    }
    assert!(!objs[0].is_empty(), "no object bytes");
    assert!(
        objs[0] == objs[1],
        "the slim header changed the runtime object ({} vs {} bytes)",
        objs[0].len(),
        objs[1].len()
    );
}
