// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! ALLOC-CHECKED (0.10.6): the allocation sites that the compiler makes.
//!
//! A struct literal, a tuple and an enum constructor lower to a call of
//! `__mind_alloc_checked`. When the allocator fails the program ends with exit 70,
//! the one fixed stderr line of the runtime trap and an empty stdout, never with a
//! store through address 0. A call that user code writes stays `__mind_alloc`
//! and returns 0 on failure. Tests: the sites (every byte of the trap), choice
//! (ii) of the seat question A2, the arity rule of `mindc verify`, the rows of the
//! class `alloc_or_trap`, and region tracking.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports"
//!                   --test alloc_checked_sites`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    target_os = "linux"
))]

mod common;
use common::mindc_bin;
#[path = "alloc_checked_support/rows.rs"]
mod rows;
use rows::rename_back;

use libmind::ir::compact::v3::{emit_mic3, parse_mic3};
use libmind::ir::{IRModule, Instr};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// The whole stderr of the trap: 31 bytes.
const TRAP_LINE: &[u8] = b"error: runtime allocation trap\n";

const SITES_SRC: &str = r#"
struct P { a: i64, b: i64 }
struct E { }
struct W { n: u8, wide: i64 }
enum Opt { Just(i64), Nothing }
enum Shape { Rect { w: i64, h: i64 }, Dot { r: i64 } }
pub fn s_struct() -> i64 { let p = P { a: 3, b: 4 }
    return p.a + p.b }
pub fn s_layout() -> i64 { let w = W { n: 5, wide: 6 }
    return w.wide }
pub fn s_tuple() -> i64 { let (x, y) = (3, 4)
    return x + y }
pub fn s_enum_ctor() -> i64 { let o = Just(5)
    match o { Just(v) => v, Nothing => 0 } }
pub fn s_enum_unit() -> i64 { let o = Nothing
    match o { Just(v) => v, Nothing => 9 } }
pub fn s_enum_struct() -> i64 { let s = Shape.Rect { w: 2, h: 3 }
    match s { Shape.Rect { w, h } => w * h, Shape.Dot { r } => r } }
pub fn s_empty() -> i64 { let e = E { }
    return 5 }
pub fn u_user() -> i64 { let p = __mind_alloc(16)
    if p == 0 { return 77 }
    __mind_store_i64(p, 1)
    return 1 }
"#;

/// (function, value with no failure): one row per emission site of lower.rs.
const SITES: &[(&str, &str)] = &[
    ("s_struct", "7"),
    ("s_layout", "6"),
    ("s_tuple", "7"),
    ("s_enum_ctor", "5"),
    ("s_enum_unit", "9"),
    ("s_enum_struct", "6"),
];

/// Calls fn argv[2] of .so argv[1]; the argv[3]-th malloc after arming gives NULL (-1: none).
const HARNESS_C: &str = r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
extern void *__libc_malloc(size_t);
static volatile long armed = 0, seen = 0, fail_at = -1;
void *malloc(size_t n) { return (armed && seen++ == fail_at) ? NULL : __libc_malloc(n); }
int main(int c, char **v) {
    void *h = dlopen(v[1], RTLD_NOW);
    long (*f)(void) = h ? (long (*)(void))dlsym(h, v[2]) : NULL;
    if (!f) return 90;
    fail_at = atol(v[3]); armed = 1;
    long r = f();
    armed = 0; printf("%ld\n", r); return 0;
}
"#;

fn run(args: &[&str]) -> Output {
    Command::new(args[0])
        .args(&args[1..])
        .output()
        .expect("spawn")
}

/// 3 runs of one call: the first output, and whether all three agree on status, stdout and stderr.
fn thrice(call: &dyn Fn(&str, &str) -> Output, f: &str, k: &str) -> (Output, bool) {
    let (a, b, c) = (call(f, k), call(f, k), call(f, k));
    let key = |o: &Output| (o.status.code(), o.stdout.clone(), o.stderr.clone());
    let same = key(&a) == key(&b) && key(&a) == key(&c);
    (a, same)
}

fn p(x: &Path) -> String {
    x.to_str().unwrap().to_string()
}

fn mindc(args: &[&str]) -> Output {
    let m = p(&mindc_bin());
    let mut v = vec![m.as_str()];
    v.extend_from_slice(args);
    run(&v)
}

/// `body` compiled to the mic@3 artifact `name` in the scratch dir.
fn emit(dir: &Path, name: &str, body: &str) -> (PathBuf, Vec<u8>) {
    let (src, out) = (
        dir.join(format!("{name}.mind")),
        dir.join(format!("{name}.mic3")),
    );
    std::fs::write(&src, body).unwrap();
    let o = mindc(&[&p(&src), "--emit-mic3", &p(&out)]);
    assert!(
        o.status.success(),
        "{name}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let bytes = std::fs::read(&out).unwrap();
    (out, bytes)
}

#[test]
fn compiler_made_sites_trap_70_with_the_fixed_line_on_a_null_allocator_and_a_user_site_keeps_0() {
    assert_eq!(TRAP_LINE.len(), 31);
    let dir = common::scratch_dir("alloc_checked_sites");
    let (src, so, c, h) = (
        dir.join("s.mind"),
        dir.join("s.so"),
        dir.join("h.c"),
        dir.join("h"),
    );
    std::fs::write(&src, SITES_SRC).unwrap();
    std::fs::write(&c, HARNESS_C).unwrap();
    let built = mindc(&[&p(&src), "--emit-shared", &p(&so)]);
    assert!(
        built.status.success(),
        "mindc: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    let cc = run(&["cc", "-O0", "-rdynamic", "-o", &p(&h), &p(&c), "-ldl"]);
    assert!(
        cc.status.success(),
        "cc: {}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let call = |f: &str, k: &str| run(&[&p(&h), &p(&so), f, k]);
    let out = |o: &Output| String::from_utf8_lossy(&o.stdout).trim().to_string();
    let mut bad = Vec::new();
    for (f, want) in SITES {
        // Each call runs 3 times: the same stop on every run (status, stdout and stderr equal).
        let (ok, ok_same) = thrice(&call, f, "-1");
        if ok.status.code() != Some(0) || out(&ok) != *want || !ok.stderr.is_empty() || !ok_same {
            bad.push(format!(
                "{f} no failure: {:?} {} same={ok_same}",
                ok.status,
                out(&ok)
            ));
        }
        // Exit 70, stdout empty, stderr exactly the 31 bytes of the line (no empty-stderr escape).
        let (hit, hit_same) = thrice(&call, f, "0");
        if !hit_same {
            bad.push(format!("{f} NULL: the 3 runs differ"));
        }
        if hit.status.code() != Some(70) || !hit.stdout.is_empty() || hit.stderr != TRAP_LINE {
            bad.push(format!(
                "{f} NULL: {:?} out={:?} err={:?}",
                hit.status,
                String::from_utf8_lossy(&hit.stdout),
                String::from_utf8_lossy(&hit.stderr)
            ));
        }
    }
    // A user site gives 0 and carries on (77), never 70, with no output of the trap;
    // an empty record (0 bytes) never traps.
    let (u, u_ok, empty) = (
        call("u_user", "0"),
        call("u_user", "-1"),
        call("s_empty", "0"),
    );
    if u.status.code() != Some(0) || out(&u) != "77" || !u.stderr.is_empty() || out(&u_ok) != "1" {
        bad.push(format!(
            "u_user: {:?} {} / {}",
            u.status,
            out(&u),
            out(&u_ok)
        ));
    }
    if empty.status.code() != Some(0) || out(&empty) != "5" || !empty.stderr.is_empty() {
        bad.push(format!("s_empty: {:?} {}", empty.status, out(&empty)));
    }
    assert!(bad.is_empty(), "alloc-checked: {bad:#?}");
}

/// The `__mind_alloc*` calls of a module as (name, argument count, has a resolved callee).
fn alloc_calls(instrs: &[Instr], out: &mut Vec<(String, usize, bool)>) {
    for i in instrs {
        match i {
            // No `..`: a new field in the call record (a flag for the site) stops this build.
            Instr::Call {
                dst: _,
                name,
                args,
                resolved_callee,
            } if name.starts_with("__mind_alloc") => {
                out.push((name.clone(), args.len(), resolved_callee.is_some()))
            }
            Instr::FnDef { body, .. } | Instr::Region { body, .. } => alloc_calls(body, out),
            _ => {}
        }
    }
}

fn mlir_of(m: &IRModule) -> String {
    libmind::mlir::lower_ir_to_mlir(m)
        .expect("lower to MLIR")
        .text
}

/// A2 (R2 item 3), decided by test. Choice (i) holds only when the MLIR lowering can tell a
/// compiler-made record site from a user-written `__mind_alloc` by the mic@3 bytes alone. It cannot:
/// the call record holds no flag, so the baseline bytes of a compiler site (the call renamed
/// back) lower to the same MLIR callee as a user site. Choice (ii) is what the compiler does: the
/// compiler site has its own callee name, the user site keeps `__mind_alloc`.
#[test]
fn a2_the_bytes_cannot_tell_the_site_so_choice_ii_holds() {
    let dir = common::scratch_dir("alloc_checked_sites");
    let rec = "struct P { a: i64, b: i64 }\npub fn s() -> i64 { let p = P { a: 3, b: 4 }\n    return p.a + p.b }\n";
    let usr = "pub fn s() -> i64 { let p = __mind_alloc(16)\n    __mind_store_i64(p, 3)\n    __mind_store_i64(p + 8, 4)\n    return __mind_load_i64(p) + __mind_load_i64(p + 8) }\n";
    let ((_, rec_b), (_, usr_b)) = (emit(&dir, "a2_rec", rec), emit(&dir, "a2_usr", usr));
    let (mut rm, um) = (parse_mic3(&rec_b).unwrap(), parse_mic3(&usr_b).unwrap());
    let (mut rc, mut uc) = (Vec::new(), Vec::new());
    alloc_calls(&rm.instrs, &mut rc);
    alloc_calls(&um.instrs, &mut uc);
    // (ii) as built: the compiler site has its own name, the user site does not.
    assert_eq!(
        rc,
        [("__mind_alloc_checked".to_string(), 1, false)],
        "record site"
    );
    assert_eq!(uc, [("__mind_alloc".to_string(), 1, false)], "user site");
    assert!(!usr_b.windows(20).any(|w| w == b"__mind_alloc_checked"));
    // (i) is out: the baseline bytes of the record site (callee renamed back) have the call record
    // of the user site, so the one lowering of that record cannot give both callees.
    rename_back(&mut rm.instrs);
    let mut back = Vec::new();
    alloc_calls(&rm.instrs, &mut back);
    assert_eq!(back, uc, "same call record");
    let (back_mlir, usr_mlir) = (mlir_of(&rm), mlir_of(&um));
    let callee = |t: &str| {
        (
            t.contains("func.call @__mind_alloc("),
            t.contains("func.call @__mind_alloc_checked("),
        )
    };
    assert_eq!(callee(&back_mlir), (true, false), "{back_mlir}");
    assert_eq!(callee(&usr_mlir), (true, false), "{usr_mlir}");
    // the cost of (ii): the mic@3 bytes of a record site differ from the baseline.
    assert_ne!(emit_mic3(&rm), rec_b);
    assert!(
        callee(&mlir_of(&parse_mic3(&rec_b).unwrap())).1,
        "head record site lowers to the checked callee"
    );
}

/// Whether the mic@3 bytes name `__mind_alloc` itself (not `__mind_alloc_checked`, nor a longer name).
fn names_raw_alloc(bytes: &[u8]) -> bool {
    let n = b"__mind_alloc";
    bytes
        .windows(n.len() + 1)
        .any(|w| &w[..n.len()] == n && w[n.len()] != b'_')
        || bytes.ends_with(n)
}

/// R2 item 3 names three kinds of literal site. The struct literal calls the checked allocator.
/// The array literal and the field-array copy of a struct call no allocator by that name: an array
/// literal is a constant array, and the copy is element stores. This pins that: no program made of
/// these constructs has the raw name, and the positive control proves the scan sees a real site.
#[test]
fn no_compiler_made_site_calls_the_raw_allocator() {
    let dir = common::scratch_dir("alloc_checked_sites");
    let progs = [
        (
            "lit",
            "pub fn f() -> i64 { let a = [1, 2, 3]\n    return a[0] + a[2] }\n",
        ),
        (
            "copy",
            "struct Bag { items: array<i64> }\npub fn f() -> i64 { let b = Bag { items: [7, 8] }\n    let c = b.items\n    return c[0] + c[1] }\n",
        ),
        (
            "struct",
            "struct P { a: i64, b: i64 }\npub fn f() -> i64 { let p = P { a: 1, b: 2 }\n    return p.a + p.b }\n",
        ),
    ];
    let mut seen = Vec::new();
    for (name, body) in progs {
        let (_, bytes) = emit(&dir, &format!("raw_{name}"), body);
        let checked = bytes.windows(20).any(|w| w == b"__mind_alloc_checked");
        seen.push((name, checked, names_raw_alloc(&bytes)));
    }
    // (program, holds the checked name, holds the raw name): the struct literal is a site, even
    // when it holds an array; the array literal alone is not.
    assert_eq!(
        seen,
        [
            ("lit", false, false),
            ("copy", true, false),
            ("struct", true, false)
        ]
    );
    // Control: the scan finds the raw name in a user-written call.
    let (_, user) = emit(
        &dir,
        "raw_user",
        "pub fn f() -> i64 { return __mind_alloc(8) }\n",
    );
    assert!(
        names_raw_alloc(&user),
        "the scan must see a raw __mind_alloc"
    );
}

/// `mindc verify` runs the arity rule of every registered intrinsic on a decoded artifact, the
/// compiler-made allocator included: a forged second argument is refused, an honest artifact is not.
#[test]
fn verify_checks_the_arity_of_the_checked_allocator() {
    let dir = common::scratch_dir("alloc_checked_sites");
    let body = "struct P { a: i64, b: i64 }\npub fn s() -> i64 { let p = P { a: 3, b: 4 }\n    return p.a + p.b }\n";
    let (honest, bytes) = emit(&dir, "v_honest", body);
    let mut m = parse_mic3(&bytes).unwrap();
    fn forge(instrs: &mut [Instr]) -> usize {
        let mut n = 0;
        for i in instrs {
            match i {
                Instr::Call { name, args, .. } if name == "__mind_alloc_checked" => {
                    args.push(args[0]);
                    n += 1;
                }
                Instr::FnDef { body, .. } => n += forge(body),
                _ => {}
            }
        }
        n
    }
    assert_eq!(forge(&mut m.instrs), 1, "one record site forged");
    let forged = dir.join("v_forged.mic3");
    std::fs::write(&forged, emit_mic3(&m)).unwrap();
    let (ok, bad) = (
        mindc(&["verify", &p(&honest)]),
        mindc(&["verify", &p(&forged)]),
    );
    let (ok_t, bad_t) = (
        String::from_utf8_lossy(&ok.stderr).to_string() + &String::from_utf8_lossy(&ok.stdout),
        String::from_utf8_lossy(&bad.stderr).to_string() + &String::from_utf8_lossy(&bad.stdout),
    );
    assert_eq!(ok.status.code(), Some(0), "honest: {ok_t}");
    assert!(
        !ok_t.contains("SSA well-formedness check FAILED"),
        "honest: {ok_t}"
    );
    assert_eq!(bad.status.code(), Some(1), "forged: {bad_t}");
    assert!(
        bad_t.contains("intrinsic `__mind_alloc_checked` expects 1 i64 argument(s)"),
        "forged: {bad_t}"
    );
}

/// A record literal inside `region {}` is tracked, so the region frees it.
#[test]
fn record_literal_in_region_is_tracked() {
    let src = common::scratch_dir("alloc_checked_sites").join("r.mind");
    let body = "struct P { a: i64, b: i64 }\npub fn r() -> i64 {\n    region {\n        let p = P { a: 3, b: 4 }\n        p.a + p.b\n    }\n}\n";
    std::fs::write(&src, body).unwrap();
    let o = mindc(&[src.to_str().unwrap(), "--emit-mlir"]);
    let t = String::from_utf8_lossy(&o.stdout);
    let at = t.find("func.call @__mind_alloc_checked(").unwrap();
    assert!(t[at..].contains("func.call @__mind_region_track("), "{t}");
}
