// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Run-test for fixed `[T; N]` / const-literal-tensor `a[i] = v`
//! (`Instr::ArrayStore`, #320 Step D aggregate mutation, the fix-the-write).
//!
//! Two guarantees, both proven by COMPILE + RUN (not a byte-probe), because
//! `main.mind` self-uses zero surface `a[i]=v` — so no keystone / oracle-parity /
//! cross_substrate gate exercises this path, and a mis-lower would otherwise ship:
//!
//!  1. A straight-line store RUNS correctly: a later read observes the write
//!     (value-semantic — the fresh post-store aggregate incarnation is rebound to
//!     the receiver name), and an untouched sibling element is unchanged.
//!  2. A store inside a LOOP body (`for` / `while`, including nested) RUNS
//!     correctly: the F2 region-exit rebind threads the mutated `[T; N]` as a
//!     value-semantic `tensor<NxT>` loop iter-arg (typed header/body/`^while_after`
//!     block-args), so the post-loop read observes every write. The bufferized
//!     loop body carries NO per-iteration malloc/memcpy — the iter-arg stays
//!     in-place — so cross-substrate byte-identity holds.
//!  3. A store inside a BRANCH body (`if`/`else`, including different indices per
//!     branch) RUNS correctly: the mutated `[T; N]` is threaded as a value-semantic
//!     `tensor<NxT>` `^if_after` merge block-arg (the then-edge carries the stored
//!     incarnation, the untouched edge the pre-if tensor), so a post-if read sees
//!     the taken branch's write and the not-taken path preserves the original. The
//!     post-bufferization profile matches the loop's (one-time buffer
//!     materialisation, NO per-branch copy), so cross-substrate byte-identity holds.
//!     `a[i]=v` now works in EVERY position — straight-line, loop, and branch — with
//!     no silent store-drop and nothing fail-closed.

#![cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]

mod common;
use common::mindc_bin;

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

/// Compile a `fn main() -> i64` and run it; returns its real exit code (the
/// masked return value). Panics if no real artifact is produced (a masked
/// compile failure that emits a launcher stub is caught, never a clean run).
fn build_and_run(mindc: &Path, src: &str) -> i32 {
    let dir = std::env::temp_dir().join(format!("mind_arrstore_{}", src.len()));
    let _ = std::fs::create_dir_all(&dir);
    let srcf = dir.join("main.mind");
    let out = dir.join("p.bin");
    let _ = std::fs::remove_file(&out);
    std::fs::write(&srcf, src).expect("write src");
    let c = Command::new(mindc)
        .args(["build", "--backend", "mlir"])
        .arg("--emit=binary")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .arg(format!("--out={}", out.display()))
        .arg(&srcf)
        .output()
        .expect("run mindc build");
    let blob = format!(
        "{}{}",
        String::from_utf8_lossy(&c.stderr),
        String::from_utf8_lossy(&c.stdout)
    );
    assert!(
        !blob.contains("not natively compiled")
            && out.exists()
            && out.metadata().unwrap().len() > 0,
        "compile did not produce a real binary:\n{blob}"
    );
    let mut perm = std::fs::metadata(&out).unwrap().permissions();
    perm.set_mode(0o755);
    std::fs::set_permissions(&out, perm).unwrap();
    Command::new(&out)
        .output()
        .expect("run artifact")
        .status
        .code()
        .unwrap_or(-1)
}

#[test]
fn array_store_straight_line_runs_correctly() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped("array_store_run", "skip: release mindc not built");
        return;
    }
    // a[0] = 9; read it back -> 9 (the write is observed, not dropped).
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 3] = [1, 2, 3]; a[0] = 9; return a[0]; }"
        ),
        9
    );
    // a[1] = 9 -> 9 (non-zero slot).
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 3] = [1, 2, 3]; a[1] = 9; return a[1]; }"
        ),
        9
    );
    // two independent writes then sum -> 90 (both observed).
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 3] = [1, 2, 3]; a[0] = 40; a[1] = 50; return a[0] + a[1]; }"
        ),
        90
    );
    // const-literal `tensor<i64[N]>` store -> 9 (same value-semantic path).
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut t: tensor<i64[3]> = [1, 2, 3]; t[0] = 9; return t[0]; }"
        ),
        9
    );
    // write a[0], read the UNTOUCHED a[1] -> 2 (no aliasing bleed: the store
    // rebinds `a` but leaves other elements at their initializer value).
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 3] = [1, 2, 3]; a[0] = 9; return a[1]; }"
        ),
        2
    );
}

#[test]
fn array_store_in_loop_runs_correctly() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped("array_store_run", "skip: release mindc not built");
        return;
    }
    // for-loop body: the F2 region-exit rebind threads the mutated `[i64; 3]` as
    // a value-semantic tensor loop iter-arg, so the post-loop read observes every
    // write. `a[k] = k * 10` for k in 0..3 ⇒ a = [0, 10, 20] ⇒ a[2] == 20.
    // (Before the rebind this returned 0 — the silent miscompile this proves gone.)
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 3] = [0, 0, 0]; for k in 0..3 { a[k] = k * 10; } return a[2]; }"
        ),
        20
    );
    // while-loop body: same guarantee. a[k] = 7 for k in 0..3 ⇒ a[0] == 7.
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 3] = [0, 0, 0]; let mut k: i64 = 0; while k < 3 { a[k] = 7; k = k + 1; } return a[0]; }"
        ),
        7
    );
    // whole-array read after a for-loop fill: a[k] = k + 1 ⇒ a = [1, 2, 3] ⇒ sum 6.
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 3] = [0, 0, 0]; for k in 0..3 { a[k] = k + 1; } return a[0] + a[1] + a[2]; }"
        ),
        6
    );
    // NESTED loops: the tensor iter-arg threads through both loop levels.
    // a[i*2+j] = i*2+j over i,j in 0..2 ⇒ a = [0, 1, 2, 3] ⇒ sum 6.
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 4] = [0, 0, 0, 0]; for i in 0..2 { for j in 0..2 { a[i * 2 + j] = i * 2 + j; } } return a[0] + a[1] + a[2] + a[3]; }"
        ),
        6
    );
}

#[test]
fn array_store_in_branch_runs_correctly() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped("array_store_run", "skip: release mindc not built");
        return;
    }
    // if-taken store is observed: the mutated `[i64; 3]` is threaded as a
    // value-semantic `tensor<3xi64>` `^if_after` merge block-arg.
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 3] = [1, 2, 3]; if 1 == 1 { a[0] = 9; } return a[0]; }"
        ),
        9
    );
    // untouched sibling element is unchanged even when the branch is taken.
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 3] = [1, 2, 3]; if 1 == 1 { a[0] = 9; } return a[1]; }"
        ),
        2
    );
    // if NOT taken: the not-taken edge carries the pre-if tensor → original preserved.
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 3] = [1, 2, 3]; if 0 == 1 { a[0] = 9; } return a[0]; }"
        ),
        1
    );
    // if/else both store the SAME index → the merge phi selects the taken edge.
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 3] = [0, 0, 0]; if 1 == 1 { a[0] = 1; } else { a[0] = 2; } return a[0]; }"
        ),
        1
    );
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 3] = [0, 0, 0]; if 0 == 1 { a[0] = 1; } else { a[0] = 2; } return a[0]; }"
        ),
        2
    );
    // if/else store DIFFERENT indices → each element carries its branch's value.
    assert_eq!(
        build_and_run(
            &mindc,
            "fn main() -> i64 { let mut a: [i64; 3] = [0, 0, 0]; if 1 == 1 { a[1] = 5; } else { a[2] = 7; } return a[1]; }"
        ),
        5
    );
}

/// Two names for one array are two arrays: a store through one is never seen
/// through the other, wherever the array came from (a parameter, an earlier
/// `if`, a loop) and in whatever block the store stands. `main` gives the number
/// of the first wrong row, 0 when all are right.
const COPIES: &str = r#"
fn in_if(a: [i64; 2], c: i64) -> i64 {
    let mut w: [i64; 2] = a;
    if c > 0 { w[0] = 5; }
    return a[0] * 10 + w[0];
}
fn no_branch(a: [i64; 2]) -> i64 {
    let mut w: [i64; 2] = a;
    w[0] = 5;
    return a[0] * 10 + w[0];
}
fn in_while(a: [i64; 2], n: i64) -> i64 {
    let mut w: [i64; 2] = a;
    let mut i: i64 = 0;
    while i < n { w[i] = w[i] + 4; i = i + 1; }
    return a[0] * 100 + w[0] * 10 + w[1];
}
fn each_turn(a: [i64; 2]) -> i64 {
    let mut r: i64 = 0;
    for j in 0..2 {
        let mut w: [i64; 2] = a;
        if j == 0 { w[0] = 5; }
        r = r + w[0];
    }
    return r;
}
fn after_an_if(c: i64) -> i64 {
    let mut q: [i64; 2] = [1, 2];
    if c > 5 { q[0] = 7; }
    let mut w: [i64; 2] = q;
    if c > 0 { w[0] = 5; }
    return q[0] * 10 + w[0];
}
fn before_the_turn(n: i64) -> i64 {
    let mut w: [i64; 2] = [n, 2];
    let mut s: i64 = 0;
    let mut i: i64 = 0;
    while i < 3 {
        let old: [i64; 2] = w;
        if i < 2 { w[0] = w[0] + 1; }
        s = s * 10 + old[0];
        i = i + 1;
    }
    return s;
}
fn stores(a: [i64; 2], c: i64) -> i64 {
    if c > 0 { a[0] = a[0] + 8; }
    return a[0];
}
fn calls(q: [i64; 2], c: i64) -> i64 {
    let mut t: i64 = 0;
    if c > 0 { t = stores(q, c); }
    return q[0] * 10 + t;
}
fn same(a: [i64; 2]) -> [i64; 2] { return a; }
fn result() -> i64 {
    let q: [i64; 2] = [1, 2];
    let mut r: [i64; 2] = same(q);
    r[0] = 5;
    return q[0] * 10 + r[0];
}
fn literal() -> [i64; 2] { return [1, 2]; }
fn written_result() -> i64 {
    let mut a: [i64; 2] = literal();
    for i in 0..2 { a[i] = 5; }
    return a[0] * 10 + a[1];
}
fn kept_result() -> i64 {
    let mut a: [i64; 2] = literal();
    let b: [i64; 2] = literal();
    for i in 0..2 { a[i] = 5; }
    return a[0] * 1000 + a[1] * 100 + b[0] * 10 + b[1];
}
fn main() -> i64 {
    let q: [i64; 2] = [1, 2];
    if in_if(q, 1) != 15 { return 1; }
    if no_branch(q) != 15 { return 2; }
    if in_while(q, 2) != 156 { return 3; }
    if each_turn(q) != 6 { return 4; }
    if after_an_if(1) != 15 { return 5; }
    if before_the_turn(1) != 123 { return 6; }
    if calls(q, 1) != 19 { return 7; }
    if result() != 15 { return 8; }
    if q[0] != 1 { return 9; }
    if written_result() != 55 { return 10; }
    if kept_result() != 5512 { return 11; }
    return 0;
}
"#;

#[test]
fn a_store_through_one_name_of_an_array_is_not_seen_through_another() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped("array_store_run", "skip: release mindc not built");
        return;
    }
    assert_eq!(build_and_run(&mindc, COPIES), 0, "number of the wrong row");
    // The answer comes from the rows: with another right value the same program says so.
    let other = COPIES.replace("in_if(q, 1) != 15", "in_if(q, 1) != 55");
    assert_eq!(build_and_run(&mindc, &other), 1);
}
