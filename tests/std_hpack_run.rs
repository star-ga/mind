// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `std.hpack` length limits in executables built by `mindc build`.
//!
//! Each case builds a real project that imports the module, runs the
//! executable, and reads its exit code (42 = every check inside passed; any
//! other value names the check that failed, see the program text).
//!
//! The output record and the dynamic-table record hold each length in 16
//! bits, so `hpack_decode` must refuse a name or value longer than 65,535
//! bytes, and a table size update must not evict from an empty table.
//! No network, no file: every buffer is a heap block of the program.

#![cfg(all(
    target_os = "linux",
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
mod std_entropy_dns_support;

use std::time::Duration;
use std_entropy_dns_support::{build_exe, run};

/// Block writers: `put` one byte, an HPACK 7-bit-prefix string length,
/// and one literal field (first byte `kind`, new name of `nl` bytes 'a',
/// value of `vl` bytes 'b', no Huffman coding).
const HELPERS: &str = r#"import std.hpack;

fn put(p: i64, i: i64, b: i64) -> i64 {
    __mind_store_i8(p + i, b);
    i + 1
}

fn fill(p: i64, n: i64, b: i64) -> i64 {
    let mut i: i64 = 0;
    while i < n {
        __mind_store_i8(p + i, b);
        i = i + 1;
    }
    n
}

fn put_len(p: i64, i: i64, n: i64) -> i64 {
    if n < 127 {
        return put(p, i, n);
    }
    let mut j: i64 = put(p, i, 127);
    let mut m: i64 = n - 127;
    while m >= 128 {
        j = put(p, j, m % 128 + 128);
        m = m / 128;
    }
    put(p, j, m)
}

fn lit(p: i64, kind: i64, nl: i64, vl: i64) -> i64 {
    let mut i: i64 = put(p, 0, kind);
    i = put_len(p, i, nl);
    i = i + fill(p + i, nl, 97);
    i = put_len(p, i, vl);
    i + fill(p + i, vl, 98)
}

fn st_new(m: i64) -> i64 {
    let st: i64 = __mind_alloc(40 + m);
    hpack_dyn_init(st, m);
    st
}

fn st_same(st: i64, size: i64, count: i64, used: i64) -> i64 {
    if __mind_load_i64(st + 8) != size {
        return 0;
    }
    if __mind_load_i64(st + 16) != count {
        return 0;
    }
    if __mind_load_i64(st + 24) != used {
        return 0;
    }
    1
}
"#;

/// 10..14 = a control at or below the limit failed; 20..23 = a field of
/// 65,536 bytes was decoded (or changed the table) instead of refused.
const LIMIT_MAIN: &str = r#"
fn main() -> i64 {
    let m: i64 = 131072;
    let ocap: i64 = 200000;
    let out: i64 = __mind_alloc(ocap);
    let blk: i64 = __mind_alloc(140000);
    let mut n: i64 = lit(blk, 64, 1, 1);
    if hpack_decode(blk, n, st_new(4096), out, ocap) != 1 {
        return 10;
    }
    let st: i64 = st_new(m);
    n = lit(blk, 64, 1, 65535);
    if hpack_decode(blk, n, st, out, ocap) != 1 {
        return 11;
    }
    let vfield: i64 = __mind_load_i8(out + 3) | (__mind_load_i8(out + 4) << 8);
    if vfield != 65535 {
        return 12;
    }
    if st_same(st, 65568, 1, 65540) != 1 {
        return 13;
    }
    let t: i64 = st_new(m);
    n = lit(blk, 64, 1, 65536);
    if hpack_decode(blk, n, t, out, ocap) != 0 - 1 {
        return 20;
    }
    if st_same(t, 0, 0, 0) != 1 {
        return 21;
    }
    n = lit(blk, 0, 1, 65536);
    if hpack_decode(blk, n, st_new(m), out, ocap) != 0 - 1 {
        return 22;
    }
    n = lit(blk, 64, 65536, 1);
    if hpack_decode(blk, n, st_new(m), out, ocap) != 0 - 1 {
        return 23;
    }
    __mind_store_i8(blk, 32);
    if hpack_decode(blk, 1, t, out, ocap) != 0 {
        return 14;
    }
    return 42;
}
"#;

/// A table whose size is above zero but holds no entry is damaged: a size
/// update must fail closed and leave the arena offset at 0. 30 = the size
/// update did not fail; 31 = it moved the arena offset or the count.
const DAMAGED_MAIN: &str = r#"
fn main() -> i64 {
    let st: i64 = st_new(4096);
    __mind_store_i64(st + 8, 100);
    let out: i64 = __mind_alloc(64);
    let blk: i64 = __mind_alloc(8);
    __mind_store_i8(blk, 32);
    let rc: i64 = hpack_decode(blk, 1, st, out, 64);
    if __mind_load_i64(st + 24) != 0 {
        return 31;
    }
    if __mind_load_i64(st + 16) != 0 {
        return 31;
    }
    if rc != 0 - 1 {
        return 30;
    }
    return 42;
}
"#;

fn build_and_run(target: &str, main: &str) -> Option<i32> {
    let src = format!("{HELPERS}{main}");
    let exe = build_exe(target, &src)?;
    let (code, _) = run(&exe, None, Duration::from_secs(60));
    Some(code)
}

#[test]
fn hpack_refuses_name_or_value_over_16_bits() {
    let Some(code) = build_and_run("std_hpack_run_limit", LIMIT_MAIN) else {
        return;
    };
    assert_eq!(code, 42, "std.hpack length limit check {code} failed");
}

#[test]
fn hpack_size_update_on_damaged_table_fails_closed() {
    let Some(code) = build_and_run("std_hpack_run_damaged", DAMAGED_MAIN) else {
        return;
    };
    assert_eq!(code, 42, "std.hpack damaged table check {code} failed");
}
