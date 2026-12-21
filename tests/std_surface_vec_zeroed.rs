// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `std/vec.mind` zeroed-allocation primitive tests (issue #204) and the
//! allocation traps of `runtime-support/`.
//!
//! Verifies:
//!  1. `std/vec.mind` parses and lowers to IR with `vec_zeroed` in the API.
//!  2. MLIR functional (gated on `mlir-build` + Unix): compile to a `.so`
//!     and exercise `vec_zeroed` through the real allocator — every slot of
//!     a freshly-zeroed buffer reads back as 0, a written sentinel survives,
//!     and a non-positive count returns the addr-0 (no-alloc) handle. The
//!     six overflow and over-cap counts trap with exit 70 on both the
//!     `--emit-shared` path and the MLIR build path.
//!  3. The runtime C (Unix, no feature needed): forged records trap with
//!     exit 70, and on Linux an allocator that returns NULL at each caller
//!     site traps with exit 70. Each check has a mutant that turns a leg red.
//!
//! This file tests the std TEXT of `vec_zeroed` (the raw address); the record
//! form that `mindc build` and `mindc test` give is `tests/fixtures/vec_t/table.tsv`.
//!
//! Gate: `cargo test --features "std-surface cross-module-imports mlir-build"
//!                   --test std_surface_vec_zeroed`
//! The C probes alone: `cargo test --no-default-features --test std_surface_vec_zeroed`

mod common;

use libmind::eval;
#[cfg(feature = "std-surface")]
use libmind::eval::lower::lower_to_ir;
#[cfg(feature = "std-surface")]
use libmind::ir::Instr;
use libmind::parser;

#[cfg(feature = "std-surface")]
const VEC_SRC: &str = include_str!("../std/vec.mind");

const TRAP_INPUTS: &[(i64, &str)] = &[
    (0x1000_0000_0000_0001, "0x1000000000000001"),
    (0x2000_0000_0000_0001, "0x2000000000000001"),
    (0x4000_0000_0000_0001, "0x4000000000000001"),
    (0x6000_0000_0000_0001, "0x6000000000000001"),
    (0x0FFF_FFFF_FFFF_FFFF, "0x0FFFFFFFFFFFFFFF"),
    // The 2^40 count needs the address-space cap that only Linux enforces; with
    // no cap it would zero-fill 8 TiB.
    #[cfg(target_os = "linux")]
    (1i64 << 40, "2^40"),
];

const OVERFLOW_INPUTS: &[i64] = &[
    0x1000_0000_0000_0001,
    0x2000_0000_0000_0001,
    0x4000_0000_0000_0001,
    0x6000_0000_0000_0001,
];

#[cfg(feature = "std-surface")]
fn fndef_names(instrs: &[Instr]) -> Vec<String> {
    let mut out = Vec::new();
    for instr in instrs {
        if let Instr::FnDef { name, .. } = instr {
            out.push(name.clone());
        }
    }
    out
}

#[cfg(feature = "std-surface")]
#[test]
fn vec_zeroed_parses_and_lowers() {
    let module = parser::parse(VEC_SRC).expect("std/vec.mind must parse cleanly");
    let ir = lower_to_ir(&module).expect("lowering");
    let names = fndef_names(&ir.instrs);
    assert!(
        names.iter().any(|n| n == "vec_zeroed"),
        "std.vec must define `vec_zeroed`; found {names:?}"
    );
}

#[test]
fn evaluator_vec_zeroed_reports_size_overflow_and_preserves_nonpositive_zero() {
    eval::interp_mem::reset();
    for &nonpos in &[0i64, -1i64] {
        let m = parser::parse(&format!("__mind_vec_zeroed({nonpos})")).unwrap();
        assert_eq!(eval::eval_module(&m).unwrap(), 0);
    }
    for &n in OVERFLOW_INPUTS {
        let m = parser::parse(&format!("__mind_vec_zeroed({n})")).unwrap();
        let err = eval::eval_module(&m).expect_err("overflow count must fail in evaluator");
        let msg = format!("{err}");
        assert!(
            msg.contains("size overflow"),
            "expected size overflow error for {n:#x}, got: {msg}"
        );
    }
}

#[cfg(all(unix, feature = "std-surface"))]
#[test]
fn native_lane_refuses_vec_zeroed_with_lane_call_unknown() {
    let mindc = common::mindc_bin();
    assert!(mindc.exists(), "mindc binary must exist");
    let tmp = tempfile::tempdir().expect("tempdir");
    let src = tmp.path().join("nat_vec_zeroed.mind");
    let bin = tmp.path().join("nat_vec_zeroed.bin");
    std::fs::write(
        &src,
        "import std.vec;\nfn main() -> i64 { return vec_zeroed(0x2000000000000001); }\n",
    )
    .expect("write src");
    let out = std::process::Command::new(&mindc)
        .args([
            "build",
            "--backend",
            "native",
            "--out",
            bin.to_str().unwrap(),
            src.to_str().unwrap(),
        ])
        .output()
        .expect("run mindc build --backend native");
    assert_eq!(
        out.status.code(),
        Some(3),
        "native lane must refuse vec_zeroed with rc 3"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("lane.call.unknown"),
        "expected lane.call.unknown in stderr, got: {stderr}"
    );
    assert!(!bin.exists(), "refused native build must write no artifact");
}

#[cfg(unix)]
#[path = "std_surface_vec_zeroed/c_runtime_probe.rs"]
mod c_runtime_probe;

#[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
#[path = "std_surface_vec_zeroed/mlir_functional.rs"]
mod mlir_functional;
