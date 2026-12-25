// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The compiled-artifact legs: `vec_zeroed` through the real allocator on the
//! `--emit-shared` and MLIR build paths.

use super::TRAP_INPUTS;
use super::c_runtime_probe::{Ended, run};
use super::common::mindc_bin;
use std::path::{Path, PathBuf};
use std::process::Command;

// mindc_bin() provided by tests/common (CARGO_BIN_EXE_mindc — staleness-free)

#[test]
fn vec_zeroed_zero_fill_via_compiled_so() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "std_surface_vec_zeroed",
            "vec_zeroed: mindc not found; skipping",
        );
        return;
    }

    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("std_surface_vec_zeroed");
    std::fs::create_dir_all(&out_dir).expect("create output dir");

    let so_path = out_dir.join(format!("libvec_{}.so", std::process::id()));
    let src_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("std")
        .join("vec.mind");

    let compile_out = Command::new(&mindc)
        .args([
            src_path.to_str().unwrap(),
            "--emit-shared",
            so_path.to_str().unwrap(),
        ])
        .output()
        .expect("run mindc");
    if !crate::common::gate::compiled("std_surface_vec_zeroed", &compile_out) {
        return;
    }

    unsafe {
        let lib = libloading::Library::new(&so_path).expect("dlopen libvec.so");
        type I1 = unsafe extern "C" fn(i64) -> i64;
        type Load = unsafe extern "C" fn(i64) -> i64;
        type Store = unsafe extern "C" fn(i64, i64) -> i64;

        let vec_zeroed = lib.get::<I1>(b"vec_zeroed\0").unwrap();
        let load_i64 = lib.get::<Load>(b"__mind_load_i64\0").unwrap();
        let store_i64 = lib.get::<Store>(b"__mind_store_i64\0").unwrap();

        // A 4-element zeroed buffer: base is non-zero and every slot is 0.
        let base = vec_zeroed(4);
        assert!(base != 0, "vec_zeroed(4) must allocate");
        for i in 0..4 {
            assert_eq!(
                load_i64(base + i * 8),
                0,
                "slot {i} of a freshly-zeroed vec must read 0"
            );
        }

        // A written sentinel survives; its neighbours stay zero.
        store_i64(base + 8, 99);
        assert_eq!(load_i64(base), 0, "slot 0 unchanged");
        assert_eq!(load_i64(base + 8), 99, "sentinel written");
        assert_eq!(load_i64(base + 2 * 8), 0, "slot 2 still zero");
        assert_eq!(load_i64(base + 3 * 8), 0, "slot 3 still zero");

        // Non-positive count is the addr-0 (no-alloc) handle.
        assert_eq!(vec_zeroed(0), 0, "vec_zeroed(0) allocates nothing");
        assert_eq!(vec_zeroed(-1), 0, "vec_zeroed(-1) allocates nothing");
        assert_eq!(vec_zeroed(-3), 0, "vec_zeroed(-3) allocates nothing");
    }

    // Path 2: test `vec_zeroed(n)` through the compiled `std/vec.mind` `--emit-shared` .so
    // in a child process for all 6 trap inputs.
    let tmp = tempfile::tempdir().expect("tempdir");
    let driver_c = tmp.path().join("so_driver.c");
    let driver_bin = tmp.path().join("so_driver");
    std::fs::write(
        &driver_c,
        r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/resource.h>
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    struct rlimit rl = { (rlim_t)256 << 20, (rlim_t)256 << 20 };
    setrlimit(RLIMIT_AS, &rl);
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) return 3;
    int64_t (*fn)(int64_t) = (int64_t (*)(int64_t))dlsym(h, "vec_zeroed");
    if (!fn) return 4;
    int64_t n = strtoll(argv[2], NULL, 0);
    int64_t r = fn(n);
    return r == 0 ? 0 : 1;
}
"#,
    )
    .expect("write so_driver.c");
    let clang = which::which("clang").expect("clang");
    let st = Command::new(&clang)
        .args([
            "-O2",
            driver_c.to_str().unwrap(),
            "-ldl",
            "-o",
            driver_bin.to_str().unwrap(),
        ])
        .status()
        .expect("compile so_driver");
    assert!(st.success(), "compile so_driver failed");

    for &nonpos in &[0i64, -1i64] {
        let got = run(
            &driver_bin,
            &[so_path.to_str().unwrap(), &format!("{nonpos}")],
        );
        assert_eq!(
            got,
            Ended::Code(0),
            "Path 2 (--emit-shared) vec_zeroed({nonpos}) must return 0"
        );
    }

    for &(n, label) in TRAP_INPUTS {
        let got = run(&driver_bin, &[so_path.to_str().unwrap(), &format!("{n}")]);
        assert_eq!(
            got,
            Ended::Code(70),
            "Path 2 (--emit-shared) vec_zeroed({label}) expected exit 70"
        );
    }

    // Path 1: MLIR build calling `__mind_vec_zeroed` directly.
    let mlir_edges_src = tmp.path().join("mlir_edges.mind");
    let mlir_edges_bin = tmp.path().join("mlir_edges.bin");
    std::fs::write(
        &mlir_edges_src,
        "fn main() -> i64 {\n    if __mind_vec_zeroed(0) != 0 { return 1; }\n    if __mind_vec_zeroed(0 - 1) != 0 { return 2; }\n    return 0;\n}\n",
    )
    .expect("write mlir_edges.mind");
    let b_edges = Command::new(&mindc)
        .args([
            "build",
            "--backend",
            "mlir",
            "--out",
            mlir_edges_bin.to_str().unwrap(),
            mlir_edges_src.to_str().unwrap(),
        ])
        .output()
        .expect("build mlir_edges");
    assert!(
        b_edges.status.success(),
        "build mlir_edges failed:\n{}",
        String::from_utf8_lossy(&b_edges.stderr)
    );
    let r_edges = Command::new(&mlir_edges_bin)
        .output()
        .expect("run mlir_edges");
    assert_eq!(r_edges.status.code(), Some(0), "Path 1 edges must exit 0");

    for &(n, label) in TRAP_INPUTS {
        let safe_name = label.replace(['^', 'x'], "_");
        let m_src = tmp.path().join(format!("p1_{safe_name}.mind"));
        let m_bin = tmp.path().join(format!("p1_{safe_name}.bin"));
        std::fs::write(
            &m_src,
            format!(
                "fn main() -> i64 {{\n    let n: i64 = {n};\n    let b: i64 = __mind_vec_zeroed(n);\n    if b == 0 {{ return 99; }}\n    return 0;\n}}\n"
            ),
        )
        .expect("write p1 src");
        let b_out = Command::new(&mindc)
            .args([
                "build",
                "--backend",
                "mlir",
                "--out",
                m_bin.to_str().unwrap(),
                m_src.to_str().unwrap(),
            ])
            .output()
            .expect("build p1");
        assert!(
            b_out.status.success(),
            "Path 1 build failed for {label}:\n{}",
            String::from_utf8_lossy(&b_out.stderr)
        );
        let ulimited = format!("ulimit -v 262144 && exec '{}'", m_bin.display());
        let got = run(Path::new("bash"), &["-c", &ulimited]);
        assert_eq!(
            got,
            Ended::Code(70),
            "Path 1 (MLIR build) __mind_vec_zeroed({label}) expected exit 70"
        );
    }
}

/// Build and run `tests/cleared_memory_kat.mind`: every way to get a new block
/// gives zeroed memory. On glibc a second run fills each block with a nonzero
/// byte inside malloc and free, so an uncleared one cannot be zero by chance.
/// The second build has the buffer checks of a hardened clang: they stop the
/// program when the runtime clears more than the size that it asked for.
#[test]
fn new_memory_is_zero_for_every_allocator() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let src = tmp.path().join("kat.mind");
    let kat = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cleared_memory_kat.mind");
    std::fs::copy(&kat, &src).expect("copy cleared_memory_kat.mind");
    // Case 1 is the control: it finds the one byte that it wrote.
    let want: String = (1..=24)
        .map(|case| format!("{}\n", case * 1000 + i64::from(case == 1)))
        .collect();
    for (name, clang_adds) in [("plain", ""), ("hardened", "#+-D_FORTIFY_SOURCE=3")] {
        let bin = tmp.path().join(format!("{name}.bin"));
        let out = Command::new(mindc_bin())
            .env("CCC_OVERRIDE_OPTIONS", clang_adds)
            .env("MINDC_RUNTIME_OBJ_CACHE", "0")
            .args(["build", "--backend", "mlir", "--out"])
            .arg(&bin)
            .arg(&src)
            .output()
            .expect("build cleared_memory_kat");
        if !crate::common::gate::compiled("std_surface_vec_zeroed", &out) {
            return;
        }
        for tunables in ["", "glibc.malloc.perturb=170"] {
            let run = Command::new(&bin)
                .env("GLIBC_TUNABLES", tunables)
                .output()
                .expect("run cleared_memory_kat");
            assert_eq!(run.status.code(), Some(0), "{name}, `{tunables}`: exit");
            assert_eq!(
                String::from_utf8_lossy(&run.stdout),
                want,
                "{name}, `{tunables}`: 1000 x case + count of nonzero bytes"
            );
        }
    }
}
