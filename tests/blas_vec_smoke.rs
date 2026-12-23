// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Part of the MIND project (Machine Intelligence Native Design).

//! RFC 0006 Track B (increment 1) — native MLIR vector-dialect smoke
//! harness for `__mind_blas_dot_f32_v`.
//!
//! Unlike `blas_smoke.rs` (which clang-compiles the runtime-support C
//! bridge for Track A), this harness drives the *thesis-pure* path: it
//! invokes the `mindc` binary on a `.mind` source that calls the
//! `__mind_blas_dot_f32_v` intrinsic, which lowers to a `vector.load` /
//! `vector.fma` / `vector.reduction <add>` reduction loop *inside mindc*
//! — no runtime-support C shim, no `-fPIC` object, no external symbol.
//! `mlir-opt`'s `convert-vector-to-llvm` legalises the vector ops to the
//! host SIMD width.
//!
//! Numerical contract (mirrors std/blas.mind and Track A's AVX2 path):
//!   * f32: within 1e-4 relative of an f64-accumulating oracle on
//!     1024- and 1,000,000-element vectors (the tree-shaped pairwise
//!     `vector.reduction` reorders summation exactly like AVX2).
//!   * sub-lane lengths (< 8) take the pure scalar-tail path and are
//!     byte-identical to a sequential scalar reference.
//!
//! Gated: `cargo test --features "mlir-build std-surface
//!         cross-module-imports" --test blas_vec_smoke`.
//!
//! Self-skips on Windows to match `blas_smoke.rs` (the mind-blas
//! Windows-MSVC C-shim port is a tracked follow-on; the native vector
//! path is exercised fully on Linux/macOS).

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]
#![cfg(not(windows))]

mod common;
use common::mindc_bin;

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use libloading::{Library, Symbol};

/// Direct-intrinsic source: the working Track B codegen entry point.
/// The `Instr::Call` for `__mind_blas_dot_f32_v` is intercepted by the
/// MLIR lowering and emitted as a native `vector`-dialect reduction loop
/// (no `func.call`, no external symbol).
const SRC: &str = r#"
pub fn dotv(a: i64, b: i64, n: i64) -> i64 {
    __mind_blas_dot_f32_v(a, b, n)
}
"#;

type DotFn = unsafe extern "C" fn(i64, i64, i64) -> i64;

// mindc_bin() provided by tests/common (CARGO_BIN_EXE_mindc — staleness-free)

/// Compile SRC to a temporary `.so` via the native vector-dialect path,
/// **exactly once** for the whole test binary (the `OnceLock` makes the
/// three tests share one build + one `.so` so they never race the temp-
/// file write/dlopen when `cargo test` runs them on parallel threads —
/// an intermittent "file too short" dlopen failure otherwise surfaces
/// under machine load).
///
/// Returns `None` if the MLIR toolchain (`mlir-opt` / `mlir-translate` /
/// `clang`) is not on PATH, in which case the test self-skips — building
/// mindc already needs clang, but the toolchain may be shadowed in some
/// CI sandboxes and the gated suite must not hard-fail there.
fn build_vec_so() -> Option<&'static PathBuf> {
    static SO: OnceLock<Option<PathBuf>> = OnceLock::new();
    SO.get_or_init(|| {
        for tool in ["mlir-opt", "mlir-translate", "clang"] {
            if which::which(tool).is_err() {
                crate::common::gate::skipped(
                    "blas_vec_smoke",
                    &format!("blas_vec_smoke: {tool} not on PATH; skipping"),
                );
                return None;
            }
        }

        let dir = crate::common::scratch_dir("blas_vec_smoke");
        let src_path = dir.join("mind_blas_vec_smoke.mind");
        let so_path = dir.join("mind_blas_vec_smoke.so");
        std::fs::write(&src_path, SRC).expect("write test .mind source");

        let status = Command::new(mindc_bin())
            .args([
                src_path.to_str().unwrap(),
                "--emit-shared",
                so_path.to_str().unwrap(),
            ])
            .status()
            .expect("spawn mindc");
        assert!(
            status.success(),
            "mindc --emit-shared failed for the Track B vector source"
        );
        Some(so_path)
    })
    .as_ref()
}

fn f32_from_packed(bits_i64: i64) -> f32 {
    f32::from_bits((bits_i64 as u64) as u32)
}

/// Deterministic LCG — identical construction to `blas_smoke.rs` so the
/// two harnesses exercise the same numeric distribution.
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 16) as u32
    }
    fn next_f32_unit(&mut self) -> f32 {
        ((self.next_u32() as f32) / (u32::MAX as f32)) * 2.0 - 1.0
    }
}

fn make_pair(len: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut g = Lcg::new(seed);
    let a: Vec<f32> = (0..len).map(|_| g.next_f32_unit()).collect();
    let b: Vec<f32> = (0..len).map(|_| g.next_f32_unit()).collect();
    (a, b)
}

/// f64-accumulating oracle — the true mathematical sum, the same
/// reference `blas_smoke.rs` uses to bound the AVX2 reduction-reorder
/// error.
fn ref_dot_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut acc = 0.0_f64;
    for i in 0..a.len() {
        acc += (a[i] as f64) * (b[i] as f64);
    }
    acc
}

/// f32 sequential oracle — byte-identical to the scalar-tail path for
/// sub-lane lengths (no SIMD lanes engaged).
fn ref_dot_f32_seq(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

fn call_dotv(lib: &Library, a: &[f32], b: &[f32]) -> i64 {
    unsafe {
        let f: Symbol<DotFn> = lib
            .get(b"dotv\0")
            .expect("symbol dotv missing from Track B .so");
        f(a.as_ptr() as i64, b.as_ptr() as i64, a.len() as i64)
    }
}

#[test]
fn vec_dot_f32_within_1e4_rel_of_f64_oracle() {
    let Some(so) = build_vec_so() else {
        return;
    };
    let lib = unsafe { Library::new(so).expect("dlopen Track B .so") };

    // 1024 and 1,000,000 elements — the RFC-mandated equivalence sizes.
    for &len in &[1024usize, 1_000_000] {
        let (a, b) = make_pair(len, 0xDEAD_BEEF + len as u64);
        let got = f32_from_packed(call_dotv(&lib, &a, &b)) as f64;
        let truth = ref_dot_f64(&a, &b);
        let rel = (got - truth).abs() / truth.abs().max(1e-30);
        assert!(
            rel < 1e-4,
            "len={len}: native vector dot_f32 must be within 1e-4 relative \
             of the f64 oracle (substrate-accuracy floor); \
             rel={rel:e} got={got} truth={truth}"
        );
    }
}

#[test]
fn vec_dot_f32_byte_identical_to_scalar_below_one_lane_group() {
    // Lengths below the 8-lane SIMD width take the pure scalar-tail
    // path; the result is byte-identical to a sequential scalar sum.
    let Some(so) = build_vec_so() else {
        return;
    };
    let lib = unsafe { Library::new(so).expect("dlopen Track B .so") };

    for &len in &[0usize, 1, 2, 7] {
        let (a, b) = make_pair(len, 0x1234_5678 + len as u64);
        let got_bits = (call_dotv(&lib, &a, &b) as u64) as u32;
        let ref_bits = ref_dot_f32_seq(&a, &b).to_bits();
        assert_eq!(
            got_bits, ref_bits,
            "len={len}: sub-lane scalar-tail path must be byte-identical \
             to the sequential scalar reference"
        );
    }
}

#[test]
fn vec_dot_f32_handles_ragged_lengths() {
    // Lengths straddling lane-group boundaries exercise the
    // main-loop / scalar-tail split. All must stay within tolerance.
    let Some(so) = build_vec_so() else {
        return;
    };
    let lib = unsafe { Library::new(so).expect("dlopen Track B .so") };

    for &len in &[8usize, 9, 15, 16, 17, 31, 32, 33, 4096, 65537] {
        let (a, b) = make_pair(len, 0xBEEF_CAFE + len as u64);
        let got = f32_from_packed(call_dotv(&lib, &a, &b)) as f64;
        let truth = ref_dot_f64(&a, &b);
        let rel = (got - truth).abs() / truth.abs().max(1e-30);
        assert!(
            rel < 1e-4,
            "len={len}: ragged-length vector dot_f32 rel={rel:e} \
             got={got} truth={truth}"
        );
    }
}

// ── Every `_v` kernel against a wide scalar reference ──────────────────────

/// All kernels that the compiler emits in place, one exported function each.
const SRC_ALL: &str = r#"
pub fn dot_f32(a: i64, b: i64, n: i64) -> i64 { __mind_blas_dot_f32_v(a, b, n) }
pub fn l1_f32(a: i64, b: i64, n: i64) -> i64 { __mind_blas_dot_l1_f32_v(a, b, n) }
pub fn linf_f32(a: i64, b: i64, n: i64) -> i64 { __mind_blas_dot_linf_f32_v(a, b, n) }
pub fn dot_q16(a: i64, b: i64, n: i64) -> i64 { __mind_blas_dot_q16_v(a, b, n) }
pub fn l1_q16(a: i64, b: i64, n: i64) -> i64 { __mind_blas_dot_l1_q16_v(a, b, n) }
pub fn dot_i16(a: i64, b: i64, n: i64) -> i64 { __mind_blas_dot_i16_v(a, b, n) }
pub fn mv_f32(w: i64, x: i64, y: i64, r: i64, c: i64) -> i64 { __mind_blas_matmul_rmajor_f32_v(w, x, y, r, c) }
pub fn mv_q16(w: i64, x: i64, y: i64, r: i64, c: i64) -> i64 { __mind_blas_matmul_rmajor_q16_v(w, x, y, r, c) }
pub fn mv_i16(w: i64, x: i64, y: i64, r: i64, c: i64) -> i64 { __mind_blas_matmul_rmajor_i16_v(w, x, y, r, c) }
pub fn mv_q16_mt(w: i64, x: i64, y: i64, r: i64, c: i64) -> i64 { __mind_blas_gemv_q16_mt(w, x, y, r, c) }
pub fn mm_q16(a: i64, b: i64, c: i64, m: i64, k: i64, n: i64) -> i64 { __mind_blas_matmul_mm_q16_v(a, b, c, m, k, n) }
pub fn mm_q16_mt(a: i64, b: i64, c: i64, m: i64, k: i64, n: i64) -> i64 { __mind_blas_matmul_mm_q16_mt_v(a, b, c, m, k, n) }
pub fn mm_i8(a: i64, b: i64, c: i64, m: i64, k: i64, n: i64) -> i64 { __mind_blas_matmul_mm_i8_v(a, b, c, m, k, n) }
pub fn mm_i8_mt(a: i64, b: i64, c: i64, m: i64, k: i64, n: i64) -> i64 { __mind_blas_matmul_mm_i8_mt_v(a, b, c, m, k, n) }
"#;

type MmFn = unsafe extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64;
type MvFn = unsafe extern "C" fn(i64, i64, i64, i64, i64) -> i64;

/// The library of `SRC_ALL`, once per int-dot rung that this host can run.
fn all_kernels() -> &'static [PathBuf] {
    static SO: OnceLock<Vec<PathBuf>> = OnceLock::new();
    SO.get_or_init(|| {
        if build_vec_so().is_none() {
            return Vec::new(); // build_vec_so reported the missing tool
        }
        let mut rungs = vec!["default"];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512vnni") {
            rungs.push("vnni");
        }
        let dir = common::scratch_dir("blas_vec_smoke");
        let src = dir.join("all_kernels.mind");
        std::fs::write(&src, SRC_ALL).expect("write the kernel source");
        let build = |rung: &&str| {
            let so = dir.join(format!("all_kernels_{rung}.so"));
            let mut cmd = Command::new(mindc_bin());
            cmd.arg(&src).arg("--emit-shared").arg(&so);
            match *rung {
                "vnni" => cmd.env("MIND_INTDOT", "vnni"),
                _ => cmd.env_remove("MIND_INTDOT"),
            };
            assert!(cmd.status().expect("spawn mindc").success(), "rung {rung}");
            so
        };
        rungs.iter().map(build).collect()
    })
}

/// Integer inputs of the full range of a width, with its edges.
fn full_range(len: usize, seed: u64, bits: u32) -> Vec<i64> {
    let (lo, hi) = (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1);
    let edges = [lo, lo + 1, -1, 0, 1, hi];
    let mut g = Lcg::new(seed);
    let mut next = || {
        let (r, s) = (g.next_u32(), g.next_u32());
        let wide = (((r as u64) << 16) ^ s as u64) as i64;
        if r % 4 == 0 {
            edges[(s % 6) as usize]
        } else {
            (wide << (64 - bits)) >> (64 - bits)
        }
    };
    (0..len).map(|_| next()).collect()
}

/// `C = A * B` (m x k times k x n) in i128, low 32 bits; `shift` 16 is Q16.16.
fn ref_mm(a: &[i64], b: &[i64], [m, k, n]: [usize; 3], shift: u32) -> Vec<i32> {
    let term = |i: usize, j: usize, p: usize| ((a[i * k + p] * b[p * n + j]) >> shift) as i128;
    let cell = |c: usize| (0..k).map(|p| term(c / n, c % n, p)).sum::<i128>() as i32;
    (0..m * n).map(cell).collect()
}

fn narrow<T: TryFrom<i64>>(v: &[i64]) -> Vec<T> {
    v.iter()
        .map(|&x| T::try_from(x).ok().expect("in range"))
        .collect()
}

fn dot(lib: &Library, name: &str, a: i64, b: i64, n: i64) -> i64 {
    let f: Symbol<DotFn> = unsafe { lib.get(name.as_bytes()) }.expect(name);
    unsafe { f(a, b, n) }
}

fn mv(lib: &Library, name: &str, w: i64, x: i64, rows: usize, cols: usize) -> Vec<i32> {
    let f: Symbol<MvFn> = unsafe { lib.get(name.as_bytes()) }.expect(name);
    let mut y = vec![0x5a5a_5a5a_i32; rows];
    let rc = unsafe { f(w, x, y.as_mut_ptr() as i64, rows as i64, cols as i64) };
    assert_eq!(rc, 0, "{name}");
    y
}

fn mm(lib: &Library, name: &str, a: i64, b: i64, [m, k, n]: [usize; 3]) -> Vec<i32> {
    let f: Symbol<MmFn> = unsafe { lib.get(name.as_bytes()) }.expect(name);
    let mut c = vec![0x5a5a_5a5a_i32; m * n];
    let rc = unsafe { f(a, b, c.as_mut_ptr() as i64, m as i64, k as i64, n as i64) };
    assert_eq!(rc, 0, "{name}");
    c
}

fn addr<T>(v: &[T]) -> i64 {
    v.as_ptr() as i64
}

#[test]
fn integer_kernels_match_the_wide_reference_over_the_full_range() {
    for so in all_kernels() {
        let lib = unsafe { Library::new(so).expect("dlopen") };
        for len in (0..=40usize).chain(1000..=1040) {
            let (a, b) = (
                full_range(len, len as u64, 32),
                full_range(len, 77 + len as u64, 32),
            );
            let (a32, b32) = (narrow::<i32>(&a), narrow::<i32>(&b));
            let (pa, pb, n) = (addr(&a32), addr(&b32), len as i64);
            let want = ref_mm(&a, &b, [1, len, 1], 16)[0] as i64;
            assert_eq!(dot(&lib, "dot_q16", pa, pb, n), want, "dot_q16 len={len}");
            let l1 = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum::<i64>() as i32 as i64;
            assert_eq!(dot(&lib, "l1_q16", pa, pb, n), l1, "l1_q16 len={len}");
            let (a, b) = (
                full_range(len, 5 + len as u64, 16),
                full_range(len, 9 + len as u64, 16),
            );
            let (a16, b16) = (narrow::<i16>(&a), narrow::<i16>(&b));
            let want = ref_mm(&a, &b, [1, len, 1], 0)[0] as i64;
            assert_eq!(
                dot(&lib, "dot_i16", addr(&a16), addr(&b16), n),
                want,
                "dot_i16 len={len}"
            );
        }
        // One pair of lowest values is 2^31: the sum of a pairwise multiply.
        let low = vec![i16::MIN; 1040];
        let want = (1040i64 << 30) as i32 as i64;
        assert_eq!(
            dot(&lib, "dot_i16", addr(&low), addr(&low), 1040),
            want,
            "dot_i16 lowest"
        );
        for (rows, cols) in (1..=13usize).flat_map(|r| [0, 1, 7, 16, 33, 40, 1027].map(|c| (r, c)))
        {
            let shape = [rows, cols, 1];
            for (bits, shift, names) in [
                (32, 16, vec!["mv_q16", "mv_q16_mt"]),
                (16, 0, vec!["mv_i16"]),
            ] {
                let (w, x) = (full_range(rows * cols, 3, bits), full_range(cols, 4, bits));
                let want = ref_mm(&w, &x, shape, shift);
                for name in names {
                    let got = if bits == 32 {
                        mv(
                            &lib,
                            name,
                            addr(&narrow::<i32>(&w)),
                            addr(&narrow::<i32>(&x)),
                            rows,
                            cols,
                        )
                    } else {
                        mv(
                            &lib,
                            name,
                            addr(&narrow::<i16>(&w)),
                            addr(&narrow::<i16>(&x)),
                            rows,
                            cols,
                        )
                    };
                    assert_eq!(got, want, "{name} {rows}x{cols}");
                }
            }
        }
        // K = 300 takes the blocked arm of Q16.16, K = 1027 more than one int8 K block.
        for shape in [
            [1, 1, 1],
            [5, 3, 7],
            [9, 17, 33],
            [13, 300, 17],
            [66, 40, 35],
            [6, 1027, 40],
        ] {
            let [m, k, n] = shape;
            let (a, b) = (full_range(m * k, 21, 32), full_range(k * n, 22, 32));
            let (want, a32, b32) = (
                ref_mm(&a, &b, shape, 16),
                narrow::<i32>(&a),
                narrow::<i32>(&b),
            );
            for name in ["mm_q16", "mm_q16_mt"] {
                assert_eq!(
                    mm(&lib, name, addr(&a32), addr(&b32), shape),
                    want,
                    "{name} {shape:?}"
                );
            }
            let (a, b) = (full_range(m * k, 23, 8), full_range(k * n, 24, 8));
            let (want, a8, b8) = (ref_mm(&a, &b, shape, 0), narrow::<i8>(&a), narrow::<i8>(&b));
            for name in ["mm_i8", "mm_i8_mt"] {
                assert_eq!(
                    mm(&lib, name, addr(&a8), addr(&b8), shape),
                    want,
                    "{name} {shape:?}"
                );
            }
        }
    }
}

/// The strict schedule of the f32 sums: 8 lanes, a left fold, then the tail.
fn ref_sum_f32(terms: &[f32]) -> f32 {
    let main = terms.len() / 8 * 8;
    let mut lanes = [0.0_f32; 8];
    for (i, t) in terms[..main].iter().enumerate() {
        lanes[i % 8] += t;
    }
    let head = lanes[1..].iter().fold(lanes[0], |s, x| s + x);
    terms[main..].iter().fold(head, |s, x| s + x)
}

/// The bits of an f32 result, where every NaN is 0x7fc00000.
fn canon(v: f32) -> i64 {
    (if v.is_nan() { 0x7fc0_0000 } else { v.to_bits() }) as i64
}

#[test]
fn f32_kernels_give_one_nan_and_the_strict_sum() {
    for so in all_kernels() {
        let lib = unsafe { Library::new(so).expect("dlopen") };
        for (round, len) in
            (0..12u64).flat_map(|r| (0..=40).chain(1000..=1040).map(move |l| (r, l)))
        {
            let (mut a, mut b) = make_pair(len, round * 7919 + len as u64);
            let mut g = Lcg::new(round * 104_729 + len as u64);
            for _ in 0..(round % 4) * u64::from(len > 0) {
                let (r, at) = (g.next_u32(), g.next_u32() as usize % len);
                // Infinity, or a NaN with any sign and payload.
                [&mut a, &mut b][r as usize / 2 % 2][at] =
                    f32::from_bits(0x7f80_0000 | (r * (r % 2)));
            }
            let products: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
            let gaps: Vec<f32> = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).collect();
            let top = gaps.iter().map(|x| canon(*x)).max().unwrap_or(0);
            let (pa, pb, n) = (addr(&a), addr(&b), len as i64);
            let got = [
                dot(&lib, "dot_f32", pa, pb, n),
                dot(&lib, "l1_f32", pa, pb, n),
                dot(&lib, "linf_f32", pa, pb, n),
                mv(&lib, "mv_f32", pa, pb, 1, len)[0] as u32 as i64,
            ];
            let (dot_f32, l1) = (canon(ref_sum_f32(&products)), canon(ref_sum_f32(&gaps)));
            let want = [dot_f32, l1, top, dot_f32];
            assert_eq!(got, want, "dot l1 linf matmul, len={len} round={round}");
        }
    }
}

#[test]
fn a_negative_length_is_an_empty_input() {
    // As in the runtime kernels: nothing before the address is read or written.
    const MID: usize = 2048;
    let f: Vec<f32> = (0..2 * MID).map(|i| i as f32).collect();
    let q: Vec<i32> = (0..2 * MID as i32).map(|i| i << 16).collect();
    let mut y = vec![7i32; 2 * MID];
    for so in all_kernels() {
        let lib = unsafe { Library::new(so).expect("dlopen") };
        for len in -20..0i64 {
            for name in ["dot_f32", "l1_f32", "linf_f32"] {
                let (v, w) = (addr(&f[MID..]), addr(&f[MID + 16..]));
                assert_eq!(dot(&lib, name, v, w, len), 0, "{name} len={len}");
            }
            for name in ["dot_q16", "l1_q16", "dot_i16"] {
                let (v, w) = (addr(&q[MID..]), addr(&q[MID + 16..]));
                assert_eq!(dot(&lib, name, v, w, len), 0, "{name} len={len}");
            }
            let (v, out) = (addr(&q[MID..]), y[MID..].as_mut_ptr() as i64);
            for name in ["mv_f32", "mv_q16", "mv_i16", "mv_q16_mt"] {
                let g: Symbol<MvFn> = unsafe { lib.get(name.as_bytes()) }.expect(name);
                unsafe { g(v, v, out, len, 4) };
                assert!(y.iter().all(|x| *x == 7), "{name} rows={len}");
                // Four rows with no column: four empty sums, and nothing else is written.
                unsafe { g(v, v, out, 4, len) };
                assert!(y[MID..MID + 4].iter().all(|x| *x == 0), "{name} cols={len}");
                y[MID..MID + 4].fill(7);
                assert!(y.iter().all(|x| *x == 7), "{name} cols={len}");
            }
            for name in ["mm_q16", "mm_q16_mt", "mm_i8", "mm_i8_mt"] {
                let g: Symbol<MmFn> = unsafe { lib.get(name.as_bytes()) }.expect(name);
                for (m, n) in [(len, 4), (4, len), (len, 300), (300, len)] {
                    unsafe { g(v, v, out, m, 4, n) };
                    assert!(y.iter().all(|x| *x == 7), "{name} {m}x4x{n}");
                }
            }
        }
    }
}

// ── Threaded kernels on a machine that has no thread left ──────────────────

#[cfg(target_os = "linux")]
mod thread_limits {
    use super::*;

    const SHAPE: [usize; 3] = [64, 64, 64];
    const RUNS: usize = 50;

    fn tasks() -> usize {
        std::fs::read_dir("/proc/self/task")
            .expect("task list")
            .count()
    }

    fn limit(resource: libc::__rlimit_resource_t, value: u64) {
        let l = libc::rlimit {
            rlim_cur: value,
            rlim_max: value,
        };
        let rc = unsafe { libc::setrlimit(resource, &l) };
        assert_eq!(rc, 0, "setrlimit");
    }

    /// Take the threads away from this process: by the process count, or by
    /// `space:N`, N MiB of address space over what is mapped now.
    fn apply(kind: &str) {
        if let Some(mib) = kind.strip_prefix("space:") {
            let statm = std::fs::read_to_string("/proc/self/statm").expect("statm");
            let pages: u64 = statm.split(' ').next().unwrap().parse().unwrap();
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
            limit(
                libc::RLIMIT_AS,
                pages * page + (mib.parse::<u64>().unwrap() << 20),
            );
        } else if kind == "processes" {
            limit(libc::RLIMIT_NPROC, 1);
            // The kernel does not count for root: go on as another user.
            if unsafe { libc::geteuid() } == 0 {
                assert_eq!(unsafe { libc::setuid(65534) }, 0, "setuid");
            }
        }
    }

    /// One run in a process of its own. Status 0: every row is right.
    fn child(so: &str, name: &str, kind: &str) -> ! {
        let lib = unsafe { Library::new(so).expect("dlopen") };
        let bits = if name == "mm_i8_mt" { 8 } else { 32 };
        let shape = if name == "mv_q16_mt" {
            [SHAPE[0], SHAPE[1], 1]
        } else {
            SHAPE
        };
        let [m, k, n] = shape;
        let (a, b) = (full_range(m * k, 31, bits), full_range(k * n, 32, bits));
        let want = ref_mm(&a, &b, shape, if bits == 8 { 0 } else { 16 });
        let (a8, b8) = if bits == 8 {
            (narrow::<i8>(&a), narrow::<i8>(&b))
        } else {
            Default::default()
        };
        let (a32, b32) = (narrow::<i32>(&a), narrow::<i32>(&b));
        unsafe { libc::alarm(20) }; // a kernel that waits for ever ends here
        let before = tasks();
        apply(kind);
        let got = match name {
            "mm_i8_mt" => mm(&lib, name, addr(&a8), addr(&b8), shape),
            "mm_q16_mt" => mm(&lib, name, addr(&a32), addr(&b32), shape),
            _ => mv(&lib, name, addr(&a32), addr(&b32), m, k),
        };
        let wrong = (0..m)
            .filter(|r| got[r * n..(r + 1) * n] != want[r * n..(r + 1) * n])
            .count();
        println!("\nwrong rows {wrong}, pool threads {}.", tasks() - before);
        std::process::exit(if wrong == 0 { 0 } else { 2 });
    }

    /// `RUNS` processes for each limit. Without a limit the pool has threads;
    /// with no room for one it has none, and the rows are right all the same.
    fn right_rows_under_limits(test: &str, name: &str) {
        if let Ok(kind) = std::env::var("MIND_TEST_THREAD_LIMIT") {
            child(
                &std::env::var("MIND_TEST_KERNELS").expect("library"),
                name,
                &kind,
            );
        }
        for so in all_kernels() {
            for kind in ["processes", "space:12", "space:300", "none"] {
                for run in 0..RUNS {
                    let out = Command::new(std::env::current_exe().expect("test binary"))
                        .args([test, "--exact", "--nocapture", "--test-threads=1"])
                        .env("MIND_TEST_THREAD_LIMIT", kind)
                        .env("MIND_TEST_KERNELS", so)
                        .output()
                        .expect("spawn the child");
                    let text = String::from_utf8_lossy(&out.stdout);
                    let err = String::from_utf8_lossy(&out.stderr);
                    let at = format!(
                        "{name} limit={kind} run={run}: {:?}\n{text}{err}",
                        out.status
                    );
                    assert!(out.status.success(), "{at}");
                    assert!(text.contains("wrong rows 0"), "{at}");
                    let none = text.contains("pool threads 0.");
                    match kind {
                        "none" => assert!(!none, "the pool must start: {at}"),
                        "space:300" => {}
                        _ => assert!(none, "the limit must hold: {at}"),
                    }
                }
            }
        }
    }

    #[test]
    fn int8_rows_are_right_without_threads() {
        right_rows_under_limits(
            "thread_limits::int8_rows_are_right_without_threads",
            "mm_i8_mt",
        );
    }

    #[test]
    fn q16_rows_are_right_without_threads() {
        right_rows_under_limits(
            "thread_limits::q16_rows_are_right_without_threads",
            "mm_q16_mt",
        );
    }

    #[test]
    fn q16_vector_rows_are_right_without_threads() {
        let test = "thread_limits::q16_vector_rows_are_right_without_threads";
        right_rows_under_limits(test, "mv_q16_mt");
    }
}
