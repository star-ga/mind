// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! ML-KEM-768 (`std/mlkem768.mind`): secret-independent code shape and
//! release of every scratch buffer.
//!
//! 1. Source rules (every build, no toolchain):
//!    - the decapsulation select, the message encode and the ring arithmetic
//!      carry no `if`;
//!    - every `/` and `%` takes a power-of-two literal (only public indices are
//!      divided; a divide instruction can take a time that depends on its
//!      operand, so values mod q go through a multiply-shift);
//!    - every `__mind_alloc` buffer is zeroed and released by `mlkem_wipe` with
//!      its own size.
//! 2. Native (mlir-build): the reductions, Compress_d and BaseCaseMultiply
//!    equal a plain reference on every canonical input, and the KEM keeps its
//!    pinned answers (the kyber-py KAT of `tests/mlkem768_driver.py`),
//!    including two changed-ciphertext vectors.
//!
//! Gate: `MIND_BENCH_REQUIRE=1 cargo test --features
//!        "mlir-build std-surface cross-module-imports" --test std_mlkem768_ct`

const SRC: &str = include_str!("../std/mlkem768.mind");

/// The source with every `//` comment cut off; line structure is kept.
fn code() -> String {
    SRC.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The text of `fn name(` up to its closing `}` at column 0.
fn body(name: &str) -> String {
    let code = code();
    let start = code
        .find(&format!("fn {name}("))
        .unwrap_or_else(|| panic!("std/mlkem768.mind has no fn {name}"));
    let rest = &code[start..];
    let end = rest
        .find("\n}")
        .unwrap_or_else(|| panic!("fn {name} has no closing brace at column 0"));
    rest[..end + 2].to_string()
}

fn fn_names() -> Vec<String> {
    code()
        .lines()
        .filter_map(|l| l.strip_prefix("pub fn ").or_else(|| l.strip_prefix("fn ")))
        .map(|l| l.split('(').next().unwrap_or("").trim().to_string())
        .collect()
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
}

/// Functions that see secret values (s, m', r', K', noise) on every call.
const NO_BRANCH: &[&str] = &[
    "mlkem768_decaps",
    "mlkem_kpke_decrypt",
    "mlkem_encode_poly",
    "mlkem_compress_poly",
    "mlkem_cbd2",
    "mlkem_basemul_acc",
    "mlkem_ntt_layer",
    "mlkem_intt_layer",
    "mlkem_intt",
    "mlkem_addq",
    "mlkem_subq",
    "mlkem_mulq",
    "mlkem_poly_add",
    "mlkem_poly_sub",
];

#[test]
fn secret_paths_carry_no_branch() {
    let bad: Vec<&str> = NO_BRANCH
        .iter()
        .copied()
        .filter(|f| words(&body(f)).any(|w| w == "if"))
        .collect();
    assert!(bad.is_empty(), "an `if` on a secret path: {bad:?}");
}

#[test]
fn every_divide_takes_a_power_of_two_literal() {
    let (mut seen, mut bad) = (0, Vec::new());
    for (n, line) in code().lines().enumerate() {
        for (i, c) in line.char_indices().filter(|(_, c)| *c == '/' || *c == '%') {
            seen += 1;
            let rhs: String = line[i + c.len_utf8()..]
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !matches!(rhs.as_str(), "2" | "8" | "16") {
                bad.push(format!("line {}: {}", n + 1, line.trim()));
            }
        }
    }
    // Control: the scan sees the public-index divides that stay (bit / 8 ...).
    assert!(seen >= 5, "only {seen} divides seen: the scan is broken");
    assert!(bad.is_empty(), "a divide by a non-power-of-two: {bad:#?}");
}

#[test]
fn every_buffer_is_wiped_and_released() {
    let (mut allocs, mut bad) = (0, Vec::new());
    for name in fn_names() {
        let b = body(&name);
        for line in b.lines() {
            let Some((lhs, rhs)) = line.split_once("= __mind_alloc(") else {
                continue;
            };
            allocs += 1;
            let var = lhs.trim().trim_start_matches("let ").split(':').next();
            let var = var.unwrap_or("").trim();
            let size = rhs.split(')').next().unwrap_or("").trim();
            if !b.contains(&format!("mlkem_wipe({var}, {size})")) {
                bad.push(format!("{name}: {var} ({size} bytes)"));
            }
        }
    }
    assert!(
        allocs >= 30,
        "only {allocs} allocations seen: the scan is broken"
    );
    assert!(
        bad.is_empty(),
        "a buffer is not wiped and released: {bad:#?}"
    );
    let wipe = body("mlkem_wipe");
    assert!(
        wipe.contains("mlkem_mem_zero(") && wipe.contains("__mind_free("),
        "mlkem_wipe must zero, then free: {wipe}"
    );
}

#[cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports",
    not(windows)
))]
mod common;

#[cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports",
    not(windows)
))]
mod native {
    use super::common;
    use libloading::Library;
    use std::process::Command;
    use std::sync::OnceLock;

    const TARGET: &str = "std_mlkem768_ct";
    const Q: i64 = 3329;
    /// kyber-py 1.2.0 with d = 0..32, z = 32..64, m = 64..96 (mlkem768_driver.py).
    const EXP_K: &str = "9cddd089ffe70e3996e76f7c8d06746df34d07e8657bc0fcf2bb0e1c3084aea1";
    /// The same KAT with ct[0] ^= 1: implicit rejection K = J(z || c).
    const EXP_K_REJECT: &str = "dcfc80c6db46ff7028e3a4398651c063ae7a42c107a6dc8cb07141861698ab92";

    /// Thin public forwards so the test reaches module-private helpers.
    const FORWARDS: &str = "
pub fn mlkem_t_addq(a: i64, b: i64) -> i64 { mlkem_addq(a, b) }
pub fn mlkem_t_subq(a: i64, b: i64) -> i64 { mlkem_subq(a, b) }
pub fn mlkem_t_mulq(a: i64, b: i64) -> i64 { mlkem_mulq(a, b) }
pub fn mlkem_t_compress(p: i64, d: i64) -> i64 { mlkem_compress_poly(p, d) }
pub fn mlkem_t_basemul(h: i64, f: i64, g: i64, gt: i64) -> i64 { mlkem_basemul_acc(h, f, g, gt) }
";

    type F2 = unsafe extern "C" fn(i64, i64) -> i64;
    type F3 = unsafe extern "C" fn(i64, i64, i64) -> i64;
    type F4 = unsafe extern "C" fn(i64, i64, i64, i64) -> i64;

    /// keccak + mlkem768 (import stripped) + FORWARDS, built once.
    fn lib() -> Option<&'static Library> {
        static LIB: OnceLock<Option<Library>> = OnceLock::new();
        LIB.get_or_init(|| {
            for tool in ["mlir-opt", "mlir-translate", "clang"] {
                if which::which(tool).is_err() {
                    common::gate::skipped(TARGET, &format!("{tool} not on PATH"));
                    return None;
                }
            }
            let std_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("std");
            let mut src = std::fs::read_to_string(std_dir.join("keccak.mind")).expect("keccak");
            src.push('\n');
            for line in super::SRC.lines().filter(|l| !l.starts_with("import ")) {
                src.push_str(line);
                src.push('\n');
            }
            src.push_str(FORWARDS);
            let dir = common::scratch_dir(TARGET);
            let (mind, so) = (dir.join("mlkem768_ct.mind"), dir.join("mlkem768_ct.so"));
            std::fs::write(&mind, src).expect("write combined source");
            let out = Command::new(common::mindc_bin())
                .arg(&mind)
                .arg("--emit-shared")
                .arg(&so)
                .env("MINDC_BUILD_TOOL_TIMEOUT_SECS", "900")
                .output()
                .expect("spawn mindc");
            if !common::gate::compiled(TARGET, &out) {
                return None;
            }
            Some(unsafe { Library::new(&so) }.expect("dlopen mlkem768_ct.so"))
        })
        .as_ref()
    }

    fn sym<T: Copy>(lib: &Library, name: &str) -> T {
        unsafe {
            *lib.get::<T>(name.as_bytes())
                .unwrap_or_else(|e| panic!("{name}: {e}"))
        }
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    #[test]
    fn reductions_equal_the_reference_on_every_canonical_pair() {
        let Some(lib) = lib() else { return };
        let (add, sub, mul): (F2, F2, F2) = (
            sym(lib, "mlkem_t_addq"),
            sym(lib, "mlkem_t_subq"),
            sym(lib, "mlkem_t_mulq"),
        );
        for a in 0..Q {
            for b in 0..Q {
                let got = unsafe { (add(a, b), sub(a, b), mul(a, b)) };
                let want = ((a + b) % Q, (a - b + Q) % Q, a * b % Q);
                assert_eq!(got, want, "a={a} b={b}");
            }
        }
    }

    #[test]
    fn compress_equals_the_reference_on_every_canonical_input() {
        let Some(lib) = lib() else { return };
        let compress: F2 = sym(lib, "mlkem_t_compress");
        let all: Vec<i64> = (0..Q).collect();
        for d in [1i64, 4, 5, 10, 11, 12] {
            for chunk in all.chunks(256) {
                let mut p = [0i64; 256];
                p[..chunk.len()].copy_from_slice(chunk);
                unsafe { compress(p.as_mut_ptr() as i64, d) };
                for (i, &x) in chunk.iter().enumerate() {
                    // round(2^d * x / q) mod 2^d; q is odd, so no tie exists.
                    let want = (((x << d) + (Q - 1) / 2) / Q) & ((1 << d) - 1);
                    assert_eq!(p[i], want, "d={d} x={x}");
                }
            }
        }
    }

    #[test]
    fn basemul_equals_the_reference_at_the_largest_operands() {
        let Some(lib) = lib() else { return };
        let basemul: F4 = sym(lib, "mlkem_t_basemul");
        let mut seed: i64 = 1;
        for case in 0..5 {
            let mut next = || {
                seed = (seed * 1_103_515_245 + 12_345) % (1 << 31);
                if case == 0 { Q - 1 } else { seed % Q }
            };
            let f: Vec<i64> = (0..256).map(|_| next()).collect();
            let g: Vec<i64> = (0..256).map(|_| next()).collect();
            let gt: Vec<i64> = (0..64).map(|_| next()).collect();
            let mut h: Vec<i64> = (0..256).map(|_| next()).collect();
            let mut want = h.clone();
            for (i, &gamma0) in gt.iter().enumerate() {
                let k = 4 * i;
                for (o, gamma) in [(0, gamma0), (2, Q - gamma0)] {
                    let (a0, a1, b0, b1) = (f[k + o], f[k + o + 1], g[k + o], g[k + o + 1]);
                    let c0 = (a0 * b0 + (a1 * b1 % Q) * gamma) % Q;
                    let c1 = (a0 * b1 + a1 * b0) % Q;
                    want[k + o] = (want[k + o] + c0) % Q;
                    want[k + o + 1] = (want[k + o + 1] + c1) % Q;
                }
            }
            let p = |v: &Vec<i64>| v.as_ptr() as i64;
            unsafe { basemul(h.as_mut_ptr() as i64, p(&f), p(&g), p(&gt)) };
            assert_eq!(h, want, "case {case}");
        }
    }

    #[test]
    fn kem_keeps_pinned_answers_and_rejects_changed_ciphertexts() {
        let Some(lib) = lib() else { return };
        let keygen: F3 = sym(lib, "mlkem768_keygen");
        let encaps: F4 = sym(lib, "mlkem768_encaps");
        let decaps: F3 = sym(lib, "mlkem768_decaps");
        let shake256: F4 = sym(lib, "keccak_shake256");
        let rand64: Vec<u8> = (0u8..64).collect();
        let m: Vec<u8> = (64u8..96).collect();
        let (mut ek, mut dk) = (vec![0u8; 1184], vec![0u8; 2400]);
        let (mut ct, mut ss) = (vec![0u8; 1088], vec![0u8; 32]);
        unsafe {
            keygen(
                rand64.as_ptr() as i64,
                ek.as_mut_ptr() as i64,
                dk.as_mut_ptr() as i64,
            );
            encaps(
                ek.as_ptr() as i64,
                m.as_ptr() as i64,
                ct.as_mut_ptr() as i64,
                ss.as_mut_ptr() as i64,
            );
        }
        assert_eq!(hex(&ss), EXP_K, "encaps shared secret");
        let dec = |c: &[u8]| {
            let mut o = vec![0u8; 32];
            unsafe { decaps(dk.as_ptr() as i64, c.as_ptr() as i64, o.as_mut_ptr() as i64) };
            o
        };
        let j = |c: &[u8]| {
            let mut input = dk[2368..2400].to_vec();
            input.extend_from_slice(c);
            let mut o = vec![0u8; 32];
            unsafe { shake256(input.as_ptr() as i64, 1120, o.as_mut_ptr() as i64, 32) };
            o
        };
        assert_eq!(hex(&dec(&ct)), EXP_K, "decaps round trip");
        assert_eq!(hex(&dec(&ct)), EXP_K, "decaps round trip, second call");
        let mut first = ct.clone();
        first[0] ^= 1;
        assert_eq!(hex(&dec(&first)), EXP_K_REJECT, "ct[0] changed");
        assert_eq!(hex(&j(&first)), EXP_K_REJECT, "J(z || c) control");
        let mut last = ct.clone();
        last[1087] ^= 0x80;
        let got = dec(&last);
        assert_eq!(got, j(&last), "ct[1087] changed: implicit rejection");
        assert_ne!(hex(&got), EXP_K, "a changed ciphertext must not give K");
    }
}
