// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The f32 kernels of `std.blas` against the reference: the runtime-support C
//! kernels with AVX2 and with the scalar path, and the MLIR form (`_v`).

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use libloading::{Library, Symbol};

use crate::none_wrong;
use crate::reference::{Rng, canon, example_16, example_12289, sum};

const SRC: &str = r#"
pub fn dot_c(a: i64, b: i64, n: i64) -> i64 { __mind_blas_dot_f32(a, b, n) }
pub fn dot_v(a: i64, b: i64, n: i64) -> i64 { __mind_blas_dot_f32_v(a, b, n) }
pub fn l1_c(a: i64, b: i64, n: i64) -> i64 { __mind_blas_dot_l1_f32(a, b, n) }
pub fn l1_v(a: i64, b: i64, n: i64) -> i64 { __mind_blas_dot_l1_f32_v(a, b, n) }
pub fn mv_c(w: i64, x: i64, y: i64, r: i64, c: i64) -> i64 { __mind_blas_matmul_rmajor_f32(w, x, y, r, c) }
pub fn mv_v(w: i64, x: i64, y: i64, r: i64, c: i64) -> i64 { __mind_blas_matmul_rmajor_f32_v(w, x, y, r, c) }
"#;

type Dot = unsafe extern "C" fn(i64, i64, i64) -> i64;
type MatVec = unsafe extern "C" fn(i64, i64, i64, i64, i64) -> i64;
type SetPath = unsafe extern "C" fn(i32) -> i32;

/// The AVX2 switch of the library is one static for the whole process.
static PATH_LOCK: Mutex<()> = Mutex::new(());

fn library() -> Option<Library> {
    static SO: OnceLock<Option<PathBuf>> = OnceLock::new();
    let so = SO.get_or_init(|| crate::build("kernels", SRC)).as_ref()?;
    Some(unsafe { Library::new(so).expect("dlopen") })
}

fn addr<T>(v: &[T]) -> i64 {
    v.as_ptr() as i64
}

fn dot(lib: &Library, name: &str, a: &[f32], b: &[f32]) -> u32 {
    let f: Symbol<Dot> = unsafe { lib.get(name.as_bytes()) }.expect(name);
    unsafe { f(addr(a), addr(b), a.len() as i64) as u32 }
}

/// `rows` equal in number of columns to `x`: the bits of each result.
fn matvec(lib: &Library, name: &str, w: &[f32], x: &[f32]) -> Vec<u32> {
    let f: Symbol<MatVec> = unsafe { lib.get(name.as_bytes()) }.expect(name);
    let mut y = vec![0_u32; w.len() / x.len()];
    let (rows, cols) = (y.len() as i64, x.len() as i64);
    let rc = unsafe { f(addr(w), addr(x), y.as_mut_ptr() as i64, rows, cols) };
    assert_eq!(rc, 0, "{name}");
    y
}

/// Every kernel on every path for the pair `a`, `b`, against the reference.
struct Check<'a> {
    lib: &'a Library,
    paths: Vec<i32>,
    wrong: Vec<String>,
    compared: usize,
}

impl Check<'_> {
    fn one(&mut self, what: &str, path: i32, got: u32, want: u32) {
        self.compared += 1;
        if got != want {
            let [g, w] = [got, want].map(f32::from_bits);
            self.wrong.push(format!(
                "{what}, avx2={path}: got {g:?} ({got:#010x}), the text gives {w:?} ({want:#010x})"
            ));
        }
    }

    fn pair(&mut self, what: &str, a: &[f32], b: &[f32]) {
        let products: Vec<f32> = a.iter().zip(b).map(|(x, y)| x * y).collect();
        let gaps: Vec<f32> = a.iter().zip(b).map(|(x, y)| (x - y).abs()).collect();
        let (want_dot, want_l1) = (canon(sum(&products)), canon(sum(&gaps)));
        // Three rows, the pair in the middle one.
        let ones = vec![1.0_f32; a.len()];
        let w = [&ones[..], a, b].concat();
        let square: Vec<f32> = b.iter().map(|x| x * x).collect();
        let rows = [canon(sum(b)), want_dot, canon(sum(&square))];
        let set: Symbol<SetPath> =
            unsafe { self.lib.get(b"__mind_blas_set_use_avx2") }.expect("the path switch");
        for path in self.paths.clone() {
            unsafe { set(path) };
            for (name, want) in [
                ("dot_c", want_dot),
                ("dot_v", want_dot),
                ("l1_c", want_l1),
                ("l1_v", want_l1),
            ] {
                self.one(
                    &format!("{name} {what}"),
                    path,
                    dot(self.lib, name, a, b),
                    want,
                );
            }
            if a.is_empty() {
                continue;
            }
            for name in ["mv_c", "mv_v"] {
                for (r, got) in matvec(self.lib, name, &w, b).into_iter().enumerate() {
                    self.one(&format!("{name} row {r} {what}"), path, got, rows[r]);
                }
            }
        }
        unsafe { set(*self.paths.last().expect("a path")) };
    }
}

/// Run `body` with a check for the scalar path and, where the host has it, AVX2.
fn check(body: impl FnOnce(&mut Check)) {
    let Some(lib) = library() else { return };
    let _guard = PATH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let get: Symbol<unsafe extern "C" fn() -> i32> =
        unsafe { lib.get(b"__mind_blas_get_use_avx2") }.expect("the path flag");
    let paths = (0..=unsafe { get() }).collect();
    let mut c = Check {
        lib: &lib,
        paths,
        wrong: vec![],
        compared: 0,
    };
    body(&mut c);
    println!("paths (1 = AVX2): {:?}", c.paths);
    none_wrong(&c.wrong, c.compared);
}

#[test]
fn the_kernels_give_the_examples_of_the_text() {
    check(|c| {
        let (x, y) = (example_16(16_777_216.0), example_12289());
        c.pair("example of 16", &x, &[1.0; 16]);
        c.pair("example of 12289", &y, &vec![1.0; y.len()]);
        c.pair("example of 12289 minus 0.0", &y, &vec![0.0; y.len()]);
        for n in [1, 7, 8, 16, 4096, 4097, 12289] {
            c.pair(&format!("{n} times -0.0"), &vec![-0.0; n], &vec![1.0; n]);
            c.pair(
                &format!("{n} times -0.0 minus 0.0"),
                &vec![-0.0; n],
                &vec![0.0; n],
            );
        }
        // The values of the text itself, beside the reference.
        assert_eq!(dot(c.lib, "dot_v", &x, &[1.0; 16]), 14.0_f32.to_bits());
        let got = dot(c.lib, "dot_v", &y, &vec![1.0; y.len()]);
        c.one(
            "dot_v, the literal of the text",
            1,
            got,
            16_777_218.0_f32.to_bits(),
        );
    });
}

#[test]
fn the_kernels_equal_the_recursion_at_every_length() {
    check(|c| {
        let mut rng = Rng(0x5eed_0001);
        let long = [
            4095, 4096, 4097, 4103, 4104, 8191, 8192, 8193, 12288, 12289, 16384, 20481, 28672,
            28673, 65536, 100_003,
        ];
        for n in (0..=40).chain(long) {
            for spread in [2, 12, 40] {
                let (a, b) = (rng.floats(n, spread), rng.floats(n, spread));
                c.pair(&format!("{n} elements, exponents to {spread}"), &a, &b);
            }
        }
    });
}

#[test]
fn the_kernels_equal_the_recursion_on_ten_thousand_inputs() {
    check(|c| {
        let mut rng = Rng(0x5eed_0002);
        for i in 0..10_000_usize {
            // Lengths around 4096 and its multiples up to 5 blocks.
            let n = (1 + i % 5) * 4096 + (rng.next() % 41) as usize - 20;
            let (a, b) = (rng.floats(n, 12), rng.floats(n, 12));
            let products: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
            let want = canon(sum(&products));
            for name in ["dot_c", "dot_v"] {
                c.one(
                    &format!("{name} input {i}, {n} elements"),
                    1,
                    dot(c.lib, name, &a, &b),
                    want,
                );
            }
        }
    });
}

#[test]
fn the_kernels_have_one_nan_and_keep_infinity() {
    check(|c| {
        let mut rng = Rng(0x5eed_0003);
        let (inf, nan) = (f32::INFINITY, f32::from_bits(0xffa1_2345));
        for n in [1_usize, 7, 8, 9, 40, 4096, 4097, 8192, 12289] {
            let (first, middle, last) = (0, n / 2, n - 1);
            let mut cases = vec![];
            for at in [first, middle, last] {
                cases.extend([vec![(at, nan)], vec![(at, inf)], vec![(at, -inf)]]);
            }
            cases.push(vec![(first, inf), (last, -inf)]);
            cases.push(vec![(first, inf), (middle, inf), (last, nan)]);
            // Finite terms whose sum is above the largest f32.
            cases.push((0..n).map(|i| (i, f32::MAX)).collect());
            cases.push(
                (0..n)
                    .map(|i| (i, if i < middle { f32::MAX } else { -f32::MAX }))
                    .collect(),
            );
            for (k, case) in cases.into_iter().enumerate() {
                let mut a = rng.floats(n, 2);
                case.into_iter().for_each(|(at, v)| a[at] = v);
                c.pair(
                    &format!("special case {k}, {n} elements"),
                    &a,
                    &vec![1.0; n],
                );
            }
        }
    });
}
