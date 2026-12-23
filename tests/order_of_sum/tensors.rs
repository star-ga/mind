// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `sum` and `mean` of static tensors in f32 and f64 against the reference. A
//! tensor has at most 4096 elements here, so there is one block and no join.

use std::ffi::c_void;
use std::fmt::Write;

use libloading::{Library, Symbol};

use crate::none_wrong;
use crate::reference::{Real, Rng, example_16, sum};

/// `f(t, position)` through the C descriptor of a tensor parameter of rank 1 or 3.
trait Element: Real + std::ops::Div<Output = Self> + std::ops::Neg<Output = Self> {
    const NAME: &'static str;
    fn call(lib: &Library, name: &str, x: &[Self], shape: &[i64], at: i64) -> Self;
    fn bits(self) -> Option<u64>;
    fn wide(v: f32) -> Self;
}

macro_rules! element {
    ($t:ty, $name:literal) => {
        impl Element for $t {
            const NAME: &'static str = $name;
            fn call(lib: &Library, name: &str, x: &[$t], shape: &[i64], at: i64) -> $t {
                type P = *const c_void;
                let p = x.as_ptr() as P;
                unsafe {
                    match *shape {
                        [n] => {
                            let f: Symbol<unsafe extern "C" fn(P, P, i64, i64, i64) -> $t> =
                                lib.get(name.as_bytes()).expect(name);
                            f(p, p, 0, n, 1)
                        }
                        [a, b, c] => {
                            type F = unsafe extern "C" fn(
                                P,
                                P,
                                i64,
                                i64,
                                i64,
                                i64,
                                i64,
                                i64,
                                i64,
                                i64,
                            ) -> $t;
                            let f: Symbol<F> = lib.get(name.as_bytes()).expect(name);
                            f(p, p, 0, a, b, c, b * c, c, 1, at)
                        }
                        _ => unreachable!("rank 1 or 3"),
                    }
                }
            }
            /// The bits, or `None` for a NaN: its bits are not a promise of a tensor sum.
            fn bits(self) -> Option<u64> {
                (!self.is_nan()).then_some(self.to_bits() as u64)
            }
            fn wide(v: f32) -> $t {
                v as $t
            }
        }
    };
}
element!(f32, "f32");
element!(f64, "f64");

#[derive(Default)]
struct Found {
    wrong: Vec<String>,
    compared: usize,
}

impl Found {
    fn one<T: Element + std::fmt::Debug>(&mut self, what: String, got: T, want: T) {
        self.compared += 1;
        if got.bits() != want.bits() {
            self.wrong
                .push(format!("{what}: got {got:?}, the text gives {want:?}"));
        }
    }
}

fn open(name: &str, src: &str) -> Option<Library> {
    crate::build(name, src).map(|so| unsafe { Library::new(so).expect("dlopen") })
}

/// The lengths, one library for each group: the time of `mlir-opt` has a limit
/// for a module, and a sum of 4096 elements is 4096 loads and 4103 additions.
fn groups() -> [Vec<usize>; 3] {
    let short = (1..=40).chain([63, 64, 65, 100, 255, 1000]).collect();
    [short, vec![4095], vec![4096]]
}

fn full_source<T: Element>(lengths: &[usize]) -> String {
    let (t, mut src) = (T::NAME, String::new());
    for n in lengths {
        for op in ["sum", "mean"] {
            writeln!(
                src,
                "pub fn {op}{n}(t: tensor<{t}[{n}]>) -> {t} {{ return t.{op}() }}"
            )
            .expect("write");
        }
    }
    src
}

/// `sum` and `mean` of all of `x`, against the reference.
fn full<T: Element + std::fmt::Debug>(lib: &Library, what: &str, x: &[T], found: &mut Found) {
    let (n, want) = (x.len(), sum(x));
    let shape = [n as i64];
    let got = T::call(lib, &format!("sum{n}"), x, &shape, 0);
    found.one(format!("sum{n}_{} {what}", T::NAME), got, want);
    let got = T::call(lib, &format!("mean{n}"), x, &shape, 0);
    found.one(
        format!("mean{n}_{} {what}", T::NAME),
        got,
        want / T::wide(n as f32),
    );
}

fn examples<T: Element + std::fmt::Debug>(big: T, found: &mut Found) {
    let name = format!("examples_{}", T::NAME);
    let Some(lib) = open(&name, &full_source::<T>(&[7, 8, 16])) else {
        return;
    };
    full(&lib, "example of 16", &example_16(big), found);
    for n in [7, 8, 16] {
        full(&lib, "all -0.0", &vec![T::wide(-0.0); n], found);
    }
}

#[test]
fn sum_and_mean_give_the_example_of_the_text() {
    let mut found = Found::default();
    examples(16_777_216.0_f32, &mut found);
    examples(2.0_f64.powi(53), &mut found);
    if found.compared > 0 {
        none_wrong(&found.wrong, found.compared);
    }
}

fn lengths<T: Element + std::fmt::Debug>(group: &[usize], found: &mut Found) {
    let name = format!("lengths_{}_{}", T::NAME, group[0]);
    let Some(lib) = open(&name, &full_source::<T>(group)) else {
        return;
    };
    let mut rng = Rng(0x5eed_0004);
    let x = |rng: &mut Rng, n| -> Vec<T> {
        rng.floats(n, 40)
            .into_iter()
            .map(|v| T::wide(v) / T::wide(3.0))
            .collect()
    };
    for &n in group {
        for _ in 0..20 {
            full(&lib, "random", &x(&mut rng, n), found);
        }
        for at in [0, n / 2, n - 1] {
            for special in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut v = x(&mut rng, n);
                v[at] = T::wide(special);
                full(&lib, "one NaN or infinity", &v, found);
                if at > 0 {
                    v[0] = -T::wide(special);
                    full(&lib, "two NaN or infinities", &v, found);
                }
            }
        }
    }
}

#[test]
fn sum_and_mean_equal_the_reference_at_every_length() {
    let mut found = Found::default();
    for group in groups() {
        lengths::<f32>(&group, &mut found);
        lengths::<f64>(&group, &mut found);
    }
    if found.compared > 0 {
        none_wrong(&found.wrong, found.compared);
    }
}

const SHAPE: [usize; 3] = [3, 17, 5];
/// The reduced axes of `SHAPE`: 3, 17, 51, 85 and 15 elements for a position.
const AXES: [&[usize]; 5] = [&[0], &[1], &[0, 1], &[1, 2], &[0, 2]];

fn kept(axes: &[usize]) -> Vec<usize> {
    (0..3).filter(|a| !axes.contains(a)).collect()
}

/// One function for each reduction. A program reads an element of a tensor of
/// rank 1 only, so a second `sum` over the axes before the last kept axis (and
/// over the axes of size 1) brings the result to rank 1.
fn axis_source<T: Element>() -> String {
    let (t, mut src) = (T::NAME, String::new());
    for axes in AXES {
        let kept = kept(axes);
        let tag: String = axes.iter().map(|a| a.to_string()).collect();
        for op in ["sum", "mean"] {
            for keep in [false, true] {
                let (rank, read) = match keep {
                    true => (3, kept[kept.len() - 1]),
                    false => (kept.len(), kept.len() - 1),
                };
                let others: Vec<usize> = (0..rank).filter(|a| *a != read).collect();
                let second = match others.is_empty() {
                    true => "s".to_string(),
                    false => format!("tensor.sum(s, axes={others:?}, keepdims=false)"),
                };
                writeln!(
                    src,
                    "pub fn {op}{tag}_{keep}(t: tensor<{t}[3,17,5]>, at: i64) -> {t} {{\n    \
                     let s = tensor.{op}(t, axes={axes:?}, keepdims={keep});\n    \
                     let r = {second};\n    return r[at]\n}}"
                )
                .expect("write");
            }
        }
    }
    src
}

fn axes<T: Element + std::fmt::Debug>(found: &mut Found) {
    let Some(lib) = open(&format!("axes_{}", T::NAME), &axis_source::<T>()) else {
        return;
    };
    let mut rng = Rng(0x5eed_0005);
    let shape = SHAPE.map(|n| n as i64);
    for round in 0..8 {
        let x: Vec<T> = rng
            .floats(3 * 17 * 5, 30)
            .into_iter()
            .map(T::wide)
            .collect();
        for axes in AXES {
            let kept = kept(axes);
            let tag: String = axes.iter().map(|a| a.to_string()).collect();
            let positions: usize = kept.iter().map(|a| SHAPE[*a]).product();
            // The elements of each position, in row-major order of the reduced indices.
            let mut parts = vec![Vec::new(); positions];
            for (i, v) in x.iter().enumerate() {
                let index = [i / 85, i / 5 % 17, i % 5];
                parts[kept.iter().fold(0, |p, a| p * SHAPE[*a] + index[*a])].push(*v);
            }
            let sums: Vec<T> = parts.iter().map(|p| sum(p)).collect();
            let count = T::wide(parts[0].len() as f32);
            let means: Vec<T> = sums.iter().map(|s| *s / count).collect();
            let last = SHAPE[kept[kept.len() - 1]];
            for (op, values) in [("sum", &sums), ("mean", &means)] {
                for at in 0..last {
                    let column: Vec<T> = values[at..].iter().step_by(last).copied().collect();
                    for keep in [false, true] {
                        let name = format!("{op}{tag}_{keep}");
                        let got = T::call(&lib, &name, &x, &shape, at as i64);
                        let what = format!("{name}_{} at {at}, round {round}", T::NAME);
                        found.one(what, got, sum(&column));
                    }
                }
            }
        }
    }
}

#[test]
fn a_sum_over_axes_has_the_order_at_each_position() {
    let mut found = Found::default();
    axes::<f32>(&mut found);
    axes::<f64>(&mut found);
    if found.compared > 0 {
        none_wrong(&found.wrong, found.compared);
    }
}
