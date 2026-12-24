// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The reference: the four steps of the text, the join as its recursion. The
//! kernels join with a stack, so an error of the stack cannot be in both.

use std::ops::Add;

pub trait Real: Copy + PartialEq + Add<Output = Self> + From<f32> {}
impl Real for f32 {}
impl Real for f64 {}

const BLOCK: usize = 4096;

/// Steps 2 and 3: the sum of one block.
fn block_sum<T: Real>(block: &[T]) -> T {
    let q = block.len() / 8;
    let lane = |k: usize| (0..q).fold(T::from(0.0), |s, i| s + block[8 * i + k]);
    let fold = (1..8).fold(lane(0), |s, k| s + lane(k));
    block[8 * q..].iter().fold(fold, |s, x| s + *x)
}

/// Steps 1 and 4: b blocks are the first p blocks plus the others, where p is the
/// largest power of two below b.
pub fn sum<T: Real>(x: &[T]) -> T {
    let b = x.len().div_ceil(BLOCK);
    if b <= 1 {
        return block_sum(x);
    }
    let mut p = 1;
    while 2 * p < b {
        p *= 2;
    }
    sum(&x[..p * BLOCK]) + sum(&x[p * BLOCK..])
}

/// The bits of an f32 result of a kernel, where every NaN is 0x7fc00000.
pub fn canon(v: f32) -> u32 {
    if v.is_nan() { 0x7fc0_0000 } else { v.to_bits() }
}

/// A fixed generator (xorshift64*).
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// A finite number with a random sign, a random mantissa and an exponent
    /// from -`spread` to `spread`.
    pub fn float(&mut self, spread: i32) -> f32 {
        let r = self.next() >> 8;
        let exponent = (r >> 32) as i32 % (2 * spread + 1) - spread + 127;
        f32::from_bits((r as u32 & 0x807f_ffff) | (exponent as u32) << 23)
    }

    pub fn floats(&mut self, n: usize, spread: i32) -> Vec<f32> {
        (0..n).map(|_| self.float(spread)).collect()
    }
}

/// The two sum examples of the text: 14.0 and 16777218.0. `big` is 2^24 in f32
/// and 2^53 in f64, the first number that loses an added 1.0.
pub fn example_16<T: Real + std::ops::Neg<Output = T>>(big: T) -> Vec<T> {
    let mut x = vec![T::from(1.0); 16];
    (x[0], x[8]) = (big, -big);
    x
}

pub fn example_12289() -> Vec<f32> {
    let mut x = vec![0.0; 12289];
    (x[0], x[4096], x[8192], x[12288]) = (16_777_216.0, 1.0, 1.0, 1.0);
    x
}

#[test]
fn the_reference_gives_the_examples_of_the_text() {
    assert_eq!(sum(&example_16(16_777_216.0_f32)), 14.0);
    assert_eq!(sum(&example_16(2.0_f64.powi(53))), 14.0);
    assert_eq!(sum(&example_12289()), 16_777_218.0);
    let left_to_right = |x: &[f32]| x.iter().fold(0.0_f32, |s, v| s + v);
    assert_eq!(left_to_right(&example_16(16_777_216.0)), 7.0);
    assert_eq!(left_to_right(&example_12289()), 16_777_216.0);
    assert_eq!(sum(&[-0.0_f32; 16]).to_bits(), 0, "a sum is never -0.0");
    assert_eq!(sum::<f32>(&[]).to_bits(), 0);
}
