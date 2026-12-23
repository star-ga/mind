// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The order of a float sum ("Order of a sum" of the language), once for every
//! place in Rust that adds floats: both emitters of the tensor `sum` and `mean`,
//! where a value is the name of an SSA value, and the CPU interpreter, where it
//! is a number. The f32 kernels of `std.blas` have the same order in
//! `runtime-support/mind_blas_f32_sum.h` and `src/mlir/f32_sum.rs`.

const BLOCK: usize = 4096;
pub(crate) const LANES: usize = 8;

/// The right operand of an addition.
pub(crate) enum Term<V> {
    /// The element at this position. The positions come in ascending order.
    Element(usize),
    /// The sum of a lane, or of the blocks on the right.
    Sum(V),
}

/// The indices of the element at `position` in row-major order over `sizes`.
pub(crate) fn coordinates(mut position: usize, sizes: &[usize]) -> Vec<usize> {
    let mut at = vec![0; sizes.len()];
    for (index, size) in at.iter_mut().zip(sizes).rev() {
        *index = position % size;
        position /= size;
    }
    at
}

/// Sum `count` elements: `add` makes each addition, in this order, and gives its
/// result. `zero` is +0.0. A block below 8 elements is a chain from left to right.
pub(crate) fn sum_in_order<V: Clone>(
    zero: V,
    count: usize,
    mut add: impl FnMut(V, Term<V>) -> V,
) -> V {
    // The join, as a binary counter: block m closes as many pairs of open sums as
    // m has trailing zero bits, always (left) + (right).
    let mut open: Vec<V> = Vec::new();
    for m in 1..=count.div_ceil(BLOCK) {
        let start = (m - 1) * BLOCK;
        let mut sum = block_sum(&zero, start, count.min(start + BLOCK), &mut add);
        let pairs = open.split_off(open.len() - m.trailing_zeros() as usize);
        for left in pairs.into_iter().rev() {
            sum = add(left, Term::Sum(sum));
        }
        open.push(sum);
    }
    let last = open.pop().unwrap_or(zero);
    let left = open.into_iter().rev();
    left.fold(last, |right, left| add(left, Term::Sum(right)))
}

fn block_sum<V: Clone>(
    zero: &V,
    start: usize,
    end: usize,
    add: &mut impl FnMut(V, Term<V>) -> V,
) -> V {
    let main = end - (end - start) % LANES;
    let mut sum = zero.clone();
    if main > start {
        let mut lanes = [(); LANES].map(|()| zero.clone());
        for i in start..main {
            let lane = &mut lanes[i % LANES];
            *lane = add(lane.clone(), Term::Element(i));
        }
        let [first, others @ ..] = lanes;
        sum = others.into_iter().fold(first, |s, l| add(s, Term::Sum(l)));
    }
    (main..end).fold(sum, |s, i| add(s, Term::Element(i)))
}
