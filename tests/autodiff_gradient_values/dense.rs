// Copyright 2026 STARGA Inc. Licensed under the Apache License, Version 2.0.
//
//! A small f64 reference evaluator for the tensor instructions of the gradient
//! tests. It follows each definition and stops on an instruction it does not know.

use std::collections::BTreeMap;

use libmind::ir::{BinOp, IRModule, IndexSpec, Instr, SliceSpec, ValueId};
use libmind::types::{ConvPadding, DType, ShapeDim};

#[derive(Debug, Clone, PartialEq)]
pub struct Dense {
    pub dims: Vec<usize>,
    pub data: Vec<f64>,
}

pub type Values = BTreeMap<ValueId, Dense>;

pub fn known(shape: &[ShapeDim]) -> Vec<usize> {
    let known = shape.iter().map(|dim| match dim {
        ShapeDim::Known(n) => *n,
        ShapeDim::Sym(name) => panic!("extent `{name}` has no number"),
    });
    known.collect()
}

fn positions(dims: &[usize]) -> Vec<Vec<usize>> {
    dims.iter().fold(vec![vec![]], |all, &n| {
        let extend = |at: Vec<usize>| (0..n).map(move |i| [at.clone(), vec![i]].concat());
        all.into_iter().flat_map(extend).collect()
    })
}

impl Dense {
    pub fn build(dims: Vec<usize>, value: impl Fn(&[usize]) -> f64) -> Self {
        let data = positions(&dims).iter().map(|at| value(at)).collect();
        Self { dims, data }
    }

    fn offset(&self, at: &[usize]) -> usize {
        assert_eq!(at.len(), self.dims.len(), "rank of an index");
        let step = |sum: usize, (i, n): (&usize, &usize)| {
            assert!(i < n, "index {at:?} is outside of {:?}", self.dims);
            sum * n + i
        };
        at.iter().zip(&self.dims).fold(0, step)
    }

    fn at(&self, at: &[usize]) -> f64 {
        self.data[self.offset(at)]
    }

    /// Read at a position of a broadcast result.
    fn repeated(&self, at: &[usize]) -> f64 {
        let own = &at[at.len() - self.dims.len()..];
        let own = own.iter().zip(&self.dims);
        let own: Vec<usize> = own.map(|(&i, &n)| if n == 1 { 0 } else { i }).collect();
        self.at(&own)
    }

    fn reshaped(&self, dims: Vec<usize>) -> Self {
        assert_eq!(
            self.data.len(),
            dims.iter().product::<usize>(),
            "elements of a reshape"
        );
        let data = self.data.clone();
        Self { dims, data }
    }
}

fn broadcast(l: &Dense, r: &Dense, f: impl Fn(f64, f64) -> f64) -> Dense {
    let rank = l.dims.len().max(r.dims.len());
    let pad = |d: &[usize]| [vec![1; rank - d.len()], d.to_vec()].concat();
    let extents = pad(&l.dims).into_iter().zip(pad(&r.dims));
    let dims = extents.map(|(a, b)| {
        assert!(
            a == b || a == 1 || b == 1,
            "{:?} meets {:?}",
            l.dims,
            r.dims
        );
        if a == 1 { b } else { a }
    });
    Dense::build(dims.collect(), |at| f(l.repeated(at), r.repeated(at)))
}

fn reduce(x: &Dense, axes: &[i64], keepdims: bool, mean: bool) -> Dense {
    let rank = x.dims.len();
    let gone = |i: usize| axes.is_empty() || axes.iter().any(|a| from_end(*a, rank) == i);
    let all = x.dims.iter().enumerate();
    let kept = all.map(|(i, &n)| if gone(i) { 1 } else { n }).collect();
    let mut sum = Dense::build(kept, |_| 0.0);
    for at in positions(&x.dims) {
        let to: Vec<usize> = (0..at.len())
            .map(|i| if gone(i) { 0 } else { at[i] })
            .collect();
        let slot = sum.offset(&to);
        sum.data[slot] += x.at(&at);
    }
    if mean {
        let count = (x.data.len() / sum.data.len()) as f64;
        sum.data.iter_mut().for_each(|v| *v /= count);
    }
    if keepdims {
        return sum;
    }
    let left = x.dims.iter().enumerate().filter(|(i, _)| !gone(*i));
    sum.reshaped(left.map(|(_, &n)| n).collect())
}

fn transpose(x: &Dense, perm: &[i64]) -> Dense {
    let rank = x.dims.len();
    let perm: Vec<usize> = match perm {
        [] => (0..rank).rev().collect(),
        some => some.iter().map(|&p| from_end(p, rank)).collect(),
    };
    assert_eq!(perm.len(), rank, "permutation of {:?}", x.dims);
    let dims = perm.iter().map(|&p| x.dims[p]).collect();
    Dense::build(dims, |at| {
        let mut from = vec![0; rank];
        perm.iter().zip(at).for_each(|(&p, &i)| from[p] = i);
        x.at(&from)
    })
}

fn matmul(a: &Dense, b: &Dense) -> Dense {
    if a.dims.len() == 1 && b.dims.len() == 1 {
        return reduce(&broadcast(a, b, |x, y| x * y), &[], false, false);
    }
    assert_eq!((a.dims.len(), b.dims.len()), (2, 2), "matmul of matrices");
    assert_eq!(a.dims[1], b.dims[0], "inner extent of matmul");
    Dense::build(vec![a.dims[0], b.dims[1]], |at| {
        let products = (0..a.dims[1]).map(|k| a.at(&[at[0], k]) * b.at(&[k, at[1]]));
        products.sum()
    })
}

fn from_end(axis: i64, rank: usize) -> usize {
    if axis < 0 { axis + rank as i64 } else { axis }
        .try_into()
        .expect("an axis")
}

/// Position `start + i * stride` of the axis, for each `i` below `end`.
fn slice(x: &Dense, spec: &SliceSpec) -> Dense {
    let axis = from_end(spec.axis, x.dims.len());
    let (start, stride) = (spec.start as usize, spec.stride as usize);
    let end = spec.end.map_or(x.dims[axis], |end| end as usize);
    let mut dims = x.dims.clone();
    dims[axis] = (start..end).step_by(stride).count();
    Dense::build(dims, |at| {
        let mut from = at.to_vec();
        from[axis] = start + at[axis] * stride;
        x.at(&from)
    })
}

/// One position of the axis, which is then gone.
fn index(x: &Dense, spec: &IndexSpec) -> Dense {
    let axis = from_end(spec.axis, x.dims.len());
    let mut dims = x.dims.clone();
    dims.remove(axis);
    Dense::build(dims, |at| {
        let mut from = at.to_vec();
        from.insert(axis, spec.index as usize);
        x.at(&from)
    })
}

/// The strides and the padding of a convolution.
type Window = (usize, usize, ConvPadding);

/// Output extent and first padded position of one spatial axis.
fn axis(n: usize, k: usize, stride: usize, padding: ConvPadding) -> (usize, usize) {
    match padding {
        ConvPadding::Valid => ((n - k) / stride + 1, 0),
        ConvPadding::Same => {
            let out = n.div_ceil(stride);
            (out, ((out - 1) * stride + k).saturating_sub(n) / 2)
        }
    }
}

fn conv_out(x: &[usize], w: &[usize], (sh, sw, pad): Window) -> Vec<usize> {
    vec![
        x[0],
        axis(x[1], w[0], sh, pad).0,
        axis(x[2], w[1], sw, pad).0,
        w[3],
    ]
}

/// Call `term` with the input, filter and output position of each product.
fn conv_terms(
    x: &[usize],
    w: &[usize],
    (sh, sw, pad): Window,
    mut term: impl FnMut(&[usize], &[usize], &[usize]),
) {
    let first = (axis(x[1], w[0], sh, pad).1, axis(x[2], w[1], sw, pad).1);
    for o in positions(&conv_out(x, w, (sh, sw, pad))) {
        for k in positions(&w[..3]) {
            let (h, v) = (o[1] * sh + k[0], o[2] * sw + k[1]);
            let inside = h >= first.0 && v >= first.1;
            if inside && h - first.0 < x[1] && v - first.1 < x[2] {
                let from = [o[0], h - first.0, v - first.1, k[2]];
                term(&from, &[k[0], k[1], k[2], o[3]], &o);
            }
        }
    }
}

/// The value of every instruction. `leaves` replaces the data of a constant.
pub fn run(module: &IRModule, leaves: &Values) -> Values {
    let mut all = Values::new();
    for instr in &module.instrs {
        if let Some((dst, value)) = step(instr, &all, leaves) {
            all.insert(dst, value);
        }
    }
    all
}

fn step(instr: &Instr, v: &Values, leaves: &Values) -> Option<(ValueId, Dense)> {
    let number = |n: f64| Dense::build(vec![], |_| n);
    let (dst, value) = match instr {
        Instr::Output(_) | Instr::FnDef { .. } => return None,
        Instr::ConstI64(d, n) => (d, number(*n as f64)),
        Instr::ConstF64(d, n) => (d, leaves.get(d).cloned().unwrap_or_else(|| number(*n))),
        Instr::ConstTensor(d, _, shape, fill) => {
            let filled = || Dense::build(known(shape), |_| fill.expect("a tensor with data"));
            (d, leaves.get(d).cloned().unwrap_or_else(filled))
        }
        Instr::ConstDenseTensor { dst, .. } => (dst, leaves[dst].clone()),
        Instr::BinOp { dst, op, lhs, rhs } => {
            let f: fn(f64, f64) -> f64 = match op {
                BinOp::Add => |a, b| a + b,
                BinOp::Sub => |a, b| a - b,
                BinOp::Mul => |a, b| a * b,
                BinOp::Div => |a, b| a / b,
                BinOp::Lt => |a, b| f64::from(a < b),
                BinOp::Le => |a, b| f64::from(a <= b),
                BinOp::Gt => |a, b| f64::from(a > b),
                BinOp::Ge => |a, b| f64::from(a >= b),
                BinOp::Eq => |a, b| f64::from(a == b),
                BinOp::Ne => |a, b| f64::from(a != b),
                other => panic!("no reference for {other:?}"),
            };
            (dst, broadcast(&v[lhs], &v[rhs], f))
        }
        Instr::Sum {
            dst,
            src,
            axes,
            keepdims,
        } => (dst, reduce(&v[src], axes, *keepdims, false)),
        Instr::Mean {
            dst,
            src,
            axes,
            keepdims,
        } => (dst, reduce(&v[src], axes, *keepdims, true)),
        Instr::Relu { dst, src } => (dst, broadcast(&v[src], &number(0.0), f64::max)),
        Instr::ReluGrad { dst, grad, src } => {
            assert_eq!(v[grad].dims, v[src].dims, "relu_grad needs equal shapes");
            let gate = |g: f64, x: f64| if x > 0.0 { g } else { 0.0 };
            (dst, broadcast(&v[grad], &v[src], gate))
        }
        Instr::Reshape {
            dst,
            src,
            new_shape,
        } => (dst, v[src].reshaped(known(new_shape))),
        Instr::ExpandDims { dst, src, axis } => {
            let mut dims = v[src].dims.clone();
            let end = dims.len() as i64 + 1;
            dims.insert(if *axis < 0 { axis + end } else { *axis } as usize, 1);
            (dst, v[src].reshaped(dims))
        }
        Instr::Squeeze { dst, src, axes } => {
            let dims = v[src].dims.iter().enumerate();
            let stays = |(i, n): &(usize, &usize)| match axes.as_slice() {
                [] => **n != 1,
                some => !some.contains(&(*i as i64)),
            };
            let dims = dims.filter(stays).map(|(_, &n)| n).collect();
            (dst, v[src].reshaped(dims))
        }
        Instr::Transpose { dst, src, perm } => (dst, transpose(&v[src], perm)),
        Instr::Slice { dst, src, dims } => {
            (dst, dims.iter().fold(v[src].clone(), |x, d| slice(&x, d)))
        }
        Instr::Index { dst, src, indices } => (
            dst,
            indices.iter().fold(v[src].clone(), |x, i| index(&x, i)),
        ),
        Instr::Dot { dst, a, b } | Instr::MatMul { dst, a, b } => (dst, matmul(&v[a], &v[b])),
        Instr::Conv2d {
            dst,
            input,
            filter,
            stride_h,
            stride_w,
            padding,
        } => {
            let (x, w, window) = (&v[input], &v[filter], (*stride_h, *stride_w, *padding));
            let mut out = Dense::build(conv_out(&x.dims, &w.dims, window), |_| 0.0);
            conv_terms(&x.dims, &w.dims, window, |xi, wi, oi| {
                let slot = out.offset(oi);
                out.data[slot] += x.at(xi) * w.at(wi);
            });
            (dst, out)
        }
        Instr::Conv2dGradInput {
            dst,
            dy,
            filter,
            input_shape,
            stride_h,
            stride_w,
            padding,
        } => {
            let (dy, w, window) = (&v[dy], &v[filter], (*stride_h, *stride_w, *padding));
            let mut out = Dense::build(input_shape.to_vec(), |_| 0.0);
            conv_terms(input_shape, &w.dims, window, |xi, wi, oi| {
                let slot = out.offset(xi);
                out.data[slot] += dy.at(oi) * w.at(wi);
            });
            (dst, out)
        }
        Instr::Conv2dGradFilter {
            dst,
            input,
            dy,
            filter_shape,
            stride_h,
            stride_w,
            padding,
        } => {
            let (x, dy, window) = (&v[input], &v[dy], (*stride_h, *stride_w, *padding));
            let mut out = Dense::build(filter_shape.to_vec(), |_| 0.0);
            conv_terms(&x.dims, filter_shape, window, |xi, wi, oi| {
                let slot = out.offset(wi);
                out.data[slot] += dy.at(oi) * x.at(xi);
            });
            (dst, out)
        }
        other => panic!("no reference for {other:?}"),
    };
    Some((*dst, value))
}

/// The element type of a value: a bare number takes the type that it meets.
#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    Whole,
    Float,
    Element(DType),
}

fn meet(l: &Kind, r: &Kind) -> Kind {
    match (l, r) {
        (Kind::Element(a), Kind::Element(b)) => assert_eq!(a, b, "element types of two operands"),
        (Kind::Element(_), _) | (_, Kind::Whole) => {}
        _ => return r.clone(),
    }
    l.clone()
}

/// The element type of every instruction.
pub fn kinds(module: &IRModule) -> BTreeMap<ValueId, Kind> {
    let mut all: BTreeMap<ValueId, Kind> = BTreeMap::new();
    for instr in &module.instrs {
        let (dst, kind) = match instr {
            Instr::Output(_) | Instr::FnDef { .. } => continue,
            Instr::ConstI64(dst, _) => (dst, Kind::Whole),
            Instr::ConstF64(dst, _) => (dst, Kind::Float),
            Instr::ConstTensor(dst, dtype, ..) | Instr::ConstDenseTensor { dst, dtype, .. } => {
                (dst, Kind::Element(dtype.clone()))
            }
            Instr::BinOp { dst, lhs, rhs, .. } => (dst, meet(&all[lhs], &all[rhs])),
            Instr::Dot { dst, a, b } | Instr::MatMul { dst, a, b } => (dst, meet(&all[a], &all[b])),
            Instr::ReluGrad { dst, grad, src } => (dst, meet(&all[grad], &all[src])),
            Instr::Conv2d {
                dst, input, filter, ..
            } => (dst, meet(&all[input], &all[filter])),
            Instr::Conv2dGradInput {
                dst, dy, filter, ..
            } => (dst, meet(&all[dy], &all[filter])),
            Instr::Conv2dGradFilter { dst, input, dy, .. } => (dst, meet(&all[input], &all[dy])),
            Instr::Sum { dst, src, .. }
            | Instr::Mean { dst, src, .. }
            | Instr::Relu { dst, src }
            | Instr::Reshape { dst, src, .. }
            | Instr::ExpandDims { dst, src, .. }
            | Instr::Squeeze { dst, src, .. }
            | Instr::Transpose { dst, src, .. }
            | Instr::Slice { dst, src, .. }
            | Instr::Index { dst, src, .. } => (dst, all[src].clone()),
            other => panic!("no element type for {other:?}"),
        };
        all.insert(*dst, kind);
    }
    all
}
