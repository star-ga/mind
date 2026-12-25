// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which operation of a loss hands no gradient on to a wanted name.
//!
//! The answer comes from the backward pass itself: each operation takes its
//! step alone, with the value 1 in every operand and in the gradient of its
//! result. An operand that gets no value then has no rule. So the refusal and
//! the values can not disagree, and there is no second list of operations.
//
// Rust today; the MIND replacement is the autodiff pass of the self-hosted compiler.

use std::collections::{BTreeMap, HashMap};

use super::{NodeId, Op, Tape, TensorVal, backward};
use crate::ast::{BinOp, Node, Span, TensorElemOp};

pub(crate) use crate::diagnostics::capability::GRADIENT_NOT_PROVIDED as UNSUPPORTED_OPERATION_CODE;

/// The operation of the source that a node of the tape was made from.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Origin {
    name: &'static str,
    /// A call: the call. An operator: what stands between its operands.
    span: Span,
}

impl Origin {
    pub(super) fn of(node: &Node) -> Self {
        let between = |l: &Node, r: &Node| Span::new(l.span().end(), r.span().start());
        let (name, span) = match node {
            Node::CallIndex { .. } => ("tensor.index", node.span()),
            Node::CallSlice { .. } => ("tensor.slice", node.span()),
            Node::CallSliceStride { .. } => ("tensor.slice_stride", node.span()),
            Node::CallGather { .. } => ("tensor.gather", node.span()),
            Node::CallTensorConv2d { .. } => ("tensor.conv2d", node.span()),
            Node::CallTensorMean { .. } => ("tensor.mean", node.span()),
            Node::CallDot { .. } => ("tensor.dot", node.span()),
            Node::CallMatMul { .. } => ("tensor.matmul", node.span()),
            Node::TensorMatmul { lhs, rhs, .. } => ("@", between(lhs, rhs)),
            Node::TensorElemwise { op, lhs, rhs, .. } => {
                let name = match op {
                    TensorElemOp::Add => ".+",
                    TensorElemOp::Sub => ".-",
                    TensorElemOp::Mul => ".*",
                    TensorElemOp::Div => "./",
                };
                (name, between(lhs, rhs))
            }
            Node::Binary {
                op, left, right, ..
            } => {
                let name = match op {
                    BinOp::Add => "+",
                    BinOp::Sub => "-",
                    BinOp::Mul => "*",
                    BinOp::Div => "/",
                    _ => "operator",
                };
                (name, between(left, right))
            }
            _ => ("tensor operation", node.span()),
        };
        Self { name, span }
    }

    pub(crate) fn message(&self) -> String {
        let name = self.name;
        format!("autodiff: unsupported operation `{name}`: its gradient is not provided")
    }

    /// The place of the operation. Closing parentheses and comments may stand
    /// before an operator.
    pub(crate) fn place(&self, src: &str) -> Span {
        if self.name.starts_with(char::is_alphabetic) {
            return self.span;
        }
        let end = self.span.end();
        let mut rest = src.get(self.span.start()..end).unwrap_or("");
        loop {
            rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ')');
            let Some(comment) = rest.strip_prefix("//") else {
                break;
            };
            rest = comment.find('\n').map_or("", |line| &comment[line..]);
        }
        let start = end - rest.len();
        Span::new(start, (start + self.name.len()).min(end))
    }
}

impl Tape {
    /// The operation nearest to the loss that gives no value to an operand
    /// which leads to a wanted name. A name that the loss does not use, and one
    /// that stands above the operation, are not reached.
    pub(crate) fn operation_without_a_rule(
        &self,
        loss: NodeId,
        wanted: &BTreeMap<String, NodeId>,
    ) -> Option<Origin> {
        let mut nodes = self.nodes.clone();
        nodes.iter_mut().for_each(|node| node.fill = Some(1.0));
        let ones = Tape {
            nodes,
            origins: HashMap::new(),
        };
        // An operand stands before the operation that reads it.
        let mut leads = vec![false; ones.nodes.len()];
        wanted.values().for_each(|id| leads[id.0] = true);
        let mut steps = Vec::with_capacity(ones.nodes.len());
        for (at, node) in ones.nodes.iter().enumerate() {
            let one = TensorVal::new(node.dtype.clone(), node.shape.clone(), Some(1.0));
            let mut adj = HashMap::from([(NodeId(at), one)]);
            backward(
                &mut adj,
                &ones,
                at..at + 1,
                &HashMap::new(),
                &HashMap::new(),
            );
            adj.remove(&NodeId(at));
            // With buffers a convolution of two wanted names gives values that no fill shows.
            let real = cfg!(feature = "cpu-buffers")
                && matches!(node.op, Op::Conv2d { x, w, .. }
                    if [x, w].iter().all(|id| wanted.values().any(|name| name == id)));
            adj.retain(|operand, _| leads[operand.0]);
            leads[at] |= !adj.is_empty();
            let lost = !real && adj.values().any(|grad| grad.fill.is_none());
            steps.push((lost, adj.into_keys().collect::<Vec<_>>()));
        }
        let mut on_path = vec![false; ones.nodes.len()];
        on_path[loss.0] = true;
        for (at, (lost, operands)) in steps.iter().enumerate().rev() {
            if on_path[at] {
                if *lost {
                    return self.origins.get(&NodeId(at)).copied();
                }
                operands.iter().for_each(|id| on_path[id.0] = true);
            }
        }
        None
    }
}
