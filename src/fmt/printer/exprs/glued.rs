// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The float that is written as a whole number: `1` in `1./4.0`, which is `1.0 ./ 4.0`.

use super::Printer;
use crate::ast::{Literal, Node};

/// Does `node` end in such a float?
pub(super) fn float(p: &Printer, node: &Node) -> bool {
    match node {
        Node::Lit(Literal::Float(_), span) => {
            let text = p.text(p.start(node), span.end());
            text.bytes().all(|b| b.is_ascii_digit() || b == b'_')
        }
        Node::Binary { right, .. }
        | Node::Logical { right, .. }
        | Node::TensorElemwise { rhs: right, .. }
        | Node::TensorMatmul { rhs: right, .. }
        | Node::Neg { operand: right, .. }
        | Node::Not { operand: right, .. }
        | Node::BitNot { operand: right, .. } => float(p, right),
        #[cfg(feature = "std-surface")]
        Node::Bitwise { right, .. } => float(p, right),
        _ => false,
    }
}
