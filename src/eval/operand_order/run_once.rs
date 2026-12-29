// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a second evaluation, or another order, can change.

use crate::ast::{BinOp, Literal, Node};
use crate::type_checker::nerve_walk;

/// A call of a function, of a method or of a tensor operation.
fn call(node: &Node) -> bool {
    matches!(
        node,
        Node::Call { .. }
            | Node::MethodCall { .. }
            | Node::CallGrad { .. }
            | Node::CallTensorSum { .. }
            | Node::CallTensorMean { .. }
            | Node::CallReshape { .. }
            | Node::CallExpandDims { .. }
            | Node::CallSqueeze { .. }
            | Node::CallTranspose { .. }
            | Node::CallIndex { .. }
            | Node::CallSlice { .. }
            | Node::CallSliceStride { .. }
            | Node::CallGather { .. }
            | Node::CallDot { .. }
            | Node::CallMatMul { .. }
            | Node::CallTensorRelu { .. }
            | Node::CallTensorRand { .. }
            | Node::CallTensorConv2d { .. }
            | Node::TensorMatmul { .. }
            | Node::TensorElemwise { .. }
    )
}

/// A read of an element: a loop over a list reads each one.
fn element(node: &Node) -> bool {
    matches!(
        node,
        Node::IndexAccess { .. } | Node::SliceRange { .. } | Node::ForEach { .. }
    )
}

/// A read of memory that a store or a call can change.
fn place(node: &Node) -> bool {
    element(node) || matches!(node, Node::FieldAccess { .. })
}

/// A call, or a store into a field or an element.
fn store(node: &Node) -> bool {
    call(node) || matches!(node, Node::FieldAssign { .. } | Node::IndexAssign { .. })
}

/// Something that is seen when it runs at another time: a call, a store, a line of output, a
/// check that can stop the program, or a jump out.
fn act(node: &Node) -> bool {
    store(node)
        || matches!(
            node,
            Node::Return { .. }
                | Node::Try { .. }
                | Node::Print { .. }
                | Node::Assert { .. }
                | Node::Break { .. }
                | Node::Continue { .. }
        )
}

/// Does `node` read a field or an element?
pub(in crate::eval) fn reads_place(node: &Node) -> bool {
    nerve_walk::any(node, &place)
}

/// Does `node` do something that is seen when it runs at another time?
pub(in crate::eval) fn acts(node: &Node) -> bool {
    nerve_walk::any(node, &act)
}

/// Can `node` change memory that is read behind it? Each call counts.
pub(in crate::eval) fn changes(node: &Node) -> bool {
    nerve_walk::any(node, &store)
}

/// Can the evaluation of `node` stop the program by itself: at a division, at an element that a
/// list does not have, or in a loop without an end?
pub(in crate::eval) fn stops(node: &Node) -> bool {
    let divides = |right: &Node| match right {
        Node::Lit(Literal::Int(number), _) => *number == 0,
        Node::Lit(Literal::Float(_), _) => false,
        _ => true,
    };
    nerve_walk::any(node, &|node: &Node| match node {
        Node::Binary {
            op: BinOp::Div | BinOp::Mod,
            right,
            ..
        } => divides(right),
        Node::While { .. } => true,
        _ => element(node),
    })
}

/// Can one see whether `node` ran before or after a line of output?
pub(in crate::eval) fn seen(node: &Node) -> bool {
    acts(node) || stops(node)
}

/// Must `value` be evaluated once, into a hidden binding, before `later` runs? It must when a
/// second evaluation is seen (`acts`: a call, a store, a line of output), or when it reads a field
/// or an element and `later` calls something or stores what is read: a field of that name, or an
/// element.
// shortcut: each call in `later` counts, also one that stores nothing, and a field is known by
// its name alone; then only the bytes of the program differ. Ask what the called function does,
// and the type of the receiver, when both are known here.
pub(in crate::eval) fn must_hold<'a>(
    value: &Node,
    later: impl IntoIterator<Item = &'a Node>,
) -> bool {
    if acts(value) {
        return true;
    }
    if !reads_place(value) {
        return false;
    }
    let of_element = nerve_walk::any(value, &element);
    let same_field = |stored: &String| {
        nerve_walk::any(
            value,
            &|node: &Node| matches!(node, Node::FieldAccess { field, .. } if field == stored),
        )
    };
    let changed = |node: &Node| match node {
        Node::FieldAssign { field, .. } => same_field(field),
        Node::IndexAssign { .. } => of_element,
        _ => call(node),
    };
    later
        .into_iter()
        .any(|node| nerve_walk::any(node, &changed))
}

#[cfg(test)]
mod tests {
    use super::must_hold;
    use crate::ast::{Literal, Node, Span};

    fn at() -> Span {
        Span::new(0, 0)
    }

    fn name(text: &str) -> Box<Node> {
        Box::new(Node::Lit(Literal::Ident(text.to_string()), at()))
    }

    fn field(of: &str) -> Node {
        Node::FieldAccess {
            receiver: name("s"),
            field: of.to_string(),
            span: at(),
        }
    }

    fn element() -> Node {
        Node::IndexAccess {
            receiver: name("a"),
            index: name("i"),
            span: at(),
        }
    }

    fn field_store(of: &str) -> Node {
        Node::FieldAssign {
            receiver: name("s"),
            field: of.to_string(),
            value: name("v"),
            span: at(),
        }
    }

    fn element_store() -> Node {
        Node::IndexAssign {
            receiver: name("a"),
            index: name("i"),
            value: name("v"),
            span: at(),
        }
    }

    #[test]
    fn a_read_is_held_only_for_a_store_that_can_change_it() {
        assert!(must_hold(&field("n"), [&field_store("n")]));
        assert!(!must_hold(&field("n"), [&field_store("m")]));
        assert!(!must_hold(&field("n"), [&element_store()]));
        assert!(must_hold(&element(), [&element_store()]));
        assert!(!must_hold(&element(), [&field_store("n")]));
        assert!(!must_hold(&*name("n"), [&element_store()]));
        assert!(must_hold(&field_store("n"), []));
    }
}
