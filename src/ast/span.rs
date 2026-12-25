// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Source positions: the span of a node and how it is read.

use super::Node;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    start: usize,
    end: usize,
}

impl Span {
    pub fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    pub fn start(&self) -> usize {
        self.start
    }

    pub fn end(&self) -> usize {
        self.end
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spanned<T> {
    pub node: T,
    pub span: Span,
}

impl<T> Spanned<T> {
    pub fn new(node: T, span: Span) -> Self {
        Self { node, span }
    }
}

impl Node {
    pub fn span(&self) -> Span {
        match self {
            Node::Lit(_, span)
            | Node::Binary { span, .. }
            | Node::Paren(_, span)
            | Node::Tuple { span, .. }
            | Node::Call { span, .. }
            | Node::CallGrad { span, .. }
            | Node::CallTensorSum { span, .. }
            | Node::CallTensorMean { span, .. }
            | Node::CallReshape { span, .. }
            | Node::CallExpandDims { span, .. }
            | Node::CallSqueeze { span, .. }
            | Node::CallTranspose { span, .. }
            | Node::CallIndex { span, .. }
            | Node::CallSlice { span, .. }
            | Node::CallSliceStride { span, .. }
            | Node::CallGather { span, .. }
            | Node::CallDot { span, .. }
            | Node::CallMatMul { span, .. }
            | Node::TensorMatmul { span, .. }
            | Node::TensorElemwise { span, .. }
            | Node::CallTensorRelu { span, .. }
            | Node::CallTensorRand { span, .. }
            | Node::CallTensorConv2d { span, .. }
            | Node::Let { span, .. }
            | Node::Assign { span, .. }
            | Node::LetTuple { span, .. }
            | Node::FnDef(_, span)
            | Node::Return { span, .. }
            | Node::Block { span, .. }
            | Node::If { span, .. }
            | Node::Import { span, .. }
            | Node::ArrayLit { span, .. }
            | Node::MapLit { span, .. }
            | Node::SetLit { span, .. }
            | Node::For { span, .. }
            | Node::ForEach { span, .. }
            | Node::Print { span, .. }
            | Node::Neg { span, .. }
            | Node::Not { span, .. }
            | Node::BitNot { span, .. }
            | Node::MethodCall { span, .. }
            | Node::FieldAccess { span, .. }
            | Node::Const { span, .. }
            | Node::ExternConst { span, .. }
            | Node::TypeAlias { span, .. }
            | Node::Export { span, .. }
            | Node::StructDef { span, .. }
            | Node::StructLit { span, .. }
            | Node::IndexAccess { span, .. }
            | Node::SliceRange { span, .. }
            | Node::IndexAssign { span, .. }
            | Node::FieldAssign { span, .. }
            | Node::EnumDef { span, .. }
            | Node::Assert { span, .. }
            | Node::As { span, .. }
            | Node::Logical { span, .. }
            | Node::Match { span, .. }
            | Node::Try { span, .. }
            | Node::Ref { span, .. }
            | Node::ExternBlock { span, .. } => *span,
            #[cfg(feature = "std-surface")]
            Node::Bitwise { span, .. } => *span,
            #[cfg(feature = "std-surface")]
            Node::While { span, .. } => *span,
            #[cfg(feature = "std-surface")]
            Node::Break { span } | Node::Continue { span } => *span,
            #[cfg(feature = "std-surface")]
            Node::Region { span, .. } => *span,
            Node::Closure(_, span) => *span,
            Node::TraitDef { span, .. } | Node::ImplBlock { span, .. } => *span,
        }
    }

    pub fn span_start(&self) -> usize {
        self.span().start()
    }

    pub fn span_end(&self) -> usize {
        self.span().end()
    }
}
