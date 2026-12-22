// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The named refusals of a constant element or fill.

use super::MaterializationRefusal;

/// The named refusals of a constant element or fill (spec 3.2 and 3.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstRefusal {
    NonConstant,
    Q16OutOfRange,
    Q16Unsupported,
    InexactIntegerFill,
    DenseLeafCount,
    RaggedNest,
}

impl From<crate::opt::fold::ConstElem> for ConstRefusal {
    fn from(elem: crate::opt::fold::ConstElem) -> Self {
        match elem {
            crate::opt::fold::ConstElem::NonConstant => Self::NonConstant,
            crate::opt::fold::ConstElem::Q16OutOfRange => Self::Q16OutOfRange,
        }
    }
}

impl ConstRefusal {
    /// The refusal for `operation` at source span `start..end`.
    pub fn at(self, operation: &'static str, start: usize, end: usize) -> MaterializationRefusal {
        match self {
            Self::NonConstant => MaterializationRefusal::NonConstantElement {
                operation,
                start,
                end,
            },
            Self::Q16OutOfRange => MaterializationRefusal::Q16ConstantOutOfRange {
                operation,
                start,
                end,
            },
            Self::Q16Unsupported => MaterializationRefusal::Q16Unsupported {
                operation,
                start,
                end,
            },
            Self::InexactIntegerFill => MaterializationRefusal::InexactIntegerFill {
                operation,
                start,
                end,
            },
            Self::DenseLeafCount => MaterializationRefusal::DenseLeafCount {
                operation,
                start,
                end,
            },
            Self::RaggedNest => MaterializationRefusal::RaggedNest {
                operation,
                start,
                end,
            },
        }
    }
}
