// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The pointer casts that the native compiler refuses.
//!
//! It makes a pointer only from a value that it proves to be a word of 64 bits
//! (`nb_ptrc_src_w64` in `examples/mindc_mind/main.mind`), and it gives a pointer back only as such
//! a word. Its refusal of each other cast says `unsupported construct`, with no reason and no place.
//! The lane has no such proof, so it takes these programs. Behind a refusal the source walk goes
//! over the program again and names the first cast that is surely none of a word (`refused_form`).

use super::admit::Source;
use super::types::Ty;
use crate::ast::{Literal, Node, TypeAnn};
use std::collections::BTreeMap;

impl Source<'_> {
    /// The key of the cast of `value`, which has the type `from`, to `to`, when the compiler has
    /// refused the program and takes no such cast.
    pub(super) fn refused_cast(
        &mut self,
        value: &Node,
        from: Ty,
        to: &TypeAnn,
        env: &mut BTreeMap<String, Ty>,
    ) -> Option<&'static str> {
        self.callees.records.behind_refusal.then_some(())?;
        let mut bare = value;
        while let Node::Paren(inner, _) = bare {
            bare = inner;
        }
        match (to, from) {
            // A number that is written out is a word to the compiler, `true` too.
            _ if matches!(bare, Node::Lit(Literal::Int(_), _)) => None,
            (TypeAnn::RawPtr { .. }, Ty::I32 | Ty::U32 | Ty::Small(_))
            | (TypeAnn::ScalarI32 | TypeAnn::ScalarU32, Ty::Ptr) => Some("lane.type.int_width"),
            (TypeAnn::RawPtr { .. }, _) if from == Ty::Bool || self.is_truth(bare, env) => {
                Some("lane.bool.width")
            }
            (TypeAnn::RawPtr { .. }, _) if matches!(bare, Node::FieldAccess { .. }) => {
                Some("lane.source.cast")
            }
            _ => None,
        }
    }
}
