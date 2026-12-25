// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type `tensor<sparse[layout], element[shape]>` after its `tensor<`.

use super::{P, ParseError};
use crate::ast::TypeAnn;

impl P<'_> {
    /// Parse `sparse[layout], element_type[shape]>` after the cursor sits just
    /// past the `tensor<` prefix.  The `<` has already been consumed.
    ///
    /// Grammar (inside the outer `< >`):
    ///   `sparse` `[` layout_name `]` `,` type_ann ( dim_list_brackets )? `>`
    ///
    /// `layout_name` is one of: `csr`, `csc`, `coo`, `bsr`.
    pub(super) fn parse_sparse_tensor_type(&mut self) -> Result<TypeAnn, ParseError> {
        // "sparse" keyword already confirmed by lookahead; consume it.
        self.pos += 6; // "sparse"
        self.skip_ws();
        self.expect(b'[')?;
        self.skip_ws();
        let layout_name = self
            .word()
            .ok_or_else(|| self.err("expected sparse layout name (csr, csc, coo, bsr)".into()))?;
        let layout = match layout_name {
            "csr" => crate::ast::SparseLayout::Csr,
            "csc" => crate::ast::SparseLayout::Csc,
            "coo" => crate::ast::SparseLayout::Coo,
            "bsr" => crate::ast::SparseLayout::Bsr,
            other => {
                return Err(self.err(format!(
                    "unknown sparse layout `{other}` — expected one of: csr, csc, coo, bsr"
                )));
            }
        };
        self.skip_ws();
        self.expect(b']')?;
        self.skip_ws();
        self.expect(b',')?;
        self.skip_ws();
        // Element type — can be any valid type annotation.
        let element = self.type_ann()?;
        self.skip_ws();
        // Optional shape `[d0, d1, ...]` expressed as ShapeDim strings and
        // then parsed into the ShapeDim vector via the existing dim_list logic.
        let shape = if self.at(b'[') {
            self.parse_sparse_shape()?
        } else {
            Vec::new()
        };
        self.skip_ws();
        self.expect(b'>')?;
        Ok(TypeAnn::SparseTensor {
            layout,
            element: Box::new(element),
            shape,
        })
    }

    /// Parse a shape list `[d0, d1, ...]` for a sparse tensor type, returning
    /// `Vec<ShapeDim>`.  Dimension tokens are either decimal integers (Known)
    /// or identifiers (Sym via a leaked `&'static str` — same convention as
    /// the rest of mindc's type system).
    fn parse_sparse_shape(&mut self) -> Result<Vec<crate::types::ShapeDim>, ParseError> {
        self.expect(b'[')?;
        let mut dims = Vec::new();
        self.skip_ws();
        if self.at(b']') {
            self.pos += 1;
            return Ok(dims);
        }
        loop {
            self.skip_ws();
            let dim = self.parse_one_shape_dim()?;
            dims.push(dim);
            self.skip_ws();
            if !self.eat(b',') {
                break;
            }
        }
        self.skip_ws();
        self.expect(b']')?;
        Ok(dims)
    }

    /// Parse one shape dimension: a decimal integer → `Known(n)`, or an
    /// identifier → `Sym` (leaked to `'static`; matches existing convention).
    fn parse_one_shape_dim(&mut self) -> Result<crate::types::ShapeDim, ParseError> {
        if let Some(d) = self.digits() {
            let n: usize = d
                .parse()
                .map_err(|_| self.err("shape dim overflow".into()))?;
            return Ok(crate::types::ShapeDim::Known(n));
        }
        if let Some(name) = self.word() {
            // Leak to 'static — same pattern as the rest of mindc's ShapeDim::Sym usage.
            let leaked: &'static str = Box::leak(name.to_string().into_boxed_str());
            return Ok(crate::types::ShapeDim::Sym(leaked));
        }
        Err(self.err("expected shape dimension (integer or identifier)".into()))
    }
}
