// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `::` path expressions.
//!
//! A `Type::Variant` path keeps the full path as the callee or identifier; the
//! type checker resolves it. A path whose head is an imported module (`m::f(x)`,
//! `m::K`) is the same reference as `m.f(x)` / `m.K` and desugars the same way:
//! to the bare member, with the qualifier recorded for the formatter. Kept as
//! `m::f`, the callee reached MLIR as the symbol `@m::f`, which `mlir-opt`
//! rejects, and the callee's signature (its `f64` parameters) was never found.

use super::{P, ParseError};
use crate::ast::{Literal, Node, Span};

impl P<'_> {
    /// The path `ident` at `start` as the project names the variant of an enum that it has twice. A
    /// local that wins at the dot (`local_heads.rs`) keeps its words.
    pub(super) fn variant_path(&self, ident: String, start: usize) -> String {
        let key = (!self.local_heads.contains(&start)).then(|| self.module_variant_key(&ident));
        key.flatten().unwrap_or(ident)
    }

    /// `S.go(5)` where the file has `use pa.S;` for an enum and `import S;` for a file: a member that
    /// is no variant of the enum is one of the import, as for an import without the enum. A value asks
    /// for a second import of that last name, so a misspelt `S.R` keeps the message about variants.
    pub(super) fn import_keeps(&self, head: &str, member: &str) -> bool {
        let ends = |path: &&String| path.rsplit('.').next() == Some(head);
        let variant = member.split('.').next().unwrap_or(member);
        let next = self.b[self.pos..].iter().find(|b| !b" \t".contains(b));
        cfg!(feature = "cross-module-imports")
            && self.imports.iter().any(|name| name == head)
            && !self.enum_names.contains(head)
            && self.enum_scope.unit_variant_key(head, variant).is_none()
            && (next == Some(&b'(') || self.import_paths.iter().filter(ends).count() > 1)
    }

    pub(super) fn parse_path_expr(
        &mut self,
        ident: String,
        start: usize,
    ) -> Result<Node, ParseError> {
        let member = self.imported_module_member(&ident);
        if self.at(b'(') {
            let mut node = self.parse_generic_call(ident, start)?;
            self.capture_path_call(&node);
            if let (Some((qualifier, member)), Node::Call { callee, span, .. }) =
                (member, &mut node)
            {
                *callee = member;
                self.record_path_qualifier(*span, &qualifier);
            }
            Ok(node)
        } else if self.at(b'{') && self.struct_lit_body_ahead() {
            self.parse_struct_literal(ident, start)
        } else {
            let span = Span::new(start, self.pos);
            self.capture_path_value(&ident, span);
            match member {
                Some((qualifier, member)) => {
                    self.record_path_qualifier(span, &qualifier);
                    Ok(Node::Lit(Literal::Ident(member), span))
                }
                None => Ok(Node::Lit(Literal::Ident(ident), span)),
            }
        }
    }

    /// `(qualifier, member)` when `ident` is `qualifier::member` and `qualifier`
    /// names an imported module (`m`, or a dotted import path written `a::b`).
    fn imported_module_member(&self, ident: &str) -> Option<(String, String)> {
        let (qualifier, member) = ident.rsplit_once("::")?;
        let plain = !member.is_empty()
            && member
                .bytes()
                .all(|b| b == b'_' || b.is_ascii_alphanumeric());
        let dotted = qualifier.replace("::", ".");
        let imported =
            self.imports.iter().any(|m| m == qualifier) || self.import_paths.contains(&dotted);
        (plain && imported).then(|| (qualifier.to_string(), member.to_string()))
    }

    fn record_path_qualifier(&mut self, span: Span, qualifier: &str) {
        self.record_qualifier(span, qualifier);
        self.spelling.path_qualifiers.push(span);
    }
}

/// `E::V` for `crate.m::E::V`, the name of a variant of an enum that the project has twice.
pub(super) fn without_owner(name: &str) -> &str {
    let owner = name
        .rfind("::")
        .and_then(|end| name[..end].rfind(['.', ':']));
    owner.map_or(name, |at| &name[at + 1..])
}
