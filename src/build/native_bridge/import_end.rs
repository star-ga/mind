// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The end of an `import` item on the native path.

use crate::project::toolchain_pin::MLIR_OR;

/// The `import`/`use` items whose extent the frozen compiler reads differently.
///
/// The Rust parser treats the `;` after an import path as optional; the frozen compiler's
/// `parse_use` (`examples/mindc_mind/main.mind`, `skip_to_semi`) ends the item at the next `;`
/// TOKEN, wherever that is. The two agree exactly when the first non-whitespace byte at or after
/// the Rust item's end is that `;`. Anything else -- a newline then `fn main`, a comment, end of
/// input -- makes the frozen parse swallow source the Rust parse admitted as separate items.
///
/// Every `Import` node is checked, at any depth (a statement-position import is consumed with the
/// same scan). A comment between the path and its `;` is refused although harmless: over-refusal is
/// the safe direction here.
pub(super) fn unterminated_imports(ast: &crate::ast::Module, text: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    for item in &ast.items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| {
            if let crate::ast::Node::Import { span, .. } = node {
                let end = span.end().min(text.len());
                let start = span.start().min(end);
                let next = text[end..].iter().find(|b| !b.is_ascii_whitespace());
                let terminated = text[..end].last() == Some(&b';') || next == Some(&b';');
                if !terminated {
                    out.push(
                        String::from_utf8_lossy(&text[start..end])
                            .trim()
                            .to_string(),
                    );
                }
            }
        });
    }
    out
}

pub(super) fn unterminated_import_refusal(path: &str, items: &[String]) -> String {
    format!(
        "`{path}`: import item(s) {items:?} are not `;`-terminated. The frozen native \
         compiler ends an `import`/`use` item at the next `;` token, so it would swallow \
         the items that follow (including `main`) and emit a different program than the \
         one admitted. Write the `;` (e.g. `import helper;`){MLIR_OR}. No artifact \
         written. (native.import_not_semicolon_terminated)"
    )
}
