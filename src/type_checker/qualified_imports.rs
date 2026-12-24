//! Feature-neutral span-scoped qualified import predicates for name resolution.

#[cfg(feature = "cross-module-imports")]
pub(super) fn current_symbol(name: &str) -> bool {
    crate::project::active_module_table::current_symbol_exported(name)
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn current_symbol(_name: &str) -> bool {
    false
}

#[cfg(feature = "cross-module-imports")]
pub(super) fn value(span: crate::ast::Span, name: &str) -> bool {
    use crate::project::active_module_table::{exports, qualified_import_value, qualified_owner};
    // `lib.g` beside a module `let g`: the source names the module, so the name is the export.
    let written = || match qualified_owner(span) {
        Some(Some(owner)) => current_symbol(name) && exports(&owner, name) == Some(true),
        _ => false,
    };
    qualified_import_value(span, name) || written()
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn value(_span: crate::ast::Span, _name: &str) -> bool {
    false
}

#[cfg(feature = "cross-module-imports")]
pub(super) fn call(span: crate::ast::Span, name: &str) -> bool {
    crate::project::active_module_table::qualified_import_fn(span, name).is_some()
        || crate::project::active_module_table::qualified_import_value(span, name)
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn call(_span: crate::ast::Span, _name: &str) -> bool {
    false
}
