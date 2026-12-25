//! Feature-neutral span-scoped qualified import predicates for name resolution.

#[cfg(feature = "cross-module-imports")]
pub(super) mod written;

/// The kind of a declaration that a module gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Member {
    Function,
    Constant,
    #[cfg_attr(not(feature = "cross-module-imports"), allow(dead_code))]
    Type,
}

/// The refusal of a constant, in the words of lowering.
pub(crate) const NOT_EXPORTED: &str = "name that its module does not export";

/// Is `report` the refusal of a constant that its written module does not give?
pub(crate) fn not_exported(report: &crate::diagnostics::Diagnostic) -> bool {
    report.code == crate::pipeline::MATERIALIZATION_REFUSAL_CODE
        && report.message.ends_with(NOT_EXPORTED)
}

/// The code of a bare name in a pattern that was meant as a variant or a constant.
#[cfg_attr(not(feature = "cross-module-imports"), allow(dead_code))]
pub(crate) const PATTERN_CODE: &str = "E2301";

/// The warning for a bare pattern name that is an imported constant and can be meant as a binding.
pub(crate) const PATTERN_BINDS_CODE: &str = "pattern_binds";

const HIDDEN_ARM: &str = ", so an arm behind this one can never run";

/// The report on `name`, a constant of an imported module as a pattern; `hides` a later arm or not.
#[cfg_attr(not(feature = "cross-module-imports"), allow(dead_code))]
fn constant_message(name: &str, hides: bool) -> String {
    let hidden = if hides { HIDDEN_ARM } else { "" };
    format!(
        "`{name}` is a constant of an imported module, but a bare name in a pattern binds each \
         value{hidden}; to compare, write `x if x == {name}`"
    )
}

/// Is `report` the refusal of a constant of an imported module as a bare name in a pattern?
#[cfg_attr(not(feature = "cross-module-imports"), allow(dead_code))]
pub(crate) fn pattern_constant(report: &crate::diagnostics::Diagnostic) -> bool {
    report.code == PATTERN_CODE && report.message.contains(HIDDEN_ARM)
}

/// Does the module that `name` at `span` is written with give a `kind` of that name? `None` for a
/// name that is written with no module, and without the module table.
#[cfg(feature = "cross-module-imports")]
pub(super) fn gives(span: crate::ast::Span, name: &str, kind: Member) -> Option<bool> {
    written::gives(span, name, kind)
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn gives(_span: crate::ast::Span, _name: &str, _kind: Member) -> Option<bool> {
    None
}

/// Does an import of the file give a `kind` of the bare name `name`?
#[cfg(feature = "cross-module-imports")]
pub(super) fn imported(name: &str, kind: Member) -> bool {
    written::imported(name, kind)
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn imported(_name: &str, _kind: Member) -> bool {
    false
}

/// Is the name at `span` written with a module, so that it is no local name?
#[cfg(feature = "std-surface")]
pub(crate) fn has_module(span: crate::ast::Span) -> bool {
    #[cfg(feature = "cross-module-imports")]
    {
        crate::project::active_module_table::qualified_owner(span).is_some()
    }
    #[cfg(not(feature = "cross-module-imports"))]
    {
        let _ = span;
        false
    }
}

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
    use crate::project::active_module_table::{exports, qualified_owner};
    // `lib.g` beside a module `let g`: the source names the module, so the name is the export.
    let written = || match qualified_owner(span) {
        Some(Some(owner)) => current_symbol(name) && exports(&owner, name) == Some(true),
        _ => false,
    };
    is_value(span, name) || written()
}

/// Is `lib.K` at `span` read as a value of `lib`? The build records the values of the constants,
/// `mindc check` may hold the module table alone: there a constant that two modules declare has no
/// bare name, and the written module says which is meant.
#[cfg(feature = "cross-module-imports")]
pub(super) fn is_value(span: crate::ast::Span, name: &str) -> bool {
    use crate::project::active_module_table::{
        exports, qualified_import_value, qualified_owner, withheld,
    };
    use crate::project::module_table::members::constant_given;
    // What the build asks of the module before it reads the value.
    let shows = |owner: String| {
        withheld(&owner, name)
            || exports(&owner, name) == Some(true)
            || constant_given(&owner, name).is_some()
    };
    qualified_import_value(span, name)
        || qualified_owner(span).flatten().is_some_and(shows)
            && gives(span, name, Member::Constant) == Some(true)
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
