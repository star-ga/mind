//! Lowering-time module-level `const` tables (module consts, their declared types, the
//! whole-project cross-module table, and the in-flight resolving set). Moved verbatim out of
//! `ir/mod.rs` (a pure move: same items, same thread-locals, re-exported from `crate::ir`).

thread_local! {
    /// Module-level `const NAME = value` table for the current `lower_to_ir`
    /// pass. A purely lowering-time inlining table — consts are substituted at
    /// each `Lit(Ident)` use site, so the table is NEVER serialised into mic@3
    /// and the keystone (which declares no module consts) stays byte-identical.
    static MODULE_CONSTS: std::cell::RefCell<
        std::collections::BTreeMap<String, crate::ast::Node>,
    > = const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    /// Names of consts currently being inlined — guards `const A = B; const B = A`
    /// from recursing forever (fail-loud at the use site instead).
    /// The innermost stands last.
    static RESOLVING_CONSTS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
    /// Declared TYPE of each module-level `const` (when annotated), so a method
    /// receiver that is a const of collection type (`BACKEND_AVAILABILITY.get(p)`
    /// where `const BACKEND_AVAILABILITY: map<…>`) resolves its sentinel / value
    /// type. Lowering-time only; never serialised.
    static MODULE_CONST_TYPES: std::cell::RefCell<
        std::collections::BTreeMap<String, crate::ast::TypeAnn>,
    > = const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

/// Install the declared types of module-level consts for the current pass.
pub fn set_module_const_types(types: std::collections::BTreeMap<String, crate::ast::TypeAnn>) {
    MODULE_CONST_TYPES.with(|c| *c.borrow_mut() = types);
}

/// Look up a module const's declared TypeAnn by name, or `None`.
pub fn module_const_type(name: &str) -> Option<crate::ast::TypeAnn> {
    MODULE_CONST_TYPES.with(|c| c.borrow().get(name).cloned())
}

/// Install the module-level const table for the current lowering pass, with the constants that
/// the imports of the module decide.
pub fn set_module_consts(consts: std::collections::BTreeMap<String, crate::ast::Node>) {
    #[cfg(feature = "cross-module-imports")]
    let consts = crate::project::active_module_table::owned_consts::for_reader(consts);
    MODULE_CONSTS.with(|c| *c.borrow_mut() = consts);
}

/// Reset the const table (and the in-flight resolving set) to empty after the
/// pass so a subsequent compile starts clean.
pub fn clear_module_consts() {
    MODULE_CONSTS.with(|c| c.borrow_mut().clear());
    RESOLVING_CONSTS.with(|c| c.borrow_mut().clear());
}

thread_local! {
    /// Whole-project cross-module `const NAME = value` table. The project
    /// builder seeds this ONCE from EVERY project source before the per-file
    /// compile loop (mirroring `set_global_enums`), so a module that references
    /// a SIBLING module's `pub const` (e.g. mind-nerve's `MAX_REQUEST_TOKENS`
    /// defined in `src.lib`, used bare in `src.tokenizer`) inlines the sibling's
    /// value at its use site instead of hitting the undefined-identifier
    /// fail-closed panic in `lower_expr`. The per-module `MODULE_CONSTS` table
    /// takes precedence (a local const shadows a same-named sibling). Empty on
    /// the single-file / default-feature path (never seeded), so `module_const_value`
    /// stays byte-identical there and the keystone (declares no cross-module
    /// consts) is unaffected. Lowering-time inlining only — never serialised.
    static PROJECT_CONSTS: std::cell::RefCell<
        std::collections::BTreeMap<String, crate::ast::Node>,
    > = const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    /// The values that the module that is lowered wrote its types into, and only those. The
    /// values as the builder gave them stay in `PROJECT_CONSTS`, shared by every module, so
    /// what one file wrote into a value never reaches the next.
    static TYPED_CONSTS: std::cell::RefCell<
        std::collections::BTreeMap<String, crate::ast::Node>,
    > = const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

/// Install the whole-project cross-module const table for the current build.
/// Called once by the project builder before the per-file compile loop.
pub fn set_project_consts(consts: std::collections::BTreeMap<String, crate::ast::Node>) {
    TYPED_CONSTS.with(|c| c.borrow_mut().clear());
    PROJECT_CONSTS.with(|c| *c.borrow_mut() = consts);
}

/// Replace each constant expression of the cross-module table for which `typed` gives a new one,
/// from the value as it was given.
pub fn map_project_consts(typed: &dyn Fn(&crate::ast::Node) -> Option<crate::ast::Node>) {
    TYPED_CONSTS.with(|c| c.borrow_mut().clear());
    let changed: std::collections::BTreeMap<String, crate::ast::Node> = PROJECT_CONSTS.with(|c| {
        let given = c.borrow();
        let each = given.iter().filter_map(|(name, value)| match value {
            crate::ast::Node::Lit(..) => None,
            _ => Some((name.clone(), typed(value)?)),
        });
        each.collect()
    });
    TYPED_CONSTS.with(|c| *c.borrow_mut() = changed);
}

/// Reset the cross-module const table after the per-file compile loop so a
/// subsequent single-file compile sees an empty table and stays byte-identical.
pub fn clear_project_consts() {
    PROJECT_CONSTS.with(|c| c.borrow_mut().clear());
    TYPED_CONSTS.with(|c| c.borrow_mut().clear());
}

/// The value of the project's constant with the complete or bare name `name`: with the types of
/// the module that is lowered where it wrote some, else as it was given.
pub(super) fn project_value(name: &str) -> Option<crate::ast::Node> {
    TYPED_CONSTS
        .with(|c| c.borrow().get(name).cloned())
        .or_else(|| PROJECT_CONSTS.with(|c| c.borrow().get(name).cloned()))
}

/// Look up a module const's value expression by name (cloned), or `None` if the
/// name is not a module const.
pub fn module_const_value(name: &str) -> Option<crate::ast::Node> {
    // Local module consts take precedence (a local `const` shadows a same-named
    // sibling); fall back to the whole-project table so a bare reference to a
    // SIBLING module's `pub const` inlines its value instead of reaching the
    // undefined-identifier fail-closed panic. The project tables are empty on the
    // single-file / default path, so that path is byte-identical.
    MODULE_CONSTS
        .with(|c| c.borrow().get(name).cloned())
        .or_else(|| project_value(name))
}

/// Does the module that is lowered declare the constant `name` itself?
pub fn is_own_const(name: &str) -> bool {
    MODULE_CONSTS.with(|c| c.borrow().contains_key(name))
}

/// Mark `name` as currently-resolving; returns `false` if it was already in
/// flight (a const-reference cycle).
pub fn begin_resolving_const(name: &str) -> bool {
    let fresh = resolving_depth(name).is_none();
    if fresh {
        RESOLVING_CONSTS.with(|c| c.borrow_mut().push(name.to_string()));
    }
    fresh
}

/// Clear the in-flight mark for `name` once its value has been lowered.
pub fn end_resolving_const(name: &str) {
    RESOLVING_CONSTS.with(|c| c.borrow_mut().retain(|held| held != name));
}

/// The place of `name` among the constants in flight, the outermost first.
pub fn resolving_depth(name: &str) -> Option<usize> {
    RESOLVING_CONSTS.with(|c| c.borrow().iter().position(|held| held == name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{Literal, Node, Span};

    #[test]
    fn each_typing_starts_from_the_given_value() {
        let at = Span::new(0, 0);
        let wrap = |value: &Node| Node::Paren(Box::new(value.clone()), at);
        let given = wrap(&Node::Lit(Literal::Int(1), at));
        set_project_consts([("a.K".to_string(), given.clone())].into());
        for _ in 0..3 {
            map_project_consts(&|value| Some(wrap(value)));
            assert_eq!(module_const_value("a.K"), Some(wrap(&given)));
        }
        clear_project_consts();
        assert_eq!(module_const_value("a.K"), None);
    }
}
