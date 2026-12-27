// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function name used as a VALUE (`let x = null`, `return helper`).
//!
//! First-class functions do not exist: no backend can materialise a function
//! as a value, so native lowering stops at its fail-closed undefined-identifier
//! panic when such a reference reaches it. The resolver nevertheless accepted
//! the name, because every function — a module `fn`, an `extern` fn, or any
//! std-surface export such as `std.json`'s `null()` — is a resolvable name for
//! the CALL question. This pass answers the VALUE question: a bare identifier in
//! value position whose only meaning is a function is refused at check time
//! with `FN_AS_VALUE_CODE` (E2037). `mindc check` and `mindc build` then agree,
//! and the project builder, which refuses to embed a module carrying that code
//! as a runtime fallback, never lowers it into the panic.
//!
//! The E2002 (unknown identifier) and E2012 (function-value call) verdicts are
//! deliberately unchanged at such a position: the name is resolvable and no
//! call is made, and the self-hosted checker ports of those two rules are
//! verified against `mindc check` position by position.
//!
//! Covered: the module's own functions and std-surface names that are only
//! ever functions. A function name that resolves solely through another
//! project module's exports is not classified here.
//!
//! Member-access receivers are walked with `value = false`: `sha256.hash(..)`
//! names the `std.sha256` module even though that module also exports a
//! `sha256` function.

use std::collections::BTreeSet;

use super::{Binding, FN_VALUE_CALL_CODE, FxSet, Resolver, Unresolved};
use super::{collect_shape_vars, cse, is_builtin_fn, qvalue};
use crate::ast::{FnDefData, Literal, Node, Span};
use crate::diagnostics::HIDDEN_CALL_CODE;
use crate::type_checker::qualified_imports::{Member, gives, imported};

/// Names declared as functions and as nothing else in the same declaration set.
pub(super) fn only_fns(fns: &FxSet, non_fns: &FxSet) -> FxSet {
    fns.iter()
        .filter(|name| !non_fns.contains(*name))
        .cloned()
        .collect()
}

/// Does a project enum (any module) declare a variant spelled `name`? Such a
/// bare name may be a visible imported unit variant, so it is never refused
/// here; the variant-visibility check owns that question.
fn project_variant_named(name: &str) -> bool {
    #[cfg(feature = "cross-module-imports")]
    {
        crate::ir::with_global_enums(|g| g.qualified.has_bare_variant(name))
    }
    #[cfg(not(feature = "cross-module-imports"))]
    {
        let _ = name;
        false
    }
}

/// Is the project module that exports `name` to the current one exporting a
/// FUNCTION (the same owner selection the call resolver uses)? In a project
/// build the bundled std modules sit in the module table too, so a std
/// function is also a visible exported symbol; one exported as a value stays
/// a value.
fn visible_sibling_fn(name: &str) -> bool {
    #[cfg(feature = "cross-module-imports")]
    {
        super::super::cm_lookup_fn(name).is_some()
    }
    #[cfg(not(feature = "cross-module-imports"))]
    {
        let _ = name;
        false
    }
}

impl Unresolved {
    /// The text and the code of a call on a name that a value has. Beside a function of that name
    /// it is a warning: this release calls the function.
    pub fn call_report(&self) -> (String, &'static str) {
        let name = &self.name;
        let text = match self.suggestion {
            Some(_) => {
                let text = format!(
                    "`{name}` is a value here, and this calls the function `{name}`: give the \
                     value another name; release 0.11 refuses this call"
                );
                return (text, HIDDEN_CALL_CODE);
            }
            None => "first-class functions are not yet supported",
        };
        let text = format!("cannot call a function value `{name}`: {text}");
        (text, FN_VALUE_CALL_CODE)
    }

    /// The text of `FN_AS_VALUE_CODE` for a function or a closure.
    pub fn value_text(&self) -> String {
        let name = &self.name;
        if self.closure {
            format!(
                "`{name}` is a closure, not a value: call it, `{name}(..)`, or write a function"
            )
        } else {
            format!(
                "`{name}` is a function, not a value: first-class functions are not yet supported"
            )
        }
    }
}

impl Resolver<'_> {
    /// Walk a member-access receiver. A bare identifier there may name a
    /// module or type rather than a value, so it is resolved without the
    /// function-as-value rule; any other receiver expression is walked as usual.
    /// `limits.S.a` for a type `S` of `limits` is no field of a local `S`.
    pub(super) fn walk_receiver(&mut self, receiver: &Node) {
        match receiver {
            Node::Lit(Literal::Ident(name), span)
                if self.scopes.contains(name)
                    && gives(*span, name, Member::Type) == Some(true)
                    && gives(*span, name, Member::Constant) == Some(false) =>
            {
                self.push_unknown(name.clone(), *span);
            }
            Node::Lit(Literal::Ident(name), span) => self.check_ident(name, *span, false),
            other => self.walk(other),
        }
    }

    /// True iff `name`, in value position, resolves ONLY as a function: it IS
    /// a function of this module or a function-only std-surface export, and it
    /// is not a local binding, a module-level const / `let` / type, an enum
    /// variant, or a value exported by another project module. Local and
    /// module-level values are excluded first, so they never build the std
    /// function table (parsed once, on first use).
    pub(super) fn fn_used_as_value(&self, name: &str, span: Span) -> bool {
        // `lib.side` beside a function `side` of this block is the value of the module.
        if self.scopes.binding(name) == Some(Binding::Function) {
            return !qvalue(span, name);
        }
        if self.syms.variants.function_of_several(name) && !self.scopes.contains(name) {
            return !qvalue(span, name);
        }
        // `bytes[N]` is the builtin fixed-byte-buffer value base.
        if name == "bytes"
            || self.scopes.contains(name)
            || self.syms.non_fn_decls.contains(name)
            || self
                .syms
                .enums
                .values()
                .any(|variants| variants.contains(name))
        {
            return false;
        }
        // A function that an import of the file gives, and no import a constant of its name.
        let imported_fn = imported(name, Member::Function) && !imported(name, Member::Constant);
        let is_fn = self.syms.fns.contains(name)
            || imported_fn
            || self.syms.std_fns.contains(name)
            || (super::std_names::implicit().fn_only.contains(name)
                && !self.syms.std_values.contains(name));
        // The table of the constants holds those of every module (PROJECT_CONSTS): lowering
        // inlines one of an imported module, and one that no import gives is not meant.
        let no_constant = || imported_fn || crate::ir::module_const_value(name).is_none();
        is_fn
            && !qvalue(span, name)
            && gives(span, name, Member::Constant) != Some(true)
            && !project_variant_named(name)
            // A function of the file comes before each name of another module.
            && (self.syms.fns.contains(name)
                || ((!cse(name) || visible_sibling_fn(name)) && no_constant()))
    }

    /// Record a function-as-value reference. `fn_value_call` with
    /// `is_call == false` selects the value-position message (E2037).
    pub(super) fn push_fn_as_value(&mut self, name: &str, span: Span) {
        self.out.push(Unresolved {
            name: name.to_string(),
            span,
            is_call: false,
            suggestion: None,
            variant_of: None,
            undeclared_assign: false,
            fn_value_call: true,
            non_fn_call: false,
            closure: false,
        });
    }
}

impl Resolver<'_> {
    /// `name`, where a value of the function around has it, beside a function of the file or of
    /// an import: the innermost binding is what a call names. `limits.a(2)` names the module.
    pub(super) fn hidden_function(&self, name: &str, span: Span) -> Option<String> {
        let written = crate::type_checker::qualified_imports::has_module(span);
        if written || self.scopes.binding(name) != Some(Binding::Value) {
            return None;
        }
        #[cfg(feature = "cross-module-imports")]
        let imported = || super::super::cm_lookup_fn(name).is_some();
        #[cfg(not(feature = "cross-module-imports"))]
        let imported = || false;
        (self.syms.fns.contains(name) || imported()).then(|| name.to_string())
    }

    /// A CALL whose callee resolves ONLY as a local lexical binding (a
    /// `let f = ...` name or a value param — a *function value*) and to nothing
    /// the backend can emit a direct call to. First-class functions do not
    /// exist yet: `call_resolvable` accepts such a callee (item 1 of its union,
    /// anticipating closures/fn-ptrs), and the lowerer then synthesises a call
    /// to an undefined `func.func private @<name>`, so `--emit-shared` yields an
    /// .so with an UNDEFINED symbol. We reject it at compile (E2012) instead.
    ///
    /// Sound-condition only — mirrors the E2008/E2009 discipline. Returns true
    /// iff the callee is a local binding AND is NOT resolvable through ANY
    /// emittable source (module fn/const/struct/extern/cross-module-injected +
    /// std surface, a `::`-qualified associated path, the `bytes` value-type,
    /// `__mind_*` / `tensor.*` / `gen_deref` builtins, BARE_BUILTINS, the
    /// std-surface intrinsic table, or the cross-module imported-fn table). If
    /// it ALSO resolves as any of those, we defer to the emittable meaning and
    /// never reject — so this can only fire on a genuine function-value call.
    /// The extern-C fn-ptr PARAM path (RFC 0010 Phase B) declares/type-checks
    /// `fn(T)->R`-typed params but never calls through the value, so this never
    /// fires there.
    pub(super) fn is_fn_value_call(&self, name: &str, span: Span) -> bool {
        let binding = self.scopes.binding(name);
        if matches!(binding, None | Some(Binding::Refused | Binding::Function)) {
            return false;
        }
        if self.hidden_function(name, span).is_some() {
            return true;
        }
        if (self.syms.name_resolvable(name) && !self.syms.variants.no_item(name))
            || name.contains("::")
            || name == "bytes"
            || is_builtin_fn(name)
            || name.starts_with("tensor.")
            || name == "gen_deref"
        {
            return false;
        }
        #[cfg(feature = "cross-module-imports")]
        if super::super::cm_lookup_fn(name).is_some() {
            return false;
        }
        true
    }

    /// A CALL whose callee is a MODULE-LEVEL NON-FUNCTION declaration (const /
    /// extern-const / module-`let` / struct / enum-TYPE / type-alias name) and
    /// resolves to nothing emittable as a function. The module-scope twin of
    /// `is_fn_value_call`: that guard only inspects LOCAL `scopes`, so a call to
    /// a module-level const/struct/enum name slips through — the name is in
    /// `syms.names` (so `call_resolvable` accepts it → no E2003), yet it is not a
    /// function, so the lowerer synthesises `func.call @<name>` to a data/global
    /// symbol and `--emit-shared` yields an undefined/non-callable `.so`. Reject
    /// at compile (E2012) instead of at link.
    ///
    /// Fail-CLOSED sound condition: fires ONLY when the callee is a known non-fn
    /// module decl AND resolves through NO emittable function source (a
    /// `::`-qualified associated path, `bytes`, `__mind_*` / `tensor.*` /
    /// `gen_deref` builtins, `BARE_BUILTINS`, the std-surface intrinsic table, or
    /// the cross-module imported-fn table). Enum VARIANT constructors are never
    /// in `non_fn_decls`, so `Some(x)` / `Ok(v)` / `Color::Red` never fire here.
    /// `name_resolvable` is intentionally NOT consulted — a non-fn module decl
    /// IS name-resolvable (that is exactly the leak this closes).
    pub(super) fn is_module_non_fn_call(&self, name: &str) -> bool {
        if !self.syms.non_fn_decls.contains(name) {
            return false;
        }
        if name.contains("::")
            || name == "bytes"
            || is_builtin_fn(name)
            || name.starts_with("tensor.")
            || name == "gen_deref"
        {
            return false;
        }
        #[cfg(feature = "cross-module-imports")]
        if super::super::cm_lookup_fn(name).is_some() {
            return false;
        }
        true
    }

    /// The body of a function inside a function: a name that stands nowhere is as unknown there as
    /// in any other function. It is walked inside of the scopes around: the name pass of the
    /// parser judges a read of a local there.
    pub(super) fn inner_function(&mut self, function: &FnDefData) {
        self.scopes.push();
        let mut names: BTreeSet<String> = function.type_params.iter().cloned().collect();
        for param in &function.params {
            names.insert(param.name.clone());
            collect_shape_vars(&param.ty, &mut names);
        }
        if let Some(ret) = &function.ret_type {
            collect_shape_vars(ret, &mut names);
        }
        names.iter().for_each(|name| self.scopes.bind(name));
        // The other lists stay those of the function of the file.
        let io_calls = self.io_calls.clone();
        let self_host_only = self.self_host_only.len();
        self.walk_block(&function.body);
        self.io_calls = io_calls;
        self.self_host_only.truncate(self_host_only);
        self.scopes.pop();
    }

    /// A function inside a function is seen in its whole block: bind the names of the block's own.
    pub(super) fn own_functions(&mut self, statements: &[Node]) {
        for statement in statements {
            if let Node::FnDef(function, _) = statement {
                self.scopes.bind_as(&function.name, Binding::Function);
            }
        }
    }
}
