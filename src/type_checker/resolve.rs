// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the “License”);
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an “AS IS” BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

//! Scoped name-resolution pass for function bodies (issue #23).
//!
//! `mindc check` historically accepted undefined references inside `fn`
//! bodies (`return r;` / `return nope(3);` produced `rc=0`, no diagnostic).
//! The proximate cause was the additive FnDef-body shape pass: it re-ran the
//! module type-checker on the body as a "mini-module" and then *filtered* the
//! result down to shape codes + `E2004` narrowing, dropping the
//! unknown-identifier / undefined-call diagnostics. The filter existed because
//! the mini-module env was incomplete (params default to `ScalarI64`, `&expr`
//! / match / struct constructs mis-type) and the resolution set is spread
//! across four sources — so un-dropping those diagnostics naively
//! false-positived on ~12/22 std files.
//!
//! This module replaces that hack for the undefined-reference question with a
//! dedicated, purpose-built pass that does ONE thing: decide whether a
//! referenced name (a bare identifier, or a call callee) is *resolvable*. It
//! never infers types, so the `ScalarI64`-param / `&expr` / match mis-typing
//! that drove the false positives simply does not apply here.
//!
//! Resolvability unions ALL symbol sources (the design's `is_resolvable`):
//!   1. lexical scope frames — params + every binding form (`let`, `for` var,
//!      `match`-arm bindings), with proper nested `Block` / `If` / `While` /
//!      `For` / `Match` frames so an intermediate `let` inside a nested block
//!      is visible to later references in that scope (the asymmetric
//!      binding-tracking gap the root-cause doc identifies);
//!   2. module-level names — fn / const / let / struct / enum / type-alias
//!      names and in-file `extern "C"` declarations;
//!   3. the std-surface intrinsic table (`__mind_*`);
//!   4. cross-module imported symbols (project table, when populated).
//!
//! Soundness guard for the single-file `mindc check` path: that path runs with
//! an EMPTY project table, so `import std.vec` cannot enumerate the names it
//! brings in. We therefore record whether the module has any *unresolved*
//! import and, when it does, SUPPRESS undefined-call diagnostics (those calls
//! may legitimately come from the import). Bare-variable references are still
//! reported even then — imports bring functions/types, never loose variables.

mod codes;
mod file_names;
pub(super) mod float_args;
mod module_syms;
pub(crate) mod name_rules;
mod shape_vars;

pub use codes::{
    FN_VALUE_CALL_CODE, HIDES, SELF_HOST_ONLY_CALL_CODE, UNDECLARED_ASSIGN_CODE, UNKNOWN_CALL_CODE,
    UNKNOWN_IDENT_CODE, UNKNOWN_VARIANT_CODE,
};
use module_syms::{ModuleSyms, collect_module_syms};
use module_syms::{collect_enum_variants, collect_non_fn_decl_names};
pub use shape_vars::collect_shape_vars;
use shape_vars::is_dtype_literal_builtin;

use std::collections::{BTreeSet, HashMap, HashSet};

use super::qualified_imports::{call as qcall, current_symbol as cse, value as qvalue};
use crate::ast::{Literal, Module, Node, Pattern, Span};

pub(super) mod bare_variants;
pub(crate) use bare_variants::{is_builtin_fn, is_fn_without_import};
pub(super) mod closure_names;
mod fn_values;
pub(crate) mod io_calls;
pub(crate) mod module_lets;
mod scopes;
pub(crate) mod std_names;
use name_rules::Fault;
use scopes::{Binding, Scopes};

/// Deterministic FxHash-backed tables for the lookup-only symbol sets built
/// per `resolve_fn_body` call (the type checker's `FxBuild` — the same
/// deterministic hasher swap that sped the per-compile side tables). BTree
/// membership tests are O(log n) pointer-chases over per-node allocations;
/// these sets are queried once per identifier/call in the body walk, so the
/// flat open-addressed layout is the structural win. Every iteration over
/// these structures feeds only order-independent consumers (`suggest`
/// tie-breaks lexicographically on equal edit distance, so candidate order
/// never reaches output; the std caches feed a set union), and the diagnostic
/// vectors are filled in AST-walk order — emitted bytes and diagnostics are
/// unchanged.
type FxSet = HashSet<String, super::FxBuild>;
type FxMap<V> = HashMap<String, V, super::FxBuild>;

/// Closed set of bare math / tensor / autodiff builtin call names — the
/// builtins the corpus invokes WITHOUT an `import` line or a `tensor.` prefix
/// (e.g. `sqrt(x)`, `matmul(a, b)`, `backward(loss)`). These are first-class
/// language builtins lowered directly by the codegen path, so a call to one is
/// never a genuinely-undefined reference.
///
/// EMPIRICALLY SWEPT — NOT a guessed list. Derived by running
/// `mindc check std/ examples/ --no-fmt` over the full corpus (`std/`,
/// `examples/`, `examples/zoo/`, `examples/compliance/`) under BOTH feature
/// configs (`std-surface` and `std-surface cross-module-imports`) with E2003
/// detection live, then folding in every flagged name that is a legitimate
/// builtin (and FIXING the genuine bug — `vec_free` → `__mind_vec_free`).
///
/// MUST stay sorted ascending — looked up with `binary_search`. A `debug_assert`
/// in `resolve_fn_body` enforces the ordering so a careless insert fails tests.
pub(crate) const BARE_BUILTINS: &[&str] = &[
    "abs",
    "argmax",
    "backward",
    "conv2d",
    "cos",
    "exp",
    "fft",
    "fft2d",
    "floor",
    "full",
    "gather",
    "ifft",
    "linspace",
    "log",
    "log10",
    "log2",
    "log_softmax",
    "matmul",
    "max",
    "maxpool2d",
    "mean",
    "ones",
    "pow",
    "rand_normal",
    "rand_uniform",
    "random",
    "random_normal",
    "relu",
    "reshape",
    "round",
    "sigmoid",
    "sin",
    "sqrt",
    "sum",
];

/// An unresolved reference found by the pass, with the kind that selects the
/// diagnostic code/message. Spans are AST byte-offset spans; the caller renders
/// them through the same `diag_from_span` localization as every other code.
pub struct Unresolved {
    pub name: String,
    pub span: crate::ast::Span,
    pub is_call: bool,
    /// The closest in-scope name (edit-distance "did you mean"), if any.
    pub suggestion: Option<String>,
    /// `Some(enum_name)` iff this is a qualified `Enum::Variant` path whose head
    /// names a locally-declared enum but whose variant is unknown — selects the
    /// `UNKNOWN_VARIANT_CODE` diagnostic instead of the bare-undefined codes.
    pub variant_of: Option<String>,
    /// `true` iff this is an assignment to a name bound nowhere — selects the
    /// `UNDECLARED_ASSIGN_CODE` diagnostic.
    pub undeclared_assign: bool,
    /// `true` iff a call's callee resolves ONLY as a local binding (a function
    /// value) — `FN_VALUE_CALL_CODE` — or, with `is_call == false`, a function
    /// name is used as a value (`fn_values`) — `super::FN_AS_VALUE_CODE`.
    pub fn_value_call: bool,
    /// `true` iff this is a call whose callee is a MODULE-LEVEL NON-FUNCTION
    /// declaration (const / module-`let` / struct / enum-type / type-alias name)
    /// and resolves to nothing emittable as a function — the module-scope twin
    /// of `fn_value_call`. Selects the `FN_VALUE_CALL_CODE` diagnostic (same
    /// broken-artifact class) with an "`X` is not a function" message.
    pub non_fn_call: bool,
    /// `true` iff the name of a CLOSURE is used as a value (`closure_names`).
    pub closure: bool,
}

/// A call that resolves (never blocks `mindc check`) but whose callee is only
/// accepted through `call_resolvable`'s blanket `__mind_*` acceptance rather
/// than a registered, arity-checked `STD_SURFACE_INTRINSICS` entry — a
/// runtime symbol no registry row names (`__mind_now_ns`), and a
/// genuinely-misspelled `__mind_*` name, which otherwise had zero
/// diagnostic coverage at all.
pub struct SelfHostOnlyCall {
    pub name: String,
    pub span: crate::ast::Span,
}

/// Collect the top-level declaration names a module defines (fn / const / let /
/// struct / enum / type-alias / extern), recursing into the `Block` that a
/// `module NAME { ... }` body unwraps into. Pure: it does NOT resolve imports,
/// so it is safe to call while building the std-export cache (no re-entrancy).
pub(crate) fn collect_decl_names(module: &Module, out: &mut BTreeSet<String>) {
    collect_decl_names_into(module, out);
}

/// Set-generic body of [`collect_decl_names`] so the per-compile FxHash-backed
/// tables are populated directly instead of being rebuilt from a BTree copy.
fn collect_decl_names_into<S: Extend<String>>(module: &Module, out: &mut S) {
    for item in &module.items {
        match item {
            Node::FnDef(fd, _) => {
                out.extend([fd.name.clone()]);
            }
            Node::Const { name, .. }
            | Node::ExternConst { name, .. }
            | Node::Let { name, .. }
            | Node::StructDef { name, .. }
            | Node::TypeAlias { name, .. } => {
                out.extend([name.clone()]);
            }
            Node::EnumDef { name, variants, .. } => {
                // The enum name, plus per variant BOTH the qualified `Enum::Variant`
                // form AND the BARE name. The qualified form (matching the parser's
                // `Enum.Variant` → `Enum::Variant` normalisation) is what keeps
                // variant resolution precise: `Res::Ok` resolves to exactly this
                // enum, so two enums that share a variant name (`Ok`, `None`) no
                // longer alias when referenced qualified. The bare name is kept so
                // an UNQUALIFIED constructor or unit value (`Some(x)`, `None`,
                // `Ok(v)`, `Err(e)`) still resolves — MIND links all modules into
                // one unit and the exact tag/enum is recovered in lowering. (This
                // pass owns only the undefined-reference question; verifying a
                // bare variant belongs to the EXPECTED enum is a later type-check
                // concern.)
                out.extend([name.clone()]);
                for v in variants {
                    out.extend([format!("{name}::{}", v.name)]);
                    out.extend([v.name.clone()]);
                }
            }
            Node::ExternBlock { fns, .. } => {
                for efn in fns {
                    out.extend([efn.name.clone()]);
                }
            }
            Node::Block { stmts, .. } => {
                let inner = Module {
                    items: stmts.clone(),
                    spelling: Default::default(),
                };
                collect_decl_names_into(&inner, out);
            }
            _ => {}
        }
    }
}

/// Did-you-mean suggestion drawn from the in-scope names + module symbols.
fn suggest(name: &str, scopes: &Scopes, syms: &ModuleSyms) -> Option<String> {
    let candidates = scopes
        .names()
        .chain(syms.known())
        .chain(std_names::implicit().names.names.iter().map(String::as_str));
    super::near_names::nearest(name, candidates).map(str::to_string)
}

/// Resolver state threaded through the body walk.
struct Resolver<'a> {
    module: &'a Module,
    syms: &'a ModuleSyms<'a>,
    scopes: Scopes,
    out: Vec<Unresolved>,
    self_host_only: Vec<SelfHostOnlyCall>,
    io_calls: HashSet<Span>,
    /// The calls written behind a module name: none of them is one of the four.
    qualified: &'a [(Span, String)],
}

impl<'a> Resolver<'a> {
    fn ident_resolvable(&self, name: &str) -> bool {
        self.scopes.contains(name)
            || self.syms.name_resolvable(name)
            // `bytes` is a builtin fixed-byte-buffer type usable as a value base
            // for `bytes[N].zero()` (a zeroed N-byte buffer). A user binding named
            // `bytes` shadows it via the `scopes` check above.
            || name == "bytes"
            // A qualified path used as a *value* — an enum-variant constructor
            // (`Mode::On`), an associated const, etc. — folds its `::` segments
            // into one ident string. This pass owns the BARE undefined-reference
            // question (E2002); verifying that a `Type::Member` actually exists is
            // a separate type-resolution concern. Mirror `call_resolvable`'s `::`
            // treatment so a qualified value reference is never a bare-undefined.
            || name.contains("::")
            // A symbol exported by a SIBLING project module (cross-module import).
            // Covers module-qualified consts the parser normalised to bare names
            // (`fixed_point.Q16_ONE` → `Q16_ONE`) and any other exported value.
            // Empty (false) on the single-file / default path (no project table).
            || (cse(name) && !self.syms.lets.contains(name) && !self.syms.variants.undecided(name))
    }

    fn call_resolvable(&self, name: &str) -> bool {
        // #23 sound call resolution: a callee resolves iff ANY symbol source
        // claims it. Unions (in cheapest-first order):
        //   1. a lexical binding (a `let f = ...` closure / fn-ptr param) or a
        //      module-level name (fn/const/struct/extern/cross-module-injected
        //      + the std-surface export set) — the same set `ident_resolvable`
        //      uses;
        //   2. the `__mind_*` intrinsic namespace (raw runtime-support ABI) —
        //      also subsumes the two non-`__mind_` STD_SURFACE_INTRINSICS
        //      entries (`int-dot`, `det.igemm`) via (4), and those are internal
        //      lowering tiers never written as a bare callee anyway;
        //   3. `tensor.*` qualified builtins (`tensor.zeros`, `tensor.matmul`);
        //   4. the std-surface intrinsic table proper (`std_surface_intrinsic_arity`);
        //   5. the cross-module imported-fn table (`cm_lookup_fn`);
        //   6. `gen_deref` — the RFC 0010 generational-ref deref builtin;
        //   7. BARE_BUILTINS — the closed set of bare math / tensor / autodiff
        //      builtin names the corpus calls without an import or a `tensor.`
        //      qualifier. EMPIRICALLY SWEPT (see the BARE_BUILTINS doc-comment):
        //      `mindc check std/ examples/` was run under both feature configs
        //      and every legitimate builtin it flagged was folded in here.
        // Anything matching none of these is a genuinely-undefined call → E2003.
        if self.ident_resolvable(name) {
            return true;
        }
        // A QUALIFIED path callee (`Vec::new`, `String::with_capacity`,
        // `Vec::with_capacity`) references a *type's associated function*, not a
        // bare module-level name. The parser folds the `::` segments into one
        // contiguous callee string. This pass owns the BARE undefined-reference
        // question (E2003) — verifying that an associated function actually
        // exists on a type is a separate type-resolution concern — so a callee
        // carrying `::` is never a bare undefined reference and must not be
        // flagged. A bare `foo()` (no `::`) is still fully checked below.
        if name.contains("::") {
            return true;
        }
        if is_builtin_fn(name) || name.starts_with("tensor.") || name == "gen_deref" {
            return true;
        }
        #[cfg(feature = "cross-module-imports")]
        if super::cm_lookup_fn(name).is_some() {
            return true;
        }
        // A name explicitly `export`ed by a sibling module (e.g. an
        // `export fn q16_add` inside `module fixed_point { ... }`, which the
        // parser normalises a `fixed_point.q16_add(...)` call down to). The
        // explicit-export surface carries names for every kind, whereas
        // `cm_lookup_fn` only sees typed fn signatures — so this catches the
        // `export`-block fn form the signature table does not.
        if cse(name) {
            return true;
        }
        false
    }

    /// The E2009 (`UNDECLARED_ASSIGN`) predicate: an assignment target name that is PROVABLY neither
    /// (i) bound in any active local scope frame NOR (ii) a known module-level name that a function
    /// sees (fn/const/struct/enum/type-alias/extern + injected cross-module symbols). The loose
    /// lowerer auto-creates a fresh variable for an assignment to such an unbound name, turning a
    /// typo (`conter = counter + 1`) into wrong runtime output with no diagnostic; flagging it fails
    /// that shape closed. When in doubt (any known name), we keep accepting.
    ///
    /// Pure sibling of `ident_resolvable`/`call_resolvable`/`is_fn_value_call`: no I/O and no
    /// diagnostic emission; the caller owns the `Unresolved` push.
    fn is_undeclared_assign(&self, name: &str) -> bool {
        let bound = self.scopes.binding(name);
        matches!(bound, None | Some(Binding::Function)) && !self.syms.name_resolvable(name)
    }

    /// Classify a qualified `Enum::Variant` value/constructor path. Returns
    /// `Some(enum_name)` ONLY when the head names a locally-declared enum but the
    /// trailing segment is NOT one of that enum's variants — a typo the lowerer
    /// would silently fold to discriminant tag 0. Everything else returns `None`
    /// (bare names, deeper `a::b::c` paths, and heads that are not a local enum —
    /// imported enums, struct associated fns, cross-module types — which remain a
    /// deferred separate-resolution concern, never a false positive here).
    fn unknown_variant(&self, name: &str) -> Option<String> {
        let (head, rest) = name.split_once("::")?;
        // Only a simple two-segment `Enum::Variant` path is validated; a deeper
        // module-qualified path (`a::B::C`) is deferred.
        if rest.contains("::") {
            return None;
        }
        let variants = self.syms.enums.get(head)?;
        if variants.contains(rest) {
            None
        } else {
            Some(head.to_string())
        }
    }

    /// Register every binding introduced by a pattern (`match` arms). Bare
    /// idents and enum-variant payload sub-patterns bind names; literals and
    /// `_` bind nothing.
    fn bind_pattern(&mut self, pat: &Pattern) {
        match pat {
            Pattern::Ident(name) => self.scopes.bind(name),
            Pattern::EnumVariant { args, .. } => {
                for a in args {
                    self.bind_pattern(a);
                }
            }
            Pattern::Tuple(elems) => {
                for e in elems {
                    self.bind_pattern(e);
                }
            }
            Pattern::EnumStruct { fields, .. } => {
                for (_, sub) in fields {
                    self.bind_pattern(sub);
                }
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    /// Walk a sequence of statements as a fresh lexical scope: push a frame,
    /// visit each statement in order (so a `let` is visible only to later
    /// statements), then pop.
    fn walk_block(&mut self, stmts: &[Node]) {
        self.scopes.push();
        self.own_functions(stmts);
        for s in stmts {
            self.walk(s);
        }
        self.scopes.pop();
    }

    /// Resolve one bare identifier. `value` is false for a member-access
    /// receiver, which may name a module (`sha256.hash(..)`) instead of a value.
    fn check_ident(&mut self, name: &str, span: crate::ast::Span, value: bool) {
        if self.closure_as_value(name, span) {
            return;
        }
        // A qualified `Enum::Variant` value whose head is a local enum
        // but whose variant is unknown is a silent-miscompile typo
        // (folds to tag 0) — flag it before the generic resolvability
        // check, which `::` otherwise makes pass unconditionally.
        let variant_of = self.unknown_variant(name);
        let judged = variant_of.is_none() && !qvalue(span, name);
        if let Some(fault) = judged.then(|| self.path_fault(name, true)).flatten() {
            return self.report(name, span, false, fault);
        }
        if value && self.type_as_value(name, span) {
            return self.report(name, span, false, Fault::Nothing);
        }
        let known = self.ident_resolvable(name)
            && !(value && self.syms.variants.undecided_value(name) && !self.scopes.contains(name));
        if variant_of.is_some() || (!known && !qvalue(span, name)) {
            let suggestion = suggest(name, &self.scopes, self.syms);
            self.out.push(Unresolved {
                name: name.to_string(),
                span,
                is_call: false,
                suggestion,
                variant_of,
                undeclared_assign: false,
                fn_value_call: false,
                non_fn_call: false,
                closure: false,
            });
        } else if value && self.fn_used_as_value(name, span) {
            self.push_fn_as_value(name, span);
        }
    }

    /// Visit a node: register any binding it introduces (into the CURRENT
    /// frame, for sequential visibility) and recurse into sub-expressions,
    /// reporting unresolved references.
    fn walk(&mut self, node: &Node) {
        match node {
            // ── Reference sites ───────────────────────────────────────────
            Node::Lit(Literal::Ident(name), span) => self.check_ident(name, *span, true),
            Node::Lit(_, _) => {}
            Node::Call { callee, args, span } => {
                let qualified_call = self.module_wins(callee, *span) || qcall(*span, callee);
                // Advisory, orthogonal to the resolvable/unresolved decision
                // below: a callee that resolves ONLY through the blanket
                // `__mind_*` acceptance in `call_resolvable` (registered in no
                // profile of `STD_SURFACE_INTRINSICS`) gets zero arity/existence
                // checking from either this pass or the type-checker's
                // `check_std_surface_intrinsic`. Flag it as a Warning so
                // `mindc check` stays green but the gap is no longer silent. A
                // registered native-only row is arity-checked (any profile), so
                // it is not in this domain.
                #[cfg(feature = "std-surface")]
                if callee.starts_with("__mind_")
                    && crate::intrinsics::registered_intrinsic_arity(callee).is_none()
                {
                    self.self_host_only.push(SelfHostOnlyCall {
                        name: callee.clone(),
                        span: *span,
                    });
                }
                // A payload-variant constructor typo (`Color::Rde(x)`) is the
                // call-position twin of the value-position case above: head is a
                // local enum, variant is unknown → silent fold to tag 0.
                if let Some(enum_name) = self.unknown_variant(callee) {
                    let suggestion = suggest(callee, &self.scopes, self.syms);
                    self.out.push(Unresolved {
                        name: callee.clone(),
                        span: *span,
                        is_call: true,
                        suggestion,
                        variant_of: Some(enum_name),
                        undeclared_assign: false,
                        fn_value_call: false,
                        non_fn_call: false,
                        closure: false,
                    });
                } else if let (false, Some(fault)) =
                    (qualified_call, self.path_fault(callee, false))
                {
                    self.report(callee, *span, true, fault);
                } else if !qualified_call && self.is_fn_value_call(callee, *span) {
                    // Calling a function value (`let f = add1  f(41)`): the
                    // callee resolves only as a local binding and to nothing
                    // emittable. Reject at compile (E2012) rather than letting
                    // the lowerer synthesise a call to an undefined extern.
                    self.out.push(Unresolved {
                        name: callee.clone(),
                        span: *span,
                        is_call: true,
                        suggestion: self.hidden_function(callee, *span),
                        variant_of: None,
                        undeclared_assign: false,
                        fn_value_call: true,
                        non_fn_call: false,
                        closure: false,
                    });
                } else if !qualified_call && self.is_module_non_fn_call(callee) {
                    // Calling a module-level NON-function (`const ADD: i64 = 1
                    // ADD(2)`): the callee is a data/global symbol, not a fn, so
                    // the lowerer would synthesise `func.call @ADD` to a
                    // non-callable global. Reject at compile (E2012, same class)
                    // rather than emitting an undefined/non-callable `.so`.
                    self.out.push(Unresolved {
                        name: callee.clone(),
                        span: *span,
                        is_call: true,
                        suggestion: None,
                        variant_of: None,
                        undeclared_assign: false,
                        fn_value_call: false,
                        non_fn_call: true,
                        closure: false,
                    });
                } else if io_calls::is_name(callee)
                    && !qualified_call
                    && !self.qualified.iter().any(|(at, _)| at == span)
                    && (!self.call_resolvable(callee)
                        || (!self.scopes.contains(callee)
                            && !self.syms.fns.contains(callee)
                            && io_calls::only_unshown(callee)))
                {
                    self.io_calls.insert(*span);
                } else if !self.call_resolvable(callee) && !qualified_call {
                    let suggestion = suggest(callee, &self.scopes, self.syms);
                    self.out.push(Unresolved {
                        name: callee.clone(),
                        span: *span,
                        is_call: !self.syms.variants.undecided(callee),
                        suggestion,
                        variant_of: None,
                        undeclared_assign: false,
                        fn_value_call: false,
                        non_fn_call: false,
                        closure: false,
                    });
                }
                // Skip arg descent ONLY for the dtype-literal tensor
                // constructors, whose leading arg is a bare dtype ident
                // (`f32`) — not a variable. Every other call (including all
                // other `tensor.*` builtins) has its value args walked so an
                // undefined ident inside them is reported (E2002).
                if is_dtype_literal_builtin(callee) {
                    self.walk_closure_names(args.get(1..).unwrap_or_default());
                    if let Some(shape) = args.get(1) {
                        self.check_shape(shape);
                    }
                    args.iter().skip(2).for_each(|a| self.walk(a));
                } else {
                    self.walk_args(callee, args, *span);
                }
            }

            // ── Binding sites (register into the current frame) ───────────
            Node::Let { name, value, .. } => {
                // RHS is evaluated before the name is in scope.
                let reported = self.out.len();
                self.walk(value);
                self.bind_let(name, value, reported);
            }
            Node::LetTuple { names, value, .. } => {
                // The tuple is evaluated before any name is in scope.
                let reported = self.out.len();
                self.walk(value);
                self.bind_let_tuple(names, reported);
            }
            Node::Assign { name, value, span } => {
                // `name` is an l-value. Resolve the RHS first.
                let reported = self.out.len();
                self.walk(value);
                self.assign_to_closure(name, *span, reported);
                // Silent-miscompile guard (see `is_undeclared_assign`): the loose
                // lowerer auto-creates a fresh variable for an assignment to an
                // unbound name, turning a typo (`conter = counter + 1`) into wrong
                // runtime output with no diagnostic. Flag the undeclared target.
                if self.is_undeclared_assign(name) || self.constant_place(name) {
                    let suggestion = suggest(name, &self.scopes, self.syms);
                    self.out.push(Unresolved {
                        name: name.clone(),
                        span: *span,
                        is_call: false,
                        suggestion,
                        variant_of: None,
                        undeclared_assign: true,
                        fn_value_call: false,
                        non_fn_call: false,
                        closure: false,
                    });
                }
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.walk(start);
                self.walk(end);
                self.scopes.push();
                self.scopes.bind(var);
                for s in body {
                    self.walk(s);
                }
                self.scopes.pop();
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.walk(collection);
                self.scopes.push();
                self.scopes.bind(var);
                for s in body {
                    self.walk(s);
                }
                self.scopes.pop();
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.walk(scrutinee);
                for arm in arms {
                    self.check_pattern_paths(&arm.pattern, arm.span);
                    self.scopes.push();
                    self.bind_pattern(&arm.pattern);
                    // A guard resolves names with the pattern bindings in scope.
                    if let Some(guard) = &arm.guard {
                        self.walk(guard);
                    }
                    self.walk(&arm.body);
                    self.scopes.pop();
                }
            }

            // ── Control flow / blocks (fresh frames) ──────────────────────
            Node::Block { stmts, .. } => self.walk_block(stmts),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.walk(cond);
                self.walk_block(then_branch);
                if let Some(eb) = else_branch {
                    self.walk_block(eb);
                }
            }
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => {
                self.walk(cond);
                self.walk_block(body);
            }
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.walk_block(body),
            #[cfg(feature = "std-surface")]
            Node::Break { .. } | Node::Continue { .. } => {}
            Node::Return { value, .. } => {
                if let Some(v) = value {
                    self.walk(v);
                }
            }

            // ── Compound expressions: recurse into child expressions ──────
            Node::Binary { left, right, .. } | Node::Logical { left, right, .. } => {
                self.walk(left);
                self.walk(right);
            }
            #[cfg(feature = "std-surface")]
            Node::Bitwise { left, right, .. } => {
                self.walk(left);
                self.walk(right);
            }
            Node::Paren(inner, _)
            | Node::Neg { operand: inner, .. }
            | Node::Not { operand: inner, .. }
            | Node::BitNot { operand: inner, .. }
            | Node::Ref { inner, .. } => {
                self.walk(inner);
            }
            Node::As { expr, .. } => self.walk(expr),
            // W1.5f: postfix `?` binds nothing of its own — resolve `inner`.
            Node::Try { inner, .. } => self.walk(inner),
            Node::Tuple { elements, .. } | Node::ArrayLit { elements, .. } => {
                for e in elements {
                    self.walk(e);
                }
            }
            Node::MapLit { entries, .. } => {
                for (k, v) in entries {
                    self.walk(k);
                    self.walk(v);
                }
            }
            Node::SetLit { elements, .. } => {
                for e in elements {
                    self.walk(e);
                }
            }
            Node::Print { args, .. } => {
                for a in args {
                    self.walk(a);
                }
            }
            Node::Assert { cond, .. } => self.walk(cond),
            Node::MethodCall { receiver, args, .. } => {
                // The method name is a member, not a binding. Resolve the
                // receiver and the value arguments only.
                //
                // EXCEPTION: a static/associated type-name call
                // (`string.from_utf8_bytes(..)`) has a TYPE name as the receiver,
                // not a binding — don't flag it "unknown identifier `string`". A
                // real local of that name (resolvable) keeps the normal path.
                let static_type_recv = matches!(
                    receiver.as_ref(),
                    Node::Lit(Literal::Ident(n), _)
                        if (n == "string" || n == "String") && !self.ident_resolvable(n)
                );
                if !static_type_recv {
                    self.walk_receiver(receiver);
                }
                for a in args {
                    self.walk(a);
                }
            }
            Node::FieldAccess { receiver, .. } => self.walk_receiver(receiver),
            Node::FieldAssign {
                receiver, value, ..
            } => {
                self.walk(receiver);
                self.walk(value);
            }
            Node::IndexAccess {
                receiver, index, ..
            } => {
                self.walk(receiver);
                self.walk(index);
            }
            Node::SliceRange {
                receiver,
                start,
                end,
                ..
            } => {
                self.walk(receiver);
                self.walk(start);
                self.walk(end);
            }
            Node::IndexAssign {
                receiver,
                index,
                value,
                ..
            } => {
                self.walk(receiver);
                self.walk(index);
                self.walk(value);
            }
            Node::StructLit { name, fields, span } => {
                self.check_record_name(name, *span);
                // Field names are members; only the field VALUES are exprs.
                for f in fields {
                    self.walk(&f.value);
                }
            }

            // ── Tensor-builtin AST variants: recurse into expr children ───
            // These carry only `Box<Node>` value children (no bare dtype/shape
            // idents), so descending is safe.
            // r1#4 (re-audited: NOT a resolve-pass gap). A bogus `wrt`
            // differentiation target is NOT unvalidated — type-checking already
            // reports it with a SPECIFIC diagnostic (E2001 "unknown tensor `X`
            // in `wrt`"). Adding a resolve-pass check here would only replace
            // that precise message with a generic E2002. Walk only `loss`; the
            // wrt targets are a type-check concern. tests/grad_wrt_resolve.rs
            // locks that the bogus target stays reported (exactly once).
            Node::CallGrad { loss, .. } => self.walk(loss),
            Node::CallTensorSum { x, .. }
            | Node::CallTensorMean { x, .. }
            | Node::CallReshape { x, .. }
            | Node::CallExpandDims { x, .. }
            | Node::CallSqueeze { x, .. }
            | Node::CallTranspose { x, .. }
            | Node::CallIndex { x, .. }
            | Node::CallSlice { x, .. }
            | Node::CallSliceStride { x, .. }
            | Node::CallTensorRelu { x, .. } => self.walk(x),
            Node::CallGather { x, idx, .. } => {
                self.walk(x);
                self.walk(idx);
            }
            Node::CallDot { a, b, .. } | Node::CallMatMul { a, b, .. } => {
                self.walk(a);
                self.walk(b);
            }
            Node::TensorMatmul { lhs, rhs, .. } | Node::TensorElemwise { lhs, rhs, .. } => {
                self.walk(lhs);
                self.walk(rhs);
            }
            Node::CallTensorConv2d { x, w, .. } => {
                self.walk(x);
                self.walk(w);
            }

            Node::Const { value, .. } => self.walk_closure_names(std::slice::from_ref(value)),

            Node::FnDef(function, _) => self.inner_function(function),
            // ── Leaf / non-reference nodes ────────────────────────────────
            // Declarations and constructs that introduce no resolvable
            // references inside a fn body (or are handled at module level).
            // #267: closures are desugared before the resolver runs.
            Node::Closure(..)
            // #268: trait/impl are desugared (impls to free fns, traits dropped)
            // before the resolver runs.
            | Node::TraitDef { .. }
            | Node::ImplBlock { .. }
            | Node::ExternConst { .. }
            | Node::TypeAlias { .. }
            | Node::Export { .. }
            | Node::StructDef { .. }
            | Node::EnumDef { .. }
            | Node::Import { .. }
            | Node::ExternBlock { .. }
            | Node::CallTensorRand { .. } => {}
        }
    }
}

/// Resolve undefined references inside one fn body. `params` are pre-bound into
/// the base frame; `injected` is the set of cross-module symbol names already
/// merged into the type env (empty in the single-file check path). Returns the
/// genuinely-unresolved references alongside advisory self-host-only-intrinsic
/// call sites (see `SelfHostOnlyCall`) — the latter never blocks `mindc check` — and the
/// positions of the calls of the io functions (see `io_calls`).
pub fn resolve_fn_body(
    body: &[Node],
    param_names: &[String],
    module: &Module,
    injected: &BTreeSet<String>,
) -> (Vec<Unresolved>, Vec<SelfHostOnlyCall>, HashSet<Span>) {
    debug_assert!(
        BARE_BUILTINS.windows(2).all(|w| w[0] < w[1]),
        "BARE_BUILTINS must be sorted ascending and unique for binary_search"
    );
    let syms = collect_module_syms(module, injected);
    let mut scopes = Scopes::new();
    for p in param_names {
        scopes.bind(p);
    }
    for name in closure_names::refused_captures(module, param_names) {
        scopes.bind_as(name, Binding::Refused);
    }
    let mut resolver = Resolver {
        module,
        syms: &syms,
        scopes,
        out: Vec::new(),
        self_host_only: Vec::new(),
        io_calls: HashSet::new(),
        qualified: &module.spelling.call_qualifiers,
    };
    resolver.walk_block(body);
    (resolver.out, resolver.self_host_only, resolver.io_calls)
}
