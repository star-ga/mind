//! Runnable-artifact ABI gate (release-readiness P1.1).
//!
//! A pure, read-only pre-pass over the parsed + type-checked AST that fails
//! LOUD on the constructs the *runnable* (object / shared-library) lowering
//! path would otherwise SILENTLY MISCOMPILE — so a stranger never receives a
//! wrong-but-`rc=0` executable artifact. For a deterministic, evidence-signing
//! compiler a confidently-wrong `.so` is the worst outcome: it carries a valid
//! signature over incorrect code.
//!
//! Scope is exactly the i64-scalar ABI the shipped backend lowers correctly.
//! The gate is enforced ONLY when emitting a runnable artifact (`--emit-obj` /
//! `--emit-shared`). The inspection / IR surfaces (`mindc check`, `--emit-ir`,
//! `--emit-mlir`, `--emit-mic3`) are intentionally left untouched: there a
//! `i32`/`u32`/`tensor` annotation is a perfectly valid *type* (and the test
//! suite type-checks such programs heavily) — it simply does not yet *lower*
//! to a correct runnable artifact.
//!
//! The walk NEVER mutates the module/IR and produces zero diagnostics for an
//! all-i64 program, so the mic@3 self-host fixed point stays byte-identical
//! (keystone 7/7). Verified false-positive-free against `std/`, `examples/`,
//! and `examples/mindc_mind/main.mind`.
//!
//! Gate set (the *silent* sub-i64-ABI miscompiles; genuinely loud paths —
//! e.g. float struct fields, unsupported tensor ops — are left to the existing
//! lowering errors). Sub-i64 struct *fields* are no longer gated: the
//! width-aware struct ABI lowers them with a canonical offset table + typed
//! store/load. Sub-i64 integer function params/returns are no longer gated
//! either: `i32`/`u32` lower via the physical-i32 MLIR ABI, and
//! `i8`/`u8`/`i16`/`u16` via the i64-SLOT narrow-signature ABI (entry mask +
//! per-return-site mask in `src/eval/lower.rs`). The remaining gated
//! constructs:
//!   * a `tensor` / `diff tensor` function parameter or return: erases to the
//!     i64 ABI and is silently treated as a scalar integer.
//!
//! `extern "C"` blocks are EXEMPT — the C-ABI boundary legitimately declares
//! narrow ints and maps them to the platform contract.

use super::one_tuple;
use crate::ast::{Module, Node, Span as AstSpan};
use crate::diagnostics::{Diagnostic, Span};
use crate::type_checker::nerve_walk::walk;

mod scalar_return;
pub use scalar_return::check_enum_handle_scalar_return;

#[path = "abi_gate_tensor.rs"]
mod tensor_admission;

/// The functions, the enums and the structs of `items`, those of a `module { .. }` block too.
fn declarations(items: &[Node]) -> Vec<&Node> {
    let mut found = Vec::new();
    for item in items {
        match item {
            Node::Block { stmts, .. } => found.extend(declarations(stmts)),
            Node::FnDef(..) | Node::EnumDef { .. } | Node::StructDef { .. } => found.push(item),
            _ => {}
        }
    }
    found
}

const PHASE: &str = "lower";
const HELP: &str = "the shipped backend lowers only the i64-scalar ABI; this construct is not yet \
     lowerable to a runnable artifact (RUNS burndown). Run it with the `mind` interpreter, or keep \
     the compiled path to the i64 subset.";
/// Return diagnostics for constructs the runnable object/shared path cannot lower.
pub fn check_runnable_lowerable(
    module: &Module,
    _ir: &crate::ir::IRModule,
    src: &str,
    file: Option<&str>,
) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    // Function signatures and actual fixed-array operations are gated; declarations alone are not.
    for item in declarations(&module.items) {
        let Node::FnDef(fd, span) = item else {
            continue;
        };
        let (name, params, ret_type) = (&fd.name, &fd.params, &fd.ret_type);
        for p in params {
            if let Some(reason) = tensor_admission::param_non_i64(&p.ty) {
                out.push(mk(
                    src,
                    file,
                    p.span,
                    "lower::non_i64_param",
                    format!(
                        "parameter `{}` of `{name}` is not lowerable to a runnable artifact: \
                         {reason}",
                        p.name
                    ),
                ));
            }
        }
        if let Some(reason) = ret_type.as_ref().and_then(tensor_admission::sig_non_i64) {
            out.push(mk(
                src,
                file,
                *span,
                "lower::non_i64_return",
                format!(
                    "return type of `{name}` is not lowerable to a runnable artifact: {reason}"
                ),
            ));
        }
    }
    #[cfg(feature = "std-surface")]
    crate::eval::abi_gate_struct_ops::check_fixed_struct_array_operations(
        module, _ir, src, file, &mut out,
    );
    out
}

fn mk(src: &str, file: Option<&str>, span: AstSpan, code: &'static str, msg: String) -> Diagnostic {
    Diagnostic::error(PHASE, code, msg)
        .with_span(Span::from_offsets(src, span.start(), span.end(), file))
        .with_help(HELP)
}

// ── Fail-closed gate: unresolved generic calls (CRITICAL #2) ──────────────────
//
// A generic call `id(x)` whose argument's concrete type cannot be inferred in
// the bounded monomorphization slice was a SILENT MISCOMPILE: the lowering left
// a bare `@id` reference (the `id$T` body was never emitted), so `--emit-shared`
// wrote an EXIT=0 `.so` with an UNDEFINED symbol (`nm -D` => `U id`; dlopen =>
// "undefined symbol: id"). This gate flags exactly those calls so the runnable
// path fails LOUD with a file:line span instead of shipping a broken artifact.
//
// ZERO false positives BY CONSTRUCTION: it can only fire on a call whose callee
// is in the declared-generic-template set (a `FnDef` with a non-empty
// `type_params`), which is EMPTY for every non-generic / intrinsic / extern-C /
// BLAS program — so a `__mind_*` runtime intrinsic, an `extern "C"` symbol, a
// monomorphized `id$i64`, or any ordinary user fn can NEVER be flagged. The
// accept/reject decision reads the SAME table of argument types the lowering
// reads (`generic_scope`), so the gate flags exactly the calls the lowering
// would leave dangling — they cannot drift. Empty `Vec` for a
// non-generic module => keystone / canaries byte-identical.

const GENERIC_HELP: &str = "a generic call monomorphizes only when its argument's concrete type is \
     inferable in the shipped slice: an int/float literal, or an enclosing-fn parameter of scalar \
     type; a record only where the function gives its values of that type back unchanged. Bind \
     the argument to a typed parameter, or run it with the `mind` interpreter.";

struct GenCtx<'a> {
    templates: &'a std::collections::BTreeMap<&'a str, &'a Node>,
    /// The type of each generic argument in the scope of its call: the table that the
    /// lowering picks the instance from.
    types: &'a crate::eval::lower::generic_scope::ArgTypes,
    src: &'a str,
    file: Option<&'a str>,
}

/// Flag every call to a generic template whose argument cannot be monomorphized
/// — the calls the lowering would otherwise leave as a dangling bare-template
/// reference (an undefined symbol in the runnable artifact). Enforced ONLY on
/// the emit path (wired into `runnable_blockers` in `pipeline.rs`).
pub fn check_generic_resolvable(module: &Module, src: &str, file: Option<&str>) -> Vec<Diagnostic> {
    use crate::eval::lower::{generic_instance, generic_scope};
    // Declared-generic-template set: IDENTICAL to the set the lowering registers. A
    // module without one is inert here (and byte-identity safe).
    let templates = generic_instance::templates(&module.items);
    if templates.is_empty() {
        return Vec::new();
    }
    // The records, the results of the calls and the aliases, read as the lowering reads them
    // (lockstep).
    #[cfg(feature = "std-surface")]
    let _aliases = crate::eval::type_aliases::LocalTypeAliases::new(&module.items).install();
    generic_scope::records::install(module);
    let fn_returns = generic_instance::returns(&module.items);
    let mut out = Vec::new();
    // A generic TEMPLATE is never lowered itself, only its concrete instances: `id(y)` over a
    // type parameter `y` resolves at the instantiation, so a template body is not checked here.
    // An instance whose own inner generic call has no instance is refused where the lowering
    // makes it.
    for item in declarations(&module.items) {
        let Node::FnDef(fd, _) = item else {
            continue;
        };
        if !fd.type_params.is_empty() {
            continue;
        }
        // The SAME table that the lowering builds, so both decide alike at every call.
        let types = generic_scope::arg_types(&fd.params, &fd.body, &fn_returns);
        let ctx = GenCtx {
            templates: &templates,
            types: &types,
            src,
            file,
        };
        for stmt in &fd.body {
            walk(stmt, &mut |node| flag_generic_call(node, &ctx, &mut out));
        }
    }
    out
}

/// Flag a `Call` to a generic template that is not monomorphizable.
fn flag_generic_call(node: &Node, ctx: &GenCtx, out: &mut Vec<Diagnostic>) {
    let Node::Call { callee, args, span } = node else {
        return;
    };
    let type_of = |arg: &Node| ctx.types.get(&arg.span()).cloned();
    let unbound = |item: &&Node| {
        matches!(item, Node::FnDef(fd, _)
            if crate::eval::lower::generic_instance::bind(fd, args, type_of).is_none())
    };
    if ctx.templates.get(callee.as_str()).is_some_and(unbound) {
        out.push(
            Diagnostic::error(
                PHASE,
                "lower::unresolved_generic",
                format!(
                    "call to generic `{callee}` cannot be monomorphized: its argument's \
                     concrete type is not inferable here, so the lowering would emit a \
                     dangling `@{callee}` reference (an undefined symbol in the artifact)"
                ),
            )
            .with_span(Span::from_offsets(
                ctx.src,
                span.start(),
                span.end(),
                ctx.file,
            ))
            .with_help(GENERIC_HELP),
        );
    }
}

// ── Fail-closed gate: enum match sub-pattern the runnable path miscompiles ─────
//
// v1 enum match lowers a payload sub-pattern only when each field is an `Ident`
// (bound from its record slot) or a `Wildcard` (skipped). A NESTED or LITERAL
// sub-pattern (`Some(Some(x))`, `Some(0)`) bails `desugar_match_to_if` to `None`,
// and the `Node::Match` lowering's fallback then evaluates every arm sequentially
// and returns the LAST one's value — a SILENT MISCOMPILE (no error, no crash,
// wrong value). Multi-field tuple variants DO lower now (each field is stored
// into its own record slot), so they are no longer gated.
//
// This gate flags the unsupported sub-patterns on the runnable path so they fail
// LOUD with a span instead of silently miscompiling. Inert (empty,
// byte-identity-safe) for any program with no payload-carrying enum.

const MATCH_RUNNABLE_HELP: &str = "v1 enum match lowers a payload sub-pattern only when each field is a binding (`Ident`), a \
     wildcard (`_`), or a single-level tuple of bindings/wildcards — e.g. `Some(v)`, \
     `Pair::P(a, b)`, `Pair::P(a, _)`, `Ok((a, b))`. A deeper-nested or literal sub-pattern \
     (`Some(Some(x))`, `Some(0)`, `Ok(((a, b), c))`) is not yet lowerable: the match would fall \
     back to a sequential evaluation that returns the wrong arm. Match the field with a binding \
     and test it in the arm body, or run it with the `mind` interpreter.";

/// `true` when a match arm's payload sub-patterns are all ones the v1 desugar
/// lowers correctly: each field is an `Ident` (bind it from its slot), a
/// `Wildcard` (skip it), or a single-level `Tuple` of Idents/Wildcards
/// (`Ok((a, b))` — the payload slot holds the tuple aggregate's handle; the
/// desugar binds the handle then loads each element). MUST mirror `sub_ok` in
/// `desugar_match_to_if`'s `build_binds` (`src/eval/lower.rs`) exactly: a
/// DEEPER-nested or LITERAL sub-pattern (`Some(Some(x))`, `Some(0)`) bails
/// the desugar, so it must stay rejected here (loud, fail-closed).
fn payload_subpattern_supported(args: &[crate::ast::Pattern]) -> bool {
    use crate::ast::Pattern as P;
    args.iter().all(|p| match p {
        P::Ident(_) | P::Wildcard => true,
        P::Tuple(inner) => inner.iter().all(|q| matches!(q, P::Ident(_) | P::Wildcard)),
        _ => false,
    })
}

/// Flag match shapes the runnable lowering would SILENTLY MISCOMPILE. Two
/// classes: (a) an `EnumVariant`/`EnumStruct` arm with a nested or literal
/// payload sub-pattern (`Some(Some(x))`, `E::V { x: 0 }`); (b) a whole-arm
/// FLOAT / STRING literal pattern (`1.0 =>`, `"x" =>`) or a top-level TUPLE
/// pattern (`(a, b) =>`). All of these bail `desugar_match_to_if` to a
/// sequential fallback (`src/eval/lower.rs`) that IGNORES the scrutinee and
/// returns the LAST arm's value — a silent wrong result (reproduced:
/// `match x { 1.0 => 10, 2.0 => 20 }` returns 20 for every `x`;
/// `match (1,2) { (a,b) => a+b, _ => 0 }` returns 0). Inert (empty) for a module
/// whose matches use only int-literal / wildcard / ident / enum-variant arms
/// with binding-or-wildcard payloads, so the mic@3 self-host fixed point stays
/// byte-identical (keystone 7/7).
pub fn check_match_runnable(module: &Module, src: &str, file: Option<&str>) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    // Every item and every expression below it: `nerve_walk` has no catch-all arm, so a place
    // that this gate does not see cannot come back with a new node kind.
    for item in &module.items {
        walk(item, &mut |node| {
            if let Node::Match { arms, .. } = node {
                flag_match(node.span(), arms, src, file, &mut out);
            }
        });
    }
    out
}

const AMBIG_CTOR_HELP: &str = "a bare payload constructor `V(...)` resolves against every `Enum::V` in the \
     program in deterministic map order, so when the SAME variant name carries a payload in TWO enums \
     the bare form silently picks the first — a wrong-enum tag that then matches the wrong arm. Qualify \
     it with the target enum: `Zeta::V(...)` instead of `V(...)`.";

/// Flag a BARE payload constructor call `V(x)` whose short name `V` carries a
/// payload in more than one declared enum. No enum owns it, and the first `Enum::V` in
/// map order would give the tag of a wrong enum. The type checker refuses such a name
/// first (`resolve::bare_variants`); this is the backstop of the runnable path. A function
/// of that name is the callee.
pub fn check_ambiguous_bare_ctor(
    module: &Module,
    src: &str,
    file: Option<&str>,
) -> Vec<Diagnostic> {
    // short variant name -> count of DISTINCT enums that declare it with a payload.
    let mut short_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for item in declarations(&module.items) {
        if let Node::EnumDef { variants, .. } = item {
            for v in variants.iter().filter(|v| !v.payload.is_empty()) {
                *short_counts.entry(v.name.clone()).or_insert(0) += 1;
            }
        }
    }
    // A call of a name that the module defines as a function is that function, no variant.
    let function = |name: &str| {
        let is = |item: &Node| matches!(item, Node::FnDef(own, _) if own.name == name);
        module.items.iter().any(is)
    };
    // Ambiguous = a payload variant name declared in >= 2 enums.
    let ambiguous: std::collections::HashSet<String> = short_counts
        .into_iter()
        .filter(|(name, n)| *n >= 2 && !function(name))
        .map(|(name, _)| name)
        .collect();
    let mut out = Vec::new();
    if ambiguous.is_empty() {
        return out;
    }
    for item in &module.items {
        walk(item, &mut |node| {
            let Node::Call { callee, args, span } = node else {
                return;
            };
            // A BARE (unqualified) callee with a payload whose short name collides.
            #[cfg(feature = "std-surface")]
            let args_of_fn = super::callees::names_fn(callee, *span);
            #[cfg(not(feature = "std-surface"))]
            let args_of_fn = false;
            let bare = !callee.contains("::") && !args.is_empty();
            if bare && ambiguous.contains(callee) && !args_of_fn {
                out.push(
                    Diagnostic::error(
                        PHASE,
                        "lower::ambiguous_bare_ctor",
                        format!(
                            "bare constructor `{callee}` is ambiguous: the payload variant name \
                             `{callee}` is declared in more than one enum, so the lowering would \
                             resolve it to the wrong enum's discriminant and match the wrong arm"
                        ),
                    )
                    .with_span(Span::from_offsets(src, span.start(), span.end(), file))
                    .with_help(AMBIG_CTOR_HELP),
                );
            }
        });
    }
    out
}

/// Flag the arms of one `match` that the runnable lowering would miscompile. A guarded
/// `_`/ident arm is a refutable TEST arm that the desugar routes correctly: no flag for it.
fn flag_match(
    span: AstSpan,
    arms: &[crate::ast::MatchArm],
    src: &str,
    file: Option<&str>,
    out: &mut Vec<Diagnostic>,
) {
    // String-match v1: string-literal arms now LOWER (unshadowable
    // length + per-byte equality desugar in `lower.rs`), under two
    // STRUCTURAL preconditions enforced here fail-closed:
    //   1. `String` is an infinite domain, so the match MUST carry an
    //      unguarded catch-all (`_` / bare-ident) arm — no finite set
    //      of literals is exhaustive, and without a terminal `else` a
    //      non-matching scrutinee would silently yield the If-chain's
    //      unit merge value.
    //   2. String arms must not MIX with int/float-literal, enum, or
    //      tuple arms in one match — one scrutinee cannot be both a
    //      String record and an integer/discriminant, and the loose
    //      i64 ABI (strings are opaque handles to the type checker)
    //      cannot catch the ill-typed mix, so an int compare against a
    //      record address would "work" and silently take a wrong arm.
    let has_str_arm = arms.iter().any(|a| {
        matches!(
            &*one_tuple::pattern(&a.pattern),
            crate::ast::Pattern::Literal(crate::ast::Literal::Str(_))
        )
    });
    if has_str_arm {
        let has_catch_all = arms.iter().any(|a| {
            a.guard.is_none()
                && matches!(
                    &*one_tuple::pattern(&a.pattern),
                    crate::ast::Pattern::Wildcard | crate::ast::Pattern::Ident(_)
                )
        });
        if !has_catch_all {
            out.push(
                Diagnostic::error(
                    PHASE,
                    "lower::match_string_not_exhaustive",
                    "match on a String scrutinee has string-literal arms but no \
                     unguarded catch-all — `String` is an infinite domain, so no set \
                     of literal arms is exhaustive; add a final `_ => …` (or bare \
                     binding) arm"
                        .to_string(),
                )
                .with_span(Span::from_offsets(src, span.start(), span.end(), file))
                .with_help(MATCH_RUNNABLE_HELP),
            );
        }
        for a in arms {
            let mixes = !matches!(
                &*one_tuple::pattern(&a.pattern),
                crate::ast::Pattern::Literal(crate::ast::Literal::Str(_))
                    | crate::ast::Pattern::Wildcard
                    | crate::ast::Pattern::Ident(_)
            );
            if mixes {
                out.push(
                    Diagnostic::error(
                        PHASE,
                        "lower::match_string_mixed_patterns",
                        "match mixes a string-literal arm with a non-string test arm \
                         — a scrutinee is either a String (every test arm a string \
                         literal) or a scalar/enum (no string-literal arms); split \
                         the match or fix the arm"
                            .to_string(),
                    )
                    .with_span(Span::from_offsets(src, a.span.start(), a.span.end(), file))
                    .with_help(MATCH_RUNNABLE_HELP),
                );
            }
        }
    }
    for a in arms {
        let pattern = one_tuple::pattern(&a.pattern);
        // Flag an arm whose payload sub-patterns v1 cannot lower (a nested
        // or literal field pattern) — for BOTH tuple-payload variants
        // (`EnumVariant`, `E::V(0)`) AND struct-payload variants
        // (`EnumStruct`, `E::V { x: 0 }`). The `EnumStruct` case was
        // previously UNCHECKED here: its desugar (`lower.rs` normalises the
        // named fields to positional args, `.unwrap_or(Wildcard)`) drops a
        // non-binding field sub-pattern to a wildcard, so `E::V { x: 0 }`
        // matched a value with `x = 5` and returned a garbage value — a
        // SILENT MISCOMPILE — instead of failing loud like the tuple form.
        let unsupported_path = match &*pattern {
            crate::ast::Pattern::EnumVariant { path, args }
                if !payload_subpattern_supported(args) =>
            {
                Some(path.as_str())
            }
            crate::ast::Pattern::EnumStruct { path, fields }
                if !fields.iter().all(|(_, p)| {
                    matches!(
                        p,
                        crate::ast::Pattern::Ident(_) | crate::ast::Pattern::Wildcard
                    )
                }) =>
            {
                Some(path.as_str())
            }
            _ => None,
        };
        if let Some(path) = unsupported_path {
            out.push(
                Diagnostic::error(
                    PHASE,
                    "lower::enum_match_unsupported_payload",
                    format!(
                        "match arm `{path}` binds a nested or literal payload sub-pattern, \
                         which v1 does not lower — only field bindings (`Ident`), \
                         wildcards (`_`), and single-level tuples of bindings \
                         (`Ok((a, b))`) are supported; the match would otherwise silently \
                         fall back to a sequential evaluation and return the wrong arm"
                    ),
                )
                .with_span(Span::from_offsets(src, a.span.start(), a.span.end(), file))
                .with_help(MATCH_RUNNABLE_HELP),
            );
        }
        // A WHOLE-ARM pattern the desugar cannot lower — a FLOAT
        // literal or a top-level TUPLE — bails `desugar_match_to_if` to the
        // sequential fallback that ignores the scrutinee and returns the
        // last arm (a silent wrong value). `desugar_match_to_if` lowers
        // int-literal / STRING-literal / wildcard / ident / enum-variant
        // patterns (string-match v1 preconditions checked above).
        let unsupported_arm = match &*pattern {
            crate::ast::Pattern::Literal(crate::ast::Literal::Float(_)) => Some("a float-literal"),
            crate::ast::Pattern::Tuple(_) => Some("a tuple-destructure"),
            _ => None,
        };
        if let Some(kind) = unsupported_arm {
            out.push(
                Diagnostic::error(
                    PHASE,
                    "lower::match_pattern_unsupported",
                    format!(
                        "match arm uses {kind} pattern, which the runnable v1 lowering does \
                         not support — the match would silently fall back to a sequential \
                         evaluation that ignores the scrutinee and returns the last arm (a \
                         wrong value). Match on an integer/enum discriminant, or run it with \
                         the `mind` interpreter"
                    ),
                )
                .with_span(Span::from_offsets(src, a.span.start(), a.span.end(), file))
                .with_help(MATCH_RUNNABLE_HELP),
            );
        }
    }
}
