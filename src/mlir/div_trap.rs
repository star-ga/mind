// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! W2-trap: the deterministic integer-division trap of the MLIR lowering.
//! `x / 0` and `x % 0` exit the process, at every integer width, with
//! [`MIND_DIV_TRAP_EXIT_CODE`] through an internal `@__mind_div_trap`
//! trampoline (docs/errors.md "Integer division trap"); the pure-MIND native
//! emitter uses the same status. A signed `MIN / -1` is `MIN` and `MIN % -1`
//! is 0. A C call through
//! a null address (spec "Extern bindings") exits with
//! [`MIND_NULL_CALL_EXIT_CODE`] through `@__mind_null_call_trap`, the same way.

use super::{LoweringContext, MlirLowerError, extern_ret_mlir_ty};

/// Process exit status of the integer-division trap (W2-trap, docs/errors.md
/// "Integer division trap"): a zero divisor, at every width, terminates the
/// process with this status and writes nothing further. The pure-MIND native
/// emitter uses the same value (`nb_div_trap_code` in
/// examples/mindc_mind/main.mind), so both backends agree.
pub(super) const MIND_DIV_TRAP_EXIT_CODE: i32 = 79;

/// The call a division trap guard emits. `@__mind_div_trap` is an internal
/// trampoline the module assembler defines once (scanning for this text) that
/// calls libc `_exit(MIND_DIV_TRAP_EXIT_CODE)`; routing through it keeps the
/// guard independent of how (or whether) the program declares `_exit` itself.
pub(super) const DIV_TRAP_CALL: &str = "llvm.call @__mind_div_trap()";

/// Process exit status of a C call through a null address (docs/errors.md).
pub(super) const MIND_NULL_CALL_EXIT_CODE: i32 = 78;

/// The call a null-address guard emits; its trampoline is defined like
/// `@__mind_div_trap`'s, once, when the module text names it.
const NULL_CALL_TRAP_CALL: &str = "llvm.call @__mind_null_call_trap()";

/// Process exit status of a failed allocation (docs/errors.md).
const MIND_ALLOC_TRAP_EXIT_CODE: i32 = 70;

/// The call of [`scratch_guard`]. Its trampoline is weak: the body of the runtime,
/// which also writes the line of the trap, takes its place where it is linked.
const SCRATCH_TRAP_CALL: &str = "llvm.call @__mind_blas_scratch_trap()";

impl LoweringContext {
    /// The one lowering of an integer `/` or `%` (`op`: `arith.divsi`, `divui`, `remsi`, `remui`)
    /// of `lhs` by `rhs`; `known` is the value of a constant divisor. A zero divisor traps, and
    /// `_exit` writes nothing after it. The signed quotient of `MIN` and -1 has no value in LLVM
    /// (x86 `idiv` raises #DE, AArch64 `sdiv` gives `MIN`): its divisor is 1, which gives `MIN`
    /// and the remainder 0. So the division that stays in the text is defined for all operands.
    /// A constant divisor that is not 0, nor -1 for a signed type, needs no guard.
    pub(super) fn emit_int_division(
        &mut self,
        n: usize,
        op: &str,
        (lhs, rhs, known): (&str, &str, Option<i64>),
        ity: &str,
        unsigned: bool,
    ) {
        // A `bool` is 0 or 1, and signed `i1` would read 1 as -1, its own least value.
        let (op, unsigned) = match ity {
            "i1" => (op.replace("si", "ui"), true),
            _ => (op.to_string(), unsigned),
        };
        let known = known.map(|v| match ity {
            "i32" => i64::from(v as i32),
            "i1" => v & 1,
            _ => v,
        });
        if known.is_some_and(|v| v != 0 && (unsigned || v != -1)) {
            self.emit_line(&format!("    %{n} = {op} {lhs}, {rhs} : {ity}"));
            return;
        }
        let sign = if ity == "i64" { 63 } else { 31 };
        let (u, one, guard) = if unsigned {
            let lines = vec![
                format!("%udzc{n} = arith.constant 0 : {ity}"),
                format!("%udisz{n} = arith.cmpi \"eq\", {rhs}, %udzc{n} : {ity}"),
            ];
            ("u", format!("%udisz{n}"), lines)
        } else {
            // MIN is 1 << (width - 1): no literal of the type has its magnitude.
            let lines = vec![
                format!("%dsix{n} = arith.constant {sign} : {ity}"),
                format!("%dmin{n} = arith.shli %done{n}, %dsix{n} : {ity}"),
                format!("%dn1{n} = arith.constant -1 : {ity}"),
                format!("%dzc{n} = arith.constant 0 : {ity}"),
                format!("%dism{n} = arith.cmpi \"eq\", {lhs}, %dmin{n} : {ity}"),
                format!("%disn{n} = arith.cmpi \"eq\", {rhs}, %dn1{n} : {ity}"),
                format!("%dovf{n} = arith.andi %dism{n}, %disn{n} : i1"),
                format!("%disz{n} = arith.cmpi \"eq\", {rhs}, %dzc{n} : {ity}"),
                format!("%dsub{n} = arith.ori %dovf{n}, %disz{n} : i1"),
            ];
            ("", format!("%dsub{n}"), lines)
        };
        let tail = [
            format!("%{u}dsf{n} = arith.select {one}, %{u}done{n}, {rhs} : {ity}"),
            format!("scf.if %{u}disz{n} {{"),
            format!("  {DIV_TRAP_CALL} : () -> ()"),
            "}".to_string(),
            format!("%ddt{n} = {op} {lhs}, %{u}dsf{n} : {ity}"),
            format!("%ddz{n} = arith.constant 0 : {ity}"),
            format!("%{n} = arith.select %{u}disz{n}, %ddz{n}, %ddt{n} : {ity}"),
        ];
        self.emit_line(&format!("    %{u}done{n} = arith.constant 1 : {ity}"));
        for line in guard.iter().chain(&tail) {
            self.emit_line(&format!("    {line}"));
        }
    }

    /// `scf.if <null> { __mind_null_call_trap() }` ahead of a call through an
    /// address; the trampoline `_exit`s with [`MIND_NULL_CALL_EXIT_CODE`].
    #[cfg(feature = "std-surface")]
    pub(super) fn emit_null_call_guard(&mut self, null: &str) {
        self.emit_line(&format!("    scf.if {null} {{"));
        self.emit_line(&format!("      {NULL_CALL_TRAP_CALL} : () -> ()"));
        self.emit_line("    }");
    }
}

/// The check of the three scratch panels `%<p>_cs`, `_pa` and `_pb` of a blocked
/// kernel: when `@malloc` gave none for one of them, the process stops with the
/// allocation trap of the runtime (exit status 70) before a panel is used.
#[cfg(feature = "std-surface")]
pub(super) fn scratch_guard(p: &str) -> String {
    format!(
        "    %{p}_nul = llvm.mlir.zero : !llvm.ptr\n    \
         %{p}_csx = llvm.icmp \"eq\" %{p}_cs, %{p}_nul : !llvm.ptr\n    \
         %{p}_pax = llvm.icmp \"eq\" %{p}_pa, %{p}_nul : !llvm.ptr\n    \
         %{p}_pbx = llvm.icmp \"eq\" %{p}_pb, %{p}_nul : !llvm.ptr\n    \
         %{p}_x2 = arith.ori %{p}_csx, %{p}_pax : i1\n    \
         %{p}_x3 = arith.ori %{p}_x2, %{p}_pbx : i1\n    \
         scf.if %{p}_x3 {{\n      \
         {SCRATCH_TRAP_CALL} : () -> ()\n    }}"
    )
}

/// Is the line `call` in `mlir`? The library takes many bytes of a text in one step only for a
/// pattern of at most 32 bytes, so a short part of the line is looked for first.
fn has_call(mlir: &str, call: &str) -> bool {
    mlir.contains(call.get(..32).unwrap_or(call)) && mlir.contains(call)
}

/// Define the internal `@__mind_div_trap` trampoline once iff a division trap
/// guard was emitted (authoritative buffer scan, like `@malloc`). It calls libc
/// `_exit(MIND_DIV_TRAP_EXIT_CODE)`. A module with no integer division emits
/// nothing new.
pub(super) fn append_trampoline(
    ctx: &LoweringContext,
    out: &mut String,
) -> Result<(), MlirLowerError> {
    #[cfg(feature = "std-surface")]
    let references = |call: &str| {
        has_call(&ctx.body, call)
            || has_call(&ctx.user_fns, call)
            || has_call(&ctx.mt_workers, call)
    };
    #[cfg(not(feature = "std-surface"))]
    let references = |call: &str| has_call(&ctx.body, call);
    let mut decl_done = false;
    for (call, code) in [
        (DIV_TRAP_CALL, MIND_DIV_TRAP_EXIT_CODE),
        (NULL_CALL_TRAP_CALL, MIND_NULL_CALL_EXIT_CODE),
        (SCRATCH_TRAP_CALL, MIND_ALLOC_TRAP_EXIT_CODE),
    ] {
        if references(call) {
            out.push_str(&match trampoline(ctx, call, code, decl_done) {
                // A program that takes both exit names keeps the stop of the runtime.
                Err(_) if call == SCRATCH_TRAP_CALL => {
                    "  llvm.func @__mind_blas_scratch_trap()\n".to_string()
                }
                text => text?,
            });
            decl_done = true;
        }
    }
    Ok(())
}

/// The libc process-exit symbol the trampoline calls: `_exit`, or its C99 twin
/// `_Exit` (same contract: no atexit handlers, no stdio flush) when the program
/// defines its own MIND fn named `_exit` (a second `_exit` symbol would clash
/// with it, and calling it would run the program's function instead of
/// exiting). A program that defines both names is refused.
fn exit_symbol(ctx: &LoweringContext) -> Result<&'static str, MlirLowerError> {
    #[cfg(feature = "std-surface")]
    let defines = |name: &str| ctx.defined_fns.contains(name);
    #[cfg(not(feature = "std-surface"))]
    let defines = |_name: &str| {
        let _ = ctx;
        false
    };
    match (defines("_exit"), defines("_Exit")) {
        (false, _) => Ok("_exit"),
        (true, false) => Ok("_Exit"),
        (true, true) => Err(MlirLowerError::ShapeError(
            "the program defines functions named both `_exit` and `_Exit`; the integer \
             division trap exits the process through one of these libc symbols"
                .to_string(),
        )),
    }
}

/// The W2-trap trampoline `llvm.func internal @__mind_div_trap()`, plus the
/// declaration of the exit symbol it needs ([`exit_symbol`]). When the program
/// declares that symbol itself (`extern "C" fn _exit`), the declaration (emitted
/// from `extern_c_fns`, whose integer parameter may be widened to `i64`) is
/// reused and the call is typed to match it; a declaration that does not take
/// exactly one integer is refused rather than called with a guessed signature.
fn trampoline(
    ctx: &LoweringContext,
    trap_call: &str,
    code: i32,
    exit_declared: bool,
) -> Result<String, MlirLowerError> {
    let sym = exit_symbol(ctx)?;
    let trap = &trap_call["llvm.call ".len()..trap_call.len() - 2]; // `@__mind_*_trap`
    #[cfg(feature = "std-surface")]
    let user_decl = ctx.extern_c_fns.get(sym);
    #[cfg(not(feature = "std-surface"))]
    let user_decl: Option<&(Vec<String>, Option<String>)> = None;
    let (decl, param, ret) = match user_decl {
        None if exit_declared => (String::new(), "i32".to_string(), None),
        None => (
            format!("  llvm.func @{sym}(i32)\n"),
            "i32".to_string(),
            None,
        ),
        Some(sig) => {
            let (params, ret_type) = (&sig.0, &sig.1);
            let is_int = |t: &str| matches!(t, "i8" | "i16" | "i32" | "i64");
            if params.len() != 1 || !is_int(params[0].as_str()) {
                return Err(MlirLowerError::ShapeError(format!(
                    "the program declares `{sym}` with parameters {params:?}; the integer \
                     division trap calls `{sym}(status)` and needs exactly one integer \
                     parameter"
                )));
            }
            let ret = ret_type
                .as_deref()
                .map(extern_ret_mlir_ty)
                .unwrap_or("i64")
                .to_string();
            (String::new(), params[0].clone(), Some(ret))
        }
    };
    let call = match &ret {
        None => format!("    llvm.call @{sym}(%0) : ({param}) -> ()\n"),
        Some(r) => format!("    %1 = llvm.call @{sym}(%0) : ({param}) -> {r}\n"),
    };
    let linkage = match trap_call {
        SCRATCH_TRAP_CALL => "weak hidden",
        _ => "internal",
    };
    Ok(format!(
        "{decl}  llvm.func {linkage} {trap}() {{\n    \
         %0 = llvm.mlir.constant({code} : {param}) : {param}\n\
         {call}    llvm.unreachable\n  }}\n"
    ))
}
