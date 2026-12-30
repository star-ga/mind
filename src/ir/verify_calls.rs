// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Call-site checks that run with module verification.
//!
//! A call to a registered `__mind_*` intrinsic carries exactly the intrinsic's
//! declared arity, at any nesting depth. The C runtime reads that many
//! arguments, so a short call hands it an undefined trailing argument.
//!
//! In a `std-surface` build the type checker reports the same rule as E2005 in
//! EVERY expression position: a `while` body or condition (RFC 0005 Gap 1), an
//! `if` condition or branch including `else if`, a call nested as an argument,
//! a non-final statement of any body, a `for` body, a match arm, a region, a
//! `let` initializer, a return expression, and a closure or impl-method body.
//! `src/type_checker/intrinsic_call_arity.rs` walks the whole tree, and
//! `tests/intrinsic_call_arity.rs` (the checker entry point) and
//! `tests/intrinsic_call_arity_build.rs` (`mindc check`) pin each shape. That
//! pass answers for the rows the Rust/MLIR profile selects
//! (`std_surface_intrinsic_arity`); this verifier checks every row. It runs on
//! every `mindc` path that lowers through MLIR (`build`, `run`, and the
//! `--emit-ir`, `--emit-mic`, `--emit-mic3`, `--emit-mlir` and `--emit-obj`
//! flags) and refuses the call at any depth (E3001), so no wrong-arity call
//! builds even when a caller reaches lowering without the type checker, in a
//! build without `std-surface`, or through a frozen native-only row. Two
//! paths do not reach this verifier and are fenced
//! elsewhere: `--backend native` admits an intrinsic call only through its own
//! profile table at its exact arity, and `mind eval` emits from unverified
//! lowered IR (its own deferred marker in `src/main.rs`) but no intrinsic call
//! reaches its output today: a top-level call is a type error and function
//! definitions are not emitted.
//! The check runs in every build, with or without the `std-surface` feature:
//! the intrinsic table is not feature-gated, so neither is the refusal.

use super::IRModule;
use super::Instr;
use super::verify::IrVerifyError;

/// Verify `module`: the intrinsic call arity, then every structural rule of the
/// module verifier (SSA definition order, operands, output).
pub fn verify_module(module: &IRModule) -> Result<(), IrVerifyError> {
    validate_intrinsic_arity(&module.instrs)?;
    super::verify::verify_module(module)
}

// The declared i64 arity of a registered intrinsic in any profile (the one
// lookup the type checker's arity check shares); a call site must match in
// every profile.
use crate::intrinsics::registered_intrinsic_arity as declared_intrinsic_arity;

/// The one intrinsic that verifies at a second argument count. A failing
/// `assert` lowers to `__mind_assert_fail(msg, span_start, span_end)`
/// (`src/eval/assert_trap.rs`), the three arguments the runtime-support trap
/// reads. The table registers the trap at arity 1, the form the legacy entry
/// of std/sha256.mind calls; that module is a native seed row, so its bytes
/// stay as they are until the reseed. Every other count is refused.
const ASSERT_TRAP_SPAN_FORM: (&str, usize) = ("__mind_assert_fail", 3);

pub(super) fn arity_admitted(name: &str, declared: usize, got: usize) -> bool {
    got == declared || (name == ASSERT_TRAP_SPAN_FORM.0 && got == ASSERT_TRAP_SPAN_FORM.1)
}

fn validate_intrinsic_arity(instrs: &[Instr]) -> Result<(), IrVerifyError> {
    for (instr_index, instr) in instrs.iter().enumerate() {
        if let Instr::Call { name, args, .. } = instr {
            let ours = name.starts_with("__mind_");
            let arity = ours.then(|| declared_intrinsic_arity(name)).flatten();
            if let Some(arity) = arity.filter(|n| !arity_admitted(name, *n, args.len())) {
                return Err(IrVerifyError::InvalidOperand {
                    instr_index,
                    message: format!(
                        "intrinsic `{name}` expects {arity} i64 argument(s) (i64 ABI — RFC 0005); got {}",
                        args.len()
                    ),
                });
            }
        }
        // `instr_bodies` is the one list of body-carrying variants (function
        // bodies, while, if, region), so a new variant cannot be missed here.
        if super::has_bodies(instr) {
            for body in super::instr_bodies(instr) {
                validate_intrinsic_arity(body)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ValueId;

    /// `n` constants and an `n`-argument `__mind_write`, at top level or inside
    /// a function body: the two shapes every feature set can build.
    fn write_call(n: usize, in_fn: bool) -> IRModule {
        intrinsic_call("__mind_write", n, in_fn)
    }

    /// `n` constants and an `n`-argument call to the intrinsic `name`.
    fn intrinsic_call(name: &str, n: usize, in_fn: bool) -> IRModule {
        let mut calls: Vec<Instr> = (0..n).map(|i| Instr::ConstI64(ValueId(i), 1)).collect();
        calls.push(Instr::Call {
            dst: ValueId(n),
            name: name.to_string(),
            args: (0..n).map(ValueId).collect(),
            resolved_callee: None,
        });
        let mut m = IRModule::new();
        if in_fn {
            calls.push(Instr::Return {
                value: Some(ValueId(n)),
            });
            m.instrs.push(Instr::FnDef {
                name: "main".to_string(),
                params: vec![],
                ret_id: Some(ValueId(n)),
                body: calls,
                reap_threshold: None,
                semantic_types: None,
                #[cfg(feature = "std-surface")]
                value_types: std::collections::BTreeMap::new(),
            });
            m.instrs.push(Instr::ConstI64(ValueId(n + 1), 0));
            m.instrs.push(Instr::Output(ValueId(n + 1)));
            m.next_id = n + 2;
        } else {
            m.instrs.extend(calls);
            m.instrs.push(Instr::Output(ValueId(n)));
            m.next_id = n + 1;
        }
        m
    }

    #[test]
    fn a_wrong_arity_intrinsic_call_is_refused_in_every_build() {
        for in_fn in [false, true] {
            for n in [3, 5] {
                let err = verify_module(&write_call(n, in_fn))
                    .expect_err("a wrong-arity __mind_write must not verify");
                assert!(
                    err.to_string()
                        .contains("intrinsic `__mind_write` expects 4 i64 argument(s)"),
                    "{err}"
                );
            }
            verify_module(&write_call(4, in_fn)).expect("a 4-argument __mind_write verifies");
        }
    }

    #[test]
    fn the_assert_trap_verifies_in_its_registered_and_its_span_form_only() {
        let declared = declared_intrinsic_arity("__mind_assert_fail")
            .expect("__mind_assert_fail is a registered intrinsic");
        assert_eq!(
            declared, 1,
            "the registered form is the one-argument legacy trap"
        );
        for in_fn in [false, true] {
            for n in [1, 3] {
                verify_module(&intrinsic_call("__mind_assert_fail", n, in_fn))
                    .unwrap_or_else(|e| panic!("a {n}-argument __mind_assert_fail verifies: {e}"));
            }
            for n in [0, 2, 4] {
                let err = verify_module(&intrinsic_call("__mind_assert_fail", n, in_fn))
                    .expect_err("only the registered and the span form verify");
                assert!(
                    err.to_string()
                        .contains("intrinsic `__mind_assert_fail` expects 1 i64 argument(s)"),
                    "{err}"
                );
            }
            // The second count belongs to the trap alone.
            assert!(verify_module(&write_call(3, in_fn)).is_err());
        }
    }

    /// The record allocator of the compiler (ALLOC-CHECKED) is a registered
    /// one-argument intrinsic, so the verifier of `mindc verify` checks the
    /// arity of every compiler-made record site like that of `__mind_alloc`.
    #[test]
    fn the_checked_record_allocator_has_its_arity_checked() {
        assert_eq!(declared_intrinsic_arity("__mind_alloc_checked"), Some(1));
        for in_fn in [false, true] {
            verify_module(&intrinsic_call("__mind_alloc_checked", 1, in_fn))
                .expect("a 1-argument __mind_alloc_checked verifies");
            for n in [0, 2] {
                let err = verify_module(&intrinsic_call("__mind_alloc_checked", n, in_fn))
                    .expect_err("a wrong-arity __mind_alloc_checked must not verify");
                assert!(
                    err.to_string()
                        .contains("intrinsic `__mind_alloc_checked` expects 1 i64 argument(s)"),
                    "{err}"
                );
            }
        }
    }
}
