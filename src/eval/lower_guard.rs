// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Lowering behind a panic boundary.
//!
//! A fail-closed guard in lowering (an unsupported construct that would
//! otherwise become a silent const-0) is a `panic!`. A caller that turns source
//! into an artifact reports that as a coded refusal instead of aborting the
//! process. Each `lower_to_ir` call re-initialises its thread-local tables at
//! entry, so a caught panic cannot leak into the next compile on the thread.

use std::cell::Cell;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Once;

use super::materialization::{MaterializationLimits, MaterializationRefusal};
use crate::ast::Module;
use crate::ir::IRModule;

/// Why guarded lowering produced no IR.
#[derive(Debug)]
pub enum LoweringFailure {
    /// A deterministic materialisation budget refused the module.
    Materialization(MaterializationRefusal),
    /// A fail-closed lowering guard refused a construct; the text is its reason.
    Refused(String),
}

impl fmt::Display for LoweringFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Materialization(refusal) => write!(f, "{refusal}"),
            Self::Refused(why) => write!(f, "lowering refused the program: {why}"),
        }
    }
}

impl From<LoweringFailure> for crate::pipeline::CompileError {
    fn from(failure: LoweringFailure) -> Self {
        match failure {
            LoweringFailure::Materialization(refusal) => Self::Materialization(refusal),
            refused => Self::LoweringRefused(refused.to_string()),
        }
    }
}

impl From<LoweringFailure> for super::EvalError {
    fn from(failure: LoweringFailure) -> Self {
        Self::UnsupportedMsg(failure.to_string())
    }
}

thread_local! {
    /// Depth of guarded lowering on this thread: its panics print nothing.
    static QUIET: Cell<u32> = const { Cell::new(0) };
}

static HOOK: Once = Once::new();

/// Install, once per process, a hook that is silent inside guarded lowering
/// on the panicking thread and calls the previous hook everywhere else.
fn install_quiet_hook() {
    HOOK.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if QUIET.try_with(Cell::get).unwrap_or(0) == 0 {
                previous(info);
            }
        }));
    });
}

/// Lowers the depth again on every exit, unwinding included.
struct QuietScope;

impl QuietScope {
    fn enter() -> Self {
        QUIET.with(|q| q.set(q.get() + 1));
        Self
    }
}

impl Drop for QuietScope {
    fn drop(&mut self) {
        QUIET.with(|q| q.set(q.get().saturating_sub(1)));
    }
}

/// [`super::lower::lower_to_ir_with_limits`] with every lowering panic
/// returned as [`LoweringFailure::Refused`].
pub fn lower_to_ir_guarded(
    module: &Module,
    limits: MaterializationLimits,
) -> Result<IRModule, LoweringFailure> {
    install_quiet_hook();
    let lowered = {
        let _quiet = QuietScope::enter();
        catch_unwind(AssertUnwindSafe(|| {
            super::lower::lower_to_ir_with_limits(module, limits)
        }))
    };
    match lowered {
        Ok(result) => result.map_err(LoweringFailure::Materialization),
        Err(payload) => Err(LoweringFailure::Refused(
            payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("(no message)")
                .to_string(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lowering_panic_is_returned_and_the_thread_stays_usable() {
        let undefined = crate::ast::Node::Lit(
            crate::ast::Literal::Ident("nope".to_string()),
            crate::ast::Span::new(0, 0),
        );
        let module = Module {
            items: vec![undefined],
            ..Default::default()
        };
        let err = lower_to_ir_guarded(&module, MaterializationLimits::default()).unwrap_err();
        assert!(
            matches!(&err, LoweringFailure::Refused(why) if why.contains("undefined identifier")),
            "{err}"
        );
        assert_eq!(QUIET.with(Cell::get), 0, "depth restored after unwind");
        let ok = lower_to_ir_guarded(&Module::default(), MaterializationLimits::default());
        assert!(ok.is_ok(), "next lowering on the same thread works");
    }
}
