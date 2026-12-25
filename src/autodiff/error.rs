// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The errors of the autodiff engine.

/// Errors returned by the autodiff engine.
#[derive(Debug, thiserror::Error)]
pub enum AutodiffError {
    /// The requested function name was not found. The public IR uses a single
    /// module without named functions; the engine therefore only accepts
    /// `"main"` to make intent explicit.
    #[error("function '{0}' not found in module (only 'main' is supported)")]
    FunctionNotFound(String),
    /// The IR module did not provide an output instruction.
    #[error("IR module does not contain any Output instruction")]
    MissingOutput,
    /// The autodiff engine does not have a rule for the encountered operation.
    #[error("unsupported operation for autodiff: {op}")]
    UnsupportedOp { op: &'static str },
    /// A deterministic error when shape or operation requirements are not met.
    #[error("invalid autodiff input: {0}")]
    InvalidInput(String),
    /// Verification of the generated IR failed.
    #[error("autodiff verification failed: {0}")]
    Verification(String),
    /// The provided axes or permutation were invalid for autodiff.
    #[error("invalid axes for autodiff: {reason}")]
    InvalidAxis { reason: String },
    /// Unsupported shape manipulation pattern.
    #[error("unsupported shape pattern for autodiff: {reason}")]
    UnsupportedShape { reason: String },
    /// An instruction the reverse pass cannot differentiate (a `while`/`for`
    /// loop, an `if`, a call) lies on the path from an input to the output.
    /// Refused instead of returning an empty or partial gradient map.
    #[error(
        "autodiff cannot differentiate through {construct}: it lies on the path from an input to the output and the reverse pass has no rule for it (refusing instead of returning an empty or partial gradient map)"
    )]
    UnsupportedConstruct { construct: &'static str },
    /// A loop on that path with no gradient; the reason says what to write.
    #[error(
        "autodiff cannot differentiate through a while/for loop: {reason} (refusing instead of returning an empty or partial gradient map)"
    )]
    UnsupportedLoop { reason: &'static str },
}
