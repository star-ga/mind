// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The diagnostic codes of the name pass.

/// Undefined-variable diagnostic code (issue #23). A bare identifier that
/// resolves to nothing in any scope frame or module-level symbol source.
pub const UNKNOWN_IDENT_CODE: &str = "E2002";
/// Undefined-call diagnostic code (issue #23): the callee is no local, module fn, intrinsic or import.
pub const UNKNOWN_CALL_CODE: &str = "E2003";
/// Unknown-enum-variant diagnostic code. A qualified `Enum::Variant` path whose
/// HEAD names a locally-declared enum but whose variant is not one of that
/// enum's declared variants — a silent-miscompile typo (the lowerer would fold
/// the unknown variant to discriminant tag 0). Deferred for non-local /
/// cross-module / associated-fn heads (those are a separate resolution concern).
pub const UNKNOWN_VARIANT_CODE: &str = "E2008";
/// Undeclared-assignment-target diagnostic code. An assignment whose l-value name is bound NOWHERE:
/// not in an active local scope frame, and not a module-level name that a function sees. The loose
/// lowerer would silently make a fresh variable: `conter = counter + 1` gave wrong output.
pub const UNDECLARED_ASSIGN_CODE: &str = "E2009";
/// Function-value-call diagnostic code. A call whose callee resolves ONLY as a
/// local lexical binding (`let f = add1` / a value param) and to NOTHING
/// emittable — not a module fn, intrinsic (`__mind_*`), tensor.* builtin,
/// BARE_BUILTIN, std-surface intrinsic, cross-module import, or `::`-qualified
/// path. First-class functions do not exist yet: the front-end used to ACCEPT
/// such a call and the backend then synthesised a call to an undefined
/// `func.func private @<name>`, so `--emit-shared` produced an .so with an
/// UNDEFINED symbol (`nm -D` shows `U f`) that fails at dlopen. Fail loud at
/// COMPILE instead of at link.
pub const FN_VALUE_CALL_CODE: &str = "E2012";
/// In the text of that code where a function has the name of the value too.
pub const HIDES: &str = "is a value here, not the function";

/// Self-host-only-intrinsic diagnostic code. A call whose callee resolves (via `call_resolvable`'s
/// blanket `__mind_*` acceptance) but is NOT one of the arity-checked, cross-backend
/// `STD_SURFACE_INTRINSICS` entries. Advisory only — `mindc check` still passes (this is a Warning,
/// not an Error), but it tells the user `mindc build`'s Rust/MLIR backends cannot emit this call.
/// Before this code existed, such a call was silently accepted with zero
/// diagnostic at check-time, then either failed to link or (via the
/// launcher-script fallback in `src/project/mod.rs`) produced a script instead
/// of a native binary while `mindc build` still reported "Finished" exit 0.
pub const SELF_HOST_ONLY_CALL_CODE: &str = "E2024";
