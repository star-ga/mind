// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The sentence after each native refusal names the MLIR back end only in a
//! binary that has it; a binary built without `mlir-build` says that it has
//! none. The exact text of each build is pinned here. `native_embedded_seed`
//! checks that the `mindc` binary prints this same constant, and the unit test
//! `native_request_refusals_are_named` checks which of the two it is.
//!
//! The eight refusal texts that advise `--backend mlir` take that advice from the
//! same hint path of `toolchain_pin` (`mlir_only` and the `MLIR_*` consts). A binary
//! built without `mlir-build` prints no `--backend mlir` advice in any of them; a
//! binary with it prints today's text byte for byte (tests/native_mlir_hint_sites.rs).

use libmind::project::toolchain_pin::MLIR_SELECTION_HINT;

#[cfg(feature = "mlir-build")]
const WANT: &str = "Select the MLIR backend with `--backend mlir` or `[build] backend = \"mlir\"` \
                    (needs mlir-opt, mlir-translate, clang).";
#[cfg(not(feature = "mlir-build"))]
const WANT: &str = "This binary has no MLIR backend (built without mlir-build).";

#[test]
fn the_refusal_hint_is_the_exact_text_of_this_build() {
    assert_eq!(MLIR_SELECTION_HINT, WANT);
    assert_eq!(
        MLIR_SELECTION_HINT.contains("--backend mlir"),
        cfg!(feature = "mlir-build"),
        "only a binary with the MLIR back end may advise the MLIR flag"
    );
}
