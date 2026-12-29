// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Part of the MIND project (Machine Intelligence Native Design).

//! STRLIT-RODATA: String literals on BOTH back ends (native lane and MLIR). A submodule of
//! `native_lane_extern_parity` (a test file above 400 lines does not grow); the cfg gate is the
//! parent file's.

use crate::mlir_run::{mlir_run, parity};
use crate::native_lane_extern_support::{Case, run};
use std::process::Command;

// ---------------------------------------------------------------------------
// STRLIT-RODATA — String literals on BOTH back ends (design s.4 parity, C5, C6, C7).
// A program reads the capacity by `string_cap`, and both back ends give one value.
// Native cannot express a read of the field `s.cap` (lane.string.cap) or an
// arithmetic header store (lane.type.mismatch); those two limits are pinned as
// refusals below, and the MLIR-only header store is in
// tests/build_run_runnable_blocker_gate.rs.
// ---------------------------------------------------------------------------

/// Native-admissible literal program: escapes in a `print`, `string_len`, byte reads.
/// Exit: 4 * 40 + 'b' (98) + TAB (9) + len("") (0) = 267 % 256 = 11.
const LIT_PARITY_SRC: &str = "import std.string;\n\nfn main() -> i64 {\n    let s: String = \"ab\\tc\";\n    let e: String = \"\";\n    print(\"lit:ab\\tc\\\"q\\\\\\n\");\n    let a: i64 = string_len(s) * 40;\n    let b: i64 = __mind_load_i8(string_addr(s) + 1) + __mind_load_i8(string_addr(s) + 2) + string_len(e);\n    return (a + b) % 256;\n}\n";

#[test]
fn lit_native_mlir_parity() {
    let case = Case::new(true);
    let native = run(&case.builds(LIT_PARITY_SRC));
    let mlir = mlir_run("lit_parity", LIT_PARITY_SRC);
    assert_eq!(native.1, b"lit:ab\tc\"q\\\n", "native stdout bytes");
    assert_eq!(native.0, 11, "native exit");
    assert_eq!(native, mlir, "native != MLIR (exit, stdout)");
}

/// C5: the empty literal at run time on both back ends: len 0, a 0-byte read
/// (the loop body never runs), exit 7.
#[test]
fn lit_empty_runtime_native_mlir_parity() {
    let src = "import std.string;\n\nfn main() -> i64 {\n    let e: String = \"\";\n    let mut i: i64 = 0;\n    let mut sum: i64 = 0;\n    while i < string_len(e) {\n        sum = sum + __mind_load_i8(string_addr(e) + i);\n        i = i + 1;\n    }\n    return 7 + string_len(e) + sum;\n}\n";
    parity("empty_literal", src, 7);
}

/// C6, native: a store through the literal's bytes dies by SIGSEGV after the
/// marker is written, and the segment that holds the bytes has no `W`.
/// Control: the same store through an OWNED allocation (`__mind_alloc`; the native
/// lane admits no owned String) exits 0.
#[test]
fn lit_write_faults_native() {
    use std::os::unix::process::ExitStatusExt;
    let program = |init: &str| {
        format!(
            "import std.string;\n\nfn main() -> i64 {{\n    let s: String = {init};\n    print(\"marker\");\n    __mind_store_i8(string_addr(s), 65);\n    return 0;\n}}\n"
        )
    };
    let case = Case::new(true);
    let binary = case.builds(&program("\"rodataQ7zlit\""));
    let ran = Command::new(&binary).output().unwrap();
    assert_eq!(ran.stdout, b"marker", "the store must be reached: {ran:?}");
    assert_eq!(
        ran.status.signal(),
        Some(11),
        "a store through a literal must die by SIGSEGV: {ran:?}"
    );
    let (flags, line) = crate::common::load_flags_of(&binary, b"rodataQ7zlit");
    assert!(
        !flags.contains('W'),
        "the segment holding the literal bytes must not be writable: {line}"
    );
    let owned = case.builds(
        "fn main() -> i64 {\n    let p: i64 = __mind_alloc(8);\n    print(\"marker\");\n    __mind_store_i8(p, 65);\n    return __mind_load_i8(p) - 65;\n}\n",
    );
    let ctl = Command::new(&owned).output().unwrap();
    assert_eq!(ctl.stdout, b"marker");
    assert_eq!(ctl.status.code(), Some(0), "owned store is legal: {ctl:?}");
}

/// The capacity of a literal is 0, and a push gives the text one of its own: 0 + 16 + 5.
#[test]
fn lit_capacity_native_mlir_parity() {
    let src = "import std.string;\n\nfn main() -> i64 {\n    let mut s: String = \"x\";\n    let before: i64 = string_cap(s);\n    s = string_push_byte(s, 66);\n    return before * 100 + string_cap(s) + 5;\n}\n";
    parity("literal_capacity", src, 21);
}

/// The native limits named above, pinned as refusals (a lane that starts to
/// admit them must add the matching native test, not drop this one silently).
#[test]
fn lit_native_limits_are_named_refusals() {
    let case = Case::new(true);
    case.refuses_named(
        "import std.string;\n\nfn main() -> i64 {\n    let s: String = \"x\";\n    return s.cap;\n}\n",
        "the field cap of a literal",
        "(lane.string.cap)",
    );
    case.refuses_named(
        "import std.string;\n\nfn main() -> i64 {\n    let s: String = \"x\";\n    __mind_store_i64(s + 16, 7);\n    return 0;\n}\n",
        "header store of a literal",
        "(lane.type.mismatch)",
    );
    // C7, second back end: `region` is outside the native lane, so a literal in a
    // region cannot reach the native region collector at all.
    case.refuses_named(
        "import std.string;\n\nfn main() -> i64 {\n    return region {\n        let s: String = \"lit\";\n        string_len(s)\n    };\n}\n",
        "literal inside region",
        "(lane.source.region)",
    );
}
