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

//! STRLIT-RODATA (C5, C6, C7): String literals are read-only on the MLIR back end. A submodule of
//! `build_run_runnable_blocker_gate` (a test file above 400 lines does not grow); the feature gate
//! is the parent file's.

use crate::blocker_support::{build_project, output_text};
use crate::common::{load_flags_of, mindc_bin};
use std::process::Command;

// ---------------------------------------------------------------------------
// STRLIT-RODATA (C6) — a store through a String literal's bytes faults: the
// bytes live in a read-only segment. Control: the same store through an OWNED
// String (cap > 0) is legal and the program exits 0. The program prints a marker
// before the store, so the test knows the store was reached.
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn store_program(init: &str) -> String {
    format!(
        "import std.string;\n\nfn main() -> i64 {{\n    let s: String = {init};\n    print(\"marker\");\n    __mind_store_i8(string_addr(s), 65);\n    return 0;\n}}\n"
    )
}

#[cfg(unix)]
#[test]
fn lit_write_faults_mlir() {
    use std::os::unix::process::ExitStatusExt;
    let (build, _td, artifact) = build_project(&store_program("\"rodataQ7zlit\""), "lit_store");
    assert!(build.status.success(), "{}", output_text(&build));
    let run = Command::new(&artifact).output().expect("run");
    assert_eq!(
        run.stdout,
        b"marker",
        "the store must be reached: {}",
        output_text(&run)
    );
    assert_eq!(
        run.status.signal(),
        Some(11),
        "a store through a literal must die by SIGSEGV: {}",
        output_text(&run)
    );
    let (flags, line) = load_flags_of(&artifact, b"rodataQ7zlit");
    assert!(
        !flags.contains('W'),
        "the segment holding the literal bytes must not be writable: {line}"
    );
    // Control: the same store through an owned String is legal.
    let (ctl_build, _td2, ctl) = build_project(
        &store_program("string_push_byte(string_new(), 97)"),
        "owned_store",
    );
    assert!(ctl_build.status.success(), "{}", output_text(&ctl_build));
    let ctl_run = Command::new(&ctl).output().expect("run control");
    assert_eq!(ctl_run.status.code(), Some(0), "{}", output_text(&ctl_run));
    assert_eq!(ctl_run.stdout, b"marker");
}

// ---------------------------------------------------------------------------
// STRLIT-RODATA (C6, header) — a store that can reach the header of a literal
// goes into a new record of that evaluation (memory.md: each evaluation of a
// literal makes a new record), so the program exits with the stored word and an
// equal literal keeps its own. The bytes stay read-only (`lit_write_faults_mlir`).
// The control picks an OWNED String: the same store, the same exit.
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn header_poke_program(pick_literal: bool) -> String {
    let (a, b, ret) = if pick_literal {
        ("o", "s", "s")
    } else {
        ("s", "o", "o")
    };
    format!(
        "import std.string;\n\nfn pick(a: i64, b: i64, c: i64) -> i64 {{\n    if c > 5 {{\n        return a;\n    }}\n    return b;\n}}\n\nfn poke(h: i64) -> i64 {{\n    __mind_store_i64(h + 16, 7);\n    return 0;\n}}\n\nfn main() -> i64 {{\n    let s: String = \"hdr\";\n    let o: String = string_push_byte(string_new(), 97);\n    print(\"marker\");\n    poke(pick({a}, {b}, __mind_argc()));\n    let t: String = \"hdr\";\n    return string_cap({ret}) + string_cap(t);\n}}\n"
    )
}

#[cfg(unix)]
#[test]
fn lit_header_write_goes_into_a_record_of_its_own_mlir() {
    let (build, _td, artifact) = build_project(&header_poke_program(true), "hdr_store");
    assert!(build.status.success(), "{}", output_text(&build));
    let run = Command::new(&artifact).output().expect("run");
    assert_eq!(
        run.stdout,
        b"marker",
        "the store must be reached: {}",
        output_text(&run)
    );
    assert_eq!(run.status.code(), Some(7), "{}", output_text(&run));
    // Control: the same store through an owned String's header is legal.
    let (cb, _td2, ctl) = build_project(&header_poke_program(false), "hdr_store_owned");
    assert!(cb.status.success(), "{}", output_text(&cb));
    let cr = Command::new(&ctl).output().expect("run control");
    assert_eq!(cr.stdout, b"marker");
    assert_eq!(cr.status.code(), Some(7), "{}", output_text(&cr));
}

// ---------------------------------------------------------------------------
// STRLIT-RODATA (C5) — an empty literal at run time: len 0, cap 0, a 0-byte read,
// and a push onto it gives the record a buffer of its own. A non-empty literal is the control
// (len 2, cap 0, first byte 'a').
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[test]
fn lit_empty_runtime_mlir() {
    let src = "import std.string;\n\nfn main() -> i64 {\n    let e: String = \"\";\n    let a: String = \"ab\";\n    let mut i: i64 = 0;\n    let mut sum: i64 = 0;\n    while i < string_len(e) {\n        sum = sum + __mind_load_i8(string_addr(e) + i);\n        i = i + 1;\n    }\n    let g: String = string_push_byte(e, 97);\n    return 7 + string_len(e) + string_cap(e) + sum + string_len(g) * 10 + string_len(a) + string_cap(a) + __mind_load_i8(string_addr(a)) - 97;\n}\n";
    let (build, _td, artifact) = build_project(src, "empty_lit");
    assert!(build.status.success(), "{}", output_text(&build));
    let run = Command::new(&artifact).output().expect("run");
    // The push changes the record of `e`, and `g` is that record:
    // 7 + 1 (len) + 16 (cap of the new buffer) + 0 (no byte read) + 10 + 2 + 0 + 0
    assert_eq!(run.status.code(), Some(36), "{}", output_text(&run));
}

// ---------------------------------------------------------------------------
// STRLIT-RODATA (C7) — a literal inside `region { }`: the MLIR text takes the
// literal's address and makes NO region-track or free call for it; the program
// runs to its expected exit with no fault. Positive control: a real allocation
// in the same region IS tracked (`__mind_region_track` call), so a collector that
// tracks nothing cannot pass.
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn region_literal_program(with_alloc: bool) -> String {
    let alloc = if with_alloc {
        "        let p: i64 = __mind_alloc(16);\n"
    } else {
        ""
    };
    format!(
        "import std.string;\n\nfn work() -> i64 {{\n    return region {{\n        let s: String = \"lit\";\n        let t: String = \"\";\n{alloc}        string_len(s) + string_len(t) + __mind_load_i8(string_addr(s))\n    }};\n}}\n\nfn main() -> i64 {{\n    return work() % 256;\n}}\n"
    )
}

#[cfg(unix)]
fn emit_mlir_of(td: &tempfile::TempDir) -> String {
    let out = Command::new(mindc_bin())
        .arg(td.path().join("src").join("main.mind"))
        .arg("--emit-mlir")
        .current_dir(td.path())
        .output()
        .expect("run mindc --emit-mlir");
    assert!(out.status.success(), "{}", output_text(&out));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[cfg(unix)]
fn work_body(mlir: &str) -> &str {
    let at = mlir.find("func.func @work(").expect("@work is emitted");
    let rest = &mlir[at..];
    &rest[..rest.find("func.func @main(").expect("@main follows @work")]
}

#[cfg(unix)]
#[test]
fn lit_in_region_runs_clean_mlir() {
    let (build, td, artifact) = build_project(&region_literal_program(false), "region_lit");
    assert!(build.status.success(), "{}", output_text(&build));
    let body = work_body(&emit_mlir_of(&td)).to_string();
    assert!(
        body.contains("@__mind_region_enter"),
        "control: a region\n{body}"
    );
    assert!(
        body.contains("llvm.mlir.addressof @__mind_strlit_"),
        "control: literal globals are used\n{body}"
    );
    assert!(
        !body.contains("func.call @__mind_region_track")
            && !body.contains("func.call @__mind_free"),
        "a literal must not be tracked or freed\n{body}"
    );
    let run = Command::new(&artifact).output().expect("run");
    // 3 (len) + 0 (len of "") + 108 ('l')
    assert_eq!(run.status.code(), Some(111), "{}", output_text(&run));
    // Positive control: a real allocation in the same region is tracked.
    let (b2, td2, _a2) = build_project(&region_literal_program(true), "region_alloc");
    assert!(b2.status.success(), "{}", output_text(&b2));
    assert!(
        work_body(&emit_mlir_of(&td2)).contains("func.call @__mind_region_track"),
        "control: a real allocation inside the region is tracked"
    );
}

// ---------------------------------------------------------------------------
// STRLIT-RODATA (T-STRLIT-ARG-LOOP) — a loop of 1_000_000 turns with 4 literal sites per turn
// (two arguments of a user fn, the right operand of `==` beside a String variable, an argument of
// `string_eq`) makes NO allocator call. Count leg: the MLIR text holds no `func.call @` whose
// callee name holds `alloc`, and it takes the address of the literal globals. Run leg: the
// artifact exits 0 with the right sum under a 160 MiB address-space cap (`prlimit`; a spawn error
// fails the test). Control: the same loop with one `__mind_alloc(256)` per turn (no free) is
// counted by the same counter and dies under the same cap, so each run sees both detectors fire.
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
const LOOP_CAP_ARG: &str = "--as=167772160";

#[cfg(target_os = "linux")]
fn arg_loop_program(alloc_each_turn: bool) -> String {
    let alloc = if alloc_each_turn {
        "        let p: i64 = __mind_alloc(256);\n        if p == 0 {\n            return 9;\n        }\n"
    } else {
        ""
    };
    format!(
        "import std.string;\n\nfn mix(a: String, b: String) -> i64 {{\n    return string_len(a) * 3 + string_len(b);\n}}\n\nfn main() -> i64 {{\n    let v: String = string_push_byte(string_new(), 97);\n    let mut i: i64 = 0;\n    let mut sum: i64 = 0;\n    while i < 1000000 {{\n{alloc}        sum = sum + mix(\"alpha\", \"bravo!\");\n        if v == \"a\" {{\n            sum = sum + 100;\n        }}\n        if string_eq(v, \"echo-9\") == 0 {{\n            sum = sum + 5;\n        }}\n        i = i + 1;\n    }}\n    if sum == 126000000 {{\n        return 0;\n    }}\n    return 3;\n}}\n"
    )
}

/// The `func.call @<callee>` lines whose callee name holds `alloc`, and those
/// that make a record for a literal (`__mind_string_record`).
#[cfg(target_os = "linux")]
fn allocator_call_lines(mlir: &str) -> Vec<&str> {
    mlir.lines()
        .filter(|l| {
            l.split("func.call @").nth(1).is_some_and(|rest| {
                rest.split('(')
                    .next()
                    .is_some_and(|c| c.contains("alloc") || c == "__mind_string_record")
            })
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn run_under_cap(artifact: &std::path::Path) -> std::process::Output {
    Command::new("prlimit")
        .arg(LOOP_CAP_ARG)
        .arg(artifact)
        .output()
        .expect("spawn prlimit (the run leg has no skip: install util-linux)")
}

#[cfg(target_os = "linux")]
#[test]
fn lit_arg_and_compare_loop_makes_no_allocator_call() {
    let (build, td, artifact) = build_project(&arg_loop_program(false), "arg_loop");
    assert!(build.status.success(), "{}", output_text(&build));
    let mlir = emit_mlir_of(&td);
    let calls = allocator_call_lines(&mlir);
    assert!(
        calls.is_empty(),
        "literal sites in a loop must make no allocator call: {calls:?}"
    );
    let globals = mlir
        .lines()
        .filter(|l| l.contains("llvm.mlir.addressof @__mind_strlit_"))
        .count();
    assert!(
        globals >= 1,
        "the literals must be read-only globals\n{mlir}"
    );
    let run = run_under_cap(&artifact);
    assert_eq!(run.status.code(), Some(0), "{}", output_text(&run));

    // Control: one real allocation per turn is counted, and the same cap stops it.
    let (cb, ctd, ctl) = build_project(&arg_loop_program(true), "arg_loop_alloc");
    assert!(cb.status.success(), "{}", output_text(&cb));
    let ctl_mlir = emit_mlir_of(&ctd);
    assert!(
        !allocator_call_lines(&ctl_mlir).is_empty(),
        "control: the counter must see the allocation"
    );
    let cr = run_under_cap(&ctl);
    assert_ne!(
        cr.status.code(),
        Some(0),
        "control: 1_000_000 x 256 bytes must not fit the cap: {}",
        output_text(&cr)
    );
}
