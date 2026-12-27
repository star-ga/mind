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

use std::process::Command;

/// Shared fail-closed capability gate (`common::gate`): a skip must panic
/// under `MIND_BENCH_REQUIRE=1` and otherwise report `ran=0`.
mod common;

#[test]
fn mind_eval_basic_expr() {
    let binary = crate::common::mind_bin();
    if !binary.exists() {
        // Skip if binary not built yet (cargo test without prior build)
        crate::common::gate::skipped(
            "cli_eval",
            &format!("Skipping: mind binary not found at {:?}", binary),
        );
        return;
    }

    let output = Command::new(&binary)
        .args(["eval", "2 + 3 * 4"])
        .output()
        .expect("failed to execute mind binary");

    assert!(
        output.status.success(),
        "mind eval failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let trimmed = stdout.trim();
    assert!(trimmed.contains("--- Lowered IR ---"), "{trimmed}");
    assert!(trimmed.contains("--- Result ---"), "{trimmed}");
    assert!(trimmed.ends_with("14"), "{trimmed}");
}

/// Each kind of failed evaluation ends with a status that is not 0.
#[test]
fn mind_eval_reports_an_error_in_its_status() {
    let binary = crate::common::mind_bin();
    if !binary.exists() {
        crate::common::gate::skipped("cli_eval", "the mind binary is not built");
        return;
    }
    for (source, want) in [
        ("let x: i64 = 1\nx + y", 1),
        (
            "let x: Tensor[f32,(2,3)] = 0\nlet y: Tensor[f32,(4,5)] = 0\nx + y",
            1,
        ),
        ("7 / 0", 79),
        ("let = ", 2),
        ("7 / 2", 0),
    ] {
        let output = Command::new(&binary)
            .args(["eval", source])
            .output()
            .expect("failed to execute mind binary");
        assert_eq!(output.status.code(), Some(want), "{source}: {output:?}");
    }
    let file = crate::common::scratch_dir("cli_eval").join("a_file.txt");
    std::fs::write(&file, "a file, not a folder").unwrap();
    let output = Command::new(&binary)
        .args(["eval", "1 + 2", "--emit-mlir-file"])
        .arg(file.join("out.mlir"))
        .output()
        .expect("failed to execute mind binary");
    assert_eq!(output.status.code(), Some(1), "{output:?}");
}
