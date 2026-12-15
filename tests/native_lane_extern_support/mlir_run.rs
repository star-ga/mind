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

//! Native-vs-MLIR run helpers shared by `native_lane_extern_parity` and `native_lane_literals` (both
//! include this file with `#[path]`). Moved verbatim out of `native_lane_extern_parity.rs`.

use crate::native_lane_extern_support::{Case, MINDC, repo, run};
use std::process::Command;

pub fn mlir_run(label: &str, source: &str) -> (i32, Vec<u8>) {
    let dir = tempfile::tempdir().unwrap();
    let source_path = dir.path().join("main.mind");
    let artifact = dir.path().join("program");
    std::fs::write(&source_path, source).unwrap();
    let built = Command::new(MINDC)
        .args(["build", "--backend", "mlir"])
        .arg(&source_path)
        .arg("--emit=binary")
        .arg(format!("--out={}", artifact.display()))
        .env("MINDC_STD_DIR", repo().join("std"))
        .env_remove("MINDC_NATIVE_ELF")
        .env_remove("MINDC_SO")
        .current_dir(repo())
        .output()
        .unwrap();
    assert_eq!(
        built.status.code(),
        Some(0),
        "{label}: the MLIR build failed:\n{}",
        String::from_utf8_lossy(&built.stderr)
    );
    run(&artifact)
}

/// Native and MLIR agree, and both equal the pinned exit code.
pub fn parity(label: &str, source: &str, exit: i32) {
    let case = Case::new(true);
    let native = run(&case.builds(source));
    let mlir = mlir_run(label, source);
    assert_eq!(native.0, exit, "{label}: native exit");
    assert_eq!(mlir.0, exit, "{label}: MLIR exit");
    assert_eq!(native, mlir, "{label}: native != MLIR");
}
