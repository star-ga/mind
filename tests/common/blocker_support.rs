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

//! One-file project build helpers shared by `build_run_runnable_blocker_gate` and
//! `build_run_literals` (both include this file with `#[path]`). Moved verbatim out of
//! `build_run_runnable_blocker_gate.rs`.

use super::common::mindc_bin;
use std::fs;
use std::process::{Command, Output};

pub fn manifest(entry: &str) -> String {
    format!(
        "[package]\nname = \"blockerproj\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"{entry}\"\noutput = \"blockerproj\"\n"
    )
}

pub fn output_text(output: &Output) -> String {
    format!(
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// Build `source` as a one-file project with `mindc build`; the output and
/// the artifact path.
pub fn build_project(source: &str, name: &str) -> (Output, tempfile::TempDir, std::path::PathBuf) {
    let td = tempfile::tempdir().expect("tempdir");
    let src_dir = td.path().join("src");
    fs::create_dir_all(&src_dir).expect("mkdir src");
    fs::write(src_dir.join("main.mind"), source).expect("write src");
    fs::write(td.path().join("Mind.toml"), manifest("src/main.mind")).expect("write manifest");
    let artifact = td.path().join(name);
    let build = Command::new(mindc_bin())
        .args(["build", "--backend", "mlir", "--no-cache", "--out"])
        .arg(&artifact)
        .current_dir(td.path())
        .output()
        .expect("run mindc build");
    (build, td, artifact)
}
