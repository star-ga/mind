// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value from before an `if` that a branch yields keeps its own width on MLIR.
//!
//! `if k < hi { return k }` yields the `i32` parameter `k` as the then-branch
//! result. The join registered that result with the merge kind of the other
//! branch (`i64`), so every later read of `k` was typed `i64` against an `i32`
//! SSA value and `mlir-opt` refused the module ("use of value '%0' expects
//! different type than prior uses: 'i64' vs 'i32'"). Each `i32` program has an
//! `i64` twin that builds at the base, so a refusal for another reason fails.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
mod slice_borrow_support;

use common::gate;
use slice_borrow_support::{combined, manifest, mindc, write};
use std::process::Command;
use tempfile::TempDir;

const TARGET: &str = "mlir_branch_result_kind_run";

/// A parameter returned by one branch, then compared again with a literal.
const CLIP: &str = "fn clip(k: {T}, hi: {T}) -> {T} {\n    if k < hi {\n        return k\n    }\n    \
    if k < 0 {\n        return 0\n    }\n    return hi\n}\n\nfn main() -> i64 {\n    \
    print(clip(-2, 4) as i64)\n    print(clip(9, 4) as i64)\n    print(clip(-1, -5) as i64)\n    \
    return 0\n}\n";
const CLIP_WANT: &str = "-2\n4\n0\n";

/// The same read inside the arms of a `match` on an enum: an edge index under
/// three boundary rules.
const EDGE: &str = "enum Edge {\n    Mirror,\n    Wrap,\n    Off,\n}\n\n\
    fn edge(k: {T}, n: {T}, e: Edge) -> {T} {\n    if k >= 0 && k < n {\n        return k\n    }\n    \
    match e {\n        Edge.Mirror => {\n            if k < 0 { return -k - 1 }\n            \
    return 2 * n - k - 1\n        },\n        Edge.Wrap => {\n            let m: {T} = k % n\n            \
    if m < 0 { return m + n }\n            return m\n        },\n        Edge.Off => {\n            \
    return -1\n        },\n    }\n}\n\nfn main() -> i64 {\n    \
    print(edge(-1, 4, Edge.Mirror) as i64)\n    print(edge(4, 4, Edge.Mirror) as i64)\n    \
    print(edge(-1, 4, Edge.Wrap) as i64)\n    print(edge(5, 4, Edge.Off) as i64)\n    \
    print(edge(2, 4, Edge.Off) as i64)\n    return 0\n}\n";
const EDGE_WANT: &str = "0\n3\n3\n-1\n2\n";

/// Builds `template` with `{T}` as `ty` on MLIR and returns what it prints,
/// or the build and run report.
fn built_output(template: &str, ty: &str) -> Result<String, String> {
    let td = TempDir::new().expect("tempdir");
    write(td.path(), "Mind.toml", &manifest("branchkind", ""));
    write(td.path(), "src/main.mind", &template.replace("{T}", ty));
    let built = mindc(td.path(), &["build", "--no-cache", "--out", "t"]);
    if !built.status.success() {
        return Err(format!("build failed:\n{}", combined(&built)));
    }
    let ran = Command::new(td.path().join("t")).output().expect("run");
    let text = String::from_utf8_lossy(&ran.stdout).into_owned();
    if ran.status.success() {
        Ok(text)
    } else {
        Err(format!("run failed ({}):\n{}", ran.status, combined(&ran)))
    }
}

#[test]
fn a_branch_result_from_before_the_if_keeps_its_width() {
    if !mlir_tools_present() {
        return;
    }
    let mut report = Vec::new();
    for (name, template, want) in [("clip", CLIP, CLIP_WANT), ("edge", EDGE, EDGE_WANT)] {
        for ty in ["i64", "i32"] {
            match built_output(template, ty) {
                Ok(got) if got == want => {}
                Ok(got) => report.push(format!("{name}<{ty}>: printed {got:?}, want {want:?}")),
                Err(why) => report.push(format!("{name}<{ty}>: {why}")),
            }
        }
    }
    assert!(report.is_empty(), "{}", report.join("\n"));
}

fn mlir_tools_present() -> bool {
    let on_path = |tool: &str| {
        std::env::var_os("PATH")
            .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(tool).is_file()))
    };
    let ok = ["mlir-opt", "mlir-translate", "clang"]
        .iter()
        .all(|t| on_path(t));
    if !ok {
        gate::skipped(TARGET, "MLIR tools are not installed");
    }
    ok
}
