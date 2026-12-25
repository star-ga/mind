// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The records that the regions of a function give to the runtime to free.

use crate::common::{require_mindc, scratch_dir};
use std::process::Command;

/// The number of `__mind_region_track` calls in `form` of `source`; `form` has a region.
pub fn tracks(name: &str, source: &str) -> usize {
    let file = scratch_dir("region_records").join(format!("{name}.mind"));
    std::fs::write(&file, source).expect("write the program");
    let out = Command::new(require_mindc())
        .arg(&file)
        .arg("--emit-mlir")
        .output()
        .expect("spawn mindc");
    let text = String::from_utf8_lossy(&out.stdout);
    let form = text.split("func.func @form(").nth(1).expect("the function");
    let own = form.split("func.func ").next().unwrap_or(form);
    assert!(
        own.contains("@__mind_region_exit("),
        "{name}: a region\n{own}"
    );
    own.matches("@__mind_region_track(").count()
}
