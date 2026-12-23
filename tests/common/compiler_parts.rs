// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The part files of the self-host compiler, for every test that reads all of
//! them. A test includes this file with `#[path]`.

use std::path::Path;

/// The compiler part file names in their one fixed order, read from the single
/// list (`COMPILER_COMPONENTS` in `_selfhost_sources.py`), never copied here.
pub fn compiler_components() -> Vec<String> {
    let py = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/mindc_mind/_selfhost_sources.py"),
    );
    let py = py.unwrap();
    let list = py
        .split("COMPILER_COMPONENTS")
        .nth(1)
        .and_then(|s| s.split("))").next());
    let names = list
        .expect("COMPILER_COMPONENTS")
        .split('"')
        .skip(1)
        .step_by(2);
    let parts: Vec<String> = names
        .filter(|s| s.ends_with(".mind"))
        .map(String::from)
        .collect();
    assert!(!parts.is_empty(), "COMPILER_COMPONENTS lists no part");
    parts
}
