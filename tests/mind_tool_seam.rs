// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The seam by which `mindc` runs a tool that is written in MIND (docs/mind-tools.md):
//! each stored image is the build of its source, the first tool gives the findings of its
//! Rust rule, a mutant does not, and a bad image or a bad tool is an error, never a pass.
//! `mindc fmt` is the formatter written in MIND.
#![cfg(all(feature = "std-surface", target_os = "linux", target_arch = "x86_64"))]

#[path = "mind_tool_seam/answer.rs"]
mod answer;
#[path = "mind_tool_seam/command.rs"]
mod command;
#[path = "mind_tool_seam/fmt.rs"]
mod fmt;
#[path = "mind_tool_seam/fmt_faults.rs"]
mod fmt_faults;
#[path = "mind_tool_seam/folder.rs"]
mod folder;
#[path = "mind_tool_seam/image.rs"]
mod image;
#[path = "mind_tool_seam/limits.rs"]
mod limits;
#[path = "mind_tool_seam/rule.rs"]
mod rule;
#[path = "mind_tool_seam/support.rs"]
mod support;
#[path = "mind_tool_seam/tables.rs"]
mod tables;
