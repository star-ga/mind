// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Each image of the native compiler marks its stack as not executable.
//!
//! An image has one PT_GNU_STACK header with the flags read and write, and the
//! code is its only executable segment: with and without string literals, in the
//! default and in the bounded profile, and with imported C functions. The cases
//! run a stage1 that the committed seed mints from this checkout
//! (`native_lane_extern_support::fresh_compiler`).

// The native backend exists in the std-surface build only.
#![cfg(feature = "std-surface")]
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod native_lane_extern_support;

use native_lane_extern_support::{CLOSE_EXTERN, Case, run};
use std::path::PathBuf;

const PT_LOAD: usize = 1;
const PT_INTERP: usize = 3;
const PT_GNU_STACK: usize = 0x6474_e551;
const PF_X: usize = 1;

fn word(elf: &[u8], at: usize, n: usize) -> usize {
    let mut b = [0u8; 8];
    b[..n].copy_from_slice(&elf[at..at + n]);
    u64::from_le_bytes(b) as usize
}

/// `(place, p_type, p_flags)` of every program header of a little-endian ELF64.
fn headers(elf: &[u8]) -> Vec<(usize, usize, usize)> {
    let (phoff, phentsize, phnum) = (word(elf, 32, 8), word(elf, 54, 2), word(elf, 56, 2));
    assert_eq!(phentsize, 56, "ELF64 program header size");
    (0..phnum)
        .map(|k| phoff + k * phentsize)
        .map(|at| (at, word(elf, at, 4), word(elf, at + 4, 4)))
        .collect()
}

/// `Err` when the stack may be executed, or a segment that is not the code.
fn stack_marked(elf: &[u8]) -> Result<(), String> {
    let all = headers(elf);
    let of = |pick: &dyn Fn(usize, usize) -> bool| -> Vec<(usize, usize)> {
        let kept = all.iter().filter(|h| pick(h.1, h.2));
        kept.map(|h| (h.1, h.2)).collect()
    };
    let stacks = of(&|kind, _| kind == PT_GNU_STACK);
    if stacks != [(PT_GNU_STACK, 6)] {
        return Err(format!("the marks of the stack are {stacks:x?}"));
    }
    let executable = of(&|_, flags| flags & PF_X != 0);
    if executable != [(PT_LOAD, 5)] {
        return Err(format!("the executable headers are {executable:x?}"));
    }
    // The code of an image stands behind its last header, or the header was
    // written over it.
    let end = all.last().map_or(0, |h| h.0 + 56);
    let entry = word(elf, 24, 8) - 0x40_0000;
    if entry < end {
        return Err(format!("the entry {entry:#x} is inside of the headers"));
    }
    Ok(())
}

const PLAIN: &str = "fn main() -> i64 {\n    return 7;\n}\n";
const WITH_LITERAL: &str = "import std.string;\n\nfn main() -> i64 {\n    let s: String = \"abc\";\n    return string_len(s) + 4;\n}\n";

/// The same with the level full: its literals stand in front of the code.
const FULL_LITERAL: &str = "// mind: native_opt = full\nimport std.string;\n\nfn main() -> i64 {\n    let s: String = \"abc\";\n    return string_len(s) + 4;\n}\n";

/// `(name, program, profile, loads, exit)`. The loads are the code, the arena
/// and the stack, one more for literals, and two more for imports.
const IMAGES: &[(&str, &str, &str, usize, i32)] = &[
    ("plain", PLAIN, "default", 3, 7),
    ("literal", WITH_LITERAL, "default", 4, 7),
    ("plain, bounded", PLAIN, "bounded", 3, 7),
    ("literal, bounded", WITH_LITERAL, "bounded", 4, 7),
    ("literal, full", FULL_LITERAL, "default", 4, 7),
    ("literal, full, bounded", FULL_LITERAL, "bounded", 4, 7),
    ("imports", CLOSE_EXTERN, "default", 5, 9),
];

fn image(case: &Case, name: &str, source: &str, profile: &str) -> PathBuf {
    let at = case.dir.path().join(name.replace([' ', ','], "_"));
    let (build, binary) = case.build_in(&at, source, profile);
    let text = String::from_utf8_lossy(&build.stderr).into_owned();
    assert_eq!(build.status.code(), Some(0), "{name}: {text}");
    binary
}

/// The bytes behind the note: the older image fills up to a page there and puts
/// the literals behind it, the image of the level full ends with the note.
fn behind_the_note(elf: &[u8]) -> usize {
    let note = headers(elf).iter().find(|h| h.1 == 4).unwrap().0;
    elf.len() - word(elf, note + 8, 8) - word(elf, note + 32, 8)
}

#[test]
fn every_image_marks_its_stack_and_runs() {
    let case = Case::new(true);
    for &(name, source, profile, loads, exit) in IMAGES {
        let binary = image(&case, name, source, profile);
        let elf = std::fs::read(&binary).unwrap();
        // Control: the image has the layout that the row is about.
        let count = headers(&elf).iter().filter(|h| h.1 == PT_LOAD).count();
        assert_eq!(count, loads, "{name}: PT_LOAD count");
        let dynamic = headers(&elf).iter().any(|h| h.1 == PT_INTERP);
        assert_eq!(dynamic, name == "imports", "{name}: the loader");
        assert_eq!(stack_marked(&elf), Ok(()), "{name}");
        if name.starts_with("literal") {
            let packed = name.contains("full");
            assert_eq!(behind_the_note(&elf) == 0, packed, "{name}: the filling");
        }
        assert_eq!(run(&binary).0, exit, "{name}: the image runs");
    }
}

/// Planted faults: the check is red for a mark that permits execution, for an
/// image without a mark, for one with two, and for an executable stack segment.
#[test]
fn a_planted_fault_of_the_mark_is_found() {
    let case = Case::new(true);
    let good = std::fs::read(image(&case, "good", PLAIN, "default")).unwrap();
    assert_eq!(stack_marked(&good), Ok(()));
    let all = headers(&good);
    let mark = all.iter().find(|h| h.1 == PT_GNU_STACK).unwrap().0;
    let arena = all.iter().find(|h| h.1 == PT_LOAD && h.2 == 6).unwrap().0;
    let faults: [(&str, usize, usize); 4] = [
        ("the mark permits execution", mark + 4, 7),
        ("no mark", mark, 0),
        ("two marks", arena, PT_GNU_STACK),
        ("an executable data segment", arena + 4, 7),
    ];
    for (name, at, value) in faults {
        let mut bad = good.clone();
        bad[at..at + 4].copy_from_slice(&(value as u32).to_le_bytes());
        assert!(stack_marked(&bad).is_err(), "{name}: not found");
    }
}
