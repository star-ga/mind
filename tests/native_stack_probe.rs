// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Stack probe of the native lane, in the default and in the bounded profile.
//!
//! An image has an unmapped guard between the arena end and the stack bottom:
//! 4 KiB in a default image, 1 MiB in a bounded one. A function whose frame is a
//! page or more must touch each page of its frame when it is entered, so a deep
//! recursion faults in the guard and never writes into the arena. The cases run a
//! stage1 that the committed seed mints from this checkout
//! (`native_lane_extern_support::fresh_compiler`), and the planted fault is a
//! stage1 minted from the text without the check.

// The native backend exists in the std-surface build only.
#![cfg(feature = "std-surface")]
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod native_lane_extern_support;

use native_lane_extern_support::{Case, compiler_library, exit_code_or_signal, mint_library, run};
use std::path::PathBuf;
use std::sync::OnceLock;

/// The probe loop of the thunk: cmp r11,4096 ; ja L ; sub rsp,r11.
const PROBE_LOOP: &[u8] = b"\x49\x81\xfb\x00\x10\x00\x00\x77\xe5\x4c\x29\xdc";
const SENTINEL: i64 = 6_510_615_555_426_900_570;

/// The memory of an image, from the top: the stack, the gap, the arena. `block` is
/// an allocation of nearly the whole arena, so its end stands at the end of it.
/// `terms`: the `&&` in one statement of `rec`, nine values of the frame each.
/// A `rec` with fewer than about 2,000 of them keeps its values in the registers and has no frame.
struct Layout {
    profile: &'static str,
    stack: i64,
    gap: i64,
    block: i64,
    terms: usize,
}

const DEFAULT: Layout = Layout {
    profile: "default",
    stack: 4 << 30,
    gap: 4096,
    block: 1_073_741_000,
    terms: 32,
};
/// The arena has 805,306,368 bytes; its last page is the state of the allocator.
const BOUNDED: Layout = Layout {
    profile: "bounded",
    stack: 384 << 20,
    gap: 1 << 20,
    block: 805_240_832,
    terms: 32,
};

/// `rec` has a frame that grows with `pad`; `main` fills the top 8 MiB of the
/// arena with a sentinel, recurses `depth` times, and returns 42 when a
/// sentinel word changed (the stack wrote into the arena), 3 on a wrong count,
/// 6 when the block does not start at the start of the arena (16 MiB).
fn sentinel_program(lay: &Layout, pad: usize, depth: i64) -> String {
    let block = lay.block;
    let mut s = String::from(
        "fn rec(n: i64, sel: i64) -> i64 {\n    if sel == 1 {\n        let mut s: bool = true;\n",
    );
    let line = format!("        s = s{};\n", " && n > 1".repeat(lay.terms));
    s.push_str(&line.repeat(pad));
    s.push_str(&format!(
        "        if s {{\n            return 1;\n        }}\n        return 0;\n    }}\n    if n == 0 {{\n        return 0;\n    }}\n    let r: i64 = rec(n - 1, sel);\n    return r + 1;\n}}\n\
fn fill(p: i64, words: i64) -> i64 {{\n    let mut i: i64 = 0;\n    while i < words {{\n        __mind_store_i64(p + i * 8, {SENTINEL});\n        i = i + 1;\n    }}\n    return 0;\n}}\n\
fn check(p: i64, words: i64) -> i64 {{\n    let mut i: i64 = 0;\n    let mut bad: i64 = 0;\n    while i < words {{\n        if __mind_load_i64(p + i * 8) != {SENTINEL} {{\n            bad = bad + 1;\n        }}\n        i = i + 1;\n    }}\n    return bad;\n}}\n\
fn main() -> i64 {{\n    let big: i64 = __mind_alloc({block});\n    if big > 16842752 {{\n        return 6;\n    }}\n    let tail: i64 = big + {block} - 8388608 - 200;\n    let _f: i64 = fill(tail, 1048576);\n    if check(tail, 1048576) != 0 {{\n        return 5;\n    }}\n    let d: i64 = rec({depth}, 0);\n    if d != {depth} {{\n        return 3;\n    }}\n    if check(tail, 1048576) > 0 {{\n        return 42;\n    }}\n    return 0;\n}}\n"
    ));
    s
}

fn built(case: &Case, lay: &Layout, pad: usize, depth: i64) -> PathBuf {
    let source = sentinel_program(lay, pad, depth);
    let (build, binary) = case.build_in(case.dir.path(), &source, lay.profile);
    let text = String::from_utf8_lossy(&build.stderr);
    assert_eq!(build.status.code(), Some(0), "{}: {text}", lay.profile);
    binary
}

/// The largest frame in `elf`: the imm32 of each `mov rbp,rsp ; sub rsp,imm32` and of
/// each probe thunk's `mov r11d,imm32`. The bytes of `sub rsp` alone also stand in the
/// address of a slot more than 1 MiB below `rbp`.
fn largest_frame(elf: &[u8]) -> i64 {
    let imm = |at: usize| i64::from(i32::from_le_bytes(elf[at..at + 4].try_into().unwrap()));
    let mut best = 0;
    for i in 0..elf.len().saturating_sub(10) {
        if elf[i..i + 6] == [0x48, 0x89, 0xe5, 0x48, 0x81, 0xec] {
            best = best.max(imm(i + 6));
        }
        if elf[i..i + 2] == [0x41, 0xbb] && elf[i + 6..].starts_with(&[0x48, 0x81, 0xec]) {
            best = best.max(imm(i + 2));
        }
    }
    best
}

#[test]
fn a_page_sized_frame_is_probed_and_a_small_one_is_not() {
    let case = Case::new(true);
    let small = std::fs::read(built(&case, &DEFAULT, 2, 10)).unwrap();
    assert!(
        largest_frame(&small) < 4096,
        "control: the small program has a page-sized frame"
    );
    assert!(
        !small.windows(PROBE_LOOP.len()).any(|w| w == PROBE_LOOP),
        "a program with no page-sized frame carries a probe thunk"
    );
    let big = built(&case, &DEFAULT, 100, 10);
    let bytes = std::fs::read(&big).unwrap();
    assert!(
        largest_frame(&bytes) >= 4096,
        "control: no page-sized frame"
    );
    assert!(
        bytes.windows(PROBE_LOOP.len()).any(|w| w == PROBE_LOOP),
        "a page-sized frame has no stack probe"
    );
    // The thunk returns to the body: 10 nested probed frames give the right count.
    assert_eq!(run(&big).0, 0, "a probed recursion gave a wrong result");
}

/// The end of the program for a depth that ends about 4 MiB below the gap: 42
/// when the stack wrote into the arena, `Err` on a signal.
fn past_the_stack(case: &Case, lay: &Layout, pad: usize) -> Result<i32, i32> {
    let frame = frame_of(case, lay, pad);
    assert!(frame > lay.gap, "control: pad {pad}, frame {frame}");
    let depth = (lay.stack + lay.gap + 4 * 1024 * 1024) / (frame + 16);
    let result = exit_code_or_signal(&built(case, lay, pad, depth), &[]);
    let profile = lay.profile;
    eprintln!("{profile}: pad={pad} frame={frame} depth={depth} result={result:?}");
    result
}

fn frame_of(case: &Case, lay: &Layout, pad: usize) -> i64 {
    largest_frame(&std::fs::read(built(case, lay, pad, 10)).unwrap())
}

/// The line that gives a small frame no check, and the line that reads the opened frame again
/// (`nbag_opens`), each with a text that skips the large frames too.
const PROBE: [&str; 2] = ["    if frame < nbfr_page() {\n", "    if frame >= 0 {\n"];
const AGAIN: [&str; 2] = ["    if small < 4096 {\n", "    if small >= 0 {\n"];

/// The compiler from the text with the `faults` planted.
fn compiler_with(faults: &[[&str; 2]]) -> PathBuf {
    let mut library = compiler_library();
    for [line, fault] in faults {
        assert_eq!(library.matches(line).count(), 1, "the line {line}");
        library = library.replace(line, fault);
    }
    mint_library(&library)
}

/// The compiler from the text without the check of large frames, made one time.
fn case_without_the_check() -> Case {
    static MUTANT: OnceLock<PathBuf> = OnceLock::new();
    let compiler = MUTANT.get_or_init(|| compiler_with(&[PROBE, AGAIN]));
    Case::with_compiler(compiler.clone())
}

/// The compiler reads the opened frame again: where only the probe is missing it gives no image.
#[test]
fn a_large_frame_without_its_probe_is_refused() {
    let case = Case::with_compiler(compiler_with(&[PROBE]));
    let source = sentinel_program(&DEFAULT, 100, 10);
    let (build, _) = case.build_in(case.dir.path(), &source, DEFAULT.profile);
    assert_eq!(
        build.status.code(),
        Some(3),
        "a frame without its probe is built"
    );
}

/// Large frames of several sizes: the places that a frame writes differ, so one
/// size alone could meet the gap by chance.
const PADS: [usize; 5] = [80, 100, 130, 170, 250];

#[test]
fn deep_recursion_over_large_frames_faults_and_never_writes_the_arena() {
    let case = Case::new(true);
    for pad in PADS {
        let result = past_the_stack(&case, &DEFAULT, pad);
        assert_ne!(
            result,
            Ok(42),
            "pad {pad}: the stack wrote into the arena with no fault"
        );
        assert!(
            result.is_err(),
            "pad {pad}: the overflow did not fault: {result:?}"
        );
    }
}

/// Planted fault: a compiler without the check of large frames. At least one of
/// its programs must go past the end of the stack, or the case above is blind.
#[test]
fn a_compiler_without_the_check_is_found() {
    let case = case_without_the_check();
    let results: Vec<_> = PADS
        .map(|pad| past_the_stack(&case, &DEFAULT, pad))
        .to_vec();
    assert!(results.contains(&Ok(42)), "not found: {results:?}");
}

/// A pad whose frame is wider than the gap and whose frames have their edges as far
/// from the gap as they can: without the check, `rec` writes near the two edges of
/// its frame only. The frame grows by the same number of bytes for each statement.
fn pad_over_the_gap(case: &Case, lay: &Layout) -> usize {
    let (low, high) = (frame_of(case, lay, 100), frame_of(case, lay, 200));
    let distance = |pad: &usize| {
        let step = low + (high - low) / 100 * (*pad as i64 - 100) + 16;
        let past = (lay.stack + lay.gap / 2) % step;
        past.min(step - past) - lay.gap / 2
    };
    let pad = (530..710).step_by(2).max_by_key(distance).unwrap();
    assert!(distance(&pad) > 64 * 1024, "no frame steps over the gap");
    pad
}

/// The gap of a bounded image is wider than most frames, so the program has frames
/// of more than 1 MiB. The same program steps over the gap when the compiler does
/// not check large frames.
#[test]
fn a_bounded_image_faults_in_its_gap_with_frames_wider_than_it() {
    let case = Case::new(true);
    let pad = pad_over_the_gap(&case, &BOUNDED);
    let result = past_the_stack(&case, &BOUNDED, pad);
    assert!(result.is_err(), "the overflow did not fault: {result:?}");
    let planted = past_the_stack(&case_without_the_check(), &BOUNDED, pad);
    assert_eq!(planted, Ok(42), "the planted fault is not found");
}
