// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A stored image is the build of its source, it can only read, write and exit, and the
//! documented command makes it.

use super::support::{MINDC, PT_GNU_STACK, ROOT, alone, build, segments, tool_source};
#[cfg(feature = "cross-module-imports")]
use super::support::{build_stored, row};
use libmind::build::native_bridge::tool::FMT;
#[cfg(feature = "cross-module-imports")]
use libmind::build::native_bridge::tool::TRAILING_WHITESPACE;
use std::path::Path;
use std::process::{Command, Output};

/// The tools whose source is a project folder in `tools`.
#[cfg(feature = "cross-module-imports")]
const PROJECTS: &[&str] = &["fmt"];

// A `mindc` without this feature cannot build a project.
#[cfg(feature = "cross-module-imports")]
#[test]
fn each_stored_image_is_the_build_of_its_source() {
    let _alone = alone();
    let dir = Path::new(ROOT).join("tools/mind");
    let names = |ext: &str| {
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .expect("tools/mind")
            .map(|e| e.expect("an entry").path())
            .filter(|p| p.extension().is_some_and(|e| e == ext))
            .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    };
    let mut sources = names("mind");
    assert!(!sources.is_empty());
    sources.extend(PROJECTS.iter().map(|name| name.to_string()));
    sources.sort();
    assert_eq!(sources, names("elf"));
    let manifest = tool_source("MANIFEST.txt");
    let mut want = String::new();
    for name in &sources {
        let stored = std::fs::read(dir.join(format!("{name}.elf"))).expect("the stored image");
        let built = if PROJECTS.contains(&name.as_str()) {
            build_project(name)
        } else {
            build_stored(&tool_source(&format!("{name}.mind")))
        };
        assert!(
            stored == built,
            "tools/mind/{name}.elf is not the build of its source; build it again"
        );
        want.push_str(&row(&format!("{name}.elf"), &stored));
    }
    let rows: String = manifest
        .split_inclusive('\n')
        .filter(|l| !l.starts_with('#'))
        .collect();
    assert_eq!(rows, want, "tools/mind/MANIFEST.txt");
    // The images inside mindc are the stored ones.
    for tool in [&TRAILING_WHITESPACE, &FMT] {
        assert_eq!(tool.manifest, manifest);
        let stored = std::fs::read(dir.join(tool.file)).expect("the stored image");
        assert!(tool.image == stored);
    }
}

/// The native image of the project `tools/<name>`, built in a copy.
#[cfg(feature = "cross-module-imports")]
fn build_project(name: &str) -> Vec<u8> {
    let dir = copy_of(&["tools/front", &format!("tools/{name}")]);
    let image = dir.path().join("image");
    let out = Command::new(MINDC)
        .args(
            "build --backend native --native-profile bounded --release --emit binary --out"
                .split(' '),
        )
        .arg(&image)
        .current_dir(dir.path().join("tools").join(name))
        .output()
        .expect("start mindc");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    std::fs::read(image).expect("the image")
}

/// The files and folders `parts` of the repository in a new folder. `.git` marks the root folder
/// of a repository, as `mindc` looks for it.
fn copy_of(parts: &[&str]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir(dir.path().join(".git")).expect("a folder");
    std::fs::create_dir_all(dir.path().join("tools/mind")).expect("a folder");
    for part in parts {
        let (from, to) = (Path::new(ROOT).join(part), dir.path().join(part));
        if from.is_file() {
            std::fs::copy(&from, &to).expect(part);
            continue;
        }
        std::fs::create_dir_all(&to).expect("a folder");
        for entry in std::fs::read_dir(&from).expect(part) {
            let entry = entry.expect("an entry");
            if entry.path().is_file() {
                std::fs::copy(entry.path(), to.join(entry.file_name())).expect("copy");
            }
        }
    }
    dir
}

/// The system calls of a tool with a request: read, write, pread64, pwrite64, exit, exit_group.
const STREAMS: &[u16] = &[0, 1, 17, 18, 60, 231];

/// The one call that the bounded allocator adds: madvise, which gives arena pages back.
const ARENA: &[u16] = &[28];

/// The end of the reservation of the arena: `r8 = -1`, `r9 = 0`, then `mmap`. A call of the
/// intrinsic loads its arguments in another way.
const ARENA_TAIL: &[u8] = &[
    0x49, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff, 0x45, 0x31, 0xc9, 0xb8, 9, 0, 0, 0,
];

/// What stands before it: `edx = 3` (read and write), `r10d = 0x100022` (private memory).
const ARENA_PROTECTION: &[u8] = &[0xba, 3, 0, 0, 0, 0x41, 0xba, 0x22, 0, 0x10, 0];

/// The two ends of the bounded runtime when the arena is full, byte for byte: `write(2, rsp, 30)`
/// and `exit_group(70)`.
const ARENA_FULL: &[&[u8]] = &[
    &[
        0xb8, 1, 0, 0, 0, 0xbf, 2, 0, 0, 0, 0x48, 0x89, 0xe6, 0xba, 30, 0, 0, 0,
    ],
    &[0xb8, 231, 0, 0, 0, 0xbf, 70, 0, 0, 0],
];

/// The start of an image, whole (`nbgo_start` in examples/mindc_mind/nb_start.mind), up to each of
/// its system calls; `..` is a byte of an address, a size or a distance. `mmap` reserves heap, gap
/// and stack with no rights (`edx = 0`). `mprotect` then opens the stack, the first page of the heap
/// and the page of the allocator for read and write (`dl = 3`), and `madvise` keeps the top of the
/// stack out of a core file.
const START: &str = "\
    bf .. .. .. .. 48 be .. .. .. .. .. .. .. .. 31 d2 45 31 c9 41 ba 22 40 10 00 6a 09 58 0f 05 \
    48 39 f8 75 .. bf .. .. .. .. 48 be .. .. .. .. .. .. .. .. b2 03 6a 0a 58 0f 05 \
    85 c0 75 .. 48 81 ee .. .. .. .. b2 10 b0 1c 0f 05 \
    bf .. .. .. .. be 00 10 00 00 b2 03 6a 0a 58 0f 05 \
    85 c0 75 .. bf .. .. .. .. b0 0a 0f 05";

/// The other calls of the runtime that load no number of a list, each whole: the start writes to
/// stderr that it got no memory, and the two allocators open more of the heap for read and write.
const RUNTIME: &[&str] = &[
    "6a 02 5f 6a 01 58",
    "6a 03 5a 6a 0a 58",
    "ba 03 00 00 00 b8 0a 00 00 00",
];

/// Does `code` end with `bytes`? Each one is two hex digits, or `..` for any byte.
fn ends_as(code: &[u8], bytes: &str) -> bool {
    let mut code = code.iter().rev();
    let mut bytes = bytes.split_ascii_whitespace().rev();
    bytes.all(|want| {
        let is = |byte: &u8| want == ".." || u8::from_str_radix(want, 16) == Ok(*byte);
        code.next().is_some_and(is)
    })
}

/// The system calls of the formatter besides those: close, fstat, mmap, munmap, fcntl, fsync,
/// umask, getuid, getdents64, openat, newfstatat, unlinkat, renameat. None starts a process, runs
/// another file or opens a connection.
const FILES: &[u16] = &[3, 5, 9, 11, 72, 74, 95, 102, 217, 257, 262, 263, 264];

/// `test r10, r10; js +5`: the one jump over the load of a number that the runtime has, in its
/// read and write. It passes by the second number, so the first one is checked too.
const OFFSET_JUMP: &[u8] = &[0x4d, 0x85, 0xd2, 0x78, 0x05];

/// `xor eax, eax`: the number 0, which is `read`.
const ZERO: &[u8] = &[0x31, 0xc0];

/// The number that the load at the end of `code` puts in `eax` or `rax`, and the code before it.
fn loaded(code: &[u8]) -> Option<(u16, &[u8])> {
    if let Some(before) = code.strip_suffix(ZERO) {
        return Some((0, before));
    }
    let loads: [(usize, &[u8]); 2] = [(5, &[0xb8]), (7, &[0x48, 0xc7, 0xc0])];
    loads.iter().find_map(|&(len, op)| {
        let (before, load) = code.split_at_checked(code.len().checked_sub(len)?)?;
        let (number, high) = load.strip_prefix(op)?.split_first_chunk::<2>()?;
        (high == [0, 0]).then(|| (u16::from_le_bytes(*number), before))
    })
}

/// May the `syscall` behind `code` be made with the numbers of `list`?
fn allowed(code: &[u8], list: &[u16]) -> bool {
    // The arena: its `mmap` passes only as the whole sequence, with protection read and write.
    if code.ends_with(ARENA_TAIL) {
        return code.ends_with(&[ARENA_PROTECTION, ARENA_TAIL].concat());
    }
    if ARENA_FULL.iter().any(|stub| code.ends_with(stub)) {
        return true;
    }
    let mut starts = START.match_indices("0f 05");
    if starts.any(|(at, _)| ends_as(code, &START[..at]))
        || RUNTIME.iter().any(|call| ends_as(code, call))
    {
        return true;
    }
    let Some((number, before)) = loaded(code) else {
        return false;
    };
    let load = code.len() - before.len();
    let jumped =
        matches!(before, [.., 0x70..=0x7f | 0xe0..=0xe3 | 0xeb, n] if usize::from(*n) == load);
    if !jumped {
        return list.contains(&number);
    }
    let first = before.strip_suffix(OFFSET_JUMP).and_then(loaded);
    list.contains(&number) && first.is_some_and(|(first, _)| list.contains(&first))
}

/// `Err` when `image` could do more than read, write and exit. Such a tool cannot start a
/// process, so nothing holds its pipes after the time limit.
fn only_reads_and_writes(image: &[u8]) -> Result<(), String> {
    calls_only(image, &[STREAMS, ARENA].concat())
}

/// `Err` when `image` has another system call than those of the list. The rule is a list of what
/// is allowed: each `syscall` follows the load of a number of the list, there is no other way
/// into the kernel, no dynamic loader, no memory that is writable and executable, and a stack
/// that is not executable.
fn calls_only(image: &[u8], list: &[u16]) -> Result<(), String> {
    let mut stacks = 0;
    for (_, kind, flags) in segments(image) {
        let stack = kind == PT_GNU_STACK && flags == 6;
        if !(stack || matches!(kind, 1 | 4)) || flags & 3 == 3 {
            return Err(format!("segment type {kind}, flags {flags}"));
        }
        stacks += usize::from(stack);
    }
    if stacks != 1 {
        return Err(format!("{stacks} headers for the stack"));
    }
    let mut found = 0;
    for (at, pair) in image.windows(2).enumerate() {
        let known = pair == [0x0f, 0x05] && allowed(&image[..at], list);
        if !known && matches!(pair, [0x0f, 0x05 | 0x34] | [0xcd, 0x80]) {
            return Err(format!(
                "a system call at byte {at} that is not in the list"
            ));
        }
        found += usize::from(known);
    }
    (found > 0)
        .then_some(())
        .ok_or("no system call".to_string())
}

/// Faults planted into the stored images, each at every place of its kind: `execve` (59) as the
/// number that the jump of read and write keeps or that a call of the start has, a writable and
/// executable arena, heap or stack, and a system call that looks like the distance of a `call`.
fn planted_faults_are_refused() {
    for file in [FMT.file, "trailing_whitespace.elf"] {
        let image = std::fs::read(Path::new(ROOT).join("tools/mind").join(file)).expect(file);
        let list = [STREAMS, ARENA, FILES].concat();
        calls_only(&image, &list).expect(file);
        let places = |bytes: &[u8]| -> Vec<usize> {
            let found = image.windows(bytes.len()).enumerate();
            found
                .filter(|(_, w)| *w == bytes)
                .map(|(at, _)| at)
                .collect()
        };
        let refused = |at: usize, bytes: &[u8]| {
            let mut fault = image.clone();
            fault[at..at + bytes.len()].copy_from_slice(bytes);
            let err = calls_only(&fault, &list).expect_err("a planted fault");
            assert!(err.contains("not in the list"), "{file} at {at}: {err}");
        };
        let jumps = places(OFFSET_JUMP);
        assert!(!jumps.is_empty(), "{file}");
        for at in jumps {
            // The number stands in `mov eax`, or it is 0: `mov al, 59` in its place.
            match image[..at].ends_with(ZERO) {
                true => refused(at - 2, &[0xb0, 59]),
                false => refused(at - 4, &[59]),
            }
        }
        let arena = places(&[ARENA_PROTECTION, ARENA_TAIL].concat());
        assert_eq!(arena.len(), 1, "{file}");
        refused(arena[0] + 1, &[7]);
        // `call` over a system call: the bytes `0f 05` at the place of its distance.
        refused(arena[0], &[0xe8, 0, 0x0f, 0x05, 0, 0]);
        // The start stands one time. Each of its calls as `execve`, and each of its rights with
        // the right to execute.
        let ends = |bytes: &str| -> Vec<usize> {
            let mut found: Vec<usize> = (0..=image.len()).collect();
            found.retain(|at| ends_as(&image[..*at], bytes));
            found
        };
        let start = ends(START);
        assert_eq!(start.len(), 1, "{file}");
        let start = start[0] - START.split_ascii_whitespace().count();
        let place = |bytes: &str| -> Vec<usize> {
            let found = START.match_indices(bytes);
            found.map(|(at, _)| start + at / 3).collect()
        };
        let (none, some) = (place("31 d2"), place("b2 03"));
        assert_eq!((none.len(), some.len()), (1, 2), "{file}");
        for at in none.into_iter().chain(some) {
            refused(at, &[0xb2, 7]);
        }
        let numbers = [
            place("6a 09"),
            place("6a 0a"),
            place("b0 1c"),
            place("b0 0a"),
        ];
        assert_eq!(numbers.concat().len(), 5, "{file}");
        for at in numbers.concat() {
            refused(at + 1, &[59]);
        }
        // The line of the start, and the step of the allocator.
        let (line, step) = (ends(RUNTIME[0]), ends(RUNTIME[2]));
        assert_eq!((line.len(), step.len()), (1, 1), "{file}");
        refused(line[0] - 2, &[59]);
        refused(step[0] - 9, &[7]);
        refused(step[0] - 4, &[59]);
        // A stack that may be executed, and no word about the stack.
        let mark = segments(&image).find(|s| s.1 == PT_GNU_STACK);
        let mark = mark.expect("the header of the stack").0;
        for (at, value, why) in [
            (mark + 4, 7_u32, "segment type"),
            (mark, 1, "0 headers for the stack"),
        ] {
            let mut fault = image.clone();
            fault[at..at + 4].copy_from_slice(&value.to_le_bytes());
            let err = calls_only(&fault, &list).expect_err("a planted fault");
            assert!(err.contains(why), "{file} at {at}: {err}");
        }
    }
}

#[test]
fn a_tool_image_cannot_start_a_process() {
    let _alone = alone();
    let manifest = tool_source("MANIFEST.txt");
    let rows = manifest.lines().filter(|l| !l.starts_with('#'));
    let files: Vec<&str> = rows.filter_map(|l| l.split('\t').next()).collect();
    assert!(!files.is_empty());
    for file in files {
        let image = std::fs::read(Path::new(ROOT).join("tools/mind").join(file)).expect(file);
        if file == FMT.file {
            // The one tool that opens files. It has each call of its list, so the list is not too long.
            let list = [STREAMS, ARENA, FILES].concat();
            calls_only(&image, &list).expect(file);
            for one in FILES {
                let shorter: Vec<u16> = list.iter().copied().filter(|nr| nr != one).collect();
                calls_only(&image, &shorter).expect_err("a call that is not used");
            }
            continue;
        }
        only_reads_and_writes(&image).expect(file);
    }
    planted_faults_are_refused();
    // A division by zero ends an image with `exit_group` (231), which only exits too.
    let divides =
        "fn half(a: i64, b: i64) -> i64 {\n    a / b\n}\n\nfn main() -> i64 {\n    half(8, 4)\n}\n";
    let image = build(divides);
    let group = [0xb8, 231, 0, 0, 0, 0x0f, 0x05];
    assert!(
        image.windows(7).any(|bytes| bytes == group),
        "no exit_group"
    );
    only_reads_and_writes(&image).expect("a division");
    // Positive controls: images that can do it.
    for call in [
        "__mind_sys_fork()",
        "__mind_sys_execveat(0 - 1, 0, 0, 0, 0)",
        "__mind_sys_mmap(0, 4096, 7, 34, 0 - 1, 0)",
    ] {
        let image = build(&format!("fn main() -> i64 {{\n    {call};\n    0\n}}\n"));
        let err = only_reads_and_writes(&image).expect_err(call);
        assert!(err.contains("not in the list"), "{call}: {err}");
    }
    let dynamic = "extern \"C\" {\n    fn getuid() -> i32;\n}\n\nfn main() -> i64 {\n    getuid() as i64\n}\n";
    let err = only_reads_and_writes(&build(dynamic)).expect_err("extern C");
    assert!(err.contains("segment type"), "{err}");
}

/// The `sh` block number `n` of docs/mind-tools.md, as it is there.
fn documented(n: usize) -> String {
    let text = std::fs::read_to_string(Path::new(ROOT).join("docs/mind-tools.md")).expect("docs");
    let block = text.split("```sh\n").nth(n).expect("an sh block");
    block.split_once("```").expect("its end").0.to_string()
}

/// Run `block` in `dir`, with `mindc` in the path. `image` has other bytes before that.
fn sh(block: &str, dir: &Path, image: &str) -> Output {
    std::fs::write(dir.join(image), "an old image").expect("write");
    let path = std::env::var("PATH").expect("PATH");
    let mindc = Path::new(MINDC).parent().expect("its folder").display();
    let mut sh = Command::new("sh");
    sh.args(["-c", block]).current_dir(dir);
    sh.env("PATH", format!("{mindc}:{path}"));
    sh.output().expect("start sh")
}

fn text_of(out: &Output) -> String {
    String::from_utf8_lossy(&[&out.stdout[..], &out.stderr[..]].concat()).into_owned()
}

/// The command `block` makes the stored image `name` and prints its row of the manifest.
fn makes_the_stored_image(block: &str, dir: &Path, name: &str) {
    let image = format!("tools/mind/{name}");
    let out = sh(block, dir, &image);
    let text = text_of(&out);
    assert!(out.status.success(), "{text}");
    let stored = std::fs::read(Path::new(ROOT).join(&image)).expect("stored");
    assert!(std::fs::read(dir.join(&image)).expect("built") == stored);
    let rows = tool_source("MANIFEST.txt");
    let row = rows.lines().find(|l| l.starts_with(&format!("{name}\t")));
    assert!(text.lines().any(|l| Some(l) == row), "{text}");
}

/// The command `block` ends with an error and prints no row.
fn stops(block: &str, dir: &Path, name: &str) {
    let out = sh(block, dir, &format!("tools/mind/{name}"));
    let text = text_of(&out);
    assert!(!out.status.success(), "{text}");
    assert!(!text.contains(&format!("{name}\t")), "{text}");
}

#[test]
fn the_documented_command_makes_the_image_and_stops_at_a_failure() {
    let _alone = alone();
    // A copy of the parts that the command uses, so that the test writes nothing here.
    let source = "tools/mind/trailing_whitespace.mind";
    let (dir, name) = (copy_of(&["Mind.toml", source]), "trailing_whitespace.elf");
    let block = documented(1);
    makes_the_stored_image(&block, dir.path(), name);
    // First without the option that this repository needs, then a source that does not build.
    let without = block.replace(" --emit binary", "");
    assert_ne!(without, block);
    stops(&without, dir.path(), name);
    std::fs::write(dir.path().join(source), "fn main( {\n").expect("write");
    stops(&block, dir.path(), name);
}

// A `mindc` without this feature cannot build a project.
#[cfg(feature = "cross-module-imports")]
#[test]
fn the_documented_command_makes_the_image_of_the_formatter() {
    let _alone = alone();
    let parts =
        ["front", "front_check", "fmt", "fmt_check", "fmt_tool"].map(|p| format!("tools/{p}"));
    let mut parts: Vec<&str> = parts.iter().map(String::as_str).collect();
    parts.push("Mind.toml");
    let (dir, block) = (copy_of(&parts), documented(2));
    makes_the_stored_image(&block, dir.path(), FMT.file);
    for tool in ["front_check", "fmt", "fmt_check", "fmt_tool"] {
        let lock = format!("tools/{tool}/Mind.lock");
        let text = |root: &Path| std::fs::read_to_string(root.join(&lock)).expect("a lock");
        assert_eq!(text(dir.path()), text(Path::new(ROOT)), "{lock}");
    }
    // Another source gives another image, and a source that does not build gives none.
    let main = dir.path().join("tools/fmt/main.mind");
    let text = std::fs::read_to_string(&main).expect("read");
    let other = text.replace("run_command(mem_new())", "run_command(mem_new()) + 1");
    assert_ne!(other, text);
    std::fs::write(&main, other).expect("write");
    assert!(
        sh(&block, dir.path(), "tools/mind/fmt.elf")
            .status
            .success()
    );
    assert!(std::fs::read(dir.path().join("tools/mind/fmt.elf")).expect("built") != FMT.image);
    std::fs::write(&main, "fn main( {\n").expect("write");
    stops(&block, dir.path(), FMT.file);
}
