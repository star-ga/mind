// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The compiler beside the checks of the host: with a second processor it starts when its text
//! stands. The message, the status and the image are those of the order of one processor, a refusal
//! of the host ends the compiler, and a killed `mindc` leaves no process and no file.
//!
//! The programs are long, so that a small stand-in for the compiler ends before the host refuses.

#![cfg(unix)]

use super::{MINDC, Project, Run, fixture_compiler, repo_path};
use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// A stand-in that reads the whole text, notes its end and gives the file `image`.
const READS_ALL: &str =
    "#!/bin/sh\necho $$ > pid\ncat > /dev/null\ncat image 2>/dev/null\n: > done\n";

/// Many functions, then `main`. The word `&&` keeps the program out of the class with a trace hash.
fn long_program(main: &str) -> String {
    let one = |i| {
        format!(
            "fn part{i}(a: i64) -> i64 {{ if a > {i} && a < 9 {{ return a + {i}; }} return a; }}\n"
        )
    };
    (0..500).map(one).collect::<String>() + main
}

const GOOD: &str = "fn main() -> i64 { return part1(41); }\n";
/// The type check refuses it, behind the text for the compiler.
const REFUSED: &str = "fn main() -> i64 { return part1(41) + nowhere; }\n";

/// `mindc build` on the first `processors` that this test may use, with `beside` as the switch.
fn command(p: &Project, compiler: Option<&Path>, processors: usize, beside: bool) -> Command {
    let mut cmd = Command::new(MINDC);
    cmd.args(["build", "src/main.mind", "--release", "--backend", "native"])
        .args(["--out", "out.elf"])
        .current_dir(p.root())
        .env_remove("MINDC_STD_DIR")
        .env_remove("MINDC_NATIVE_ELF")
        .env_remove("MINDC_NATIVE_BESIDE")
        .stdin(Stdio::null());
    if let Some(compiler) = compiler {
        cmd.env("MINDC_NATIVE_ELF", compiler)
            .env("MINDC_STD_DIR", repo_path("std"));
    }
    if !beside {
        cmd.env("MINDC_NATIVE_BESIDE", "off");
    }
    // SAFETY: `sched_getaffinity` and `sched_setaffinity` are system calls on a set of ours.
    unsafe {
        cmd.pre_exec(move || {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            let size = size_of::<libc::cpu_set_t>();
            libc::sched_getaffinity(0, size, &raw mut set);
            let mut kept = 0;
            for cpu in 0..libc::CPU_SETSIZE as usize {
                if libc::CPU_ISSET(cpu, &set) {
                    kept += 1;
                    if kept > processors {
                        libc::CPU_CLR(cpu, &mut set);
                    }
                }
            }
            libc::sched_setaffinity(0, size, &raw const set);
            Ok(())
        });
    }
    cmd
}

fn build(p: &Project, compiler: Option<&Path>, processors: usize, beside: bool) -> Run {
    for file in ["out.elf", "done", "pid"] {
        let _ = std::fs::remove_file(p.root().join(file));
    }
    let start = Instant::now();
    let run = command(p, compiler, processors, beside).output();
    let run = run.expect("run mindc");
    let signal = || 128 + run.status.signal().unwrap_or(0);
    Run {
        code: run.status.code().unwrap_or_else(signal),
        stderr: String::from_utf8_lossy(&run.stderr).into_owned(),
        artifact: std::fs::read(p.root().join("out.elf")).ok(),
        elapsed: start.elapsed(),
    }
}

fn project(name: &str, main: &str) -> Project {
    let p = Project::new(name);
    p.write("src/main.mind", &long_program(main));
    p
}

fn same(a: &Run, b: &Run) {
    assert_eq!(a.stderr, b.stderr, "the messages");
    assert_eq!(a.code, b.code, "the status");
    assert!(a.artifact == b.artifact, "the image");
}

/// This machine has one processor for the test: there is nothing beside the host.
fn one_processor() -> bool {
    std::thread::available_parallelism().map_or(1, |n| n.get()) < 2
}

#[test]
fn a_refusal_behind_the_end_of_the_compiler_writes_nothing() {
    if one_processor() {
        return;
    }
    let p = project("late_refusal", REFUSED);
    p.write("image", "\x7fELF");
    let compiler = fixture_compiler(&p, "fixture.sh", READS_ALL);
    // On a loaded machine the stand-in can be the later one, so there are more tries.
    let mut beside = build(&p, Some(&compiler), 2, true);
    let done = p.root().join("done");
    for _ in 0..8 {
        if !done.exists() {
            beside = build(&p, Some(&compiler), 2, true);
        }
    }
    let ended = done.exists();
    assert!(
        ended,
        "the compiler came to its end first: {}",
        beside.stderr
    );
    assert_eq!(beside.code, 3, "{}", beside.stderr);
    assert!(beside.stderr.contains("nowhere"), "{}", beside.stderr);
    assert!(beside.artifact.is_none(), "a refused build wrote a file");
    same(&beside, &build(&p, Some(&compiler), 2, false));
    assert!(
        !p.root().join("pid").exists(),
        "off: no start before the checks"
    );
}

#[test]
fn a_first_compiler_with_the_note_of_another_program_is_refused() {
    if one_processor() {
        return;
    }
    let other = project("other_note", "fn main() -> i64 { return part1(40); }\n");
    let image = build(&other, None, 2, true).artifact.expect("an image");
    let p = project("note", GOOD);
    std::fs::write(p.root().join("image"), image).expect("write");
    let compiler = fixture_compiler(&p, "fixture.sh", READS_ALL);
    let beside = build(&p, Some(&compiler), 2, true);
    assert_eq!(beside.code, 3, "{}", beside.stderr);
    let key = "(native.trace_note_mismatch)";
    assert!(beside.stderr.contains(key), "{}", beside.stderr);
    assert!(beside.artifact.is_none());
    same(&beside, &build(&p, Some(&compiler), 2, false));
}

#[test]
fn one_processor_keeps_the_order_and_the_image() {
    let p = project("one_processor", REFUSED);
    let compiler = fixture_compiler(&p, "fixture.sh", READS_ALL);
    let refused = build(&p, Some(&compiler), 1, true);
    assert_eq!(refused.code, 3, "{}", refused.stderr);
    let started = p.root().join("pid").exists();
    assert!(!started, "one processor: no start before the checks");
    let p = project("one_processor_good", GOOD);
    let one = build(&p, None, 1, true);
    assert_eq!(one.code, 0, "{}", one.stderr);
    same(&one, &build(&p, None, 2, true));
}

#[test]
fn a_refusal_ends_a_compiler_that_goes_on() {
    if one_processor() {
        return;
    }
    let p = project("goes_on", REFUSED);
    let script = "#!/bin/sh\necho $$ > pid\ncat > /dev/null\nexec sleep 60\n";
    let compiler = fixture_compiler(&p, "fixture.sh", script);
    // The host can refuse before the script has written its number, so there are more tries.
    let mut run = build(&p, Some(&compiler), 2, true);
    for _ in 0..20 {
        if !p.root().join("pid").exists() {
            run = build(&p, Some(&compiler), 2, true);
        }
    }
    assert_eq!(run.code, 3, "{}", run.stderr);
    assert!(run.elapsed < Duration::from_secs(30), "{:?}", run.elapsed);
    let pid = std::fs::read_to_string(p.root().join("pid")).expect("it had started");
    let left = Path::new("/proc").join(pid.trim());
    assert!(!left.exists(), "the compiler outlived mindc");
}

/// The processes that have `word` in their environment.
fn processes(word: &str) -> usize {
    let has = |e: std::fs::DirEntry| {
        std::fs::read(e.path().join("environ"))
            .is_ok_and(|env| env.windows(word.len()).any(|w| w == word.as_bytes()))
    };
    let all = std::fs::read_dir("/proc").expect("/proc");
    all.flatten()
        .filter(has_number)
        .filter_map(|e| has(e).then_some(()))
        .count()
}

fn has_number(e: &std::fs::DirEntry) -> bool {
    e.file_name()
        .to_string_lossy()
        .bytes()
        .all(|b| b.is_ascii_digit())
}

/// How long a process may take to start or to be gone. A loaded host can need more than one second
/// for the end of a killed one; the wait ends as soon as it is gone.
const PATIENCE: Duration = Duration::from_secs(20);

#[test]
fn a_killed_build_leaves_no_process_and_no_file() {
    if one_processor() {
        return;
    }
    let p = project("killed", GOOD);
    let temp = p.root().join("temp");
    std::fs::create_dir(&temp).expect("mkdir");
    let word = format!("MIND_TEST_KILLED=k{}", std::process::id());
    let (name, value) = word.split_once('=').expect("a word");
    let mut seen = 0;
    for wait in 1..=12 {
        let mut mindc = command(&p, None, 2, true)
            .env("TMPDIR", &temp)
            .env(name, value)
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn mindc");
        // The kill comes when the compiler works, then a little later each time.
        let start = Instant::now();
        while processes(&word) < 2 && start.elapsed() < PATIENCE {
            if mindc.try_wait().expect("try_wait").is_some() {
                break;
            }
        }
        seen += usize::from(processes(&word) >= 2);
        std::thread::sleep(Duration::from_millis(wait * 5));
        let _ = mindc.kill();
        let _ = mindc.wait();
        let start = Instant::now();
        while processes(&word) > 0 && start.elapsed() < PATIENCE {}
        assert_eq!(processes(&word), 0, "a process stayed (kill {wait})");
        let left = std::fs::read_dir(&temp).expect("list").count();
        assert_eq!(left, 0, "a temporary file stayed (kill {wait})");
        let _ = std::fs::remove_file(p.root().join("out.elf"));
    }
    assert!(seen > 0, "no kill met the compiler at work");
}

/// The compiler inside `mindc` asks the system for a name that no folder has, many times. A pipe of
/// this name in the folder of the user holds a reader for ever: the build ends only when the
/// compiler asks in another folder.
#[test]
fn the_compiler_asks_nothing_in_the_folder_of_the_user() {
    use std::os::unix::ffi::OsStrExt as _;
    let p = project("folder_of_the_user", GOOD);
    let name = p
        .root()
        .join(std::ffi::OsStr::from_bytes(b"\x7fELF\x02\x01\x01"));
    let path = std::ffi::CString::new(name.as_os_str().as_bytes()).unwrap();
    // SAFETY: the path is a C string.
    assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
    for beside in [true, false] {
        let mut mindc = command(&p, None, 2, beside);
        let mut child = mindc
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let end = Instant::now() + Duration::from_secs(60);
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break Some(status);
            }
            if Instant::now() > end {
                break None;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let _ = child.kill();
        let _ = child.wait();
        assert!(
            status.is_some_and(|s| s.success()),
            "beside: {beside}, {status:?}"
        );
    }
}
