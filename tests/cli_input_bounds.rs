// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Bounds on hostile input of the command-line tools: each row is an input that
//! once ran with no limit on time or memory.
//!
//! A row fails on a crash, a signal, or a run past its time limit. The limits are
//! wide (a slow host passes); the old behaviour missed each by a factor of 10 or
//! more, or ended in an allocation failure.
#![cfg(unix)]

mod common;

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// (exit code, or `None` after a signal or the time limit; stdout; stderr; seconds)
fn run(mut cmd: Command, limit: u64) -> (Option<i32>, String, String, f64) {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let start = Instant::now();
    let mut child = cmd.spawn().expect("spawn");
    let mut pipes = (child.stdout.take(), child.stderr.take());
    let reader = |p: Option<_>| {
        std::thread::spawn(move || {
            let mut s = Vec::new();
            if let Some(mut p) = p {
                let _: Result<usize, _> = Read::read_to_end(&mut p, &mut s);
            }
            String::from_utf8_lossy(&s).into_owned()
        })
    };
    let out = reader(pipes.0.take().map(|p| Box::new(p) as Box<dyn Read + Send>));
    let err = reader(pipes.1.take().map(|p| Box::new(p) as Box<dyn Read + Send>));
    let code = loop {
        if let Some(status) = child.try_wait().expect("wait") {
            break status.code();
        }
        if start.elapsed() > Duration::from_secs(limit) {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let secs = start.elapsed().as_secs_f64();
    (
        code,
        out.join().expect("out"),
        err.join().expect("err"),
        secs,
    )
}

/// `mindc <args>` under an address-space limit of `kib` KiB.
fn mindc_limited(args: &str, cwd: &Path, kib: u64) -> (Option<i32>, String, String, f64) {
    let mut cmd = Command::new("bash");
    cmd.arg("-c")
        .arg(format!("ulimit -v {kib}; exec \"$BIN\" {args}"))
        .env("BIN", common::mindc_bin())
        .current_dir(cwd);
    run(cmd, 120)
}

#[test]
fn inspect_reads_each_note_segment_of_an_image_once() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let d = tempfile::tempdir().expect("dir");
    // 65,535 program headers of size 0, all the one PT_NOTE header, over 50,000 empty notes.
    let seg = 600_000usize;
    let mut image = vec![0u8; 120 + seg];
    image[..6].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1]);
    image[0x20..0x28].copy_from_slice(&64u64.to_le_bytes());
    image[0x38..0x3a].copy_from_slice(&0xffffu16.to_le_bytes());
    image[64..68].copy_from_slice(&4u32.to_le_bytes());
    image[72..80].copy_from_slice(&120u64.to_le_bytes());
    image[96..104].copy_from_slice(&(seg as u64).to_le_bytes());
    let path = d.path().join("notes.elf");
    std::fs::write(&path, &image).expect("image");
    let mut cmd = Command::new(common::mindc_bin());
    cmd.arg("inspect").arg(&path);
    let (code, _, err, secs) = run(cmd, 90);
    assert_eq!(code, Some(1), "{err}");
    assert!(
        secs < 5.0,
        "inspect took {secs:.1} s on a {} byte image",
        image.len()
    );
    assert!(err.contains("overlap"), "{err}");
    // Control: one program header reads the segment once and finds no MIND note.
    image[0x38..0x3a].copy_from_slice(&1u16.to_le_bytes());
    image[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
    std::fs::write(&path, &image).expect("image");
    let mut cmd = Command::new(common::mindc_bin());
    cmd.arg("inspect").arg(&path);
    let (code, _, err, _) = run(cmd, 60);
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains("no MIND note"), "{err}");
}

#[test]
fn artifact_reads_stop_at_the_input_cap() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let d = tempfile::tempdir().expect("dir");
    let src = d.path().join("p.mind");
    std::fs::write(&src, "fn main() -> i64 {\n    return 1;\n}\n").expect("src");
    let plain = d.path().join("p.mic3");
    let mut cmd = Command::new(common::mindc_bin());
    cmd.arg(&src).arg("--emit-mic3").arg(&plain);
    let (code, _, err, _) = run(cmd, 120);
    assert_eq!(code, Some(0), "control build: {err}");
    // /dev/zero has no end and a stat size of 0: only a read cap stops it.
    for (row, args, want) in [
        ("verify", "verify /dev/zero".to_string(), 2),
        ("inspect", "inspect /dev/zero".to_string(), 2),
        (
            "inspect --diff",
            "inspect p.mic3 --diff /dev/zero".to_string(),
            2,
        ),
        (
            "--evidence-parent",
            "p.mind --emit-evidence ev.mic3 --evidence-parent /dev/zero".to_string(),
            1,
        ),
    ] {
        let (code, _, err, _) = mindc_limited(&args, d.path(), 3_000_000);
        assert_eq!(code, Some(want), "{row}: {err}");
        assert!(err.contains("input cap"), "{row}: {err}");
    }
    // Control: the capped reader still reads a real artifact whole.
    let (code, out, err, _) = mindc_limited("inspect p.mic3", d.path(), 3_000_000);
    assert_eq!(code, Some(0), "control inspect: {err}");
    assert!(out.contains("attested:         no"), "{out}");
}

#[test]
fn the_map_server_keeps_no_more_than_one_line_limit_in_memory() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // One line of 400 MB under an address-space limit of 250 MB: an abort before the repair.
    let script = "ulimit -v 250000; head -c 400000000 /dev/zero | tr '\\000' A | \"$BIN\"; \
                  echo \"server=${PIPESTATUS[2]}\"";
    let mut cmd = Command::new("bash");
    cmd.arg("-c")
        .arg(script)
        .env("BIN", env!("CARGO_BIN_EXE_mind-ai"));
    let (code, out, err, _) = run(cmd, 120);
    assert_eq!(code, Some(0), "{err}");
    assert!(
        out.contains("server=0"),
        "the server did not end with status 0: {out} {err}"
    );
    assert!(
        out.contains("code=E101"),
        "the long line must get the E101 answer: {out}"
    );
    // Control: a request after a long line is still answered.
    let script =
        "{ head -c 3000000 /dev/zero | tr '\\000' A; echo; echo '@7 query.stats'; } | \"$BIN\"";
    let mut cmd = Command::new("bash");
    cmd.arg("-c")
        .arg(script)
        .env("BIN", env!("CARGO_BIN_EXE_mind-ai"));
    let (code, out, err, _) = run(cmd, 60);
    assert_eq!(code, Some(0), "{err}");
    assert!(out.contains("code=E101") && out.contains("=7 "), "{out}");
}
