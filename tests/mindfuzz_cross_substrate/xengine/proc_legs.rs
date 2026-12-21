// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The process legs: build a driver program with `mindc build`, run it, and read
//! back the 8-byte little-endian result of each probe.
//!
//! The driver is the generated source plus a `main` that calls `f(probe)` for
//! every probe and writes the result with `print_bytes`, the same shape the
//! native canary drivers use (`tests/native_canaries/xsi_native_helpers.mind`).
//! One build per program, one run per program. A trap shows as a signal.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use super::{Out, lit};

pub const NATIVE_BACKEND: &str = "native";
pub const MLIR_BACKEND: &str = "mlir";

/// What a finished (or killed) child process left behind.
pub struct Ran {
    pub code: Option<i32>,
    pub signal: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub timed_out: bool,
}

/// Run `cmd` with piped output and a wall-clock limit of `secs` seconds. A child
/// that outlives the limit is killed and reported as `timed_out`.
pub fn run_deadline(cmd: &mut Command, secs: u64) -> Ran {
    use std::io::Read;
    use std::os::unix::process::ExitStatusExt;

    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("spawn {cmd:?}: {e}"));
    let mut out_pipe = child.stdout.take().expect("piped stdout");
    let mut err_pipe = child.stderr.take().expect("piped stderr");
    let out_reader = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = out_pipe.read_to_end(&mut v);
        v
    });
    let err_reader = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = err_pipe.read_to_end(&mut v);
        v
    });
    let start = Instant::now();
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if start.elapsed() > Duration::from_secs(secs) => {
                timed_out = true;
                let _ = child.kill();
                break child.wait().unwrap_or_else(|e| panic!("wait: {e}"));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => panic!("try_wait on {cmd:?}: {e}"),
        }
    };
    Ran {
        code: status.code(),
        signal: status.signal(),
        stdout: out_reader.join().expect("stdout reader"),
        stderr: err_reader.join().expect("stderr reader"),
        timed_out,
    }
}

/// The driver text: `import` lines of the program first, then the program, then
/// a `main` that writes `f(probe)` for each probe.
pub fn driver_source(src: &str, probes: &[i64]) -> String {
    let (imports, body): (Vec<&str>, Vec<&str>) = src
        .lines()
        .partition(|l| l.trim_start().starts_with("import "));
    let mut s = String::from("import std.io;\n");
    for line in imports.iter().filter(|l| l.trim() != "import std.io;") {
        s.push_str(line);
        s.push('\n');
    }
    for line in body {
        s.push_str(line);
        s.push('\n');
    }
    s.push_str(
        "\nfn xfz_out(v: i64) -> i64 {\n    let b: i64 = __mind_alloc(8);\n    \
         __mind_store_i64(b, v);\n    print_bytes(b, 8)\n}\n\nfn main() -> i64 {\n",
    );
    for &p in probes {
        s.push_str(&format!("    xfz_out(f({}));\n", lit(p)));
    }
    s.push_str("    0\n}\n");
    s
}

/// Build `src` with `backend` ("native" or "mlir"), run it, and return one
/// outcome per probe.
pub fn run_driver(bin: &Path, backend: &str, work: &Path, src: &str, probes: &[i64]) -> Vec<Out> {
    if backend == NATIVE_BACKEND && !cfg!(target_arch = "x86_64") {
        vec![Out::Na("the native-ELF compiler targets x86_64 hosts only".into()); probes.len()]
    } else {
        build_and_run(bin, backend, work, src, probes)
    }
}

/// The refusal or error text of a failed `mindc` run: the lines that name an
/// error, else the first non-empty lines, at most 300 characters.
fn reason(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let named: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("error") || l.contains("refus") || l.contains("lane."))
        .collect();
    let picked: Vec<&str> = if named.is_empty() {
        text.lines().filter(|l| !l.trim().is_empty()).collect()
    } else {
        named
    };
    picked
        .iter()
        .take(3)
        .copied()
        .collect::<Vec<_>>()
        .join(" | ")
        .chars()
        .take(300)
        .collect()
}

fn build_and_run(bin: &Path, backend: &str, work: &Path, src: &str, probes: &[i64]) -> Vec<Out> {
    let n = probes.len();
    let dir = work.join(backend);
    fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("create {}: {e}", dir.display()));
    let main = dir.join("main.mind");
    fs::write(&main, driver_source(src, probes))
        .unwrap_or_else(|e| panic!("write {}: {e}", main.display()));
    let artifact = dir.join("prog");
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut cmd = Command::new(bin);
    cmd.arg("build").arg(&main);
    if backend == NATIVE_BACKEND {
        cmd.args(["--backend", "native", "--emit", "binary", "--out"])
            .arg(&artifact);
    } else {
        cmd.args(["--backend", "mlir", "--emit=binary"])
            .arg(format!("--out={}", artifact.display()));
    }
    cmd.env("MINDC_STD_DIR", repo.join("std"))
        .env_remove("MINDC_NATIVE_ELF")
        .env_remove("MINDC_SO")
        .current_dir(repo);
    let built = run_deadline(&mut cmd, 180);
    let why = reason(&built.stderr);
    if built.timed_out {
        vec![Out::Err("build timed out after 180 s".into()); n]
    } else if built.code == Some(0) {
        decode(&run_deadline(&mut Command::new(&artifact), 30), n)
    } else if backend == NATIVE_BACKEND && built.code == Some(3) {
        vec![Out::Refused(why); n]
    } else {
        vec![Out::Err(format!("build exit {:?}: {why}", built.code)); n]
    }
}

/// Turn the driver's stdout and status into one outcome per probe: a value for
/// each complete 8-byte word, and the way the process ended for the rest.
fn decode(ran: &Ran, n: usize) -> Vec<Out> {
    let done = ran.stdout.len() / 8;
    let tail = if ran.timed_out {
        Out::Err("the driver ran past 30 s".into())
    } else if let Some(s) = ran.signal {
        Out::Sig(s)
    } else {
        match ran.code {
            Some(0) => Out::Err("the driver exited 0 with short output".into()),
            Some(c) => Out::Exit(c),
            None => Out::Err("the driver left no exit status".into()),
        }
    };
    (0..n)
        .map(|k| {
            if k < done {
                let word: [u8; 8] = ran.stdout[k * 8..k * 8 + 8]
                    .try_into()
                    .expect("an 8-byte word");
                Out::Val(i64::from_le_bytes(word))
            } else {
                tail.clone()
            }
        })
        .collect()
}
