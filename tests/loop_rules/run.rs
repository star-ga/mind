// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Build a program, run it in a folder of its own and write what it gave as one row:
//! build status, status, stdout, stderr, and the hash of `storage.bin` when it wrote that file.

use crate::common::{gate, mindc_bin, run_limit::output_within};
use sha2::Digest as _;
use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const LIMIT: Duration = Duration::from_secs(120);

pub fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/loop_rules")
}

/// The rows of a table by their first cell.
pub fn table(file: &str) -> BTreeMap<String, String> {
    let text = std::fs::read_to_string(folder().join(file)).expect(file);
    let rows = text.lines().skip(1).map(|line| {
        let (name, row) = line.split_once('\t').expect("a row with cells");
        (name.to_string(), row.to_string())
    });
    let rows: Vec<_> = rows.collect();
    let count = rows.len();
    let map: BTreeMap<_, _> = rows.into_iter().collect();
    assert_eq!(map.len(), count, "{file} has a program two times");
    map
}

/// The programs of `right` or `wrong`.
pub fn names(set: &str) -> BTreeSet<String> {
    let entries = std::fs::read_dir(folder().join(set)).expect(set);
    let paths = entries.map(|e| e.expect("an entry").path());
    let sources = paths.filter(|p| p.extension().is_some_and(|e| e == "mind"));
    sources
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect()
}

/// Build `name` of `set` in `dir`. The image is `dir/name`.
pub fn build(set: &str, name: &str, dir: &Path) -> Output {
    let file = format!("{name}.mind");
    std::fs::copy(folder().join(set).join(&file), dir.join(&file)).expect("copy the program");
    let mut mindc = Command::new(mindc_bin());
    mindc.args(["build", &file, "--backend", "mlir", "--release"]);
    mindc.args(["--no-cache", "--out", name]).current_dir(dir);
    mindc.output().expect("start mindc")
}

/// Can this host build a program? A host without the tools is a gap that the shared gate names.
pub fn backend() -> bool {
    let dir = tempfile::tempdir().expect("a folder");
    gate::compiled(
        "loop_rules",
        &build("right", "jam_22_own_column", dir.path()),
    )
}

/// The run of an image. No fault of a program writes a core file: with the limit 1 the kernel does
/// not start the program of `core_pattern` either.
pub fn start(dir: &Path, name: &str) -> Result<Output, Output> {
    let mut image = Command::new(dir.join(name));
    image.current_dir(dir);
    // SAFETY: `setrlimit` is async-signal-safe, and it reads one value that lives over the call.
    unsafe {
        image.pre_exec(|| {
            let one = libc::rlimit {
                rlim_cur: 1,
                rlim_max: 1,
            };
            match libc::setrlimit(libc::RLIMIT_CORE, &one) {
                0 => Ok(()),
                _ => Err(std::io::Error::last_os_error()),
            }
        });
    }
    output_within(&mut image, LIMIT)
}

/// A text in one cell: each line ends with `\n` in two characters.
fn cell(text: &[u8]) -> String {
    let text = String::from_utf8_lossy(text);
    text.lines().map(|line| format!("{line}\\n")).collect()
}

fn row(set: &str, name: &str) -> String {
    let dir = tempfile::tempdir().expect("a folder");
    let built = build(set, name, dir.path());
    if !built.status.success() {
        let why = String::from_utf8_lossy(&built.stderr).into_owned();
        return format!("{:?}\t-\t\t\t- {why}", built.status.code());
    }
    let Ok(ran) = start(dir.path(), name) else {
        return "0\tno end\t\t\t-".to_string();
    };
    let status = ran.status;
    let status = status.code().or(status.signal().map(|s| 128 + s));
    let storage = std::fs::read(dir.path().join("storage.bin")).map_or("-".to_string(), |bytes| {
        let hash = sha2::Sha256::digest(bytes);
        hash[..8].iter().map(|b| format!("{b:02x}")).collect()
    });
    format!(
        "0\t{}\t{}\t{}\t{storage}",
        status.expect("a status or a signal"),
        cell(&ran.stdout),
        cell(&ran.stderr)
    )
}

/// The row of each program of `set`, some at the same time.
pub fn rows(set: &str) -> BTreeMap<String, String> {
    let names: Vec<String> = names(set).into_iter().collect();
    each(&names, |name| row(set, name))
}

/// `of` for each name, in as many threads as the host has processors, at most 8.
pub fn each<T: Send>(names: &[String], of: impl Fn(&str) -> T + Sync) -> BTreeMap<String, T> {
    let (next, done) = (AtomicUsize::new(0), Mutex::new(BTreeMap::new()));
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some(name) = names.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let found = of(name);
                    done.lock().expect("the rows").insert(name.clone(), found);
                }
            });
        }
    });
    done.into_inner().expect("the rows")
}

/// Each row of `seen` is the one of `wanted`.
pub fn same(seen: &BTreeMap<String, String>, wanted: &BTreeMap<String, String>) {
    assert!(!seen.is_empty());
    let other: Vec<String> = seen
        .iter()
        .filter(|(name, row)| wanted.get(*name) != Some(*row))
        .map(|(name, row)| format!("{name}\n  seen   {row}\n  wanted {:?}", wanted.get(name)))
        .collect();
    assert!(
        other.is_empty(),
        "{} of {}:\n{}",
        other.len(),
        seen.len(),
        other.join("\n")
    );
    assert_eq!(seen.len(), wanted.len());
}
