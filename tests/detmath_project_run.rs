// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A project that calls an `f64` function of `std.detmath` builds, also as the shared library
//! that a project gives without `--emit`.
//!
//! Mutant that turns this red: the typed result of a std call read as `i64` (the library
//! stops in `mlir-opt` with `'i64' vs 'f64'`).
//!
//! The tables of `std.detmath` are constant arrays. The programs of `tests/std_detmath_tables/` show
//! that each end of a table is read right, that 1,300,000 results have the bits of the text that had
//! a `match` in place of each table, that `atan2` is right beside the middle of two `f64` and `sin`
//! beside each far multiple of pi/2, and that a call makes no table anew. Mutants: another last
//! digit in a row; a table as an array that the function writes; an index that is one too large.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test detmath_project_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::Path;
use std::process::Command;

use common::{require_mindc, scratch_dir};

const SRC: &str = "import std.detmath;\n\n\
    fn main() -> i64 {\n\
    let r: f64 = log(1.0);\n\
    if r > 0.0 - 0.000001 && r < 0.000001 { return 42; }\n\
    return 1;\n}\n";

#[test]
fn a_project_with_detmath_builds() {
    let dir = scratch_dir("detmath_project");
    std::fs::create_dir_all(dir.join("src")).expect("source folder");
    let manifest = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n\
        [build]\nentry = \"src/main.mind\"\n";
    std::fs::write(dir.join("Mind.toml"), manifest).expect("write manifest");
    std::fs::write(dir.join("src/main.mind"), SRC).expect("write source");

    for emit in [None, Some("binary")] {
        let mut args = vec!["build".to_string(), "--backend=mlir".to_string()];
        if let Some(kind) = emit {
            args.push(format!("--emit={kind}"));
            args.push("--out=x".to_string());
        }
        let out = Command::new(require_mindc())
            .args(&args)
            .current_dir(&dir)
            .output()
            .expect("spawn mindc");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        // A library that fails to link is reported with status 0, so read the text too.
        assert!(
            out.status.success() && !text.contains("error"),
            "{emit:?}: {text}"
        );
    }
    let status = Command::new(dir.join("x")).status().expect("run the image");
    assert_eq!(status.code(), Some(42));
}

/// `tests/std_detmath_tables/<name>.mind`; `tested`: with its `#[test]` function, which is no form of
/// a native program.
fn program(name: &str, tested: bool) -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/std_detmath_tables");
    let text = std::fs::read_to_string(root.join(name).with_extension("mind")).expect(name);
    match text.split_once("\n#[test]") {
        Some((program, _)) if !tested => program.to_string(),
        _ => text,
    }
}

/// Build `source` in a folder of its own and give the image back.
fn image(tag: &str, source: &str, backend: &str) -> std::path::PathBuf {
    let dir = scratch_dir(&format!("detmath_tables_{tag}_{backend}"));
    std::fs::write(dir.join("main.mind"), source).expect("write source");
    let mut mindc = Command::new(require_mindc());
    mindc.args(["build", "main.mind", "--no-cache", "--out", "image"]);
    mindc.args(["--backend", backend]).current_dir(&dir);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if backend == "native" {
        mindc.env("MINDC_NATIVE_ELF", support::fresh_compiler());
        mindc.env("MINDC_STD_DIR", support::repo().join("std"));
    }
    let out = mindc.output().expect("spawn mindc");
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{tag} on {backend}: {text}");
    dir.join("image")
}

const BACKENDS: &[&str] = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
    &["mlir", "native"]
} else {
    &["mlir"]
};

/// The last line that each back end prints for the program `name`.
fn last_line(name: &str, wanted: &str) {
    for backend in BACKENDS {
        let image = image(name, &program(name, false), backend);
        let out = Command::new(image).output().expect("run the image");
        let text = String::from_utf8_lossy(&out.stdout);
        assert_eq!(text.lines().last(), Some(wanted), "{backend}: {text}");
        assert!(out.status.success(), "{backend}: {text}");
    }
}

/// The parts of `std.detmath` give functions to each other. A program that has functions of the short
/// names gets its own ones, beside the import.
#[test]
fn a_program_keeps_its_own_dm_get_beside_std_detmath() {
    let source = "import std.detmath;\n\nfn dm_get(a: i64) -> i64 {\n    return a + 40;\n}\n\n\
                  fn dm_row_set(a: i64, b: i64) -> i64 {\n    return a * b;\n}\n\n\
                  fn main() -> i64 {\n    let y: f64 = sin(1.5) + atan2(1.0, 2.0);\n    \
                  if y < 1.4 || y > 1.5 {\n        return 1;\n    }\n    \
                  return dm_get(1) + dm_row_set(1, 1);\n}\n";
    for backend in BACKENDS {
        let status = Command::new(image("own_dm_get", source, backend))
            .status()
            .expect("run the image");
        assert_eq!(status.code(), Some(42), "{backend}");
    }
}

#[test]
fn each_end_of_a_table_has_the_bits_of_its_row() {
    last_line("ends", "57");
    last_line("middles", "100");
    let dir = scratch_dir("detmath_tables_tested");
    std::fs::write(dir.join("main.mind"), program("ends", true)).expect("write source");
    let mut mindc = Command::new(require_mindc());
    let out = mindc.args(["test", "main.mind"]).current_dir(&dir).output();
    let text = String::from_utf8_lossy(&out.expect("mindc test").stdout).into_owned();
    assert!(text.contains("1 passed; 0 failed"), "{text}");
}

#[test]
fn the_tables_change_no_bit_of_1_300_000_results() {
    last_line("hash", "-4775900559231278223");
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "native_lane_extern_support/mod.rs"]
mod support;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod data {
    use super::*;

    /// The most memory that the process had, in KB: read while it runs. The sum over its mappings is
    /// exact; a newer kernel gives 0 in `status` for a small process.
    fn peak(image: &Path) -> u64 {
        let mut child = Command::new(image).spawn().expect("run the image");
        let status = format!("/proc/{}/smaps_rollup", child.id());
        let mut most = 0;
        while child.try_wait().expect("wait").is_none() {
            let text = std::fs::read_to_string(&status).unwrap_or_default();
            let line = text.lines().find_map(|l| l.strip_prefix("Rss:"));
            let word = line.and_then(|l| l.split_whitespace().next());
            most = most.max(word.and_then(|w| w.parse().ok()).unwrap_or(0));
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        most
    }

    /// 4,000,000 calls would take 2 GB when each one made a table of 65 rows.
    #[test]
    fn a_call_takes_no_new_memory_for_a_table() {
        for backend in BACKENDS {
            let most = peak(&image("memory", &program("memory", false), backend));
            assert!((1..65_536).contains(&most), "{backend}: {most} KB");
        }
    }

    /// SHA-256 of the 209 rows: the sine of n pi/128 and the angles of the knots n / 16, each as a
    /// head and a tail, and the limbs of pi/2 and of 1 / (2 pi), compared with whole numbers of 1,400 bits when they
    /// were written. A low bit of a tail changes no result of the other tests, so the rows are
    /// compared too.
    const ROWS: &str = "5bcd0f0827434132ce80dc3b7a7db42085dc504dc9b94eb7454fac424986be3f";

    fn digest(bytes: &[u8]) -> String {
        use sha2::Digest as _;
        let digest = sha2::Sha256::digest(bytes);
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The bytes of each `const NAME: [f64; N]` and `[i64; N]` of the family.
    fn tables() -> Vec<(String, Vec<u8>)> {
        let std = support::repo().join("std");
        let text = [
            "detmath_sine.mind",
            "detmath_arc.mind",
            "detmath_circle.mind",
        ]
        .map(|name| std::fs::read_to_string(std.join(name)).unwrap())
        .concat();
        let rows = |line: &str| {
            let (name, rest) = line.strip_prefix("const ")?.split_once(": [")?;
            let list = rest.split_once("= [")?.1.trim_end_matches(']');
            let word = |n: &str| match rest.starts_with("f64") {
                true => n.parse::<f64>().expect(n).to_le_bytes(),
                false => n.parse::<i64>().expect(n).to_le_bytes(),
            };
            Some((name.into(), list.split(", ").flat_map(word).collect()))
        };
        text.lines().filter_map(rows).collect()
    }

    /// The flags of the segments that hold `wanted`, one for each place of the image.
    fn places(image: &[u8], wanted: &[u8]) -> Vec<u32> {
        let word = |at: usize| u64::from_le_bytes(image[at..at + 8].try_into().unwrap()) as usize;
        let count = usize::from(u16::from_le_bytes([image[56], image[57]]));
        let head = |i: usize| word(32) + i * 56;
        let flags = |at: usize| {
            let holds = |h: &usize| {
                word(*h) as u32 == 1 && (word(h + 8)..word(h + 8) + word(h + 32)).contains(&at)
            };
            let found = (0..count).map(head).find(holds);
            (word(found.expect("a segment")) >> 32) as u32
        };
        let starts = (0..image.len() - wanted.len()).step_by(8);
        let same = starts.filter(|&at| image[at..].starts_with(wanted));
        same.map(flags).collect()
    }

    /// In a native image a table stands one time, in a segment that is read only, when a function
    /// that the program reaches reads it, and in no other image.
    #[test]
    fn a_table_is_data_of_the_programs_that_read_it() {
        let tables = tables();
        let bytes: usize = tables.iter().map(|(_, bytes)| bytes.len()).sum();
        assert_eq!((tables.len(), bytes), (5, 209 * 8));
        let rows: Vec<u8> = tables.iter().flat_map(|(_, bytes)| bytes.clone()).collect();
        assert_eq!(digest(&rows), ROWS);
        for (call, prefixes) in [
            ("sin(x)", &["DM_SINE", "CIRCLE"][..]),
            ("atan2(x, x)", &["DM_KNOT", "CIRCLE"]),
            ("floor(x)", &[]),
        ] {
            let source = format!(
                "import std.detmath;\n\nfn main() -> i64 {{\n    let x: f64 = 1.5;\n    \
                 return {call} as i64;\n}}\n"
            );
            let tag = &call[..call.find('(').unwrap()];
            let image = std::fs::read(image(tag, &source, "native")).unwrap();
            for (name, bytes) in &tables {
                let read = prefixes.iter().any(|p| name.starts_with(p));
                let wanted: &[u32] = if read { &[4] } else { &[] };
                assert_eq!(places(&image, bytes), wanted, "{call}: {name}");
            }
        }
    }
}
