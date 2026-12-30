// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `print` writes a `u64` as an unsigned number, whatever the form of the operand is, in the MLIR
//! executable and in `mindc test`. Every other number keeps its text. The build refuses a `print`
//! of a value whose type it does not know (`lower.print_operand`), so no such row stands here.
//!
//! And all bytes of a `print` go out on both back ends: a pipe that takes a part of them, or that is
//! full and does not block, loses none (`mind_write_all`, nb_print_bytes.mind).
//!
//! Mutants that turn this test red: `print_function` gives `printI64` for each number, or
//! `printU64` for each number; `shown` gives the value back; `Typer::print` writes no cast;
//! `mind_write_all` that writes one time; `mind_write_again` that is always 0.

#![cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]

mod common;

use std::io::Read;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

/// The operand of the `print` in `fn show(x: u64, n: i64)`, and its text for `x` = 2^64 - 1 and
/// for `x` = 2^63, with `n` = -1.
const ROWS: [(&str, &str, &str); 23] = [
    ("x", "18446744073709551615", "9223372036854775808"),
    ("(x)", "18446744073709551615", "9223372036854775808"),
    (
        "{ let y = x; y }",
        "18446744073709551615",
        "9223372036854775808",
    ),
    ("same(x)", "18446744073709551615", "9223372036854775808"),
    ("K", "18446744073709551615", "18446744073709551615"),
    (
        "S { v: x, n: n }.v",
        "18446744073709551615",
        "9223372036854775808",
    ),
    (
        "S { v: x, n: n }.get()",
        "18446744073709551615",
        "9223372036854775808",
    ),
    ("xs[0]", "18446744073709551615", "9223372036854775808"),
    ("t.0", "18446744073709551615", "9223372036854775808"),
    (
        "if n < 0 { x } else { 1 }",
        "18446744073709551615",
        "9223372036854775808",
    ),
    (
        "match n { 5 => 1, _ => x }",
        "18446744073709551615",
        "9223372036854775808",
    ),
    ("x - 1", "18446744073709551614", "9223372036854775807"),
    ("x / 2", "9223372036854775807", "4611686018427387904"),
    ("x | 1", "18446744073709551615", "9223372036854775809"),
    ("n as u64", "18446744073709551615", "18446744073709551615"),
    ("w", "18446744073709551615", "9223372036854775808"),
    ("x as i64", "-1", "-9223372036854775808"),
    ("n", "-1", "-1"),
    ("S { v: x, n: n }.n", "-1", "-1"),
    ("(n as u32) as i64", "4294967295", "4294967295"),
    ("n as i8", "-1", "-1"),
    ("n as u8", "255", "255"),
    ("x >> 63", "1", "1"),
];

#[test]
fn a_u64_is_written_as_an_unsigned_number() {
    let prints: String = ROWS
        .iter()
        .map(|(operand, ..)| format!("    print({operand});\n"))
        .collect();
    let program = format!(
        "struct S {{ v: u64, n: i64 }}\ntype Word = u64\nconst K: u64 = 0 - 1\n\
         fn s_get(s: S) -> u64 {{ return s.v }}\nfn same(v: u64) -> u64 {{ return v }}\n\
         fn show(x: u64, n: i64) -> i64 {{\n    let xs: array<u64> = [x, 1]\n    \
         let t = (x, 1)\n    let w: Word = x\n{prints}    return 0\n}}\n\
         fn all() -> i64 {{\n    let a = show((0 - 1) as u64, 0 - 1)\n    \
         let b = show((1 as u64) << 63, 0 - 1)\n    return a + b\n}}\n"
    );
    let first = ROWS.iter().map(|(_, text, _)| *text);
    let want: Vec<&str> = first.chain(ROWS.iter().map(|(.., text)| *text)).collect();
    let dir = common::scratch_dir("print_unsigned");

    let file = dir.join("evaluated.mind");
    let test = "\n#[test]\nfn runs() {\n    let r: i64 = all()\n    assert r == 0\n}\n";
    std::fs::write(&file, format!("{program}{test}")).expect("write the test program");
    let out = Command::new(common::mindc_bin())
        .arg("test")
        .arg(&file)
        .output()
        .expect("run mindc test");
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{text}");
    let numbers = |text: &str| -> Vec<String> {
        let lines = text.lines().map(str::trim);
        let number = |line: &&str| {
            let digits = line.strip_prefix('-').unwrap_or(line);
            !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
        };
        lines.filter(number).map(String::from).collect()
    };
    assert_eq!(numbers(&text), want, "mindc test");

    let (file, image) = (dir.join("built.mind"), dir.join("built.bin"));
    let main = "\nfn main() -> i64 {\n    return all()\n}\n";
    std::fs::write(&file, format!("{program}{main}")).expect("write the program");
    let out = Command::new(common::mindc_bin())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", image.display()))
        .arg(&file)
        .output()
        .expect("run mindc build");
    if !common::gate::compiled("print_unsigned", &out) {
        return;
    }
    let out = Command::new(&image).output().expect("run the program");
    assert_eq!(numbers(&String::from_utf8_lossy(&out.stdout)), want, "MLIR");
}

/// The image of `program` of the MLIR back end and of the native one at both levels, each with its name.
fn images(name: &str, program: &str) -> Vec<(String, PathBuf)> {
    let dir = common::scratch_dir(name);
    let file = dir.join("main.mind");
    std::fs::write(&file, program).expect("write the program");
    let ways = [
        &["mlir"][..],
        &["native", "--native-opt", "off"],
        &["native", "--native-opt", "full"],
    ];
    let built = ways.iter().filter_map(|way| {
        let image = dir.join(way.join("_"));
        let out = Command::new(common::mindc_bin())
            .args(["build", "--no-cache", "--backend"])
            .args(*way)
            .arg(format!("--out={}", image.display()))
            .arg(&file)
            .output()
            .expect("run mindc build");
        common::gate::compiled(name, &out).then(|| (way.join(" "), image))
    });
    built.collect()
}

/// The numbers at the edges, and numbers and texts from 70 calls deep: the digits stand at another
/// place of the stack in each call. 42949672960 has a tenth part whose low 32 bits are 0. A stdout
/// that is closed or full takes nothing, and the program ends with its own status.
#[test]
fn a_number_is_whole_at_each_edge_and_each_depth() {
    let program = "fn down(n: i64) -> i64 {\n    if n < 1 { return 0; }\n    \
         print(1234567890123456789 + n);\n    print(0 - n);\n    print(\"t\", n, \"\\n\");\n    \
         return down(n - 1) + 1;\n}\nfn main() -> i64 {\n    let m: i64 = 0 - 9223372036854775807;\n    \
         print(m - 1);\n    print(m);\n    print(9223372036854775807);\n    print(0);\n    print(0 - 7);\n    \
         print(10);\n    print(42949672960);\n    print(0 - 42949672960);\n    print(\"\", \"a\", 1000000007, \"z\\n\");\n    \
         return down(70) - 66;\n}\n";
    let tenth: i64 = 42_949_672_960;
    let edges = [i64::MIN, -i64::MAX, i64::MAX, 0, -7, 10, tenth, -tenth];
    let mut want: String = edges.iter().map(|n| format!("{n}\n")).collect();
    want.push_str("a1000000007\nz\n");
    let deep = (1..=70).rev().map(|n: i64| {
        let long = 1_234_567_890_123_456_789 + n;
        format!("{long}\n-{n}\nt{n}\n\n")
    });
    want.extend(deep);
    for (way, image) in images("print_edges", program) {
        let out = Command::new(&image).output().expect("run the program");
        let said = String::from_utf8_lossy(&out.stdout);
        assert_eq!(
            (said.as_ref(), out.status.code()),
            (&*want, Some(4)),
            "{way}"
        );
        let full = std::fs::File::options().write(true).open("/dev/full");
        if let Ok(full) = full {
            let ends = Command::new(&image).stdout(Stdio::from(full)).status();
            assert_eq!(ends.expect("run").code(), Some(4), "{way}: a full disk");
        }
        let closed = format!("exec '{}' >&-", image.display());
        let ends = Command::new("sh").args(["-c", &closed]).status();
        assert_eq!(ends.expect("run").code(), Some(4), "{way}: no stdout");
    }
}

/// Texts of 700,000 bytes and numbers behind them, through a stream that does not block and whose
/// reader begins late.
#[test]
fn all_bytes_of_a_print_go_out() {
    let program = "import std.string;\nfn grow(n: i64) -> String {\n    let mut s: String = \"x\";\n    \
         let mut i: i64 = 0;\n    while i < n {\n        s = string_push_str(s, \"0123456789abcdefg\");\n        \
         i = i + 1;\n    }\n    return s;\n}\nfn main() -> i64 {\n    let s: String = grow(41177);\n    \
         let mut k: i64 = 0;\n    while k < 3 {\n        print(s);\n        print(k - 1);\n        k = k + 1;\n    \
         }\n    while k < 9000 {\n        print(k);\n        k = k + 1;\n    }\n    return 5;\n}\n";
    let text = format!("x{}", "0123456789abcdefg".repeat(41177));
    let mut want: String = (-1..2).map(|k| format!("{text}{k}\n")).collect();
    want.extend((3..9000).map(|k| format!("{k}\n")));
    for (way, image) in images("print_all_bytes", program) {
        let (mut here, there) = UnixStream::pair().expect("a pair of streams");
        there.set_nonblocking(true).expect("no blocking there");
        let mut child = Command::new(&image)
            .stdout(Stdio::from(OwnedFd::from(there)))
            .spawn()
            .expect("run the program");
        std::thread::sleep(Duration::from_millis(100));
        let mut got = Vec::new();
        here.read_to_end(&mut got).expect("read the output");
        assert_eq!(
            child.wait().expect("the end").code(),
            Some(5),
            "{way}: status"
        );
        assert_eq!(got.len(), want.len(), "{way}: bytes that arrived");
        assert!(got == want.as_bytes(), "{way}: other bytes");
    }
}
