// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `abs`, `min`, `max`, `pow`, `gcd` and `clamp`: functions of `std/num.mind` that a program
//! calls without an import, on both back ends, with the same bits.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test number_functions_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A new folder for one program, which the build may trust.
fn folder(case: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = common::scratch_dir(&format!("number_functions/{case}"));
    let _ = std::fs::remove_dir_all(&dir);
    for (name, text) in files {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("create");
        std::fs::write(path, text).expect("write");
    }
    dir
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    Command::new(common::require_mindc())
        .args(args)
        .current_dir(dir)
        .env("MINDC_TRUST_DIR", dir)
        .output()
        .expect("run mindc")
}

fn text(out: &Output) -> String {
    let stdout = String::from_utf8_lossy(&out.stdout);
    format!("{stdout}{}", String::from_utf8_lossy(&out.stderr))
}

fn backends() -> &'static [&'static str] {
    match common::native_backend_host() {
        true => &["mlir", "native"],
        false => &["mlir"],
    }
}

/// What the program printed, one number a line, and its exit status.
fn run(dir: &Path, entry: &str, backend: &str) -> (Vec<i64>, Option<i32>) {
    let binary = dir.join(format!("{backend}.bin"));
    let out = mindc(
        dir,
        &[
            "build",
            entry,
            "--backend",
            backend,
            "--emit",
            "binary",
            "--out",
            binary.to_str().expect("a UTF-8 path"),
        ],
    );
    assert!(out.status.success(), "{backend} build:\n{}", text(&out));
    let ran = Command::new(&binary).output().expect("run the program");
    let printed = String::from_utf8_lossy(&ran.stdout);
    let numbers = printed.lines().map(|l| l.parse().expect("a number"));
    (numbers.collect(), ran.status.code())
}

/// `main` prints each expression; each back end gives each value.
fn prints(case: &str, decls: &str, lets: &str, rows: &[(&str, i64)]) {
    let body: String = rows
        .iter()
        .map(|(e, _)| format!("    print({e});\n"))
        .collect();
    let source = format!("{decls}fn main() -> i64 {{\n{lets}{body}    return 0;\n}}\n");
    let dir = folder(case, &[("p.mind", &source)]);
    let want: Vec<i64> = rows.iter().map(|(_, v)| *v).collect();
    for backend in backends() {
        let (got, status) = run(&dir, "p.mind", backend);
        assert_eq!(status, Some(0), "{case} {backend}");
        for (at, (expression, value)) in rows.iter().enumerate() {
            assert_eq!(got.get(at), Some(value), "{case} {backend}: {expression}");
        }
        assert_eq!(got, want, "{case} {backend}");
    }
}

const MIN: i64 = i64::MIN;

#[test]
fn integers_have_the_value_of_the_rule_at_the_limits() {
    let lets = "    let m: i64 = -9223372036854775807 - 1;\n";
    prints(
        "int",
        "",
        lets,
        &[
            ("abs(-5)", 5),
            ("abs(5)", 5),
            ("abs(0)", 0),
            ("abs(m)", MIN),
            ("min(3, 4)", 3),
            ("min(4, 3)", 3),
            ("min(m, 0)", MIN),
            ("max(3, 4)", 4),
            ("max(4, 3)", 4),
            ("max(m, 0)", 0),
            ("pow(3, 4)", 81),
            ("pow(-3, 3)", -27),
            ("pow(0, 0)", 1),
            ("pow(2, 63)", MIN),
            ("pow(2, 64)", 0),
            ("pow(3, 41)", 3_i64.wrapping_pow(41)),
            ("gcd(12, 18)", 6),
            ("gcd(-12, -18)", 6),
            ("gcd(0, 0)", 0),
            ("gcd(0, -7)", 7),
            ("gcd(7, 0)", 7),
            ("gcd(m, 0)", MIN),
            ("gcd(m, m)", MIN),
            ("gcd(m, 6)", 2),
            ("gcd(m, -1)", 1),
            ("clamp(12, 0, 10)", 10),
            ("clamp(-1, 0, 10)", 0),
            ("clamp(5, 0, 10)", 5),
            ("clamp(5, 10, 0)", 0),
            ("abs(min(-9, abs(2)))", 9),
        ],
    );
}

#[test]
fn floats_have_the_bits_of_the_total_order() {
    let lets = "    let n: f64 = 0.0 / 0.0;\n    let z: f64 = -0.0;\n";
    let bits = |v: f64| v.to_bits() as i64;
    // The one NaN that a division of zeros gives in a program.
    let nan = 0x7ff8_0000_0000_0000_i64;
    let rows: Vec<(String, i64)> = [
        ("abs(-2.5)", bits(2.5)),
        ("abs(2.5)", bits(2.5)),
        ("abs(z)", bits(0.0)),
        ("abs(n)", nan),
        ("min(2.5, 1.5)", bits(1.5)),
        ("min(1.5, 2.5)", bits(1.5)),
        ("min(n, 1.5)", bits(1.5)),
        ("min(1.5, n)", bits(1.5)),
        ("min(n, n)", nan),
        ("min(0.0, z)", bits(-0.0)),
        ("min(z, 0.0)", bits(-0.0)),
        ("max(2.5, 1.5)", bits(2.5)),
        ("max(1.5, 2.5)", bits(2.5)),
        ("max(n, 1.5)", nan),
        ("max(1.5, n)", nan),
        ("max(0.0, z)", bits(0.0)),
        ("max(z, 0.0)", bits(0.0)),
        ("clamp(2.0, 0.0, 1.0)", bits(1.0)),
        ("clamp(-2.0, 0.0, 1.0)", bits(0.0)),
        ("clamp(0.5, 0.0, 1.0)", bits(0.5)),
        ("clamp(0.5, 1.0, 0.0)", bits(0.0)),
        ("clamp(n, 0.0, 1.0)", bits(1.0)),
        ("clamp(0.5, n, 1.0)", bits(1.0)),
        ("clamp(0.5, 0.0, n)", bits(0.5)),
        ("clamp(n, 0.0, n)", nan),
        ("clamp(z, 0.0, 1.0)", bits(0.0)),
        ("clamp(0.0, z, z)", bits(-0.0)),
        ("abs(min(-3.5, 0.0))", bits(3.5)),
    ]
    .iter()
    .map(|(e, v)| (format!("__mind_f64_to_bits({e})"), *v))
    .collect();
    let rows: Vec<(&str, i64)> = rows.iter().map(|(e, v)| (e.as_str(), *v)).collect();
    prints("float", "", lets, &rows);
}

/// The type of an argument chooses the function, wherever the value comes from. A whole number
/// that the source writes is a float beside a float.
#[test]
fn a_float_argument_is_known_by_its_declaration() {
    let decls = "struct P {\n    v: f64,\n    w: i64,\n}\nfn h() -> f64 {\n    return -2.5;\n}\n\
                 const C: f64 = -1.5;\n";
    let lets = "    let p: P = P { v: -2.5, w: -3 };\n    let q = p.v * 2.0;\n";
    let source = format!(
        "{decls}fn main() -> i64 {{\n{lets}    \
         print(__mind_f64_to_bits(abs(p.v)));\n    \
         print(abs(p.w));\n    \
         print(__mind_f64_to_bits(abs(h())));\n    \
         print(__mind_f64_to_bits(abs(q)));\n    \
         print(__mind_f64_to_bits(abs(C)));\n    \
         print(__mind_f64_to_bits(abs(p.w as f64)));\n    \
         print(__mind_f64_to_bits(abs(__mind_bits_to_f64(-4611686018427387904))));\n    \
         print(__mind_f64_to_bits(abs(if p.w < 0 {{ p.v }} else {{ h() }})));\n    \
         print(__mind_f64_to_bits(max(p.v, 0)));\n    \
         print(__mind_f64_to_bits(abs(sqrt(6.25))));\n    \
         return 0;\n}}\n"
    );
    let dir = folder("declared", &[("p.mind", &source)]);
    let bits = |v: f64| v.to_bits() as i64;
    let want = [2.5, 3.0, 2.5, 5.0, 1.5, 3.0, 2.0, 2.5, 0.0, 2.5];
    let mut want: Vec<i64> = want.iter().map(|v| bits(*v)).collect();
    want[1] = 3;
    let (got, status) = run(&dir, "p.mind", "mlir");
    assert_eq!((got, status), (want, Some(0)));
}

#[test]
fn a_negative_exponent_stops_as_a_division_by_zero() {
    let source =
        "fn main() -> i64 {\n    let e: i64 = 0 - 1;\n    print(pow(2, e));\n    return 0;\n}\n";
    let dir = folder("negative_exponent", &[("p.mind", source)]);
    for backend in backends() {
        assert_eq!(
            run(&dir, "p.mind", backend),
            (vec![], Some(79)),
            "{backend}"
        );
    }
}

#[test]
fn a_function_of_the_program_wins() {
    let own = "fn abs(a: i64) -> i64 {\n    return a + 100;\n}\n\
               fn min(a: i64, b: i64) -> i64 {\n    return a + b;\n}\n\
               fn pow(a: f64) -> f64 {\n    return a;\n}\n";
    prints(
        "own",
        own,
        "",
        &[
            ("abs(-5)", 95),
            ("min(1, 2)", 3),
            ("__mind_f64_to_bits(pow(1.0))", 1.0_f64.to_bits() as i64),
            ("max(1, 2)", 2),
            ("gcd(12, 18)", 6),
        ],
    );
}

#[test]
fn an_import_of_std_wins() {
    let source = "import std.detmath;\nfn main() -> i64 {\n    \
                  print(__mind_f64_to_bits(pow(2.0, 2.0)));\n    return 0;\n}\n";
    let dir = folder("imported", &[("p.mind", source)]);
    let want = (vec![4.0_f64.to_bits() as i64], Some(0));
    assert_eq!(run(&dir, "p.mind", "mlir"), want);
}

/// The names behind the six calls belong to `std.num`: a function of the program that had one
/// would be called in place of `abs`.
#[test]
fn a_function_with_a_name_of_std_num_is_refused() {
    for name in ["num_abs_i64", "num_abs_f64", "num_pow_i64"] {
        let program = |name: &str| {
            format!(
                "fn {name}(x: i64) -> i64 {{\n    return x + 100;\n}}\n\
                 fn main() -> i64 {{\n    print(abs(-5));\n    return 0;\n}}\n"
            )
        };
        let dir = folder(
            &format!("taken_{name}"),
            &[("p.mind", &program(name)), ("r.mind", &program("mine"))],
        );
        let out = mindc(&dir, &["check", "--no-fmt", "p.mind"]);
        assert!(!out.status.success(), "{name}: accepted");
        assert!(text(&out).contains("E2031"), "{name}:\n{}", text(&out));
        assert_eq!(run(&dir, "r.mind", "mlir"), (vec![5], Some(0)), "{name}");
    }
}

const MANIFEST: &str =
    "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";

/// Each module of a project calls them, and a `pub fn` of a module wins for its importer too.
#[test]
fn every_module_of_a_project_calls_them() {
    let main = "import helper;\nfn main() -> i64 {\n    print(twice(-4));\n    \
                print(min(10, 3));\n    print(gcd(12, 8));\n    return 0;\n}\n";
    let plain = "pub fn twice(x: i64) -> i64 {\n    return abs(x) + max(x, abs(x));\n}\n";
    let owned = "pub fn min(a: i64, b: i64) -> i64 {\n    return a + b;\n}\n\
                 pub fn twice(x: i64) -> i64 {\n    return min(x, x);\n}\n";
    for (case, helper, want) in [("plain", plain, [8, 3, 4]), ("owned", owned, [-8, 13, 4])] {
        let dir = folder(
            &format!("project_{case}"),
            &[
                ("Mind.toml", MANIFEST),
                ("src/main.mind", main),
                ("src/helper.mind", helper),
            ],
        );
        for backend in backends() {
            let got = run(&dir, "src/main.mind", backend);
            assert_eq!(got, (want.to_vec(), Some(0)), "{case} {backend}");
        }
    }
}

/// The values of a constant and of a test body, and the narrow widths, on the MLIR build.
#[test]
fn constants_tests_and_narrow_values_call_them() {
    let source = "const K: i64 = abs(-5) + gcd(4, 6) + pow(2, 3) + clamp(9, 0, 4) + min(1, 2) + max(1, 2);\n\
                  const F: f64 = abs(-2.5);\n\
                  fn main() -> i64 {\n    let a: u8 = 250;\n    let b: i8 = -100;\n    \
                  let c: u32 = 4000000000;\n    print(K);\n    print(__mind_f64_to_bits(F));\n    \
                  print(max(a, 3));\n    print(abs(b));\n    print(min(c, 1));\n    print(pow(a, 2));\n    \
                  return 0;\n}\n\
                  #[test]\nfn numbers() {\n    assert abs(-4) + gcd(4, 6) == 6;\n    \
                  assert min(2.0, 1.0) < 1.5;\n}\n";
    let dir = folder("constants", &[("p.mind", source)]);
    let bits = 2.5_f64.to_bits() as i64;
    assert_eq!(
        run(&dir, "p.mind", "mlir"),
        (vec![22, bits, 250, 100, 1, 62500], Some(0))
    );
    let out = mindc(&dir, &["test", "p.mind"]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("1 passed"), "{}", text(&out));
}

/// Each refused call with what its text says, beside the form that it names.
const REFUSED: &[(&str, &str, &str, &str)] = &[
    (
        "arity",
        "let y = min(1);",
        "let y = min(1, 2);",
        "`min` expects 2 argument(s); got 1",
    ),
    (
        "mixed",
        "let n: i64 = 3;\n    let y = min(2.0, n);",
        "let n: i64 = 3;\n    let y = min(2.0, n as f64);",
        "write `(n) as f64`",
    ),
    (
        "mixed_inferred",
        "let n = 3;\n    let y = min(2.0, n);",
        "let y = min(2.0, 3);",
        "an integer stands beside a float",
    ),
    (
        "gcd_float",
        "let x: f64 = 2.0;\n    let y = gcd(x, 2);",
        "let x: f64 = 2.0;\n    let y = gcd(x as i64, 2);",
        "`gcd` takes integers",
    ),
    (
        "gcd_inferred",
        "let x = 2.0;\n    let y = gcd(x, 2);",
        "let x = 2.0;\n    let y = gcd(x as i64, 2);",
        "`gcd` and `pow` take integers",
    ),
    (
        "pow_float",
        "let y = pow(2.0, 3.0);",
        "let y = pow(2, 3);",
        "`pow` takes integers",
    ),
    (
        "float_into_int",
        "let y: i64 = abs(-2.5);",
        "let y: i64 = abs(-2);",
        "E2015",
    ),
    (
        "unsigned",
        "let a: u64 = 5;\n    let y = min(a, a);",
        "let a: u64 = 5;\n    let y = min(a as i64, a as i64);",
        "write `x as i64`",
    ),
    (
        "single",
        "let a: f32 = 5.0;\n    let y = abs(a);",
        "let a: f32 = 5.0;\n    let y = abs(a as f64);",
        "write `x as f64`",
    ),
];

#[test]
fn a_call_that_no_function_takes_is_refused_with_the_form_to_write() {
    for (case, wrong, right, says) in REFUSED {
        let program = |body: &str| format!("fn main() -> i64 {{\n    {body}\n    return 0;\n}}\n");
        let dir = folder(
            &format!("refused_{case}"),
            &[("w/p.mind", &program(wrong)), ("r/p.mind", &program(right))],
        );
        let build = |at: &str| {
            let at = dir.join(at);
            mindc(
                &at,
                &["build", "p.mind", "--emit", "binary", "--backend", "mlir"],
            )
        };
        let out = build("w");
        assert!(!out.status.success(), "{case}: built");
        assert!(text(&out).contains(says), "{case}:\n{}", text(&out));
        let out = build("r");
        assert!(out.status.success(), "{case} twin:\n{}", text(&out));
    }
}
