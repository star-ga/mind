// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The text functions at their limits, on both back ends, and the named refusal
//! of each form that is not that function.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::PathBuf;
use std::process::{Command, Output};

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()))
}

fn build(tag: &str, backend: &str, src: &str) -> (Output, PathBuf) {
    let dir = common::scratch_dir(&format!("string_text_run_{tag}"));
    let file = common::scratch_src_in(&dir, "main.mind", src);
    let app = dir.join("app");
    let _ = std::fs::remove_file(&app);
    let out = Command::new(common::require_mindc())
        .args(["build", "--backend", backend, "--no-cache", "--out"])
        .arg(&app)
        .arg(&file)
        .output()
        .expect("spawn mindc build");
    (out, app)
}

fn check(tag: &str, src: &str) -> Output {
    let dir = common::scratch_dir(&format!("string_text_run_{tag}"));
    let file = common::scratch_src_in(&dir, "main.mind", src);
    Command::new(common::require_mindc())
        .args(["check", "--no-fmt"])
        .arg(&file)
        .output()
        .expect("spawn mindc check")
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn run(app: &std::path::Path) -> (Option<i32>, Vec<u8>, Vec<u8>) {
    let out = Command::new(app).output().expect("run");
    (out.status.code(), out.stdout, out.stderr)
}

/// Empty, one byte, a miss, an overlap and 10_000 bytes, on the MLIR back end.
#[test]
fn limits_match_on_mlir() {
    let src = String::from_utf8(fixture("string_text_limits.mind")).expect("utf-8");
    let (out, app) = build("limits", "mlir", &src);
    if !common::gate::compiled("string_text_run", &out) {
        return;
    }
    let (code, stdout, err) = run(&app);
    assert_eq!(code, Some(0), "{}", String::from_utf8_lossy(&err));
    assert_eq!(stdout, fixture("string_text_limits.stdout"));
    assert_eq!(err, fixture("string_text_limits.stderr"));
}

/// A list of texts is outside of the native lane. The back end names the module and writes nothing.
#[test]
fn limits_are_refused_on_native() {
    let src = String::from_utf8(fixture("string_text_limits.mind")).expect("utf-8");
    let (out, app) = build("limits_native", "native", &src);
    assert!(!out.status.success(), "{}", stderr(&out));
    assert!(!app.exists(), "native wrote an artifact");
    let text = stderr(&out);
    assert!(text.contains("in std/string_edit.mind fn `"), "{text}");
    assert_eq!(out.status.code(), Some(3), "{text}");
}

/// Each accepted form has a twin that check or build refuses, with a code and the form to write.
#[test]
fn a_wrong_form_is_refused_by_name() {
    let cases: &[(&str, &str, &[&str])] = &[
        (
            "order",
            "fn main() -> i64 {\n    if \"a\" < \"b\" { return 1; }\n    return 0;\n}\n",
            &["E2005", "string_cmp(a, b)", "std.string_text"],
        ),
        (
            "cmp_arity",
            "import std.string_text;\nfn main() -> i64 {\n    return string_cmp(\"a\");\n}\n",
            &["E2005", "expects 2"],
        ),
        (
            "find_arity",
            "import std.string_text;\nfn main() -> i64 {\n    return string_find(\"a\");\n}\n",
            &["E2005", "expects 2"],
        ),
        (
            "trim_call",
            "fn main() -> i64 {\n    let s: String = string_trim(\" a \");\n    print(s);\n    return 0;\n}\n",
            &["E2003", "string_trim"],
        ),
        (
            "parse_arity",
            "import std.string_edit;\nfn main() -> i64 {\n    let r = string_parse_i64();\n    return 0;\n}\n",
            &["E2005", "expects 1"],
        ),
    ];
    for (tag, src, needles) in cases {
        let out = check(tag, src);
        assert!(
            !out.status.success(),
            "{tag} was accepted\n{}",
            stderr(&out)
        );
        // `check` writes its diagnostics to stdout.
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), stderr(&out));
        for needle in *needles {
            assert!(text.contains(needle), "{tag} missing {needle}: {text}");
        }
    }
    let float_result =
        "fn main() -> i64 {\n    let r: Result<f64, String> = Ok(1.5);\n    return 0;\n}\n";
    let checked = check("result_f64", float_result);
    assert!(checked.status.success(), "{}", stderr(&checked));
    let (built, app) = build("result_f64", "mlir", float_result);
    assert!(
        !built.status.success() && !app.exists(),
        "{}",
        stderr(&built)
    );
    let text = stderr(&built);
    assert!(text.contains("E6009"), "{text}");
    let listed = "import std.string_edit;\nfn main() -> i64 {\n    print(string_split_all(\"a,b\", \",\"));\n    return 0;\n}\n";
    let (printed, app) = build("print_list", "mlir", listed);
    assert!(
        !printed.status.success() && !app.exists(),
        "{}",
        stderr(&printed)
    );
    assert!(
        stderr(&printed).contains("lower.print_operand"),
        "{}",
        stderr(&printed)
    );
}

/// A length that does not fit, and an index that is not there, stop at status 77.
#[test]
fn an_unfinished_value_stops() {
    let cases = [
        (
            "repeat",
            "import std.string_edit;\nfn main() -> i64 {\n    let s: String = string_repeat(\"aa\", 9223372036854775807);\n    print(string_len(s));\n    return 0;\n}\n",
        ),
        (
            "char_at",
            "import std.string_edit;\nfn main() -> i64 {\n    let s: String = string_char_at(\"ab\", 5);\n    print(s);\n    return 0;\n}\n",
        ),
        (
            "parse_value",
            "import std.string_text;\nfn main() -> i64 {\n    print(string_parse_i64_value(\"\"));\n    return 0;\n}\n",
        ),
    ];
    for (tag, src) in cases {
        let (out, app) = build(tag, "mlir", src);
        if !common::gate::compiled("string_text_run", &out) {
            return;
        }
        let (code, stdout, _) = run(&app);
        assert_eq!(code, Some(77), "{tag}");
        assert!(
            stdout.is_empty(),
            "{tag} wrote {}",
            String::from_utf8_lossy(&stdout)
        );
    }
}

/// 100,000 values with 0 to 17 places on the MLIR back end: the limits, drawn numbers, exact halves
/// and their neighbours. The hash is the one of the texts that an exact decimal calculation gives;
/// the text of Rust beside each line names the first wrong one.
#[test]
fn an_f64_has_the_wanted_places() {
    let src = String::from_utf8(fixture("string_f64_places.mind")).expect("utf-8");
    let (out, app) = build("places", "mlir", &src);
    if !common::gate::compiled("string_text_run", &out) {
        return;
    }
    let (code, stdout, err) = run(&app);
    assert_eq!(code, Some(0), "{}", String::from_utf8_lossy(&err));
    let text = String::from_utf8(stdout).expect("utf-8");
    for line in text.lines() {
        let parts: Vec<&str> = line.split(' ').collect();
        let x = f64::from_bits(parts[0].parse::<i64>().expect("bits") as u64);
        let places: usize = parts[1].parse().expect("places");
        let wanted = format!("{x:.places$}").replace("NaN", "nan");
        assert_eq!(parts[2], wanted, "{x:?} with {places} places");
    }
    assert_eq!(text.lines().count(), 100_000);
    use sha2::Digest as _;
    let hash = format!("{:x}", sha2::Sha256::digest(text.as_bytes()));
    assert_eq!(
        hash,
        "1ae189cb7ab3789eb2c721e8848227f0e836608798d9ebfc431bab427d0473f8"
    );
}

/// A count of places below 0 or above 17 stops with a text. A wrong argument is refused.
#[test]
fn a_count_of_places_outside_of_the_range_stops() {
    let call = |args: &str| {
        format!(
            "import std.string_f64;\nfn main() -> i64 {{\n    \
             print(string_from_f64_places({args}));\n    return 0;\n}}\n"
        )
    };
    for (tag, places) in [("below", "-1"), ("above", "18"), ("least", "1 << 63")] {
        let (out, app) = build(tag, "mlir", &call(&format!("1.5, {places}")));
        if !common::gate::compiled("string_text_run", &out) {
            return;
        }
        let (code, stdout, err) = run(&app);
        assert_eq!((code, &stdout[..]), (Some(77), &b""[..]), "{tag}");
        let err = String::from_utf8_lossy(&err);
        assert!(err.contains("takes 0 to 17 places"), "{tag}: {err}");
    }
    for (tag, args, code) in [("one", "1.5", "E2005"), ("text", "\"1.5\", 2", "E2001")] {
        let out = check(&format!("places_{tag}"), &call(args));
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(
            !out.status.success() && text.contains(code),
            "{tag}: {text}"
        );
    }
}
