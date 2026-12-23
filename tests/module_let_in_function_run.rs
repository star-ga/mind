// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function does not see a `let` outside of it: every route refuses the read.
//!
//! `area(2.0)` below gave 8 and not 16: the function took the value number of `g` as a number of
//! its own body, and that was `x`.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test module_let_in_function_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "common/legs.rs"]
mod legs;

use common::{gate, mindc_bin, scratch_dir};

use std::process::Command;

const T: &str = "module_let_in_function_run";
const REST: &str = "fn area(x: f64) -> f64 {\n    return g * x * x;\n}\n\
    fn main() -> i64 {\n    return area(2.0) as i64;\n}\n\
    #[test]\nfn t() -> bool {\n    return area(2.0) == 16.0;\n}\n";

#[test]
fn every_route_refuses_the_read_at_the_name() {
    let path = scratch_dir(T).join("reads_let.mind");
    std::fs::write(&path, format!("let g: f64 = 4.0;\n{REST}")).expect("write the source");
    let out = path.with_extension("out");
    let (file, out) = (
        path.to_str().expect("a path"),
        out.to_str().expect("a path"),
    );
    let to = format!("--out={out}");
    let routes: [&[&str]; 5] = [
        &["check", "--no-fmt", file],
        &["test", file],
        &[file, "--emit-ir"],
        &[
            "build",
            "--backend",
            "mlir",
            "--emit=binary",
            "--no-cache",
            &to,
            file,
        ],
        &["build", "--backend", "native", "--no-cache", &to, file],
    ];
    for route in routes {
        let _ = std::fs::remove_file(out);
        let run = Command::new(mindc_bin()).args(route).output();
        let run = run.expect("start mindc");
        let text = [run.stdout, run.stderr].concat();
        let text = String::from_utf8_lossy(&text);
        assert!(!run.status.success(), "{route:?} accepted the read: {text}");
        for part in [
            "E2002",
            "unknown identifier `g`",
            "write `const g`, or give",
        ] {
            assert!(text.contains(part), "{route:?}: no {part} in {text}");
        }
        let place = text.contains(":3:12") || text.contains("line 3 column 12");
        assert!(place, "{route:?} names another place: {text}");
        assert!(
            !std::path::Path::new(out).exists(),
            "{route:?} wrote a program"
        );
    }
}

#[test]
fn a_constant_of_the_same_value_gives_the_right_area() {
    let source = format!("const g: f64 = 4.0;\n{REST}");
    if let Some(status) = legs::mlir_exit(T, "reads_const_mlir", &source) {
        assert_eq!(status, 16);
    }
    let (status, text) = legs::eval_test(T, "reads_const_test", &source);
    assert_eq!(status, 0, "{text}");
}

/// `lib_a.g` names the constant of the module `lib_a`, also beside a `let g` of this file.
#[test]
fn a_name_behind_its_module_is_not_the_let() {
    let run = |case: &str, read: &str| {
        let dir = scratch_dir(T).join(case);
        std::fs::create_dir_all(dir.join("src")).expect("make the project");
        let main = format!(
            "import lib_a;\n\nlet g = 4;\n\nfn score() -> i64 {{\n    return {read} + 1;\n}}\n\n\
             fn main() -> i64 {{\n    return score();\n}}\n"
        );
        for (name, text) in [
            (
                "Mind.toml",
                "[package]\nname = \"p\"\nversion = \"0.1.0\"\n",
            ),
            ("src/lib_a.mind", "pub const g: i64 = 7;\n"),
            ("src/main.mind", &main),
        ] {
            std::fs::write(dir.join(name), text).expect("write the project");
        }
        let out = dir.join("program");
        let _ = std::fs::remove_file(&out);
        let build = Command::new(mindc_bin())
            .args(["build", "--backend", "mlir", "--no-cache"])
            .arg(format!("--out={}", out.display()))
            .current_dir(&dir)
            .output()
            .expect("start mindc");
        (build, out)
    };
    for (case, read) in [("bare", "g"), ("parens", "(g)")] {
        let (build, _) = run(case, read);
        assert!(!build.status.success(), "{case} was accepted");
        let text = [build.stdout, build.stderr].concat();
        let text = String::from_utf8_lossy(&text);
        assert!(text.contains("E2002"), "{case}: {text}");
    }
    let (build, out) = run("qualified", "lib_a.g");
    if gate::compiled(T, &build) {
        let run = Command::new(&out).status().expect("start the program");
        assert_eq!(run.code(), Some(8));
    }
}
