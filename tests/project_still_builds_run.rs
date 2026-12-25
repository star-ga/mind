// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Projects that built rightly and that a later rule of the build stopped or changed: each one
//! gives its value again, beside the near program that stays refused or is named.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, mindc_bin};

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use tempfile::TempDir;

/// `(path below the test folder, text)`; a `Mind.toml` text gets its `[package]` head here.
type Files<'a> = &'a [(&'a str, &'a str)];

const BUILD: &str = "[build]\nentry = \"src/main.mind\"\n";
const BUILD_ARGS: &[&str] = &["build", "--backend", "mlir", "--no-cache", "--out", "t"];

/// Write `files`, lock the project in `app` and run `mindc` there with `args`.
fn run(base: &Path, files: Files, args: &[&str]) -> Output {
    for (rel, text) in files {
        let path = base.join(rel);
        fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
        let head = if rel.ends_with("Mind.toml") {
            "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n"
        } else {
            ""
        };
        fs::write(path, format!("{head}{text}")).expect("write");
    }
    fs::create_dir_all(base.join("home")).expect("home");
    let mindc = |args: &[&str]| {
        Command::new(mindc_bin())
            .args(args)
            .current_dir(base.join("app"))
            .env("HOME", base.join("home"))
            .env("XDG_CACHE_HOME", base.join("home/.cache"))
            .env_remove("MINDC_TRUST_DIR")
            .output()
            .expect("spawn mindc")
    };
    mindc(&["lock"]);
    mindc(args)
}

fn log(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// The program exits with `expected`, and the build says each of `says`.
#[track_caller]
fn gives(files: Files, expected: i32, says: &[&str]) {
    let td = TempDir::new().expect("tempdir");
    let out = run(td.path(), files, BUILD_ARGS);
    if !gate::compiled("project_still_builds_run", &out) {
        return;
    }
    assert!(out.status.success(), "{}", log(&out));
    let ran = Command::new(td.path().join("app/t")).status().expect("run");
    assert_eq!(ran.code(), Some(expected), "{}", log(&out));
    for needle in says {
        assert!(log(&out).contains(needle), "{needle:?}\n{}", log(&out));
    }
}

/// Status 1, every needle, no image.
#[track_caller]
fn refused(files: Files, needles: &[&str]) {
    let td = TempDir::new().expect("tempdir");
    let out = run(td.path(), files, BUILD_ARGS);
    let text = log(&out);
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert!(!td.path().join("app/t").exists(), "{text}");
    for needle in needles {
        assert!(text.contains(needle), "{needle:?} is absent\n{text}");
    }
}

#[test]
fn an_import_of_a_nested_dependency_that_is_not_read_takes_nothing() {
    let app = format!("[dependencies]\nliba = {{ path = \"../liba\" }}\n{BUILD}");
    let liba = format!("[dependencies]\nlibb = {{ path = \"../libb\" }}\n{BUILD}");
    let main = "use shapes;\nfn main() -> i64 {\n    return area(6);\n}\n";
    let shapes = "use logging;\npub fn area(x: i64) -> i64 {\n    return x * x;\n}\n";
    let logging = "extern \"C\" {\n    fn puts(s: i64) -> i64;\n}\n\
                   pub fn log_one() -> i64 {\n    return 1;\n}\n";
    let files = vec![
        ("app/Mind.toml", app.as_str()),
        ("app/src/main.mind", main),
        ("liba/Mind.toml", liba.as_str()),
        (
            "liba/src/main.mind",
            "fn main() -> i64 {\n    return 0;\n}\n",
        ),
        ("liba/src/shapes.mind", shapes),
        ("libb/Mind.toml", BUILD),
        (
            "libb/src/main.mind",
            "fn main() -> i64 {\n    return 0;\n}\n",
        ),
        ("libb/src/logging.mind", logging),
    ];
    gives(&files, 36, &[]);
    // A name that the nested module could give is read: refused, a declared or an external one.
    for read in ["log_one()", "puts(x)"] {
        let reads =
            format!("use logging;\npub fn area(x: i64) -> i64 {{\n    return {read};\n}}\n");
        let mut changed = files.clone();
        changed[4].1 = reads.as_str();
        refused(&changed, &["`libb`", "declare `libb`"]);
    }
}

const SHORT_VEC: &str = "// a shorter copy\npub fn vec_new() -> i64 {\n    return 0;\n}\n";
const AT_ROOT: &str = "[build]\nentry = \"main.mind\"\n";

#[test]
fn a_std_file_that_lacks_a_taken_name_leaves_the_bundled_module() {
    let main = "use std.vec;\nfn main() -> i64 {\n    let v: i64 = vec_new()\n    \
                let v2: i64 = vec_push(v, 42)\n    return vec_get(v2, 0)\n}\n";
    gives(
        &[
            ("app/Mind.toml", BUILD),
            ("app/src/main.mind", main),
            ("app/src/std/vec.mind", SHORT_VEC),
        ],
        42,
        &["std.vec stays the bundled module", "no pub `vec_get`"],
    );
}

#[test]
fn a_std_file_that_takes_the_place_is_named() {
    let main =
        "import std.regex;\n\npub fn main() -> i64 {\n    return regex.rx_kind_match();\n}\n";
    let own = "pub fn rx_kind_match() -> i64 {\n    return 7;\n}\n";
    gives(
        &[
            ("app/Mind.toml", AT_ROOT),
            ("app/main.mind", main),
            ("app/std/regex.mind", own),
        ],
        7,
        &["note: std.regex is taken from "],
    );
}

#[test]
fn a_module_beside_a_std_file_of_the_same_name_is_another_module() {
    let main = "use std.vec;\nuse vec;\nfn main() -> i64 {\n    let v: i64 = vec_new()\n    \
                let v2: i64 = vec_push(v, 40)\n    return vec_get(v2, 0) + two()\n}\n";
    let two = "pub fn two() -> i64 {\n    return 2;\n}\n";
    gives(
        &[
            ("app/Mind.toml", BUILD),
            ("app/src/main.mind", main),
            ("app/src/vec.mind", two),
            ("app/src/std/vec.mind", SHORT_VEC),
        ],
        42,
        &[],
    );
    // The std file takes the place: both files of that name are linked.
    let main = "import std.regex;\nimport regex;\n\npub fn main() -> i64 {\n    \
                return rx_kind_match() * 5 + two();\n}\n";
    let own = "pub fn rx_kind_match() -> i64 {\n    return 7;\n}\n";
    gives(
        &[
            ("app/Mind.toml", AT_ROOT),
            ("app/main.mind", main),
            ("app/regex.mind", two),
            ("app/std/regex.mind", own),
        ],
        37,
        &["note: std.regex is taken from "],
    );
}

const ANSWER: &str = "fn main() -> i64 {\n    return 42;\n}\n";

#[test]
fn a_triple_key_of_a_target_block_is_named_and_ignored() {
    let cpu = |keys: &str| format!("{BUILD}\n[targets.cpu]\nbackend = \"cpu\"\n{keys}");
    let says = ["`triple` in [targets.cpu] is ignored: write `target`"];
    for keys in [
        "triple = \"x86_64-unknown-linux-musl\"\n",
        "triple = \"aarch64-apple-darwin\"\n",
    ] {
        let manifest = cpu(keys);
        gives(
            &[
                ("app/Mind.toml", manifest.as_str()),
                ("app/src/main.mind", ANSWER),
            ],
            42,
            &says,
        );
    }
    // Both keys load: `target` is the one that is read, and it is the host.
    let host = format!("{}-unknown-linux-gnu", std::env::consts::ARCH);
    let manifest = cpu(&format!("target = \"{host}\"\ntriple = \"{host}\"\n"));
    gives(
        &[
            ("app/Mind.toml", manifest.as_str()),
            ("app/src/main.mind", ANSWER),
        ],
        42,
        &says,
    );
}

#[test]
fn the_filter_of_the_test_table_is_named_and_not_applied() {
    let tests = "fn main() -> i64 {\n    return 0;\n}\n#[test]\nfn adds() {\n    \
                 assert 1 + 1 == 2\n}\n#[test]\nfn unit_adds() {\n    assert 2 + 2 == 4\n}\n";
    let test = |filter: &str, args: &[&str], says: &[&str]| {
        let td = TempDir::new().expect("tempdir");
        let manifest = format!("{BUILD}\n[test]\nfilter = \"{filter}\"\n");
        let files = [
            ("app/Mind.toml", manifest.as_str()),
            ("app/src/main.mind", tests),
        ];
        let out = run(td.path(), &files, args);
        let text = log(&out);
        assert!(out.status.success(), "{text}");
        for needle in says {
            assert!(text.contains(needle), "{needle:?}\n{text}");
        }
        text
    };
    test(
        "unit_",
        &["test", "."],
        &[
            "`unit_` of [test] in Mind.toml is not applied",
            "running 2 tests",
        ],
    );
    // The command line wins, and nothing is said about the table.
    let text = test(
        "none_",
        &["test", ".", "--filter", "unit_"],
        &["running 1 test"],
    );
    assert!(!text.contains("of [test]"), "{text}");
}

#[test]
fn a_template_that_is_never_instantiated_refuses_no_call() {
    let gl =
        "pub fn id<T>(x: T) -> T {\n    return x;\n}\npub fn one() -> i64 {\n    return 1;\n}\n";
    let main = |value: &str| {
        format!(
            "use gl;\nfn wrap<T>(x: T) -> T {{\n    return id(x);\n}}\n\
             fn outer<T>(x: T) -> T {{\n    return wrap(x);\n}}\n\
             fn again<T>(x: T) -> T {{\n    let y = id(x);\n    \
             if 1 == 0 {{ return again(y); }}\n    return y;\n}}\n\
             fn main() -> i64 {{\n    return {value};\n}}\n"
        )
    };
    let (unused, used) = (main("one()"), main("outer(1)"));
    let mut files = [
        ("app/Mind.toml", BUILD),
        ("app/src/main.mind", unused.as_str()),
        ("app/src/gl.mind", gl),
    ];
    gives(&files, 1, &[]);
    files[1].1 = used.as_str();
    refused(&files, &["call to the generic function `id`"]);
}

#[test]
fn a_c_name_that_only_stands_in_dead_text_comes_from_libc() {
    let app = format!("[dependencies]\nlib = {{ path = \"../lib\" }}\n{BUILD}");
    let lib = format!("{BUILD}\n[targets.cpu]\nbackend = \"cpu\"\nnative_sources = [\"x.c\"]\n");
    let main = "use h;\nfn main() -> i64 {\n    return f();\n}\n";
    let h = "extern \"C\" {\n    fn labs(a: i64) -> i64;\n}\npub fn f() -> i64 {\n    \
             return labs(0 - 3);\n}\n";
    let mut files = [
        ("app/Mind.toml", app.as_str()),
        ("app/src/main.mind", main),
        ("lib/Mind.toml", lib.as_str()),
        ("lib/src/h.mind", h),
        (
            "lib/src/main.mind",
            "fn main() -> i64 {\n    return 0;\n}\n",
        ),
        ("lib/x.c", ""),
    ];
    for dead in [
        "/* wraps: labs(x) { see libc } */\n",
        "// labs(x) {\nconst char *s = \"labs(x) {\";\n",
        "#if 0\nlong labs(long a) { return a; }\n#endif\n",
        "#ifdef NEVER\nlong labs(long a) { return 0; }\n#endif\n",
    ] {
        files[5].1 = dead;
        gives(&files, 3, &[]);
    }
    // The C sources of a dependency are not compiled, so libc gives it here too, with a warning.
    files[5].1 = "long labs(long a) { return a; }\n";
    gives(&files, 3, &["`labs` is defined in the native_sources"]);
}

#[test]
fn a_c_function_of_a_dependency_that_nothing_calls_stops_no_build() {
    let app = format!("[dependencies]\nlib = {{ path = \"../lib\" }}\n{BUILD}");
    let lib = format!("{BUILD}\n[targets.cpu]\nbackend = \"cpu\"\nnative_sources = [\"x.c\"]\n");
    let h = |body: &str| {
        format!(
            "extern \"C\" {{\n    fn fast_twice(a: i64) -> i64;\n}}\n\
             pub fn twice(a: i64) -> i64 {{\n    return {body};\n}}\n"
        )
    };
    let main = |read: &str| format!("use h;\nfn main() -> i64 {{\n    return {read};\n}}\n");
    let (plain, calling) = (h("a + a"), h("fast_twice(a)"));
    let (pure, direct) = (main("twice(4)"), main("fast_twice(4)"));
    let mut files = [
        ("app/Mind.toml", app.as_str()),
        ("app/src/main.mind", pure.as_str()),
        ("lib/Mind.toml", lib.as_str()),
        ("lib/src/h.mind", plain.as_str()),
        (
            "lib/src/main.mind",
            "fn main() -> i64 {\n    return 0;\n}\n",
        ),
        ("lib/x.c", "long fast_twice(long a) { return a * 2; }\n"),
    ];
    gives(&files, 8, &[]);
    let needles = ["`fast_twice` is defined in the native_sources"];
    files[1].1 = direct.as_str();
    refused(&files, &needles);
    files[1].1 = pure.as_str();
    files[3].1 = calling.as_str();
    refused(&files, &needles);
}

#[test]
fn a_std_name_beside_a_nested_package_that_declares_it_is_the_one_of_std() {
    let app = format!("[dependencies]\nlib = {{ path = \"../lib\" }}\n{BUILD}");
    let lib = format!("[dependencies]\nlim = {{ path = \"../lim\" }}\n{BUILD}");
    let none = "fn main() -> i64 {\n    return 0;\n}\n";
    let main = "use h;\nfn main() -> i64 {\n    return f();\n}\n";
    let body = "pub fn f() -> i64 {\n    let v = vec_new();\n    let v = vec_push(v, 3);\n    \
                return vec_get(v, 0);\n}\n";
    let (from_std, unsaid) = (
        format!("use lim;\nuse std.vec;\n{body}"),
        format!("use lim;\n{body}"),
    );
    let mut files = [
        ("app/Mind.toml", app.as_str()),
        ("app/src/main.mind", main),
        ("lib/Mind.toml", lib.as_str()),
        ("lib/src/h.mind", from_std.as_str()),
        ("lib/src/main.mind", none),
        ("lim/Mind.toml", BUILD),
        (
            "lim/src/lim.mind",
            "pub fn vec_new() -> i64 {\n    return 9;\n}\n",
        ),
        ("lim/src/main.mind", none),
    ];
    gives(&files, 3, &[]);
    files[3].1 = unsaid.as_str();
    refused(&files, &["`lim`", "declare `lim`"]);
}
