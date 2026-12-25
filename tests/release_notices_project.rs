// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Project forms that 0.10.6 builds and that release 0.11 refuses: each one builds, its program
//! runs, and stderr has one line with the place, the release and the code. A project without the
//! form has no such line.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
use common::gate;

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output};

use tempfile::TempDir;

const MAIN7: &str = "fn main() -> i64 {\n    return 7\n}\n";

fn tools_present() -> bool {
    let missing = |tool: &str| Command::new(tool).arg("--version").output().is_err();
    let ok = !["mlir-opt", "mlir-translate", "clang"]
        .into_iter()
        .any(missing);
    if !ok {
        gate::skipped("release_notices_project", "MLIR tools are not installed");
    }
    ok
}

fn write(root: &Path, rel: &str, text: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

/// A package `name` in `<base>/<dir>` with `extra` tables in its manifest.
fn package(base: &Path, dir: &str, name: &str, extra: &str, main: &str) {
    let text = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\nbackend = \"mlir\"\n{extra}"
    );
    write(base, &format!("{dir}/Mind.toml"), &text);
    write(base, &format!("{dir}/src/main.mind"), main);
}

fn mindc(cwd: &Path, args: &[&str]) -> Output {
    let home = cwd.parent().unwrap().join("home");
    fs::create_dir_all(&home).unwrap();
    Command::new("sh")
        .args(["-c", "umask 022; exec \"$0\" \"$@\""])
        .arg(env!("CARGO_BIN_EXE_mindc"))
        .args(args)
        .current_dir(cwd)
        .env("HOME", &home)
        .env("XDG_CACHE_HOME", home.join(".cache"))
        .env_remove("MINDC_TRUST_DIR")
        .output()
        .expect("spawn mindc")
}

/// The lines of `out` that name release 0.11.
fn notices(out: &Output) -> Vec<String> {
    let err = String::from_utf8_lossy(&out.stderr);
    let lines = err.lines().filter(|l| l.contains("release 0.11"));
    lines.map(String::from).collect()
}

/// `mindc build` in `cwd` passes; the program at `program` ends with status 7; the notices.
fn built(cwd: &Path, program: &str) -> Vec<String> {
    let out = mindc(cwd, &["build", "--backend", "mlir"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{err}");
    let program = cwd.join(program);
    let code = Command::new(&program).status().map(|s| s.code());
    assert_eq!(code.expect("the program runs"), Some(7), "{err}");
    notices(&out)
}

fn assert_one(found: &[String], area: &str, place: &str, code: &str) {
    assert_eq!(found.len(), 1, "{found:#?}");
    let line = &found[0];
    assert!(line.starts_with(&format!("warning[{area}]: ")), "{line}");
    assert!(line.contains(place), "{line}");
    let end = format!("; release 0.11 refuses it ({code})");
    assert!(line.ends_with(&end), "{line}");
}

#[test]
fn a_workspace_member_outside_of_the_root_builds_with_a_warning() {
    if !tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    package(td.path(), "ws/inner", "inner", "", MAIN7);
    package(td.path(), "lib", "lib", "", MAIN7);
    let members = |list: &str| {
        let text = format!(
            "[package]\nname = \"ws\"\nversion = \"0.1.0\"\n\n[workspace]\nmembers = {list}\n"
        );
        write(td.path(), "ws/Mind.toml", &text);
    };
    let ws = td.path().join("ws");
    members("[\"inner\"]");
    assert_eq!(built(&ws, "inner/target/debug/inner"), [""; 0]);
    members("[\"inner\", \"../lib\"]");
    let found = built(&ws, "../lib/target/debug/lib");
    assert_one(
        &found,
        "workspace",
        "/../lib",
        "workspace.member_outside_root",
    );
}

#[test]
fn a_native_source_outside_of_the_project_builds_with_a_warning() {
    if !tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let list = |entry: &str| {
        format!("\n[targets.cpu]\nbackend = \"cpu\"\nnative_sources = [\"{entry}\"]\n")
    };
    // The header stands beside the link: clang finds it from the folder of the link only.
    write(
        td.path(),
        "shared/shim.c",
        "#include \"shim.h\"\nlong shim_value(void) { return SHIM; }\n",
    );
    write(td.path(), "app/shim.h", "#define SHIM 1\n");
    write(
        td.path(),
        "app/own.c",
        "long own_value(void) { return 1; }\n",
    );
    std::os::unix::fs::symlink("../shared/shim.c", td.path().join("app/shim.c")).unwrap();
    let app = td.path().join("app");
    package(td.path(), "app", "app", &list("own.c"), MAIN7);
    assert_eq!(built(&app, "target/debug/app"), [""; 0]);
    package(td.path(), "app", "app", &list("shim.c"), MAIN7);
    let found = built(&app, "target/debug/app");
    assert_one(
        &found,
        "build",
        "\"shim.c\"",
        "build.native_source_outside_project",
    );
    write(
        td.path(),
        "shared/plain.c",
        "long plain(void) { return 1; }\n",
    );
    package(td.path(), "app", "app", &list("../shared/plain.c"), MAIN7);
    let found = built(&app, "target/debug/app");
    assert_one(
        &found,
        "build",
        "../shared/plain.c",
        "build.native_source_outside_project",
    );
}

/// `native_sources` counts in the project that is built. A dependency brings no C file into it.
#[test]
fn a_native_source_of_a_dependency_is_never_compiled() {
    if !tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    write(
        td.path(),
        "outside.c",
        "#error this file must not be compiled\n",
    );
    let list = "\n[targets.cpu]\nbackend = \"cpu\"\nnative_sources = [\"../outside.c\"]\n";
    package(
        td.path(),
        "lib",
        "helper",
        list,
        "fn main() -> i64 {\n    return 0\n}\n",
    );
    write(
        td.path(),
        "lib/src/helper.mind",
        "pub fn seven() -> i64 {\n    return 7\n}\n",
    );
    let main = "import helper;\n\nfn main() -> i64 {\n    return helper.seven()\n}\n";
    package(
        td.path(),
        "app",
        "app",
        "\n[dependencies]\nhelper = { path = \"../lib\" }\n",
        main,
    );
    let app = td.path().join("app");
    assert_eq!(mindc(&app, &["lock"]).status.code(), Some(0));
    assert_eq!(built(&app, "target/debug/app"), [""; 0]);
    // Control: the same list in the project itself does compile the file.
    let own = td.path().join("lib");
    assert_ne!(mindc(&own, &["build"]).status.code(), Some(0));
}

#[test]
fn a_dependency_key_that_is_no_package_name_builds_with_a_warning() {
    if !tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    package(
        td.path(),
        "lib",
        "helper",
        "",
        "fn main() -> i64 {\n    return 0\n}\n",
    );
    write(
        td.path(),
        "lib/src/helper.mind",
        "pub fn seven() -> i64 {\n    return 7\n}\n",
    );
    let main = "import helper;\n\nfn main() -> i64 {\n    return helper.seven()\n}\n";
    let deps = "\n[dependencies]\n\"my.helper\" = { path = \"../lib\" }\n";
    package(td.path(), "app", "app", deps, main);
    let app = td.path().join("app");
    let lock = mindc(&app, &["lock"]);
    assert_eq!(lock.status.code(), Some(0));
    assert_one(
        &notices(&lock),
        "deps",
        "\"my.helper\"",
        "deps.key_characters",
    );
    let found = built(&app, "target/debug/app");
    assert_one(&found, "deps", "\"my.helper\"", "deps.key_characters");
}

#[cfg(target_os = "linux")]
#[test]
fn a_folder_with_an_access_list_builds_with_a_warning() {
    if !tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    package(td.path(), "app", "app", "", MAIN7);
    let app = td.path().join("app").canonicalize().unwrap();
    for path in [&app, &app.join("src"), &app.join("Mind.toml")] {
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }
    assert_eq!(built(&app, "target/debug/app"), [""; 0]);
    let _ = Command::new("setfacl")
        .args(["-m", "u:65534:rwx"])
        .arg(&app)
        .status();
    // The mask of an access list stands in the group bits of the mode.
    if fs::metadata(&app).unwrap().permissions().mode() & 0o020 == 0 {
        // OPTIONAL INPUT: the access list, which the tool and the file system of the host give.
        gate::skipped_optional(
            "release_notices_project",
            "setfacl makes no access list here",
        );
        return;
    }
    let out = mindc(&app, &["build"]);
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    // The mask of the list is the group write bit. A group that is not private stays refused.
    if err.contains("is writable by its group") {
        assert_ne!(out.status.code(), Some(0), "{err}");
        return;
    }
    assert_eq!(out.status.code(), Some(0), "{err}");
    let place = app.display().to_string();
    let lists: Vec<String> = notices(&out)
        .into_iter()
        .filter(|l| l.contains("build.folder_access_list"))
        .collect();
    assert_one(&lists, "build", &place, "build.folder_access_list");
}
