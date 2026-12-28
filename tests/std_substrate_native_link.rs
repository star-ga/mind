// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Every substrate `std` module links into a native executable, and linking
//! them never breaks a program that built before.
//!
//! A project that imported `std.regex`, `std.net`, `std.json`, `std.toml` and
//! other bundled modules type-checked and then failed the native link with
//! "undefined reference to `rx_kind_match`" and the like: only seven modules
//! were compiled and linked, and the executable path kept its own copy of that
//! list. Both paths now read `substrate_link::SUBSTRATE_MODULES`.
//!
//! Linking more std code must not collide with the program's own names, so the
//! substrate objects go into one archive (a module is linked only when the
//! program references it) and a non-`pub` fn that shares a name with another
//! module of the build gets internal linkage on either side. The collision
//! cases below built before the list grew and must keep building.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::Path;
use std::process::{Command, Output};

use libmind::project::substrate_link::SUBSTRATE_MODULES;

/// Members whose object cannot be compiled yet, a call of each, and the text
/// that says why. `std.time` reads the clock through `__mind_now_ns`, which the
/// Rust/MLIR intrinsic table does not register.
const KNOWN_UNCOMPILABLE: &[(&str, &str, &str)] = &[("std.time", "now_ns()", "__mind_now_ns")];

/// Write a project with `files` (the first is the entry), build it, and return
/// the build output.
fn build(dir: &Path, files: &[(&str, &str)]) -> Output {
    build_with(dir, files, "")
}

/// [`build`] with `manifest_tail` appended to the generated `Mind.toml`.
fn build_with(dir: &Path, files: &[(&str, &str)], manifest_tail: &str) -> Output {
    write_project(dir, files, manifest_tail);
    Command::new(common::mindc_bin())
        .args(["build", "--backend", "mlir"])
        .current_dir(dir)
        .output()
        .expect("run mindc build")
}

/// Write `Mind.toml` (entry = the first of `files`, all of them as sources)
/// and the sources.
fn write_project(dir: &Path, files: &[(&str, &str)], manifest_tail: &str) {
    let sources: Vec<String> = files.iter().map(|(n, _)| format!("\"{n}\"")).collect();
    std::fs::write(
        dir.join("Mind.toml"),
        format!(
            "[package]\nname = \"sub\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"{}\"\noutput = \"sub\"\ntarget = \"cpu\"\n\n[targets.cpu]\nbackend = \"cpu\"\nsources = [{}]\n{manifest_tail}",
            files[0].0,
            sources.join(", ")
        ),
    )
    .expect("write Mind.toml");
    for (name, text) in files {
        let path = dir.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create source dir");
        }
        std::fs::write(path, text).expect("write source");
    }
}

/// Build and run a project; `None` when the build was routed through the
/// capability-skip gate.
fn build_and_run(target: &str, files: &[(&str, &str)]) -> Option<i32> {
    let dir = common::scratch_dir(target);
    let out = build(&dir, files);
    if !common::gate::compiled(target, &out) {
        return None;
    }
    let run = Command::new(dir.join("target").join("debug").join("sub"))
        .output()
        .expect("run the built executable");
    Some(run.status.code().expect("exit code"))
}

#[test]
fn every_substrate_module_compiles_and_links_into_one_executable() {
    // An import alone of a known exception builds too: only a call needs its object.
    let imports: String = SUBSTRATE_MODULES
        .iter()
        .map(|m| format!("import {m};\n"))
        .collect();
    // Calls into modules that used to stay undefined at link; the exit code
    // checks two of the values (af_inet = 2, TIOCGWINSZ = 21523).
    let main = format!(
        "{imports}\nfn main() -> i64 {{\n    let mut r: i64 = net.af_inet();\n    if tui.tui_tiocgwinsz() == 21523 {{\n        r = r + 40;\n    }}\n    if regex.rx_kind_match() != 0 {{\n        r = 1;\n    }}\n    let d: i64 = json.jv_max_depth() + toml.toml_max_depth();\n    if d <= 0 {{\n        r = 2;\n    }}\n    return r;\n}}\n"
    );
    let Some(code) = build_and_run("std_substrate_native_link", &[("main.mind", &main)]) else {
        return;
    };
    assert_eq!(
        code, 42,
        "the linked substrate functions must return their values"
    );
}

#[test]
fn std_cli_reads_the_process_arguments_on_the_mlir_backend() {
    // std.cli was not a member: `args_from_os` stayed an undefined reference.
    // argc 3 and argv[1] = "xyz" give 3 * 10 + 3; argv[2] is the empty string.
    let main = "import std.cli;\n\nfn main() -> i64 {\n    let a: Args = args_from_os();\n    let s: String = args_get(a, 1);\n    let e: String = args_get(a, 2);\n    return args_len(a) * 10 + s.len + e.len;\n}\n";
    let dir = common::scratch_dir("std_substrate_cli_args");
    let out = build(&dir, &[("main.mind", main)]);
    if !common::gate::compiled("std_substrate_cli_args", &out) {
        return;
    }
    let run = Command::new(dir.join("target").join("debug").join("sub"))
        .args(["xyz", ""])
        .output()
        .expect("run the built executable");
    assert_eq!(run.status.code(), Some(33), "{run:?}");
}

#[test]
fn an_imported_but_unused_module_does_not_collide_with_a_program_fn() {
    // std.async defines `pub fn run`; the program imports the module without
    // calling it and defines its own `run`. The archive leaves async unlinked.
    let main = "import std.async;\n\npub fn run(a: i64) -> i64 {\n    return a + 11;\n}\n\nfn main() -> i64 {\n    return run(1);\n}\n";
    let Some(code) = build_and_run("std_substrate_unused_import", &[("main.mind", main)]) else {
        return;
    };
    assert_eq!(code, 12);
}

#[test]
fn a_private_helper_sharing_a_name_with_a_used_module_still_links() {
    // std.toml has a private `toml_is_digit` and std.json a `pub fn push`; the
    // program uses both modules and defines its own private `toml_is_digit` and
    // `push`. Each colliding non-`pub` fn gets internal linkage.
    let main = "import std.toml;\nimport std.json;\n\nfn toml_is_digit(c: i64) -> i64 {\n    return c + 1;\n}\n\nfn push(a: i64) -> i64 {\n    return a * 2;\n}\n\nfn main() -> i64 {\n    let d: i64 = toml.toml_max_depth() + json.jv_max_depth();\n    if d <= 0 {\n        return 1;\n    }\n    return push(toml_is_digit(4));\n}\n";
    let Some(code) = build_and_run("std_substrate_private_collision", &[("main.mind", main)])
    else {
        return;
    };
    assert_eq!(
        code, 10,
        "the program's own `toml_is_digit` and `push` must be the ones called"
    );
}

#[test]
fn a_project_std_module_shadows_the_bundled_one() {
    // The project supplies `std/regex.mind`; it wins in the module table, and
    // the bundled std.regex must not be linked next to it.
    let shadow = "pub fn rx_kind_match() -> i64 {\n    return 7;\n}\n";
    let main = "import std.regex;\n\nfn main() -> i64 {\n    return regex.rx_kind_match();\n}\n";
    let Some(code) = build_and_run(
        "std_substrate_shadow",
        &[("main.mind", main), ("std/regex.mind", shadow)],
    ) else {
        return;
    };
    assert_eq!(
        code, 7,
        "the project's own std.regex must be the one linked"
    );
    let bundled = common::scratch_dir("std_substrate_shadow")
        .join("target")
        .join("obj")
        .join("__std_regex.o");
    assert!(
        !bundled.exists(),
        "the bundled std.regex must not be compiled when the project supplies its own"
    );
}

#[test]
fn a_program_helper_named_like_a_std_dependency_stays_local() {
    // std.cli's object calls `vec_push`, which the runtime shim defines. A
    // program's own non-`pub` `vec_push` must not stand in for it, so it gets
    // internal linkage: never a global `T` symbol (a local one may be inlined
    // away entirely).
    let main = "import std.toml;\nimport std.cli;\n\nfn vec_push(a: i64, b: i64) -> i64 {\n    return a + b;\n}\n\nfn main() -> i64 {\n    let d: i64 = toml.toml_max_depth();\n    if d <= 0 {\n        return 1;\n    }\n    if cli.args_len(cli.args_push(cli.args_new(), \"\")) != 1 {\n        return 2;\n    }\n    return vec_push(3, 4);\n}\n";
    let Some(code) = build_and_run("std_substrate_dependency_name", &[("main.mind", main)]) else {
        return;
    };
    assert_eq!(code, 7);
    let obj = common::scratch_dir("std_substrate_dependency_name")
        .join("target")
        .join("obj")
        .join("main.o");
    let nm = Command::new("nm").arg(&obj).output().expect("run nm");
    let symbols = String::from_utf8_lossy(&nm.stdout);
    assert!(
        !symbols.lines().any(|l| l.ends_with(" T vec_push")),
        "the program's vec_push must not be a global symbol; nm:\n{symbols}"
    );
}

#[test]
fn emit_shared_links_the_substrate_archive() {
    let dir = common::scratch_dir("std_substrate_emit_shared");
    let src = dir.join("lib.mind");
    std::fs::write(
        &src,
        "import std.toml;\n\nfn toml_is_digit(c: i64) -> i64 {\n    return c;\n}\n\npub fn depth() -> i64 {\n    return toml.toml_max_depth() + toml_is_digit(0);\n}\n",
    )
    .expect("write source");
    let so = dir.join("lib.so");
    let out = Command::new(common::mindc_bin())
        .arg(&src)
        .arg("--emit-shared")
        .arg(&so)
        .output()
        .expect("run mindc --emit-shared");
    if !common::gate::compiled("std_substrate_emit_shared", &out) {
        return;
    }
    assert!(so.exists(), "the shared library must be written");
    assert!(
        !undefined_symbols(&so).contains(&"toml_max_depth".to_string()),
        "std.toml must be linked into the shared library, not left undefined"
    );
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .expect("read scratch dir")
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("__std_"))
        .map(|e| e.file_name())
        .collect();
    assert!(
        leftovers.is_empty(),
        "substrate objects must be built in a private directory, not next to the output: {leftovers:?}"
    );
}

#[test]
fn known_uncompilable_members_still_fail_with_their_diagnostic() {
    for (module, call, cause) in KNOWN_UNCOMPILABLE {
        assert!(
            SUBSTRATE_MODULES.contains(module),
            "{module} is listed as a known exception but is not a member"
        );
        let short = module.rsplit('.').next().unwrap_or(module);
        let dir = common::scratch_dir(&format!("std_substrate_known_{short}"));
        // A plain program first: on a host without the MLIR toolchain it is
        // routed through the capability gate, and this check is skipped.
        let probe = build(
            &dir,
            &[("main.mind", "fn main() -> i64 {\n    return 0;\n}\n")],
        );
        if !common::gate::compiled("std_substrate_known_uncompilable", &probe) {
            return;
        }
        let main = format!("import {module};\n\nfn main() -> i64 {{\n    return {call};\n}}\n");
        let out = build(&dir, &[("main.mind", &main)]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains(cause),
            "{module} now builds (or fails for another reason); remove it from \
             KNOWN_UNCOMPILABLE. status: {:?}, stderr: {stderr}",
            out.status.code()
        );
    }
}

/// The undefined dynamic symbols of a shared library (`nm -D --undefined-only`).
fn undefined_symbols(so: &Path) -> Vec<String> {
    let out = Command::new("nm")
        .args(["-D", "--undefined-only"])
        .arg(so)
        .output()
        .expect("run nm");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split_whitespace().last().map(str::to_string))
        .collect()
}

/// The dynamic symbol table of a shared library (`nm -D`).
fn dynamic_symbols(so: &Path) -> String {
    let out = Command::new("nm")
        .arg("-D")
        .arg(so)
        .output()
        .expect("run nm");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Build a manifest cdylib from `src/<name>` files with `[exports] c_abi`.
fn build_cdylib(
    target: &str,
    c_abi: &[&str],
    files: &[(&str, &str)],
) -> Option<std::path::PathBuf> {
    let root = common::scratch_dir(target);
    let _ = std::fs::remove_dir_all(root.join("src"));
    let exports: Vec<String> = c_abi.iter().map(|n| format!("\"{n}\"")).collect();
    std::fs::write(
        root.join("Mind.toml"),
        format!(
            "[package]\nname = \"lib\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\noutput = \"lib\"\n\n[targets.cpu]\nbackend = \"cpu\"\n\n[exports]\nc_abi = [{}]\n",
            exports.join(", ")
        ),
    )
    .expect("write Mind.toml");
    for (name, text) in files {
        let path = root.join("src").join(name);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("create src dir");
        std::fs::write(path, text).expect("write source");
    }
    let so = root.join("lib.so");
    let out = Command::new(common::mindc_bin())
        .current_dir(&root)
        .args([
            "build",
            "--backend",
            "mlir",
            "--emit",
            "cdylib",
            "--no-cache",
            "--out",
        ])
        .arg(&so)
        .output()
        .expect("run mindc build --emit cdylib");
    if !common::gate::compiled(target, &out) {
        return None;
    }
    Some(so)
}

#[test]
fn a_program_fn_named_like_a_libc_call_in_std_still_builds() {
    // std.fs declares libc `read(fd, buf, n)` in an `extern "C"` block. The
    // program's own one-argument `read` must not stand in for it while std.fs
    // is type-checked (it did, failing std.fs with E2005).
    let main = "import std.fs;\n\nfn read(a: i64) -> i64 {\n    return a + 1;\n}\n\nfn main() -> i64 {\n    return read(41);\n}\n";
    let Some(code) = build_and_run("std_substrate_libc_name", &[("main.mind", main)]) else {
        return;
    };
    assert_eq!(code, 42);
}

#[test]
fn a_c_abi_export_colliding_with_a_std_helper_stays_exported() {
    // `toml_is_digit` is listed in [exports] c_abi and also a private helper of the
    // linked std.toml: the program's export must stay global (std's yields).
    let main = "import std.toml;\n\nfn toml_is_digit(c: i64) -> i64 {\n    return c + 1000;\n}\n\npub fn go() -> i64 {\n    return toml.toml_max_depth() + toml_is_digit(0);\n}\n";
    let Some(so) = build_cdylib(
        "std_substrate_c_abi",
        &["toml_is_digit", "go"],
        &[("main.mind", main)],
    ) else {
        return;
    };
    assert!(
        dynamic_symbols(&so)
            .lines()
            .any(|l| l.ends_with(" T toml_is_digit")),
        "the c_abi export must stay a global symbol; nm -D:\n{}",
        dynamic_symbols(&so)
    );
}

#[test]
fn a_sibling_helper_named_like_a_std_dependency_stays_local_in_a_cdylib() {
    // std.cli calls the runtime's `vec_push`; a sibling module's own private
    // `vec_push` must not be exported in its place.
    let main = "import util;\nimport std.toml;\nimport std.cli;\n\npub fn go() -> i64 {\n    return util.u() + toml.toml_max_depth() + cli.args_len(cli.args_push(cli.args_new(), \"\"));\n}\n";
    let util = "fn vec_push(a: i64, b: i64) -> i64 {\n    return a + b;\n}\n\npub fn u() -> i64 {\n    return vec_push(1, 2);\n}\n";
    let Some(so) = build_cdylib(
        "std_substrate_cdylib_sibling",
        &["go"],
        &[("main.mind", main), ("util.mind", util)],
    ) else {
        return;
    };
    assert!(
        !dynamic_symbols(&so)
            .lines()
            .any(|l| l.ends_with(" T vec_push")),
        "the sibling's vec_push must not be a global definition; nm -D:\n{}",
        dynamic_symbols(&so)
    );
}

#[test]
fn a_project_std_copy_leaves_no_undefined_symbol_in_a_cdylib() {
    // The cdylib links siblings by import from the entry, so a project's own
    // `std/regex.mind` is not linked there; the bundled module must still be.
    let main = "import std.regex;\n\npub fn go() -> i64 {\n    return regex.rx_kind_match();\n}\n";
    let shadow = "pub fn rx_kind_match() -> i64 {\n    return 7;\n}\n";
    let Some(so) = build_cdylib(
        "std_substrate_cdylib_shadow",
        &["go"],
        &[("main.mind", main), ("std/regex.mind", shadow)],
    ) else {
        return;
    };
    assert!(
        !undefined_symbols(&so).contains(&"rx_kind_match".to_string()),
        "rx_kind_match must not be left undefined"
    );
}

#[test]
fn a_native_source_can_call_into_a_linked_std_module() {
    // A `native_sources` C object that calls a std.regex function: the std
    // archive must come after it on the link line, or that reference is left
    // undefined (an archive only serves objects before it).
    let dir = common::scratch_dir("std_substrate_native_source");
    std::fs::write(
        dir.join("Mind.toml"),
        "[package]\nname = \"sub\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\noutput = \"sub\"\ntarget = \"cpu\"\n\n[targets.cpu]\nbackend = \"cpu\"\nsources = [\"main.mind\"]\nnative_sources = [\"shim.c\"]\n",
    )
    .expect("write Mind.toml");
    std::fs::write(
        dir.join("main.mind"),
        "import std.regex;\n\nfn main() -> i64 {\n    return __mind_nerve_lut_exp_h();\n}\n",
    )
    .expect("write main.mind");
    std::fs::write(
        dir.join("shim.c"),
        "long rx_kind_char(void);\nlong __mind_nerve_lut_exp_h(void) { return rx_kind_char() + 40; }\n",
    )
    .expect("write shim.c");
    let out = Command::new(common::mindc_bin())
        .args(["build", "--backend", "mlir"])
        .current_dir(&dir)
        .output()
        .expect("run mindc build");
    if !common::gate::compiled("std_substrate_native_source", &out) {
        return;
    }
    let run = Command::new(dir.join("target").join("debug").join("sub"))
        .output()
        .expect("run the built executable");
    assert_eq!(run.status.code(), Some(42), "rx_kind_char() + 40");
}

/// Flat `mindc <entry> --emit-shared` of the project `files` (the first is the
/// entry); the shared library, or `None` when the build was routed through the
/// capability-skip gate.
fn emit_shared(target: &str, files: &[(&str, &str)]) -> Option<std::path::PathBuf> {
    emit_shared_with(target, files, &[])
}

/// [`emit_shared`] with `extra` command-line arguments.
fn emit_shared_with(
    target: &str,
    files: &[(&str, &str)],
    extra: &[&str],
) -> Option<std::path::PathBuf> {
    let dir = common::scratch_dir(target);
    write_project(&dir, files, "");
    let so = dir.join("lib.so");
    let out = Command::new(common::mindc_bin())
        .arg(dir.join(files[0].0))
        .arg("--emit-shared")
        .arg(&so)
        .args(extra)
        .output()
        .expect("run mindc --emit-shared");
    if !common::gate::compiled(target, &out) {
        return None;
    }
    assert!(so.exists(), "the shared library must be written");
    Some(so)
}

fn exports_text_symbol(so: &Path, name: &str) -> bool {
    dynamic_symbols(so)
        .lines()
        .any(|l| l.ends_with(&format!(" T {name}")))
}

#[test]
fn a_shared_library_keeps_a_fn_named_like_a_std_helper() {
    // std.toml has a private `toml_is_digit`, std.json a `pub fn push`. The
    // library's own non-`pub` fns of those names stay exported: std.toml's
    // helper is the one made internal, and std.json is never linked because
    // nothing calls into it.
    let cases = [
        (
            "std_substrate_shared_helper_unused",
            "import std.toml;\n\nfn toml_is_digit(c: i64) -> i64 {\n    return c + 1000;\n}\n\npub fn go() -> i64 {\n    return toml_is_digit(1);\n}\n",
            "toml_is_digit",
        ),
        (
            "std_substrate_shared_helper_used",
            "import std.toml;\n\nfn toml_is_digit(c: i64) -> i64 {\n    return c + 1000;\n}\n\npub fn go() -> i64 {\n    return toml.toml_max_depth() + toml_is_digit(1);\n}\n",
            "toml_is_digit",
        ),
        (
            "std_substrate_shared_pub_unused",
            "import std.json;\n\nfn push(c: i64) -> i64 {\n    return c * 2;\n}\n\npub fn go() -> i64 {\n    return push(5);\n}\n",
            "push",
        ),
    ];
    for (target, lib, name) in cases {
        let Some(so) = emit_shared(target, &[("lib.mind", lib)]) else {
            return;
        };
        assert!(
            exports_text_symbol(&so, name),
            "{target}: `{name}` must stay exported; nm -D:\n{}",
            dynamic_symbols(&so)
        );
    }
}

#[test]
fn a_native_source_can_call_a_program_fn_named_like_a_std_helper() {
    // The C object calls the program's private `toml_is_digit`; std.toml, imported
    // but unused, has a private helper of the same name.
    let dir = common::scratch_dir("std_substrate_native_calls_program");
    std::fs::write(
        dir.join("shim.c"),
        "long toml_is_digit(long);\nlong __mind_nerve_lut_exp_h(void) { return toml_is_digit(41); }\n",
    )
    .expect("write shim.c");
    let main = "import std.toml;\n\nfn toml_is_digit(c: i64) -> i64 {\n    return c + 1;\n}\n\nfn main() -> i64 {\n    return __mind_nerve_lut_exp_h();\n}\n";
    let out = build_with(
        &dir,
        &[("main.mind", main)],
        "native_sources = [\"shim.c\"]\n",
    );
    if !common::gate::compiled("std_substrate_native_calls_program", &out) {
        return;
    }
    let run = Command::new(dir.join("target").join("debug").join("sub"))
        .output()
        .expect("run the built executable");
    assert_eq!(run.status.code(), Some(42), "toml_is_digit(41)");
}

/// main imports `util` and std.sha256; `other.mind` is a declared source that
/// main never imports. It calls std.time (which cannot compile yet) and
/// defines its own private `helper`.
const LINKED_MAIN: &str = "import util;\nimport std.sha256;\n\nfn helper(x: i64) -> i64 {\n    return x + 7;\n}\n\npub fn go() -> i64 {\n    return helper(util.one());\n}\n";
const LINKED_UTIL: &str = "pub fn one() -> i64 {\n    return 1;\n}\n";
const UNLINKED_OTHER: &str = "import std.time;\n\nfn helper(x: i64) -> i64 {\n    return x;\n}\n\npub fn other() -> i64 {\n    return helper(now_ns());\n}\n";

#[test]
fn an_unlinked_project_source_does_not_join_a_shared_library() {
    // Neither its std imports nor its fn names concern the `.so`: the build
    // succeeds and the entry's `helper` stays exported.
    let Some(so) = emit_shared(
        "std_substrate_unlinked_flat",
        &[
            ("main.mind", LINKED_MAIN),
            ("util.mind", LINKED_UTIL),
            ("other.mind", UNLINKED_OTHER),
        ],
    ) else {
        return;
    };
    assert!(
        exports_text_symbol(&so, "helper"),
        "nm -D:\n{}",
        dynamic_symbols(&so)
    );
    let Some(so) = build_cdylib(
        "std_substrate_unlinked_cdylib",
        &["go"],
        &[
            ("main.mind", LINKED_MAIN),
            ("util.mind", LINKED_UTIL),
            ("other.mind", UNLINKED_OTHER),
        ],
    ) else {
        return;
    };
    assert!(
        exports_text_symbol(&so, "helper"),
        "nm -D:\n{}",
        dynamic_symbols(&so)
    );
}

#[test]
fn export_lists_do_not_keep_colliding_fns_global_in_an_executable() {
    // Three private `helper`s. An executable has no exported surface, so
    // neither `[exports] c_abi` nor `export { }` may keep one of them global:
    // all three get internal linkage and the program links.
    let a = "fn helper(x: i64) -> i64 {\n    return x + 1;\n}\n\npub fn fa(x: i64) -> i64 {\n    return helper(x);\n}\n";
    let b = "fn helper(x: i64) -> i64 {\n    return x * 10;\n}\n\npub fn fb(x: i64) -> i64 {\n    return helper(x);\n}\n";
    let main = "import a;\nimport b;\n\nfn helper(x: i64) -> i64 {\n    return x + 100;\n}\n\nfn main() -> i64 {\n    return helper(0) + a.fa(1) + b.fb(10);\n}\n";
    let listed_a = format!("export {{ helper, fa }}\n\n{a}");
    let mut cases: Vec<(&str, &str, &str)> = vec![("std_substrate_exe_export_list", &listed_a, "")];
    // `ffi-c-user` emits a `mind_fn_<name>_v1_invoke` C-ABI wrapper for each
    // `[exports] c_abi` name in every module that defines it, so three
    // `helper`s give three global wrappers whatever the fns' linkage; that
    // build can only export a name one module defines.
    if !cfg!(feature = "ffi-c-user") {
        cases.push((
            "std_substrate_exe_c_abi",
            a,
            "\n[exports]\nc_abi = [\"helper\"]\n",
        ));
    }
    for (target, a_src, tail) in cases {
        let dir = common::scratch_dir(target);
        let out = build_with(
            &dir,
            &[("main.mind", main), ("a.mind", a_src), ("b.mind", b)],
            tail,
        );
        if !common::gate::compiled(target, &out) {
            return;
        }
        let run = Command::new(dir.join("target").join("debug").join("sub"))
            .output()
            .expect("run the built executable");
        // 100 + (1 + 1) + 10 * 10
        assert_eq!(run.status.code(), Some(202), "{target}");
    }
}

/// The 7-line repro: a program that never imports std.posix keeps its own
/// `extern "C" close` (i32, libc's -1 on a bad fd).
#[test]
fn extern_close_repro_matches_base() {
    let main = "extern \"C\" { unsafe fn close(fd: i32) -> i32; }\nfn main() -> i64 { let fd: i64 = 0 - 1; let closed: i32 = close(fd as i32); if closed != 0 - 1 { return 1; } return 0; }\n";
    let Some(code) = build_and_run("std_posix_extern_close_repro", &[("main.mind", main)]) else {
        return;
    };
    assert_eq!(code, 0, "libc close(-1) returns -1");
}

/// An extern whose name is also a std.posix wrapper must still be the
/// program's declaration. umask is the verifier's A/B name.
#[test]
fn extern_umask_is_not_shadowed_by_std_posix() {
    let main = "extern \"C\" { unsafe fn umask(mask: i32) -> i32; }\nfn main() -> i64 {\n    let old: i32 = umask(0);\n    let restored: i32 = umask(old);\n    if restored != 0 {\n        return 1;\n    }\n    return 0;\n}\n";
    let Some(code) = build_and_run("std_posix_extern_umask", &[("main.mind", main)]) else {
        return;
    };
    assert_eq!(
        code, 0,
        "the second umask restores the mask saved by the first"
    );
}

/// Importing std.posix and still declaring extern close must not E2004.
/// The declared close(-1) is libc's -1.
#[test]
fn extern_close_wins_beside_std_posix_import() {
    let main = "import std.posix;\nextern \"C\" { unsafe fn close(fd: i32) -> i32; }\nfn main() -> i64 { let fd: i64 = 0 - 1; let closed: i32 = close(fd as i32); if closed != 0 - 1 { return 1; } return 0; }\n";
    let Some(code) = build_and_run("std_posix_extern_close_with_import", &[("main.mind", main)])
    else {
        return;
    };
    assert_eq!(code, 0, "local extern close wins over the imported wrapper");
}

/// Importing the wrapper calls std.posix, which returns -errno (-EBADF),
/// not libc's -1.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn import_std_posix_close_returns_raw_errno() {
    let main = "import std.posix;\nfn main() -> i64 {\n    if close(0 - 1) != 0 - 9 {\n        return 1;\n    }\n    return 0;\n}\n";
    let Some(code) = build_and_run("std_posix_import_close", &[("main.mind", main)]) else {
        return;
    };
    assert_eq!(code, 0, "imported close(-1) returns -EBADF");
}

/// A file that does import std.posix can call the wrapper.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn import_std_posix_getuid_is_callable() {
    let main = "import std.posix;\nfn main() -> i64 {\n    let a: i64 = getuid();\n    let b: i64 = getuid();\n    if a != b {\n        return 1;\n    }\n    if a < 0 {\n        return 2;\n    }\n    return 0;\n}\n";
    let Some(code) = build_and_run("std_posix_import_getuid", &[("main.mind", main)]) else {
        return;
    };
    assert_eq!(code, 0, "imported getuid returns a stable non-negative uid");
}

/// std.iouring declares open with the three parameters std.fs uses and must keep compiling.
#[test]
fn import_std_iouring_compiles() {
    let main = "import std.iouring;\nfn main() -> i64 { return 0; }\n";
    let Some(code) = build_and_run("std_posix_import_iouring", &[("main.mind", main)]) else {
        return;
    };
    assert_eq!(code, 0);
}

/// A program that CALLS the affinity names of `std.iouring` links and runs on
/// every emit route. The forwards call `cpu_affinity_*` by bare symbol, so
/// `std.cpu_affinity` must be in the link closure of whatever imports them.
#[cfg(target_os = "linux")]
mod iouring_affinity {
    use super::*;

    /// Answers 0 when every per-core read agrees with the mask and the mask
    /// is `want`, the kernel's own report of the allowed CPUs.
    fn probe(want: u64) -> String {
        format!(
            "import std.iouring;\n\npub fn go() -> i64 {{\n    let m: i64 = io_reactor_affinity_mask();\n    let mut c: i64 = 0;\n    while c < 64 {{\n        let h: i64 = io_reactor_affinity_has(c);\n        let b: i64 = (m >> c) & 1;\n        if h < 0 {{\n            return 1;\n        }}\n        if b != h {{\n            return 2;\n        }}\n        c = c + 1;\n    }}\n    if (m & 4294967295) != {} {{\n        return 3;\n    }}\n    if ((m >> 32) & 4294967295) != {} {{\n        return 4;\n    }}\n    return 0;\n}}\n",
            want & 0xffff_ffff,
            want >> 32
        )
    }

    /// The low 64 bits of the allowed-CPU mask that the kernel reports to a
    /// child of this thread, read by an independent client of the same call.
    fn allowed_low64() -> u64 {
        let py = "import os; print(sum(1 << c for c in os.sched_getaffinity(0) if c < 64))";
        let out = Command::new("python3").args(["-c", py]).output();
        let out = out.expect("run python3");
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse()
            .expect("python3 must print the mask")
    }

    /// Load `so` with every symbol bound at once, so an undefined
    /// `cpu_affinity_*` fails here, and return what `go()` answers.
    fn call_go(so: &Path) -> i64 {
        use libloading::os::unix::{Library, RTLD_NOW};
        let lib = unsafe { Library::open(Some(so), RTLD_NOW) }.expect("load the library");
        let go: libloading::os::unix::Symbol<unsafe extern "C" fn() -> i64> =
            unsafe { lib.get(b"go\0") }.expect("resolve go");
        unsafe { go() }
    }

    fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
        match (p.downcast_ref::<String>(), p.downcast_ref::<&str>()) {
            (Some(s), _) => s.clone(),
            (_, Some(s)) => s.to_string(),
            _ => "panic".into(),
        }
    }

    #[test]
    fn iouring_affinity_call_links_and_runs_on_every_route() {
        let lib = probe(allowed_low64());
        let exe = format!("{lib}\nfn main() -> i64 {{\n    return go();\n}}\n");
        // The program reads the CPU mask, a World read: the flat build is refused
        // without the flag (asserted here) and built with it (the route below).
        let flat = |flags: &[&str]| {
            emit_shared_with("iouring_affinity_flat", &[("lib.mind", &lib)], flags)
        };
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| flat(&[])));
        let text = refused.err().map_or_else(String::new, |p| panic_text(&*p));
        assert!(text.contains("error[determinism]"), "not refused: {text}");
        let run = |route: &str| -> Option<i64> {
            let so = match route {
                "executable" => {
                    let files = [("main.mind", exe.as_str())];
                    return build_and_run("iouring_affinity_exe", &files).map(i64::from);
                }
                "cdylib" => build_cdylib("iouring_affinity_so", &["go"], &[("main.mind", &lib)]),
                _ => flat(&["--allow-nondeterministic"]),
            };
            so.map(|so| call_go(&so))
        };
        let mut failures = Vec::new();
        for route in ["executable", "cdylib", "flat shared library"] {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(route))) {
                Ok(Some(0) | None) => {}
                Ok(Some(code)) => failures.push(format!("{route}: the probe answered {code}")),
                Err(p) => failures.push(format!("{route}: {}", panic_text(&*p))),
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn qualified_posix_call_keeps_its_owner_beside_local_extern() {
    for (index, qualifier) in ["posix.close", "px.close", "std.posix.close", "posix::close"]
        .iter()
        .enumerate()
    {
        let main = format!(
            "import std.posix as px;\nextern \"C\" {{ unsafe fn close(fd: i32) -> i32; }}\nfn main() -> i64 {{\n    if {qualifier}(0 - 1) != 0 - 9 {{ return 1; }}\n    if close((0 - 1) as i32) != 0 - 1 {{ return 2; }}\n    return 0;\n}}\n"
        );
        let Some(code) = build_and_run(
            &format!("std_posix_qualified_extern_{index}"),
            &[("main.mind", &main)],
        ) else {
            return;
        };
        assert_eq!(
            code, 0,
            "qualified {qualifier} uses std.posix; bare close uses libc"
        );
    }
}
