// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A shared library is made of the same modules as the executable of its project, or the build
//! stops with a name. A C file that it leaves out is named.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test project_library_parts_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::{gate, require_mindc, scratch_dir};
use libloading::Library;

const APP: &str = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n\
                   [build]\nentry = \"src/main.mind\"\n\n[exports]\nc_abi = [\"run\"]\n";
const VEC: &str = include_str!("../std/vec.mind");

/// The files of one case in a folder of its own. The project is in `app`.
fn case(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = scratch_dir("project_library_parts").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("app/.git")).expect("project boundary");
    for (path, text) in files {
        let path = dir.join(path);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
        std::fs::write(path, text).expect("write");
    }
    dir.join("app")
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    Command::new(require_mindc())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mindc")
}

fn said(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// The build of `emit` to `file` in `dir`.
fn build(dir: &Path, emit: &str, file: &str) -> Output {
    let out = format!("--out={}", dir.join(file).display());
    let emit = format!("--emit={emit}");
    mindc(
        dir,
        &["build", "--backend", "mlir", "--no-cache", &emit, &out],
    )
}

/// The exit status of the executable. `None` when nothing was compiled.
fn exit_of(dir: &Path, label: &str) -> Option<i32> {
    let built = build(dir, "binary", "p.bin");
    if !gate::compiled(&format!("project_library_parts::{label}"), &built) {
        return None;
    }
    assert!(built.status.success(), "{}", said(&built));
    Command::new(dir.join("p.bin"))
        .status()
        .expect("run")
        .code()
}

/// `run(x)` of the shared library. `None` when nothing was compiled.
fn library_gives(dir: &Path, label: &str, x: i64) -> Option<i64> {
    let built = build(dir, "cdylib", "p.so");
    if !gate::compiled(&format!("project_library_parts::{label}"), &built) {
        return None;
    }
    assert!(built.status.success(), "{}", said(&built));
    // SAFETY: the library was just built from the sources of this test, and `run` is its
    // export of the type `i64 -> i64`.
    unsafe {
        let lib = Library::new(dir.join("p.so")).expect("load the library");
        let run = lib
            .get::<unsafe extern "C" fn(i64) -> i64>(b"run")
            .expect("run");
        Some(run(x))
    }
}

const OWN_REGEX: &str = "pub fn rx_kind_match() -> i64 {\n    return 7;\n}\n";

#[test]
fn a_std_module_of_the_project_is_in_the_shared_library() {
    let main = "import std.regex;\nimport lib_a;\n\npub fn run(x: i64) -> i64 {\n    \
                return regex.rx_kind_match() * 10 + lib_a.k() + x;\n}\n\n\
                fn main() -> i64 {\n    return run(0);\n}\n";
    let other = "import std.regex;\n\npub fn k() -> i64 {\n    return rx_kind_match();\n}\n";
    let dir = case(
        "own_regex",
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", main),
            ("app/src/lib_a.mind", other),
            ("app/src/std/regex.mind", OWN_REGEX),
        ],
    );
    if let Some(code) = exit_of(&dir, "own_regex") {
        assert_eq!(code, 77);
    }
    if let Some(value) = library_gives(&dir, "own_regex_library", 1) {
        assert_eq!(value, 78);
    }
}

const PUSHES: &str = "import std.vec;\n\npub fn run(x: i64) -> i64 {\n    \
                      let mut v = vec_new();\n    v.push(1);\n    v.push(2);\n    \
                      return v.len() + x;\n}\n\nfn main() -> i64 {\n    return run(5);\n}\n";

#[test]
fn a_copy_of_std_vec_that_differs_in_a_comment_changes_nothing() {
    let copy = format!("// a local copy\n{VEC}");
    let dir = case(
        "vec_copy",
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", PUSHES),
            ("app/src/std/vec.mind", &copy),
        ],
    );
    if let Some(code) = exit_of(&dir, "vec_copy") {
        assert_eq!(code, 7);
    }
    if let Some(value) = library_gives(&dir, "vec_copy_library", 5) {
        assert_eq!(value, 7);
    }
}

#[test]
fn a_changed_std_vec_takes_the_place_only_without_growth_in_place() {
    let copy = format!("{VEC}\npub fn vec_seven() -> i64 {{\n    return 7;\n}}\n");
    let main = "import std.vec;\n\npub fn run(x: i64) -> i64 {\n    let mut v = vec_new();\n    \
                v = vec_push(v, 2);\n    return vec_get(v, 0) + vec_seven() + x;\n}\n\n\
                fn main() -> i64 {\n    return run(0);\n}\n";
    let dir = case(
        "vec_more",
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", main),
            ("app/src/std/vec.mind", &copy),
        ],
    );
    if let Some(code) = exit_of(&dir, "vec_more") {
        assert_eq!(code, 9);
    }

    // 0.10.6 does not build this program: E2003 on `vec_seven`.
    let grows = main.replace("v = vec_push(v, 2);", "v.push(2);");
    let dir = case(
        "vec_more_grows",
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", &grows),
            ("app/src/std/vec.mind", &copy),
        ],
    );
    let built = build(&dir, "binary", "p.bin");
    assert!(!built.status.success(), "{}", said(&built));
    assert!(
        said(&built).contains("scope.std_growth_in_place"),
        "{}",
        said(&built)
    );
    assert!(!dir.join("p.bin").exists());
}

#[test]
fn growth_in_place_keeps_the_bundled_module_when_the_program_builds_with_it() {
    // 0.10.6 gives 1.
    let copy = VEC.replacen("    v.len\n}", "    v.len + 100\n}", 1);
    assert_ne!(copy, VEC);
    let main = "import std.vec;\n\npub fn run(x: i64) -> i64 {\n    let mut v = vec_new();\n    \
                v.push(2);\n    return vec_len(v) + x;\n}\n\nfn main() -> i64 {\n    \
                return run(0);\n}\n";
    let dir = case(
        "vec_len_grows",
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", main),
            ("app/src/std/vec.mind", &copy),
        ],
    );
    if let Some(code) = exit_of(&dir, "vec_len_grows") {
        assert_eq!(code, 1);
    }
}

#[test]
fn a_c_file_that_is_left_out_of_a_shared_library_is_named() {
    // 0.10.6 builds this library; `run(5)` is 10.
    let manifest = format!(
        "{APP}\n[targets.cpu]\nbackend = \"cpu\"\nnative_sources = [\"w.c\", \"host.c\"]\n"
    );
    let main = "pub fn run(x: i64) -> i64 {\n    return x * 2;\n}\n\n\
                fn main() -> i64 {\n    return run(1);\n}\n";
    let dir = case(
        "c_left_out",
        &[
            ("app/Mind.toml", &manifest),
            ("app/src/main.mind", main),
            (
                "app/w.c",
                "long run(long);\nlong wrap(long x) { return run(x) + 1; }\n",
            ),
            (
                "app/host.c",
                "#include \"host_config.h\"\nint main(void) { return HOST_ARG; }\n",
            ),
        ],
    );
    if let Some(value) = library_gives(&dir, "c_left_out", 5) {
        assert_eq!(value, 10);
        let text = said(&build(&dir, "cdylib", "p.so"));
        assert!(
            text.contains("note[build]") && text.contains("w.c, host.c"),
            "{text}"
        );
    }
}

/// The files of a program whose second file has the export list `{ <name>, m }`.
fn given_on(label: &str, name: &str) -> PathBuf {
    let mid = format!(
        "export {{ {name}, m }}\n\nimport low;\n\n\
         fn m(x: i64) -> i64 {{\n    return low.g(x);\n}}\n"
    );
    let main = "import mid;\n\npub fn run(x: i64) -> i64 {\n    return mid.m(x) + 1;\n}\n\n\
                fn main() -> i64 {\n    return run(3);\n}\n";
    let low = "pub fn g(x: i64) -> i64 {\n    return x * 2;\n}\n";
    case(
        label,
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", main),
            ("app/src/mid.mind", &mid),
            ("app/src/low.mind", low),
        ],
    )
}

#[test]
fn a_second_file_gives_on_a_function_of_an_import() {
    let dir = given_on("given_on", "g");
    if let Some(code) = exit_of(&dir, "given_on") {
        assert_eq!(code, 7);
    }
    if let Some(value) = library_gives(&dir, "given_on_library", 3) {
        assert_eq!(value, 7);
    }
}

/// Only the wrappers of the C interface ask for each name of the list.
#[cfg(feature = "ffi-c-user")]
#[test]
fn a_name_that_nobody_has_gets_no_wrapper_in_a_second_file() {
    let dir = given_on("given_on_nothing", "nothing");
    for (emit, file) in [("binary", "p.bin"), ("cdylib", "p.so")] {
        let built = build(&dir, emit, file);
        if gate::is_capability_gap(&said(&built)) {
            return gate::skipped("project_library_parts::given_on_nothing", "no MLIR tools");
        }
        let text = said(&built);
        let refusal = "export `nothing` does not name a lowered function";
        assert!(
            !built.status.success() && text.contains(refusal),
            "{emit}: {text}"
        );
    }
}

/// A declaration of `N` and the body of the function that is listed beside it.
#[cfg(feature = "ffi-c-user")]
type Lister = (&'static str, &'static str);

#[cfg(feature = "ffi-c-user")]
const NUMBER: Lister = ("type N = i64;", "let n: N = 5; return n;");

/// The program whose files `left` and `right` have the export lists `{ N, left }` and `{ N, right }`.
#[cfg(feature = "ffi-c-user")]
fn both_list(label: &str, left: Lister, right: Lister) -> PathBuf {
    let file = |function: &str, (declared, body): Lister| {
        format!("export {{ N, {function} }}\n{declared}\nfn {function}() -> i64 {{ {body} }}\n")
    };
    let main = "import left;\nimport right;\n\npub fn run(x: i64) -> i64 {\n    \
                return left.left() * 1000 + right.right() + x;\n}\n\nfn main() -> i64 {\n    \
                return run(0) / 1000;\n}\n";
    case(
        label,
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", main),
            ("app/src/left.mind", &file("left", left)),
            ("app/src/right.mind", &file("right", right)),
        ],
    )
}

/// Each row is `label`, the two files and `run(0)`. Each function of a list has a wrapper, which
/// gives ENOSYS, and `N` has none.
#[cfg(feature = "ffi-c-user")]
fn has_no_wrapper(rows: &[(&str, Lister, Lister, i64)]) {
    type Wrapper = unsafe extern "C" fn(*const u8, usize, *mut u8, usize) -> i32;
    let mut wrong = Vec::new();
    for (label, left, right, want) in rows {
        let dir = both_list(label, *left, *right);
        let built = build(&dir, "cdylib", "p.so");
        if gate::is_capability_gap(&said(&built)) {
            return gate::skipped(&format!("project_library_parts::{label}"), "no MLIR tools");
        }
        if !built.status.success() {
            wrong.push(format!("{label}: {}", said(&built)));
            continue;
        }
        // SAFETY: the library was just built from the sources of this test. `run` is its export of
        // the type `i64 -> i64`, and a wrapper reads none of its arguments.
        let found = unsafe {
            let lib = Library::new(dir.join("p.so")).expect("load the library");
            let run = lib.get::<unsafe extern "C" fn(i64) -> i64>(b"run");
            let of = |name: &str| {
                let wrapper = lib.get::<Wrapper>(format!("mind_fn_{name}_v1_invoke").as_bytes());
                let call = |f: libloading::Symbol<Wrapper>| {
                    f(std::ptr::null(), 0, std::ptr::null_mut(), 0)
                };
                wrapper.ok().map(call)
            };
            (run.expect("run")(0), of("N"), of("left"), of("right"))
        };
        if found != (*want, None, Some(38), Some(38)) {
            wrong.push(format!("{label}: {found:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Where another file has a type of its name, the compiler gives an alias of a number, a `bool` or a
/// text its full name. The list keeps the short one.
#[cfg(feature = "ffi-c-user")]
#[test]
fn an_alias_of_a_list_has_no_wrapper() {
    let small = ("type N = i8;", "let n: N = 100; return n as i64;");
    let truth = (
        "type N = bool;",
        "let n: N = true; if n { return 3; } return 4;",
    );
    let text = ("type N = string;", "let n: N = \"abc\"; return n.len();");
    let float = (
        "type N = f64;",
        "let n: N = 2.5; if n > 2.0 { return 3; } return 4;",
    );
    let of_alias = (
        "type M = i32;\ntype N = M;",
        "let n: N = 7; return n as i64;",
    );
    let of_record = (
        "struct P { x: i64 }\ntype N = P;",
        "let n: N = P { x: 6 }; return n.x;",
    );
    let in_block = ("module inner {\n    type N = i32;\n}", "return 4;");
    let sum = (
        "enum N { A, B }",
        "let n: N = N::B; match n { N::A => 1, N::B => 2 }",
    );
    let record = ("struct N { x: i64 }", "let n: N = N { x: 8 }; return n.x;");
    has_no_wrapper(&[
        ("alias_same", NUMBER, NUMBER, 5005),
        ("alias_small", small, NUMBER, 100_005),
        ("alias_truth", truth, NUMBER, 3005),
        ("alias_text", text, NUMBER, 3005),
        ("alias_float", float, NUMBER, 3005),
        ("alias_of_alias", of_alias, NUMBER, 7005),
        ("alias_of_record", of_record, NUMBER, 6005),
        ("alias_in_block", in_block, NUMBER, 4005),
        ("alias_beside_enum", NUMBER, sum, 5002),
        ("alias_beside_record", NUMBER, record, 5008),
    ]);
    let dir = both_list("alias_binary", NUMBER, small);
    if let Some(code) = exit_of(&dir, "alias_binary") {
        assert_eq!(code, 5);
    }
}

#[cfg(feature = "ffi-c-user")]
#[test]
fn a_record_of_a_list_has_no_wrapper() {
    let record = ("struct N { x: i64 }", "let n: N = N { x: 8 }; return n.x;");
    let other = (
        "struct N { y: i64, x: i64 }",
        "let n: N = N { y: 1, x: 7 }; return n.x;",
    );
    has_no_wrapper(&[
        ("record_same", record, record, 8008),
        ("record_other", other, record, 7008),
    ]);
}

#[cfg(feature = "ffi-c-user")]
#[test]
fn an_enum_of_a_list_has_no_wrapper() {
    let plain = (
        "enum N { A, B }",
        "let n: N = N::B; match n { N::A => 1, N::B => 2 }",
    );
    let payload = (
        "enum N { Up(i64), Down }",
        "let n: N = N::Up(4); match n { N::Up(v) => v, N::Down => 1 }",
    );
    has_no_wrapper(&[
        ("enum_same", plain, plain, 2002),
        ("enum_payload", payload, plain, 4002),
    ]);
}

#[cfg(feature = "ffi-c-user")]
#[test]
fn a_constant_of_a_list_has_no_wrapper() {
    let number = ("const N: i64 = 7;", "return N;");
    let small = ("const N: u8 = 200;", "return N as i64;");
    let array = ("const N: [i64; 2] = [3, 4];", "return N[1];");
    has_no_wrapper(&[
        ("const_same", number, number, 7007),
        ("const_small", small, number, 200_007),
        ("const_array", array, number, 4007),
        ("const_beside_alias", number, NUMBER, 7005),
    ]);
}

/// The bytes of an `extern const` come from no source, so such a file has no library: the refusal
/// says that, and nothing of the list.
#[cfg(feature = "ffi-c-user")]
#[test]
fn an_extern_const_of_a_list_is_refused_for_its_bytes() {
    let dir = both_list(
        "extern_const",
        ("extern const N: [i64; 4];", "return 1;"),
        NUMBER,
    );
    let built = build(&dir, "cdylib", "p.so");
    if gate::is_capability_gap(&said(&built)) {
        return gate::skipped("project_library_parts::extern_const", "no MLIR tools");
    }
    let text = said(&built);
    assert!(
        !built.status.success()
            && text.contains("`extern const N` requires a wired data source")
            && !text.contains("does not name a lowered function"),
        "{text}"
    );
}

/// A function has its wrapper where another file has an alias of its name, and a name that nobody
/// declares is refused beside such an alias.
#[cfg(feature = "ffi-c-user")]
#[test]
fn a_list_beside_an_alias_keeps_its_other_names() {
    let function = ("fn N() -> i64 { return 9; }", "return N();");
    let dir = both_list("function_beside_alias", NUMBER, function);
    let built = build(&dir, "cdylib", "p.so");
    if gate::is_capability_gap(&said(&built)) {
        return gate::skipped(
            "project_library_parts::function_beside_alias",
            "no MLIR tools",
        );
    }
    assert!(built.status.success(), "{}", said(&built));
    // SAFETY: the library was just built from the sources of this test; nothing is called.
    let lib = unsafe { Library::new(dir.join("p.so")).expect("load the library") };
    // SAFETY: as above.
    assert!(unsafe { lib.get::<*const u8>(b"mind_fn_N_v1_invoke") }.is_ok());

    let nobody = ("export { nothing }\ntype N = i64;", "return 1;");
    let dir = both_list("nothing_beside_alias", nobody, NUMBER);
    let text = said(&build(&dir, "cdylib", "p.so"));
    let refusal = "export `nothing` does not name a lowered function";
    assert!(
        text.contains(refusal) && !text.contains("export `N`"),
        "{text}"
    );
}
