// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `cfg.size` where `cfg` is a local and an imported module: refused where both may have the
//! member; a local without it leaves the module's, and a member the module lacks is the local's.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, require_mindc, scratch_dir, scratch_src_in};

use std::path::{Path, PathBuf};
use std::process::Command;

const TARGET: &str = "local_beside_module";
const SAID: &str = "hides the import";
/// The check accepts and the build refuses the `print` of the value.
const UNPRINTED: &str = "lower.print_operand";
#[path = "local_beside_module/local.rs"]
mod local;
use local::LOCAL;

/// One program: its name, the value that it prints or `None` for a refusal, the module's file, the
/// module's text and `main.mind`.
type Row<'a> = (&'a str, Option<&'a str>, &'a str, &'a str, &'a str);

const M0: &str =
    "pub const size: i64 = 7;\npub const len: i64 = 100;\npub fn z() -> i64 { return 40; }\n";
const M1: &str = "const size: i64 = 7;\npub fn z() -> i64 { return 0; }\n";
const M2: &str = "pub fn z() -> i64 { return 0; }\n";
const M3: &str = "pub fn size() -> i64 { return 40; }\n";
const M4: &str = "pub struct size { a: i64 }\npub fn z() -> i64 { return 0; }\n";
const M5: &str = "pub fn len() -> i64 { return 100; }\n";

const REFUSED: [Row; 23] = [
    (
        "store_only",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn rd(z: Z) -> i64 { return z.size; }\nfn score() -> i64 {\nlet mut cfg = Z { size: 6 };\ncfg.size = 9;\nreturn rd(cfg);\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "let_read",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet cfg = Z { size: 6 };\nreturn cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "mut_store",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet mut cfg = Z { size: 6 };\ncfg.size = 9;\nreturn cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "compound",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet mut cfg = Z { size: 6 };\ncfg.size += 2;\nreturn cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "annot",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet cfg: Z = Z { size: 6 };\nreturn cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "param",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn g(cfg: Z) -> i64 { return cfg.size; }\nfn main() -> i64 {\n print(g(Z { size: 6 }));\n return 0;\n}\n",
    ),
    (
        "from_call",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn mk() -> Z { return Z { size: 6 }; }\nfn score() -> i64 { let cfg = mk(); return cfg.size; }\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "copy",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet a = Z { size: 6 };\nlet cfg = a;\nreturn cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "tuple",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet (cfg, b) = (Z { size: 6 }, 1);\nreturn cfg.size + b;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "closure_cap",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet cfg = Z { size: 6 };\nlet k = |cfg; x: i64| -> i64 { cfg.size + x };\nreturn k(1);\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "match_name",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nenum O { S(Z), N }\nfn score() -> i64 { let o = O.S(Z { size: 6 }); return match o { O.S(cfg) => cfg.size, O.N => 0, }; }\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "for_each",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet xs = [Z { size: 1 }, Z { size: 2 }];\nlet mut r: i64 = 0;\nfor cfg in xs {\n r = r * 10 + cfg.size;\n}\nreturn r;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "arg_cmp",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn id(a: i64) -> i64 { return a; }\nfn score() -> i64 { let cfg = Z { size: 6 }; if cfg.size == 6 { return id(cfg.size) * 10 + cfg.size; }\n return 0; }\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "in_while",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet cfg = Z { size: 6 };\nlet mut i: i64 = 0;\nlet mut r: i64 = 0;\nwhile i < 2 {\n r = r + cfg.size;\n i = i + 1;\n}\nreturn r;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "private",
        None,
        "cfg",
        M1,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet cfg = Z { size: 6 };\nreturn cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "mod_fn",
        None,
        "cfg",
        M3,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet cfg = Z { size: 6 };\nreturn cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "mod_type",
        None,
        "cfg",
        M4,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet cfg = Z { size: 6 };\nreturn cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "longer",
        None,
        "a/cfg",
        M0,
        "import a.cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet cfg = Z { size: 6 };\nreturn cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "arr_len",
        None,
        "cfg",
        M5,
        "import cfg;\nfn score() -> i64 {\nlet cfg = [1, 2];\nreturn cfg.len();\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "arr_lenf",
        None,
        "cfg",
        M0,
        "import cfg;\nfn score() -> i64 {\nlet cfg = [1, 2];\nreturn cfg.len;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "arr_param",
        None,
        "cfg",
        M5,
        "import cfg;\nfn g(cfg: [i64; 2]) -> i64 { return cfg.len(); }\nfn score() -> i64 { let a: [i64; 2] = [1, 2]; return g(a); }\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "str_len",
        None,
        "cfg",
        M5,
        "import cfg;\nfn score() -> i64 {\nlet cfg = \"abc\";\nreturn cfg.len();\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "out_block",
        None,
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet mut r: i64 = 0;\nif r == 0 {\n let cfg = Z { size: 6 };\n r = cfg.size;\n}\nreturn r * 10 + cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
];

const KEPT: [Row; 13] = [
    (
        "num",
        Some("10"),
        "cfg",
        M0,
        "import cfg;\nfn score() -> i64 {\nlet cfg: i64 = 3;\nreturn cfg + cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "num_noann",
        Some("10"),
        "cfg",
        M0,
        "import cfg;\nfn score() -> i64 {\nlet cfg = 3;\nreturn cfg + cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "num_param",
        Some("10"),
        "cfg",
        M0,
        "import cfg;\nfn g(cfg: i64) -> i64 { return cfg + cfg.size; }\nfn main() -> i64 {\n print(g(3));\n return 0;\n}\n",
    ),
    (
        "num_loop",
        Some("24"),
        "cfg",
        M0,
        "import cfg;\nfn score() -> i64 {\nlet mut r: i64 = 0;\nfor cfg in 0..3 {\n r = r + cfg + cfg.size;\n}\nreturn r;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "num_call",
        Some("10"),
        "cfg",
        M0,
        "import cfg;\nfn mk() -> i64 { return 3; }\nfn score() -> i64 { let cfg = mk(); return cfg + cfg.size; }\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "other_call",
        Some("40"),
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet cfg = Z { size: 6 };\nreturn cfg.z();\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "arr_const",
        Some("8"),
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet cfg = [1, 2];\nreturn cfg[0] + cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "out_fn",
        Some("7"),
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn g(cfg: Z) -> i64 { return 0; }\nfn score() -> i64 { return cfg.size; }\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "before",
        Some("7"),
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet a = cfg.size;\nlet cfg = Z { size: 6 };\nreturn a;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "own_value",
        Some("7"),
        "cfg",
        M0,
        "import cfg;\nfn score() -> i64 {\nlet cfg = cfg.size;\nreturn cfg;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "no_field",
        Some("7"),
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nstruct Y { other: i64 }\nfn score() -> i64 {\nlet cfg = Y { other: 3 };\nreturn cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "out_scope",
        Some("17"),
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet mut r: i64 = 0;\nif r == 0 {\n let cfg = Z { size: 6 };\n r = 1;\n}\nreturn r * 10 + cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "num_name",
        Some("10"),
        "cfg",
        M0,
        "import cfg;\nenum O { S(i64), N }\nfn score() -> i64 {\nlet o = O.S(3);\nreturn match o { O.S(cfg) => cfg + cfg.size, O.N => 0, };\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
];

fn project(name: &str, path: &str, module: &str, main: &str) -> PathBuf {
    let dir = scratch_dir(TARGET).join(name);
    for folder in ["src/a", "tests"] {
        std::fs::create_dir_all(dir.join(folder)).expect("create the project");
    }
    let manifest =
        "[package]\nname = \"named\"\nversion = \"0.1.0\"\n\n[build]\nbackend = \"mlir\"\n";
    scratch_src_in(&dir, "Mind.toml", manifest);
    scratch_src_in(&dir, &format!("src/{path}.mind"), module);
    scratch_src_in(&dir, "src/main.mind", main);
    dir
}

/// The status and the text of one command.
fn mindc(dir: &Path, args: &[&str]) -> (Option<i32>, String) {
    let mut command = Command::new(require_mindc());
    let out = command.current_dir(dir).args(args).output();
    let out = out.expect("start mindc");
    let (said, errors) = (out.stdout, out.stderr);
    let text = String::from_utf8_lossy(&said).into_owned() + &String::from_utf8_lossy(&errors);
    (out.status.code(), text)
}

fn judge(rows: &[Row]) {
    let mut failed = Vec::new();
    for (name, want, path, module, main) in rows {
        let dir = project(name, path, module, main);
        for args in [&["check", "--no-fmt", "--no-lint"][..], &["run"]] {
            let (status, said) = mindc(&dir, args);
            if gate::is_capability_gap(&said) {
                return gate::skipped(TARGET, "no MLIR tools");
            }
            let right = match want {
                Some(UNPRINTED) if args[0] == "run" => {
                    status == Some(1) && said.contains(UNPRINTED)
                }
                Some(value) => {
                    let printed = args[0] != "run" || said.lines().any(|line| line == *value);
                    status == Some(0) && printed
                }
                None => status == Some(1) && said.contains("E2730") && said.contains(SAID),
            };
            if !right {
                failed.push(format!(
                    "{name}: {args:?}: want {want:?}, got {status:?} {said}"
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn a_local_that_may_have_the_member_is_refused() {
    judge(&REFUSED);
}

#[test]
fn an_accepted_program_prints_the_value_of_its_reading() {
    judge(&KEPT);
    judge(&LOCAL);
}

/// `mindc test` asks the same question as the check and the build.
#[test]
fn the_test_runner_refuses_it_too() {
    let main = "import cfg;\nstruct Z { size: i64 }\n#[test]\nfn t() -> i64 {\n let cfg = Z { size: 6 };\n return cfg.size - 7;\n}\n";
    let dir = project("test_runner", "cfg", M0, main);
    let (status, said) = mindc(&dir, &["test", "src/main.mind"]);
    if gate::is_capability_gap(&said) {
        return gate::skipped(TARGET, "no MLIR tools");
    }
    assert!(
        status != Some(0) && said.contains(SAID),
        "{status:?} {said}"
    );
}
