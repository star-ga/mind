// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The name of a program wins over each name of std that the program does not import, on both back
//! ends, and a std body keeps its own names. The names come from the texts of the seed modules, so
//! a new function of std is in the test with the commit that adds it.

#![cfg(all(
    feature = "std-surface",
    feature = "mlir-build",
    feature = "cross-module-imports",
    target_os = "linux",
    target_arch = "x86_64"
))]

use libmind::ast::Node;
use std::path::Path;
use std::process::{Command, Output};

const BACK_ENDS: [&str; 2] = ["native", "mlir"];

fn read(rel: &str) -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)).expect(rel)
}

/// The module and the items of each seed module of the std manifest.
fn seed_modules() -> Vec<(String, Vec<Node>)> {
    let manifest = read("examples/mindc_mind/testdata/stdlib_manifest.txt");
    let rows = manifest.lines().filter(|l| !l.starts_with('#'));
    let rows = rows.map(|l| l.split('\t').collect::<Vec<_>>());
    rows.filter(|row| row.get(1) == Some(&"seed"))
        .map(|row| {
            let text = read(&format!("std/{}.mind", row[0]));
            let module = libmind::parser::parse(&text).expect(row[0]);
            (row[0].to_string(), module.items)
        })
        .collect()
}

/// Build `source` with `back_end`, and the exit status of the program when there is one.
fn run(source: &str, back_end: &str) -> (Output, Option<i32>) {
    let dir = tempfile::tempdir().expect("a folder for the program");
    let main = dir.path().join("main.mind");
    std::fs::write(&main, source).expect("write the program");
    let artifact = dir.path().join("program");
    let built = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args([
            "build",
            "--emit",
            "binary",
            "--no-cache",
            "--backend",
            back_end,
        ])
        .arg(&main)
        .arg("--out")
        .arg(&artifact)
        .current_dir(dir.path())
        .output()
        .expect("run mindc");
    let ran = built.status.success().then(|| {
        let ran = Command::new(&artifact).output().expect("run the program");
        ran.status.code().expect("the program ends by itself")
    });
    (built, ran)
}

/// Each program ends with 7 on both back ends. All programs are built side by side.
fn assert_seven(programs: &[(String, String)]) {
    let wrong: Vec<String> = std::thread::scope(|scope| {
        let jobs = programs.iter().flat_map(|p| BACK_ENDS.map(|b| (p, b)));
        let jobs: Vec<_> = jobs
            .map(|((name, source), back_end)| {
                let job = scope.spawn(move || run(source, back_end));
                (name, back_end, job)
            })
            .collect();
        jobs.into_iter()
            .filter_map(|(name, back_end, job)| {
                let (built, ran) = job.join().expect("the build of a program");
                let said = String::from_utf8_lossy(&built.stderr);
                (ran != Some(7)).then(|| format!("{name} on {back_end}: {ran:?}\n{said}"))
            })
            .collect()
    });
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// One program for each seed module: it defines every function of the module, and calls each one.
#[test]
fn each_function_name_of_each_seed_module_is_free() {
    let mut count = 0;
    let programs: Vec<_> = seed_modules()
        .into_iter()
        .map(|(module, items)| {
            let (mut own, mut calls) = (String::new(), String::new());
            for (i, item) in items.iter().enumerate() {
                let Node::FnDef(f, _) = item else { continue };
                let name = &f.name;
                own += &format!("pub fn {name}(x: i64) -> i64 {{\n    return x * 3 + {i};\n}}\n");
                calls += &format!(
                    "    if {name}(2) != {} {{\n        return 1;\n    }}\n",
                    6 + i
                );
                count += 1;
            }
            let main = format!("fn main() -> i64 {{\n{calls}    return 7;\n}}\n");
            (module, own + &main)
        })
        .collect();
    // 897 since the readers of a listing stand in std.fs_dir, which is no seed module.
    assert!(
        programs.len() >= 29 && count >= 890,
        "{} modules, {count} names",
        programs.len()
    );
    assert_seven(&programs);
}

/// A type and a constant with the name of one of std, and a function and a constant with the name of
/// each type, beside a text. The native back end takes the declaration of a type and none of its
/// values yet, so the values are read with MLIR only.
#[test]
fn each_type_and_constant_name_of_each_seed_module_is_free() {
    let (mut programs, mut types) = (Vec::new(), Vec::new());
    for (module, items) in seed_modules() {
        for item in &items {
            let (name, own) = match item {
                Node::StructDef { name, .. } => {
                    (name, format!("struct {name} {{\n    a: i64,\n}}"))
                }
                Node::EnumDef { name, .. } => {
                    (name, format!("enum {name} {{\n    Low,\n    High,\n}}"))
                }
                Node::Const { name, .. } => (name, format!("const {name}: i64 = 7;")),
                _ => continue,
            };
            let constant = matches!(item, Node::Const { .. });
            let value = if constant { name.as_str() } else { "7" };
            let main = format!("{own}\nfn main() -> i64 {{\n    return {value};\n}}\n");
            // `String` is a type of the native back end itself: `a_type_called_string_stays_refused`.
            if constant || name != "String" {
                programs.push((format!("{module}.{name}"), main));
            }
            if !constant {
                let text = "fn main() -> i64 {\n    let s: String = \"abc\";\n    return";
                let own = format!("fn {name}(x: i64) -> i64 {{\n    return x + 4;\n}}\n");
                let main = format!("{own}{text} {name}(s.len);\n}}\n");
                programs.push((format!("a function {name}"), main));
                let main = format!("const {name}: i64 = 4;\n{text} {name} + s.len;\n}}\n");
                programs.push((format!("a constant {name}"), main));
            }
            if matches!(item, Node::StructDef { .. }) {
                let value = format!("let v: {name} = {name} {{ a: 7 }};\n    return v.a;");
                types.push(format!("{own}\nfn main() -> i64 {{\n    {value}\n}}\n"));
            }
        }
    }
    assert!(programs.len() >= 9 && types.len() >= 9);
    assert_seven(&programs);
    for source in types {
        let (built, ran) = run(&source, "mlir");
        assert_eq!(
            ran,
            Some(7),
            "{source}\n{}",
            String::from_utf8_lossy(&built.stderr)
        );
    }
}

/// `sha_ch` and `arena_max_cap` are private functions of std: `sha256` and `arena_new` call them.
/// With the ones of the program in their place the digest is another one, and there is no arena.
const BESIDE_ITS_IMPORT: [(&str, &str); 3] = [
    (
        "sha256",
        "import std.sha256;\n\
         fn sha_ch(x: i64, y: i64, z: i64) -> i64 {\n    return x + y + z;\n}\n\
         fn main() -> i64 {\n    let out: i64 = __mind_alloc(32);\n    \
         let r: i64 = sha256(out, 0, out);\n    \
         if __mind_load_i8(out) & 255 == 227 {\n        return sha_ch(1, 2, 4);\n    }\n    \
         return 1;\n}\n",
    ),
    (
        "arena",
        "import std.arena;\nfn arena_max_cap() -> i64 {\n    return 8;\n}\n\
         fn main() -> i64 {\n    if arena_new(16) != 0 {\n        return arena_max_cap() - 1;\n    }\n    \
         return 1;\n}\n",
    ),
    (
        "another module",
        "import std.sha256;\nfn push(x: i64) -> i64 {\n    return x + 3;\n}\n\
         pub fn run(x: i64) -> i64 {\n    return push(x);\n}\n\
         fn main() -> i64 {\n    let out: i64 = __mind_alloc(32);\n    \
         let r: i64 = sha256(out, 0, out);\n    \
         if __mind_load_i8(out) & 255 == 227 {\n        return run(4);\n    }\n    return 1;\n}\n",
    ),
];

#[test]
fn a_std_body_keeps_its_own_names() {
    assert_seven(&BESIDE_ITS_IMPORT.map(|(name, source)| (name.to_string(), source.to_string())));
}

/// The refused twin: the native back end knows the type `String` by its name.
#[test]
fn a_type_called_string_stays_refused() {
    for own in [
        "struct String {\n    a: i64,\n}",
        "enum String {\n    Low,\n    High,\n}",
        "type String = i64;",
        "trait String {\n    fn size(x: i64) -> i64;\n}",
    ] {
        let source = format!("{own}\nfn main() -> i64 {{\n    return 7;\n}}\n");
        let (built, ran) = run(&source, "native");
        let said = String::from_utf8_lossy(&built.stderr);
        assert_eq!((built.status.code(), ran), (Some(3), None), "{own}\n{said}");
        assert!(said.contains("(lane.source.top_level)"), "{own}\n{said}");
        let (built, ran) = run(&source, "mlir");
        assert_eq!(
            ran,
            Some(7),
            "{own}\n{}",
            String::from_utf8_lossy(&built.stderr)
        );
    }
}

/// A new function of std must not stop a program that has one of its name: the name of the program
/// wins also beside the import. Refused is the name that the back end has for itself.
#[test]
fn a_name_that_the_program_imports_is_its_own_too() {
    let own = "fn push(x: i64) -> i64 {\n    return x + 3;\n}\n\
               fn main() -> i64 {\n    return push(4);\n}\n";
    let hypot = "import std.detmath;\nfn hypot(a: f64, b: f64) -> f64 {\n    return a + b;\n}\n\
                 fn main() -> i64 {\n    return hypot(3.0, 4.0) as i64;\n}\n";
    assert_seven(&[
        ("own push".to_string(), own.to_string()),
        (
            "own push beside its import".to_string(),
            format!("import std.json;\n{own}"),
        ),
        ("own hypot beside its import".to_string(), hypot.to_string()),
    ]);
    let list = "fn vec_push(a: i64, b: i64) -> i64 {\n    return a;\n}\n\
                fn main() -> i64 {\n    let v: array<i64> = [1];\n    return vec_push(v[0], 2);\n}\n";
    let (built, ran) = run(list, "native");
    let said = String::from_utf8_lossy(&built.stderr);
    assert_eq!((built.status.code(), ran), (Some(3), None), "{said}");
    for needle in [
        "(lane.call.ambiguous)",
        "`vec_push`",
        "another name",
        "--backend mlir",
    ] {
        assert!(said.contains(needle), "{needle}\n{said}");
    }
}
