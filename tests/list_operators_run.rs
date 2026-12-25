// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An operator on an `array<T>` is refused at its place with E2005, beside another list, a fixed
//! array or a number: such a value is an address, and the program ended with a memory fault. Two
//! fixed arrays `[T; N]` keep their arithmetic and bit operators, which work by elements.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TYPES: [&str; 5] = ["i64", "i32", "u8", "f64", "f32"];
const ARITHMETIC: [&str; 4] = ["+", "-", "*", "/"];
const WHOLE: [&str; 6] = ["%", "&", "|", "^", "<<", ">>"];
const COMPARED: [&str; 6] = ["<", "<=", ">", ">=", "==", "!="];

/// The two sides, at least one of them a list. `T` is the type of an element.
const LISTS: [(&str, &str); 9] = [
    ("a", "b"),
    ("a", "g"),
    ("f", "b"),
    ("p", "q"),
    ("give()", "b"),
    ("r.a", "b"),
    ("grown", "b"),
    ("a", "1"),
    ("(a)", "a"),
];

/// The two sides, both of them fixed arrays.
const FIXED: [(&str, &str); 2] = [("f", "g"), ("[8, 2, 3]", "[4, 5, 6]")];

const HEAD: &str = "struct R {
    a: array<T>,
}

fn give() -> array<T> {
    return [8, 2, 3];
}

";

const BODY: &str = "    let a: array<T> = [8, 2, 3];
    let b: array<T> = [4, 5, 6];
    let f: [T; 3] = [8, 2, 3];
    let g: [T; 3] = [4, 5, 6];
    let r: R = R { a: [8, 2, 3] };
    let mut grown: array<T> = [];
    grown.push(8);
    grown.push(2);
";

/// The texts above for the elements `ty`. A fixed array of floats is written with floats, and a list
/// of them with whole numbers: one with written floats does not build yet, also without an operator.
fn of(text: &str, ty: &str) -> String {
    let text = if ty.starts_with('f') {
        text.replace("[T; 3] = [8, 2, 3]", "[T; 3] = [8.0, 2.0, 3.0]")
            .replace("[T; 3] = [4, 5, 6]", "[T; 3] = [4.0, 5.0, 6.0]")
    } else {
        text.to_string()
    };
    text.replace("<T>", &format!("<{ty}>"))
        .replace("[T;", &format!("[{ty};"))
}

fn operators(ty: &str) -> Vec<&'static str> {
    let whole: &[&str] = if ty.starts_with('f') { &[] } else { &WHOLE };
    [&ARITHMETIC[..], whole, &COMPARED[..]].concat()
}

fn write(name: &str, source: &str) -> PathBuf {
    let dir = common::scratch_dir(&format!("list_operators_{name}"));
    let path = dir.join(format!("{name}.mind"));
    std::fs::write(&path, source).expect("test program");
    path
}

fn mindc(args: &[&str], path: &Path) -> Output {
    Command::new(common::require_mindc())
        .args(args)
        .arg(path)
        .output()
        .expect("run mindc")
}

fn said(out: &Output) -> String {
    String::from_utf8_lossy(&[&out.stdout[..], &out.stderr[..]].concat()).into_owned()
}

fn build(path: &Path) -> (Output, PathBuf) {
    let bin = path.with_extension("bin");
    let out = format!("--out={}", bin.display());
    (
        mindc(
            &[
                "build",
                "--backend",
                "mlir",
                "--emit=binary",
                "--no-cache",
                &out,
            ],
            path,
        ),
        bin,
    )
}

/// One function for each operator on each pair: every one of them has its own error, at its line.
#[test]
fn each_operator_on_a_list_is_refused_at_its_place() {
    for ty in TYPES {
        let mut source = of(HEAD, ty);
        let mut wanted = Vec::new();
        for (left, right) in LISTS {
            for op in operators(ty) {
                let one = if right == "1" && ty.starts_with('f') {
                    "1.0"
                } else {
                    right
                };
                let head = format!("fn w{}(p: array<T>, q: array<T>) -> i64 {{\n", wanted.len());
                source += &of(&(head + BODY), ty);
                wanted.push((source.lines().count() + 1, format!("{left} {op} {one}")));
                source += &format!("    let c = {left} {op} {one};\n    return 0;\n}}\n\n");
            }
        }
        source += "fn main() -> i64 {\n    return 0;\n}\n";
        let out = mindc(&["check", "--no-fmt", "--no-lint"], &write(ty, &source));
        let text = said(&out);
        let at = |line: usize| {
            let place = format!("{ty}.mind:{line}:");
            text.lines()
                .any(|l| l.contains(&place) && l.contains("[type_check::E2005]"))
        };
        let lost: Vec<_> = wanted
            .iter()
            .filter(|(line, _)| !at(*line))
            .map(|(_, w)| w)
            .collect();
        assert!(
            lost.is_empty(),
            "{ty}: {} of {} accepted: {lost:?}",
            lost.len(),
            wanted.len()
        );
        assert!(!out.status.success());
        assert!(
            text.contains("a loop over the indexes, or fixed arrays `[T; N]`"),
            "{text}"
        );
    }
}

/// The value of each operator on 8 and 4.
fn on_eight_and_four(op: &str) -> i64 {
    match op {
        "+" | "|" | "^" => 12,
        "-" => 4,
        "*" => 32,
        "/" => 2,
        "<<" => 128,
        _ => 0,
    }
}

/// The declaration of one side for a program that holds nothing else: before the functions, as a
/// parameter with its argument, or in the body.
fn declared(side: &str) -> [&'static str; 4] {
    match side {
        "a" => ["", "", "", "    let a: array<T> = [8, 2, 3];\n"],
        "b" => ["", "", "", "    let b: array<T> = [4, 5, 6];\n"],
        "f" => ["", "", "", "    let f: [T; 3] = [8, 2, 3];\n"],
        "g" => ["", "", "", "    let g: [T; 3] = [4, 5, 6];\n"],
        "p" => ["", "p: array<T>", "[8, 2, 3]", ""],
        "q" => ["", "q: array<T>", "[4, 5, 6]", ""],
        "give()" => [
            "fn give() -> array<T> {\n    let l: array<T> = [8, 2, 3];\n    return l;\n}\n\n",
            "",
            "",
            "",
        ],
        "r.a" => [
            "struct R {\n    a: array<T>,\n}\n\n",
            "",
            "",
            "    let r: R = R { a: [8, 2, 3] };\n",
        ],
        "grown" => [
            "",
            "",
            "",
            "    let mut grown: array<T> = [];\n    grown.push(8);\n    grown.push(2);\n",
        ],
        _ => [""; 4],
    }
}

/// What the program that reads the first element of `value` does, a value made of `sides`.
fn run((test, ty): (&str, &str), sides: &[&str], result: &str, value: &str, want: i64) -> String {
    let parts: Vec<_> = sides.iter().map(|side| declared(side)).collect();
    let all = |at: usize, between: &str| {
        let texts = parts
            .iter()
            .map(|part| part[at])
            .filter(|text| !text.is_empty());
        texts.collect::<Vec<_>>().join(between)
    };
    // A list without an operator is read where it is.
    let first = match sides {
        [_] => format!("    if {value}"),
        _ => format!("    let c{result} = {value};\n    if c"),
    };
    let source = format!(
        "{}fn work({}) -> i64 {{\n{}{first}[0] as i64 == {want} {{ return 1; }}\n    return 2;\n}}\n\n\
         fn main() -> i64 {{\n    return work({});\n}}\n",
        all(0, ""),
        all(1, ", "),
        all(3, ""),
        all(2, ", ")
    );
    let (done, bin) = build(&write(&format!("{test}_{ty}"), &of(&source, ty)));
    if done.status.success() {
        let ran = Command::new(&bin).status().expect("run the program");
        return match ran.code() {
            Some(1) => "right".to_string(),
            Some(2) => "WRONG".to_string(),
            _ => format!("ends with {ran}"),
        };
    }
    let text = said(&done);
    let code = ["E2005", "E2001"]
        .into_iter()
        .find(|code| text.contains(code));
    let error = text
        .lines()
        .find(|line| line.contains("error"))
        .unwrap_or("no word");
    code.map_or_else(|| format!("no code: {error}"), str::to_string)
}

/// The faults that `of` finds for each type, each one on a thread of its own.
fn faults(of: impl Fn(&'static str) -> Vec<String> + Sync) -> Vec<String> {
    std::thread::scope(|scope| {
        let of = &of;
        let runs: Vec<_> = TYPES.iter().map(|ty| scope.spawn(move || of(ty))).collect();
        let found = runs.into_iter().map(|run| run.join().expect("a thread"));
        found.flatten().collect()
    })
}

/// No program with an operator on a list is built, with a written type of the result and without
/// one; the same lists without an operator are read.
#[test]
fn a_program_with_an_operator_on_lists_is_not_built() {
    let pairs = [
        ("a", "b"),
        ("a", "g"),
        ("f", "b"),
        ("p", "q"),
        ("give()", "b"),
        ("r.a", "b"),
        ("grown", "b"),
    ];
    let found = faults(|ty| {
        let mut faults = Vec::new();
        for side in ["a", "p", "give()", "r.a", "grown"] {
            let got = run(("lists", ty), &[side], "", side, 8);
            if got != "right" {
                faults.push(format!("{ty} {side} without an operator: {got}"));
            }
        }
        for (left, right) in pairs {
            for op in ["+", "/"] {
                for result in ["", ": array<T>", ": [T; 3]"] {
                    let value = format!("{left} {op} {right}");
                    let got = run(
                        ("lists", ty),
                        &[left, right],
                        result,
                        &value,
                        on_eight_and_four(op),
                    );
                    if got != "E2005" {
                        faults.push(format!("{ty} {value}{result}: {got}"));
                    }
                }
            }
        }
        faults
    });
    assert!(found.is_empty(), "{}:\n{}", found.len(), found.join("\n"));
}

/// Two fixed arrays of integers, and two of `f64`, keep each value.
#[test]
fn two_fixed_arrays_work_by_elements() {
    let found = faults(|ty| {
        let mut faults = Vec::new();
        let pairs = match ty {
            "f64" => &FIXED[..1],
            "f32" => &[],
            _ => &FIXED[..],
        };
        for &(left, right) in pairs {
            for result in ["", ": [T; 3]"] {
                for op in operators(ty)
                    .into_iter()
                    .filter(|op| !COMPARED.contains(op))
                {
                    let value = format!("{left} {op} {right}");
                    let got = run(
                        ("fixed", ty),
                        &[left, right],
                        result,
                        &value,
                        on_eight_and_four(op),
                    );
                    if got != "right" {
                        faults.push(format!("{ty} {value}{result}: {got}"));
                    }
                }
            }
        }
        faults
    });
    assert!(found.is_empty(), "{}:\n{}", found.len(), found.join("\n"));
}
