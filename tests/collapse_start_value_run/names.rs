// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names of a loop. The compiler adds variables for a closed form, for the counter of a range
//! and for a walk over an array, and a program may use each spelling that the IR shows for them.
//! And a name of another module, that the tree holds without its module, is no name of this one.
//!
//! Faults that turn a row red: no mark at the end of `hidden` in `src/opt/hidden_names.rs`
//! (`a_name_of_the_compiler_is_free`), a mark that is taken off beside the same written name
//! (`jump` in it), a mark that stays (`the_ir_shows_the_names_without_a_mark`), a loop or a
//! function that may read another module in `src/opt/collapse/proof.rs`
//! (`a_name_of_another_module`).

use super::{TARGET, gate, mindc_bin, ran, scratch_dir};
use std::process::Command;

const FACTOR: &str = "#[collapse] for i in 0..";

/// The function `F` over (n, r) = (4, 3) with one loop at `@`, that uses the name `N`, a
/// declaration in front of it, and its value.
struct Place {
    name: &'static str,
    front: &'static str,
    text: String,
    want: i64,
}

fn place(name: &'static str, front: &'static str, text: String, want: i64) -> Place {
    Place {
        name,
        front,
        text,
        want,
    }
}

/// The places of a name for a loop of one kind: `pre` stands in front of it, `head(end)` is its
/// head, and its body is `s = s OP x`.
fn places(pre: &str, head: fn(&str) -> String, turns: u32, op: char) -> Vec<Place> {
    let end = |x: i64| match op {
        '*' => 2 * x.pow(turns),
        _ => 2 + x * i64::from(turns),
    };
    let (n, name) = (head("n"), head("N"));
    let s = "let mut s: i64 = 2;";
    let mut all = vec![
        place(
            "bound",
            "",
            format!("(N: i64, r: i64) -> i64 {{ {pre} {s} @{name} {{ s = s {op} r }} s }}"),
            end(3),
        ),
        place(
            "param",
            "",
            format!("(n: i64, N: i64) -> i64 {{ {pre} {s} @{n} {{ s = s {op} N }} s }}"),
            end(3),
        ),
        place(
            "after",
            "",
            format!(
                "(n: i64, r: i64) -> i64 {{ let N: i64 = r; {pre} {s} @{n} {{ s = s {op} N }} s * 100 + N }}"
            ),
            end(3) * 100 + 3,
        ),
        place(
            "sum",
            "",
            format!(
                "(n: i64, r: i64) -> i64 {{ let mut N: i64 = 2; {pre} @{n} {{ N = N {op} r }} N }}"
            ),
            end(3),
        ),
        place(
            "constant",
            "const N: i64 = 7;\n",
            format!(
                "(n: i64, r: i64) -> i64 {{ {s} if n > 0 {{ {pre} @{n} {{ s = s {op} N }} }} s * 100 + N }}"
            ),
            end(7) * 100 + 7,
        ),
    ];
    if op == '*' {
        return all;
    }
    all.push(place(
        "function",
        "fn N(x: i64) -> i64 { x + 5 }\n",
        format!("(n: i64, r: i64) -> i64 {{ {pre} {s} @{n} {{ s = s + r }} s * 100 + N(1) }}"),
        end(3) * 100 + 6,
    ));
    all.push(place(
        "variable",
        "",
        format!(
            "(n: i64, r: i64) -> i64 {{ let N: i64 = 9; {pre} {s} @{} {{ s = s + r }} s * 100 + N }}",
            n.replace("for i", "for N").replace("for x", "for N")
        ),
        end(3) * 100 + 9,
    ));
    all.push(place(
        "jump",
        "",
        format!(
            "(n: i64, r: i64) -> i64 {{ let mut N: i64 = 0; {pre} @{n} {{ if N > 5 {{ break; }} N = N + r; if n > 9 {{ continue; }} }} N }}"
        ),
        6,
    ));
    all
}

/// One function for each made name and place, and what `main` prints. The number in a made name is
/// the position of its loop: the name that stands in the text must have the position that the text
/// then has.
fn program() -> (String, Vec<(String, i64)>) {
    let kinds: [(&[&str], Vec<Place>); 3] = [
        (
            &[
                "mind_collapse_base",
                "mind_collapse_exp",
                "mind_collapse_pow",
                "mind_collapse_k",
            ],
            places("", |end| format!("{FACTOR}{end}"), 4, '*'),
        ),
        (
            &["for_i", "for_end"],
            places(
                "let i: i64 = 9;",
                |end| format!("for i in 0..{end}"),
                4,
                '+',
            ),
        ),
        (
            &["fe_coll", "fe_i", "fe_len"],
            places(
                "let xs: array<i64> = [5, 6, 7];",
                |_| "for x in xs".to_string(),
                3,
                '+',
            ),
        ),
    ];
    let (mut src, mut rows) = (String::new(), Vec::new());
    for (roles, places) in &kinds {
        for role in *roles {
            for place in places {
                let row = format!("{role}_{}", place.name);
                let text = format!("{}pub fn {row}{}\n", place.front, place.text);
                let mut at = src.len();
                let placed = loop {
                    let named = text.replace('N', &format!("__{role}_{at}"));
                    let start = src.len() + named.find('@').expect("a loop");
                    let start = start
                        + if named.contains(FACTOR) {
                            FACTOR.find("for").unwrap()
                        } else {
                            0
                        };
                    if start == at {
                        break named.replace('@', "");
                    }
                    at = start;
                };
                src += &placed;
                rows.push((row, place.want));
            }
        }
    }
    (src, rows)
}

/// A project of `main.mind` and one more file: the output and the status of the program, or the
/// text of a build that is refused.
fn project(stem: &str, main: &str, lib: &str) -> Option<Result<(String, i32), String>> {
    let dir = scratch_dir(TARGET).join(stem);
    std::fs::create_dir_all(&dir).expect("create the project");
    let toml = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
    for (file, text) in [("Mind.toml", toml), ("main.mind", main), ("aa.mind", lib)] {
        std::fs::write(dir.join(file), text).expect("write the project");
    }
    let exe = dir.join("p.bin");
    let _ = std::fs::remove_file(&exe);
    let out = Command::new(mindc_bin())
        .args(["build", "--backend=mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", exe.display()))
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    if !out.status.success() {
        let text = String::from_utf8_lossy(&out.stderr).into_owned();
        if text.contains("local function `half` conflicts") {
            return Some(Err(text));
        }
        assert!(!gate::compiled(TARGET, &out), "{stem}: {text}");
        return None;
    }
    let run = Command::new("timeout").arg("30").arg(&exe).output();
    let run = run.expect("run the program");
    let text = String::from_utf8_lossy(&run.stdout).replace('\n', " ");
    Some(Ok((
        text.trim_end().to_string(),
        run.status.code().unwrap_or(-1),
    )))
}

fn compare(rows: &[(String, i64)], got: (String, i32)) {
    let values: Vec<&str> = got.0.split(' ').collect();
    for ((row, want), value) in rows.iter().zip(&values) {
        assert_eq!(&want.to_string(), value, "{row}");
    }
    assert_eq!((values.len(), got.1), (rows.len(), 0));
    assert_eq!(rows.len(), 60, "5 places of 4 names, 8 places of 5 names");
}

#[test]
fn a_name_of_the_compiler_is_free() {
    let (src, rows) = program();
    let calls = |owner: &str| -> String {
        let calls = rows
            .iter()
            .map(|(row, _)| format!("print({owner}{row}(4, 3));\n"));
        format!(
            "pub fn main() -> i64 {{\n{}0\n}}\n",
            calls.collect::<String>()
        )
    };
    let Some(got) = ran("made_names", &format!("{src}{}", calls(""))) else {
        return;
    };
    compare(&rows, got);
    let got = project(
        "made_names_module",
        &format!("import aa;\n{}", calls("aa.")),
        &src,
    );
    compare(
        &rows,
        got.expect("the tools of the first program")
            .expect("a build"),
    );
}

/// The names have a fixed form in the IR. It also shows that `program` uses the names that the
/// compiler makes, with the right position in each.
#[test]
fn the_ir_shows_the_names_without_a_mark() {
    let src = "pub fn power(n: i64, r: i64) -> i64 { let mut s: i64 = 2; #[collapse] for i in 0..n { s = s * r } s }
pub fn counts(n: i64) -> i64 { let i: i64 = 9; let mut s: i64 = 2; for i in 0..n { if s > 7 { break; } s = s + 3 } s + i }
pub fn walks() -> i64 { let xs: array<i64> = [5, 6]; let mut s: i64 = 2; for x in xs { if s > 7 { break; } s = s + x } s }
";
    let dir = scratch_dir(TARGET);
    let (path, ir) = (dir.join("shown.mind"), dir.join("shown.mic3"));
    std::fs::write(&path, src).expect("write the program");
    let out = Command::new(mindc_bin())
        .arg(&path)
        .arg(format!("--emit-mic3={}", ir.display()))
        .output()
        .expect("spawn mindc");
    let text = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{text}");
    let bytes = std::fs::read(&ir).unwrap_or(out.stdout);
    let shown = String::from_utf8_lossy(&bytes).into_owned();
    let mut starts = src.match_indices("for ").map(|(at, _)| at);
    for roles in [
        &[
            "mind_collapse_base",
            "mind_collapse_exp",
            "mind_collapse_pow",
            "mind_collapse_k",
        ][..],
        &["for_i", "for_end"],
        &["fe_coll", "fe_i", "fe_len"],
    ] {
        let at = starts.next().expect("three loops");
        for role in roles {
            let name = format!("__{role}_{at}");
            assert!(shown.contains(&name), "{name}");
            assert!(!shown.contains(&format!("{name}$")), "{name}");
        }
    }
}

/// `aa.i` is not the loop variable, `aa.x` not the accumulator, and `aa.half` not the function
/// `half` of this file. Beside that function the plain loop is refused, and so is the marked one.
#[test]
fn a_name_of_another_module() {
    let lib = "pub fn half(x: i64) -> i64 { x / 2 + 1 }\npub const i: i64 = 5;\npub const x: i64 = 40;\npub const n: i64 = 4;\n";
    let own = "fn half(x: i64) -> i64 { x / 3 }\n";
    let rows: [(&str, &str, &str, &str); 6] = [
        ("variable", "", "for i in 0..4 { x = x + aa.i }", "920"),
        ("factor", "", "for i in 0..2 { x = x * aa.x }", "1440000"),
        (
            "inside",
            "fn g(x: i64) -> i64 { aa.x / 2 + x - x }\n",
            "for i in 0..99 { x = g(x) }",
            "20",
        ),
        ("bound", "", "for i in 0..aa.n { x = x + 1 }", "904"),
        ("call", own, "for i in 0..99 { x = aa.half(x) }", ""),
        ("alone", "", "for i in 0..99 { x = aa.half(x) }", "2"),
    ];
    for (stem, front, body, want) in rows {
        for (kind, mark) in [("plain", ""), ("marked", "#[collapse] ")] {
            let main = format!(
                "import aa;\n{front}pub fn main() -> i64 {{ let mut x: i64 = 900; {mark}{body} print(x); 0 }}\n"
            );
            let Some(got) = project(&format!("{stem}_{kind}"), &main, lib) else {
                return;
            };
            match got {
                Ok(got) => assert_eq!(got, (want.to_string(), 0), "{stem} {kind}"),
                Err(text) => assert_eq!(want, "", "{stem} {kind}: {text}"),
            }
        }
    }
}
