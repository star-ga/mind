// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Each program of `skills/write-mind/SKILL.md` does what the sheet says, with this `mindc`.
//!
//! A `mind` block has an `output` block behind it: the program builds and runs, and its output is
//! that text. `mind` runs on the native and on the MLIR back end, `mind mlir` on MLIR only. With a
//! `refusal check`, `refusal mlir` or `refusal native` block between the two, `mindc check` or the
//! build of that back end refuses the program with that text. The repaired program, in which the
//! text after `// repair:` stands in place of its line, has the output.

#![cfg(all(unix, feature = "std-surface", feature = "cross-module-imports"))]

use std::path::Path;
use std::process::{Command, Output};

const SHEET: &str = include_str!("../skills/write-mind/SKILL.md");
const NATIVE_HOST: bool = cfg!(all(target_os = "linux", target_arch = "x86_64"));
const MLIR: bool = cfg!(feature = "mlir-build");

/// The sheet holds at least this number of programs, and of refusals among them.
const PROGRAMS: usize = 20;
const REFUSALS: usize = 7;

struct Block<'a> {
    line: usize,
    tag: &'a str,
    text: String,
}

/// The fenced blocks of a Markdown text, with the line of the fence and the words behind it.
fn blocks(sheet: &str) -> Vec<Block<'_>> {
    let mut found: Vec<Block> = Vec::new();
    let mut open = false;
    for (index, line) in sheet.lines().enumerate() {
        match (line.strip_prefix("```"), open) {
            (Some(tag), false) => {
                let text = String::new();
                found.push(Block {
                    line: index + 1,
                    tag,
                    text,
                });
                open = true;
            }
            (Some(_), true) => open = false,
            (None, true) => {
                let block = found.last_mut().expect("an open block");
                block.text.push_str(line);
                block.text.push('\n');
            }
            (None, false) => {}
        }
    }
    found
}

fn text(out: &Output) -> String {
    let [a, b] = [&out.stdout, &out.stderr].map(|bytes| String::from_utf8_lossy(bytes));
    format!("{a}{b}")
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mindc"));
    cmd.current_dir(dir).args(args);
    cmd.output().expect("mindc starts")
}

/// `mindc check` for `check`, else the build with this back end, as the sheet gives the commands.
fn compile(dir: &Path, program: &str, how: &str) -> Output {
    std::fs::write(dir.join("main.mind"), program).expect("write");
    if how == "check" {
        return mindc(dir, &["check", "--no-fmt", "main.mind"]);
    }
    mindc(
        dir,
        &["build", "main.mind", "--backend", how, "--out", "main"],
    )
}

/// What is wrong with a program that must run with `output` on `backend`.
fn run_fault(program: &str, backend: &str, output: &str) -> Option<String> {
    let dir = tempfile::tempdir().expect("tempdir");
    let built = compile(dir.path(), program, backend);
    if !built.status.success() {
        return Some(format!("{backend} refuses it: {}", text(&built)));
    }
    let ran = Command::new(dir.path().join("main"))
        .output()
        .expect("the program starts");
    let right = ran.status.success() && ran.stdout == output.as_bytes();
    (!right).then(|| format!("{backend}: {}, output {:?}", ran.status, text(&ran)))
}

/// What is wrong with a program that must be refused with the text `refusal`.
fn refusal_fault(program: &str, how: &str, refusal: &str) -> Option<String> {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = compile(dir.path(), program, how);
    let right = !out.status.success() && text(&out).contains(refusal.trim());
    (!right).then(|| {
        format!(
            "{how} does not refuse it so: {}, {}",
            out.status,
            text(&out)
        )
    })
}

/// The program with the text after each `// repair:` in place of its line.
fn repaired(program: &str) -> String {
    let mut lines = Vec::new();
    for line in program.lines() {
        let indent = &line[..line.len() - line.trim_start().len()];
        lines.push(match line.split_once("// repair: ") {
            Some((_, repair)) => format!("{indent}{repair}\n"),
            None => format!("{line}\n"),
        });
    }
    lines.concat()
}

fn host_has(how: &str) -> bool {
    match how {
        "native" => NATIVE_HOST,
        "mlir" => MLIR,
        _ => how == "check",
    }
}

/// The number of programs, the number of refusals, and each fault with its line.
fn judge(sheet: &str) -> (usize, usize, Vec<String>) {
    let (mut programs, mut refusals, mut faults) = (0, 0, Vec::new());
    let mut rest = blocks(sheet).into_iter().peekable();
    while let Some(block) = rest.next() {
        let backends: &[&str] = match block.tag {
            "mind" => &["native", "mlir"],
            "mind mlir" => &["mlir"],
            tag if tag.starts_with("mind") => {
                faults.push(format!("line {}: the tag `{tag}` is not known", block.line));
                continue;
            }
            _ => continue,
        };
        programs += 1;
        let mut program = block.text;
        let mut found = Vec::new();
        if let Some(refusal) = rest.next_if(|next| next.tag.starts_with("refusal ")) {
            refusals += 1;
            let how = &refusal.tag["refusal ".len()..];
            if !["check", "native", "mlir"].contains(&how) {
                found.push(format!("the refusal `{how}` is not known"));
            } else if host_has(how) {
                found.extend(refusal_fault(&program, how, &refusal.text));
            }
            program = repaired(&program);
        }
        match rest.next_if(|next| next.tag == "output") {
            Some(output) => {
                for backend in backends.iter().filter(|backend| host_has(backend)) {
                    found.extend(run_fault(&program, backend, &output.text));
                }
            }
            None => found.push("the program has no output block".to_string()),
        }
        faults.extend(
            found
                .iter()
                .map(|fault| format!("line {}: {fault}", block.line)),
        );
    }
    (programs, refusals, faults)
}

#[test]
fn each_program_of_the_sheet_does_what_the_sheet_says() {
    let (programs, refusals, faults) = judge(SHEET);
    assert!(faults.is_empty(), "{}", faults.join("\n"));
    assert!(
        programs >= PROGRAMS,
        "{programs} programs, the floor is {PROGRAMS}"
    );
    assert!(
        refusals >= REFUSALS,
        "{refusals} refusals, the floor is {REFUSALS}"
    );
}

/// A right block, and the same block with one fault each: only the right one passes.
#[test]
fn a_wrong_block_is_a_fault() {
    let program = "fn main() -> i64 {\n    print(7);\n    return 0;\n}\n";
    let refused = "fn main() -> i64 {\n    write_line(7); // repair: print(7);\n    return 0;\n}\n";
    let message = "error: unsupported call to `write_line` [type_check::E2003]";
    let ran = |program: &str, output: &str| {
        judge(&format!("```mind\n{program}```\n```output\n{output}```\n"))
            .2
            .len()
    };
    let refusal = |program: &str, message: &str, output: &str| {
        let refusal = format!("```refusal check\n{message}\n```\n");
        judge(&format!(
            "```mind\n{program}```\n{refusal}```output\n{output}```\n"
        ))
        .2
        .len()
    };
    let backends = usize::from(NATIVE_HOST) + usize::from(MLIR);
    assert_eq!(ran(program, "7\n"), 0);
    assert_eq!(ran(program, "8\n"), backends, "a wrong output");
    assert_eq!(
        ran(refused, "7\n"),
        backends,
        "a program that does not build"
    );
    assert_eq!(refusal(refused, message, "7\n"), 0);
    assert_eq!(
        refusal(refused, "error: another text", "7\n"),
        1,
        "a wrong refusal"
    );
    assert_eq!(
        refusal(program, message, "7\n"),
        1,
        "a program that is not refused"
    );
    assert_eq!(refusal(refused, message, "8\n"), backends, "a wrong repair");
    assert_eq!(
        judge(&format!("```mind\n{program}```\n")).2.len(),
        1,
        "no output block"
    );
    assert_eq!(
        judge("```mind other\n```\n```output\n```\n").2.len(),
        1,
        "a tag not known"
    );
}
