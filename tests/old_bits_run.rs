// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `&`, `|` and `^` of 8 or 16 bits give a value of no width, and a read of a collection of std
//! gives an `i64`. Release 0.11 gives both the type of the operands and of the element, so each
//! calculation whose value changes then has the warning `value_change`, which names a form with one
//! value in both releases. The programs stand in `tests/fixtures/old_bits_values.tsv`.
//!
//! The build with MLIR and `mindc test` give each value; the native back end gives it too, or
//! refuses the program by name.
//!
//! Mutants: `joined_bits` without its `Ty::Lit`, and `own_part` for each integer type: the values
//! are red; `own_part` without a type: `unsigned_word_of_a_collection` is red; `changed_values`
//! that finds nothing: each row with a form is red.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test old_bits_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{legs, name_rows};

const TABLE: &str = include_str!("fixtures/old_bits_values.tsv");
/// The exit statuses of the native back end; its rows over `& | ^` run with MLIR here.
const NATIVE: &str = include_str!("../examples/mindc_mind/testdata/native_names/TYPES.tsv");
const LATER: &str = "from release 0.11 on";
/// The rows with a form that `mindc test` does not run, and refuses by name.
const BUILD_ONLY: [&str; 3] = [
    "list_that_a_push_gives",
    "method_of_a_new_map",
    "entry_of_a_set",
];

struct Row<'t> {
    rule: &'t str,
    name: &'t str,
    want: &'t str,
    warned: &'t str,
    program: String,
}

fn rows() -> Vec<Row<'static>> {
    let lines = TABLE.lines().filter(|line| !line.starts_with('#')).skip(1);
    lines
        .map(|line| match line.split('\t').collect::<Vec<_>>()[..] {
            [rule, name, want, warned, program] => Row {
                rule,
                name,
                want,
                warned,
                program: program.replace("\\n", "\n"),
            },
            _ => panic!("a row has five parts: {line}"),
        })
        .collect()
}

/// Run `one` for each of `all`, a few at a time: each one starts processes with open files.
fn each<T: Sync>(all: &[T], one: impl Fn(&T) + Sync) {
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..6 {
            scope.spawn(|| {
                while let Some(row) =
                    all.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                {
                    one(row);
                }
            });
        }
    });
}

/// The warning of `log` about release 0.11, on one line.
fn said(log: &str) -> Option<String> {
    let line = log.lines().find(|line| line.contains(LATER))?;
    assert!(line.contains("value_change"), "{line}");
    Some(line.to_string())
}

fn judge(row: &Row) {
    let name = format!("{}_{}", row.rule, row.name);
    let main = format!(
        "{}\nfn main() -> i64 {{ print(value()); return 0; }}\n",
        row.program
    );
    let (status, log) = legs::check("old_bits", &name, &main);
    assert_eq!(status, 0, "{name}: check\n{log}");
    let warning = said(&log);
    match row.warned {
        "-" => assert_eq!(warning, None, "{name}: no value changes\n{log}"),
        form => {
            let warning = warning.unwrap_or_else(|| panic!("{name}: no warning\n{log}"));
            assert!(warning.contains(form), "{name}: {form}\n{warning}");
        }
    }
    name_rows::gives(&name, &main, &[], row.want);
    let test = format!(
        "{}\n#[test]\nfn gives() {{ assert(value() == {}); }}\n",
        row.program, row.want
    );
    if BUILD_ONLY.contains(&row.name) {
        let (status, log) = legs::eval_test("old_bits", &format!("{name}_test"), &test);
        let named = log.contains("unsupported: ");
        assert!(status != 0 && named, "{name}: mindc test\n{log}");
        return;
    }
    name_rows::tested(&format!("{name}_test"), &test, &[], 1);
}

fn assert_rule(rule: &str, count: usize) {
    let rows: Vec<Row> = rows().into_iter().filter(|row| row.rule == rule).collect();
    assert_eq!(rows.len(), count, "the rows of {rule}");
    each(&rows, judge);
}

#[test]
fn bits_of_small_integers_have_no_width() {
    assert_rule("result_without_a_width", 31);
}

#[test]
fn a_read_of_a_collection_is_an_i64() {
    assert_rule("read_of_a_collection", 16);
}

#[test]
fn a_value_that_does_not_change_has_no_warning() {
    assert_rule("value_that_does_not_change", 25);
}

#[test]
fn an_unsigned_word_of_a_collection_stays_unsigned() {
    assert_rule("unsigned_word_of_a_collection", 6);
}

/// Each form that a warning names gives one value now and with the types of release 0.11, so it
/// has no such warning.
#[test]
fn a_form_that_the_warning_names_has_no_warning() {
    let forms = |row: Row<'static>| -> Vec<(String, String)> {
        let parts: Vec<&str> = row.warned.split('`').skip(1).step_by(2).collect();
        let (lets, mut forms): (Vec<&str>, Vec<&str>) =
            parts.iter().partition(|form| form.starts_with("let mut "));
        // The type at the `let` of the variable.
        let mut program = row.program.clone();
        for typed in &lets {
            let plain = typed.replacen(": i64", "", 1);
            assert!(program.contains(&plain), "{}: {plain}", row.name);
            program = program.replacen(&plain, typed, 1);
        }
        let Some(cast) = forms.first().copied() else {
            let typed = (!lets.is_empty()).then(|| (row.name.to_string(), program));
            return typed.into_iter().collect();
        };
        // The calculation that is warned of: the first form without its cast.
        let (before, rest) = cast.split_once(" as i64)").expect("a cast");
        let closed = before.matches(')').count();
        let at = before.match_indices('(').rev().nth(closed);
        let (at, _) = at.expect("the parenthesis of the cast");
        let old = format!("{}{}{rest}", &before[..at], &before[at + 1..]);
        assert!(program.contains(&old), "{}: {old}", row.name);
        let mut written = Vec::new();
        for (at, form) in forms.drain(..).enumerate() {
            let form = match at {
                0 => form.to_string(),
                _ => format!("({{ {form} }})"),
            };
            let mut program = program.replacen(&old, &form, 1);
            if at == 0 && row.warned.contains("with a cast of the result") {
                let (before, rest) = program.split_once("let p: ").expect("the place");
                let (typed, after) = rest.split_once(';').expect("its value");
                let (ty, value) = typed.split_once(" = ").expect("its type");
                program = format!("{before}let p: {ty} = ({value}) as {ty};{after}");
            }
            written.push((format!("{}_{at}", row.name), program));
        }
        written
    };
    let all: Vec<_> = rows().into_iter().flat_map(forms).collect();
    assert!(all.len() > 70, "{} forms", all.len());
    each(&all, |(name, program)| {
        let main = format!("{program}\nfn main() -> i64 {{ return value() & 1; }}\n");
        let (status, log) = legs::check("old_bits_forms", name, &main);
        assert_eq!(status, 0, "{name}: {program}\n{log}");
        assert_eq!(said(&log), None, "{name}: {program}\n{log}");
    });
}

/// `a & b` is not cut by the type of its operands, and a sum below it still is.
#[test]
fn a_calculation_that_is_cut_is_named_and_no_other_one() {
    for (name, value, cut) in [
        ("sum_in_a_mask", "(a + b) & b", true),
        ("sum_beside_a_result", "(a & b) + a", true),
        ("sum_of_a_result", "(a & b) + 127", false),
        ("shift_of_a_result", "(a & b) << 1", false),
    ] {
        let main = format!(
            "fn main() -> i64 {{ let a: u8 = 250; let b: u8 = 201; let n: i64 = {value}; \
             return n & 1; }}\n"
        );
        let (status, log) = legs::check("old_bits_cut", name, &main);
        assert_eq!(status, 0, "{name}\n{log}");
        assert_eq!(log.contains("bits is cut before"), cut, "{name}\n{log}");
    }
}

/// The rows of the native back end over `&`, `|` and `^` of each width end with the same status in
/// a build with MLIR.
#[test]
fn the_rows_of_the_native_back_end_hold_with_mlir() {
    let rows = NATIVE.lines().filter(|line| line.starts_with("bit"));
    let rows: Vec<Vec<&str>> = rows.map(|line| line.split('\t').collect()).collect();
    assert!(rows.len() > 100, "{} rows", rows.len());
    each(&rows, |row| {
        let status = legs::mlir_exit("old_bits_native", row[0], row[2]);
        assert!(
            status.is_none_or(|got| got.to_string() == row[1]),
            "{}: {status:?}, not {}",
            row[0],
            row[1]
        );
    });
}
