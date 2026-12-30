// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What goes and what stays of the std texts. The runs of the compiler are in `tests/runs.rs`, the rows of the table
//! in `tests/table_rows.rs`.
//!
//! These tests go with the repair: the reader of reach in the self-hosted front end replaces it (`examples/mindc_mind/nb_std_trim.mind`).

use super::*;
use std::path::Path;

mod front_door;
#[cfg(unix)]
mod runs;
mod table_rows;

/// The first line of a program at the level full.
const FULL: &str = "// mind: native_opt = full\n";

/// The file `name` of this repository.
fn file(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The std modules of each build and their texts.
fn shipped() -> (Vec<&'static str>, Vec<Vec<u8>>) {
    let modules = super::super::frozen_std_seed_modules();
    let text = |module: &&str| file(&format!("std/{module}.mind")).into_bytes();
    let texts = modules.iter().map(text).collect();
    (modules, texts)
}

/// The std text for the `program` at the level full, one text for each module.
fn left(modules: &[&str], std: &[Vec<u8>], program: &str) -> Vec<String> {
    let region = format!("{FULL}{program}");
    let reach = Reach::when(true, modules, std, &[], region.as_bytes());
    assert!(
        reach.cut.is_some(),
        "the control: a cut was made: {program}"
    );
    let texts = reach.texts().iter();
    texts
        .map(|text| String::from_utf8(text.clone()).expect("text"))
        .collect()
}

/// The names of the functions in `texts`, in their order.
fn functions(texts: &[String]) -> Vec<String> {
    let lines = texts.iter().flat_map(|text| text.lines());
    let heads = lines.filter_map(|l| l.strip_prefix("pub ").unwrap_or(l).strip_prefix("fn "));
    heads
        .filter_map(|head| head.split('(').next())
        .map(str::to_string)
        .collect()
}

/// A program outside of the class with a trace hash, whose `main` gives back `value`.
fn gives(value: &str) -> String {
    format!("fn main() -> i64 {{ let a: [i64; 1] = [4]; return {value}; }}\n")
}

const FIRST: &str = "// The first module.\n\
    import std.second;\n\
    const LIMIT: i64 = 9;\n\
    pub fn low(x: i64) -> i64 {\n    x + 1\n}\n\n\
    // far is not named here\n\
    #[inline]\n\
    pub fn top(x: i64) -> i64 {\n    // deep is a word of a comment\n    low(x) * 2\n}\n\n\
    pub fn far(x: i64) -> i64 {\n    x - 3\n}\n\
    fn first_near(x: i64) -> i64 {\n    x\n}\n";
const SECOND: &str = "pub fn deep(x: i64) -> i64 {\n    x + 5\n}\n\
    pub fn second(x: i64) -> i64 {\n    x + 6\n}\n\
    pub fn vec_push(x: i64) -> i64 {\n    behind(x)\n}\n\
    fn behind(x: i64) -> i64 {\n    x + 7\n}\n";

/// The functions of [`FIRST`] and [`SECOND`] that stay for `program`.
fn stay(program: &str) -> Vec<String> {
    let std = [FIRST, SECOND].map(|text| text.as_bytes().to_vec());
    functions(&left(&["first", "second"], &std, program))
}

const OF_THE_COMPILER: [&str; 2] = ["vec_push", "behind"];
const OF_FIRST: [&str; 4] = ["low", "top", "far", "first_near"];
const OF_SECOND: [&str; 4] = ["deep", "second", "vec_push", "behind"];

/// How many whole functions went and how many stayed in the texts `left` of `std`. No other byte is
/// another one. A function has the attributes in front of it, and its gap has its line ends.
fn gaps(std: &[Vec<u8>], left: &[String]) -> (usize, usize) {
    let (mut gone, mut kept) = (0, 0);
    for (old, new) in std.iter().zip(left) {
        let old = std::str::from_utf8(old).expect("text");
        assert_eq!(old.len(), new.len());
        // The texts are formatted: a function begins at the left edge and ends at a lone brace.
        let (mut at, mut open) = (0, None);
        for line in old.split_inclusive('\n') {
            let here = at..at + line.len();
            at = here.end;
            let begins = ["#[", "fn ", "pub fn "].iter().any(|w| line.starts_with(w));
            if begins && open.is_none() {
                open = Some(here.start);
            }
            let Some(start) = open else {
                assert_eq!(&old[here.clone()], &new[here], "outside of a function");
                continue;
            };
            let one_line = line.contains("fn ") && line.trim_end().ends_with('}');
            if line.trim_end() != "}" && !one_line {
                continue;
            }
            open = None;
            let (old, new) = (&old[start..here.end], &new[start..here.end]);
            if old == new {
                kept += 1;
                continue;
            }
            gone += 1;
            assert!(new.trim().is_empty(), "a part of a function stays: {new:?}");
            let same = |(a, b): (u8, u8)| (a == b'\n') == (b == b'\n');
            assert!(old.bytes().zip(new.bytes()).all(same), "the lines: {old:?}");
        }
    }
    (gone, kept)
}

/// Whole functions go, no other byte of std changes, and a function that stays is the old one at its
/// old place: so each line and each column is the old one.
// Mutants: the attribute stays in front of a gap; a gap is shorter than its function; a line end goes.
#[test]
fn whole_functions_go_and_no_other_byte_moves() {
    let std = [FIRST, SECOND].map(|text| text.as_bytes().to_vec());
    let texts = left(&["first", "second"], &std, &gives("a[0]"));
    assert_eq!(gaps(&std, &texts), (6, 2));
    let (modules, std) = shipped();
    let texts = left(&modules, &std, &gives("string_len(\"abc\")"));
    let (gone, kept) = gaps(&std, &texts);
    assert!(gone > 700 && kept > 50, "{gone} went, {kept} stayed");
}

/// A function of std that only another one calls stays, and one that nothing calls goes.
// Mutant: the text of a function that stays is not read.
#[test]
fn a_function_behind_another_one_stays() {
    let mut wanted = vec!["low", "top"];
    wanted.extend(OF_THE_COMPILER);
    assert_eq!(stay(&gives("top(a[0])")), wanted);
    assert_eq!(stay(&gives("a[0]")), OF_THE_COMPILER, "nothing is named");
    assert_eq!(
        stay(&gives("top(LIMIT)")),
        wanted,
        "a constant is no function"
    );
}

/// A comment and a text for the user name no function, and the import of a std text names a module.
// Mutants: a comment is read; a string is read; the import of a std text is read.
#[test]
fn a_word_of_a_comment_or_of_a_string_is_no_use() {
    let program = "// far, deep and top\nfn main() -> i64 { print(\"far\"); return 0; }\n";
    assert_eq!(stay(program), OF_THE_COMPILER);
    let used = program.replace("return 0", "return far(0)");
    assert_eq!(stay(&used), ["far", "vec_push", "behind"], "the control");
}

/// With two functions of one name nobody asks which one is meant: both stay, in their order, and
/// with each of them its module.
// Mutants: the first one alone stays; the last one alone stays; the modules do not stay.
#[test]
fn each_definition_of_a_kept_name_stays() {
    let twin = "pub fn twin(x: i64) -> i64 {\n    x + 100\n}\n";
    let other = twin.replace("100", "200");
    let std = [
        format!("{FIRST}{twin}"),
        format!("{other}{SECOND}"),
        "fn third(x: i64) -> i64 {\n    x\n}\n".to_string(),
    ];
    let std = std.map(String::into_bytes);
    let modules = ["first", "second", "third"];
    let texts = left(&modules, &std, &gives("twin(a[0])"));
    let both = [&OF_FIRST[..], &["twin", "twin"], &OF_SECOND].concat();
    assert_eq!(functions(&texts), both);
    let whole = String::from_utf8(std[..2].concat()).expect("text");
    assert_eq!(texts[..2].concat(), whole, "both modules are whole");
    let none = functions(&left(&modules, &std, &gives("a[0]")));
    assert_eq!(none, OF_THE_COMPILER, "the control");
}

/// A name that can mean more than one function, or that is a piece of one, keeps each module that it
/// can mean.
// Mutants: a path, a method, a piece or a string of an attribute is read as one plain word.
#[test]
fn a_name_that_can_not_be_read_keeps_its_module() {
    let with = |module: &[&str], more: &[&str]| -> Vec<String> {
        module.iter().chain(more).map(|n| n.to_string()).collect()
    };
    let first = with(&OF_FIRST, &OF_THE_COMPILER);
    let second = with(&[], &OF_SECOND);
    for (value, wanted) in [
        ("first::nothing(a[0])", &first),
        ("somewhere::far(a[0])", &first),
        ("somewhere::near(a[0])", &first),
        ("first.nothing(a[0])", &first),
        ("a[0].near()", &first),
        ("second.far(a[0])", &with(&OF_FIRST, &OF_SECOND)),
        ("a[0].deep(1)", &second),
        ("de$x(a[0])", &second),
        ("x\\ear(a[0])", &first),
    ] {
        assert_eq!(&stay(&gives(value)), wanted, "{value}");
    }
    let attribute = |text: &str| format!("#[calls(\"{text}\")]\n{}", gives("a[0]"));
    assert_eq!(stay(&attribute("deep")), second);
    assert_eq!(stay(&attribute("other")), OF_THE_COMPILER, "the control");
    // A range, a field and a type name nothing.
    for value in ["max(0..nothing(1))", "a[0].near", "a[0] as i64"] {
        assert_eq!(stay(&gives(value)), OF_THE_COMPILER, "{value}");
    }
}

/// Only the level full cuts, only a program without a trace hash, and only a shipped text.
// Mutants: one of the questions is not asked.
#[test]
fn each_other_build_gets_the_whole_text() {
    let std = [FIRST, SECOND].map(|text| text.as_bytes().to_vec());
    let modules = ["first", "second"];
    let texts = |on: bool, others: &[usize], region: &str| {
        let reach = Reach::when(on, &modules, &std, others, region.as_bytes());
        assert_eq!(reach.report(false), None, "no word without `verbose`");
        let same = std::ptr::eq(reach.texts(), &std[..]);
        assert_eq!(reach.report(true).is_none(), same);
        (!same).then(|| reach.texts().concat())
    };
    let program = gives("a[0]");
    let full = format!("{FULL}{program}");
    assert!(texts(true, &[], &full).is_some(), "the control");
    assert_eq!(texts(false, &[], &full), None, "the switch");
    assert_eq!(texts(true, &[], &program), None, "the level off");
    let numbers = format!("{FULL}fn main() -> i64 {{ return 3; }}\n");
    assert_eq!(
        texts(true, &[], &numbers),
        None,
        "a program with a trace hash"
    );
    let long = format!("{full}//{}\n", "-".repeat(MOST));
    assert_eq!(texts(true, &[], &long), None, "a long program");
    for broken in ["let s = \"no end", "let c = 'ab';"] {
        assert_eq!(
            texts(true, &[], &format!("{full}{broken}\n")),
            None,
            "{broken}"
        );
    }
    // A text of std that is not the shipped one is no text that anybody looked at.
    let other = texts(true, &[0], &full).expect("the other module is cut");
    assert!(other.starts_with(FIRST.as_bytes()), "nothing of it goes");
    assert!(other.len() == std.concat().len() && other != std.concat());
}

#[test]
fn only_the_word_off_turns_it_off() {
    let is_off = |value: Option<&str>| super::is_off(value.map(Into::into));
    assert_eq!(SWITCH, "MINDC_NATIVE_REACH");
    assert!(is_off(Some("off")));
    assert!(!is_off(None) && !is_off(Some("")) && !is_off(Some("on")));
    assert!(file("docs/cli.md").contains("`MINDC_NATIVE_REACH=off`"));
}

/// Each file of this repair says what replaces it.
#[test]
fn each_file_names_its_replacement() {
    let part = "examples/mindc_mind/nb_std_trim.mind";
    assert!(file(part).contains("nbst_trim"), "the control");
    let folder = "src/build/native_bridge/reach";
    for name in [
        ".rs",
        "/table.rs",
        "/text.rs",
        "/walk.rs",
        "/tests.rs",
        "/tests/front_door.rs",
        "/tests/runs.rs",
        "/tests/table_rows.rs",
    ] {
        let text = file(&format!("{folder}{name}"));
        let lines = text.lines();
        let head = lines.take_while(|line| line.is_empty() || line.starts_with("//"));
        let named = head.filter(|line| line.contains("replaces it") && line.contains(part));
        assert_eq!(named.count(), 1, "{folder}{name}");
    }
}
