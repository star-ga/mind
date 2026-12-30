// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

use super::super::elf_note::tests::elf_with_notes;
use super::{at_level, beside, check_trace_note, oracle_trace_hash};

type Hash = [u8; 32];

const USER: &str = "fn main() -> i64 {\n    return 3;\n}\n";

/// The verdict on an image whose trace note is `note`, with `std` as its one std text.
fn verdict(std: &[u8], note: [u8; 32]) -> Result<(), String> {
    let elf = elf_with_notes(&[(1, b"MIND\0", &note)]);
    let user = crate::parser::parse(USER).expect("the user module parses");
    let (blob, texts) = ((std, USER.as_bytes()), [std.to_vec()]);
    let (ran, early) = beside(&texts, (USER.as_bytes(), &user), true, |_| 7, |_| None);
    assert_eq!(ran, 7, "the compiler ran");
    let late = check_trace_note(&elf, (&texts, None), blob, &user, "p.mind");
    let early = check_trace_note(&elf, (&texts, early), blob, &user, "p.mind");
    assert_eq!(early, late, "the early hash changes no verdict");
    early
}

/// The early hash is the one of the whole std, and another one leaves the verdict to the whole std.
#[test]
fn the_hash_beside_the_compiler_is_the_one_of_the_whole_std() {
    let user = crate::parser::parse(USER).unwrap();
    let std = [b"fn helper() -> i64 {\n    return 1;\n}\n".to_vec()];
    let right = oracle_trace_hash(&std, &user).expect("the reference hash");
    let program = (USER.as_bytes(), &user);
    let early = beside(&std, program, true, |_| (), |_| None).1;
    assert_eq!(early, Some(right));
    for broken in [&b"const K i64 = 3;\n"[..], &b"\xff"[..]] {
        let none = beside(&[broken.to_vec()], program, true, |_| 8, |_| None);
        assert_eq!(none, (8, None));
    }
    let elf = elf_with_notes(&[(1, b"MIND\0", &right)]);
    let blob = (&std[0][..], USER.as_bytes());
    let verdict = check_trace_note(&elf, (&std, Some([7; 32])), blob, &user, "p.mind");
    assert_eq!(verdict, Ok(()));
}

#[test]
fn a_note_that_the_reference_cannot_recompute_does_not_stop_the_build() {
    let user = crate::parser::parse(USER).unwrap();
    for std in [&b"fn broken( -> \n"[..], &b"\xff"[..]] {
        oracle_trace_hash(&[std.to_vec()], &user).expect_err("control: no reference hash");
        assert_eq!(verdict(std, [7; 32]), Ok(()));
    }
}

#[test]
fn a_wrong_note_is_refused_and_the_right_one_passes() {
    let user = crate::parser::parse(USER).unwrap();
    let std = &b"fn helper() -> i64 {\n    return 1;\n}\n"[..];
    let right = oracle_trace_hash(&[std.to_vec()], &user).expect("the reference hash");
    assert_eq!(verdict(std, right), Ok(()));
    let mut wrong = right;
    wrong[31] ^= 1;
    let err = verdict(std, wrong).expect_err("a wrong note");
    assert!(err.contains("native.trace_note_mismatch"), "{err}");
}

/// A std function whose name the program takes counts as a pruned one: the hash is the one beside a
/// std function with another name.
#[test]
fn a_name_that_the_program_takes_from_std_changes_no_hash() {
    let text =
        "fn helper() -> i64 {\n    return 3;\n}\nfn main() -> i64 {\n    return helper();\n}\n";
    let user = crate::parser::parse(text).expect("the program parses");
    let hash = |name: &str| {
        let std = format!("fn {name}() -> i64 {{\n    return 1;\n}}\n");
        oracle_trace_hash(&[std.into_bytes()], &user).expect("the reference hash")
    };
    assert_eq!(hash("helper"), hash("another"));
}

/// The way without the std functions that the program can not reach gives the hash of the whole std
/// that this compiler ships, and each of the programs has another hash.
#[test]
fn the_short_way_gives_the_hash_of_the_whole_std() {
    let modules = super::super::frozen_std_seed_modules();
    let std = super::super::seed::std_seed_sources(&modules).expect("std texts");
    let whole: usize = std.iter().map(Vec::len).sum();
    let mut seen = std::collections::BTreeSet::new();
    for (body, most) in [
        ("return 3;", whole / 4),
        ("return string_len(\"abc\");", whole / 2),
        (
            "let v = vec_new(); let w = vec_push(v, 1); return vec_len(w);",
            whole,
        ),
        (
            "let v = vec_new(); let w = vec_push(v, 7); return w.len();",
            whole,
        ),
    ] {
        let text = format!("fn main() -> i64 {{\n    {body}\n}}\n");
        let user = crate::parser::parse(&text).expect("the program parses");
        let short = super::reached::shorten(&std, text.as_bytes(), &[]).expect("the short texts");
        let size: usize = short.hashed.iter().map(Vec::len).sum();
        assert!(size < most, "{body}: {size} of {whole} bytes stay");
        let hash = oracle_trace_hash(&std, &user).expect("the whole std");
        assert_eq!(oracle_trace_hash(&short.hashed, &user), Ok(hash), "{body}");
        assert!(seen.insert(hash), "two programs with one hash: {body}");
    }
}

/// The program has a function with the name of a std one: nothing that it reaches calls that name with
/// other arguments, so there is a hash. It is the one beside a std that has another name there.
// Mutant: the body of the std function counts as reached.
#[test]
fn an_own_function_with_a_name_of_std_reaches_no_std() {
    let modules = super::super::frozen_std_seed_modules();
    let std = super::super::seed::std_seed_sources(&modules).expect("std texts");
    let renamed = |text: &Vec<u8>| {
        let text = std::str::from_utf8(text).expect("a text");
        text.replace("vec_len", "vec_lex").into_bytes()
    };
    let renamed: Vec<Vec<u8>> = std.iter().map(renamed).collect();
    for (parameters, arguments, whole) in [
        ("a: i64", "1", true),
        ("a: i64, b: i64, c: i64", "1, 2, 3", false),
    ] {
        let text = format!(
            "pub fn vec_len({parameters}) -> i64 {{\n    return a;\n}}\nfn main() -> i64 {{\n    return vec_len({arguments});\n}}\n"
        );
        let user = crate::parser::parse(&text).expect("the program parses");
        let (_, early) = beside(&std, (text.as_bytes(), &user), false, |_| (), |()| None);
        let right = oracle_trace_hash(&renamed, &user).expect("no function of that name");
        assert_eq!(early, Some(right), "{arguments}");
        // The control: beside the whole std a call with another count has no hash.
        let reference = oracle_trace_hash(&std, &user);
        assert_eq!(reference.is_ok(), whole, "{arguments}: {reference:?}");
    }
}

/// Two functions, so that the text for a program that names one is not the whole one.
const WHOLE: &str =
    "fn helper() -> i64 {\n    return 1;\n}\nfn other() -> i64 {\n    return 2;\n}\n";

/// The std texts of each run of the compiler for the `program`, which wrote the note `wrote`.
fn runs_of(
    own: bool,
    program: &str,
    module: &str,
    wrote: impl Fn(Hash) -> (u32, Hash),
) -> Vec<String> {
    let std = [WHOLE.as_bytes().to_vec()];
    let user = crate::parser::parse(module).expect("the program parses");
    let right = oracle_trace_hash(&std, &user).expect("the reference hash");
    let runs = std::cell::RefCell::new(Vec::new());
    let compile = |std: &[Vec<u8>]| {
        let text = String::from_utf8(std.concat()).expect("text");
        runs.borrow_mut().push(text);
    };
    let program = (program.as_bytes(), &user);
    beside(&std, program, own, compile, |()| Some(wrote(right)));
    runs.into_inner()
}

fn runs(program: &str, module: &str, wrote: impl Fn(Hash) -> (u32, Hash)) -> Vec<String> {
    runs_of(true, program, module, wrote)
}

/// The compiler reads no body of a function of std for a program that names none. Only the hash of
/// the program ends the build there: with another note it reads the whole std.
// Mutants: a source note counts; a call of an empty function counts; `kept` or `own` is not asked.
#[test]
fn the_compiler_reads_the_std_that_the_program_names() {
    let whole = WHOLE.to_string();
    let short = "fn helper(){}\nfn other(){}\n".to_string();
    let right = |hash| (1, hash);
    assert_eq!(runs(USER, USER, right), std::slice::from_ref(&short));
    let both = [short, whole.clone()];
    // Under the line of the level the note covers the line too: that is still one run.
    let full = format!("{}\n{USER}", crate::parser::directives::OPT_FULL);
    let marked = super::super::seed::compiler_notes_level();
    let level = |hash| (1, at_level(hash, full.as_bytes(), marked));
    assert!(marked, "the shipped compiler binds the level");
    assert_eq!(runs(&full, USER, level), std::slice::from_ref(&both[0]));
    assert_eq!(runs(&full, USER, right), both, "the note without the level");
    assert_eq!(runs(USER, USER, |hash| (2, hash)), both, "a source note");
    assert_eq!(runs(USER, USER, |_| (1, [7; 32])), both, "another note");
    let calls = USER.replace('3', "helper()");
    assert_eq!(
        runs(&calls, &calls, right),
        std::slice::from_ref(&whole),
        "a named one"
    );
    // The text does not name the function that the lowering calls.
    assert_eq!(runs(USER, &calls, right), both, "a call of what is gone");
    // What the class of the trace hash does not have costs no second run.
    for other in [
        format!("const K: i64 = 3;\n{USER}"),
        format!("fn b(x: bool) -> i64 {{\n    return 1;\n}}\n{USER}"),
        USER.replace("return 3", "let a: [i64; 1] = [3]; return a[0]"),
    ] {
        assert_eq!(
            runs(&other, &other, right),
            std::slice::from_ref(&whole),
            "{other}"
        );
    }
    // Another compiler than the one that ships gets what it always got.
    assert_eq!(runs_of(false, USER, USER, right), [whole]);
}

/// The hash of a program outside of the class is computed only when the compiler wrote one.
// Mutant: the class is not asked before the hash.
#[test]
fn a_program_without_a_trace_hash_costs_none() {
    let std = [WHOLE.as_bytes().to_vec()];
    let early = |text: &str, wrote: Option<(u32, Hash)>| {
        let user = crate::parser::parse(text).expect("the program parses");
        beside(&std, (text.as_bytes(), &user), false, |_| (), |()| wrote).1
    };
    let outside = format!("const K: i64 = 3;\n{USER}");
    let user = crate::parser::parse(&outside).unwrap();
    let hash = oracle_trace_hash(&std, &user).ok();
    assert!(hash.is_some(), "the control: there is a hash to compute");
    assert_eq!(early(&outside, None), None);
    assert_eq!(early(&outside, Some((2, [7; 32]))), None);
    assert_eq!(early(&outside, Some((1, [7; 32]))), hash);
    assert!(early(USER, None).is_some(), "a program of the class");
}

/// A name of std in the text of the program keeps the function and what it calls.
#[test]
fn a_function_stays_with_all_that_it_calls() {
    let std = &b"#[protection]\npub fn a_top(n: i64) -> i64 {\n    low(n)\n}\n\nfn low(n: i64) -> i64 {\n    n // far(n)\n}\n\n\
        // a_far\nfn far(n: i64) -> i64 {\n    n\n}\nconst K: i64 = 3;\n"[..];
    let short = |program: &str| {
        let short =
            super::reached::shorten(&[std.to_vec()], program.as_bytes(), &[]).expect("a text");
        let text = |texts: Vec<Vec<u8>>| String::from_utf8(texts.concat()).expect("text");
        (text(short.hashed), text(short.compiled))
    };
    let none = short("fn main() -> i64 { return 1; }");
    let empty = "fn a_top(){}\nfn low(){}\nfn far(){}\nconst K: i64 = 3;\n";
    let gone = "0\n0\n0\nconst K: i64 = 3;\n";
    assert_eq!(none, (gone.to_string(), empty.to_string()));
    // A comment calls nothing, not in the program and not in std.
    for said in [
        "return 1; } // a_top(1)\n// x.top(), low, 0..far\n",
        r#"let s = "a \\"; return 1; } // a_top(1)"#,
    ] {
        assert_eq!(
            short(&format!("fn main() -> i64 {{ {said}")),
            none,
            "{said}"
        );
    }
    for program in [
        "a_top(1)",
        "x.top()",
        "// far\na_top(1) // far",
        "1 // far\na_top(1)",
        // Two strokes in a text start no comment, also behind a quote that does not end it.
        r#"f("http://x", a_top(1))"#,
        r#"f("a \" // b", a_top(1))"#,
        "f(\"a\n// b\", a_top(1))",
        "f('\"', a_top(1)) // far",
    ] {
        let (kept, compiled) = short(program);
        for text in [&kept, &compiled] {
            let has = |part: &str| text.contains(part);
            let top = has("#[protection]\npub fn a_top");
            assert!(top && has("fn low(n") && !has("fn far(n"), "{text}");
        }
    }
}

/// No hash from a short std when the program calls a function that went.
// Mutant: the reached functions are not compared with the ones that went.
#[test]
fn a_call_of_what_went_gives_no_hash() {
    let std = [WHOLE.as_bytes().to_vec()];
    let short = super::reached::shorten(&std, USER.as_bytes(), &[]).expect("the short texts");
    let hash = |text: &str| {
        let user = crate::parser::parse(text).expect("the program parses");
        super::trace_hash(&short.hashed, &user, &short.gone).is_ok()
    };
    assert!(hash(USER), "the control");
    assert!(!hash(&USER.replace('3', "helper()")));
}

/// The line of the level is a part of the note, for a compiler that has the mark and for no other.
#[test]
fn the_level_of_the_optimizer_is_a_part_of_the_note() {
    let line = "// mind: native_opt = full";
    let bound = crate::deps::mini_sha256(&[&[7; 32][..], line.as_bytes()].concat());
    for end in ["\n", "\r\n"] {
        let full = format!("{line}{end}{USER}");
        assert_eq!(at_level([7; 32], full.as_bytes(), true), bound, "{full:?}");
        assert_eq!(
            at_level([7; 32], full.as_bytes(), false),
            [7; 32],
            "no mark"
        );
    }
    for other in [
        USER.to_string(),
        format!("// a\n{line}\n{USER}"),
        format!("{line}x\n{USER}"),
    ] {
        assert_eq!(
            at_level([7; 32], other.as_bytes(), true),
            [7; 32],
            "{other:?}"
        );
    }
}
