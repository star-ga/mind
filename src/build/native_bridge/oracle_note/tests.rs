// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

use super::super::elf_note::tests::elf_with_notes;
use super::{beside, check_trace_note, oracle_trace_hash};

const USER: &str = "fn main() -> i64 {\n    return 3;\n}\n";

/// The verdict on an image whose trace note is `note`, with `std` as its one std text.
fn verdict(std: &[u8], note: [u8; 32]) -> Result<(), String> {
    let elf = elf_with_notes(&[(1, b"MIND\0", &note)]);
    let user = crate::parser::parse(USER).expect("the user module parses");
    let (blob, texts) = ((std, USER.as_bytes()), [std.to_vec()]);
    let (ran, early) = beside(&texts, USER.as_bytes(), &user, || 7);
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
    assert_eq!(beside(&std, USER.as_bytes(), &user, || ()).1, Some(right));
    for broken in [&b"const K i64 = 3;\n"[..], &b"\xff"[..]] {
        let none = beside(&[broken.to_vec()], USER.as_bytes(), &user, || 8);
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
        let short = super::reached::shorten(&std, text.as_bytes()).expect("the short texts");
        let size: usize = short.iter().map(Vec::len).sum();
        assert!(size < most, "{body}: {size} of {whole} bytes stay");
        let hash = oracle_trace_hash(&std, &user).expect("the whole std");
        assert_eq!(oracle_trace_hash(&short, &user), Ok(hash), "{body}");
        assert!(seen.insert(hash), "two programs with one hash: {body}");
    }
}

/// A name of std in the text of the program keeps the function and what it calls.
#[test]
fn a_function_stays_with_all_that_it_calls() {
    let std = &b"#[protection]\npub fn a_top(n: i64) -> i64 {\n    low(n)\n}\n\nfn low(n: i64) -> i64 {\n    n\n}\n\n\
        // a_far\nfn far(n: i64) -> i64 {\n    n\n}\nconst K: i64 = 3;\n"[..];
    let short = |program: &str| {
        let short = super::reached::shorten(&[std.to_vec()], program.as_bytes()).expect("a text");
        String::from_utf8(short.concat()).expect("text")
    };
    let none = short("fn main() -> i64 { return 1; }");
    assert_eq!(none, "0\n0\n0\nconst K: i64 = 3;\n");
    for program in ["a_top(1)", "x.top()"] {
        let kept = short(program);
        assert!(
            kept.contains("#[protection]\npub fn a_top") && kept.contains("fn low"),
            "{kept}"
        );
        assert!(!kept.contains("fn far"), "{kept}");
    }
}
