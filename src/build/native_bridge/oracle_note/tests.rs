// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

use super::super::elf_note::tests::elf_with_notes;
use super::{check_trace_note, oracle_trace_hash};

const USER: &str = "fn main() -> i64 {\n    return 3;\n}\n";

/// The verdict on an image whose trace note is `note`, with `std` as its one std text.
fn verdict(std: &[u8], note: [u8; 32]) -> Result<(), String> {
    let elf = elf_with_notes(&[(1, b"MIND\0", &note)]);
    let user = crate::parser::parse(USER).expect("the user module parses");
    let blob = (std, USER.as_bytes());
    check_trace_note(&elf, &[std.to_vec()], blob, &user, "p.mind")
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
