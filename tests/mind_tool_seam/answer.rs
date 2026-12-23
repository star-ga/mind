// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bad image, a bad tool and a bad answer are errors, never a pass.

use super::support::{alone, records, row, script};
use libmind::build::native_bridge::tool::{TRAILING_WHITESPACE, Tool, push};

#[test]
fn an_image_that_is_not_its_pin_does_not_start() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let mark = dir.path().join("started");
    let image = format!("#!/bin/sh\n: > {}\n", mark.display()).into_bytes();
    let manifest = row("t", &image);
    let run = |image: &[u8], manifest: &str| {
        let tool = Tool {
            file: "t",
            image,
            manifest,
            ..TRAILING_WHITESPACE
        };
        tool.run(&[], &[]).expect_err("no answer")
    };
    let changed = |at: usize| {
        let mut image = image.clone();
        image[at] ^= 1;
        image
    };
    for at in [0, image.len() / 2, image.len() - 1] {
        let err = run(&changed(at), &manifest);
        assert!(
            err.contains("the manifest does not pin this image"),
            "{err}"
        );
    }
    assert!(run(&image[1..], &manifest).contains("does not pin"));
    // The row of another name or another size does not pin, also with the right SHA-256.
    let size = image.len();
    for other in [
        "# no row\n".to_string(),
        manifest.replacen('t', "u", 1),
        manifest.replacen(&size.to_string(), &(size + 1).to_string(), 1),
    ] {
        assert!(run(&image, &other).contains("does not pin"), "{other}");
    }
    assert!(!mark.exists(), "a refused image started");
    // Positive control: the same image with its own pin starts. It ends with no answer, and it
    // can end before its request is written, so only the start is certain.
    let err = run(&image, &manifest);
    assert!(!err.contains("does not pin") && mark.exists(), "{err}");

    let mut real = TRAILING_WHITESPACE.image.to_vec();
    real[5000] ^= 1;
    let real = Tool {
        image: &real,
        ..TRAILING_WHITESPACE
    };
    let err = real.run(&[], &[]).expect_err("a changed byte");
    assert!(
        err.contains("the manifest does not pin this image"),
        "{err}"
    );
}

#[test]
fn a_broken_answer_is_an_error() {
    let _alone = alone();
    let word = |v: u8| format!("\\{v:03o}\\0\\0\\0\\0\\0\\0\\0");
    let say = |bytes: &str| script(&format!("cat >/dev/null; printf '{bytes}'"), 60, 1 << 24);
    // Positive control: status 7 and the one record "hi".
    let good = format!("MINDANS1{}{}{}hi", word(10), word(7), word(2));
    let answer = say(&good).expect("a complete answer");
    assert_eq!(answer.status, 7);
    assert_eq!(records(&answer.body), vec![b"hi"]);
    for broken in [
        String::new(),
        "MINDANS1".to_string(),
        good.replace("ANS1", "ANS2"),
        good.replace("hi", "h"),
        good.replace("hi", "hi!"),
        format!("MINDANS1{}{}{}hi", word(10), word(0), word(3)),
        format!("MINDANS1{}{}{}hi", word(10), word(0), word(1)),
        format!("MINDANS1{}{}abcd", word(4), word(0)),
        // Cut, or continued, exactly between two records.
        format!("MINDANS1{}{}{}hi", word(20), word(0), word(2)),
        format!("MINDANS1{}{}{}hi", word(0), word(0), word(2)),
    ] {
        let err = say(&broken).expect_err(&broken);
        assert!(err.contains("the answer is broken"), "{broken}: {err}");
    }
    // The right answer from a tool that then fails is no answer.
    let fails = format!("cat >/dev/null; printf '{good}'; exit 3");
    let err = script(&fails, 60, 1 << 24).expect_err("status 3");
    assert!(err.contains("exited with status 3"), "{err}");
    let err = script("cat >/dev/null; echo text >&2", 60, 1 << 24).expect_err("stderr");
    assert!(err.contains("status 0") && err.contains("text"), "{err}");
}

#[test]
fn the_request_is_the_arguments_and_the_files() {
    let _alone = alone();
    // A tool that answers with its whole request as one record (45 + 2^20 bytes).
    let word = |v: u64| {
        let bytes = v.to_le_bytes();
        bytes.map(|b| format!("\\{b:03o}")).concat()
    };
    let size = 24 + 8 + 3 + 8 + 1 + 8 + (1 << 20);
    let head = format!("MINDANS1{}{}{}", word(size + 8), word(0), word(size));
    let answer = script(&format!("printf '{head}'; exec cat"), 60, 1 << 24).expect("the echo");
    let mut want = b"MINDREQ1".to_vec();
    want.extend((size - 24).to_le_bytes());
    want.extend(1u64.to_le_bytes());
    for record in [&b"arg"[..], b"p", &[b'x'; 1 << 20]] {
        push(&mut want, record);
    }
    assert!(records(&answer.body) == vec![&want[..]]);
    // This tool takes no argument, so it refuses one.
    let err = TRAILING_WHITESPACE.run(&[b"arg"], &[]);
    let err = err.expect_err("an argument");
    assert!(
        err.contains("status 2 (limit 120 s) this tool takes no argument"),
        "{err}"
    );
}
