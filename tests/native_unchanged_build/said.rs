// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A build that keeps its file says the same warnings as the build that wrote it, each one time, with
//! and without `--verbose`. A build that warned about the program writes no record: the next one is a
//! build too, and says it again.

#![cfg(unix)]

use crate::native_bridge_support::{MINDC, repo_path, run};
use crate::place::{PROGRAM, Place, copy_with};
use std::fs;

const LEVEL: &str = "native: functions back at level off: 1 (twice)";

/// A copy of `mindc` whose own compiler seed is a stand-in: it runs the real seed and then writes `says`
/// as a compiler does whose checks refused something. With the seed of the tree no program does that,
/// and with `MINDC_NATIVE_ELF` no build is kept.
fn mindc_that_says(place: &mut Place, says: &str) {
    let seed = repo_path("examples/mindc_mind/testdata/selfhost_loop/stage1.elf");
    let real = place.home.join("real.elf");
    copy_with(seed.as_ref(), &real, b"");
    let seed = fs::read(seed).expect("the seed");
    let real = real.display();
    let script = format!("#!/bin/sh\n'{real}' || exit\nprintf '{says}' >&2\nexit 0\n");
    let mut stand_in = script.into_bytes();
    stand_in.resize(seed.len(), b'\n');
    let mut mindc = fs::read(MINDC).expect("mindc");
    let at = mindc.windows(seed.len()).position(|w| w == seed);
    let at = at.expect("mindc holds the seed of the tree");
    mindc[at..at + seed.len()].copy_from_slice(&stand_in);
    place.mindc = place.home.join("mindc");
    fs::write(&place.mindc, mindc).expect("the copy");
    let mode = fs::metadata(MINDC).expect("mindc").permissions();
    fs::set_permissions(&place.mindc, mode).expect("its mode");
}

/// The lines behind the one that says `kept` or `wrote`.
fn behind(text: &str) -> Vec<&str> {
    let lines = text.lines().skip_while(|line| {
        !line.starts_with("native: kept ") && !line.starts_with("native: wrote ")
    });
    lines.skip(1).collect()
}

/// Mutants: the record holds the report without `--verbose` alone; a kept build says no report; it
/// says the one of the build and not the one that it was asked for.
#[test]
fn a_kept_build_says_what_the_optimiser_said() {
    let mut place = Place::new();
    let says = "opt.level.off twice\\nopt.dropped home twice\\nopt.dropped rows 12\\n";
    mindc_that_says(&mut place, says);
    // A new rule gives the second line a new number, so the build says how the line looks.
    let (_, text) = place
        .says(&["--verbose"])
        .unwrap_or_else(|text| panic!("{text}"));
    let said = behind(&text);
    let numbers = [
        "native: rewrites of loops dropped: ",
        " rows 1,",
        " home 1 (twice),",
    ];
    assert!(
        said.len() == 2 && numbers.iter().all(|n| said[1].contains(n)),
        "{text}"
    );
    let quiet = (&[][..], vec![LEVEL]);
    let verbose = (&["--verbose"][..], vec![LEVEL, said[1]]);
    for (first, second) in [(&quiet, &verbose), (&verbose, &quiet)] {
        let options = [first.0, &["--no-cache"]].concat();
        for (options, wanted, is_kept) in [
            (&options[..], &first.1, false),
            (first.0, &first.1, true),
            (second.0, &second.1, true),
            (first.0, &first.1, true),
        ] {
            let (kept, text) = place.says(options).unwrap_or_else(|text| panic!("{text}"));
            assert_eq!(kept, is_kept, "{options:?}: {text}");
            assert_eq!(behind(&text), *wanted, "{options:?}: {text}");
            assert_eq!(text.matches("back at level off").count(), 1, "{text}");
        }
    }
    assert_eq!(run(&fs::read(place.out()).expect("the image")), 7);
}

/// The compiler of the tree, at each level: with `--verbose` a kept build says each line of its build,
/// the last one too, and none without. Mutant: a part of the report stands outside of the record.
#[test]
fn a_kept_build_says_the_numbers_of_its_build() {
    let place = Place::new();
    // The word `&&` keeps a program out of the class with a trace hash, which gets all of std.
    let main = "fn twice(x: i64) -> i64 { if x > 0 && x < 9 { return x + x; } return x; }\n\
                fn main() -> i64 { return twice(3) + 1; }\n";
    place.write("main.mind", main);
    for (level, last) in [
        (&[][..], "native: rewrites of loops dropped: "),
        (
            &["--release"],
            "native: std functions that the program can not reach: ",
        ),
    ] {
        let says = |more: &[&str]| {
            let options = [level, more].concat();
            place.says(&options).unwrap_or_else(|text| panic!("{text}"))
        };
        let (kept, built) = says(&["--verbose", "--no-cache"]);
        let said = behind(&built);
        assert!(
            !kept && said.last().is_some_and(|line| line.starts_with(last)),
            "{built}"
        );
        let (kept, text) = says(&["--verbose"]);
        assert!(kept && behind(&text) == said, "{text}");
        let (kept, text) = says(&[]);
        assert!(kept && behind(&text).is_empty(), "{text}");
    }
}

/// The std modules outside of the seed, by the hash of their source: a kept build names those that
/// stand in its file, one time each. Mutant: the lines stand outside of the record.
#[test]
fn a_kept_build_names_the_std_modules_of_its_build() {
    let place = Place::new();
    let main = "import std.string_edit;\n\nfn main() -> i64 { return 7; }\n";
    place.write("main.mind", main);
    let head = "native: std modules of this build, by the hash of their source:";
    let named = |text: &str| -> Vec<String> {
        let has_hash = |line: &str| {
            line.split_once(' ')
                .is_some_and(|(_, hash)| hash.len() == 64)
        };
        let lines = text.lines().filter(|line| *line == head || has_hash(line));
        lines.map(String::from).collect()
    };
    for options in [&[][..], &["--verbose"]] {
        let says = |more: &[&str]| {
            let options = [options, more].concat();
            place.says(&options).unwrap_or_else(|text| panic!("{text}"))
        };
        let (kept, built) = says(&["--no-cache"]);
        let modules = named(&built);
        assert!(!kept && modules[0] == head, "{built}");
        assert!(modules[1].starts_with("program "), "{built}");
        assert!(modules[2].starts_with("std.string_edit "), "{built}");
        let note = format!("{}\n", modules[1..].join("\n"));
        let image = fs::read(place.out()).expect("the image");
        let holds = image.windows(note.len()).any(|w| w == note.as_bytes());
        assert!(holds, "the note of the image: {note}");
        for _ in 0..2 {
            let (kept, text) = says(&[]);
            assert!(kept, "{text}");
            assert_eq!(named(&text), modules, "{options:?}: {text}");
            assert_eq!(behind(&text), behind(&built), "{options:?}");
        }
    }
}

/// Mutant: a build that warned leaves a record.
#[test]
fn a_warning_about_the_program_is_said_by_each_build() {
    let no_value = "fn half(x: i64) -> i64 { if x > 2 { return x / 2; } }\n\
                    fn main() -> i64 { return half(14); }\n";
    let private_item = "import part;\n\nfn main() -> i64 { return hidden(); }\n";
    for (code, main, part, right) in [
        ("no_value", no_value, "", PROGRAM),
        (
            "private_item",
            private_item,
            "fn hidden() -> i64 { return 7; }\n",
            "import part;\n\nfn main() -> i64 { return 7; }\n",
        ),
    ] {
        let place = Place::new();
        if !part.is_empty() {
            place.write("part.mind", part);
        }
        for options in [&[][..], &["--verbose"]] {
            place.write("main.mind", main);
            let said: Vec<String> = (0..3)
                .map(|_| {
                    let (kept, text) = place.says(options).unwrap_or_else(|text| panic!("{text}"));
                    assert!(!kept, "{code}: {text}");
                    let word = format!("[{code}]");
                    assert_eq!(text.matches(&word).count(), 1, "{code}: {text}");
                    text
                })
                .collect();
            assert!(said[0] == said[1] && said[1] == said[2], "{code}: {said:?}");
            assert_eq!(run(&fs::read(place.out()).expect("the image")), 7, "{code}");
            // The control: nothing but the warning stops the record.
            place.write("main.mind", right);
            place.builds_after("no warning", options);
        }
    }
}
