// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The run of the compiler on a cut text: the image, its note, a refusal and the second run. A
//! stand-in gives each end that a run can have, and the compiler of this tree builds small programs.
//!
//! These tests go with the repair: the reader of reach in the self-hosted front end replaces it (`examples/mindc_mind/nb_std_trim.mind`).

use super::super::super::elf_note::tests::elf_with_notes;
use super::*;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::os::unix::process::ExitStatusExt as _;
use std::process::ExitStatus;

/// An end of the compiler: the wait status, the image and the words.
fn ran(status: i32, image: &[u8], words: &str) -> Ran {
    let run = child::ChildRun {
        failure: None,
        reaped: child::Reaped::Exited(ExitStatus::from_raw(status)),
        stdout: Some(image.to_vec()),
        stderr: Some(child::BoundedCapture {
            head: words.as_bytes().to_vec(),
            tail: Vec::new(),
            dropped: 0,
        }),
    };
    (run, "compiler".to_string())
}

const REFUSED: i32 = 3 << 8;
const SEGV: i32 = 11;

struct Seen {
    /// The std text of each run was the whole one.
    whole: Vec<bool>,
    status: Option<i32>,
    image: Vec<u8>,
    words: String,
    again: usize,
}

fn std() -> [Vec<u8>; 2] {
    [FIRST, SECOND].map(|text| text.as_bytes().to_vec())
}

/// What a build sees when the compiler answers with `end` for the std texts and the program.
fn build(end: impl Fn(&[Vec<u8>], &[u8]) -> Ran) -> Seen {
    let (std, region) = (std(), format!("{FULL}{}", gives("top(a[0])")));
    let reach = Reach::when(true, &["first", "second"], &std, &[], region.as_bytes());
    assert!(reach.cut.is_some(), "the control: a cut was made");
    let whole = RefCell::new(Vec::new());
    let (run, _) = reach.compile(&std, |texts| {
        whole.borrow_mut().push(texts == std);
        end(texts, region.as_bytes())
    });
    let child::Reaped::Exited(status) = run.reaped else {
        panic!("the compiler ended by itself");
    };
    let line = reach.report(true).expect("the report");
    let again = reach.again.get();
    assert_eq!(
        line,
        format!(
            "native: std functions that the program can not reach: 4 of 8 left out, second runs with the whole text: {again}"
        )
    );
    Seen {
        whole: whole.into_inner(),
        status: status.code(),
        image: run.stdout.expect("the image"),
        words: String::from_utf8(run.stderr.expect("the words").head).expect("text"),
        again,
    }
}

fn noted(kind: u32, note: [u8; 32]) -> Vec<u8> {
    [
        elf_with_notes(&[(kind, b"MIND\0", &note)]),
        b"the code".to_vec(),
    ]
    .concat()
}

/// The note of the image is the one of the whole text, and no other byte of the image changes.
// Mutants: the note stays the one of the cut text; the note is written without a look at the old one.
#[test]
fn the_note_is_the_one_of_the_whole_text() {
    let own = |texts: &[Vec<u8>], region: &[u8]| {
        ran(0, &noted(2, oracle_note::source_note(texts, region)), "")
    };
    let seen = build(own);
    let region = format!("{FULL}{}", gives("top(a[0])"));
    let right = oracle_note::source_note(&std(), region.as_bytes());
    assert_eq!(seen.whole, [false], "one run");
    assert_eq!(seen.image, noted(2, right));
    assert_eq!(seen.again, 0);
    // The oracle of the bridge reads the whole text and agrees.
    let user = crate::parser::parse(&region).expect("the program parses");
    let blob = crate::build::native_image::compose_std_blob(&std());
    let source = (blob.as_bytes(), region.as_bytes());
    let check =
        |elf: &[u8]| oracle_note::check_trace_note(elf, (&std(), None), source, &user, "p.mind");
    assert_eq!(check(&seen.image), Ok(()));
    // The control: the note that the compiler wrote is another one.
    let cut = Reach::when(true, &["first", "second"], &std(), &[], region.as_bytes()).cut;
    let wrote = oracle_note::source_note(&cut.expect("a cut").texts, region.as_bytes());
    assert!(check(&noted(2, wrote)).is_err());
}

/// An image whose note is not the one of the text that the compiler got is no answer: the whole
/// text decides. An image without a note is the one of a stand-in and stays as it is.
// Mutants: a trace hash counts; another source note counts; a note that stands two times counts.
#[test]
fn an_image_with_another_note_is_made_from_the_whole_text() {
    let other = |kind: u32| {
        move |texts: &[Vec<u8>], region: &[u8]| {
            let right = oracle_note::source_note(texts, region);
            let note = if *texts == std() { right } else { [7; 32] };
            ran(0, &noted(kind, note), "")
        }
    };
    for kind in [1, 2] {
        let seen = build(other(kind));
        assert_eq!((seen.whole, seen.again), (vec![false, true], 1), "{kind}");
    }
    let twice = build(|texts, region| {
        let note = oracle_note::source_note(texts, region);
        ran(0, &[noted(2, note), note.to_vec()].concat(), "")
    });
    assert_eq!((twice.whole, twice.again), (vec![false, true], 1));
    let none = build(|_, _| ran(0, b"\x7fELF without a note", ""));
    assert_eq!((none.whole, none.again), (vec![false], 0));
    assert_eq!(none.image, b"\x7fELF without a note");
}

/// A program that the compiler refuses for a reason of its own: the words and the status are those of
/// the whole text, and nothing is wrong with the cut.
// Mutants: the refusal of the cut text is told; an equal refusal counts.
#[test]
fn an_equal_refusal_is_no_fault_of_the_cut() {
    let words = "error[native-lane]: line 4, column 12\n";
    for status in [REFUSED, SEGV] {
        let seen = build(|_, _| ran(status, b"", words));
        assert_eq!((seen.whole, seen.again), (vec![false, true], 0));
        assert_eq!(seen.words, words);
        assert_eq!(seen.status, ExitStatus::from_raw(status).code());
    }
}

/// A refusal that only the cut text gets is counted, and the user sees the end of the whole text.
// Mutants: no second run; the second run is not counted.
#[test]
fn a_refusal_of_the_cut_text_alone_is_counted() {
    let only = |whole: Ran| {
        let whole = RefCell::new(Some(whole));
        build(move |texts, _| match *texts == std() {
            true => whole
                .borrow_mut()
                .take()
                .expect("one run with the whole text"),
            false => ran(REFUSED, b"", "cut\n"),
        })
    };
    let built = only(ran(0, b"\x7fELF the image", ""));
    assert_eq!((built.whole, built.again), (vec![false, true], 1));
    assert_eq!(built.image, b"\x7fELF the image");
    for (status, words) in [(REFUSED, "whole\n"), (4 << 8, "cut\n"), (SEGV, "cut\n")] {
        let other = only(ran(status, b"", words));
        assert_eq!((other.whole, other.again), (vec![false, true], 1));
        assert_eq!(other.words, words, "the words of the whole text");
        assert_eq!(other.status, ExitStatus::from_raw(status).code());
    }
}

/// A run with other std texts than the whole ones is the caller's own, and a compiler that hangs is
/// waited for one time.
// Mutants: each run gets the cut text; a stopped compiler starts again.
#[test]
fn another_run_stays_as_it_is() {
    let (std, region) = (std(), format!("{FULL}{}", gives("top(a[0])")));
    let reach = Reach::when(true, &["first", "second"], &std, &[], region.as_bytes());
    let got = RefCell::new(Vec::new());
    let run = |texts: &[Vec<u8>]| {
        got.borrow_mut().push(texts.to_vec());
        ran(REFUSED, b"", "")
    };
    let empty = vec![b"fn low(){}\n".to_vec()];
    reach.compile(&empty, run);
    reach.compile(&[], run);
    assert_eq!(got.take(), [empty, vec![]]);
    let runs = Cell::new(0);
    reach.compile(&std, |_| {
        runs.set(runs.get() + 1);
        let (mut run, elf) = ran(9, b"", "");
        run.reaped = child::Reaped::KilledAfterGrace {
            grace: std::time::Duration::from_secs(5),
            status: ExitStatus::from_raw(9),
        };
        (run, elf)
    });
    assert_eq!(runs.get(), 1);
}

/// The compiler of this tree on a std of two small modules.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod with_the_compiler {
    use super::super::super::super::{outcome, seed};
    use super::*;
    use crate::build::native_image::{compose_image_with_layout, compose_std_blob};

    fn compiled(texts: &[Vec<u8>], region: &str) -> Ran {
        let user = [region.as_bytes().to_vec()];
        let image = compose_image_with_layout(&compose_std_blob(texts), &user, None);
        let (seed, _) = seed::for_early_run(false).expect("the compiler of this tree");
        loop {
            let command = crate::project::child_env::command(seed.path());
            match outcome::run_piped(command, &image.bytes, u64::MAX, None) {
                // Another test starts a process while the file is written: it is open there for a moment.
                Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                run => return (run.expect("a run"), String::new()),
            }
        }
    }

    /// The status, the image and the words of a run.
    fn told(run: &child::ChildRun) -> (String, Vec<u8>, String) {
        let words = run.stderr.as_ref().expect("the words");
        let words = [&words.head[..], &words.tail[..]].concat();
        let words = String::from_utf8(words).expect("text");
        let image = run.stdout.clone().expect("the image");
        (child::describe_reaped(&run.reaped), image, words)
    }

    /// Build `region` with the whole text and with the cut one: equal ends, one run for an image and
    /// no fault of the cut. Gives back the number of runs and the end.
    fn both(std: &[Vec<u8>], region: &str) -> (usize, (String, Vec<u8>, String)) {
        let whole = told(&compiled(std, region).0);
        let modules = &["first", "second", "third"][..std.len()];
        let reach = Reach::when(true, modules, std, &[], region.as_bytes());
        assert!(
            reach.cut.as_ref().is_some_and(|cut| cut.gone > 0),
            "{region}"
        );
        let runs = Cell::new(0);
        let (run, _) = reach.compile(std, |texts| {
            runs.set(runs.get() + 1);
            compiled(texts, region)
        });
        let cut = told(&run);
        assert_eq!((&whole.0, &whole.2), (&cut.0, &cut.2), "{region}");
        assert!(whole.1 == cut.1, "the image of {region}");
        assert_eq!(reach.again.get(), 0, "{region}");
        (runs.get(), cut)
    }

    /// The five planted programs that the compiler builds: a function behind another one, a function of
    /// the compiler, two definitions of one name, a word of a comment and of a string, and an import
    /// that keeps a module. Each image is the one of the whole text, with the note of the whole text.
    #[test]
    fn the_image_is_the_one_of_the_whole_text() {
        let twin = "pub fn twin(x: i64) -> i64 {\n    x + 100\n}\n";
        let std = [
            format!("{FIRST}{twin}"),
            format!("{SECOND}{}", twin.replace("100", "200")),
            "fn third(x: i64) -> i64 {\n    x\n}\n".to_string(),
        ];
        let std = std.map(String::into_bytes);
        let mut images = BTreeSet::new();
        for program in [
            gives("top(a[0])"),
            "fn main() -> i64 { let mut v: array<i64> = [1, 2]; v.push(5); return v.len(); }\n"
                .to_string(),
            gives("twin(a[0])"),
            "// far\nfn main() -> i64 { print(\"far\"); return 0; }\n".to_string(),
            format!("import std.first as f;\n{}", gives("far(a[0])")),
        ] {
            let region = format!("{FULL}{program}");
            let (runs, (status, image, words)) = both(&std, &region);
            assert_eq!((runs, &words[..]), (1, ""), "{program}: {status}");
            let note = elf_note::provenance_note_of_elf(&image);
            let whole = oracle_note::source_note(&std, region.as_bytes());
            assert_eq!(note, Some((2, whole)), "{program}");
            images.insert(image);
        }
        assert_eq!(images.len(), 5, "the control: five programs");
    }

    /// A refusal of the compiler names the same place with and without the cut, in the program and in
    /// std, and it is no fault of the cut. The name that has no reader is refused too.
    #[test]
    fn a_refusal_names_the_same_place() {
        let bad = "pub fn bad(x: i64) -> i64 {\n    nowhere(x)\n}\n";
        let std = [FIRST.to_string(), format!("{SECOND}{bad}")].map(String::into_bytes);
        for (program, word) in [
            (
                "fn main() -> i64 {\n    let s: String = \"ab\";\n    return s * 2;\n}\n"
                    .to_string(),
                "at line 4, column 12",
            ),
            (gives("bad(a[0])"), "in fn `bad`"),
            (
                gives("first::far(a[0])"),
                "(lane.call.unknown) in fn `main` at line 2",
            ),
        ] {
            let (runs, (status, image, words)) = both(&std, &format!("{FULL}{program}"));
            assert!(
                image.is_empty() && words.contains(word),
                "{status}: {words}"
            );
            assert_eq!(runs, 2, "{program}");
        }
    }

    /// A cut that goes too deep never gives another program: the compiler refuses the call, the whole
    /// text gives the image, and the report counts it.
    // Mutant: a function that went leaves an empty one behind.
    #[test]
    fn a_cut_that_is_too_deep_is_refused_and_counted() {
        let (std, region) = (std(), format!("{FULL}{}", gives("top(a[0])")));
        let whole = told(&compiled(&std, &region).0);
        for name in ["low", "top"] {
            let mut reach = Reach::when(true, &["first", "second"], &std, &[], region.as_bytes());
            let first = Text::read(&std[0]).expect("the text");
            let place = first
                .functions
                .iter()
                .position(|f| f.name == name.as_bytes());
            let cut = reach.cut.as_mut().expect("a cut");
            cut.texts[0] = first.without(|at| Some(at) == place);
            let refused = told(&compiled(&cut.texts, &region).0);
            assert!(refused.2.contains("(lane.call.unknown)"), "{}", refused.2);
            let (run, _) = reach.compile(&std, |texts| compiled(texts, &region));
            assert!(told(&run) == whole, "the end is the one of the whole text");
            let line = reach.report(true).expect("the report");
            assert!(
                line.ends_with("second runs with the whole text: 1"),
                "{line}"
            );
        }
    }
}
