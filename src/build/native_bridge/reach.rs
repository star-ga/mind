// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The std text for the compiler at the level full: without the functions that the program can not
//! reach, so that the compiler has less to read.
//!
//! Smallest repair in the host: the reader of reach in the self-hosted front end replaces it (`examples/mindc_mind/nb_std_trim.mind`).
//!
//! Whole functions go, and blanks stand in their place (`text`), so each line and each column of a
//! message is that of the whole text. What stays: all that the text of the program names, with what
//! that names (`walk`), and what the compiler itself needs (`table`). The image does not change: its
//! source note is checked against the text that the compiler got and becomes the note of the whole
//! text. When the compiler refuses, it runs again with the whole text, and that run alone counts.
//!
//! A program that can have a trace hash gets the whole text: that hash counts the functions of std.

use super::{child, elf_note, oracle_note};
use std::cell::Cell;

mod table;
mod text;
mod walk;

use text::Text;

/// `off` hands over the whole text at each level.
const SWITCH: &str = "MINDC_NATIVE_REACH";

/// A longer program gets the whole text. This many bytes and all of std have fewer tokens than the
/// least limit of the compiler (`nb_stack_budget.mind`), so no limit judges the two texts apart.
const MOST: usize = 512 << 10;

/// One run of the compiler, and the path text of its ELF.
type Ran = (child::ChildRun, String);

/// The std texts without the functions that went, and how many of them there are.
struct Cut {
    texts: Vec<Vec<u8>>,
    gone: usize,
    all: usize,
}

/// The std texts of one build.
pub(super) struct Reach<'t> {
    whole: &'t [Vec<u8>],
    region: &'t [u8],
    cut: Option<Cut>,
    /// The runs with the whole text that only the cut made necessary.
    again: Cell<usize>,
}

/// The texts `whole` of the std `modules` without what the program `region` can not reach. The modules
/// `others` are not the shipped ones: nothing of them goes. `None`: a text has a form that has no
/// reader here.
fn cut(modules: &[&str], whole: &[Vec<u8>], others: &[usize], region: &[u8]) -> Option<Cut> {
    let texts: Option<Vec<Text>> = whole.iter().map(|text| Text::read(text)).collect();
    let texts = texts?;
    let kept = walk::kept(modules, &texts, others, &text::tokens(region)?);
    let each = || kept.iter().flatten();
    Some(Cut {
        texts: texts
            .iter()
            .zip(&kept)
            .map(|(text, kept)| text.without(|at| !kept[at]))
            .collect(),
        gone: each().filter(|kept| !**kept).count(),
        all: each().count(),
    })
}

fn ended_well(run: &child::ChildRun) -> bool {
    run.failure.is_none() && matches!(&run.reaped, child::Reaped::Exited(s) if s.success())
}

/// What the user sees of a refusal: the status and the words of the compiler.
fn told(run: &child::ChildRun) -> (String, Option<[&[u8]; 2]>) {
    let words = run.stderr.as_ref().map(|c| [&c.head[..], &c.tail[..]]);
    (child::describe_reaped(&run.reaped), words)
}

fn is_off(switch: Option<std::ffi::OsString>) -> bool {
    switch.is_some_and(|value| value == "off")
}

fn is_full(region: &[u8]) -> bool {
    let set = |text| crate::parser::directives::active_set(text) & 1 != 0;
    std::str::from_utf8(region).is_ok_and(set)
}

impl<'t> Reach<'t> {
    /// The std texts `whole` for the program `region`, which is the text for the compiler.
    pub(super) fn of(
        modules: &[&str],
        whole: &'t [Vec<u8>],
        others: &[usize],
        region: &'t [u8],
    ) -> Self {
        let on = !is_off(std::env::var_os(SWITCH));
        Self::when(on, modules, whole, others, region)
    }

    fn when(
        on: bool,
        modules: &[&str],
        whole: &'t [Vec<u8>],
        others: &[usize],
        region: &'t [u8],
    ) -> Self {
        let on = on
            && region.len() <= MOST
            && is_full(region)
            && oracle_note::never_has_trace_hash(region);
        let cut = on.then(|| cut(modules, whole, others, region)).flatten();
        Self {
            whole,
            region,
            cut,
            again: Cell::new(0),
        }
    }

    /// The std texts that the compiler gets first.
    pub(super) fn texts(&self) -> &[Vec<u8>] {
        self.cut.as_ref().map_or(self.whole, |cut| &cut.texts)
    }

    /// `run` the compiler for the texts `std`: those of the whole std are cut first.
    pub(super) fn compile(&self, std: &[Vec<u8>], run: impl Fn(&[Vec<u8>]) -> Ran) -> Ran {
        let cut = self.cut.as_ref().filter(|_| std::ptr::eq(std, self.whole));
        let Some(cut) = cut else {
            return run(std);
        };
        let (mut first, elf) = run(&cut.texts);
        // A compiler that hangs is stopped after a time: that is not waited for two times.
        let by_itself = matches!(&first.reaped, child::Reaped::Exited(_));
        if !by_itself || self.notes_the_whole(&mut first, cut) {
            return (first, elf);
        }
        let second = run(std);
        let equal = !ended_well(&second.0) && told(&first) == told(&second.0);
        self.again.set(self.again.get() + usize::from(!equal));
        second
    }

    /// Did the `run` for `cut` give an image? Its source note then becomes the one of the whole text.
    /// The compiler hashes the text that it gets, so a note of another text is no answer.
    fn notes_the_whole(&self, run: &mut child::ChildRun, cut: &Cut) -> bool {
        if !ended_well(run) {
            return false;
        }
        let Some(image) = run.stdout.as_mut() else {
            return false;
        };
        // A stand-in for the compiler writes no note (`native.trace_note_absent`).
        let Some(note) = elf_note::provenance_note_of_elf(image) else {
            return true;
        };
        if note != (2, oracle_note::source_note(&cut.texts, self.region)) {
            return false;
        }
        let places = image.windows(note.1.len()).enumerate();
        let mut places = places.filter(|(_, bytes)| *bytes == note.1);
        let (Some((at, _)), None) = (places.next(), places.next()) else {
            return false;
        };
        let whole = oracle_note::source_note(self.whole, self.region);
        image[at..at + whole.len()].copy_from_slice(&whole);
        true
    }

    /// For `verbose`: what went, and the second runs that the cut made necessary.
    pub(super) fn report(&self, verbose: bool) -> Option<String> {
        let cut = self.cut.as_ref().filter(|_| verbose)?;
        Some(format!(
            "native: std functions that the program can not reach: {} of {} left out, second runs with the whole text: {}",
            cut.gone,
            cut.all,
            self.again.get()
        ))
    }

    /// The end of a build that the compiler refused with `code`.
    pub(super) fn leave(&self, code: i32, verbose: bool) -> ! {
        self.report(verbose)
            .iter()
            .for_each(|line| eprintln!("{line}"));
        std::process::exit(code)
    }
}

#[cfg(test)]
mod tests;
