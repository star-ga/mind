// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use std::cell::Cell;
use std::fmt::Write;

use super::Names;
use crate::ast::TypeAnn;
use crate::type_checker::slice_abi::stored::types::Ty;
use crate::type_checker::{TypeEnv, check_module_types};

thread_local! {
    /// How often the name or the mark of an entry of the list was read.
    pub(super) static READ: Cell<usize> = const { Cell::new(0) };
}

/// The list as it was: each question walks all names. It is what [`Names`] has to answer.
#[derive(Default)]
struct Walked(Vec<(String, Ty, Option<Ty>)>);

impl Walked {
    fn place(&self, name: &str) -> Option<usize> {
        self.0.iter().rposition(|(own, ..)| own == name)
    }

    fn has_whole(&self) -> bool {
        self.0.iter().any(|(_, _, whole)| whole.is_some())
    }

    fn mark(&mut self, name: &str, whole: Ty) {
        if let Some((_, ty, mark)) = self.0.iter_mut().rev().find(|(own, ..)| own == name) {
            *mark = (*ty != whole).then_some(whole);
        }
    }
}

/// Numbers that are the same in each run.
struct Dice(u64);

impl Dice {
    fn roll(&mut self, sides: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % sides
    }
}

/// Scopes that open and end, names that hide each other, marks that are set, set again and taken away:
/// after each step the list says what a walk over all names says.
// Mutants: `truncate` leaves `marked` as it is, or `last`, or takes out a name that hides another one; `mark`
// does not count, or keeps the count when it takes a mark away.
#[test]
fn the_list_of_names_answers_as_a_walk_over_all_of_them() {
    let types = [TypeAnn::ScalarI64, TypeAnn::ScalarU32, TypeAnn::ScalarBool].map(Ty::Is);
    // 40 names: more than the short form of a table holds. The last one is never bound.
    let names: Vec<String> = (0..41).map(|n| format!("name{n}")).collect();
    let mut dice = Dice(0x9e37_79b9_7f4a_7c15);
    let mut said = [0usize; 4];
    for _ in 0..60 {
        let (mut list, mut old, mut scopes) = (Names::default(), Walked::default(), Vec::new());
        let used = [4, 12, 40][dice.roll(3)];
        for _ in 0..400 {
            let (name, ty) = (&names[dice.roll(used)], &types[dice.roll(3)]);
            match dice.roll(8) {
                0..=2 => {
                    list.bind(name, ty.clone(), false);
                    old.0.push((name.clone(), ty.clone(), None));
                }
                3 | 4 => {
                    list.mark(name, ty.clone());
                    old.mark(name, ty.clone());
                }
                5 => scopes.push(list.len()),
                _ => {
                    if let Some(mark) = scopes.pop() {
                        list.truncate(mark);
                        old.0.truncate(mark);
                    }
                }
            }
            assert_eq!(list.len(), old.0.len());
            assert_eq!(list.has_whole(), old.has_whole());
            said[usize::from(old.has_whole())] += 1;
            for name in &names {
                let place = old.place(name);
                assert_eq!(list.place(name), place, "{name}");
                let known = list.get(name).map(|bound| (&bound.ty, bound.whole()));
                let walked = place.map(|at| (&old.0[at].1, old.0[at].2.as_ref()));
                assert!(known == walked, "{name}");
                said[2 + usize::from(walked.is_some())] += 1;
            }
        }
    }
    // Each answer was given many times.
    assert!(said.iter().all(|times| *times > 1000), "{said:?}");
}

/// How often the check of `lines` lines, which `line` writes, reads a name or a mark.
fn read(head: &str, lines: usize, line: impl Fn(usize) -> String) -> usize {
    let mut source =
        format!("fn long(small: u32, byte: u8) -> i64 {{\n    let mut s: i64 = 0;\n{head}");
    (0..lines).for_each(|at| writeln!(source, "    {}", line(at)).expect("a text takes a line"));
    source.push_str("    return s;\n}\n");
    let module = crate::parser::parse(&source).expect("the program parses");
    let before = READ.get();
    let found = check_module_types(&module, &source, &TypeEnv::default());
    assert!(found.is_empty(), "{found:?}");
    READ.get() - before
}

/// A line of a long function costs the same at each place of it, and a loop in front whose counter had a mark
/// changes nothing: 300 lines more read as many entries as the 300 lines before them.
// Mutants: `has_whole` walks the list; `place` walks the list; `truncate` leaves `marked` as it is.
#[test]
fn a_long_function_reads_no_name_for_each_name() {
    let counted = "    for i in 0..small {\n        let kept = i;\n    }\n";
    let lines: [fn(usize) -> String; 4] = [
        |at| format!("let v{at} = {at};"),
        |at| format!("let v{at} = s + {at};"),
        |at| format!("let v{at} = byte & {};", at % 9),
        |at| format!("for i{at} in 0..small {{ s = s + i{at}; }}"),
    ];
    for line in lines {
        let costs = ["", counted].map(|head| {
            let [short, middle, long] = [300, 600, 900].map(|lines| read(head, lines, line));
            let text = format!("{}: {short} {middle} {long}", line(7));
            assert_eq!(long - middle, middle - short, "{text}");
            assert!(long - middle <= 300 * 40, "{text}");
            long - middle
        });
        assert_eq!(costs[0], costs[1], "behind a mark: {}", line(7));
    }
}
