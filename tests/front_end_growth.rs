// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The work of the front end grows with the program and not with its square.
//!
//! A program of four times the size may take about four times the allocations. A table of the
//! whole module that is copied for each function, or a table of all locals that is copied for
//! each branch, gives about sixteen times. The count of the allocations does not depend on the
//! load of the machine, so the limit is a number and no time.

#![cfg(feature = "std-surface")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write;

use libmind::diagnostics::{Diagnostic, Severity};

struct Counting;

thread_local! {
    static COUNT: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

fn one_more(size: usize) {
    // A thread that ends has no counter any more.
    let _ = COUNT.try_with(|count| count.set(count.get() + 1));
    let _ = BYTES.try_with(|bytes| bytes.set(bytes.get() + size));
}

// SAFETY: every call goes to `System` with the same arguments; only two counters are added.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        one_more(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn counted<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = COUNT.get();
    let value = work();
    (value, COUNT.get() - before)
}

/// The allocations of the check and of the lowering of `source`, and whether both take it. A
/// warning is no refusal.
fn work(source: &str) -> ([usize; 2], bool) {
    let module = libmind::parser::parse(source).expect("the program parses");
    let (found, check) =
        counted(|| libmind::type_checker::check_module_types(&module, source, &Default::default()));
    let refused = |one: &Diagnostic| one.severity == Severity::Error;
    let (ir, lower) = counted(|| libmind::eval::lower_to_ir(&module));
    ([check, lower], !found.iter().any(refused) && ir.is_ok())
}

/// [`work`] of a program that both take.
fn cost(source: &str) -> [usize; 2] {
    let (cost, taken) = work(source);
    assert!(taken, "refused: {source}");
    cost
}

/// How many times the work of `n` parts the work of `4 * n` parts is, for the check and for the
/// lowering, in hundredths.
fn growth(name: &str, program: impl Fn(usize) -> String, n: usize) -> [usize; 2] {
    // The tables of std are made once for the process.
    cost(&program(2));
    let (small, large) = (cost(&program(n)), cost(&program(4 * n)));
    let times = [0, 1].map(|phase| large[phase] * 100 / small[phase].max(1));
    println!(
        "{name}: {n} parts {small:?}, {} parts {large:?}, times {times:?} / 100",
        4 * n
    );
    times
}

fn repeated(n: usize, one: impl Fn(&mut String, usize)) -> String {
    let mut text = String::new();
    (0..n).for_each(|i| one(&mut text, i));
    text
}

fn functions(n: usize) -> String {
    repeated(n, |out, i| {
        let call = if i == 0 {
            "c".to_string()
        } else {
            format!("go{}(c, b)", i - 1)
        };
        writeln!(
            out,
            "fn go{i}(a: i64, b: i64) -> i64 {{\n    let c: i64 = a + b * {i};\n    \
             if c > 10 {{\n        return c - 1;\n    }}\n    return {call};\n}}"
        )
        .unwrap();
    })
}

fn records(n: usize) -> String {
    repeated(n, |out, i| {
        writeln!(
            out,
            "struct P{i} {{\n    x: i64,\n    y: i64,\n}}\nfn go{i}(p: P{i}) -> i64 {{\n    \
             return p.x + p.y;\n}}"
        )
        .unwrap();
    })
}

fn enums(n: usize) -> String {
    repeated(n, |out, i| {
        writeln!(
            out,
            "enum E{i} {{\n    A{i},\n    B{i}(i64),\n}}\nfn go{i}(e: E{i}) -> i64 {{\n    \
             return match e {{\n        E{i}::A{i} => 0,\n        E{i}::B{i}(x) => x,\n    }};\n}}"
        )
        .unwrap();
    })
}

fn constants(n: usize) -> String {
    repeated(n, |out, i| {
        writeln!(
            out,
            "const C{i}: i64 = {i};\nfn go{i}(a: i64) -> i64 {{\n    return a + C{i};\n}}"
        )
        .unwrap();
    })
}

fn branches(n: usize) -> String {
    let locals = repeated(n, |out, i| {
        writeln!(out, "    let v{i}: i64 = {i};").unwrap()
    });
    let ifs = repeated(n, |out, i| {
        writeln!(out, "    if v{i} > 3 {{\n        s = s + v{i};\n    }}").unwrap();
    });
    format!("fn main() -> i64 {{\n    let mut s: i64 = 0;\n{locals}{ifs}    return s;\n}}\n")
}

/// Each line writes a record where another one of the same layout is declared: a build says so.
fn records_of_another_type(n: usize) -> String {
    let lines = repeated(n, |out, i| {
        writeln!(out, "    let q{i} = B {{ x: s }};\n    s = s + of(q{i});").unwrap();
    });
    format!(
        "struct A {{ x: i64 }}\nstruct B {{ x: i64 }}\nfn of(a: A) -> i64 {{\n    return a.x;\n}}\n\
         fn main() -> i64 {{\n    let mut s: i64 = 0;\n{lines}    return s;\n}}\n"
    )
}

/// One such line, and a `match` and a loop for each part.
fn arms_beside_a_record_of_another_type(n: usize) -> String {
    let lines = repeated(n, |out, i| {
        writeln!(
            out,
            "    let o{i} = Some({i});\n    s = s + match o{i} {{\n        Some(e) => e,\n        \
             None => 0,\n    }};\n    for e in [s, 1] {{\n        s = s + e;\n    }}"
        )
        .unwrap();
    });
    format!(
        "struct A {{ x: i64 }}\nstruct B {{ x: i64 }}\nfn of(a: A) -> i64 {{\n    return a.x;\n}}\n\
         fn main() -> i64 {{\n    let mut s: i64 = of(B {{ x: 1 }});\n{lines}    return s;\n}}\n"
    )
}

/// A field behind `n` steps into lists, which no declaration names.
fn steps(n: usize, step: &str) -> String {
    format!(
        "struct P {{ x: i64, y: i64 }}\nfn of(v: array<P>) -> i64 {{\n    return v{}.y;\n}}\n",
        step.repeat(n)
    )
}

/// The allocations of one compile of `source` when the tables of std are made.
fn compiled(source: &str) -> usize {
    let compile = || libmind::compile_source(source, &Default::default());
    compile().expect("the program compiles");
    let (products, cost) = counted(compile);
    products.expect("the program compiles again");
    cost
}

fn within(name: &str, program: impl Fn(usize) -> String, n: usize, limit: [usize; 2]) {
    let times = growth(name, program, n);
    let ok = times
        .iter()
        .zip(limit)
        .all(|(times, limit)| *times <= limit);
    assert!(
        ok,
        "{name}: four times the program takes {times:?} hundredths, at most {limit:?}"
    );
}

#[test]
fn four_times_the_functions_take_about_four_times_the_work() {
    within("functions", functions, 200, [500, 500]);
}

#[test]
fn four_times_the_records_with_a_function_take_about_four_times_the_work() {
    within("records", records, 200, [500, 500]);
}

#[test]
fn four_times_the_enums_with_a_function_take_about_four_times_the_work() {
    // The look-up of a variant without its enum still walks all variants in the lowering.
    within("enums", enums, 100, [500, 800]);
}

#[test]
fn four_times_the_constants_with_a_function_take_about_four_times_the_work() {
    within("constants", constants, 200, [500, 500]);
}

#[test]
fn four_times_the_locals_and_the_branches_take_about_four_times_the_work() {
    within("branches", branches, 100, [500, 500]);
}

#[test]
fn four_times_the_records_of_another_type_take_about_four_times_the_work() {
    within(
        "records of another type",
        records_of_another_type,
        100,
        [500, 500],
    );
}

#[test]
fn four_times_the_arms_beside_such_a_record_take_about_four_times_the_work() {
    within(
        "arms beside a record of another type",
        arms_beside_a_record_of_another_type,
        50,
        [500, 500],
    );
}

/// No declaration names the types on these ways, so both phases refuse them. The work may grow with
/// the square of the steps. Where each step asks two times, 8 steps more take 256 times the work.
#[test]
fn a_longer_way_to_a_field_does_not_double_with_each_step() {
    let ways = [
        "[0]",
        ".a",
        "[0].a",
        ".get(0)",
        ".get(0)[0]",
        ".a.get(0)[0]",
    ];
    // The tables of std are made once for the process.
    work(&steps(1, "[0]"));
    for way in ways {
        let steps_in_it = way.matches(['[', '.']).count();
        let [small, large] = [8, 16].map(|all| work(&steps(all / steps_in_it, way)).0);
        println!("{way}: 8 steps {small:?}, 16 steps {large:?}");
        let ok = (0..2).all(|phase| large[phase] <= 4 * small[phase]);
        assert!(ok, "{way}: 8 steps {small:?}, 16 steps {large:?}");
    }
}

/// The work for a program of a few lines, in the build that a user has: the std surface is on.
/// The mark is a fixed number and not the last release, so a step that a release brought is seen
/// again in the next one. Whoever raises a mark says why at its line.
///
/// 30 Dec 2026: each mark is the exact count of this day. `check` keeps each parsed source for the
/// build, 24 to 36 more in each program. It also asks which std modules another one gives on, about
/// 10 more for the function and 60 for the layer. Release 0.10.8 took 5,384, 11,100, 9,330 and
/// 10,294.
#[test]
fn a_small_program_stays_below_its_fixed_mark() {
    let marks = [
        ("scalar", "1 + 2 * 3 - 4 / 2\n", 126),
        (
            "function",
            "pub fn add(a: i64, b: i64) -> i64 { a + b }\n",
            482,
        ),
        (
            "matmul",
            "let a: Tensor[f32,(10,20)] = 1;\nlet b: Tensor[f32,(20,30)] = 1;\n\
             tensor.matmul(a, b)\n",
            518,
        ),
        (
            "mlp",
            "let input: Tensor[f32,(128,256)] = 0;\nlet weight: Tensor[f32,(256,128)] = 1;\n\
             let bias: Tensor[f32,(128)] = 0;\nlet m = tensor.matmul(input, weight);\n\
             let biased = m + bias;\ntensor.relu(biased)\n",
            1357,
        ),
    ];
    let costs = marks.map(|(name, source, mark)| (name, compiled(source), mark));
    println!("allocations and marks: {costs:?}");
    let above = costs.iter().filter(|(_, cost, mark)| cost > mark);
    assert_eq!(above.count(), 0, "above the mark: {costs:?}");
}

/// What one call of `mindc check --no-fmt --no-typecheck` over `n` files allocates: how often, and how
/// many bytes, for a list of all functions is one allocation. Each file is a program of its own. Three
/// of them make the check ask whether an import gives a function of another file: one calls a name that
/// `std.fs` gives on, one has a function of that name without `pub`, and one ends without a value. Each
/// function of the others ends in a call of another file.
#[cfg(feature = "cross-module-imports")]
fn checked_in_one_call(n: usize) -> [usize; 2] {
    use libmind::check::{CheckOptions, run_check};
    let dir = tempfile::tempdir().expect("a folder");
    let first = [
        "import std.fs;\n\nfn first(p: string) -> i64 {\n    return read_dir(p);\n}\n",
        "fn read_dir(a: i64) -> i64 {\n    return a + 1;\n}\n",
        "fn find(a: i64) -> i64 {\n    let mut i: i64 = a;\n    while i < 9 {\n        i = i + 1;\n    }\n}\n",
    ];
    let other = |i: usize| {
        repeated(4, |out, k| {
            writeln!(
                out,
                "pub fn f{i}_{k}(a: i64) -> i64 {{\n    f{}_{k}(a + {k})\n}}\n",
                i + 1
            )
            .unwrap();
        })
    };
    let paths = (0..n).map(|i| {
        let path = dir.path().join(format!("m{i}.mind"));
        let text = first.get(i).map_or_else(|| other(i), |t| t.to_string());
        std::fs::write(&path, text).expect("a file");
        path.to_str().expect("a path").to_string()
    });
    let options = CheckOptions {
        run_fmt: false,
        run_typecheck: false,
        paths: paths.collect(),
        ..CheckOptions::default()
    };
    let before = BYTES.get();
    let (status, times) = counted(|| run_check(&options));
    assert_eq!(status, 0, "{n} files");
    [times, BYTES.get() - before]
}

/// Mutants: `given_on` asks a whole `build_module_table`, which looks for the reads of each file in
/// the table of all of them; `candidates` in `module_table_unread.rs` lists all functions for each call.
#[cfg(feature = "cross-module-imports")]
#[test]
fn one_file_costs_the_same_in_a_check_of_twice_the_files() {
    // The tables of std are made once for the process.
    checked_in_one_call(4);
    let [small, large] = [200, 400].map(checked_in_one_call);
    println!("200 files {small:?}, 400 files {large:?}: allocations and bytes");
    let ok = (0..2).all(|at| large[at] * 100 <= small[at] * 210);
    assert!(ok, "200 files take {small:?}, 400 files {large:?}");
}
