// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Programs that gave a wrong value or stopped the compiler: each is refused at its place, or
//! reads what it says. Beside each refusal a right neighbour keeps its value.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test refused_by_name_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    Modules, assert_both, assert_build, assert_refused, check, eval_passes,
};

/// Refused by the build with every text of `needles`, and no pass under `mindc test`.
fn refused(stem: &str, main: &str, modules: Modules, needles: &[&str]) {
    assert_refused(stem, main, modules, needles);
    let (ok, log) = eval_passes(stem, main, modules, 0);
    assert!(
        !ok && !log.contains("panicked"),
        "{stem}: mindc test\n{log}"
    );
}

/// Mutant: without `alias_cycles::check` the value of the cycle builds and gives 7.
#[test]
fn a_type_alias_that_is_defined_through_itself_is_refused() {
    let cycle = "type A = B\ntype B = A\n";
    let keep = "fn keep(x: A) -> i64 { return x }\nfn score() -> i64 { return keep(7) }";
    let needle = "type alias `A` is defined through itself: `A` -> `B` -> `A`";
    refused(
        "alias_cycle",
        &format!("{cycle}{keep}"),
        &[],
        &["E2001", needle],
    );
    assert_both(
        "alias_chain",
        &format!("type A = B\ntype B = i64\n{keep}"),
        &[],
        7,
    );
    let unread = format!("{cycle}fn score() -> i64 {{ return 7 }}");
    assert_both("alias_cycle_unread", &unread, &[], 7);
}

/// Mutant: without `of_project` the build stops in a panic of lowering.
#[test]
fn a_cycle_of_constants_across_modules_is_refused() {
    let left = ("left", "import right\npub const A: i64 = right.B + 1\n");
    let cycle = [
        left,
        ("right", "import left\npub const B: i64 = left.A + 1\n"),
    ];
    let main = "import left\nfn score() -> i64 { return left.A }";
    let needle = "is defined through itself";
    refused("const_cycle", main, &cycle, &["E2001", needle]);
    let chain = [left, ("right", "pub const B: i64 = 6\n")];
    assert_both("const_chain", main, &chain, 7);
}

/// The check names the call of a list (E2005) before the build does, and the build names the one of a map and
/// of a set. Mutant: without `method_arguments` the missing index is read as some number.
#[test]
fn a_method_of_a_collection_takes_its_number_of_arguments() {
    let needle = "method of a collection with a wrong number of arguments";
    let vec = "let a: array<i64> = [7, 8]\n";
    for (stem, body, needle) in [
        (
            "get_none",
            format!("{vec} return a.get()"),
            "`get` takes 1 argument, and this call gives 0",
        ),
        (
            "push_two",
            format!("{vec} a.push(1, 2)\n return a.len()"),
            "`push` takes 1 argument, and this call gives 2",
        ),
        (
            "map_get_none",
            "let m: map<i64, i64> = { 1: 7 }\n return m.get()".to_string(),
            needle,
        ),
        (
            "set_has_none",
            "let s: set<i64> = { 3 }\n return s.contains()".to_string(),
            needle,
        ),
    ] {
        let main = format!("fn score() -> i64 {{\n {body}\n}}");
        refused(stem, &main, &[], &[needle]);
    }
    let right = format!("fn score() -> i64 {{\n {vec} return a.get(1) * 10 + a.len()\n}}");
    // `mindc test` has no `get` of an array, so the neighbours are built.
    assert_build("get_one", &right, &[], 82);
    // A function of the program with such a name does not change the method of the language.
    let own = "fn vec_get(v: array<i64>) -> i64 { return 6 }\n";
    let own = format!("{own}fn score() -> i64 {{\n {vec} return a.get(1)\n}}");
    assert_build("own_vec_get", &own, &[], 8);
}

/// A surplus argument of a method that only reads is not read: the program has its value, as
/// release 0.10.6 gives it, and a warning names the argument.
#[test]
fn a_surplus_argument_of_a_reading_method_is_warned_of_and_not_read() {
    let vec = "let a: array<i64> = [7, 8]\n";
    let map = "let m: map<i64, i64> = { 1: 7 }\n";
    let get = "the second argument of `get` is not read";
    for (stem, body, want, needle) in [
        (
            "get_extra",
            format!("{vec} return a.get(1, 0)"),
            8,
            format!("{get}; an absent place stops the program"),
        ),
        (
            "get_default",
            format!("{map} return m.get(1, 0)"),
            7,
            format!("{get}; an absent key gives 0"),
        ),
        (
            "get_default_new",
            "let m: map<i64, i64> = map_new()\n m.insert(1, 3)\n return m.get(1, 0)".to_string(),
            3,
            format!("{get}; an absent key gives 0"),
        ),
        (
            "get_absent",
            format!("{map} return m.get(2, 5)"),
            0,
            format!("{get}; an absent key gives 0"),
        ),
        (
            "len_argument",
            format!("{vec} return a.len(0)"),
            2,
            "the first argument of `len` is not read".to_string(),
        ),
    ] {
        let main = format!("fn score() -> i64 {{\n {body}\n}}");
        let stem = format!("surplus_{stem}");
        let (rc, log) = check(&stem, &main, &[]);
        assert_eq!(rc, 0, "{stem}: mindc check\n{log}");
        assert!(log.contains(&needle), "{stem}: no `{needle}` in\n{log}");
        assert_build(&stem, &main, &[], want);
        let log = build_log(&stem, &format!("{main}\nfn main() -> i64 {{ score() }}\n"));
        assert!(log.contains(&needle), "{stem}: no `{needle}` in\n{log}");
    }
    let main = format!("fn score() -> i64 {{\n {vec} return a.len(0)\n}}");
    assert_both("surplus_len_both", &main, &[], 2);
    // Two too many are another program.
    let new = "let m: map<i64, i64> = map_new()\n m.insert(1, 3)\n return m.get(1, 0, 9)";
    let (rc, log) = check(
        "surplus_two",
        &format!("fn score() -> i64 {{\n {new}\n}}"),
        &[],
    );
    assert_ne!(rc, 0, "surplus_two: mindc check\n{log}");
    assert!(log.contains("E2005"), "surplus_two: no E2005 in\n{log}");
}

/// What `mindc build` says about the one-file program `src`.
fn build_log(stem: &str, src: &str) -> String {
    let dir = common::scratch_dir("refused_by_name_log");
    let path = dir.join(format!("{stem}.mind"));
    std::fs::write(&path, src).expect("write the program");
    let out = std::process::Command::new(common::require_mindc())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .arg(format!(
            "--out={}",
            dir.join(format!("{stem}.bin")).display()
        ))
        .arg(&path)
        .output()
        .expect("spawn mindc build");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Mutant: without `own_layouts` the literal is built by the layout of the reader and gives 9.
#[test]
fn an_imported_constant_has_the_layout_of_its_module() {
    let left = [(
        "left",
        "pub struct Pt { x: i64, y: i64 }\npub const ORIGIN: Pt = Pt { x: 5, y: 9 }\n\
         pub fn get_x(p: Pt) -> i64 { return p.x }\n",
    )];
    let own = "import left\nstruct Pt { y: i64, x: i64 }\n";
    let pass = format!("{own}fn score() -> i64 {{ return left.get_x(left.ORIGIN) }}");
    assert_both("imported_const_layout", &pass, &left, 5);
    let mine = "let q: Pt = Pt { y: 1, x: 2 }\n return q.y * 10 + q.x";
    let mine = format!("{own}fn score() -> i64 {{\n {mine}\n}}");
    assert_both("reader_struct_keeps_its_layout", &mine, &left, 12);
}

/// Mutant: without the check of two modules the reader's own `K` stands for `util.K`.
#[test]
fn a_constant_of_two_modules_is_not_the_name_of_the_reader() {
    let modules = [
        ("a/util", "pub const K: i64 = 7\n"),
        ("b/util", "pub const K: i64 = 9\n"),
    ];
    let program = |read: &str| {
        format!(
            "import a.util\nimport b.util\nfn score() -> i64 {{\n let K: i64 = 3\n \
             return {read} + K - 3\n}}"
        )
    };
    let needle = "`util` names two modules, write the whole path";
    refused(
        "two_utils",
        &program("util.K"),
        &modules,
        &["E2002", needle],
    );
    assert_both("whole_path", &program("a.util.K"), &modules, 7);
}
