// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The result of an operator fits its place: the wider type of the two sides goes into a narrow
//! variable with a cast only. A shift has the type of its left side.
//!
//! Mutants that turn these tests red: `Ty::arith` gives the type of the left side (the refusals),
//! or the unsigned one of two equally wide types (the mixed signs), `Ty::bitwise` treats a shift
//! as `&` (the shifts of the run test).

#![cfg(feature = "std-surface")]

#[cfg(all(unix, feature = "mlir-build"))]
mod common;

use libmind::{parser, type_checker};

const NARROW: [&str; 3] = ["i8", "i16", "i32"];
const WIDE: [&str; 3] = ["u64", "u32", "usize"];

fn codes(source: &str) -> Vec<String> {
    let module = parser::parse(source).unwrap_or_else(|e| panic!("{source}: {e:?}"));
    type_checker::check_module_types(&module, source, &Default::default())
        .into_iter()
        .map(|found| found.code.to_string())
        .collect()
}

#[test]
fn a_wider_operand_makes_the_result_wider() {
    let mut seen = 0;
    for into in NARROW {
        for from in WIDE {
            for op in ["+", "-", "*", "/", "%", "&", "|", "^"] {
                for step in [format!("a = a {op} x"), format!("a {op}= x")] {
                    let source = format!(
                        "fn f(x: {from}) -> {into} {{ let mut a: {into} = 100; {step}; return a }}\n"
                    );
                    assert_eq!(codes(&source), ["E2001"], "{source}");
                    seen += 1;
                }
            }
        }
    }
    assert_eq!(seen, 144);
}

#[test]
fn every_place_judges_the_operator() {
    for last in [
        "let b: i8 = a + x; return 1",
        "return take(a + x)",
        "let s = S { v: a + x }; return 1",
        "let b: [i8; 1] = [a + x]; return 1",
        "let mut b: [i8; 1] = [1]; b[0] = a + x; return 1",
        "let b: (i8, i64) = (a + x, 1); return 1",
        "let b: i8 = if a > 1 { a + x } else { a }; return 1",
        "let b: i8 = (a + x) - 1; return 1",
        "let b: i8 = 1 + x; return 1",
        "let b: i8 = -(a + x); return 1",
    ] {
        let source = format!(
            "struct S {{ v: i8 }}\nfn take(v: i8) -> i64 {{ return 1 }}\n\
             fn f(a: i8, x: u64) -> i64 {{ {last} }}\n"
        );
        assert_eq!(codes(&source), ["E2001"], "{source}");
    }
    let source = "fn f(a: i8, x: u64) -> i8 { return a + x }\n";
    assert_eq!(codes(source), ["E2001"], "{source}");
}

/// Two types of one width with another sign: the place holds each value that the program gives.
/// The other place is refused, or warned when only its sign differs from the type of the result.
#[test]
fn a_mixed_sign_has_the_type_that_the_program_runs() {
    for (left, op, right, fits, wrong, code) in [
        ("i64", "+", "u64", "u64", "i64", "sign_change"),
        ("u64", "-", "i64", "u64", "i64", "sign_change"),
        ("i32", "+", "u32", "i64", "u32", "E2001"),
        ("u32", "*", "i32", "i64", "u32", "E2001"),
        ("i32", "|", "u32", "i64", "i32", "E2001"),
        ("i8", "+", "u8", "i8", "u8", "sign_change"),
        ("u8", "/", "i8", "u8", "i8", "sign_change"),
        ("i16", "-", "u16", "i32", "u16", "sign_change"),
        ("i8", "+", "u16", "u16", "i16", "sign_change"),
        ("u32", "%", "i16", "u32", "i32", "sign_change"),
        ("i8", "|", "u8", "i64", "i16", "E2001"),
        ("u16", "^", "i8", "i64", "u16", "E2001"),
        ("i16", "&", "u32", "i64", "u32", "E2001"),
        ("i8", "|", "u64", "u64", "i64", "sign_change"),
    ] {
        let source = |place| {
            format!(
                "fn f(l: i64, m: i64) -> i64 {{ let a: {left} = l as {left}; \
                 let x: {right} = m as {right}; let c: {place} = a {op} x; return 1 }}\n"
            )
        };
        assert_eq!(
            codes(&source(fits)),
            Vec::<String>::new(),
            "{}",
            source(fits)
        );
        assert_eq!(codes(&source(wrong)), [code], "{}", source(wrong));
    }
}

/// What fits runs, with the value of the type. Each operand is a parameter, so that no pass can
/// work the result out.
#[cfg(all(unix, feature = "mlir-build"))]
#[test]
fn shifts_and_casts_run_with_the_value_of_their_type() {
    use std::process::Command;

    // The result of the function, its left and right side, the value.
    let mut cases: Vec<(String, i64, i64, i64)> = Vec::new();
    for from in WIDE {
        for (into, op, a, x, want) in [
            ("i8", "<<", 100, 1, -56),
            ("i8", "<<", 100, 3, 32),
            ("i8", ">>", -100, 2, -25),
            ("i16", "<<", 32700, 2, -272),
            ("i16", ">>", -32700, 3, -4088),
            ("i32", "<<", 2147483600, 1, -96),
            ("i32", ">>", -2147483600, 4, -134217725),
        ] {
            for step in [
                format!("a = a {op} (x as {from})"),
                format!("a {op}= x as {from}"),
            ] {
                let body = format!("let mut a: {into} = l as {into}; {step}; return a as i64");
                cases.push((body, a, x, want));
            }
        }
    }
    for (body, a, x, want) in [
        (
            "let a: i8 = l as i8; let b: i8 = a + (x as i8); return b as i64",
            100,
            55,
            -101,
        ),
        (
            "let b: i8 = ((l as u64) + (x as u64)) as i8; return b as i64",
            100,
            55,
            -101,
        ),
        (
            "let b: i64 = (l as i64) + (x as i64); return b",
            100,
            55,
            155,
        ),
        (
            "let b: u64 = (l as u64) + (x as u64); return b as i64",
            100,
            55,
            155,
        ),
        (
            "let mut a: i8 = l as i8; a += 1; return a as i64",
            127,
            0,
            -128,
        ),
        (
            "let mut a: i32 = l as i32; a = a + (x as i32); if a < 0 { return 1 }; return 2",
            2147483600,
            100,
            1,
        ),
    ] {
        cases.push((body.to_string(), a, x, want));
    }
    let source: String = cases
        .iter()
        .enumerate()
        .map(|(at, (body, ..))| format!("pub fn case_{at}(l: i64, x: i64) -> i64 {{ {body} }}\n"))
        .collect();
    let dir = common::scratch_dir("stored_value_operators");
    let (file, image) = (dir.join("cases.mind"), dir.join("cases.so"));
    std::fs::write(&file, source).expect("write the cases");
    let out = Command::new(common::mindc_bin())
        .arg(&file)
        .arg("--emit-shared")
        .arg(&image)
        .output()
        .expect("run mindc");
    if !common::gate::compiled("stored_value_operators", &out) {
        return;
    }
    let library = unsafe { libloading::Library::new(&image) }.expect("load the image");
    for (at, (body, l, x, want)) in cases.iter().enumerate() {
        let name = format!("case_{at}");
        let call: libloading::Symbol<unsafe extern "C" fn(i64, i64) -> i64> =
            unsafe { library.get(name.as_bytes()) }.expect("find the case");
        assert_eq!(unsafe { call(*l, *x) }, *want, "{body} with {l} and {x}");
    }
}
