// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Explicit borrows that break the slice proof stay refused.
//!
//! An explicit borrow `&x` or `&mut x` at a slice parameter passes only with
//! the proof of the bare spelling `x` (`slice_borrow_argument_run.rs`). These
//! cases keep the rule closed: a shared borrow never feeds a `&mut [T]`
//! parameter; a borrow of another element type, in one file, from a slice
//! parameter or across modules, is refused; and a borrow of a value with no
//! Vec-layout handle (a scalar, a fixed-size array, an array literal, a range
//! view, a nested borrow) is refused. Each refusal shape has a passing control
//! of the same layout, so a refusal for an unrelated reason cannot pass.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
mod slice_borrow_support;

use slice_borrow_support::{check, combined, lap1, one_file, project, repro_main, write};
use tempfile::TempDir;

/// Checks `text` as one file and reports it when the check passes, names
/// none of `codes`, names no `lap1` parameter in `params`, or panics.
fn expect_refused(tag: &str, text: &str, codes: &[&str], params: &[usize]) -> Option<String> {
    let td = TempDir::new().expect("tempdir");
    let file = format!("{tag}.mind");
    write(td.path(), &file, text);
    let out = check(td.path(), &file);
    let report = combined(&out);
    let named = codes.iter().any(|code| report.contains(code));
    let at_param = params.is_empty()
        || params
            .iter()
            .any(|i| report.contains(&format!("`lap1` parameter {i}")));
    (out.status.success() || !named || !at_param || report.contains("panicked"))
        .then(|| format!("{tag} (want one of {codes:?} at {params:?}):\n{report}"))
}

#[test]
fn borrows_that_break_the_proof_stay_refused() {
    let cases: [(&str, &str, &[&str], &[usize]); 7] = [
        (
            "shared_borrow_to_mutable_slice",
            "    lap1(&f, &out, 4);\n",
            &["E2032", "E2033"],
            &[],
        ),
        (
            "borrow_of_another_element_type",
            "    let mut g: array<i64> = vec_zeroed(4);\n    lap1(&g, &mut out, 4);\n",
            &["E2032"],
            &[0],
        ),
        (
            "borrow_of_a_scalar",
            "    let x: i64 = 4;\n    lap1(&x, &mut out, 4);\n",
            &["E2032"],
            &[0],
        ),
        (
            "borrow_of_a_fixed_size_array",
            "    let h: [i32; 4] = [1, 2, 3, 4];\n    lap1(&h, &mut out, 4);\n",
            &["E2032"],
            &[0],
        ),
        (
            "borrowed_array_literal",
            "    lap1(&[1, 2, 3, 4], &mut out, 4);\n",
            &["E2032"],
            &[0],
        ),
        (
            "borrowed_range_view",
            "    lap1(&f[0..2], &mut out, 2);\n",
            &["E2032"],
            &[0],
        ),
        (
            "nested_borrow",
            "    lap1(&(&f), &mut out, 4);\n",
            &["E2032"],
            &[0],
        ),
    ];
    let report: Vec<String> = cases
        .iter()
        .filter_map(|(tag, body, codes, params)| {
            expect_refused(tag, &one_file(body), codes, params)
        })
        .collect();
    assert!(report.is_empty(), "{}", report.join("\n"));
}

/// A slice parameter `s` passed on as `&s` or `&mut s`.
fn relay(params: &str, args: &str) -> String {
    format!(
        "{}\nfn relay({params}) -> i64 {{\n    return lap1({args}, 4)\n}}\n\nfn main() -> i64 {{\n    return 0\n}}\n",
        lap1("i32")
    )
}

/// A slice parameter `s` passed on as `&s` and returned as `&s`: the borrow
/// passes like `s` itself (controls), and keeps its element type and its
/// mutability (refusals).
#[test]
fn borrows_of_slice_parameters_keep_their_element_and_mutability() {
    let controls = [
        relay("s: &[i32], o: &mut [i32]", "&s, &mut o"),
        relay("s: &[i32], o: &mut [i32]", "s, o"),
        "fn view(s: &[i32]) -> &[i32] {\n    return &s\n}\n\nfn main() -> i64 {\n    return 0\n}\n"
            .to_string(),
    ];
    let td = TempDir::new().expect("tempdir");
    for (i, control) in controls.iter().enumerate() {
        let file = format!("control{i}.mind");
        write(td.path(), &file, control);
        let out = check(td.path(), &file);
        assert!(
            out.status.success(),
            "control {i} refused:\n{}",
            combined(&out)
        );
    }
    let cases: [(&str, String, &[&str], &[usize]); 3] = [
        (
            "slice_of_another_element_type",
            relay("s: &[i64], o: &mut [i32]", "&s, &mut o"),
            &["E2032"],
            &[0],
        ),
        (
            "shared_slice_as_mutable_borrow",
            relay("s: &[i32], o: &[i32]", "&s, &mut o"),
            &["E2032", "E2033"],
            &[1],
        ),
        (
            "mutable_borrow_of_a_read_only_slice",
            relay("s: &[i32], o: &mut [i32]", "&mut s, &mut o"),
            &["E2032"],
            &[0],
        ),
    ];
    let report: Vec<String> = cases
        .iter()
        .filter_map(|(tag, text, codes, params)| expect_refused(tag, text, codes, params))
        .collect();
    assert!(report.is_empty(), "{}", report.join("\n"));
}

/// A slice result takes a borrow of a proven owner like the owner itself. An
/// `array<T>` result never takes a borrow: a borrow is never an owner.
#[test]
fn a_borrow_feeds_a_slice_result_but_never_an_owner_result() {
    let program = |ret: &str, value: &str| {
        format!(
            "fn make() -> {ret} {{\n    let a: array<i32> = vec_zeroed(4)\n    return {value}\n}}\n\nfn main() -> i64 {{\n    return 0\n}}\n"
        )
    };
    let td = TempDir::new().expect("tempdir");
    for (tag, ret, value) in [
        ("owner_bare", "array<i32>", "a"),
        ("slice_bare", "&[i32]", "a"),
        ("slice_borrow", "&[i32]", "&a"),
    ] {
        let file = format!("{tag}.mind");
        write(td.path(), &file, &program(ret, value));
        let out = check(td.path(), &file);
        assert!(out.status.success(), "{tag} refused:\n{}", combined(&out));
    }
    let owner = program("array<i32>", "&a");
    let refused = expect_refused("owner_borrow", &owner, &["E2032", "E2033"], &[]);
    assert!(refused.is_none(), "{}", refused.unwrap_or_default());
}

/// Across modules the element type is compared after alias resolution:
/// `array<i64>` is not `array<fixed_point.Q16_16>` (`type Q16_16 = i32`).
#[test]
fn borrows_of_another_element_type_stay_refused_across_modules() {
    let mut report = Vec::new();
    for (element, args, refuse) in [
        ("fixed_point.Q16_16", "&f, &mut out", false),
        ("i64", "&f, &mut out", true),
        ("i64", "f, &mut out", true),
    ] {
        let td = TempDir::new().expect("tempdir");
        project(td.path(), &repro_main("", element, args));
        let out = check(td.path(), "src/main.mind");
        let text = combined(&out);
        let ok = if refuse {
            !out.status.success() && text.contains("E2032") && text.contains("parameter 0")
        } else {
            out.status.success()
        };
        if !ok {
            report.push(format!(
                "array<{element}> `{args}` (refuse: {refuse}):\n{text}"
            ));
        }
    }
    assert!(report.is_empty(), "{}", report.join("\n"));
}
