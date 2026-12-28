//! A dropped value, a loop at the end, `main`, and a `return` that gives nothing: each one is
//! built as before, with the warning.

use super::common::legs::check;
use super::{END, T, mlir, right, warned};

/// The other forms of an open end, `main` among them. Behind a `;` the value stays as it was, and
/// the message says so and not that the call gives 0.
#[test]
fn a_dropped_value_and_a_loop_at_the_end_are_open_ends_and_warned() {
    for (stem, f, value, said) in [
        (
            "semicolon",
            "fn f(a: i64) -> i64 { a + 3; }",
            8,
            "a `;` stands behind",
        ),
        (
            "value_if",
            "fn f(a: i64) -> i64 { if a > 0 { 3 } }",
            3,
            "gives 0",
        ),
        (
            "two_sided",
            "fn f(a: i64) -> i64 { if a > 0 { return 1; } if a <= 0 { return 2; } }",
            1,
            "gives 0",
        ),
        (
            "loop_with_a_return",
            "fn f(a: i64) -> i64 { let mut y = 0; while y <= a { if y == a { return y; } y = y + 1; } }",
            5,
            "gives 0",
        ),
    ] {
        let src = format!("{f}\nfn main() -> i64 {{ return f(5); }}\n");
        warned(stem, &src, value, END);
        let (_, log) = check(T, &format!("{stem}-why"), &src);
        assert!(log.contains(said), "{stem}: {said:?}\n{log}");
    }
    // The evaluator of `mindc test` gives `main` the value of the store, as before: `check` alone.
    let end = "fn main() -> i64 { let mut a = 1; a = 2; }\n";
    let (status, said) = check(T, "main_end", end);
    assert!(status == 0 && said.contains(END), "main_end: {said}");
}

/// `return;` in a function with a result type is warned at its place and gives 0; without a result
/// type it is right.
#[test]
fn a_return_without_a_value_in_a_function_with_a_result_is_warned() {
    let f = "fn f(n: i64) -> i64 { if n > 5 { return; } return n; }\n";
    for (stem, call, value) in [
        ("bare_return", "f(4)", 4),
        ("bare_return_taken", "f(9) + 3", 3),
    ] {
        let src = format!("{f}fn main() -> i64 {{ return {call}; }}\n");
        right(stem, &src, value);
        let (built, log, _) = mlir(&format!("{stem}-w"), &src);
        let said = "this `return` gives no value";
        let later = log.contains("from 0.11 on this is refused");
        assert!(built && log.contains(said) && later, "{stem}: {log}");
        let (status, log) = check(T, &format!("{stem}-c"), &src);
        assert!(
            status == 0 && log.contains("no_value") && log.contains(said),
            "{stem}: {log}"
        );
    }
    let src = "fn f(n: i64) { if n > 5 { return; } print(n); }\n\
               fn main() -> i64 { f(9); return 4; }\n";
    // The native back end refuses a bare `return` without a key of its own (`entry/return` in
    // tests/fixtures/native_lane_declarations/rows.tsv).
    let (built, log, exe) = mlir("bare_return_twin", src);
    assert!(built && exe == Some(4), "{log}");
    let (_, log) = check(T, "bare_return_twin-q", src);
    assert!(!log.contains("no_value"), "a warning\n{log}");
}
