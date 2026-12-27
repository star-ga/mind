//! A function that ends with a push: refused where it is read only when every way of it ends so;
//! warned at the read when only some way does.

use super::common::legs::check;
use super::{T, mlir, refused, warned};

const DOUBT: &str = "may give no value here";
const PUT: &str = "fn put(v: array<i64>) -> i64 { v.push(1); }\n";

/// `main` with an empty list `v` and the lines `body`.
fn on_list(items: &str, body: &str) -> String {
    format!("{items}fn main() -> i64 {{ let v: array<i64> = []; {body} }}\n")
}

/// Catches: one way that ends in a push taken for every way.
#[test]
fn a_function_with_one_way_that_pushes_is_warned_where_it_is_read() {
    let cases = [
        (
            "other_if",
            "fn f(k: i64, v: array<i64>) -> i64 { if k > 0 { k } else { v.push(0); } }\n",
            "let r = f(5, v); return r;",
        ),
        (
            "other_match",
            "fn f(k: i64, v: array<i64>) -> i64 { match k { 0 => { v.push(0); }, _ => { k } } }\n",
            "return f(5, v);",
        ),
        (
            "through_a_call",
            "fn put(v: array<i64>) -> i64 { v.push(1); }\n\
             fn f(k: i64, v: array<i64>) -> i64 { if k > 0 { k } else { put(v) } }\n",
            "return f(5, v);",
        ),
        (
            "return_before",
            "fn f(k: i64, v: array<i64>) -> i64 { if k > 0 { return k; } v.push(0); }\n",
            "return f(5, v);",
        ),
    ];
    for (stem, items, body) in cases {
        warned(stem, &on_list(items, body), 5, DOUBT);
    }
}

/// Catches: a `let` taken as read because another function has a name of its spelling.
#[test]
fn a_let_that_its_own_function_never_reads_is_no_read() {
    let other = format!("{PUT}fn id(r: i64) -> i64 {{ return r; }}\n");
    let src = on_list(&other, "let r = put(v); return v.length;");
    super::right("unused_let", &src, 1);
    for stem in ["unused_let", "unused_let-t"] {
        let (_, said) = check(T, &format!("{stem}-q"), &src);
        // `put` is warned at its brace; nothing is said about a read.
        let read = said.contains(DOUBT) || said.contains("no value is read here");
        assert!(!read, "{stem}: a warning at the read\n{said}");
    }
}

/// Catches: the read of a result that no way gives accepted.
#[test]
fn a_read_of_a_push_on_every_way_stays_refused() {
    let id = format!("{PUT}fn id(r: i64) -> i64 {{ return r; }}\n");
    let both =
        "fn f(k: i64, v: array<i64>) -> i64 { if k > 0 { v.push(1); } else { v.push(2); } }\n";
    let chain = format!("{PUT}fn f(v: array<i64>) -> i64 {{ put(v) }}\n");
    for (stem, src) in [
        ("put_read", on_list(PUT, "let r = put(v); return r + 2;")),
        (
            "own_read",
            on_list(&id, "let r = put(v); return id(r) + 2;"),
        ),
        ("both_branches", on_list(both, "return f(5, v);")),
        ("through_every_way", on_list(&chain, "return f(v);")),
    ] {
        let (status, said) = check(T, stem, &src);
        assert!(
            status != 0 && said.contains("E2300"),
            "{stem}: check\n{said}"
        );
        let (built, said, exe) = mlir(stem, &src);
        assert!(
            !built && exe.is_none() && said.contains("E2300"),
            "{stem}: MLIR build\n{said}"
        );
    }
}

/// Catches: a `let` taken as read because a later binding of its name is read.
/// Red when `doubted_lets` adds nothing; the last row is red when `read_below` always says no.
#[test]
fn a_name_that_is_bound_twice_is_warned_and_not_refused() {
    let items = "struct S { n: i64 }\n\
                 fn step(s: S, x: i64) -> i64 { s.n = s.n + x; }\n\
                 fn check(s: S) -> i64 { return s.n; }\n";
    let main = |body: &str| format!("{items}fn main() -> i64 {{ let s = S {{ n: 0 }}; {body} }}\n");
    let cases = [
        (
            "let_twice",
            "let ok = step(s, 2); let ok = check(s); if ok > 0 { return ok; } return 0;",
            2,
        ),
        (
            "let_in_two_blocks",
            "if s.n == 0 { let r = step(s, 3); } else { let r = check(s); return r; } return s.n;",
            3,
        ),
        (
            "then_a_loop_variable",
            "let i = step(s, 2); let mut t = 0; for i in 0..3 { t = t + i; } return t + s.n;",
            5,
        ),
    ];
    for (stem, body, value) in cases {
        warned(stem, &main(body), value, DOUBT);
    }
    let note = "struct W { xs: array<i64> }\n\
                fn note(w: W, x: i64) -> i64 { w.xs.push(x) }\n\
                fn two(w: W) -> i64 { let r = note(w, 1); let r = w.xs.len(); return r; }\n";
    let src = on_list(note, "let w = W { xs: v }; return two(w) + 8;");
    warned("push_then_let_again", &src, 9, DOUBT);
    let src = main("let r = step(s, 2); let y = r + 1; let r = check(s); return r + y;");
    refused(
        "read_before_the_second_let",
        &src,
        "E2001",
        "no value is read here",
    );
}
