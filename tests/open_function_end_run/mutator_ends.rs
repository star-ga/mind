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

/// Catches: a store at the end of one way judged as a value of the type of its collection, by the
/// check of the kinds (`push`) or by the one of the stored types (a map, a set).
/// Red when `ends_in_a_value` always says no, for an enum too, when `number` in `check_end` does, and
/// when `unwritten_tail` gives the first tail or knows no `return`.
#[test]
fn a_store_at_the_end_of_one_way_is_no_value_of_another_type() {
    let stores = [
        ("push", "v: array<i64>", "v", "v.push(0)"),
        ("texts", "v: array<string>", "t", "v.push(\"b\")"),
        ("lists", "v: array<array<i64>>", "l", "v[0].push(4)"),
        ("field", "v: B", "b", "v.xs.push(0)"),
        ("map", "v: map<i64, i64>", "m", "v.insert(1, 2)"),
        ("map_field", "v: B", "b", "v.m.insert(1, 2)"),
        ("set", "v: set<i64>", "s", "v.insert(1)"),
        ("add", "v: set<i64>", "s", "v.add(1)"),
        ("add_field", "v: B", "b", "v.s.add(1)"),
    ];
    // The last three are functions without a written result.
    let results = [
        ("i64", "-> i64", "k", "== 5"),
        ("u64", "-> u64", "k as u64", "== 5"),
        ("i32", "-> i32", "k as i32", "== 5"),
        ("u8", "-> u8", "k as u8", "== 5"),
        ("f64", "-> f64", "k as f64", "== 5.0"),
        ("bool", "-> bool", "k > 2", ""),
        ("enum", "-> E", "E::Y", "== E::Y"),
        ("alias", "-> A", "E::Y", "== E::Y"),
        ("open", "", "k", "== 5"),
        ("open_bool", "", "k > 2", "== true"),
        ("open_enum", "", "E::Y", "== E::Y"),
    ];
    let mut items = "enum E { X, Y }\ntype A = E;\n\
                     struct B { xs: array<i64>, m: map<i64, i64>, s: set<i64> }\n"
        .to_string();
    let mut reads = "let t: array<string> = [\"a\"]; let l: array<array<i64>> = [[1]]; \
                     let m: map<i64, i64> = {}; let s: set<i64> = {}; \
                     let b = B { xs: [1], m: m, s: s }; let mut n = 0;"
        .to_string();
    let (mut all, mut doubts) = (0, 0);
    for (store, param, list, line) in stores {
        for (ty, result, value, same) in results {
            for (way, body) in [
                ("last", format!("if k > 0 {{ {value} }} else {{ {line} }}")),
                (
                    "arm",
                    format!("match k {{ 0 => {{ {line} }}, _ => {{ {value} }} }}"),
                ),
                ("behind", format!("if k > 0 {{ return {value}; }} {line}")),
            ] {
                // No release builds the other ends of a function with a float as its result.
                if ty == "f64" && (store, way) != ("push", "behind") {
                    continue;
                }
                let name = format!("{store}_{ty}_{way}");
                items += &format!("fn {name}(k: i64, {param}) {result} {{ {body} }}\n");
                reads += &format!("if {name}(5, {list}) {same} {{ n = n + 1; }}\n");
                all += 1;
                // An enum is no number: the warning stands at the end of its function.
                doubts += i32::from(!matches!(ty, "enum" | "alias"));
            }
        }
    }
    let body = format!("{reads} if n == {all} {{ return 5; }} return 1;");
    let src = on_list(&items, &body);
    let (status, said) = check(T, "each_store", &src);
    assert_eq!(status, 0, "check\n{said}");
    assert_eq!(
        said.matches(DOUBT).count(),
        doubts as usize,
        "a warning for each read\n{said}"
    );
    // `mindc test` has no map literal.
    let (built, said, exe) = mlir("each_store", &src);
    assert!(built && said.contains(DOUBT), "MLIR build\n{said}");
    assert_eq!(exe, Some(5), "MLIR value");
}

/// Without a written result a store beside a list gives its list, as the other way does, in this file
/// and in another one, and no read is warned; beside a number it gives 0 with the warning.
/// The other forms of a list stand in `program_rows/store_beside_a_value.txt`.
/// Red when `beside_stores` always says `Value`, and when `beside_a_value` says no.
#[test]
fn a_store_beside_a_list_gives_its_list() {
    let total = "fn total(a: array<i64>) -> i64 { let mut t = 0; for x in a { t = t + x; } t }\n\
                 fn make() -> array<i64> { return [4]; }\n";
    let forms = [
        "if k > 0 { d } else { v.push(7); }",
        "match k { 0 => { v.push(7); }, _ => { d } }",
        "if k > 0 { let z: array<i64> = [4]; z } else { v.push(7); }",
        "if k > 0 { make() } else { v.push(7); }",
        "if k > 1 { v } else if k > 0 { d } else { v.push(7); }",
    ];
    for (at, form) in forms.into_iter().enumerate() {
        let f = format!("{total}fn f(k: i64, v: array<i64>, d: array<i64>) {{ {form} }}\n");
        let read = "v.push(1); v.push(2); let d: array<i64> = [4]; \
                    return total(f(1, v, d)) * 10 + total(f(0, v, d));";
        let stem = format!("beside_a_list_{at}");
        super::right(&stem, &on_list(&f, read), 50);
        let (_, said) = check(T, &format!("{stem}-q"), &on_list(&f, read));
        assert!(!said.contains(DOUBT), "{stem}: a warning\n{said}");
    }
    let number = "fn f(k: i64, v: array<i64>) { if k > 0 { k } else { v.push(7); } }\n";
    let src = on_list(number, "return f(0, v);");
    let (built, said, exe) = mlir("beside_a_number", &src);
    assert!(built && said.contains(DOUBT), "MLIR build\n{said}");
    assert_eq!(exe, Some(0), "MLIR value");
}

/// Catches: every value beside a store let through. The twin of the test above.
#[test]
fn a_collection_beside_a_number_stays_refused() {
    let rows = [
        ("list", "v: array<i64>", "if k > 0 { k } else { v }"),
        ("map", "m: map<i64, i64>", "if k > 0 { k } else { m }"),
        (
            "both",
            "v: array<i64>, m: map<i64, i64>",
            "if k > 0 { m } else { v }",
        ),
    ];
    for (stem, params, body) in rows {
        let names = params.split(", ").filter_map(|p| p.split_once(':'));
        let given: Vec<&str> = names.map(|(name, _)| name).collect();
        let items = format!("fn f(k: i64, {params}) -> i64 {{ {body} }}\n");
        let read = format!(
            "let m: map<i64, i64> = {{}}; return f(5, {});",
            given.join(", ")
        );
        refused(stem, &on_list(&items, &read), "E2001", "");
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
