// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A loop with `#[collapse]` has the value of the same loop without it.
//!
//! The closed form of `x = f(x)` needs the value that `x` has when the loop starts, and every
//! closed form computes in `Z/2^64`. Where the source does not show if that holds, the loop runs
//! as written and `mindc check` says so, but a start value that may change is an error, and so is
//! a loop without a closed form. The expected numbers are worked out by hand. The base map `half`
//! gives 9 above 5 and 2 below, so each value that the loop starts from shows in the end.
//!
//! Faults that turn a row red: in `src/opt/collapse/proof.rs` `sets` that finds no assignment
//! (`a_start_that_changes_is_refused`) or finds one of a hidden name (`starts`), `hold` that
//! always agrees (`widths`), a `let` of the evaluator that outlives its branch (`scopes`), the
//! sum of the two bounds in the closed form (`ranges`).

#![cfg(all(
    unix,
    feature = "std-surface",
    feature = "mlir-build",
    feature = "cross-module-imports"
))]

mod common;
#[path = "collapse_start_value_run/edges.rs"]
mod edges;
#[path = "collapse_start_value_run/names.rs"]
mod names;
#[path = "collapse_start_value_run/random.rs"]
mod random;
use common::{gate, legs, mindc_bin, scratch_dir};
use std::process::Command;

const TARGET: &str = "collapse_start_value_run";
const HALF: &str = "fn half(x: i64) -> i64 { if x > 5 { 9 } else { 2 } }\n";

/// Build `src` with the MLIR back end: what the program prints, and its exit status.
fn ran(stem: &str, src: &str) -> Option<(String, i32)> {
    let dir = scratch_dir(TARGET);
    let (path, exe) = (dir.join(format!("{stem}.mind")), dir.join(stem));
    std::fs::write(&path, src).expect("write the program");
    let out = Command::new(mindc_bin())
        .args(["build", "--backend=mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", exe.display()))
        .arg(&path)
        .output()
        .expect("spawn mindc build");
    if !gate::compiled(TARGET, &out) {
        return None;
    }
    let run = Command::new("timeout").arg("30").arg(&exe).output();
    let run = run.expect("run the program");
    let text = String::from_utf8_lossy(&run.stdout).replace('\n', " ");
    Some((text.trim_end().to_string(), run.status.code().unwrap_or(-1)))
}

fn prints(stem: &str, src: &str, want: &str) {
    let (status, text) = legs::check(TARGET, stem, src);
    assert_eq!(status, 0, "{stem}: {text}");
    let Some(got) = ran(stem, src) else { return };
    assert_eq!(got, (want.to_string(), 0), "{stem}");
}

/// The start values that may occur give two ends, or one is not known: the loop is an error. The
/// closed form from the first start had the value 9 where the plain loop has 2.
#[test]
fn a_start_that_changes_is_refused() {
    let front = "let mut x: i64 = 1000;";
    for (stem, before, want) in [
        ("branch", "if c > 0 { x = 1 }", "2"),
        (
            "whiles",
            "let mut j: i64 = 0; while j < c { x = 1; j = j + 1 }",
            "2",
        ),
        ("range_loop", "for j in 0..c { x = 1 }", "2"),
        ("arms", "match c { 0 => { x = 1000 } _ => { x = 1 } }", "2"),
        ("block", "{ x = 1 }", "2"),
        ("param", "if c < 9 { x = c }", "2"),
        ("in_value", "let y: i64 = { x = 1; 7 };", "2"),
        ("tuple", "let mut (x, y) = (c, 2);", "2"),
    ] {
        let src = format!(
            "{HALF}fn f(c: i64) -> i64 {{ {front} {before} #[collapse] for i in 0..100 {{ x = half(x) }} x }}\npub fn main() -> i64 {{ print(f(1)); 0 }}\n"
        );
        let (status, text) = legs::check(TARGET, stem, &src);
        assert!(status == 1 && text.contains("E2215"), "{stem}: {text}");
        let plain = format!("{stem}_plain");
        let Some(got) = ran(&plain, &src.replace("#[collapse]", "")) else {
            return;
        };
        assert_eq!(got, (want.to_string(), 0), "{stem}");
    }
}

/// The loop is replaced: each start that may occur gives one end, or the changed name is another
/// variable.
#[test]
fn starts() {
    let src = "fn half(x: i64) -> i64 { if x > 5 { 9 } else { 2 } }
fn branch(c: i64) -> i64 { let mut x: i64 = 1000; if c > 0 { x = 77 } #[collapse] for i in 0..100 { x = half(x) } x }
fn loops(c: i64) -> i64 { let mut x: i64 = 1; for j in 0..c { x = 3 } #[collapse] for i in 0..100 { x = half(x) } x }
fn hidden(c: i64) -> i64 { let mut x: i64 = 1000; if c > 0 { let mut x: i64 = 1; x = 2; } #[collapse] for i in 0..100 { x = half(x) } x }
fn inner(c: i64) -> i64 { let mut x: i64 = 1000; for j in 0..c { x = 1; #[collapse] for i in 0..100 { x = half(x) } } x }
fn never() -> i64 { let mut x: i64 = 1000; if 1 > 2 { x = 1 } #[collapse] for i in 0..100 { x = half(x) } x }
fn always(c: i64) -> i64 { let mut x: i64 = 1000; if 2 > 1 { x = 1 } else { x = c } #[collapse] for i in 0..100 { x = half(x) } x }
fn again() -> i64 { let mut x: i64 = 1000; let mut x: i64 = 1; #[collapse] for i in 0..100 { x = half(x) } x }
pub fn main() -> i64 {
    print(branch(0)); print(branch(1)); print(loops(0)); print(loops(1));
    print(hidden(1)); print(inner(0)); print(inner(2)); print(again());
    print(never()); print(always(8));
    0
}
";
    prints("starts", src, "9 9 2 2 9 1000 2 2 9 2");
}

/// A range without rounds changes nothing.
#[test]
fn rounds() {
    let src = "fn neg(x: i64) -> i64 { 0 - x }
pub fn main() -> i64 {
    let mut a: i64 = 7; #[collapse] for i in 0..0 { a = neg(a) } print(a);
    let mut e: i64 = 7; #[collapse] for i in 5..2 { e = neg(e) } print(e);
    0
}
";
    prints("rounds", src, "7 7");
}

#[test]
fn widths() {
    let src = "fn top(x: u64) -> u64 { if x - 1 > 5 { 9 } else { 2 } }
fn low(x: u8) -> u8 { x + 100 }
fn small() -> u8 { let mut s: u8 = 3; #[collapse] for i in 0..300 { s = s + 7 } s }
fn power(r: u8) -> u8 { let mut s: u8 = 3; #[collapse] for i in 0..9 { s = s * r } s }
pub fn main() -> i64 {
    let mut a: u64 = 0; #[collapse] for i in 0..100 { a = top(a) } print(a as i64);
    let mut b: u8 = 200; #[collapse] for i in 0..3 { b = low(b) } print(b as i64);
    print(small() as i64); print(power(7) as i64);
    0
}
";
    // 500 mod 256; 3 + 2100 = 2103 mod 256; 3 * 7^9 = 121060821 mod 256.
    prints("widths", src, "9 244 55 213");
}

#[test]
fn scopes() {
    let src = "fn f(x: i64) -> i64 { let y: i64 = 3; if x > 5 { let y: i64 = 100; } y }
fn g(x: i64) -> i64 { let mut y: i64 = 3; if x > 1 { y = 100 } y }
fn half(x: i64) -> i64 { if x > 5 { 9 } else { 2 } }
fn local() -> i64 { let k: i64 = 3; let half = |k; x: i64| -> i64 { if x > 5 { 4 } else { k } }; let mut x: i64 = 1000; #[collapse] for i in 0..100 { x = half(x) } x }
fn same(c: i64) -> i64 { let mut i: i64 = 5; #[collapse] for i in 0..3 { i = i + 1 } i }
pub fn main() -> i64 {
    let mut x: i64 = 1000; #[collapse] for i in 0..3 { x = f(x) } print(x);
    let mut y: i64 = 1000; #[collapse] for i in 0..9 { y = g(y) } print(y);
    print(local()); print(same(0));
    0
}
";
    prints("scopes", src, "3 100 3 5");
}

/// Each shape two times, with the attribute and without it, over the inputs at its edges.
#[test]
fn pairs() {
    let maps = "fn step(x: i64) -> i64 { if x > 10 { return 100; } 0 }
fn inner(x: i64) -> i64 { let y: i64 = 1; if x < 100 { let y: i64 = 50; if y > 60 { return 3; } } y }
fn wide(x: u64) -> u64 { (x - 9) / 3 }
fn low32(x: i64) -> i32 { x as i32 } fn low32u(x: i64) -> u32 { x as u32 }
fn cut(x: i64) -> i64 { let y: i32 = low32(x); y + 2147483645 }
fn cut32(x: i64) -> i64 { let y: u32 = low32u(x); y + 5 }
";
    let shapes = [
        (
            "sum",
            "(k: i64, lo: i64, hi: i64) -> i64 { let mut s: i64 = 0; @for i in lo..hi { s = s + i * k } s }",
        ),
        (
            "power",
            "(k: i64, lo: i64, hi: i64) -> i64 { let mut s: i64 = 3; @for i in lo..hi { s = s * k } s }",
        ),
        (
            "start",
            "(k: i64, lo: i64, hi: i64) -> i64 { let mut x: i64 = 50; if k > 0 { x = 77 } @for i in 0..100 { x = step(x) } x }",
        ),
        (
            "scope",
            "(k: i64, lo: i64, hi: i64) -> i64 { let mut x: i64 = 5; @for i in 0..100 { x = inner(x) } x }",
        ),
        (
            "unsigned",
            "(k: i64, lo: i64, hi: i64) -> i64 { let mut x: u64 = 5; @for i in 0..1000 { x = wide(x) } x as i64 }",
        ),
        (
            "narrow",
            "(k: i64, lo: i64, hi: i64) -> i64 { let mut s: i64 = 3; @for i in 0..1 { s = cut(s) - 2147483645 } s }",
        ),
        (
            "narrow32",
            "(k: i64, lo: i64, hi: i64) -> i64 { let mut s: i64 = 0 - 1; @for i in 0..3 { s = cut32(s) } s }",
        ),
    ];
    let edges = [
        "1, 9223372036854775804, 9223372036854775807",
        "3, 0 - 9223372036854775807, 0 - 9223372036854775802",
        "0 - 5, 0 - 3, 4",
        "9223372036854775807, 2, 9",
        "0, 7, 7",
        "2, 9, 3",
        "0 - 1, 1, 2",
    ];
    let (mut src, mut calls) = (maps.to_string(), String::new());
    for (name, body) in shapes {
        for (kind, mark) in [("plain", ""), ("marked", "#[collapse] ")] {
            src += &format!("fn {kind}_{name}{}\n", body.replace('@', mark));
        }
        for at in edges {
            calls += &format!("print(plain_{name}({at})); print(marked_{name}({at}));\n");
        }
    }
    src += &format!("pub fn main() -> i64 {{ {calls} 0 }}\n");
    let Some((text, status)) = ran("pairs", &src) else {
        return;
    };
    let values: Vec<&str> = text.split(' ').collect();
    assert_eq!((values.len(), status), (2 * shapes.len() * edges.len(), 0));
    for (at, pair) in values.chunks(2).enumerate() {
        let (shape, edge) = (shapes[at / edges.len()].0, edges[at % edges.len()]);
        assert_eq!(pair[0], pair[1], "{shape}({edge})");
    }
    // Three of them by hand; the sum is 3 * (2^63 - 1) - 6 in 64 bits.
    let first = |shape: usize| values[2 * shape * edges.len()];
    assert_eq!(first(0), "9223372036854775799");
    assert_eq!((first(2), first(3)), ("100", "1"));
}

/// The bounds near the end of their type: their sum overflows and their distance does not.
#[test]
fn ranges() {
    let src = "fn signed(lo: i64, hi: i64) -> i64 { let mut s: i64 = 0; #[collapse] for i in lo..hi { s = s + i } s }
fn plain(lo: i64, hi: i64) -> i64 { let mut s: i64 = 0; for i in lo..hi { s = s + i } s }
fn unsigned(lo: u64, hi: u64) -> u64 { let mut s: u64 = 0; #[collapse] for i in lo..hi { s = s + i } s }
pub fn main() -> i64 {
    print(signed(9223372036854775798, 9223372036854775807));
    print(plain(9223372036854775798, 9223372036854775807));
    print(unsigned(18446744073709551600, 18446744073709551611) as i64);
    print(signed(0, 101)); print(signed(-7, 4)); print(signed(4, -7)); print(signed(3, 4));
    0
}
";
    // 9 * (2^63 - 1) - 45 = 2^63 - 54 in 64 bits; -(6 + 7 + .. + 16); -7 - 6 - 5 - 4.
    prints(
        "ranges",
        src,
        "9223372036854775754 9223372036854775754 -121 5050 -22 0 3",
    );
}

/// The plain loop stops in a division by zero, so there is no closed form. The smallest number by
/// -1 is itself.
#[test]
fn traps() {
    let zero = "fn f(x: i64) -> i64 { 10 / x }
pub fn main() -> i64 { let mut x: i64 = 0; #[collapse] for i in 0..0 { x = f(x) } print(x); #[collapse] for i in 0..5 { x = f(x) } print(x); 0 }
";
    let least = "fn f(x: i64) -> i64 { (x - 9223372036854775807 - 1) / (0 - 1) }
fn g(x: i64) -> i64 { if f(0) < 0 { 3 } else { 4 } }
pub fn main() -> i64 { let mut x: i64 = 0; print(x); #[collapse] for i in 0..5 { x = g(x) } print(x); 0 }
";
    prints("least", least, "0 3");
    for (stem, src) in [("zero", zero)] {
        let (status, text) = legs::check(TARGET, stem, src);
        assert!(status == 1 && text.contains("E2214"), "{stem}: {text}");
        let Some(got) = ran(stem, &src.replace("#[collapse]", "")) else {
            return;
        };
        assert_eq!(got, ("0".to_string(), 79), "{stem}");
    }
}

/// `mindc check` names each loop that runs as written; a proven loop has no word, and a loop of
/// no supported shape is an error.
#[test]
fn the_check_says_which_loop_runs() {
    let of = |body: &str| {
        format!(
            "{HALF}fn low(x: i64) -> u8 {{ if x > 5 {{ 9 }} else {{ 2 }} }}\npub fn f(s: i64, n: i64) -> i64 {{ let mut x: i64 = 1000; {body} x }}\n"
        )
    };
    let cases = [
        (
            "runtime",
            "x = s; #[collapse] for i in 0..100 { x = half(x) }",
            1,
            "E2215",
        ),
        (
            "changed",
            "if n > 3 { x = s } #[collapse] for i in 0..100 { x = half(x) }",
            1,
            "E2215",
        ),
        (
            "again",
            "if n > 3 { x = 5 } x = s; #[collapse] for i in 0..100 { x = half(x) }",
            1,
            "E2215",
        ),
        (
            "width",
            "#[collapse] for i in 0..100 { x = low(x) }",
            0,
            "E2214",
        ),
        (
            "bounds",
            "#[collapse] for i in 0..n { x = half(x) }",
            1,
            "E2215",
        ),
        (
            "cycle",
            "#[collapse] for i in 0..9 { x = 0 - x }",
            1,
            "E2211",
        ),
        (
            "early",
            "#[collapse] for i in 0..1 { x = half(x) }",
            1,
            "E2213",
        ),
        (
            "grows",
            "#[collapse] for i in 0..99999 { x = x * 3 + x }",
            1,
            "E2212",
        ),
        (
            "proven",
            "#[collapse] for i in 0..100 { x = half(x) }",
            0,
            "",
        ),
        ("sum", "#[collapse] for i in s..n { x = x + i }", 0, ""),
        (
            "square",
            "#[collapse] for i in 0..9 { x = x + i * i }",
            1,
            "E2201",
        ),
        (
            "ratio",
            "#[collapse] for i in 0..9 { x = x * i }",
            1,
            "E2202",
        ),
        (
            "reads",
            "#[collapse] for i in 0..9 { x = half(x + i) }",
            1,
            "E2214",
        ),
    ];
    for (stem, body, status, code) in cases {
        let (got, text) = legs::check(TARGET, stem, &of(body));
        assert_eq!(got, status, "{stem}: {text}");
        let named = if code.is_empty() {
            !text.contains("E22")
        } else {
            text.contains(code)
        };
        assert!(named, "{stem}: want `{code}` in {text}");
        assert_eq!(
            status == 0 && !code.is_empty(),
            text.contains("runs as written"),
            "{stem}: {text}"
        );
    }
}

/// The other engines: `mindc test` has the values, and the native back end has them or refuses.
#[test]
fn other_engines() {
    let seq = format!(
        "{HALF}fn seq(c: i64) -> i64 {{ let mut x: i64 = 1000; if c > 0 {{ x = 77 }} #[collapse] for i in 0..100 {{ x = half(x) }} x }}\n"
    );
    let test = format!("{seq}#[test]\nfn both() -> bool {{ seq(0) == 9 && seq(1) == 9 }}\n");
    let (status, text) = legs::eval_test(TARGET, "evaluator", &test);
    assert!(status == 0 && text.contains("1 passed"), "{text}");
    let main = format!("{seq}pub fn main() -> i64 {{ seq(0) * 10 + seq(1) }}\n");
    match legs::native(TARGET, "native", &main) {
        legs::Native::Ran(status) => assert_eq!(status, 99),
        legs::Native::Refused(key) => assert!(key.starts_with("lane."), "{key}"),
        legs::Native::Failed(text) => panic!("{text}"),
    }
}
