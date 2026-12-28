// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A struct pattern in a `match` gives each name the field of that name.
//!
//! `match s { S { b, a: w } => w * 100 + b }` reads `s.b` and `s.a`, in the build and in `mindc
//! test`, at every place where a `match` can stand. A form without such a reading is refused with
//! a code and the position of its arm. Every right value is worked out from the source.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test struct_pattern_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "common/scope_rows.rs"]
mod scope_rows;

use common::project_parity::assert_both;
use libmind::pipeline::{CompileError, CompileOptions, compile_source_with_name};
use scope_rows::{mindc, values};
use std::process::Command;

const DECLS: &str = "struct S { a: i64, b: i64 }\nstruct One { v: i64 }\nstruct F64 { v: f64 }\n\
    struct F32 { v: f32 }\nstruct Bool { v: bool }\nstruct U8 { v: u8 }\nstruct I8 { v: i8 }\n\
    struct I32 { v: i32 }\nstruct U32 { v: u32 }\nstruct U64 { v: u64 }\nstruct Text { v: String }\n\
    struct Deep { p: S, q: i64 }\nstruct Three { d: Deep, o: One }\nstruct Narrow { a: u8, b: u8, i: i32 }\nstruct Pair { t: bool, f: f64, b: i64 }\nstruct Mixed { t: bool, a: i64, u: u8, f: f64, b: i64 }\n\
    enum Shape { Dot, Box { w: i64, h: i64 } }\n\
    fn mk(c: i64) -> S { return S { a: c, b: 9 }; }\nfn id(x: i64) -> i64 { return x; }\n\
    fn tail(s: S) -> i64 { match s { S { b, a } => a * 100 + b, } }\n\
    fn ret(s: S) -> i64 { return match s { S { b, a } => a * 100 + b, }; }\n\
    fn early(s: S) -> i64 { match s { S { a, b } if a > b => { return a; } S { a: _, b } => { return b; } } }\n";

/// `argument right-value body`; `c` is known at run time only.
const ROWS: &str = "
3 4 let s: One = One { v: c }; return match s { One { v } => v + 1, };
3 4 let s: One = One { v: c }; let r: i64 = match s { One { v: w } => w + 1, }; return r;
// By name, not by place.
3 309 let s: S = S { a: c, b: 9 }; return match s { S { a, b } => a * 100 + b, };
3 309 let s: S = S { a: c, b: 9 }; return match s { S { b, a } => a * 100 + b, };
3 309 let s: S = S { a: c, b: 9 }; return match s { S { b: a, a: b } => b * 100 + a, };
3 309 let s: S = S { b: 9, a: c }; return match s { S { b: y, a: x } => x * 100 + y, };
3 3 let s: S = S { a: c, b: 9 }; return match s { S { b: _, a } => a, };
2 52 let s: S = S { a: c, b: 5 }; return match s { S { a, b } => b * 10 + a, _ => 99, };
2 58 let s: S = S { a: c, b: 5 }; return match s { S { a, b: q } => q * 10 + a * 4, _ => 99, };
3 309 return tail(mk(c));
3 309 return ret(mk(c));
3 9 return early(mk(c));
12 12 return early(mk(c));
// The names end with the arm, and hide the outer ones inside of it.
3 107 let a: i64 = 100; let s: S = mk(c); let r: i64 = match s { S { a, b: _ } => a + 4, }; return a + r;
3 13 let v: i64 = c; let s: One = One { v: 10 }; return match s { One { v } => v, } + v;
// Arms run in written order; a guard sees the names of its own arm only.
3 1 let s: S = mk(c); return match s { S { a, b } if a < b => 1, S { a, b: _ } => a, };
12 12 let s: S = mk(c); return match s { S { a, b } if a < b => 1, S { a, b: _ } => a, };
12 7 let s: S = mk(c); return match s { S { a, b } if a < b => 1, _ => 7, };
12 21 let s: S = mk(c); return match s { S { a, b } if a < b => 1, w => w.a + w.b, };
3 50 let b: i64 = 50; let s: S = mk(c); return match s { S { a, b: x } if a > x => 1, _ => b, };
3 3 let s: S = mk(c); return match s { S { a, b: _ } => a, _ => 77, };
// The matched value runs once.
3 1009 let n = __mind_alloc(8); __mind_store_i64(n, 0); let r: i64 = match { __mind_store_i64(n, __mind_load_i64(n) + 1); mk(c) } { S { a, b } if a > b => a, S { a: _, b } => b, }; return __mind_load_i64(n) * 1000 + r;
// The types of the fields.
3 1 let s: Bool = Bool { v: c == 3 }; return match s { Bool { v } => if v { 1 } else { 0 }, };
4 0 let s: Bool = Bool { v: c == 3 }; return match s { Bool { v } if v => 1, _ => 0, };
200 200 let s: U8 = U8 { v: c as u8 }; return match s { U8 { v } => v as i64, };
200 44 let s: U8 = U8 { v: c as u8 }; return match s { U8 { v } => { let w: u8 = v + 100; w as i64 } };
200 -56 let s: I8 = I8 { v: c as i8 }; return match s { I8 { v } => v as i64, };
-5 -5 let s: I32 = I32 { v: c as i32 }; return match s { I32 { v } => v as i64, };
-1 2147483647 let s: U32 = U32 { v: c as u32 }; return match s { U32 { v } => (v / 2) as i64, };
-1 9223372036854775807 let s: U64 = U64 { v: c as u64 }; return match s { U64 { v } => (v / 2) as i64, };
3 5 let s: Text = Text { v: \"hallo\" }; return match s { Text { v } => v.len(), };
3 1 let s: Text = Text { v: \"hallo\" }; return match s { Text { v } => if v == \"hallo\" { 1 } else { 0 }, };
3 312 let d: Deep = Deep { p: mk(c), q: c }; return match d { Deep { q, p } => p.a * 100 + p.b + q, };
3 312 let d: Deep = Deep { p: mk(c), q: c }; return match d { Deep { q, p } => q + match p { S { b, a } => a * 100 + b, }, };
3 309 let d: Deep = Deep { p: mk(c), q: c }; return match d.p { S { b, a } => a * 100 + b, };
// A pattern inside of a pattern.
3 312 let d: Deep = Deep { p: mk(c), q: c }; return match d { Deep { q, p: S { b, a } } => a * 100 + b + q, };
3 9 let d: Deep = Deep { p: mk(c), q: c }; return match d { Deep { p: S { a, b: _ }, q: _ } if a > 5 => a, Deep { p: S { a: _, b }, q: _ } => b, };
3 3957 let t: Three = Three { d: Deep { p: mk(c), q: 5 }, o: One { v: 7 } }; return match t { Three { o: One { v }, d: Deep { q, p: S { b, a } } } => a * 1000 + b * 100 + q * 10 + v, };
// A literal in a field is a test; the arms keep their written order.
5 9 return match mk(c) { S { a: 5, b } => b, _ => 0, };
3 0 return match mk(c) { S { a: 5, b } => b, _ => 0, };
3 4 return match mk(c) { S { a: 5, b: 9 } => 1, S { a: 3, b: 8 } => 2, S { a: 4, b: _ } => 3, S { a: _, b: 9 } => 4, _ => 5, };
5 2 return match mk(c) { S { a: 5, b } if b > 9 => 1, S { a: 5, b: _ } => 2, _ => 3, };
5 1 return match mk(c) { S { a: 5, b } if b == 9 => 1, S { a: 5, b: _ } => 2, _ => 3, };
4 3 return match mk(c) { S { a: 5, b } if b == 9 => 1, S { a: 5, b: _ } => 2, _ => 3, };
-5 1 return match mk(c) { S { a: -5, b: _ } => 1, _ => 2, };
3 1 let s: Bool = Bool { v: c == 3 }; return match s { Bool { v: true } => 1, Bool { v: false } => 2, _ => 3, };
4 2 let s: Bool = Bool { v: c == 3 }; return match s { Bool { v: true } => 1, Bool { v: false } => 2, _ => 3, };
200 1 let s: U8 = U8 { v: c as u8 }; return match s { U8 { v: 200 } => 1, _ => 2, };
251 1 let s: I8 = I8 { v: c as i8 }; return match s { I8 { v: -5 } => 1, _ => 2, };
-1 1 let s: U64 = U64 { v: c as u64 }; return match s { U64 { v: 18446744073709551615 } => 1, _ => 2, };
3 2 let s: Text = Text { v: \"hallo\" }; return match s { Text { v: \"hall\" } => 1, Text { v: \"hallo\" } => 2, _ => 3, };
3 9 let d: Deep = Deep { p: mk(c), q: c }; return match d { Deep { p: S { a: 4, b: _ }, q: _ } => 1, Deep { p: S { a: 3, b }, q: 3 } => b, _ => 2, };
// The arms of a statement return.
3 309 match mk(c) { S { b, a } => return a * 100 + b, }
5 9 match mk(c) { S { a: 5, b } => return b, _ => return 0, }
3 0 match mk(c) { S { a: 5, b } => return b, _ => return 0, }
12 12 let s: S = mk(c); match s { S { a, b } if a > b => return a, _ => return 9, }
// The places of a `match`.
3 4 return id(match mk(c) { S { a, b: _ } => a + 1, });
3 13 return 9 + match mk(c) { S { a, b: _ } => a + 1, };
3 -4 return -match mk(c) { S { a, b: _ } => a + 1, };
3 4 let xs: [i64; 2] = [match mk(c) { S { a, b: _ } => a + 1, }, 5]; return xs[0];
3 7 let xs: [i64; 5] = [0, 0, 0, 0, 7]; return xs[match mk(c) { S { a, b: _ } => a + 1, }];
3 4 let t = (match mk(c) { S { a, b: _ } => a + 1, }, 5); return t.0;
3 4 let t: S = S { a: match mk(c) { S { a, b: _ } => a + 1, }, b: 0 }; return t.a;
3 1 if match mk(c) { S { a, b: _ } => a + 1, } == 4 { return 1; } return 0;
3 4 let mut n: i64 = 0; for i in 0..match mk(c) { S { a, b: _ } => a + 1, } { n = n + 1; } return n;
3 4 let mut n: i64 = 0; while n < match mk(c) { S { a, b: _ } => a + 1, } { n = n + 1; } return n;
3 4 let r: i64 = { let k: i64 = 1; match mk(c) { S { a, b: _ } => a + k, } }; return r;
3 4 return match 1 { 2 => 0, _ => match mk(c) { S { a, b: _ } => a + 1, }, };
3 4 let f = |c; x: i64| -> i64 { match mk(c) { S { a, b: _ } => a + x } }; return f(1);
3 4 let e: Shape = Shape::Box { w: match mk(c) { S { a, b: _ } => a + 1, }, h: 0 }; return match e { Shape::Box { w, h: _ } => w, Shape::Dot => 0, };
3 4 return if c > 9 { 0 } else { match mk(c) { S { a, b: _ } => a + 1, } };
// An arm as a statement: assignment, `continue`, `break`.
3 27 let mut n: i64 = 0; for i in 0..c { match mk(i) { S { a: _, b } => { n = n + b; } } } return n;
5 7 let mut n: i64 = 0; for i in 0..c { match mk(i) { S { a, b: _ } if a == 3 => { continue; } S { a, b: _ } => { n = n + a; } } } return n;
5 3 let mut n: i64 = 0; for i in 0..c { match mk(i) { S { a, b: _ } if a == 3 => { break; } S { a, b: _ } => { n = n + a; } } } return n;
// A field of type f64: in a pattern, in a read, in a store and beside a narrow field.
3 1 let s: F64 = F64 { v: 1.5 }; return match s { F64 { v } => if v > 1.0 { 1 } else { 0 }, };
3 7 let s: F64 = F64 { v: (c as f64) + 0.5 }; return match s { F64 { v } => (v * 2.0) as i64, };
3 7 let s: F64 = F64 { v: (c as f64) + 0.5 }; return (s.v * 2.0) as i64;
3 7 let mut s: F64 = F64 { v: 1.5 }; s.v = (c as f64) + 0.5; return (s.v * 2.0) as i64;
3 55 let p: Pair = Pair { t: c == 3, f: 2.5, b: c }; return match p { Pair { b, f, t } => if t { ((f + (b as f64)) * 10.0) as i64 } else { 0 }, };
3 15 let k = 3; let s: F64 = F64 { v: k }; return ((s.v / 2.0) * 10.0) as i64;
// A variant with named fields: the control.
3 309 let e: Shape = Shape::Box { w: c, h: 9 }; return match e { Shape::Box { h, w } => w * 100 + h, Shape::Dot => 0, };
";

/// The rows of `mindc test` only: the build has no struct with an `f32` field.
const FLOAT_ROWS: &str = "
3 1 let s: F32 = F32 { v: 1.5 }; return match s { F32 { v } => if v > 1.0 { 1 } else { 0 }, };
3 60309 let m: Mixed = Mixed { t: true, a: c, u: 200, f: 2.5, b: 9 }; return match m { Mixed { f, b, u, t, a } => if t && f > 2.0 { (u as i64) * 300 + a * 100 + b } else { 0 }, };
";

#[test]
fn a_name_of_a_struct_pattern_is_the_field_of_that_name() {
    values(DECLS, ROWS);
}

/// The same rows in `mindc test`: a function for each row that compares it with its right value.
#[test]
fn mindc_test_gives_the_same_values() {
    let rows = [ROWS, FLOAT_ROWS]
        .map(str::lines)
        .into_iter()
        .flatten()
        .filter(|line| !line.is_empty() && !line.starts_with("//"));
    let mut source = DECLS.to_string();
    let mut count = 0;
    for (at, row) in rows.enumerate() {
        let part: Vec<&str> = row.splitn(3, ' ').collect();
        // A closure is no form of `mindc test`.
        if part[2].contains('|') && !part[2].contains("||") {
            continue;
        }
        source += &format!(
            "fn row_{at}(c: i64) -> i64 {{ {} }}\n#[test]\nfn t_{at}() -> bool {{ return row_{at}({}) == {}; }}\n",
            part[2], part[0], part[1]
        );
        count += 1;
    }
    let dir = tempfile::tempdir().expect("scratch folder");
    std::fs::write(dir.path().join("rows.mind"), source).expect("write the rows");
    let out = Command::new(common::require_mindc())
        .current_dir(dir.path())
        .args(["test", "rows.mind"])
        .output()
        .expect("spawn mindc test");
    let text = String::from_utf8_lossy(&out.stdout);
    let passed = text.lines().filter(|line| line.ends_with("... ok")).count();
    assert!(
        out.status.success() && passed == count,
        "{passed} of {count}\n{text}"
    );
}

/// `p.f()` without an argument reads the field `f`: at its offset, with its width and its type.
/// `mindc test` has no such call.
#[test]
fn a_call_with_the_name_of_a_field_reads_that_field() {
    let rows = "
3 3 let n: Narrow = Narrow { a: c as u8, b: 200, i: -5 }; return n.a() as i64;
3 200 let n: Narrow = Narrow { a: c as u8, b: 200, i: -5 }; return n.b() as i64;
3 -5 let n: Narrow = Narrow { a: c as u8, b: 200, i: -5 }; return n.i() as i64;
3 309 let s: S = mk(c); return s.a() * 100 + mk(c).b();
3 25 let p: Pair = Pair { t: c == 3, f: 2.5, b: c }; return (p.f() * 10.0) as i64;
";
    values(DECLS, rows);
}

#[test]
fn print_takes_a_match_on_a_struct() {
    let dir = tempfile::tempdir().expect("scratch folder");
    let main = "pub fn main() -> i64 {\n    let s: One = One { v: 7 };\n\
        print(match s { One { v } => v, });\n    let t: Text = Text { v: \"hey\" };\n\
        print(match t { Text { v } => v, });\n    let u: U8 = U8 { v: 200 };\n\
        print(match u { U8 { v } => v, });\n    print(match mk(5) { S { b, a } => a * 10 + b, });\n    0\n}\n";
    std::fs::write(dir.path().join("p.mind"), format!("{DECLS}{main}")).expect("write");
    let args = [
        "build",
        "p.mind",
        "--backend",
        "mlir",
        "--release",
        "--emit=binary",
        "--out=p.bin",
    ];
    mindc(dir.path(), &args);
    let out = Command::new(dir.path().join("p.bin"))
        .output()
        .expect("run");
    // `print` writes a text without a line end, and a number with one.
    assert_eq!(String::from_utf8_lossy(&out.stdout), "7\nhey200\n59\n");
}

#[test]
fn a_struct_of_another_module_is_read_by_its_own_names() {
    let lib: &[(&str, &str)] = &[(
        "shapes",
        "pub struct P { x: i64, y: i64 }\npub fn mk(k: i64) -> P { return P { x: k, y: 9 }; }\n\
         pub fn sum(p: P) -> i64 { return match p { P { y, x } if x > 5 => y, P { y, x } => x * 2 + y, }; }\n",
    )];
    let main = "import shapes;\nfn score() -> i64 { let p: shapes.P = shapes.mk(3); return match p { shapes.P { y, x } => x * 10 + y, }; }";
    assert_both("struct_pattern_imported", main, lib, 39);
    // A `match` in the other module reads the fields there too.
    let main = "import shapes;\nfn score() -> i64 { return shapes.sum(shapes.mk(3)) * 10 + shapes.sum(shapes.mk(6)); }";
    assert_both("struct_pattern_in_a_module", main, lib, 159);
}

/// The code and the text at the span of the first error of `body`, from the type check.
fn refusal(body: &str) -> (String, String) {
    let source = format!(
        "{DECLS}enum Hue {{ Red, Green }}\nstruct Tint {{ v: Hue }}\nfn f(c: i64) -> i64 {{ {body} }}\n"
    );
    match compile_source_with_name(&source, None, &CompileOptions::default()) {
        Err(CompileError::TypeError(errors) | CompileError::ParseError(errors)) => {
            let span = errors[0].span.as_ref().expect("a position");
            let line = source.lines().nth(span.line as usize - 1).unwrap_or("");
            let text = line.chars().skip(span.column as usize - 1).take(12);
            (errors[0].code.to_string(), text.collect())
        }
        Err(other) => (format!("{other:?}"), String::new()),
        Ok(_) => ("accepted".to_string(), body.to_string()),
    }
}

#[test]
fn a_struct_pattern_without_a_reading_is_refused_at_its_arm() {
    let form = "match::struct_pattern";
    for (body, code, at) in [
        // A literal of another type, the pattern of another struct and a variant in a field.
        (
            "return match mk(c) { S { a: 1.5, b } => b, _ => 0, };",
            form,
            "S { a: 1.5, ",
        ),
        (
            "return match mk(c) { S { a, b: \"x\" } => a, _ => 0, };",
            form,
            "S { a, b: \"x",
        ),
        (
            "let s: Bool = Bool { v: c > 1 }; return match s { Bool { v: 2 } => 1, _ => 0, };",
            form,
            "Bool { v: 2 ",
        ),
        (
            "let t: Tint = Tint { v: Hue::Red }; return match t { Tint { v: 1 } => 1, _ => 0, };",
            form,
            "Tint { v: 1 ",
        ),
        (
            "let d: Deep = Deep { p: mk(c), q: 1 }; return match d { Deep { p: One { v }, q } => v + q, };",
            form,
            "Deep { p: On",
        ),
        (
            "let t: Tint = Tint { v: Hue::Red }; return match t { Tint { v: Green } => 1, _ => 0, };",
            // The bare name is refused first, at the name: it is a variant of the enum.
            "E2301",
            "Green } => 1",
        ),
        (
            "let t: Tint = Tint { v: Hue::Red }; return match t { Tint { v: Hue::Green } => 1, _ => 0, };",
            form,
            "Tint { v: Hu",
        ),
        // An unknown field and a field that is named two times.
        (
            "return match mk(c) { S { a, z } => a, };",
            form,
            "S { a, z } =",
        ),
        (
            "return match mk(c) { S { a, b, z } => a, };",
            form,
            "S { a, b, z ",
        ),
        (
            "return match mk(c) { S { a, b, a: x } => a, };",
            form,
            "S { a, b, a:",
        ),
        (
            "return match mk(c) { S { a: x, b: x } => x, };",
            form,
            "S { a: x, b:",
        ),
        // An arm of another form or another struct, also behind the arm that ends the match.
        (
            "return match mk(c) { S { a, b } if a > b => 1, 5 => 2, _ => 3, };",
            form,
            "5 => 2, _ =>",
        ),
        (
            "return match mk(c) { S { a, b } => a + b, One { v } => v, };",
            form,
            "One { v } =>",
        ),
        (
            "return match mk(c) { Nope { v } => v, };",
            form,
            "Nope { v } =",
        ),
        // Each arm can fail.
        (
            "return match mk(c) { S { a, b } if a > b => 1, };",
            "match::non_exhaustive",
            "S { a, b } i",
        ),
        (
            "return match mk(c) { S { a: 5, b } => b, S { a: _, b: 9 } => 1, };",
            "match::non_exhaustive",
            "S { a: _, b:",
        ),
    ] {
        assert_eq!(refusal(body), (code.to_string(), at.to_string()), "{body}");
    }
    // An arm that never runs is read by the type check.
    let dead = refusal("return match mk(c) { S { a, b } => a + b, _ => nowhere, };");
    assert_eq!(dead.0, "E2002");
    // The valid twin of all of them.
    assert_eq!(
        refusal("return match mk(c) { S { a, b } => a + b, };").0,
        "accepted"
    );
}

/// A pattern that names another struct than the matched value has: its fields are at other
/// places, so the build and `mindc test` both stop.
#[test]
fn a_value_of_another_type_is_refused() {
    let dir = tempfile::tempdir().expect("scratch folder");
    for (at, value) in ["5", "One { v: 5 }", "Shape::Dot", "\"text\"", "id(c)"]
        .iter()
        .enumerate()
    {
        let source = format!(
            "{DECLS}pub fn f(c: i64) -> i64 {{ let t = {value}; return match t {{ S {{ a, b }} => a + b, }}; }}\n\
             #[test]\nfn t() -> bool {{ return f(1) == f(1); }}\n"
        );
        let name = format!("r{at}.mind");
        std::fs::write(dir.path().join(&name), source).expect("write");
        for args in [&["test", &name][..], &[&name, "--emit-shared", "r.so"]] {
            let out = Command::new(common::require_mindc())
                .current_dir(dir.path())
                .args(args)
                .output()
                .expect("spawn mindc");
            let text = [out.stdout, out.stderr].concat();
            let text = String::from_utf8_lossy(&text);
            // The type check refuses most of them before the lowering does.
            let named = [
                "struct pattern on a value that has another type",
                "[E2001]: the pattern names another struct than the one this value has",
                "[E2001] expected the type `S` here, and this is the type `",
                "[E2001]: expected the type `S` here, and this is the type `",
                "[E2026]: a variable of type `S` cannot hold a number",
            ]
            .iter()
            .any(|said| text.contains(said));
            assert!(!out.status.success() && named, "{value} {args:?}: {text}");
        }
    }
}
