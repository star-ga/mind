// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Each pass runs where its form stands: a module is judged and written the same way by the
//! passes that its forms ask for and by all of them.

use super::*;
use crate::parser::{Code, P, unit_variants};

const ALL: Forms = Forms {
    functions: true,
    file_lets: true,
    types: true,
    declares: true,
    built_in_types: true,
    variants: true,
    enums: true,
    matches: true,
    closures: true,
    ifs: true,
    own_names: true,
    judged: true,
    floats: true,
    gradients: true,
    attributes: true,
    prints: true,
};

/// The module behind the passes and what they refuse; `None` for a text that does not parse.
fn outcome(src: &str, forms: impl Fn(&Module) -> Forms) -> Option<(Module, String)> {
    let code = Code::new(src);
    let mut p = P::new(&code.text);
    let mut module = p.parse_code(&code).ok()?;
    let (_, refused) = unit_variants::desugar_by(forms, &mut module, &p, &code.text, None);
    Some((module, format!("{refused:?}")))
}

/// A form that a pass looks for, and the pass that has to run for it.
type Row = (&'static str, fn(&mut Forms));

/// Each form at a place for statements.
const STATEMENTS: &[Row] = &[
    ("let a = Some(1, 2);", |f| f.variants = false),
    ("let a = Err();", |f| f.variants = false),
    ("let a = None { };", |f| f.variants = false),
    ("let a = Option::Nothing { };", |f| f.variants = false),
    ("let a = Result::Ok(1, 2);", |f| f.variants = false),
    ("let a = Option.Some(1, 2);", |f| f.variants = false),
    ("let a = match 3 { 1 => 2 };", |f| f.variants = false),
    ("let a = if 1 < 2 { 3 };", |f| f.ifs = false),
    ("let a = if 1 < 2 { 3 };", |f| f.judged = false),
    ("let a = (if 1 < 2 { 3 }) + 1;", |f| f.ifs = false),
    ("let a = 300u8;", |f| f.judged = false),
    ("let a = -200i8;", |f| f.judged = false),
    ("let a = -9223372036854775809;", |f| f.judged = false),
    ("let a = match 3 { 300u8 => 1, _ => 2 };", |f| {
        f.judged = false;
    }),
];

/// Forms of a function body: a `const` or a function there belongs to the block.
const OF_A_BODY: &[Row] = &[
    ("const K: i64 = 4; let a = K;", |f| f.own_names = false),
    ("const K: i64 = 4; K = 5;", |f| f.own_names = false),
    (
        "let k = 1; fn inner() -> i64 { return k; } let a = inner();",
        |f| f.own_names = false,
    ),
];

/// Forms of the items of a file.
const ITEMS: &[Row] = &[
    ("struct u8 { a: i64 }", |f| f.built_in_types = false),
    ("enum string { A, B }", |f| f.built_in_types = false),
    (
        "enum E { V { a: i64 } }\nfn f() -> i64 { let e = E::V { }; return 0; }",
        |f| f.variants = false,
    ),
    (
        "enum e { v, w }\nfn f() -> i64 { let x = v(1); return 0; }",
        |f| f.variants = false,
    ),
    (
        "type O = Option;\nfn f() -> i64 { let x = O::Some(1, 2); return 0; }",
        |f| f.variants = false,
    ),
    (
        "struct P { x: i64 }\nfn f(p: P) -> i64 { let P { x } = p; return x; }",
        |f| f.matches = false,
    ),
    (
        "struct P { x: i64 }\nlet P { x } = P { x: 1 };\nfn f() -> i64 { x = 3; return x; }",
        |f| f.file_lets = false,
    ),
    (
        "struct P { x: i64 }\nmodule m { let P { x } = P { x: 1 }; fn f() -> i64 { x = 3; return x; } }",
        |f| f.file_lets = false,
    ),
    ("let mut c = 0;\nfn f() -> i64 { c = 1; return c; }", |f| {
        f.functions = false
    }),
    ("let mut c = 0;\nfn f() -> i64 { c = 1; return c; }", |f| {
        f.file_lets = false
    }),
    (
        "module m { let mut c = 0; fn f() -> i64 { c = 1; return c; } }",
        |f| f.file_lets = false,
    ),
    (
        "fn f(a: i64, b: i64) -> i64 { return a - b; }\nlet x = f(b = 1, a = 2);",
        |f| f.judged = false,
    ),
    (
        "fn say() -> i64 { print(1); return 1; }\nconst K: i64 = say();\n\
         fn main() -> i64 { return K + K; }",
        |f| f.judged = false,
    ),
    ("extern const K: i64;\nlet x = K;", |f| f.judged = false),
    ("export struct S { a: i64 }", |f| f.judged = false),
    (
        "struct Q { a: i64 }\ntrait T { fn m(self: Self, n: i64) -> i64 }\n\
         impl T for Q { fn m(self: Q, n: i32) -> i64 { return 1; } }",
        |f| f.judged = false,
    ),
    ("let x = 1.2.3;", |f| f.judged = false),
];

/// The places of a statement in a file.
const PLACES: &[&str] = &[
    "@",
    "fn f() -> i64 { @ return 0; }",
    "module m { fn f() -> i64 { @ return 0; } }",
    "struct S { a: i64 }\ntrait T { fn m(self: Self) -> i64; }\n\
     impl T for S { fn m(self: S) -> i64 { @ return 0; } }",
    "fn f() -> i64 { let g = |; n: i64| -> i64 { @ n }; return g(1); }",
    "fn f(n: i64) -> i64 { if n > 1 { @ } else { @ } return 0; }",
    "fn f(n: i64) -> i64 { for i in 0..n { @ } return 0; }",
    "fn f(n: i64) -> i64 { while n > 1 { @ } return 0; }",
    "fn f(n: i64) -> i64 { match n { 1 => { @ 1 } _ => { 2 } } return 0; }",
    "fn f(n: i64) -> i64 { fn inner() -> i64 { @ return 1; } return inner(); }",
];

/// What the type check says of `module`, as `forms` ask for its parts.
fn judged(module: &Module, src: &str, forms: Forms) -> Vec<crate::diagnostics::Diagnostic> {
    let env = crate::type_checker::TypeEnv::default();
    crate::type_checker::check_module_types_by(forms, module, src, None, &env)
}

/// The places that this build reads: `while` belongs to `std-surface`.
fn places() -> impl Iterator<Item = &'static str> {
    let read = |place: &&str| cfg!(feature = "std-surface") || !place.contains("while");
    PLACES.iter().copied().filter(read)
}

/// `src` as its forms say, beside every pass. Without the pass of the row the answer is another
/// one, so the row has something to show. Returns false for a text that does not parse.
fn compare(src: &str, without: Option<fn(&mut Forms)>) -> bool {
    let Some(all) = outcome(src, |_| ALL) else {
        return false;
    };
    let asked = outcome(src, Forms::of).expect("it parsed before");
    assert_eq!(asked, all, "{src}");
    // The type check of a file runs in a second or more in a test build: the small ones.
    if src.len() < 3_000 {
        let types = |forms| format!("{:?}", judged(&all.0, src, forms));
        assert_eq!(types(Forms::of(&all.0)), types(ALL), "{src}");
    }
    if let Some(clear) = without {
        let mut forms = ALL;
        clear(&mut forms);
        let missed = outcome(src, |_| forms).expect("it parsed before");
        assert_ne!(missed, all, "the pass has nothing to do here: {src}");
    }
    true
}

#[test]
fn each_pass_runs_where_its_form_stands() {
    for &(src, clear) in ITEMS {
        assert!(compare(src, Some(clear)), "does not parse: {src}");
    }
    for (place, at) in places().zip(0..) {
        for &(form, clear) in STATEMENTS {
            assert!(
                compare(&place.replace('@', form), Some(clear)),
                "does not parse: {form} in {place}"
            );
        }
        // The pass does not look for the names around a function inside of a closure.
        let told = |form: &str| at > 0 && !(place.contains('|') && form.contains("fn inner"));
        for &(form, clear) in OF_A_BODY.iter().filter(|(form, _)| told(form)) {
            assert!(
                compare(&place.replace('@', form), Some(clear)),
                "does not parse: {form} in {place}"
            );
        }
    }
}

/// The same for every source of the repository but the largest ones.
/// The shortcut for a plain `let` in the parser asks no form, so `compare` does not see it.
#[test]
fn a_record_let_is_read_with_any_space_before_its_brace() {
    for head in ["let", "let mut", "let  mut "] {
        for space in ["", " ", "  ", "   ", "\t", " \t", "\t "] {
            for place in [
                "fn f(p: P) -> i64 { @ return x; }",
                "let p = P { x: 1 };\n@",
            ] {
                let form = format!("{head} P{space}{{ x }} = p;");
                let src = format!("struct P {{ x: i64 }}\n{}", place.replace('@', &form));
                let (_, refused) = outcome(&src, Forms::of).expect(&src);
                assert_eq!(refused, "[]", "{src}");
            }
        }
    }
}

#[test]
fn the_sources_of_the_repository_have_one_answer() {
    let mut files = Vec::new();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut folders: Vec<_> = ["std", "examples", "tests"].map(|f| root.join(f)).into();
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).expect("a folder of the repository") {
            let path = entry.expect("an entry").path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|e| e == "mind") {
                files.push(path);
            }
        }
    }
    files.sort();
    let read = |path: &std::path::PathBuf| std::fs::read_to_string(path).ok();
    let small = |text: &String| text.len() < 60_000;
    let texts: Vec<String> = files.iter().filter_map(read).filter(small).collect();
    let compared: usize = std::thread::scope(|scope| {
        let shares = texts.chunks(texts.len().div_ceil(4));
        let runs: Vec<_> = shares
            .map(|share| {
                let run = || share.iter().filter(|text| compare(text, None)).count();
                let deep = std::thread::Builder::new().stack_size(1 << 28);
                deep.spawn_scoped(scope, run).expect("a thread")
            })
            .collect();
        runs.into_iter()
            .map(|run| run.join().expect("one answer"))
            .sum()
    });
    assert!(compared > 1000, "{compared} sources compared");
}

/// Each flag that a check of the types asks, a program that the check has a word on, and the check
/// that has to run for it: without its flag the word is missing.
/// `functions` has no row: a function asks for the names of the file, and the check runs again.
const CHECKS: &[(&str, Row)] = &[
    (
        "duplicate constant",
        (
            "module a { const K: i64 = 1; pub fn fa() -> i64 { K } }\n\
             module b { const K: i64 = 2; pub fn fb() -> i64 { K } }",
            |f| f.declares = false,
        ),
    ),
    (
        "duplicate struct",
        (
            "module a { struct S { x: i64 } }\nmodule b { struct S { y: i64 } }",
            |f| f.declares = false,
        ),
    ),
    (
        "duplicate enum",
        (
            "module a { enum E { A, B } pub fn fa() -> i64 { return E::B as i64; } }\n\
             module b { enum E { B, A } pub fn fb() -> i64 { return E::B as i64; } }",
            |f| f.declares = false,
        ),
    ),
    (
        "alias cycle",
        (
            "type A = B;\ntype B = A;\nfn f(x: A) -> i64 { return 0; }",
            |f| f.types = false,
        ),
    ),
    (
        "float",
        ("let a = 1e999;", |f| {
            f.floats = false;
            f.matches = false;
        }),
    ),
    (
        "constant arm",
        (
            "const LIMIT: i64 = 3;\nlet a = match 3 { 1 => 1, LIMIT => 2 };",
            |f| f.matches = false,
        ),
    ),
    (
        "attribute",
        ("#[tset]\nfn f() -> i64 { return 0; }", |f| {
            f.attributes = false;
        }),
    ),
];

#[test]
fn a_check_without_its_form_would_miss_a_word() {
    for (label, (src, clear)) in CHECKS {
        assert!(compare(src, None), "does not parse: {label}");
        let module = crate::parser::parse(src).expect("it parsed before");
        let all = judged(&module, src, ALL);
        assert!(!all.is_empty(), "nothing is told: {label}");
        let mut forms = ALL;
        clear(&mut forms);
        assert_ne!(
            judged(&module, src, forms),
            all,
            "the check has nothing to do: {label}"
        );
    }
}

/// The codes that the type check gives for `src`.
fn told(src: &str) -> Vec<&'static str> {
    let module = crate::parser::parse(src).unwrap_or_else(|e| panic!("{src}: {e:?}"));
    let found = judged(&module, src, Forms::of(&module));
    found.into_iter().map(|d| d.code).collect()
}

/// A file without a function collects its names when a report asks for them. The report is the
/// one of a file whose names were collected first.
#[test]
fn a_report_of_a_script_knows_the_names_of_the_file() {
    let scripts = [
        "let a = b;\nlet b = 1;",
        "let a = 1;\na = c;",
        "c = 3;\nlet c = 1;",
        "let a = Color;",
        "struct S { a: i64 }\nlet x = S;",
        "enum E { A, B }\nlet x = E::C;",
        "enum E { A, B }\nlet x = E;",
        "type N = S;\nstruct S { a: i64 }\nlet x = N;",
        "const K: i64 = 1;\nK = 2;",
        "let x = Option::Many;",
        "let x = Shape::Round;",
        "import std.vec;\nlet x = vec::Nothing;",
        "module m { let k = 1; }\nlet x = m::k;",
        "trait T { fn m(self: Self) -> i64; }\nlet x = T::m;",
        "let a: Tensor[f32,(n, 2)] = 0;\nlet b = tensor.reshape(a, (m, 2));",
    ];
    let mut reports = 0;
    for src in scripts {
        assert!(compare(src, None), "does not parse: {src}");
        reports += usize::from(!told(src).is_empty());
    }
    assert!(reports >= 10, "{reports} scripts have a report");
}

#[test]
fn each_check_of_the_types_runs_where_its_form_stands() {
    let forms = [
        ("let a = 1e999;", "infinite_float"),
        ("let a = match 3 { 1 => 1, LIMIT => 2 };", "pattern_binds"),
    ];
    for (form, code) in forms {
        for place in places() {
            let src = format!("const LIMIT: i64 = 3;\n{}", place.replace('@', form));
            assert!(told(&src).contains(&code), "{code} is not told: {src}");
        }
    }
    let misspelled = [
        "#[tset]\nfn f() -> i64 { return 0; }",
        "module m { #[tset] fn f() -> i64 { return 0; } }",
        "#[tset]\nstruct S { a: i64 }",
        "#[tset]\nenum E { A, B }",
        "#[tset]\ntype N = i64;",
        "#[tset]\nconst K: i64 = 3;",
        "fn f() -> i64 { #[tset] for i in 0..3 { } return 0; }",
    ];
    for src in misspelled {
        assert!(told(src).contains(&"unknown_attribute"), "{src}");
    }
}
