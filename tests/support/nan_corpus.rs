// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Programs of the NaN rule: every way to make a NaN, through every way to see
//! its bits. The right values come from the rule (a visible NaN is
//! `0x7FF8000000000000`, as f32 `0x7FC00000`; a number keeps its bits), never
//! from an output.

#![allow(dead_code)] // Each test file uses a part of it.

pub const NAN64: i64 = 0x7FF8_0000_0000_0000;
pub const NAN32: i64 = 0x7FC0_0000;

/// Where the inputs come from: read at run time, or literals that a build tool can fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    RunTime,
    Literal,
}

pub struct Case {
    pub name: String,
    pub body: String,
    pub right: i64,
}

/// `(name, statements that bind x: f64)`; each x is a NaN.
pub const NANS: &[(&str, &str)] = &[
    ("zdiv", "let x: f64 = z / z;"),
    ("infsub", "let i: f64 = one / z; let x: f64 = i - i;"),
    ("zmulinf", "let x: f64 = z * (one / z);"),
    ("infdiv", "let i: f64 = one / z; let x: f64 = i / i;"),
    ("zsubnan", "let x: f64 = z - z / z;"),
    ("sqrtneg", "let x: f64 = sqrt(z - one);"),
    (
        "f32zdiv",
        "let y: f32 = z as f32; let x: f64 = (y / y) as f64;",
    ),
    (
        "payq",
        "let x: f64 = __mind_bits_to_f64(9221440491277516971 + zero);",
    ),
    (
        "payneg",
        "let x: f64 = __mind_bits_to_f64(-1688849860263645 + zero);",
    ),
    (
        "paysig",
        "let x: f64 = __mind_bits_to_f64(9219994337134247937 + zero);",
    ),
    (
        "payadd",
        "let x: f64 = __mind_bits_to_f64(9221440491277516971 + zero) + z;",
    ),
    (
        "first",
        "let x: f64 = __mind_bits_to_f64(9218868437227405313 + zero);",
    ),
    (
        "last",
        "let x: f64 = __mind_bits_to_f64(9223372036854775807 + zero);",
    ),
    (
        "negfirst",
        "let x: f64 = __mind_bits_to_f64(-4503599627370495 + zero);",
    ),
];

/// Bits of numbers beside the NaNs: they pass unchanged.
pub const NUMBERS: &[(&str, i64)] = &[
    ("two", 0x4000_0000_0000_0000),
    ("negzero", i64::MIN),
    ("inf", 0x7FF0_0000_0000_0000),
    ("neginf", 0xFFF0_0000_0000_0000_u64 as i64),
    ("max", 0x7FEF_FFFF_FFFF_FFFF),
    ("mindenorm", 1),
];

pub struct Place {
    pub name: &'static str,
    /// Statements that see x and end with an i64.
    pub see: &'static str,
    pub nan: i64,
    /// A number keeps its bits here.
    pub exact: bool,
}

const fn place(name: &'static str, see: &'static str, nan: i64, exact: bool) -> Place {
    Place {
        name,
        see,
        nan,
        exact,
    }
}

pub const PLACES: &[Place] = &[
    place("bits", "__mind_f64_to_bits(x)", NAN64, true),
    place(
        "cell",
        "let h: Held = Held::F(x); __mind_load_i64(h + 8)",
        NAN64,
        true,
    ),
    place(
        "field",
        "let s: Cells = Cells { xs: [2.0, 3.0] }; s.xs[1] = x; __mind_load_i64(s + 8)",
        NAN64,
        true,
    ),
    place(
        "array",
        "let mut a: [f64; 2] = [2.0, 3.0]; a[1] = x; __mind_f64_to_bits(a[1])",
        NAN64,
        true,
    ),
    place("same", "__mind_f64_to_bits(x as f64)", NAN64, true),
    place("call", "__mind_f64_to_bits(pass(x, 2 + zero))", NAN64, true),
    place(
        "round32",
        "let s: f32 = x as f32; __mind_f64_to_bits(s as f64)",
        NAN64,
        false,
    ),
    place(
        "array32",
        "let mut a: [f32; 2] = [2.0, 3.0]; a[1] = x as f32; __mind_f64_to_bits(a[1] as f64)",
        NAN64,
        false,
    ),
    place(
        "extarg",
        "let c: i64 = __mind_alloc(8); modf(x, c); __mind_load_i64(c)",
        NAN64,
        false,
    ),
    place(
        "extarg32",
        "let c: i64 = __mind_alloc(8); __mind_store_i64(c, 0); modff(x as f32, c); __mind_load_i64(c)",
        NAN32,
        false,
    ),
    place(
        "extcut32",
        "let c: i64 = __mind_alloc(8); __mind_store_i64(c, 0); modff(x, c); __mind_load_i64(c)",
        NAN32,
        false,
    ),
    place("extres", "__mind_f64_to_bits(trunc(x))", NAN64, false),
    place(
        "extres32",
        "__mind_f64_to_bits(truncf(x as f32) as f64)",
        NAN64,
        false,
    ),
];

/// Single programs: `(name, body, right)`.
const SINGLES: &[(&str, &str, i64)] = &[
    // An integer store puts a payload into the cell; the float is only loaded and stored.
    (
        "relay",
        "let a: Held = Held::F(one); __mind_store_i64(a + 8, -1688849860263645 + zero); let b: Held = match a { Held::F(y) => Held::F(y), Held::G(n) => Held::G(n), }; __mind_load_i64(b + 8)",
        NAN64,
    ),
    (
        "loop_store",
        "let n: f64 = __mind_bits_to_f64(-1688849860263645 + zero); let mut a: f64 = one; let mut h: Held = Held::G(0); let mut i: i64 = 0; while i < 3 + zero { a = a + n; h = Held::F(a); i = i + 1; } __mind_load_i64(h + 8)",
        NAN64,
    ),
    // The loop variable has the name of a literal before the loop.
    (
        "loop_literal",
        "let mut a: f64 = 1.0; let mut c: i64 = 0; let mut i: i64 = 0; while i < 3 + zero { c = __mind_f64_to_bits(a); a = z / z; i = i + 1; } c",
        NAN64,
    ),
    (
        "loop_count",
        "let mut c: i64 = 0; let mut i: i64 = 0; while i < 3 + zero { let x: f64 = z / z; if __mind_f64_to_bits(x) == 9221120237041090560 { c = c + 1; } i = i + 1; } c",
        3,
    ),
    (
        "branch",
        "let mut x: f64 = one; if zero == 0 { x = z / z; } __mind_f64_to_bits(x)",
        NAN64,
    ),
    (
        "sign_seen",
        "let x: f64 = z / z; __mind_f64_to_bits(copysign(one, x))",
        0x3FF0_0000_0000_0000,
    ),
    (
        "host_nan",
        "let t: i64 = __mind_alloc(8); __mind_store_i64(t, 3224115 + zero); __mind_f64_to_bits(nan(t))",
        NAN64,
    ),
    // Integers that look like a NaN are integers.
    (
        "int_cell",
        "let h: Held = Held::G(-1688849860263645 + zero); __mind_load_i64(h + 8)",
        -1688849860263645,
    ),
    (
        "int_kept",
        "let c: i64 = __mind_alloc(8); __mind_store_i64(c, 9219994337134247937 + zero); __mind_load_i64(c)",
        9219994337134247937,
    ),
    (
        "from_int",
        "let n: i64 = 3 + zero; __mind_f64_to_bits(n as f64)",
        0x4008_0000_0000_0000,
    ),
    (
        "compare",
        "let x: f64 = z / z; let mut c: i64 = 0; if x == x { c = c + 1; } if x != x { c = c + 2; } if x < one { c = c + 4; } c",
        2,
    ),
    ("to_int", "let x: f64 = z / z; x as i64", 0),
    // The trap: a selection of floats in the source does not make a NaN canonical.
    (
        "float_select",
        "let x: f64 = sqrt(z - one); let y: f64 = if x != x { __mind_bits_to_f64(9221120237041090560) } else { x }; let h: Held = Held::F(y); __mind_load_i64(h + 8)",
        NAN64,
    ),
];

/// `(kernel, result is stored, is a difference)`.
const KERNELS: &[(&str, bool, bool)] = &[
    ("__mind_blas_dot_f32", false, false),
    ("__mind_blas_dot_f32_v", false, false),
    ("__mind_blas_dot_l1_f32", false, true),
    ("__mind_blas_dot_l1_f32_v", false, true),
    ("__mind_blas_dot_linf_f32_v", false, true),
    ("__mind_blas_matmul_rmajor_f32", true, false),
    ("__mind_blas_matmul_rmajor_f32_v", true, false),
];

/// A program of its own: a build of fixed arrays and vector kernels together has no pipeline.
pub fn kernel_cases() -> Vec<Case> {
    let (mut out, inf) = (Vec::new(), 0x7F80_0000);
    // The last pair of f32 bits: inf*0 or inf-inf, a payload, and numbers.
    for &(kernel, stores, minus) in KERNELS {
        for (kind, a, b, right) in [
            ("inf", inf, if minus { inf } else { 0 }, NAN32),
            ("pay", 0x7FC1_2345, 0x3F80_0000, NAN32),
            (
                "num",
                0x4000_0000,
                0x3F80_0000,
                if minus { 0x3F80_0000 } else { 0x4000_0000 },
            ),
            // The sign and the infinities stay: -2.0 and 1.0, then an infinity and 1.0.
            (
                "neg",
                0xC000_0000,
                0x3F80_0000,
                if minus { 0x4040_0000 } else { 0xC000_0000 },
            ),
            ("big", inf, 0x3F80_0000, inf),
            (
                "low",
                0xFF80_0000,
                0x3F80_0000,
                if minus { inf } else { 0xFF80_0000 },
            ),
        ] {
            for n in [1, 9] {
                let last = 4 * (n - 1);
                let see = if stores {
                    format!(
                        "let c: i64 = __mind_calloc_cell(); {kernel}(a, b, c, 1, {n}); __mind_load_i64(c)"
                    )
                } else {
                    format!("{kernel}(a, b, {n})")
                };
                out.push(Case {
                    name: format!("{}-{kind}-n{n}", kernel.trim_start_matches("__mind_blas_")),
                    body: format!(
                        "let a: i64 = zeros(); let b: i64 = zeros(); \
                         __mind_store_i32(a + {last}, {a} + zero); __mind_store_i32(b + {last}, {b} + zero); {}",
                        see.replace("__mind_calloc_cell()", "zeros()")
                    ),
                    right,
                });
            }
        }
    }
    out
}

/// Each way to make a value through each place, then the single programs.
pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for p in PLACES {
        for (kind, make) in NANS {
            out.push(Case {
                name: format!("{kind}-{}", p.name),
                body: format!("{make} {}", p.see),
                right: p.nan,
            });
        }
        for (kind, bits) in NUMBERS.iter().filter(|_| p.exact) {
            // The most negative integer has no literal of its own.
            let text = format!("(({}) - 1)", bits.wrapping_add(1));
            out.push(Case {
                name: format!("{kind}-{}", p.name),
                body: format!("let x: f64 = __mind_bits_to_f64({text} + zero); {}", p.see),
                right: *bits,
            });
        }
    }
    for (name, body, right) in SINGLES {
        out.push(Case {
            name: name.to_string(),
            body: body.to_string(),
            right: *right,
        });
    }
    out
}

const C_FUNCTIONS: &[&str] = &[
    "fn modf(x: f64, whole: i64) -> f64;",
    "fn modff(x: f32, whole: i64) -> f32;",
    "fn trunc(x: f64) -> f64;",
    "fn truncf(x: f32) -> f32;",
    "fn copysign(x: f64, y: f64) -> f64;",
    "fn nan(tag: i64) -> f64;",
];

const HELPERS: &[&str] = &[
    "enum Held { F(f64), G(i64), }",
    "struct Cells { xs: [f64; 2], }",
    "fn pass(x: f64, k: i64) -> f64 { if k == 0 { return x; } pass(x, k - 1) }",
    "fn zeros() -> i64 { let p: i64 = __mind_alloc(64); let mut i: i64 = 0; \
     while i < 8 { __mind_store_i64(p + i * 8, 0); i = i + 1; } p }",
];

/// The declarations that `cases` use: an engine may refuse one that it does not know.
pub fn head(cases: &[Case]) -> String {
    let used = |decl: &&&str| {
        let name = decl.split([' ', '(']).nth(1).expect("declared name");
        let word = |body: &str| {
            body.split(|c: char| !c.is_alphanumeric())
                .any(|w| w == name)
        };
        cases.iter().any(|c| word(&c.body))
    };
    let c_functions: Vec<&str> = C_FUNCTIONS.iter().filter(used).copied().collect();
    let mut text = "import std.io;\n".to_string();
    if !c_functions.is_empty() {
        text.push_str(&format!("extern \"C\" {{ {} }}\n", c_functions.join(" ")));
    }
    for helper in HELPERS.iter().filter(used) {
        text.push_str(helper);
        text.push('\n');
    }
    text
}

/// `fn case_<i>(seed: i64) -> i64`; `seed` is 0, and only the build does not know it.
pub fn function(i: usize, case: &Case, form: Form) -> String {
    let inputs = match form {
        Form::RunTime => {
            "let zero: i64 = seed; let z: f64 = __mind_bits_to_f64(zero); \
             let one: f64 = __mind_bits_to_f64(4607182418800017408 + zero);"
        }
        Form::Literal => "let zero: i64 = 0; let z: f64 = 0.0; let one: f64 = 1.0;",
    };
    format!(
        "fn case_{i}(seed: i64) -> i64 {{\n    {inputs}\n    {}\n}}\n",
        case.body
    )
}

/// One program that prints the value of every case, one line each.
pub fn program(cases: &[Case], form: Form) -> String {
    let mut text = head(cases);
    for (i, case) in cases.iter().enumerate() {
        text.push_str(&function(i, case, form));
    }
    // The runtime call receives the address before the read: the build cannot know the zero.
    text.push_str(
        "fn main() -> i64 {\n    let cell: i64 = __mind_alloc(8);\n    __mind_store_i64(cell, 0);\n    \
         print_bytes(cell, 0);\n    let seed: i64 = __mind_load_i64(cell);\n",
    );
    for i in 0..cases.len() {
        text.push_str(&format!("    print(case_{i}(seed));\n"));
    }
    text.push_str("    0\n}\n");
    text
}

/// The programs of one form with their cases.
pub fn programs(form: Form) -> Vec<(String, Vec<Case>)> {
    [cases(), kernel_cases()]
        .map(|cases| (program(&cases, form), cases))
        .into()
}
