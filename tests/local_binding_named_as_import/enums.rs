// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Programs with a binding that has the name of an enum or of an invariant.

use super::Files;

/// Name, sources, exit status. The status is the value of the local, not the one of the enum.
pub const VALUES: &[(&str, Files, i32)] = &[
    (
        "e01",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn main() -> i64 {\n    let E = S { A: 7, B: 3 };\n    return E.B;\n}\n",
        )],
        3,
    ),
    (
        "e02",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn f(E: S) -> i64 { return E.B; }\nfn main() -> i64 { return f(S { A: 7, B: 3 }); }\n",
        )],
        3,
    ),
    (
        "e05",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\ntrait G { fn C(self) -> i64 }\nenum F { C(i64), D, }\nimpl G for S { fn C(self) -> i64 { return 70; } }\nfn main() -> i64 {\n    let F = S { A: 7, B: 3 };\n    return F.C();\n}\n",
        )],
        70,
    ),
    (
        "e06",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn main() -> i64 {\n    let c = 0;\n    let g = |c; E: S| -> i64 { E.B + c };\n    return g(S { A: 7, B: 3 });\n}\n",
        )],
        3,
    ),
    (
        "e08",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn main() -> i64 {\n    let (E, b) = (S { A: 7, B: 3 }, 1);\n    return E.B + b;\n}\n",
        )],
        4,
    ),
    (
        "e09",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn main() -> i64 {\n    let E = 5;\n    let v = E.B;\n    return match v { E.A => 1, E.B => E + 1, };\n}\n",
        )],
        6,
    ),
    (
        "e10",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn main() -> i64 {\n    let E = E.B;\n    return match E { E.A => 1, E.B => 2, };\n}\n",
        )],
        2,
    ),
    (
        "e11",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn main() -> i64 {\n    let E = E.A;\n    if E == E.A { return 1; }\n    return 2;\n}\n",
        )],
        1,
    ),
    (
        "e12",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn main() -> i64 {\n    let mut E = S { A: 7, B: 3 };\n    E.B = 9;\n    return E.B;\n}\n",
        )],
        9,
    ),
    (
        "e13",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nstruct N { B: S }\nfn main() -> i64 {\n    let E = N { B: S { A: 5, B: 3 } };\n    return E.B.A;\n}\n",
        )],
        5,
    ),
    (
        "e14",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn main() -> i64 {\n    let c = 1;\n    let mut t = 0;\n    if c == 1 { let E = S { A: 7, B: 3 }; t = E.B; }\n    let v = E.B;\n    return match v { E.A => 100, E.B => t + 1, };\n}\n",
        )],
        4,
    ),
    (
        "e15",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { A: i64, B: i64 }\nfn main() -> i64 {\n    let E = S { A: 1, B: 7 };\n    return E.B;\n}\n",
            ),
            ("defs.mind", "pub enum E { A, B, }\n"),
        ],
        7,
    ),
    (
        "e16",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn main() -> i64 {\n    let E = S { A: 7, B: 3 };\n    return E::B as i64 + 2;\n}\n",
        )],
        3,
    ),
    (
        "e17",
        &[(
            "main.mind",
            "struct S { V: i64 }\nenum E { V(i64), W, }\nfn main() -> i64 {\n    let E = S { V: 5 };\n    return E.V;\n}\n",
        )],
        5,
    ),
    (
        "e18",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn main() -> i64 {\n    let E = S { A: 7, B: 3 };\n    let mut i = 0;\n    while i < E.B { i = i + 1; }\n    return i;\n}\n",
        )],
        3,
    ),
    (
        "n10",
        &[(
            "main.mind",
            "struct S { K: i64 }\ntrait G { fn check(self) -> i64 }\nimpl G for S { fn check(self) -> i64 { return self.K; } }\ninvariant inv {\n    description: \"d\"\n    check(): bool { true }\n}\nfn main() -> i64 {\n    let inv = S { K: 7 };\n    return inv.check();\n}\n",
        )],
        7,
    ),
    (
        "s03",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn main() -> i64 {\n    let mut E = S { A: 7, B: 3 };\n    E.B = 9;\n    let x = E;\n    return x.B;\n}\n",
        )],
        9,
    ),
    (
        "s04",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn main() -> i64 {\n    let mut E = S { A: 7, B: 3 };\n    E.B += 9;\n    return E.B;\n}\n",
        )],
        12,
    ),
    (
        "s05",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nfn main() -> i64 {\n    let mut E = S { A: 7, B: 3 };\n    let c = 1;\n    match c { 1 => E.B = 9, _ => E.B = 8, }\n    let x = E;\n    return x.B;\n}\n",
        )],
        9,
    ),
    (
        "s21",
        &[(
            "main.mind",
            "struct S { A: i64, B: i64 }\nenum E { A, B, }\nmodule m {\n    enum F { A, B, }\n    pub fn g() -> i64 {\n        let F = S { A: 7, B: 3 };\n        return F.B;\n    }\n}\nfn main() -> i64 {\n    return g();\n}\n",
        )],
        3,
    ),
    (
        "c01",
        &[(
            "main.mind",
            "struct P { red: i64, green: i64 }\nenum color { red, green }\nfn f(color: P) -> i64 { return color.green + 98; }\nfn main() -> i64 {\n    let color = P { red: 7, green: 9 };\n    if color.green != 9 { return 1; }\n    return f(color);\n}\n",
        )],
        107,
    ),
    (
        "c02",
        &[(
            "main.mind",
            "struct P { red: i64, green: i64 }\nenum color { red, green }\nfn main() -> i64 {\n    let all: array<P> = [P { red: 1, green: 9 }, P { red: 2, green: 8 }];\n    let mut s = 0;\n    for color in all { s = s * 10 + color.green; }\n    return s;\n}\n",
        )],
        98,
    ),
    (
        "c04",
        &[(
            "main.mind",
            "struct P { red: i64, green: i64 }\nenum color { red, green }\nfn f(color: P) -> i64 { return color.green; }\nfn main() -> i64 {\n    let v = color.green;\n    let n = match v { color.red => 10, color.green => 20, };\n    return n + f(P { red: 1, green: 9 });\n}\n",
        )],
        29,
    ),
];

/// The arm binds a payload with the name of the enum `color`. `mindc test` reads the field of the
/// payload; known limit: the build does not lower a field read of a payload binding and refuses it
/// by name (E6009), also written `O::V(c) => c.green`.
pub const PAYLOAD_NAMED_AS_ENUM: &str = "struct P { red: i64, green: i64 }\nenum color { red, green }\nenum O { V(P), N }\nfn main() -> i64 {\n    let o = O.V(P { red: 1, green: 9 });\n    return match o { O.V(color) => color.green, O.N => 0, };\n}\n";
