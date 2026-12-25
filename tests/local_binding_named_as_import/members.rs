// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Methods, stores, aliases and results: which local has the member of the path.

use super::Files;

/// Name, sources, place of the binding.
pub const REFUSED_MEMBERS: &[(&str, Files, &str)] = &[
    (
        "m03",
        &[
            (
                "main.mind",
                "import defs;\nfn main() -> i64 {\n    let defs = \"abcd\";\n    return defs.len();\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:3:9",
    ),
    (
        "m06",
        &[
            (
                "main.mind",
                "import defs;\nfn main() -> i64 {\n    let defs = [5, 6, 7, 8];\n    return defs.len() - 1;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:3:9",
    ),
    (
        "m08",
        &[(
            "main.mind",
            "import std.io;\nfn a() -> i64 { return 3; }\nfn main() -> i64 {\n    let io = 1;\n    return io.a();\n}\n",
        )],
        "main.mind:4:9",
    ),
    (
        "m10",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { K: i64 }\nstruct O { i: S }\nfn main() -> i64 {\n    let o = O { i: S { K: 7 } };\n    let defs = o.i;\n    return defs.K;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:6:9",
    ),
    (
        "m11",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { K: i64 }\nfn main() -> i64 {\n    let v = [S { K: 7 }];\n    for defs in v { return defs.K; }\n    return 0;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:5:9",
    ),
    (
        "m12",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { K: i64 }\nfn mk() -> S { return S { K: 7 }; }\nfn main() -> i64 {\n    let defs = mk();\n    return defs.K;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:5:9",
    ),
    (
        "s01",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, add: i64 }\nfn main() -> i64 {\n    let mut defs = S2 { K: 7, add: 1 };\n    defs.K = 9;\n    let x = defs;\n    return x.K;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:4:13",
    ),
    (
        "s02",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, add: i64 }\nfn main() -> i64 {\n    let mut defs = S2 { K: 7, add: 1 };\n    defs.K += 9;\n    let x = defs;\n    return x.K;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:4:13",
    ),
    (
        "s07",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, add: i64 }\nfn main() -> i64 {\n    let defs = S2 { K: 7, add: 1 };\n    return defs.K();\n}\n",
            ),
            (
                "defs.mind",
                "pub fn K() -> i64 { return 3; }\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:4:9",
    ),
    (
        "s10",
        &[
            (
                "main.mind",
                "import defs as q;\nstruct S { K: i64 }\nfn main() -> i64 {\n    let defs = S { K: 7 };\n    let t = q.K;\n    return defs.K + t - 3;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:4:9",
    ),
    (
        "s11",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { K: i64 }\nfn f(defs: &S) -> i64 { return defs.K; }\nfn main() -> i64 {\n    let s = S { K: 5 };\n    return f(&s);\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:3:6",
    ),
    (
        "s12",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { K: i64 }\ntype Al = S;\nfn f(defs: Al) -> i64 { return defs.K; }\nfn main() -> i64 {\n    return f(S { K: 5 });\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:4:6",
    ),
    (
        "s17",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { K: i64 }\nfn main() -> i64 {\n    let defs = 1;\n    let defs = S { K: 7 };\n    return defs.K;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:5:9",
    ),
    (
        "s22",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { K: i64 }\nenum O { V { defs: S }, No, }\nfn main() -> i64 {\n    let o = O::V { defs: S { K: 7 } };\n    match o { O::V { defs: defs } => defs.K, O::No => 0, }\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:6:28",
    ),
    (
        "s24",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, add: i64 }\nfn main() -> i64 {\n    let mut defs = S2 { K: 7, add: 1 };\n    defs\n        .K = (9);\n    let x = defs;\n    return x.K;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:4:13",
    ),
    (
        "s25",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, add: i64 }\nfn main() -> i64 {\n    let mut defs = S2 { K: 7, add: 1 };\n    let c = 1;\n    match c { 1 => defs.K = 9, _ => defs.K = 8, }\n    let x = defs;\n    return x.K;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        "main.mind:4:13",
    ),
];

/// Name, sources, exit status.
pub const KEPT_MEMBERS: &[(&str, Files, i32)] = &[
    (
        "m01",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { n: i64 }\nstruct Z { K: i64 }\nfn main() -> i64 {\n    let defs = S { n: 1 };\n    let z = Z { K: 1 };\n    return defs.K + z.K - 1;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        3,
    ),
    (
        "m02",
        &[
            (
                "main.mind",
                "import defs;\nimport helper;\nstruct Z { K: i64 }\nfn main() -> i64 {\n    let defs = helper.cnt();\n    return defs.K;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
            ("helper.mind", "pub fn cnt() -> i64 { return 1; }\n"),
        ],
        3,
    ),
    (
        "m07",
        &[
            (
                "main.mind",
                "import defs;\nstruct Z { K: i64 }\nfn one() -> i64 { return 1; }\nfn main() -> i64 {\n    let defs = one();\n    return defs.K;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        3,
    ),
    (
        "s06",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, add: i64 }\nfn main() -> i64 {\n    let defs = S2 { K: 7, add: 1 };\n    return defs.add(1, 2);\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        3,
    ),
    (
        "s13",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { K: i64 }\ntype N = i64;\nfn f(defs: N) -> i64 { return defs.K; }\nfn main() -> i64 {\n    return f(5);\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        3,
    ),
    (
        "s14",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { K: i64 }\nenum C { R, G, }\nfn f(defs: C) -> i64 { return match defs { C::R => defs.K, C::G => defs.K + 1, }; }\nfn main() -> i64 {\n    return f(C::G);\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        4,
    ),
    (
        "s15",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { K: i64 }\nfn main() -> i64 {\n    let b = true;\n    let defs = 2 > 1;\n    if defs { return defs.K; }\n    return 0;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        3,
    ),
    (
        "s16",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { K: i64 }\nfn main() -> i64 {\n    let mut t = 0;\n    let mut defs = 0;\n    while defs < 2 {\n        defs = defs + 1;\n        t = t + defs.K;\n    }\n    return t;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        6,
    ),
    (
        "s18",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { K: i64 }\nfn main() -> i64 {\n    let defs = S { K: 7 };\n    let defs = 1;\n    return defs.K;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        3,
    ),
    (
        "s19",
        &[
            (
                "main.mind",
                "import defs;\nstruct S { K: i64 }\nfn main() -> i64 {\n    let s = S { K: 1 };\n    let defs = s.K;\n    return defs.K;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn len() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\n",
            ),
        ],
        3,
    ),
    (
        "s20",
        &[(
            "main.mind",
            "import std.json;\nfn main() -> i64 {\n    let json = json.array_new();\n    let json = json.push(json, json.int(5));\n    return 5;\n}\n",
        )],
        5,
    ),
];
