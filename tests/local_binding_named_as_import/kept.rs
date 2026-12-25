// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Programs that keep their value beside a binding with the name of an import.

use super::{DEFS, Files};

/// Name, sources, exit status.
pub const KEPT: &[(&str, Files, i32)] = &[
    (
        "r01",
        &[(
            "main.mind",
            "import std.io;\nfn main() -> i64 {\n    let io = 5;\n    return io;\n}\n",
        )],
        5,
    ),
    (
        "r02",
        &[(
            "main.mind",
            "import std.io;\nfn f(io: i64) -> i64 { return io + 1; }\nfn main() -> i64 {\n    return f(5);\n}\n",
        )],
        6,
    ),
    (
        "r03",
        &[(
            "main.mind",
            "import std.io;\nfn main() -> i64 {\n    let mut io = 5;\n    io = io + 1;\n    return io;\n}\n",
        )],
        6,
    ),
    (
        "r04",
        &[(
            "main.mind",
            "import std.io;\nfn main() -> i64 {\n    let mut t = 0;\n    for io in 0..4 {\n        t = t + io;\n    }\n    return t;\n}\n",
        )],
        6,
    ),
    (
        "r08",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let s = S2 { K: 7 };\n    return s.K + defs.K;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        10,
    ),
    (
        "r09",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nstruct H { defs: S2, }\nfn main() -> i64 {\n    let h = H { defs: S2 { K: 7 } };\n    return h.defs.K + defs.K;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        10,
    ),
    (
        "r10",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn f() -> i64 {\n    let defs = S2 { K: 7 };\n    let x = defs;\n    return x.K;\n}\nfn main() -> i64 {\n    return f() + defs.K;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        10,
    ),
    (
        "r11",
        &[
            (
                "main.mind",
                "import defs;\nfn main() -> i64 {\n    let c = 1;\n    let mut t = 0;\n    if c == 1 {\n        let defs = 4;\n        t = defs;\n    }\n    return t + defs.K;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        7,
    ),
    (
        "r12",
        &[
            (
                "main.mind",
                "import defs;\nfn main() -> i64 {\n    let defs = defs.K;\n    return defs;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        3,
    ),
    (
        "r13",
        &[
            (
                "main.mind",
                "import defs;\nfn main() -> i64 {\n    let x = defs.K;\n    let defs = 4;\n    return x + defs;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        7,
    ),
    (
        "r18",
        &[(
            "main.mind",
            "import std.vec;\nfn main() -> i64 {\n    let vec = vec.vec_new();\n    let vec = vec.vec_push(vec, 4);\n    return vec.vec_len(vec);\n}\n",
        )],
        1,
    ),
    (
        "r19",
        &[(
            "main.mind",
            "import std.vec;\nfn n(vec: i64) -> i64 { return vec.vec_len(vec); }\nfn main() -> i64 {\n    let v = vec.vec_push(vec.vec_new(), 4);\n    return n(v);\n}\n",
        )],
        1,
    ),
    (
        "r20",
        &[(
            "main.mind",
            "import std.map;\nfn main() -> i64 {\n    let mut map = map.map_new();\n    map = map.map_insert(map, 1, 9);\n    return map.map_get(map, 1);\n}\n",
        )],
        9,
    ),
    (
        "r21",
        &[
            (
                "main.mind",
                "import defs;\nfn main() -> i64 {\n    let defs = 5;\n    return defs + defs.K;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        8,
    ),
    (
        "r22",
        &[
            (
                "main.mind",
                "import defs;\nfn main() -> i64 {\n    let defs = 1;\n    return defs.get() + defs;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        4,
    ),
    (
        "r25",
        &[
            (
                "main.mind",
                "import helper;\nimport defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    return helper.h(S2 { K: 7 }) + defs.K;\n}\n",
            ),
            ("defs.mind", DEFS),
            (
                "helper.mind",
                "pub struct T { K: i64, }\npub fn h(defs: T) -> i64 {\n    return defs.K;\n}\n",
            ),
        ],
        10,
    ),
    (
        "r31",
        &[(
            "main.mind",
            "import std.vec;\nstruct H { items: i64, }\nfn main() -> i64 {\n    let mut h = H { items: vec.vec_new() };\n    let vec = h.items;\n    h.items = vec.vec_push(vec, 4);\n    return vec.vec_len(h.items);\n}\n",
        )],
        1,
    ),
    (
        "r32",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let defs = S2 { K: 7 };\n    return defs::K;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        3,
    ),
    (
        "r33",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let c = 1;\n    let defs = 4;\n    let g = |c; x: i64| -> i64 { defs.K + c + x };\n    return g(0) + defs;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        8,
    ),
    (
        "r36",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let defs = 5;\n    let s = S2 { K: 1 };\n    return defs + defs.K + s.K;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        9,
    ),
    (
        "r37",
        &[
            (
                "main.mind",
                "import defs;\nstruct W { n: i64, }\ntrait G {\n    fn get(self) -> i64\n    fn add(self, a: i64, b: i64) -> i64\n}\nimpl G for W {\n    fn get(self) -> i64 { return 7; }\n    fn add(self, a: i64, b: i64) -> i64 { return 70; }\n}\nfn main() -> i64 {\n    let defs = 5;\n    return defs.add(defs, 2);\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        7,
    ),
    (
        "r39",
        &[
            (
                "main.mind",
                "import defs;\nfn main() -> i64 {\n    let mut t = 0;\n    for defs in 0..2 {\n        t = t + defs.get();\n    }\n    return t;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        6,
    ),
    (
        "r40",
        &[
            (
                "main.mind",
                "import defs;\nfn main() -> i64 {\n    let defs = 1;\n    let r = defs.R { n: 4 };\n    return r.n;\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\npub struct R { n: i64, }\npub enum E { A, B, }\n",
            ),
        ],
        4,
    ),
    (
        "r41",
        &[
            (
                "main.mind",
                "import defs;\nfn main() -> i64 {\n    let defs = 1;\n    let v = defs.E::B;\n    match v {\n        defs.E::A => 1,\n        defs.E::B => 2,\n    }\n}\n",
            ),
            (
                "defs.mind",
                "pub const K: i64 = 3;\npub fn get() -> i64 { return 3; }\npub fn add(a: i64, b: i64) -> i64 { return a + b; }\npub struct R { n: i64, }\npub enum E { A, B, }\n",
            ),
        ],
        2,
    ),
    (
        "row-mods-036",
        &[(
            "main.mind",
            "import std.io;\nfn main() -> i64 {\n  let mut io = 5;\n  return io;\n}\n",
        )],
        5,
    ),
    (
        "row-mods-037",
        &[(
            "main.mind",
            "import std.io;\nfn g(io: i64) -> i64 { return io; }\nfn main() -> i64 {\n  return g(5);\n}\n",
        )],
        5,
    ),
    (
        "row-mods-038",
        &[(
            "main.mind",
            "import std.io;\nfn main() -> i64 {\n  let mut s = 5;\n  for io in 0..3 { s += 2; }\n  return s;\n}\n",
        )],
        11,
    ),
    (
        "row-mods-039",
        &[(
            "main.mind",
            "import std.io;\nfn main() -> i64 {\n  let x = 5;\n  return match x { io => 6, };\n}\n",
        )],
        6,
    ),
    (
        "row-mods-040",
        &[(
            "main.mind",
            "import std.io;\nfn main() -> i64 {\n  let (a, io) = (2, 3);\n  return a + 3;\n}\n",
        )],
        5,
    ),
    (
        "row-mods-041",
        &[(
            "main.mind",
            "import std.io;\nfn main() -> i64 {\n  let io = 5;\n  return io;\n}\n",
        )],
        5,
    ),
    (
        "row-mods-076",
        &[
            (
                "main.mind",
                "import defs;\nfn main() -> i64 {\n  let defs = 5;\n  return defs;\n}\n",
            ),
            ("defs.mind", "pub fn f() -> i64 { return 9; }\n"),
        ],
        5,
    ),
    (
        "row-mods-077",
        &[
            (
                "main.mind",
                "import defs;\nfn g(defs: i64) -> i64 { return defs; }\nfn main() -> i64 {\n  return g(5);\n}\n",
            ),
            ("defs.mind", "pub fn f() -> i64 { return 9; }\n"),
        ],
        5,
    ),
    (
        "row-forms-133",
        &[(
            "main.mind",
            "import std.vec;\nfn main() -> i64 {\n    let vec = 3;\n    return vec;\n}\n",
        )],
        3,
    ),
    (
        "row-mods-075",
        &[(
            "main.mind",
            "import std.io;\nfn main() -> i64 {\n  let std = 5;\n  return std * 3;\n}\n",
        )],
        15,
    ),
    (
        "number_of_a_variant",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nenum O { Some2(i64), No, }\nfn main() -> i64 {\n    let o = O::Some2(7);\n    match o {\n        O::Some2(defs) => defs + defs.K,\n        O::No => 0,\n    }\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        10,
    ),
    (
        "number_of_an_array",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let xs: array<i64> = [1, 2];\n    let mut t = 0;\n    for defs in xs {\n        t = t + defs + defs.K;\n    }\n    return t;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        9,
    ),
    // `import std.io` holds the word `io`, not `std`: the local `std` is read.
    (
        "w19",
        &[(
            "main.mind",
            "import std.io;\nstruct B { n: i64, }\ntrait G {\n    fn get(self) -> i64\n}\nimpl G for B {\n    fn get(self) -> i64 { return 7; }\n}\nstruct T { io: B, }\nfn get() -> i64 { return 3; }\nfn main() -> i64 {\n    let std = T { io: B { n: 1 } };\n    return std.io.get();\n}\n",
        )],
        7,
    ),
];
