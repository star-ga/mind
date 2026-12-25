// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Programs whose binding hides an import that a path in its scope reads.

use super::{DEFS, Files};

/// Name, sources, place of the binding.
pub const REFUSED: &[(&str, Files, &str)] = &[
    (
        "w01",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let defs = S2 { K: 7 };\n    return defs.K;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:4:9",
    ),
    (
        "w02",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn f(defs: S2) -> i64 { return defs.K; }\nfn main() -> i64 {\n    return f(S2 { K: 7 });\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:3:6",
    ),
    (
        "w03",
        &[
            (
                "main.mind",
                "import defs as q;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let defs = S2 { K: 7 };\n    return defs.K;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:4:9",
    ),
    (
        "w04",
        &[
            (
                "main.mind",
                "import defs as q;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let q = S2 { K: 7 };\n    return q.K;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:4:9",
    ),
    (
        "w05",
        &[
            (
                "main.mind",
                "import defs;\nstruct W { n: i64, }\ntrait G {\n    fn get(self) -> i64\n    fn add(self, a: i64, b: i64) -> i64\n}\nimpl G for W {\n    fn get(self) -> i64 { return 7; }\n    fn add(self, a: i64, b: i64) -> i64 { return 70; }\n}\nfn main() -> i64 {\n    let defs = W { n: 1 };\n    return defs.get();\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:12:9",
    ),
    (
        "w06",
        &[
            (
                "main.mind",
                "import defs;\nstruct W { n: i64, }\ntrait G {\n    fn get(self) -> i64\n    fn add(self, a: i64, b: i64) -> i64\n}\nimpl G for W {\n    fn get(self) -> i64 { return 7; }\n    fn add(self, a: i64, b: i64) -> i64 { return 70; }\n}\nfn main() -> i64 {\n    let mut defs = W { n: 1 };\n    return defs.add(1, 2);\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:12:13",
    ),
    (
        "w07",
        &[(
            "main.mind",
            "import std.io;\nstruct A { a: i64, }\nfn main() -> i64 {\n    let io = A { a: 5 };\n    let a = 9;\n    return io.a;\n}\n",
        )],
        "main.mind:4:9",
    ),
    (
        "w09",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let defs = S2 { K: 7 };\n    let g = |defs; x: i64| -> i64 { defs.K + x };\n    return g(0);\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:4:9",
    ),
    (
        "w10",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let c = 0;\n    let g = |c; defs: S2| -> i64 { defs.K + c };\n    return g(S2 { K: 7 });\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:5:17",
    ),
    (
        "w11",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let c = 1;\n    if c == 1 {\n        let defs = S2 { K: 7 };\n        return defs.K;\n    }\n    return 0;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:6:13",
    ),
    (
        "w13",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nenum O { Some2(S2), No, }\nfn main() -> i64 {\n    let o = O::Some2(S2 { K: 7 });\n    match o {\n        O::Some2(defs) => defs.K,\n        O::No => 0,\n    }\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:7:18",
    ),
    (
        "w14",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let (defs, b) = (S2 { K: 7 }, 1);\n    return defs.K + b;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:4:10",
    ),
    (
        "w15",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nstruct W { n: i64, }\ntrait H {\n    fn at(self, defs: S2) -> i64\n}\nimpl H for W {\n    fn at(self, defs: S2) -> i64 { return defs.K; }\n}\nfn main() -> i64 {\n    let w = W { n: 1 };\n    return w.at(S2 { K: 7 });\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:8:17",
    ),
    (
        "w16",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nconst C: S2 = S2 { K: 7 };\nfn main() -> i64 {\n    let defs = C;\n    return defs.K;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:5:9",
    ),
    (
        "w17",
        &[
            (
                "main.mind",
                "import helper;\nimport defs;\nfn main() -> i64 {\n    return helper.h();\n}\n",
            ),
            ("defs.mind", DEFS),
            (
                "helper.mind",
                "import defs;\nstruct S2 { K: i64, }\npub fn h() -> i64 {\n    let defs = S2 { K: 7 };\n    return defs.K;\n}\n",
            ),
        ],
        "helper.mind:4:9",
    ),
    (
        "w18",
        &[
            (
                "main.mind",
                "import defs; // the module\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    // let defs = S2 { K: 1 };\n    let defs: S2 =\n        // seven\n        S2 {\n            K: 7,\n        };\n    let v = defs\n        .K;\n    return v;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:5:9",
    ),
    (
        "w20",
        &[
            (
                "main.mind",
                "import defs;\nstruct V { get: i64, }\nfn main() -> i64 {\n    let defs = V { get: 7 };\n    return defs.get;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:4:9",
    ),
    (
        "w21",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let defs = S2 { K: 7 };\n    let mut i = 0;\n    while i < defs.K {\n        i = i + 1;\n    }\n    return i;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:4:9",
    ),
    (
        "w22",
        &[(
            "main.mind",
            "import std.io;\nstruct A { a: i64, }\nfn f(io: A) -> i64 { return io.a; }\nfn main() -> i64 {\n    return f(A { a: 5 });\n}\n",
        )],
        "main.mind:3:6",
    ),
    (
        "w24",
        &[
            (
                "main.mind",
                "import defs;\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let mut defs = S2 { K: 7 };\n    defs.K = 9;\n    return defs.K;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:4:13",
    ),
    (
        "w28",
        &[(
            "main.mind",
            "module a {\n    import std.io;\n}\nstruct A { a: i64, }\nfn main() -> i64 {\n    let io = A { a: 5 };\n    let a = 9;\n    return io.a;\n}\n",
        )],
        "main.mind:6:9",
    ),
    (
        "w29",
        &[(
            "main.mind",
            "import std.io;\nfn main() -> i64 {\n    let io = 1;\n    let a = 9;\n    return io.a;\n}\n",
        )],
        "main.mind:3:9",
    ),
    (
        "w31",
        &[
            (
                "main.mind",
                "module a {\n    import defs;\n}\nstruct S2 { K: i64, }\nfn main() -> i64 {\n    let defs = S2 { K: 7 };\n    return defs.K;\n}\n",
            ),
            ("defs.mind", DEFS),
        ],
        "main.mind:6:9",
    ),
    (
        "w32",
        &[
            (
                "main.mind",
                "import helper;\nimport defs;\nfn main() -> i64 {\n    let defs = helper.mk();\n    return defs.K;\n}\n",
            ),
            ("defs.mind", DEFS),
            (
                "helper.mind",
                "pub struct H { K: i64, }\npub fn mk() -> H {\n    return H { K: 7 };\n}\n",
            ),
        ],
        "main.mind:4:9",
    ),
];
