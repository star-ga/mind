// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A local beside a module that has no member of the name that is read.

use super::{M0, M2, Row, UNPRINTED};

// The build does not know the type of such a field for `print`: it refuses, as a known limit.
pub(super) const LOCAL: [Row; 6] = [
    (
        "nothing",
        Some(UNPRINTED),
        "cfg",
        M2,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet mut cfg = Z { size: 6 };\ncfg.size = 9;\nreturn cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "renamed",
        Some("9"),
        "cfg",
        M2,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet mut c = Z { size: 6 };\nc.size = 9;\nreturn c.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "nothing_rd",
        Some(UNPRINTED),
        "cfg",
        M2,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet cfg = Z { size: 6 };\nreturn cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "renamed_rd",
        Some("6"),
        "cfg",
        M2,
        "import cfg;\nstruct Z { size: i64 }\nfn score() -> i64 {\nlet c = Z { size: 6 };\nreturn c.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "other_rec",
        Some("10"),
        "cfg",
        M0,
        "import cfg;\nstruct Y { other: i64 }\nfn score() -> i64 {\nlet cfg = Y { other: 3 };\nreturn cfg.other + cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
    (
        "other_beside",
        Some("10"),
        "cfg",
        M0,
        "import cfg;\nstruct Z { size: i64 }\nstruct Y { other: i64 }\nfn score() -> i64 {\nlet cfg = Y { other: 3 };\nreturn cfg.other + cfg.size;\n}\nfn main() -> i64 {\n print(score());\n return 0;\n}\n",
    ),
];
