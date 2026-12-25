// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The methods that an `impl` gives to a type of std stand in a file with an `export` list. The
//! list names what the file declares, so it does not hold them back: `s.len()` of the importing
//! file means them, as beside a file without a list.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test impl_beside_export_list_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::assert_build;

const TEXT: &str = "import util;\n\
                    fn score() -> i64 { let s: string = \"abc\"; return s.len() + five(); }\n";
const LIST: &str = "import util;\nfn score() -> i64 {\n    \
                    let v: array<i64> = [1, 2, 3];\n    return v.len() + five();\n}\n";

fn util(list: &str, of: &str) -> String {
    format!(
        "{list}trait P {{ fn len(self) -> i64 }}\n\
         impl P for {of} {{ fn len(self) -> i64 {{ return 77; }} }}\n\
         pub fn five() -> i64 {{ return 5; }}\n"
    )
}

// Mutant: without `!declared` in `extract_exports` the rows with a list give 8.
#[test]
fn an_export_list_does_not_hold_back_an_impl_for_std() {
    for (stem, main, list, of) in [
        ("text", TEXT, "export { five }\n", "string"),
        ("list", LIST, "export { five }\n", "Vec"),
        ("no_list", TEXT, "", "string"),
    ] {
        let util = util(list, of);
        assert_build(&format!("impl_beside_{stem}"), main, &[("util", &util)], 82);
    }
}

/// The control: an `impl` for a type that the file declares and does not export is for that type.
#[test]
fn a_type_that_the_list_leaves_out_keeps_its_impl() {
    let util = format!("struct Vec {{ n: i64 }}\n{}", util("", "Vec"));
    let util = format!("export {{ five }}\n{util}");
    assert_build("impl_of_own_type_kept", LIST, &[("util", &util)], 8);
}
