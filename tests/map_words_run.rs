// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A word that a name, a read or a call gives stands as a key or a value of a map, as in 0.10.8:
//! std gives a text, a list and a record as an `i64` (`map_key_at`, `vec_get`). Each row builds with
//! one warning and has the value of 0.10.8. A literal, a length of std and a calculation of them are
//! surely no such word (`map_methods_run`). `mindc test` reads no map literal, so no row runs there.
//!
//! Mutants, each one turns the test red: `is_a_number` that takes a name for a literal;
//! `holds_a_word` without `u64`; `word_of_float` without the cast; `float_entry` that says nothing.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{gives, once};

const TABLE: &str = include_str!("fixtures/map_words.tsv");

#[test]
fn a_word_of_a_map_builds_with_one_warning() {
    let rows = TABLE.lines().filter(|line| !line.starts_with('#')).skip(1);
    let rows: Vec<Vec<&str>> = rows.map(|line| line.split('\t').collect()).collect();
    assert_eq!(rows.len(), 17, "the rows of the table");
    for few in rows.chunks(6) {
        std::thread::scope(|scope| {
            for row in few {
                scope.spawn(move || {
                    let [name, want, program] = row[..] else {
                        panic!("a row has three parts: {row:?}");
                    };
                    let main = program.replace("\\n", "\n");
                    let main =
                        format!("{main}\nfn main() -> i64 {{ print(value()); return 0; }}\n");
                    let name = format!("map_words_{name}");
                    gives(&name, &main, &[], want);
                    once(&name, &main, &[], "value_change", "release 0.11 refuses it");
                });
            }
        });
    }
}
