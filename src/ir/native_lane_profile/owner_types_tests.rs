// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The owner-bearing type table of a marked compiler, in isolation.

use super::*;

fn items(src: &str) -> Vec<Node> {
    crate::parser::parse(src).expect("parse").items
}

const SRC: &str = "type Base = i64;\ntype Word = Base;\ntype Flag = bool;\ntype Real = f64;\n\
    type Narrow = i16;\ntype Loop = Loop2;\ntype Loop2 = Loop;\n\
    enum Color {\n    Red,\n    Green,\n}\ntype Paint = Color;\n";

#[test]
fn an_alias_has_exactly_the_type_of_its_admitted_target() {
    let _g = install_type_names(&items(SRC), true);
    assert_eq!(named("Word"), Some(Ok(Ty::I64)));
    assert_eq!(named("Flag"), Some(Ok(Ty::Bool)));
    assert_eq!(named("Color"), Some(Ok(Ty::I64)));
    let key = |n: &str| named(n).map(|r| r.map_err(|e| e.construct));
    assert_eq!(key("Real"), Some(Err("lane.type.named")));
    assert_eq!(key("Narrow"), Some(Err("lane.type.int_width")));
    assert_eq!(key("Loop"), Some(Err("lane.type.named")));
    assert_eq!(key("Paint"), Some(Err("lane.type.named")));
    assert_eq!(named("Missing"), None);
}

#[test]
fn an_unmarked_compiler_installs_nothing_and_the_guard_restores() {
    {
        let _g = install_type_names(&items(SRC), false);
        assert_eq!(named("Word"), None);
        assert_eq!(variant_value("Color::Red"), None);
    }
    {
        let _g = install_type_names(&items(SRC), true);
        assert_eq!(variant_value("Color::Green"), Some(Ty::I64));
        assert_eq!(variant_value("Color::Blue"), None);
    }
    assert_eq!(named("Word"), None);
}

#[test]
fn only_a_plain_enum_declaration_is_admitted() {
    let src =
        "enum P {\n    A(i64),\n    B,\n}\nenum D {\n    A = 5,\n    B,\n}\nenum Q {\n    A,\n}\n";
    let decls = items(src);
    let _g = install_type_names(&decls, true);
    let keys: Vec<_> = decls
        .iter()
        .map(|d| declaration(d).map(|r| r.map_err(|e| e.construct)))
        .collect();
    assert_eq!(
        keys,
        [
            Some(Err("lane.source.enum")),
            Some(Err("lane.source.enum")),
            Some(Ok(()))
        ]
    );
}
