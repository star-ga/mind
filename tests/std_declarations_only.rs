// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A small program pays for the declarations of std, not for its text: `mindc check` of one file
//! runs after each edit.
#![cfg(feature = "cross-module-imports")]

use libmind::ast::Node;
use libmind::project::stdlib::parsed_stdlib_modules_for;

// Mutant: the loader takes the whole parse of a module.
#[test]
fn a_program_loads_no_body_of_std_that_has_a_result() {
    let main = "fn main() -> i64 {\n    return 0;\n}\n";
    for (imports, least) in [("", 700), ("import std.tls13_handshake;\n", 800)] {
        let program = libmind::parser::parse(&format!("{imports}{main}")).expect("it parses");
        let (mut functions, mut kept) = (0, Vec::new());
        for (path, module) in parsed_stdlib_modules_for([&program]) {
            for item in module.items {
                if let Node::FnDef(def, _) = item {
                    functions += 1;
                    if !def.body.is_empty() {
                        kept.push((path.clone(), def.name.clone(), def.ret_type.is_some()));
                    }
                }
            }
        }
        assert!(functions > least, "{functions} functions of std loaded");
        // A function without a written result keeps its body: it says whether it gives a value.
        assert!(!kept.is_empty(), "the control: std.process has some");
        assert!(kept.iter().all(|(.., result)| !result), "{kept:?}");
    }
}
