// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the lane profile takes for granted when it admits a growing list `array<i64>`: the
//! compiler that will run lowers it, no function of the program has the name of a runtime
//! function that the MLIR route calls for a list, and the entry gives no list to the process.

use crate::ast::{Module, Node, TypeAnn};
use crate::ir::native_lane_profile::{LIST_HELPERS, LaneProfileRejection, is_list};

/// Refuse a program with a list type that breaks one of the three rules, at its function.
pub(in crate::build::native_bridge) fn refuse_lists(
    ast: &Module,
    lowered: bool,
) -> Result<(), LaneProfileRejection> {
    let mut lists = Vec::new();
    for item in &ast.items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| {
            let is = |ann: &Option<TypeAnn>| ann.as_ref().is_some_and(is_list);
            let found = match node {
                Node::Let { ann, .. } => is(ann),
                Node::FnDef(f, _) => is(&f.ret_type) || f.params.iter().any(|p| is_list(&p.ty)),
                _ => false,
            };
            if found {
                lists.push(node.span().start());
            }
        });
    }
    let Some(&first) = lists.first() else {
        return Ok(());
    };
    let refusal = |construct, at, function: Option<&String>| LaneProfileRejection {
        construct,
        at: Some(at),
        function: function.cloned(),
        seed_module: None,
    };
    for item in &ast.items {
        let Node::FnDef(f, span) = item else { continue };
        if !lowered && (span.start()..span.end()).contains(&first) {
            return Err(refusal("lane.type.generic", first, Some(&f.name)));
        }
        if LIST_HELPERS.iter().any(|(name, _)| *name == f.name) {
            return Err(refusal("lane.call.ambiguous", span.start(), Some(&f.name)));
        }
        if f.name == "main" && f.ret_type.as_ref().is_some_and(is_list) {
            return Err(refusal("lane.type.generic", span.start(), Some(&f.name)));
        }
    }
    if lowered {
        return Ok(());
    }
    Err(refusal("lane.type.generic", first, None))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verdict(source: &str, lowered: bool) -> Result<(), (&'static str, Option<String>)> {
        let ast = crate::parser::parse(source).expect(source);
        refuse_lists(&ast, lowered).map_err(|r| (r.construct, r.function))
    }

    #[test]
    fn a_list_needs_a_compiler_that_lowers_it() {
        let source = "fn f(v: array<i64>) -> i64 { return 0; }\nfn main() -> i64 { return 0; }";
        assert_eq!(verdict(source, true), Ok(()));
        let named = Err(("lane.type.generic", Some("f".to_string())));
        assert_eq!(verdict(source, false), named);
        let local = "fn main() -> i64 { let v: array<i64> = []; return 0; }";
        let named = Err(("lane.type.generic", Some("main".to_string())));
        assert_eq!(verdict(local, false), named);
        assert_eq!(verdict("fn main() -> i64 { return 0; }", false), Ok(()));
    }

    #[test]
    fn a_name_of_the_runtime_and_an_entry_with_a_list_are_refused() {
        let own = "fn vec_push(a: i64, b: i64) -> i64 { return a; }\n";
        let main = "fn main() -> i64 { let v: array<i64> = []; return 0; }";
        let named = Err(("lane.call.ambiguous", Some("vec_push".to_string())));
        assert_eq!(verdict(&format!("{own}{main}"), true), named);
        let plain = "fn main() -> i64 { return vec_push(1, 2); }";
        assert_eq!(verdict(&format!("{own}{plain}"), true), Ok(()));
        let entry = "fn main() -> array<i64> { return []; }";
        let named = Err(("lane.type.generic", Some("main".to_string())));
        assert_eq!(verdict(entry, true), named);
    }
}
