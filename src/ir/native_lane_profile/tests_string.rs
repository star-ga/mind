//! Native-lane profile test: a String literal and a field read are the i64 word. Moved verbatim out of `tests_more.rs`: a pure move, no change of behavior.

use super::*;

/// This check types `String` (by its exact name), a string literal and a
/// field read as the existing i64 word, and decides nothing more about them: the
/// compiler's own string rule does. The IR leg takes the same programs unchanged.
#[test]
pub(super) fn string_literal_and_field_read_are_the_i64_word() {
    let calls = |ir: &IRModule, func: &str| -> Vec<String> {
        ir.instrs
            .iter()
            .find_map(|i| match i {
                Instr::FnDef { name, body, .. } if name == func => Some(
                    body.iter()
                        .filter_map(|b| match b {
                            Instr::Call { name, .. } => Some(name.clone()),
                            _ => None,
                        })
                        .collect(),
                ),
                _ => None,
            })
            .expect("the function is lowered")
    };
    let source =
        "fn f(s: String) -> i64 { return s.len; }\nfn main() -> i64 { return f(\"hi\"); }\n";
    let (ast, ir) = lower(source);
    assert_eq!(profile_lane_admits(&ast, &ir, true), Ok(()), "{source}");
    // Positive controls: the literal and the read are in the IR the walk typed.
    // STRLIT-RODATA: the literal is one ConstStr and calls no allocator.
    assert!(format!("{:?}", ir.instrs).contains("ConstStr"));
    assert!(!calls(&ir, "main").iter().any(|c| c == "__mind_alloc"));
    assert!(calls(&ir, "f").iter().any(|c| c == "__mind_load_i64"));
}
