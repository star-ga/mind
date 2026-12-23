//! Native-lane profile tests: `print` beside a function of that name; a String literal and a field read are the i64 word. Moved verbatim out of `tests_more.rs`: a pure move, no change of behavior.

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

/// A `print` statement writes text. With a user function `print` the compiler would call that one, and
/// with no message. The statement is refused; a call for the value still calls the function.
#[test]
pub(super) fn a_print_statement_beside_a_user_print_is_refused() {
    let user = "fn print(x: i64) -> i64 { return x * 10; }";
    let print = LaneSeed::new(&[], &[]).with_print(true);
    let check = |main: &str| {
        let (ast, ir) = lower(&format!("{user} fn main() -> i64 {{ {main} }}"));
        profile_lane_admits_seeded(&ast, &ir, &print, true).map(|_| ())
    };
    assert_eq!(check("return print(5);"), Ok(()));
    for statement in ["print(5); 0", "print(print(5)); 0", "print(\"a\"); 0"] {
        let err = check(statement).unwrap_err();
        assert_eq!(err.construct, "lane.source.print_collision", "{statement}");
    }
}
