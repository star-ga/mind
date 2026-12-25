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

/// The check only warns of a near name of an attribute; the profile does not admit one.
pub(super) fn a_near_attribute_name_is_refused(tail: &str) {
    let parse = |name: &str| crate::parser::parse(&format!("#[{name}]\n{tail}")).expect(tail);
    assert_eq!(
        profile_lane_admits_source(&parse("raw_memory"), true),
        Ok(())
    );
    let err = profile_lane_admits_source(&parse("raw_memorx"), true).unwrap_err();
    assert_eq!(err.construct, "lane.source.function_contract");
}

/// The check only warns of a store in a `const`; the profile must not admit one. The input is
/// put together after the parse, so the lane profile is the one that judges it.
#[test]
fn a_store_in_a_const_is_refused() {
    let tail = "fn main() -> i64 { return C; }";
    for name in ["__mind_store_i64", "__mind_store_i8", "__mind_store_i32"] {
        let text = format!("const C: i64 = {name}(0, 1); {tail}");
        assert!(crate::parser::parse(&text).is_ok(), "{text}");
        let plain = format!("const C: i64 = 0; {tail}");
        let mut module = crate::parser::parse(&plain).expect(&plain);
        assert_eq!(profile_lane_admits_source(&module, true), Ok(()), "{name}");
        let holder = format!("fn main() -> i64 {{ return {name}(0, 1); }}");
        let mut holder = crate::parser::parse(&holder).expect(&holder);
        let ast::Node::FnDef(fd, _) = &mut holder.items[0] else {
            panic!("the first item is a function");
        };
        let ast::Node::Return {
            value: Some(store), ..
        } = fd.body.remove(0)
        else {
            panic!("the body returns the store");
        };
        let ast::Node::Const { value, .. } = &mut module.items[0] else {
            panic!("the first item is the const");
        };
        *value = store;
        assert!(profile_lane_admits_source(&module, true).is_err(), "{text}");
    }
}
