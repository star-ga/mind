// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Growing lists `array<i64>` in the source walk and in the IR walk of the lane.

use super::*;

fn verdict(source: &str) -> Result<(), &'static str> {
    let ast = crate::parser::parse(source).expect(source);
    profile_lane_admits_source(&ast, true).map_err(|r| r.construct)?;
    let ir = crate::eval::lower_to_ir(&ast).expect(source);
    profile_lane_admits(&ast, &ir, true).map_err(|r| r.construct)
}

fn body(text: &str) -> Result<(), &'static str> {
    verdict(&format!(
        "fn put(v: array<i64>) {{ v.push(1); }}\n\
         fn keep(v: array<i64>) -> array<i64> {{ return v; }}\n\
         fn main() -> i64 {{ let mut v: array<i64> = [4, 5]; {text} return v.len(); }}"
    ))
}

#[test]
fn each_form_of_a_list_is_admitted() {
    for text in [
        "",
        "v = array<i64>.new();",
        "v.push(v[0] + 1);",
        "v = v.push(7);",
        "v[1] = v.pop() * 2;",
        "v.set(0, v.get(1));",
        "let x = v[v.length() - 1];",
        "put(v); put([1, 2]);",
        "let w = keep(v); let x = keep(w)[0] + keep([3]).len();",
        "for i in 0..v.len() { v[i] = i; }",
        "for x in v { if x > 4 { break; } put(v); }",
        "for x in keep(v) { put(v); }",
        "let w = if v.len() > 1 { v } else { keep(v) }; put(w);",
        "while v.len() > 0 { v.pop(); }",
    ] {
        assert_eq!(body(text), Ok(()), "{text}");
    }
}

#[test]
fn a_list_in_the_place_of_another_value_is_refused() {
    for (text, key) in [
        ("let x: i64 = v;", "lane.type.mismatch"),
        ("let x: array<i64> = 5;", "lane.type.mismatch"),
        ("let x = v + 1;", "lane.type.mismatch"),
        ("let x = v == keep(v);", "lane.binop.non_scalar"),
        ("let x = v as i64;", "lane.source.cast"),
        ("if v { put(v); }", "lane.type.mismatch"),
        ("v = 3;", "lane.type.mismatch"),
        ("v.push(v);", "lane.type.mismatch"),
        ("v[v] = 1;", "lane.type.mismatch"),
        ("v[0] = v;", "lane.type.mismatch"),
        ("put(3);", "lane.type.mismatch"),
        ("put(v.len());", "lane.type.mismatch"),
        ("return v;", "lane.type.mismatch"),
        ("v.sort();", "lane.source.method_call"),
        ("v.push();", "lane.call.arity"),
        ("v.pop(1);", "lane.call.arity"),
        ("let x: array<f64> = [1.0];", "lane.source.array_element"),
        ("let x: array<f64> = [1];", "lane.type.array"),
        ("let x: array<String> = [];", "lane.source.array_element"),
        ("for x in v.len() { put(v); }", "lane.source.for_each"),
        ("let f = [1, 2]; put(f);", "lane.source.array_value"),
        ("let x = [1, 2][0];", "lane.source.index"),
    ] {
        let ast = format!(
            "fn put(v: array<i64>) {{ v.push(1); }}\n\
             fn keep(v: array<i64>) -> array<i64> {{ return v; }}\n\
             fn main() -> i64 {{ let mut v: array<i64> = [4, 5]; {text} return v.len(); }}"
        );
        let ast = crate::parser::parse(&ast).expect(text);
        let got = profile_lane_admits_source(&ast, true).map_err(|r| r.construct);
        assert_eq!(got, Err(key), "{text}");
    }
}

#[test]
fn a_list_of_other_elements_keeps_the_key_of_a_generic_type() {
    for ty in [
        "array<f64>",
        "array<String>",
        "array<array<i64>>",
        "Vec<i64>",
    ] {
        let source =
            format!("fn f(v: {ty}) -> i64 {{ return 0; }}\nfn main() -> i64 {{ return 0; }}");
        assert_eq!(verdict(&source), Err("lane.type.generic"), "{ty}");
    }
}

#[test]
fn a_function_with_no_result_may_end_with_any_statement() {
    for text in [
        "v.pop();",
        "v[0] = 1;",
        "__mind_store_i64(8, 1);",
        "main();",
        "if v.len() > 1 { v.pop(); f(v); }",
        "if v.len() > 1 { f(v); } else { v.push(1); }",
        "if v.len() > 1 { v.pop(); } else { v.len(); }",
        "for i in 0..2 { v[i] = i; }",
    ] {
        let source = format!(
            "fn f(v: array<i64>) {{ {text} }}\nfn main() -> i64 {{ f([1, 2]); return 0; }}"
        );
        assert_eq!(verdict(&source), Ok(()), "{text}");
        let read = source.replace("f([1, 2]); return 0;", "return f([1, 2]);");
        let ast = crate::parser::parse(&read).expect(text);
        let got = profile_lane_admits_source(&ast, true).map_err(|r| r.construct);
        assert_eq!(got, Err("lane.type.mismatch"), "{text}");
    }
}

#[test]
fn a_bare_value_at_the_end_of_a_function_with_no_result_is_refused() {
    for text in ["5", "v[0]", "if v.len() > 1 { 5 } else { v.pop() }"] {
        let source =
            format!("fn f(v: array<i64>) {{ {text} }}\nfn main() -> i64 {{ f([1]); return 0; }}");
        let ast = crate::parser::parse(&source).expect(text);
        let got = profile_lane_admits_source(&ast, true).map_err(|r| r.construct);
        assert_eq!(got, Err("lane.type.mismatch"), "{text}");
    }
}
