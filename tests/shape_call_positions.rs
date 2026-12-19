// SPDX-License-Identifier: Apache-2.0

//! RFC 0012, Phase A. Exercise the parser and checker together. These tests
//! isolate symbolic constraints from the separate scalar/operator checks.
use libmind::diagnostics::Diagnostic;
use libmind::parser;
use libmind::type_checker::{TypeEnv, check_module_types_in_file};

const PAIR: &str = "fn pair(a: Tensor<f32, [B,K]>, b: Tensor<f32, [B,M]>) -> i32 { return 0 }";
const TENSORS: &str = "
    let x: Tensor<f32, [4,8]> = 0
    let y: Tensor<f32, [8,16]> = 0
    let z: Tensor<f32, [4,16]> = 0
";

fn conflicts(src: &str) -> Vec<Diagnostic> {
    let module = parser::parse(src).unwrap_or_else(|e| panic!("{src}\n{e:?}"));
    check_module_types_in_file(&module, src, Some("calls.mind"), &TypeEnv::default())
        .into_iter()
        .filter(|d| d.code == "shape::symbolic_conflict")
        .collect()
}

fn expect(src: &str, count: usize) {
    let errors = conflicts(src);
    assert_eq!(errors.len(), count, "{src}\n{errors:#?}");
}

// Keep each source program individually runnable with cargo test <name>.
macro_rules! programs {
    ($($name:ident: $expected:literal, $body:literal;)*) => {
        $(
            #[test]
            fn $name() {
                expect(&format!("{PAIR}\n{TENSORS}\n{}", $body), $expected);
            }
        )*
    }
}

programs! {
    direct: 1, "pair(x,y)";
    direct_match: 0, "pair(x,z)";
    parentheses: 1, "(pair(x,y))";
    parentheses_match: 0, "(pair(x,z))";
    nested_parens: 1, "(((pair(x,y))))";
    paren_arguments: 1, "pair((x),(y))";
    lhs: 1, "pair(x,y) + 1";
    rhs: 1, "1 + pair(x,y)";
    both: 2, "pair(x,y) + pair(y,x)";
    siblings: 1, "pair(x,z) + pair(y,z)";
    independent_calls: 0, "pair(x,z) + pair(y,y)";
    negation: 1, "-pair(x,y)";
    comparison: 1, "pair(x,y) == 0";
    comparison_match: 0, "pair(x,z) == 0";
    let_rhs: 1, "let k = pair(x,y)";
    let_nested: 1, "let k = 1 + (pair(x,y))";
    let_alias: 1, "let k = y pair(x,k)";
    let_matches: 0, "let k = z pair(x,k)";
    nested_argument: 1, "pair(x,pair(x,y))";
    nested_twice: 2, "pair(pair(x,y),pair(y,x))";
    condition: 1, "if pair(x,y) == 0 { 0 }";
    then_branch: 1, "if true { pair(x,y) }";
    else_branch: 1, "if true { 0 } else { pair(x,y) }";
    branch_alias: 1, "if true { let b = y pair(x,b) }";
    branch_shadow: 0, "if true { let y = x pair(x,y) }";
    sibling_isolation: 1, "if true { let y = x pair(x,y) } else { pair(x,y) }";
    after_branch: 1, "if true { let y = x } pair(x,y)";
    array: 1, "[pair(x,z),pair(x,y)]";
    tuple: 1, "(pair(x,y),pair(x,z))";
    for_body: 1, "for i in 0..2 { pair(x,y) }";
    for_shadow: 0, "for y in 0..2 { pair(x,y) }";
    for_bound: 1, "for i in 0..pair(x,y) { 0 }";
    for_alias: 1, "for i in 0..2 { let b = y pair(x,b) }";
    for_outer: 1, "for y in 0..2 { 0 } pair(x,y)";
    return_value: 1, "fn g() -> i32 { return pair(x,y) }";
    return_expr: 1, "fn g() -> i32 { return 1 + pair(x,y) }";
    param_shadow: 0, "fn g(y: Tensor<f32,[4,5]>) -> i32 { return pair(x,y) }";
    param_conflict: 1, "fn g(z: Tensor<f32,[3,5]>) -> i32 { return pair(x,z) }";
    param_symbolic: 0, "fn g(y: Tensor<f32,[N,5]>) -> i32 { return pair(x,y) }";
    scalar_shadow: 0, "fn g(y: i32) -> i32 { return pair(x,y) }";
    local_shadow: 0, "fn g() -> i32 { let y = x return pair(x,y) }";
    local_conflict: 1, "fn g() -> i32 { let z = y return pair(x,z) }";
    local_chain: 1, "fn g() -> i32 { let b = y let c = b return pair(x,c) }";
    new_binding: 1, "fn g() -> i32 { let b: Tensor<f32,[5,8]> = 0 return pair(x,b) }";
    local_before_shadow: 1, "fn g() -> i32 { let y = pair(x,y) return y }";
    body_scope: 1, "fn g() -> i32 { let y = x return pair(x,y) } pair(x,y)";
    both_params: 1, "fn g(v: Tensor<f32,[2,4]>, w: Tensor<f32,[3,4]>) -> i32 { return pair(v,w) }";
    both_params_equal: 0, "fn g(v: Tensor<f32,[2,4]>, w: Tensor<f32,[2,5]>) -> i32 { return pair(v,w) }";
    single_argument: 0, "pair(x)";
    no_arguments: 0, "pair()";
    unknown_argument: 0, "pair(x,unknown_tensor)";
    scalar_argument: 0, "pair(x,17)";
    same_argument: 0, "pair(y,y)";
    unrelated: 0, "other(x,y)";
    not_broadcast: 1, "let t: Tensor<f32,[1,8]> = 0 pair(t,x)";
    forward_function: 1, "use_pair(x,y) fn use_pair(a: Tensor<f32,[B,K]>, b: Tensor<f32,[B,M]>) -> i32 { return 0 }";
}

#[cfg(feature = "std-surface")]
mod standard {
    use super::*;
    programs! {
        while_condition: 1, "while pair(x,y) == 0 { break }";
        while_body: 1, "while false { pair(x,y) }";
        while_shadow: 0, "while false { let y = x pair(x,y) }";
    }
}

#[test]
fn one_tensor_can_constrain_two_axes() {
    let src =
        format!("fn square(a: Tensor<f32,[D,D]>) -> i32 {{ return 0 }}\n{TENSORS}\nsquare(x)");
    let ds = conflicts(&src);
    assert_eq!(ds.len(), 1);
    let d = &ds[0];
    assert!(d.message.contains("`D`"));
    assert!(d.message.contains("`a` axis 0"));
    assert!(d.message.contains("`a` axis 1"));
    assert!(d.help.as_deref().unwrap().contains("equal sizes"));
    assert!(d.span.is_some());
}

#[test]
fn scalar_slots_and_nonleading_axes() {
    let src = format!(
        "fn chain(a: Tensor<f32,[K,B]>, n: i32, b: Tensor<f32,[B,M]>) -> i32 {{ return n }}\n{TENSORS}"
    );
    expect(&format!("{src}\nchain(x,1,y)"), 0);
    let ds = conflicts(&format!("{src}\nchain(x,1,z)"));
    assert_eq!(ds.len(), 1);
    assert!(ds[0].message.contains("`a` axis 1 has size 8"));
    assert!(ds[0].message.contains("`b` axis 0 has size 4"));
}

#[test]
fn symbols_are_independent() {
    let src = format!(
        "fn same(a: Tensor<f32,[B,C]>, b: Tensor<f32,[B,C]>) -> i32 {{ return 0 }}\n{TENSORS}"
    );
    expect(&format!("{src}\nsame(x,x)"), 0);
    expect(&format!("{src}\nsame(x,z)"), 1);
    expect(&format!("{src}\nsame(x,y)"), 2);
}
