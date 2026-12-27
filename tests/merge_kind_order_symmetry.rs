//! A merge's signedness must not depend on ARM ORDER.
//!
//! `unify_merge_kind` returned `then_kind` whenever both arms shared an MLIR type,
//! discarding `else_kind`. ScalarU64 and ScalarI64 both map to "i64", so for `x: u64`:
//!
//!     if c { 1 } else { x }   emitted shrsi   (SIGNED)
//!     if c { x } else { 1 }   emitted shrui   (UNSIGNED)
//!
//! Same program, same types, different arithmetic, decided by which arm was written
//! first. That is a determinism defect before it is a signedness defect: for a compiler
//! whose claim is order-independent byte-identity, a join that is not commutative is
//! already wrong.
//!
//! These tests assert the INVARIANT (both orders agree), not a specific spelling, so
//! they keep holding if the chosen op variants ever change for another reason.

use std::process::Command;

fn emit_mlir(src: &str, stem: &str) -> String {
    let dir = std::env::temp_dir().join(format!("mind_merge_sym_{stem}"));
    let _ = std::fs::create_dir_all(&dir);
    let f = dir.join("case.mind");
    std::fs::write(&f, src).expect("write fixture");
    let bin = env!("CARGO_BIN_EXE_mindc");
    let out = Command::new(bin)
        .args(["--emit-mlir", f.to_str().unwrap()])
        .output()
        .expect("spawn mindc");
    assert!(
        out.status.success(),
        "mindc --emit-mlir failed for {stem}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Ops whose MLIR spelling encodes signedness. Comparing the multiset of these across
/// both arm orders is the assertion.
fn signed_sensitive_ops(mlir: &str) -> Vec<String> {
    const OPS: [&str; 8] = [
        "shrsi", "shrui", "divsi", "divui", "remsi", "remui", "extsi", "extui",
    ];
    let mut found: Vec<String> = OPS
        .iter()
        .flat_map(|op| std::iter::repeat_n(op.to_string(), mlir.matches(op).count()))
        .collect();
    found.sort_unstable();
    found
}

const ID: &str = "fn id(x: i64) { return x; }\n";

/// `arm` is the value of the arm beside the one of type `ty`: the parameter `a`, or `id(a)`.
fn assert_order_symmetric(ty: &str, (other, arm): (&str, &str), op: &str, stem: &str) {
    // An `i64` beside a `u64` is refused at check, so the `u64` stands beside the call of a function
    // that declares no result: the check does not know its type, and it lowers to an `i64`. The pass
    // that types the program writes `as u64` on such an `if`, so the ops agree by that pass; the
    // rows `branch_that_returns` of `carried_values_run` reach the merge itself.
    let a_then = format!(
        "{ID}pub fn f(c: i64, a: {other}, b: {ty}) -> i64 {{\n    return ((if c == 1 {{ {arm} }} else {{ b }}) {op}) as i64;\n}}\n"
    );
    let b_then = format!(
        "{ID}pub fn f(c: i64, a: {other}, b: {ty}) -> i64 {{\n    return ((if c == 1 {{ b }} else {{ {arm} }}) {op}) as i64;\n}}\n"
    );
    let a = signed_sensitive_ops(&emit_mlir(&a_then, &format!("{stem}_a")));
    let b = signed_sensitive_ops(&emit_mlir(&b_then, &format!("{stem}_b")));
    assert!(
        !a.is_empty(),
        "{stem}: no signedness-sensitive op was emitted at all -- the fixture does not \
         reach the merge, so this assertion would hold vacuously. Fix the fixture."
    );
    assert_eq!(
        a, b,
        "arm ORDER changed the emitted signed/unsigned ops for {ty} vs {other}: \
         {other}-first={a:?} {ty}-first={b:?}. A merge kind must be a commutative join."
    );
}

#[test]
fn u64_merge_is_order_independent_shift() {
    assert_order_symmetric("u64", ("i64", "id(a)"), ">> 63", "u64_shr");
}

#[test]
fn u64_merge_is_order_independent_div() {
    assert_order_symmetric("u64", ("i64", "id(a)"), "/ 2", "u64_div");
}

/// An `i32` and a `u32` share the 32 bits and no type holds both, so neither order reaches the merge.
#[test]
fn an_i32_beside_a_u32_is_refused_in_both_orders() {
    for (stem, arms) in [("a", ["a", "b"]), ("b", ["b", "a"])] {
        let [first, second] = arms;
        let program = format!(
            "pub fn f(c: i64, a: i32, b: u32) -> i64 {{\n    return ((if c == 1 {{ {first} }} else {{ {second} }}) >> 3) as i64;\n}}\n"
        );
        let dir = std::env::temp_dir().join(format!("mind_merge_sym_u32_{stem}"));
        std::fs::create_dir_all(&dir).expect("folder");
        let file = dir.join("case.mind");
        std::fs::write(&file, program).expect("source");
        let mut check = Command::new(env!("CARGO_BIN_EXE_mindc"));
        let out = check.args(["check", "--no-fmt"]).arg(&file).output();
        let out = out.expect("spawn mindc");
        let log =
            String::from_utf8_lossy(&[&out.stdout[..], &out.stderr[..]].concat()).into_owned();
        assert!(
            !out.status.success() && log.contains("E2001"),
            "{stem}: {log}"
        );
    }
}
