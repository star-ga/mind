// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The call-resolution chain of the lane (`types.rs`).

use super::super::operators::binary;
use super::*;
use crate::ir::BinOp;

fn table(name: &str, params: Vec<Ty>, result: Ty) -> Functions {
    Functions::from([(name.to_string(), Signature { params, result })])
}
fn chain<'a>(user: &'a Functions, externs: &'a Functions, seed: &'a Functions) -> Callees<'a> {
    Callees {
        user,
        externs,
        seed,
        print: false,
        records: &NO_RECORDS,
    }
}

#[test]
fn an_unjudged_extern_is_left_to_the_compiler() {
    let none = Functions::new();
    let cbrt = table("cbrt", vec![Ty::F64], Ty::F64);
    let callees = chain(&none, &cbrt, &none);
    assert_eq!(call_type("cbrt", &[Ty::F64], callees), Ok(Ty::Never));
    assert_eq!(call_type("cbrt", &[], callees), Ok(Ty::Never));
    assert_eq!(call_type_ir("cbrt", &[Ty::I64], callees), Ok(Ty::Never));
    // An integer signature is not judged either: the compiler names 65 and 66.
    let real = table("close", vec![Ty::I32], Ty::I32);
    let callees = chain(&none, &real, &none);
    assert_eq!(call_type("close", &[Ty::I32], callees), Ok(Ty::Never));
    assert_eq!(call_type("close", &[Ty::F64], callees), Ok(Ty::Never));
    assert_eq!(call_type_ir("close", &[], callees), Ok(Ty::Never));
    // A user function with the same shape is still judged.
    let user = table("cbrt", vec![Ty::F64], Ty::F64);
    let callees = chain(&user, &none, &none);
    assert_eq!(
        call_type("cbrt", &[Ty::I64], callees)
            .unwrap_err()
            .construct,
        "lane.type.mismatch"
    );
    // The result passes through every use; the other operand stays judged.
    assert_eq!(equal(Ty::I64, Ty::Never), Ok(()));
    assert_eq!(binary(&BinOp::Lt, Ty::Never, Ty::I64), Ok(Ty::I64));
    assert_eq!(binary(&BinOp::Sub, Ty::I64, Ty::Never), Ok(Ty::I64));
    assert_eq!(binary(&BinOp::Add, Ty::Never, Ty::F64), Ok(Ty::F64));
    assert_eq!(binary(&BinOp::Add, Ty::Never, Ty::Never), Ok(Ty::Never));
    let unit = binary(&BinOp::Add, Ty::Never, Ty::Unit).unwrap_err();
    assert_eq!(unit.construct, "lane.binop.non_scalar");
    assert_eq!(binary(&BinOp::Mod, Ty::F64, Ty::Never), Ok(Ty::F64));
    let bits = binary(&BinOp::BitAnd, Ty::F64, Ty::Never).unwrap_err();
    assert_eq!(bits.construct, "lane.type.mismatch");
}

#[test]
fn each_tier_alone_resolves_with_its_own_signature() {
    let none = Functions::new();
    let f = table("f", vec![Ty::I64], Ty::F64);
    for callees in [chain(&f, &none, &none), chain(&none, &none, &f)] {
        assert_eq!(call_type("f", &[Ty::I64], callees), Ok(Ty::F64));
        assert_eq!(
            call_type("f", &[], callees).unwrap_err().construct,
            "lane.call.arity"
        );
        let wrong = call_type("f", &[Ty::F64], callees).unwrap_err();
        assert_eq!(wrong.construct, "lane.type.mismatch");
    }
    // An extern result matches any wanted type. Arity and argument class
    // are the compiler's rows, not a host verdict.
    let externs = chain(&none, &f, &none);
    assert_eq!(call_type("f", &[Ty::I64], externs), Ok(Ty::Never));
    assert_eq!(call_type("f", &[], externs), Ok(Ty::Never));
    assert_eq!(call_type("f", &[Ty::F64], externs), Ok(Ty::Never));
    assert_eq!(call_type_ir("f", &[], externs), Ok(Ty::Never));
    assert_eq!(call_type("__mind_alloc", &[Ty::I64], &none), Ok(Ty::I64));
    let unknown = call_type("g", &[], chain(&f, &f, &none)).unwrap_err();
    assert_eq!(unknown.construct, "lane.call.unknown");
}

#[test]
fn lookup_order_is_user_extern_seed_intrinsic() {
    let alloc = table("__mind_alloc", vec![Ty::I64], Ty::I64);
    let tiers: Vec<Tier> = chain(&alloc, &alloc, &alloc)
        .lookup("__mind_alloc")
        .into_iter()
        .map(|(tier, _)| tier)
        .collect();
    assert_eq!(
        tiers,
        [Tier::User, Tier::Extern, Tier::Seed, Tier::Intrinsic]
    );
}

#[test]
fn a_name_in_two_tiers_is_ambiguous_whatever_the_signatures() {
    let none = Functions::new();
    let f = table("f", vec![Ty::I64], Ty::I64);
    let same = f.clone();
    for callees in [
        chain(&f, &same, &none),
        chain(&f, &none, &same),
        chain(&none, &f, &same),
    ] {
        let err = call_type("f", &[Ty::I64], callees).unwrap_err();
        assert_eq!(err.construct, "lane.call.ambiguous");
    }
    // A tier that redefines an intrinsic is ambiguous with it.
    let alloc = table("__mind_alloc", vec![Ty::I64], Ty::I64);
    for callees in [chain(&alloc, &none, &none), chain(&none, &none, &alloc)] {
        let err = call_type("__mind_alloc", &[Ty::I64], callees).unwrap_err();
        assert_eq!(err.construct, "lane.call.ambiguous");
    }
}

#[test]
fn seed_refusals_carry_the_module_and_the_first_function() {
    let r = LaneProfileRejection::new("lane.type.unsupported")
        .located(7)
        .in_seed("cli", "args_get")
        .in_seed("vec", "outer");
    assert_eq!(r.seed_module.as_deref(), Some("std/cli.mind"));
    assert_eq!(r.function.as_deref(), Some("args_get"));
    assert_eq!(r.at, Some(7));
}
