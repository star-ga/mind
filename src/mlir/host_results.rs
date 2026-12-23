// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The NaN step ([`super::canonical_nan`]) on the results that a host sees.

use super::canonical_nan::{FloatTy, Place, float, line, scalar, to_bits};

/// Put the step before each `return` of a float or of an array of floats, in the
/// functions of `text` (complete `func.func` texts) that a host can call. Lines
/// before the first `func.func` belong to a function that a host can call.
pub(super) fn canonical(text: &str, callable: impl Fn(&str) -> bool) -> String {
    let mut out = String::with_capacity(text.len());
    let (mut active, mut n) = (true, 0usize);
    for l in text.split_inclusive('\n') {
        if let Some(rest) = l.strip_prefix("  func.func @") {
            active = rest.split('(').next().is_some_and(&callable);
        }
        let Some((values, types)) = l
            .trim()
            .strip_prefix("return ")
            .filter(|_| active)
            .and_then(|r| r.split_once(" : "))
        else {
            out.push_str(l);
            continue;
        };
        let mut fixed = Vec::new();
        for (value, ty) in values.split(", ").zip(types.split(", ")) {
            let name = format!("%nanret{n}");
            if let Some(ty) = scalar(ty) {
                float(&mut out, Place::HostResult, value, ty, &name);
            } else if !array(&mut out, value, ty, &name) {
                fixed.push(value.to_string());
                continue;
            }
            n += 1;
            fixed.push(name);
        }
        line(&mut out, &format!("return {} : {types}", fixed.join(", ")));
    }
    out
}

/// `dst` = the array `value` with each element canonical. False when `ty` is not
/// an array of f32 or f64.
///
/// The memory of `value` can belong to the host, by any way through the function,
/// and can be read-only. So it is only read, and `dst` is `value` itself, unless
/// an element changes: then `dst` is a new array.
fn array(out: &mut String, value: &str, ty: &str, dst: &str) -> bool {
    let dims = ty.strip_prefix("tensor<").and_then(|t| t.strip_suffix('>'));
    let mut dims: Vec<&str> = dims.unwrap_or("").split('x').collect();
    let elem = dims.pop().unwrap_or("");
    let Some(float_ty) = scalar(elem) else {
        return false;
    };
    let (id, rank) = (dst.trim_start_matches('%'), dims.len());
    let changed = changes(out, value, (ty, float_ty), rank, id);
    line(out, &format!("{dst} = scf.if {changed} -> ({ty}) {{"));
    let symbolic = (0..rank).filter(|axis| dims[*axis] == "?");
    let sizes: Vec<String> = symbolic.map(|axis| format!("%nann{axis}_{id}")).collect();
    let sizes = sizes.join(", ");
    // Not `linalg.generic` into `tensor.empty`: that write counts as one into `value`
    // for the callers of this function in the module, and they would copy.
    line(out, &format!("%nano_{id} = tensor.generate {sizes} {{"));
    let index: Vec<String> = (0..rank).map(|axis| format!("%nane{axis}_{id}")).collect();
    let typed: Vec<String> = index.iter().map(|i| format!("{i}: index")).collect();
    line(out, &format!("^bb0({}):", typed.join(", ")));
    let (item, fixed) = (format!("%nanel_{id}"), format!("%nany_{id}"));
    let at = index.join(", ");
    line(
        out,
        &format!("{item} = tensor.extract {value}[{at}] : {ty}"),
    );
    float(out, Place::HostResult, &item, float_ty, &fixed);
    line(out, &format!("tensor.yield {fixed} : {elem}"));
    line(out, &format!("}} : {ty}"));
    line(out, &format!("scf.yield %nano_{id} : {ty}"));
    line(out, "} else {");
    line(out, &format!("scf.yield {value} : {ty}"));
    line(out, "}");
    true
}

/// The name of an `i1`: the step changes the bits of an element of the array `value`.
fn changes(
    out: &mut String,
    value: &str,
    (ty, float_ty): (&str, FloatTy),
    rank: usize,
    id: &str,
) -> String {
    for axis in 0..rank {
        line(
            out,
            &format!("%nanx{axis}_{id} = arith.constant {axis} : index"),
        );
        line(
            out,
            &format!("%nann{axis}_{id} = tensor.dim {value}, %nanx{axis}_{id} : {ty}"),
        );
    }
    line(out, &format!("%nanz_{id} = arith.constant 0 : index"));
    line(out, &format!("%nans_{id} = arith.constant 1 : index"));
    line(out, &format!("%nang0_{id} = arith.constant false"));
    for axis in 0..rank {
        let inner = axis + 1;
        line(
            out,
            &format!(
                "%nanh{axis}_{id} = scf.for %nani{axis}_{id} = %nanz_{id} to %nann{axis}_{id} step %nans_{id} iter_args(%nang{inner}_{id} = %nang{axis}_{id}) -> (i1) {{"
            ),
        );
    }
    let at: Vec<String> = (0..rank).map(|axis| format!("%nani{axis}_{id}")).collect();
    let at = at.join(", ");
    line(
        out,
        &format!("%nanv_{id} = tensor.extract {value}[{at}] : {ty}"),
    );
    let (item, bits) = (format!("%nanv_{id}"), format!("%nank_{id}"));
    to_bits(out, Place::HostResult, &item, float_ty, &bits);
    let int = float_ty.int();
    line(
        out,
        &format!("%nanj_{id} = arith.cmpi ne, %nanb_nank_{id}, {bits} : {int}"),
    );
    line(
        out,
        &format!("%nanh{rank}_{id} = arith.ori %nang{rank}_{id}, %nanj_{id} : i1"),
    );
    for axis in (0..rank).rev() {
        line(out, &format!("scf.yield %nanh{}_{id} : i1", axis + 1));
        line(out, "}");
    }
    format!("%nanh0_{id}")
}
