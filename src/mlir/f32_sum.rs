// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The f32 sums of `dot_f32_v`, `dot_l1_f32_v` and the rows of
//! `matmul_rmajor_f32_v`, in the order of the language ("Order of a sum"):
//! blocks of 4096 elements, 8 lanes from +0.0 in a block, the fold of the lanes
//! 0 to 7, the rest of the block, and the join of the block sums. The C kernels
//! have the same order (`runtime-support/mind_blas_f32_sum.h`).
//!
//! Three internal functions, defined once for each sum that the module calls: a
//! block, the join, and the sum that takes the block alone up to 4096 elements.
//! The block and the sum are inlined, so a short vector pays one comparison. The
//! join is not: its stack is in the entry block of its own function, so a call
//! in a loop does not grow the stack. The loops count in `i64`: LLVM 18 converts
//! no `index` that a block of an `llvm.func` takes. A product is a multiply and then an add: no
//! FMA, no reassociating reduction op.

/// What a sum adds for each index.
#[derive(Clone, Copy)]
pub(super) enum F32Sum {
    /// `a[i] * b[i]`
    Dot,
    /// `|a[i] - b[i]|`
    L1,
}

impl F32Sum {
    fn name(self) -> &'static str {
        match self {
            F32Sum::Dot => "dot",
            F32Sum::L1 => "l1",
        }
    }

    /// `%out = <a sum of this kind>(%a, %b, %len)`: two pointers and an i64 length.
    pub(super) fn call(self, out: &str, a: &str, b: &str, len: &str) -> String {
        format!(
            "    %{out} = llvm.call @__mind_f32_{}_sum(%{a}, %{b}, %{len}) : (!llvm.ptr, !llvm.ptr, i64) -> f32",
            self.name()
        )
    }

    /// `%t` = the element of the sum for `%x` and `%y`, at the type of a lane group or of one f32.
    fn element(self, float: &str, int: &str, mask: &str) -> String {
        match self {
            F32Sum::Dot => format!("%t = arith.mulf %x, %y : {float}"),
            // The sign bit is cleared with `arith` alone, as the C kernels do.
            F32Sum::L1 => format!(
                "%d = arith.subf %x, %y : {float}
      %mask = arith.constant {mask} : {int}
      %bits = arith.bitcast %d : {float} to {int}
      %abs = arith.andi %bits, %mask : {int}
      %t = arith.bitcast %abs : {int} to {float}"
            ),
        }
    }
}

/// Does `mlir` have `name` behind an `@`? The texts are long and an `@` is rare in them, so this
/// costs far less than a search for the whole name.
pub(super) fn names(mlir: &str, name: &str) -> bool {
    mlir.split('@').skip(1).any(|text| text.starts_with(name))
}

/// Append the functions of each sum that one of `bodies` calls.
pub(super) fn append_functions(bodies: &[&str], out: &mut String) {
    for sum in [F32Sum::Dot, F32Sum::L1] {
        let callee = format!("__mind_f32_{}_sum(", sum.name());
        if bodies.iter().any(|body| names(body, &callee)) {
            let lanes = sum.element("vector<8xf32>", "vector<8xi32>", "dense<2147483647>");
            let text = FUNCTIONS
                .replace("SUM", sum.name())
                .replace("LANE_ELEMENTS", &lanes)
                .replace("ONE_ELEMENT", &sum.element("f32", "i32", "2147483647"));
            out.push_str(&text);
        }
    }
}

const FUNCTIONS: &str = r#"  llvm.func internal @__mind_f32_SUM_block(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> f32 attributes {passthrough = ["alwaysinline"]} {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %z = arith.constant 0 : i64
    %len = arith.maxsi %n, %z : i64
    %groups = arith.divui %len, %c8 : i64
    %main = arith.muli %groups, %c8 : i64
    %zero = arith.constant dense<0.0> : vector<8xf32>
    %lanes = scf.for %k = %z to %main step %c8 iter_args(%acc = %zero) -> (vector<8xf32>) : i64 {
      %pa = llvm.getelementptr %a[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %pb = llvm.getelementptr %b[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %x = llvm.load %pa {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
      %y = llvm.load %pb {alignment = 4 : i64} : !llvm.ptr -> vector<8xf32>
      LANE_ELEMENTS
      %next = arith.addf %acc, %t : vector<8xf32>
      scf.yield %next : vector<8xf32>
    }
    %l0 = vector.extract %lanes[0] : f32 from vector<8xf32>
    %l1 = vector.extract %lanes[1] : f32 from vector<8xf32>
    %l2 = vector.extract %lanes[2] : f32 from vector<8xf32>
    %l3 = vector.extract %lanes[3] : f32 from vector<8xf32>
    %l4 = vector.extract %lanes[4] : f32 from vector<8xf32>
    %l5 = vector.extract %lanes[5] : f32 from vector<8xf32>
    %l6 = vector.extract %lanes[6] : f32 from vector<8xf32>
    %l7 = vector.extract %lanes[7] : f32 from vector<8xf32>
    %s1 = arith.addf %l0, %l1 : f32
    %s2 = arith.addf %s1, %l2 : f32
    %s3 = arith.addf %s2, %l3 : f32
    %s4 = arith.addf %s3, %l4 : f32
    %s5 = arith.addf %s4, %l5 : f32
    %s6 = arith.addf %s5, %l6 : f32
    %s7 = arith.addf %s6, %l7 : f32
    %sum = scf.for %k = %main to %len step %c1 iter_args(%acc = %s7) -> (f32) : i64 {
      %pa = llvm.getelementptr %a[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %pb = llvm.getelementptr %b[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %x = llvm.load %pa : !llvm.ptr -> f32
      %y = llvm.load %pb : !llvm.ptr -> f32
      ONE_ELEMENT
      %next = arith.addf %acc, %t : f32
      scf.yield %next : f32
    }
    llvm.return %sum : f32
  }
  // The join, as a binary counter: block m closes as many pairs of open sums as
  // m has trailing zero bits, always (left) + (right).
  llvm.func internal @__mind_f32_SUM_join(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> f32 attributes {passthrough = ["noinline"]} {
    %z = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %size = arith.constant 4096 : i64
    %depth = llvm.mlir.constant(64 : i64) : i64
    %open = llvm.alloca %depth x f32 : (i64) -> !llvm.ptr
    %last:2 = scf.for %k = %z to %n step %size iter_args(%m = %one, %top = %z) -> (i64, i64) : i64 {
      %pa = llvm.getelementptr %a[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %pb = llvm.getelementptr %b[%k] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %left = arith.subi %n, %k : i64
      %count = arith.minsi %left, %size : i64
      %s = llvm.call @__mind_f32_SUM_block(%pa, %pb, %count) : (!llvm.ptr, !llvm.ptr, i64) -> f32
      %j:3 = scf.while (%part = %s, %t = %top, %c = %m) : (f32, i64, i64) -> (f32, i64, i64) {
        %bit = arith.andi %c, %one : i64
        %even = arith.cmpi eq, %bit, %z : i64
        scf.condition(%even) %part, %t, %c : f32, i64, i64
      } do {
      ^bb0(%part: f32, %t: i64, %c: i64):
        %under = arith.subi %t, %one : i64
        %p = llvm.getelementptr %open[%under] : (!llvm.ptr, i64) -> !llvm.ptr, f32
        %l = llvm.load %p : !llvm.ptr -> f32
        %pair = arith.addf %l, %part : f32
        %half = arith.shrui %c, %one : i64
        scf.yield %pair, %under, %half : f32, i64, i64
      }
      %p = llvm.getelementptr %open[%j#1] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %j#0, %p : f32, !llvm.ptr
      %m2 = arith.addi %m, %one : i64
      %top2 = arith.addi %j#1, %one : i64
      scf.yield %m2, %top2 : i64, i64
    }
    %end = arith.subi %last#1, %one : i64
    %pe = llvm.getelementptr %open[%end] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %e = llvm.load %pe : !llvm.ptr -> f32
    %all = scf.for %k = %z to %end step %one iter_args(%part = %e) -> (f32) : i64 {
      %up = arith.subi %end, %k : i64
      %under = arith.subi %up, %one : i64
      %p = llvm.getelementptr %open[%under] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %l = llvm.load %p : !llvm.ptr -> f32
      %pair = arith.addf %l, %part : f32
      scf.yield %pair : f32
    }
    llvm.return %all : f32
  }
  llvm.func internal @__mind_f32_SUM_sum(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> f32 attributes {passthrough = ["alwaysinline"]} {
    %size = arith.constant 4096 : i64
    %few = arith.cmpi sle, %n, %size : i64
    %r = scf.if %few -> (f32) {
      %s = llvm.call @__mind_f32_SUM_block(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> f32
      scf.yield %s : f32
    } else {
      %s = llvm.call @__mind_f32_SUM_join(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> f32
      scf.yield %s : f32
    }
    llvm.return %r : f32
  }
"#;

#[cfg(test)]
mod tests {
    use super::{F32Sum, append_functions, names};

    #[test]
    fn a_name_is_found_only_behind_an_at() {
        let is = |mlir| names(mlir, "malloc(");
        assert!(is("%p = llvm.call @malloc(%n)") && is("@malloc(") && is("@a @@malloc(%n)"));
        assert!(
            !is("") && !is("malloc(") && !is("@xmalloc(") && !is("@malloc") && !is("@ malloc(")
        );
    }

    /// LLVM 18 left an `unrealized_conversion_cast` for each loop variable of the type `index`.
    #[test]
    fn no_function_of_a_sum_has_an_index() {
        let calls = [F32Sum::Dot, F32Sum::L1].map(|sum| sum.call("r", "a", "b", "n"));
        let mut text = String::new();
        append_functions(&calls.each_ref().map(String::as_str), &mut text);
        assert_eq!(
            text.matches("llvm.func internal").count(),
            6,
            "positive control"
        );
        assert_eq!(text.matches("scf.for").count(), 8, "positive control");
        let of_type = |line: &&str| line.contains(": index") || line.contains("to index");
        let left: Vec<_> = text.lines().filter(of_type).collect();
        assert!(left.is_empty(), "{left:?}");
    }
}
