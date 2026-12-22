// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Table-driven checks for the broadcast diagnostic (issue #418): the error
//! names the first conflicting axis, counted from the right.

use libmind::shapes::*;
use libmind::types::ShapeDim;

fn k(n: usize) -> ShapeDim {
    ShapeDim::Known(n)
}
fn s(name: &'static str) -> ShapeDim {
    ShapeDim::Sym(name)
}

const TAIL: &str = "(dimensions must be equal or one of them 1)";

fn msg(lhs: &str, rhs: &str, axis: i32, a: &str, b: &str) -> String {
    format!("cannot broadcast shapes {lhs} and {rhs}: axis {axis} has {a} vs {b} {TAIL}")
}

#[test]
fn broadcast_error_names_first_conflicting_axis() {
    let cases: Vec<(Vec<ShapeDim>, Vec<ShapeDim>, String)> = vec![
        // The example of issue #418.
        (
            vec![s("B"), k(8), k(32)],
            vec![k(7), k(1)],
            msg("[B, 8, 32]", "[7, 1]", -2, "8", "7"),
        ),
        (
            vec![k(3)],
            vec![k(2), k(2)],
            msg("[3]", "[2, 2]", -1, "3", "2"),
        ),
        (
            vec![k(2), k(2)],
            vec![k(3)],
            msg("[2, 2]", "[3]", -1, "2", "3"),
        ),
        (
            vec![k(2), k(3)],
            vec![k(2)],
            msg("[2, 3]", "[2]", -1, "3", "2"),
        ),
        (
            vec![k(4), k(3)],
            vec![k(5), k(3)],
            msg("[4, 3]", "[5, 3]", -2, "4", "5"),
        ),
        (
            vec![k(2), k(3), k(4)],
            vec![k(2), k(5), k(4)],
            msg("[2, 3, 4]", "[2, 5, 4]", -2, "3", "5"),
        ),
        (
            vec![k(9), k(3), k(4)],
            vec![k(2), k(3), k(4)],
            msg("[9, 3, 4]", "[2, 3, 4]", -3, "9", "2"),
        ),
        // Rank alignment: shorter shape is padded on the left.
        (
            vec![k(5), k(1), k(6)],
            vec![k(2), k(7)],
            msg("[5, 1, 6]", "[2, 7]", -1, "6", "7"),
        ),
        (vec![k(3)], vec![k(4)], msg("[3]", "[4]", -1, "3", "4")),
        // Symbols stay distinct from numbers.
        (
            vec![s("B")],
            vec![k(7)],
            msg("[B]", "[7]", -1, "symbolic B", "7"),
        ),
        (
            vec![k(7)],
            vec![s("B")],
            msg("[7]", "[B]", -1, "7", "symbolic B"),
        ),
        (
            vec![s("B")],
            vec![s("C")],
            msg("[B]", "[C]", -1, "symbolic B", "symbolic C"),
        ),
        (
            vec![s("B"), k(4)],
            vec![s("C"), k(4)],
            msg("[B, 4]", "[C, 4]", -2, "symbolic B", "symbolic C"),
        ),
        (
            vec![k(2), s("N")],
            vec![k(3), k(5)],
            msg("[2, N]", "[3, 5]", -1, "symbolic N", "5"),
        ),
        // The first conflict from the right wins when there are two.
        (
            vec![k(2), k(3)],
            vec![k(5), k(4)],
            msg("[2, 3]", "[5, 4]", -1, "3", "4"),
        ),
        (
            vec![s("B"), k(3)],
            vec![k(7), k(4)],
            msg("[B, 3]", "[7, 4]", -1, "3", "4"),
        ),
        (
            vec![k(5), k(4)],
            vec![k(3), k(1), k(2)],
            msg("[5, 4]", "[3, 1, 2]", -1, "4", "2"),
        ),
        (vec![k(0)], vec![k(2)], msg("[0]", "[2]", -1, "0", "2")),
        (
            vec![k(2), k(0)],
            vec![k(3), k(1)],
            msg("[2, 0]", "[3, 1]", -2, "2", "3"),
        ),
        (
            vec![k(1), k(2), k(3), k(4)],
            vec![k(9), k(4)],
            msg("[1, 2, 3, 4]", "[9, 4]", -2, "3", "9"),
        ),
    ];
    let mut checked = 0;
    for (lhs, rhs, want) in cases {
        let err = broadcast_shapes(&lhs, &rhs).unwrap_err();
        assert_eq!(err.to_string(), want, "lhs={lhs:?} rhs={rhs:?}");
        checked += 1;
    }
    assert!(checked >= 20, "only {checked} error cases ran");
}

#[test]
fn broadcast_accepts_compatible_shapes() {
    let cases: Vec<(Vec<ShapeDim>, Vec<ShapeDim>, Vec<ShapeDim>)> = vec![
        (vec![], vec![], vec![]),
        (vec![], vec![k(2), k(5)], vec![k(2), k(5)]),
        (vec![k(2), k(5)], vec![], vec![k(2), k(5)]),
        (vec![k(3), k(1)], vec![k(1), k(4)], vec![k(3), k(4)]),
        (vec![k(4)], vec![k(4)], vec![k(4)]),
        (vec![s("B"), k(8)], vec![s("B"), k(8)], vec![s("B"), k(8)]),
        (vec![s("B")], vec![k(1)], vec![s("B")]),
        (vec![k(1)], vec![s("B")], vec![s("B")]),
        (vec![k(1), k(5)], vec![k(7), k(1)], vec![k(7), k(5)]),
    ];
    for (lhs, rhs, want) in cases {
        assert_eq!(
            broadcast_shapes(&lhs, &rhs).unwrap(),
            want,
            "{lhs:?} {rhs:?}"
        );
    }
}
#[test]
fn broadcast_error_carries_axis_and_dims() {
    let err = broadcast_shapes(&[s("B"), k(8), k(32)], &[k(7), k(1)]).unwrap_err();
    match err {
        ShapeError::BroadcastIncompatible {
            axis,
            lhs_dim,
            rhs_dim,
            ..
        } => {
            assert_eq!(axis, -2);
            assert_eq!(lhs_dim, k(8));
            assert_eq!(rhs_dim, k(7));
        }
        other => panic!("unexpected error {other:?}"),
    }
}

/// Every place that broadcasts gives the axis and the two sizes: the `mindc` error of `+`, `.+`
/// and a batch `tensor.matmul`, on known and on symbolic shapes, and the shape engine.
#[test]
fn every_broadcast_error_of_the_compiler_names_the_axis() {
    let rows = [
        (
            "tensor<f32[4,3]>",
            "a + b",
            "tensor<f32[5,3]>",
            "[4, 3]",
            "[5, 3]",
            -2,
            "4",
            "5",
        ),
        (
            "tensor<f32[4,3]>",
            "a .+ b",
            "tensor<f32[5,3]>",
            "[4, 3]",
            "[5, 3]",
            -2,
            "4",
            "5",
        ),
        (
            "tensor<f32[B,8,32]>",
            "a * b",
            "tensor<f32[7,1]>",
            "[B, 8, 32]",
            "[7, 1]",
            -2,
            "8",
            "7",
        ),
        (
            "tensor<f32[B,3]>",
            "a .* b",
            "tensor<f32[7,3]>",
            "[B, 3]",
            "[7, 3]",
            -2,
            "symbolic B",
            "7",
        ),
        (
            "tensor<f32[B,4,3]>",
            "tensor.matmul(a, b)",
            "tensor<f32[7,3,4]>",
            "[B]",
            "[7]",
            -1,
            "symbolic B",
            "7",
        ),
    ];
    for (lhs, op, rhs, l, r, axis, x, y) in rows {
        let src = format!("fn f(a: {lhs}, b: {rhs}) -> i64 {{ let c = {op}; return 0; }}\n");
        let module = libmind::parser::parse(&src).expect("parse");
        let errors = libmind::type_checker::check_module_types(&module, &src, &Default::default());
        let said = format!("{errors:?}");
        assert!(said.contains(&msg(l, r, axis, x, y)), "{op}: {said}");
    }
    let engine = engine::infer_output_shape("tensor.add", &[&[2, 3], &[5, 4]]);
    let said = engine.expect_err("a conflict").to_string();
    assert!(
        said.contains(&msg("[2, 3]", "[5, 4]", -1, "3", "4")),
        "{said}"
    );
}
