# Tensor shape semantics

MIND tracks tensor ranks and dimensions statically. Shapes are represented as ordered lists of dimensions, where a dimension is either a known integer or a symbolic placeholder.

## Shared dimensions in function calls

A repeated dimension name in a function signature requires equal axis sizes
within **one call**. Each call starts with fresh bindings. The axes below are
zero-based.

```mind
fn pair(a: Tensor<f32, [B,K]>, b: Tensor<f32, [B,M]>) -> i32 { return 0 }
let x: Tensor<f32, [4,8]> = 0
let y: Tensor<f32, [8,16]> = 0
let z: Tensor<f32, [4,16]> = 0
```

- `pair(x,z)` binds `B` to 4. The trailing sizes can differ because `K` and
  `M` are independent. A later `pair(y,y)` binds `B` to 8.
- `(pair(x,y))` reports `shape::symbolic_conflict`. Axis 0 of `a` binds `B`
  to 4 and axis 0 of `b` supplies 8. Pass `z` in place of `y` for matching
  batches. If the inputs have independent batches by design, give their axes
  distinct dimension names in the declaration.
- `fn local(y: Tensor<f32, [4,5]>) -> i32 { return pair(x,y) }` uses the local
  parameter. The outer `y` plays no part in this call.

The compiler compares known sizes at the declared parameter positions,
including repeated axes within a single tensor such as `[D,D]`. It leaves
unknown sizes unresolved. A singleton cannot satisfy a shared name already
bound to 4. Broadcasting has separate rules for elementwise operations.

For developers, `type_checker/symbolic_calls.rs` tracks local bindings and
visits nested expressions with `nerve_walk::for_each_child`. The call checker
records the first concrete parameter and axis for each name and reports
later disagreements at the call site. Run the focused regression tests with
`cargo test --test shape_call_positions` and
`cargo test --no-default-features --test shape_call_positions`.

## Broadcasting

Elementwise operators follow NumPy-style broadcasting:

- Dimensions are aligned from the trailing axis.
- Two dimensions are compatible when they are equal or either side is `1`.
- The result dimension is the non-`1` value when one side provides a singleton.

## Reductions

`tensor.sum` and `tensor.mean` accept an explicit axis list and a `keepdims` flag. An empty axis list reduces over every dimension. When `keepdims` is true the reduced axes become length-`1`; otherwise they are removed.

## Shape transforms

- `tensor.reshape` requires the source and target shapes to have the same element count when all dimensions are known.
- `tensor.transpose` uses an explicit permutation (defaults to full reversal) and requires a valid, duplicate-free axis list.
- `tensor.expand_dims` inserts a length-`1` dimension at the requested position; negative axes count from the end.
- `tensor.squeeze` removes axes that are explicitly listed or, when omitted, every axis whose size is `1`.

## Indexing and slicing

- `tensor.index` removes the selected axis.
- `tensor.slice` keeps the selected axis but updates its size to `end - start` when both bounds are static.
- `tensor.slice_stride` mirrors Python-style slicing with a non-zero `step`, adjusting the output length when bounds and the input dimension are known.
- `tensor.gather` splices the index tensor shape into the target axis, mirroring the runtime layout.

## Convolution

The compiler assumes NHWC inputs and HWCF filters. Strides must be positive and padding can be `valid` or `same`. Channel dimensions must match statically when known. Output heights and widths follow the same formulas used by the MLIR lowering and runtime.
