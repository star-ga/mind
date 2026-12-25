<!-- Copyright 2025 STARGA Inc. -->

# Static autodiff (public)

MIND performs static automatic differentiation on the public IR. The autodiff
pipeline is entirely compile-time: it builds a *gradient IR* that mirrors the
primal computation. Execution remains delegated to the public interpreters or
to external runtimes that implement `MindRuntime` in private repositories.

Key properties:

- Deterministic: the gradient IR is built with ordered data structures so the
  same input IR always produces the same gradient IR.
- Separation of concerns: only the public IR is touched; no private runtime
  hooks are referenced.
- IR-level: derivative rules operate on IR instructions (add, sub, mul,
  matmul, dot, transpose, reductions, etc.).

## API surface

Enable the `autodiff` feature and call the entry point:

```rust
use libmind::differentiate_function;

let gradients = differentiate_function(&ir, "main")?;
println!("{}", gradients);
```

The result bundles a full gradient IR module plus a deterministic mapping from
primal value IDs to their gradients. Gradients are emitted in canonical form
and, by default, the autodiff engine runs IR verification on both the primal
and gradient modules.

What is differentiated:

- A module with a `fn main`: the body of `main`, and the value that it returns.
  The value numbers of the gradient module are those of the body. A body with a
  branch, a loop, a region or an early return, and a result that depends on a
  parameter, are refused.
- A script: the last output of the module, which is its last expression. A number
  with a name is an input, so `let a = 3;` and `a * a` give the gradient 6 for
  `a`; an operation on bare numbers, such as `7 / 2`, is worked out first.
- A result that is the constant 0 is refused. A module that ends with a
  declaration, and a `main` that returns nothing, have this result.

The seed is 1 for each element of the result, so the gradients are those of the
sum of its elements; for a result with no axis that is the result itself. The
gradient of a value has the shape of that value. Its element type is the element
type of the value, or, for a bare number, that of the tensor that the number
meets. An input that the result does not depend on has the gradient zero.

## Supported ops

- Binary ops: add, sub, mul and div. The gradient of an operand that was
  broadcast is summed over the broadcast axes. A gradient that needs the
  division of integers is refused, because that division is truncated. Modulo
  and bitwise/shift are refused. The gradient of a comparison is zero.
- Matrix ops: `matmul` and `dot` of two matrices of rank 2, and `dot` of two
  vectors. Other ranks are refused.
- Activations: relu — masked backward `dx = grad * step(src)` emitted as a
  dedicated `ReluGrad` op. The gradient at 0 is 0.
- Convolution: conv2d — backward reuses the `Conv2dGradInput` (dx) and
  `Conv2dGradFilter` (dw) ops; requires statically-known input/filter shapes,
  otherwise an `UnsupportedShape` error is returned rather than guessing.
- Shape ops: reshape, expand/squeeze dims and transpose (see
  [`docs/shapes.md`](./shapes.md) for the exact dimension rules).
- Reduction ops: sum and mean, over the named axes or, with no axes, over all.
  Each source element gets the gradient of the result that it went into; for
  mean, divided by the number of averaged elements. Mean is refused when that
  number is not statically known, and when the elements are not floating point.
- `tensor.index`, `tensor.slice` and `tensor.slice_stride` pass the gradient on
  where they read every element: a slice from 0 to the length of its axis with
  step 1, and an index into an axis of length 1. The length has to be a number in
  the type. The gradient has the shape of the source.
- Every other index or slice, and every `tensor.gather`, is refused with
  `AutodiffError::UnsupportedConstruct`. Their gradient is zero at each element
  that was not read, and the IR has no instruction that writes a part of a
  tensor. The positions of a gather are a value and not a part of the
  instruction, so a gather of all positions in order is refused too.

A `while`/`for` loop, an `if`, a call, or a backward step such as `ReluGrad` on the
path from an input to the output is refused with `AutodiffError::UnsupportedConstruct` (never an empty or partial
gradient map); loop differentiation itself is not implemented.

Unsupported or ambiguous cases return `AutodiffError` with structured messages
so callers can fall back or report the limitation directly to users — the
engine fails loud rather than emit a silently-wrong (zero) gradient.

## Testing determinism

Integration tests under `tests/autodiff.rs` build small IR graphs, differentiate
them twice, and assert the gradient IR and mappings are identical.

## Testing values

`tests/autodiff_gradient_values.rs` runs the gradient IR of each rule in f64 and
compares it with central finite differences.
`tests/autodiff_tree_engine.rs` compares it, for each rule that both have, with
the gradient that the tree evaluator gives for `grad(...)`.

## `grad(...)` in the tree evaluator

`grad(loss, wrt=[x])` follows each name of the loss to the expression that gave
its value. A loss that reads a tensor which was bound again after that, by a
second `let`, an assignment, a loop or a branch, is refused. A tensor that comes
from a function of the program is refused too, and so is one that is read out of
a tuple, an array or a struct: write the expression in its place. A division of
tensors of integers, a mean over them, modulo and comparisons are refused.

An operation on the path from the loss to a wanted name whose gradient is not
provided is refused with `E5001`, by its name and at its place, by `mindc check`,
`mindc test`, `mind eval` and every build: `tensor.index`, a `tensor.slice` that
is not the whole axis, `tensor.slice_stride`, `tensor.gather`, `tensor.conv2d`,
`tensor.dot` and `tensor.matmul` for an operand that was broadcast over the batch
axes, and `tensor.mean` or a broadcast over an axis whose size is a name. The same
operation beside the path, on a tensor that leads to no wanted name, is accepted.
A gradient whose value is not known while the program runs, such as one behind a
division by zero, is an error of the evaluator, not an entry without a value.
