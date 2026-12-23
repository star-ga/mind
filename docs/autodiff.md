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

The engine differentiates the last output of the module. The seed is 1 for each
element of it, so the gradients are those of the sum of its elements; for an
output with no axis that is the output itself. The gradient of a value has the
shape of that value. Its element type is the element type of the value, or, for
a bare number, that of the tensor that the number meets.

## Supported ops

- Binary ops: add, sub, mul and div. The gradient of an operand that was
  broadcast is summed over the broadcast axes. A gradient that needs the
  division of integers is refused, because that division is truncated. Modulo
  and bitwise/shift are refused. A comparison passes no gradient on (its
  gradient is zero), so a value that reaches the output only through a
  comparison is not in the mapping.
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
- `tensor.index`, `tensor.slice` and `tensor.gather` are refused with
  `AutodiffError::UnsupportedConstruct`. Their gradient is zero at each element
  that was not read, and the IR has no instruction that writes a part of a
  tensor.

A `while`/`for` loop, an `if`, or a call on the path from an input to the output is
refused with `AutodiffError::UnsupportedConstruct` (never an empty or partial
gradient map); loop differentiation itself is not implemented.

Unsupported or ambiguous cases return `AutodiffError` with structured messages
so callers can fall back or report the limitation directly to users — the
engine fails loud rather than emit a silently-wrong (zero) gradient.

## Testing determinism

Integration tests under `tests/autodiff.rs` build small IR graphs, differentiate
them twice, and assert the gradient IR and mappings are identical.

## Testing values

`tests/autodiff_gradient_values.rs` runs the gradient IR of each rule in f64 and
compares it with central finite differences, and, for each rule that both have,
with the gradient that the tree evaluator gives for `grad(...)`.
