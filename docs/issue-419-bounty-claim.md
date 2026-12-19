# Bounty claim: $500 MLIR Tensor Dialect Integration

Is the [$500 MLIR Tensor Dialect Integration bounty](https://github.com/star-ga/mind/blob/a5e56a2fe83237f335e804f81fe891c103f5e220/bounties.md#L15-L29) still **funded and available**? The bounty board currently lists the issue for this entry as TBD. If the bounty is still available, Neutize would like to claim it.

Could you confirm the remaining acceptance criteria and whether the type-mapping fix described below would be funded separately?

## Reproduction

On `a5e56a2fe83237f335e804f81fe891c103f5e220`, save this as `keep.mind`:

```text
pub fn keep(t: tensor<f32[B,4]>) -> tensor<f32[B,4]> {
    return t
}
```

Then run:

```sh
cargo run --locked --bin mindc --features std-surface,mlir-lowering,mlir-build,cross-module-imports -- keep.mind --emit-mlir
```

The command exits successfully, but the emitted MLIR is not syntactically valid. The [printer](https://github.com/star-ga/mind/blob/a5e56a2fe83237f335e804f81fe891c103f5e220/src/mlir/lowering.rs#L11867-L11885) prints `tensor<Bx4xf32>` in the parameter, result, and return. The [MLIR grammar](https://mlir.llvm.org/docs/Dialects/Builtin/#rankedtensortype) requires symbolic/dynamic extents to be printed as `?`, so all three positions should be `tensor<?x4xf32>`.

## Proposed focused fix

Keep symbolic names during shape checking, where the name `B` identifies a symbolic dimension rather than a static extent. Convert symbolic dimensions to `?` only when the MLIR printer renders a type string. This does not delete dimensions, change static dimensions, or alter static shapes.

Dynamic reductions are outside this focused fix: they still produce the existing diagnostic, and this change would not alter their semantics or claim support for them. This is a focused type-mapping/printing fix, not a claim that the full Tensor Dialect Integration is complete; shape inference and device placement remain separate work.

## Local prototype results

Neutize reports the following results from a local prototype. They have not been independently verified or accepted upstream:

- The MLIR parser and verifier in jaxlib 0.12.1 accepted all 24 symbolic identity modules (24/24, previously 0/24).
- All 12 static controls stayed byte-identical.
- 3 CLI regression tests passed.
- The 19 existing RFC 0012 phase A tests passed.
- Dynamic reductions still produced the existing diagnostic.

I can provide the focused patch, test logs, or a PR for review.

## Questions for the broader integration

For the remaining shape inference and device placement work, could you confirm the expected downstream contract:

- Which operations should downstream consumers expect to be supported?
- What placement representation should downstream consumers expect?

## Timeline

The focused fix and tests are ready locally. I estimate one working day for the focused PR after scope confirmation. The broader integration needs agreement on those two design choices—the expected operations and placement representation—before I can estimate delivery.
