# Security Guide

> **Audience:** MIND users deploying in regulated environments

> **Status note (2026-07):** This guide describes the *intended* production
> security surface. Flags and annotations shown here that are not in
> [`docs/cli.md`](cli.md) (`--release`, `--fast-math`, `--sandbox`,
> `@validate`) are planned, not yet shipped. The currently-verified
> determinism scope is defined in [`docs/determinism.md`](determinism.md):
> bit-identical integer/Q16.16 execution gated across x86 == ARM, with scalar
> IEEE-754 f64/f32 on the strict path (run-to-run bit-identical, and verified
> byte-identical across x86_64 and ARM64 on real hardware, 2026-07-05). GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026).

## Overview

MIND is designed for certified AI systems in safety-critical and regulated industries. This guide covers security best practices for production deployments.

## Deterministic Execution

MIND targets bit-exact reproducibility by default (see the status note above
for the currently-verified scope). This is critical for:
- FDA-regulated medical devices
- Auditable AI systems
- Reproducible research

```bash
# Verify determinism
mindc --release model.mind -o model
./model input.tensor > output1.txt
./model input.tensor > output2.txt
diff output1.txt output2.txt  # Should be empty
```

### Enabling Fast Math (Disables Determinism)

```bash
# Only for non-certified workloads where performance is critical
mindc --release --fast-math model.mind
```

**Warning:** Fast math mode sacrifices bit-exact reproducibility for performance. Never use in regulated deployments.

## Input Validation

Always validate untrusted inputs at system boundaries:

```mind
@validate(range=[-1.0, 1.0], no_nan=true)
fn process(input: Tensor<f32, [batch, 224, 224, 3]>) -> Tensor<f32, _> {
    // Input guaranteed valid by static annotation
    model(input)
}
```

## Supply Chain Security

MIND uses `cargo-deny` (0.20.2, the version CI pins) for dependency auditing:

```bash
# RustSec advisories, licenses, bans and sources, over every feature
cargo deny --all-features --locked check
```

`--all-features` matters: the optional dependencies a release build can ship
(the `evidence-*` signers, `mlir-jit`) are held to the same policy as the
default graph. `--locked` audits the committed `Cargo.lock`, the graph that CI
tests and release builds link, and fails instead of resolving newer versions
(`scripts/check_release_gating.py` R7 requires `--locked` on every workflow
cargo call that resolves dependencies).

The `deny.toml` configuration enforces:
- Every RustSec advisory that matches the resolved graph fails the check; the
  ignore list is empty
- License compliance against an explicit allow list
- No wildcard version requirements
- Every dependency comes from crates.io: a git dependency or a crate from
  another registry fails the check (a CI step proves both with a local toy crate)

The TypeScript SDK (`sdk/ts/mic-map`) is audited with `npm audit`, and the
Python benchmark harnesses pin floors at the first release that patches every
fixed advisory for their dependency (`benchmarks/*/requirements.txt`).

### Files that a build trusts

The `Mind.toml` that governs a build and the `.git` that ends the search for it belong to the user, and no other
account can write them or their folder. A `.git` that fails this rule ends no search: the build prints a note with
its path and searches on above it. A `Mind.toml` that fails it is refused. `MINDC_TRUST_DIR=<folder>` trusts exactly
that folder.

A build writes only into plain folders below the project root: a link in the path of a build folder is refused, also
one that stays inside the project. The root itself may be reached through a link, and each path that the build
reports is the real one.

The build cache takes an entry only with a key in the user's cache folder, and a build holds a lock file
while it runs. On Linux and macOS the key must be a file of the user that no group and no other account can
read, the lock file is made with the mode 0600, and neither is opened through a link. On Windows the access
list of the folder that holds the file is the guard: `mindc` does not read an owner or a list.

## Sandboxed Execution

For untrusted model evaluation:

```bash
# Run with resource limits
mindc --sandbox=strict \
      --max-memory=4G \
      --max-time=60s \
      untrusted_model.mind
```

## MAP Protocol Resource Budgets

The Mind Agent Protocol (MAP) server (`mind-ai`) is a long-lived, stateful,
line-oriented protocol that accepts untrusted input from AI agents
(`load.mic`, `patch.*`, `dump`, `check`, `query.*`). Because a single session
persists across many requests and holds a resident module in memory, the
server enforces explicit, named resource budgets so a hostile or buggy peer
cannot exhaust memory or CPU. Each budget is enforced with a **clear,
structured error** — the server never panics, aborts, or silently truncates.

| Budget | Constant | Default | Guards against | Error code |
|--------|----------|---------|----------------|------------|
| Single line size | `MAX_LINE_BYTES` | 1 MiB | One enormous request or heredoc-body line forcing an unbounded allocation | `E101` |
| Heredoc body size | `MAX_SESSION_BYTES` | 16 MiB | An unterminated or hostile heredoc accumulating without bound before `EOF` | `E102` |
| Module node count | `MAX_MODULE_NODES` | 1,000,000 | A module whose node count makes per-node validation/patch scans or resident memory unbounded (checked on `load.mic` and after any `patch.*`) | `E103` |
| Module size | `MAX_MODULE_BYTES` | 64 MiB | A patch that multiplies or piles up the resident module (checked from the lengths, before the new text is built, on `load.mic`, `patch.insert` and `patch.replace`; `patch.replace` also takes one line for its target) | `E105` |
| Patch operation rate | `MAX_PATCH_OPS` | 100,000 / session | An unbounded stream of mutating `patch.*` operations triggering repeated whole-module rewrites | `E104` |

### Enforcement behaviour

- **Bounded parsing.** Oversized physical lines are rejected before any command
  is dispatched. The body of an over-budget heredoc is *drained* (discarded)
  until its closing `EOF` so it is never reinterpreted as protocol commands.
- **Pre-commit node check.** `load.mic`, `patch.insert`, and `patch.replace`
  compute the candidate module's node count and reject it *before* it becomes
  the resident module, so a rejected operation leaves session state unchanged.
- **Per-session patch budget.** The patch-operation counter is charged on every
  mutating `patch.*` call and reset to zero on `bye` (session teardown).
- **Structured errors.** Every rejection is returned as
  `=<seq> err code=E1xx msg="..."`, so a client can match on the stable code
  while still receiving a human-readable reason.

These budgets are compile-time constants in `src/bin/mind-ai.rs` and
`src/bin/mind-ai/guards.rs`; adjust them
there if a deployment legitimately needs larger modules or higher patch rates.

## Secure Defaults

MIND's defaults prioritize safety:

| Feature | Default | Security Rationale |
|---------|---------|-------------------|
| Determinism | Enabled | Reproducible audits |
| Bounds checks | Enabled | Memory safety |
| Integer overflow | Two's-complement wrap | Defined behavior on every target |
| Fast math | Disabled | Bit-exact results |

Integer overflow is never undefined: the normative rule in
[`docs/determinism.md`](determinism.md) is defined two's-complement wraparound,
and the compiler emits no `nsw`/`nuw` flag
(`tests/security_defaults_doc.rs` holds this table to that rule).

## Rust Safety Guarantees

The MIND compiler is written in Rust, providing:
- Memory safety without garbage collection
- Thread safety guarantees
- No undefined behavior in safe code

## Reporting Vulnerabilities

Report security issues privately to the repo owner (@star-ga). See [SECURITY.md](../SECURITY.md) for the full policy.

## Compliance Considerations

For deployments requiring certification:

1. **Reproducible Builds**: Use `--release` (not `--fast-math`)
2. **Audit Trail**: Enable logging for inference operations
3. **Version Pinning**: Lock compiler and runtime versions
4. **SBOM Generation**: Document all dependencies

See [docs/versioning.md](versioning.md) for stability guarantees.
