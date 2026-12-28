# RFC 0017: `mindc verify` — Artifact Verification Surface

| Field | Value |
|---|---|
| RFC | 0017 |
| Title | `mindc verify` — Artifact Verification Surface |
| Status | **Partially shipped** — `trace_hash` verification + SSA well-formedness SHIPPED; full SMT-proven verification is future work |
| Authors | STARGA Inc. |
| Created | 2026-05-29 |
| Task | #290 |
| Related | RFC 0016 (evidence-chain emission — the carrier being verified), RFC 0021 (mic@3 binary `IRModule` + MAP epilogue — the container format), RFC 0015 (cross-substrate bit-identity — the property `verify` discharges), RFC 0020 (mind-bench — `wedge-score` receipt is a `verify.*` sibling block) |

---

## 1. Summary

`mindc verify` is a first-party subcommand that validates a compiled MIND artifact's
embedded evidence chain. It recomputes the `trace_hash` over the artifact's IR body,
compares it to the value embedded in the MAP epilogue, and — on a signed (opt-in)
artifact — verifies the opt-in `pqc-hybrid-ml-dsa-87-slh-dsa-256s` signature (Ed25519 is
retired; an Ed25519-signed artifact reports `retired` and exits 1). A `mindc` built with
`--no-default-features` reads only the low-level mic@3 subset. It refuses the committed
artifacts in `tests/fixtures/evidence/` (the unsigned one and the two retired signed ones)
with `not in canonical mic@3 form` and exit 1, before it reads the signature. That
fail-closed refusal is the defined behavior of that build. The subcommand is the human-facing and
CI-facing discharge surface for the RFC 0016 evidence-chain claim.

## 2. Motivation

RFC 0016 defines what a compile-time evidence chain *asserts* and RFC 0021 ships the
mic@3 container that carries it. Without a first-party verifier, the chain has no
observable discharge surface: an auditor holding a `.mic` artifact cannot confirm that
the embedded `trace_hash` is correct, that the substrate matches, or that the
hybrid signature is valid. The claim stays internal.

`mindc verify` closes that gap. It turns an embedded evidence chain into a
verifiable, human- and CI-readable report — the same artifact that a downstream agent
or compliance auditor can run without cloning the MIND source tree.

This subcommand is **not** a new primitive; it is the CLI wrapper for the verifier
library core already shipped as `mic3_evidence_report` in
`src/ir/compact/v3/evidence.rs` (RFC 0021 step 2, mind@c64bd0b) and
`verify_evidence_chain` in `src/ir/compact/v2/evidence.rs` (RFC 0016 Phase B,
mind@cadca87). This RFC scopes the surface, the two verification modes (hash-equality
vs SMT-proven), and the acceptance criteria.

## 3. Guide-level explanation

After compiling with evidence emission:

```
mindc src/matmul.mind --emit-evidence out/matmul.mic3
mindc verify out/matmul.mic3
```

Expected output on a valid, unsigned artifact (the CLI prints these lines, then
`verified:` and `note:` lines; `<...>` marks a value that changes per artifact):

```
artifact:         out/matmul.mic3
substrate:        cpu
determinism:      deterministic
toolchain:        <mindc version>
parent:           (root)
trace_hash:       <64 hex chars>
trace_hash_kind:  mic3-bytes
trace_hash_valid: yes
fp_mode:          strict
scope:            whole_program
ssa_valid:        yes
signature:        absent
```

On a tampered artifact the `trace_hash_valid` line reads `NO`, stderr gets
`error[verify]: trace_hash MISMATCH`, and the exit code is 1.

On a signed (opt-in) artifact, require a valid signature with `--require-signed`, or
pin both signer keys with `--signer-pubkey` (give the flag once per key):

```
mindc verify --require-signed out/matmul.mic3
mindc verify --signer-pubkey <ml-dsa-87 pubkey hex> --signer-pubkey <slh-dsa pubkey hex> out/matmul.mic3
```

When the signature verifies, the `signature:` line names the scheme:

```
signature:        pqc-hybrid-ml-dsa-87-slh-dsa-256s
```

When the artifact has no signature, or its signature does not verify, the line shows
one of these in its place: `absent`, `invalid`, `malformed`, `unsupported`,
`retired (<scheme>)`.

`absent` alone does not fail `verify`. With `--require-signed` or `--signer-pubkey`,
`absent` fails with exit 1. The other four always give exit 1.

### Verification flags

**Shipped** (`mindc verify --help` is authoritative):

| Flag | Meaning |
|---|---|
| `--json` | Emit the report as a JSON object (incl. `trace_hash_valid`, `ssa_valid`, `signature`, `provenance_authenticated`, `signatures_without_types`, `scope`) instead of human-readable text. `provenance_authenticated` is the signer trust verdict (§4.8), not the verdict of the run |
| `--require-strict-fp` | Fail (exit 1) unless the FP-contract mode is `strict` (no FMA-contraction / f32-reassociation). Fail-closed on `relaxed` / `unknown` / unattested, and when the body calls code that this `mindc` can not judge (§4.10) |
| `--require-deterministic` | Fail (exit 1) unless the artifact is `deterministic`. The mode is RE-DERIVED from the hashed body (not the forgeable MAP field), so this is fail-closed against a tampered `determinism` label. A body that can show a memory address is `nondeterministic` (docs/determinism.md, "Memory addresses"). It fails too when the body calls code that this `mindc` can not judge, except functions of the project that the emitter judged (§4.10) |
| `--signer-pubkey <hex>` | Trust anchor: pin the expected signer key(s) (repeatable; also `MIND_EVIDENCE_VERIFY_PUBKEYS`). Pinning makes a valid signature REQUIRED — an unsigned / signature-stripped artifact fails closed. One signer is a pair of keys: the first ML-DSA-87 pin goes with the first SLH-DSA pin, the second with the second, so a signature with the two halves of two signers is refused. For a signer who changes one key, give the kept key in both pairs. A trusted signature authenticates every MAP entry except `signature.*` |
| `--require-signed` | Fail (exit 1) unless the artifact carries a VALID signature in the supported profile, `pqc-hybrid-ml-dsa-87-slh-dsa-256s` (any signer). A valid signature outside that profile, such as standalone ML-DSA-65, fails with `verify.outside_signed_profile`, and so does a pinned `--signer-pubkey` that meets one. Weaker than `--signer-pubkey`, which also requires the signer be pinned/trusted; use this for an "every artifact must be signed" policy without a specific key allowlist |

**Not shipped** (documented in earlier drafts; superseded or deferred — see *Shipping status*):

| Flag | Status |
|---|---|
| `--check-sig`, `--pubkey <path>` | Superseded by `--signer-pubkey <hex>` (pinning a key makes a valid signature required). |
| `--format text\|json`, `--out <path>` | Superseded by `--json` (stdout only; no file-receipt flag). |
| `--cross-substrate` | Not a verify subflag: cross-substrate byte-identity is enforced by the `tests/cross_substrate_identity.rs` CI gate against pinned reference hashes. |
| `--chain` | Deferred (parent-DAG walk); `parent` is emitted and verified per-artifact, but the multi-artifact walk is future work. |

## 4. Reference-level explanation

### 4.1 Hash-equality verification (primary gate)

The verifier executes the RFC 0016 §3.2 self-reference rule:

1. Parse the mic@3 artifact; peel the MAP epilogue.
2. Extract `evidence_chain.trace_hash` from the MAP.
3. Recompute `ir_trace_hash` over the canonical mic@3 bytes embedded in the
   mic@3 body — `trace_hash = SHA-256(canonical mic@3 bytes)` per FIPS 180-4, the
   same seam as `deps::mini_sha256` (re-anchored from mic@1 text on 2026-05-31
   after a collision audit — mic@1 text can drop function-body semantics; mic@3
   binary commits the full `IRModule`; supersedes the original RFC 0016 GAP-1
   mic@1-text rule).
4. Compare the recomputed hash to the stored value byte-for-byte.
5. Optionally: verify the `pqc-hybrid-ml-dsa-87-slh-dsa-256s` signature over the
   canonical provenance preimage (RFC 0016 §6; mic@2.1 §6 discipline). Ed25519 is
   retired: an artifact carrying it reports `signature: retired (ed25519)` and exits 1.
6. Report `substrate`, `determinism`, `toolchain`, `parent` from the MAP. Under `schema` 2 the `toolchain` is `<version>+<id>` (RFC 0016); the report prints it as stored, and an unsigned artifact leaves it unauthenticated.
7. Exit 0 on full pass; nonzero (with a diff line indicating first divergence) on
   any mismatch or signature failure.

This is the **default** and **always-available** mode. It requires only the artifact
— no reference database, no network, no second substrate.

### 4.2 Cross-substrate equality check

```
mindc verify --cross-substrate out/matmul-avx2.mic3 out/matmul-neon.mic3
```

For a Q16.16 graph, both artifacts must have the same `trace_hash` value
(RFC 0015 §3.1 inspectable identity). The verifier checks:
- Both artifacts share the same `parent` hash (same IR source step).
- The `trace_hash` values are byte-equal.
- `substrate` fields differ (expected: `x86_avx2` vs `arm_neon`).
- Both signatures valid (if `--check-sig` supplied).

Exit 0 iff all pass. This is the in-band form of the RFC 0015 cross-substrate
proof obligation, expressed over two local artifacts without running a second
toolchain.

### 4.3 SMT-proven identity (scoped future extension — §7)

The hash-equality gate is **sufficient** for the RFC 0015 claim: two artifacts
produced by `mindc` from the same source for different substrates whose `trace_hash`
values are equal have byte-identical IR, by construction of the hash. However,
hash-equality is a *sampling check* on the specific compiled output — it does not
prove that *every* input to the lowering pipeline produces the same result.

SMT-proven cross-substrate identity would demonstrate, via a symbolic model of the
lowering pipeline, that the Q16.16 lowering function is substrate-independent for
any IR input in the supported fragment. This is the strongest possible discharge of
the RFC 0015 claim. It is out of scope for the initial `mindc verify` subcommand
(§8) but is the logical extension of the `--cross-substrate` gate.

The decision point for RFC 0017 is therefore: **ship hash-equality as the primary
gate; scope SMT-proven identity as a future `--symbolic` mode**.

Rationale for this decision:

- Hash-equality is already implemented (`mic3_evidence_report`); it is available
  for CI and auditors today.
- The SMT approach requires a formal model of the MLIR lowering pipeline that does
  not yet exist; committing to it in this RFC would block the `mindc verify`
  subcommand on multi-year foundational work.
- The RFC 0020 mind-bench `wedge-score` provides an empirical, public complement to
  the SMT ideal: it runs the actual lowered binary on real hardware and compares
  output hashes. Empirical + formal is stronger than either alone.
- When the SMT path ships (a separate RFC), it can carry the same `verify.*` MAP
  block structure and be invoked via `mindc verify --symbolic`, composing cleanly.

### 4.4 The `verify.*` MAP block

A signed verification receipt can be embedded as a sibling `verify.*` MAP block
in a mic@3 artifact. This block is written by the RFC 0015 canonical CI runner at
release-tag time and is also the format used by RFC 0020's `wedge-score --signed`
receipt.

| Key | Type | Meaning |
|---|---|---|
| `verify.schema` | `uint` | Version of this block (`1`). |
| `verify.verifier_version` | `string` | `mindc` version that produced this receipt. |
| `verify.mode` | `string` | `"hash_equality"` or (future) `"cross_substrate"` / `"symbolic"`. |
| `verify.result` | `string` | `"pass"` or `"fail"`. |
| `verify.timestamp` | `uint` | Unix seconds of the verification run (informational). |
| `verify.substrate_a` / `verify.substrate_b` | `string` | Substrates compared (cross-substrate mode). |
| `verify.signature` | `bytes` | Hybrid signature (`pqc-hybrid-ml-dsa-87-slh-dsa-256s`) over the canonical provenance preimage (RFC 0016 §6); Ed25519 is retired. |

The `verify.*` block is optional in the carrier; its presence signals that the
artifact has been independently re-verified by a second tool invocation (or CI pass)
and the result is embedded for downstream auditors.

### 4.5 Exit codes

| Exit | Meaning |
|---|---|
**Shipped** (`mindc verify --help` is authoritative):

| `0` | All checks passed — attested → `trace_hash` valid; or unattested-but-SSA-valid with `attested: false` (attestation is opt-in). |
| `1` | Verification failed: `trace_hash` mismatch (tampered body), malformed artifact, SSA fault, an unsupported `schema`, a missing or legacy (`mic1-text`) `trace_hash_kind`, a bad application key in an evidence artifact, a stored `determinism` label that the body contradicts, or a failed `--require-strict-fp` / `--require-deterministic` / pinned-signer gate. |
| `2` | I/O or CLI error (artifact not found, bad flag). |

> Earlier drafts assigned distinct codes (`2` signature, `3` cross-substrate, `4` parse, `5` `--chain` walk). The shipped CLI collapses every verification failure into `1` and reserves `2` for I/O / CLI errors; the distinct codes are deferred together with their (not-yet-shipped) flags.

### 4.6 JSON receipt schema

```json
{
  "schema_version": 1,
  "artifact": "<path>",
  "format": "mic3",
  "trace_hash_stored": "<hex>",
  "trace_hash_recomputed": "<hex>",
  "trace_hash_match": true,
  "substrate": "x86_avx2",
  "toolchain": "0.7.1",
  "determinism": "deterministic",
  "parent": "<hex or null>",
  "signature_checked": false,
  "signature_valid": null,
  "signing_key_id": null,
  "result": "pass",
  "verifier_version": "0.7.1"
}
```

On cross-substrate mode, `substrate_a`/`substrate_b` replace `substrate` and
`trace_hash_equal` is added.

Shipped additions to the attested report (before `scope`): `application_keys`, an
object of the application keys and their string values, and `collapse_receipts`,
the number of re-derived collapse receipts. The text report prints the same
fields, and for an unsigned artifact a note list that names every field it does
not authenticate. `determinism_stated`, `outside` and `outside_count` are in §4.10.

### 4.7 The `scope` key

`mindc verify --json` prints a `scope` key with one of two values. It is in the
attested report (the one that carries `trace_hash_valid`) and in the unattested
report (the one that carries `"attested":false`). The text report prints the same
value on its `scope:` line:

| Value | Meaning |
|---|---|
| `whole_program` | Every call in the decoded IR body resolves to a function the body defines, a symbol the body declares `extern`, or an intrinsic row of the compiler's intrinsic table. |
| `partial` | At least one called name resolves to none of these. A std function, or a function of another project module, called by name is such a name, unless its bare name is also a row of the intrinsic table (see the list below): its body is not in the artifact. |

What the value decides:

- It relays the fact `run_verify` already computes from the decoded body,
  `ir::reach::calls_outside_body`. `partial` is that fact being true.
- A name resolves when it is the name of a function definition or an `extern`
  declaration anywhere in the body (at any nesting depth), or a row of the intrinsic
  table. Every `Instr::Call` at any depth is checked, by name. An intrinsic row counts
  whatever its determinism class: a row classed as a world read still resolves.
- The check is by the bare name that the body keeps for a call: the module qualifier
  is not in the body. Besides the `__mind_*` names, the intrinsic table lists libc and
  POSIX symbol names that the shipped std declares (for example `readdir`, `connect`,
  `fork` and `waitpid`), the loader rows `dlopen`, `dlsym`, `dlclose` and `dlerror`
  (they are in the table and std does not declare them), and the source-level name
  `byte`. A std function or a project
  function whose bare name equals one of these names resolves, although its body is not
  in the artifact, and its scope is `whole_program`. For example, `std.posix`
  `readdir(d)` called by that name gives `whole_program`; so does a project function
  `connect` called as `w.connect(p)`, while a project function `twice` called as
  `w.twice(p)` gives `partial`. `scope` does not check that the resolved name is the
  same code as the row.
- Code behind declared externs is not covered. `whole_program` says the body holds
  every call target or names it as an `extern` symbol. It says nothing about the code
  that an `extern` symbol binds to at run time.
- `scope` is not the determinism label. The label is judged by a separate rule
  (`determinism` in the same report).

Where the value comes from:

- Verify derives `scope` on every run from the decoded body. The artifact does not
  store it and verify does not read one: no `evidence_chain.*` key carries a scope,
  and the MAP epilogue is not consulted for it. Editing the MAP, or the stored
  `determinism` word, cannot change `scope`.
- `trace_hash` covers the body. Read `scope` together with `trace_hash_valid` and
  the exit status. When the body does not match its `trace_hash`, verify exits 1 and
  the report still prints the scope of the bytes it decoded.
- An unattested report has no `trace_hash`: its `scope` describes the bytes that
  were presented, and nothing anchors them.
- The report of an SSA fault (exit 1) has no `scope`. It is a fixed form of four keys
  (`artifact`, `ssa_valid`, `ssa_reason`, `attested`), printed both for a body that
  does not decode and for a body that decodes but fails the SSA or operand check. In
  the second case `verify` has computed the fact, and the report still omits it.
- The human-readable report prints `scope` on its own `scope:` line, so a reader
  who never runs `--json` still sees a `partial` report.

### 4.8 The `provenance_authenticated` key

The attested JSON report prints `provenance_authenticated` (a boolean) and
`signature` (a string). They answer two different questions:

| Key | Question it answers |
|---|---|
| `signature` | Is the embedded signature cryptographically valid? The value names the scheme when it is valid, else the failure kind (`absent`, `invalid`, `malformed`, `unsupported`, `retired (<scheme>)`). It says nothing about who signed. |
| `provenance_authenticated` | Is the signer trusted? It is `true` only when all of these hold: the signature is valid, the `trace_hash` matches the body, at least one signer key is pinned (`--signer-pubkey` or `MIND_EVIDENCE_VERIFY_PUBKEYS`), and one pinned signer owns both keys of the artifact, ML-DSA-87 and SLH-DSA (the pins of one signer are at the same place in their two lists). |

Rules:

- `run_verify` computes this verdict once, before it prints either report. The
  pinned-signer refusal (exit 1, "signer key is NOT in the trusted allowlist") uses
  the same value. So a wrong pin for one leg, or both pins of another key pair,
  gives `false` and exit 1.
- An unsigned artifact, or a signed artifact verified with no pin, gives `false`.
  Its exit status can still be 0: the field is not the verdict of the run.
- `true` is the condition under which the text report prints "verified: signature
  is valid and signer key is trusted".
- `true` does not mean that the run passed. Four checks can still fail and exit 1
  when the verdict is `true`: the determinism-label check, `--require-strict-fp`,
  `--require-deterministic`, and the loop-collapse receipt checks (forged constant,
  constant not in the body, malformed blob, non-canonical blob, unparsable layer).
  `--require-signed` cannot fail here: `true` already needs a valid signature. A
  consumer requires exit status 0, the expected `signature` scheme and its own pins,
  and uses `provenance_authenticated` only as the signer part of that verdict.
- Up to 0.10.4 the field was `true` for a valid signature when any pin was set,
  also when a signer key was not in the pinned set (that run exited 1).

### 4.9 The `signatures_without_types` key

A mic@3 body holds the name of each parameter and the value ids of a function. The
declared types of the parameters and of the result are in a type record directly after the
function: a declaration with the name `fn ` + the name of the function. Each type is in
the form that the compiler writes it (`[T]` as `&[T]`, `usize` as `u64`, the list `Vec<T>`
as `array<T>`), an alias as its target and an imported type with its module; the element
type of a tensor that is an alias of no name keeps the alias name. A missing result is not
written: the bytes of
`fn f(a: i64) { a }` and of `fn f(a: i64) -> i64 { a }` are equal.

- A compiler writes the record for each function whose signature has a type other than
  `i64`, also for a function inside of a function and for an instance of a generic.
- Where two functions have one name in one scope, neither has a record. The compiler
  written in MIND refuses such a module when one of the two has a type other than `i64`,
  and it refuses a signature that it cannot write in the same bytes.
- No compiler up to 0.10.8 writes such a record, and the body does not say which compiler
  made it. So this check states no type of a function that has no record.
- A record that does not stand directly after the function that it names, that has not one
  type for each parameter, or that holds only `i64` is refused with its name. So is one that
  is not on each function of that name with as many parameters.
- Each type text is in the form that a compiler writes, with no other blank and no other
  spelling: else `the types of \`f\` are no types: \`Vec<u64\``. The scalars are a closed
  list of words. Each other word is a name of the program, whatever its letters: `q1`,
  `u24` and `f128` can name an enum, a trait or a type that no declaration has.
- A record whose types, or whose function names with all the names around them, are larger
  than the decode budget of the file is refused: `the types of \`f\` unfold to more than the
  file can mean`.
- The v0x04 layout has the types in its own signature declarations and has no record. This
  check does not read those declarations, so it counts each such function.

Both JSON reports print `signatures_without_types`: the number of functions, at any
depth, that hold a parameter or a result value and no type record. When it is not 0, the
run without `--json` prints one line more on stderr, below the line of the well-formed
body. A run with `--json` prints that line too when the file has no evidence chain:

```
note: the types of its signatures are not in the file: 2 function(s) hold a parameter or a result value and no type record (a function with no written result can hold a result value), and this check does not say that those types are i64
```

- The key and the line change no exit status.
- A function with no written result can hold a result value: its last value. The bytes of
  `fn f() { g() }` and of `fn f() -> i64 { g() }` are equal, so both count, and
  `fn main() { print("hi"); }` counts as one function.
- The types of a function that the file calls but does not hold, such as a std function,
  are not in the file either, and the count does not include it.
- In a file of a compiler up to 0.10.8, `fn lt(a: i64, b: i64)` and
  `fn lt(a: u64, b: u64)` with one body can have one `trace_hash`, although `lt(-1, 1)`
  differs. To know the types of such a file, read the source.
- The report of an SSA fault (exit 1) has neither the key nor the line.
- `tests/mic3_unchanged_proofs.rs` compares, for the modules of this repository, the
  MLIR text made from the decoded bytes with the text made from the live module. The
  modules where they differ are named in `tests/fixtures/mic3_decoded_mlir_known.tsv`.

### 4.10 Code outside of the body

A mic@3 body holds the functions of the entry. Of a std function, or of a function of
another project module, it holds the name at the call and no code. `trace_hash` covers
the body, so it does not cover those functions: two programs that differ only in an
imported function can have the same artifact, byte by byte.

**The key.** `evidence_chain.origins` is a string with one entry `<name> <origin>` for
each function that the body calls and does not hold, does not declare `extern` and that
the compiler does not supply itself, for each call of `printI64`, `printNewline` or
`print_bytes`, because a program can define a function with that name, and one entry for
linked C files and libraries. The entries are sorted by the bytes of the name and
joined by one comma. The list holds the direct calls of the body: a function that only an
imported function calls is not in it. Without such a call the key is absent.

| Origin | Meaning |
|---|---|
| `std.<module>` | the std text that is bundled in the compiler named by `toolchain` |
| `project:<module>` | a module of the project, by its module path |
| `other:std.<module>` | a std module when the std text is not the bundled one (`MIND_STDLIB_PATH`, or a project that holds modules under `std.`) |
| `runtime` | the runtime of that compiler; only for the three print names |
| `linked:<n>` | only for the name `+native_sources`: the program links `n` C files (`native_sources`) and libraries (`bind`) |
| `unknown` | no module, or more than one, can be named |

**What the origin is worth.** The names are derived from the hashed body: `verify` refuses
a missing, additional, double, unsorted or malformed entry. The origins are not. They are a
statement of the producer, like `toolchain`, and only a signature covers them. In an
unsigned artifact anybody can write `std.sha256` beside a function of a project that has
the name `sha256`. Pin the signer (`--signer-pubkey`) when the origin matters.

**What `verify` judges.** When `toolchain` is the version and the commit of this `mindc`,
and that commit was built without changes, `verify` follows the std functions through the
std text bundled in itself. It never reads `MIND_STDLIB_PATH`. It says so in one line:

```text
note: the file does not hold the std functions that it calls (4); their bodies were judged from the std of this mindc
```

A label `deterministic` over a std function that reads the world is refused (exit 1).
Everything else is outside: a std function of another release or of a build from a changed
tree, a function of the own project, `other:`, `linked:`, `unknown`, and each name of an
artifact without the key, the three print names included. The stored label is the statement of the producer, who has the bodies of the project:
`deterministic` when each body that a call reaches, of the project and of std, was followed and is clean, and
`nondeterministic` when `other:`, `linked:`, `unknown` or a name that two bodies can have is
left. So the label of a program that calls a clean function of its own project is
`deterministic`, and `verify`, which has only the file, says `not proven`.
The text report names at most 20 of them, behind the line that attests the body:

```text
determinism:      not proven, outside: k (project:crate.helper); the producer states: deterministic
verified: IR body attested (tamper-evident) — trace_hash matches the re-emitted canonical IR
NOT covered: the bodies of 1 functions that this file calls but does not hold: k (project:crate.helper)
```

The JSON report then has `"determinism":"not_proven"`, `"determinism_stated":"deterministic"`,
`"outside"` with every entry of the list and `"outside_count"`. The exit status without a
flag does not change. `--require-strict-fp` gives exit 1 and names the first function.
`--require-deterministic` does the same, except when the origin of each listed function is
`project:MODULE`. The emitter writes that origin for a function of the project that it followed,
and the label `deterministic` only when it judged all of them. The file then passes (exit 0) with
a note that names each function:

```text
note: determinism of 1 functions of the project is the word of the producer: this file does not hold them and this mindc did not judge them again: k (project:crate.helper)
```

The report keeps `not proven`. Only a signature covers the origins, so add `--signer-pubkey` when
the producer is not you. `unknown`, `other:std.MODULE`, `linked:N`, a `std` function that this
`mindc` does not judge, and a file without origins give exit 1.

`fp_mode` stays the mode of the hashed body; the gate asks the std
functions of the own release too.
The artifact alone does not prove such a program.

**Raw memory.** When all called code was judged and a record of it reads or writes memory at
a place that is not decided ([docs/determinism.md](../determinism.md), "Raw memory"), a stated
`deterministic` is not proven either:

```text
determinism:      not proven, reads or writes memory at a place that is not decided; memory that is handed to a function is not followed; the producer states: deterministic
```

The JSON report has `"determinism":"not_proven"` and `"determinism_stated":"deterministic"`
without `"outside"`. The exit status without a flag does not change;
`--require-deterministic` gives exit 1. `mindc --emit-evidence` stores `nondeterministic` for
such a program, and that label stands.

**Memory addresses in a file without the key.** A body that can show a memory address
([docs/determinism.md](../determinism.md), "Memory addresses") under a stated `deterministic`
is refused (exit 1) when the file holds `evidence_chain.origins`. A file without the key, as
every release up to 0.10.6 writes it, keeps exit status 0: the answer is `not proven` with a
note that names the function, the JSON report has `"determinism":"not_proven"` and
`"determinism_reason":"address"`, and `--require-deterministic` gives exit 1.

**Older versions.** `mindc verify` up to 0.10.6 does not know the key and refuses an
artifact that has it, with exit 1. This is every artifact whose body calls a std or project
function. This version reads artifacts without the key.

## 5. Drawbacks

- Adding a CLI subcommand that wraps an existing library is low-risk but adds CLI
  surface area to maintain.
- The `--chain` parent-walk mode requires sibling artifacts to be present locally;
  a split-artifact deployment where substrates are on different machines needs a
  protocol for fetching siblings (not scoped here).
- Hash-equality does not prove general cross-substrate correctness for all inputs
  (§4.3); the SMT gap must be clearly communicated to auditors.

## 6. Rationale and alternatives

**Alternative: detached receipt file.** The receipt could be a separate `.receipt`
sidecar rather than embedded in the artifact. Rejected: RFC 0021 §2 and an
independent cross-review finding (2026-05-27) establish that evidence must be
inseparable from the artifact bytes. A detached file introduces desync risk.

**Alternative: external verification tool.** Shipping `mind-bench verify` (RFC 0020)
as the only public verification path. Rejected: `mind-bench` verifies *output hashes*
against a reference manifest; `mindc verify` verifies the *artifact's own embedded
evidence* without a reference database. Both are necessary; they are complementary,
not substitutes.

**Alternative: verify as part of `mindc build` output.** Automatically verify every
emitted artifact. Rejected: verification is a read-only check on the artifact, not
a build step; conflating them obscures the audit trail. The correct model is:
`mindc build --emit-evidence` emits, `mindc verify` independently re-checks.

## 7. Prior art

- SLSA / in-toto / Sigstore: detached attestations keyed by content hash. MIND's
  embedded MAP approach (RFC 0021 §2) is superior for inseparability; the `verify.*`
  block discipline mirrors in-toto's link-metadata concept.
- WASM custom-section tooling (`wasm-opt --print-custom-sections`, `wasm-tools
  parse`): per-section inspection of embedded metadata. `mindc verify` is the MIND
  equivalent.
- LLVM `opt --verify-each`: mid-pass IR integrity checks. `mindc verify` is the
  post-compilation external equivalent.
- `cosign verify` (Sigstore): CLI verifier for OCI image signatures. Same
  separation-of-concerns pattern: a dedicated verification subcommand, not a
  build-time side-effect.

## 8. Unresolved questions

1. **SMT-proven mode design.** Which SMT solver (Z3, CVC5), what fragment of the
   MLIR lowering pipeline to model, and what the resource budget is. Scoped to a
   follow-on RFC; not a gate for this RFC.
2. **Parent-walk across repos.** If two sibling artifacts live in different repos or
   registries, `--chain` needs a fetch protocol. Deferred; local artifact set is
   sufficient for CI use.
3. **Key rotation / revocation UX.** `--pubkey` accepts a PEM file; how a verifier
   discovers the correct key for an artifact produced by an older `mindc` release is
   covered by RFC 0020 §5 (per-version key archive) but not fully specified here.

## 9. Future possibilities

- **`mindc verify --symbolic`**: SMT-proven cross-substrate identity gate once a
  formal lowering model exists.
- **`mindc verify --chain` with remote fetch**: follow parent pointers across a
  content-addressed artifact registry.
- **`verify.*` block as a CI badge input**: the JSON receipt populates a
  `shields.io`-style badge on mindlang.dev (linked to RFC 0020 §12.8).
- **Governance integration**: MIND-Law DIFC `proof_chain` records the
  `trace_hash` from a `mindc verify` pass as a proof input (RFC 0016 §7 / RFC 0021
  §3.4 convergence deliverable).

## 10. Acceptance

1. `mindc verify <artifact>` exits 0 on a valid mic@3 artifact and nonzero on a
   tampered one.
2. A single flipped byte anywhere in the artifact body causes `trace_hash`
   mismatch and exit 1.
3. Signature trust — SHIPPED as `--signer-pubkey <hex>` (not `--check-sig`):
   pinning a signer key makes a valid signature REQUIRED, so an unsigned or
   signature-stripped artifact fails closed (exit 1). Without a pin, an
   internally-consistent signature passes but authenticity is not claimed.
4. Cross-substrate byte-identity — NOT a verify subflag: enforced by the
   `tests/cross_substrate_identity.rs` CI gate against pinned reference hashes,
   not `mindc verify --cross-substrate`.
5. `--json` emits a machine-readable receipt (fields per §4.6 and
   `mindc verify --help`, including `provenance_authenticated`).
6. The subcommand reuses `mic3_evidence_report` from the mic@3 evidence module.
   NOT MET as stated: `verify_evidence_chain` is the mic@2 Graph verifier and has no
   caller on the CLI path — `mindc verify` reads mic@3 and pairs `mic3_evidence_report`
   with `mic3_canonical_check`. This criterion described an intended reuse that the
   implementation never took; recorded rather than silently treated as satisfied.
   the shipped library core; no new hash or signing primitive is introduced.
7. Phase B of RFC 0016 (`mindc verify --evidence`) is satisfied by this subcommand
   landing; the two specs are consistent.
8. `mindc verify` reports `ssa_valid` (single-assignment + define-before-use over
   the mic@3 IR body) **independent of attestation**: an unattested-but-SSA-valid
   artifact reports `ssa_valid` with `attested: false` and exits 0; an SSA-faulted
   artifact exits 1 naming the violated rule and value id; an attested artifact
   reports BOTH `ssa_valid` and `trace_hash_valid`.
9. `mindc verify --json` prints `scope` (§4.7) in the attested report and in the
   unattested report: `whole_program` when every call of the decoded body resolves
   in the body or the intrinsic table, `partial` otherwise. The value is derived from
   the decoded body on every run, never read from the artifact.
10. `provenance_authenticated` (§4.8) is `true` only when the signature is valid,
   the `trace_hash` matches, and its two keys are the pinned pair of one signer. On each
   row of `tests/verify_json_provenance.rs` a non-zero exit status comes with
   `false`, and the text report and the JSON report give the same verdict.

### Shipping status (2026-06-06)

`trace_hash` verification (criteria 1, 2, 5, 6, 7) and the **SSA well-formedness
slice** (criterion 8) are SHIPPED — see `check_ssa_well_formed` in `src/ir/verify.rs`
and `run_verify` in `src/bin/mindc.rs`, exercised by `tests/verify_ssa.rs`. Full
SMT-proven verification (`--symbolic`, §4.3 / §9) remains future work; `--check-sig`
and `--cross-substrate` (criteria 3, 4) remain scoped but unimplemented in this slice.

### Shipping status, `scope` key (2026-11-19)

The `scope` key (criterion 9, §4.7) is implemented in `run_verify` in
`src/bin/mindc.rs` and exercised by `tests/verify_scope.rs`. The CHANGELOG lists it
under `[Unreleased]`.

### Shipping status, `provenance_authenticated` (2026-11-28)

Criterion 10 (§4.8) is implemented in `run_verify` in `src/bin/mindc.rs` and
exercised by `tests/verify_json_provenance.rs` (six rows, post-quantum features).
The CHANGELOG lists it under `[Unreleased]`.

## 11. References

RFC 0015 §3.1 (cross-substrate bit-identity — the property this verifier discharges);
RFC 0016 §3.2 (self-reference rule — hash computation the verifier replicates),
§6 (its Ed25519 scheme is retired; discipline reused), Phase B (verifier core now in `src/ir/compact/v2/evidence.rs`);
RFC 0020 §5 (per-version reference hash archive), §7 (receipt JSON schema, basis for
`verify.*` block);
RFC 0021 §4.4 (`mindc verify --evidence` CLI step, mind@7fc10d2 precedent),
`src/ir/compact/v3/evidence.rs::mic3_evidence_report` (shipped library core),
`src/ir/compact/v2/evidence.rs::verify_evidence_chain` (shipped verifier);
mic@2.1 §6 (signing discipline reused for mic@3; its Ed25519 scheme is retired, RFC 0016 §6).
