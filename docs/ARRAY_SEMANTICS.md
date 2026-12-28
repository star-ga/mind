<!-- Copyright 2025 STARGA Inc. Licensed under the Apache License, Version 2.0. -->

# MIND array semantics — normative architecture record

Status: **normative**. This record fixes ONE language-level array semantics for
MIND with MULTIPLE backend lowering strategies and *tested* (never assumed)
observable cross-substrate parity. It is the authoritative contract that gates
the f64-completion / array-convergence work.

Ground truth: source as of `3dd11ce8` (Slice A — const `[f64;N]` typed dense
lowering) plus the empirical three-engine probe run recorded below. Every
`EVIDENCE=` line is a source citation or a real-binary observation, not a claim
from memory. Where a surface has never been executed, this record says so and
marks the question `OPEN`, rather than guessing.

**Method note.** Behavior was captured with real exit codes — compile via
`mindc build --emit=binary`/`--backend=native` (capturing the *compiler's* exit),
then run the artifact directly (capturing the *program's* exit). No
`… | tail; $?` pipe ever stands in for a producer exit. Evaluator behavior is
from `mindc test` (tree evaluator). Probe harness: `scratchpad/arr_probe.py`.

---

## 0. Four layers — kept strictly separate

The central discipline of this record: an "array" is described at four distinct
layers, and a defect at one layer must not be excused by health at another.

| Layer | What it is | Where it lives today |
|---|---|---|
| **LANGUAGE TYPE** | what the programmer writes and the checker reasons about: `[T; N]` (fixed) and `array<T>` (dynamic) | AST `TypeAnn::Array { element, length }`; type checker |
| **CANONICAL IR TYPE** | the compiler-invariant, backend-independent, *serialized* type of an aggregate ValueId | **FRAGMENTED** — see §2. Const dense carries dtype+shape; everything else carries nothing canonical |
| **PHYSICAL ABI** | how an aggregate is passed across a call / stored in a slot: pointer vs value, descriptor shape, register vs stack | fixed: unspecified/unsupported at the call boundary (§Q8); dynamic: `[addr\|len\|cap]` opaque handle |
| **BACKEND STORAGE** | the concrete bytes a given backend emits: `tensor<Nxf64>` const, native 8-byte cells, heap vec record | MLIR `tensor<…>`; native-ELF contiguous cells; `std.vec` heap |

The **CANONICAL IR TYPE** layer is the load-bearing one for the wedge, and it is
the one that is broken. `ConstArray` and `ConstDenseTensor` are **materialization
instructions**, not the semantic definition of `[T;N]`; the MLIR `ValueKind`
table is **derived, lowering-local** metadata, not a canonical type. Neither is a
canonical IR type for aggregates. This distinction is the spine of the whole
record — see §2 and the ROOT_ARCHITECTURAL_DEFECT.

---

## 1. Canonical model — two array categories, one storage contract

| Category | Surface | `T` | `N` |
|---|---|---|---|
| **Fixed** | `[T; N]` (conceptually `Array<T,N>`) | part of the type | part of the type (compile-time) |
| **Dynamic** | `array<T>` | part of the type | runtime (`len` in the descriptor) |

`[f64; N]` is **f64-typed**. A raw `i64`/`u64` carrier is permitted only at the
storage/transport boundary; it is NEVER the canonical *semantic* representation.
`[f64;N]` is never reinterpreted as `[i64;N]` merely because both occupy 8-byte
cells. Element storage (all element dtypes): `WIDTH=64 bits` (for 64-bit dtypes)
· `STRIDE=8 bytes` · `FORMAT=IEEE-754 binary64` for f64 · `STORAGE_IDENTITY=EXACT`
(store→load preserves `+0.0`/`-0.0`=`0x8000000000000000`/normals/subnormals/`±inf`
bit-for-bit; every NaN is the canonical one, `0x7FF8000000000000`, f32 `0x7FC00000`, no
payload is kept). Transport through a generic 64-bit carrier uses `bitcast` only — never
`fptosi`/`sitofp`/decimal reparse. Reference: `2.5 = 4612811918334230528 = 0x4004000000000000`;
`-0.0 = 0x8000000000000000`.

---

## 2. Canonical IR array model — FRAGMENTED (the core finding)

There is **no single first-class aggregate type node** in canonical IR. An
aggregate ValueId's type is represented one of four incompatible ways depending
on how it was produced:

1. **`Instr::ConstArray { values: Vec<i64> }`** (`src/ir/mod.rs:462`) — i64-only
   const. Floats coerced to `0`. Carries `N` (via `values.len()`); carries no
   element dtype (implicitly i64).
2. **`Instr::ConstDenseTensor { dtype: DType, shape: Vec<ShapeDim>, data: Vec<u64> }`**
   (Slice A) — typed dense const. Carries `T` **and** `N` **canonically and on
   the mic@3 wire** (`src/ir/compact/v3/emit.rs`, dtype byte + 8-byte-LE bits).
   This is the ONLY path where an aggregate's element dtype survives
   serialization. **`TIER_B_CONST_DESIGN=KEEP`.**
3. **`std.vec` opaque handle** — the growable/mutable/dynamic surface. `vec_new`/
   `vec_push`/`vec_get`/`vec_set` are all-i64 generic `Instr::Call`s tagged
   `ARRAY_VEC_SENTINEL="vec"` (`src/eval/lower.rs:1460,1490`). The element dtype
   is **absent** from canonical IR — it exists only as an AST dispatch input
   (`is_array_surface_type`, `lower.rs:2982`), consumed at lowering time and
   discarded.
4. **MLIR `values: BTreeMap<ValueId, ValueKind::Tensor{dtype,shape}>`**
   (`src/mlir/lowering.rs`) — a per-ValueId dtype/shape map. This is **derived,
   lowering-local, and never serialized**; it is reconstructed inside one backend
   pass and does not exist in canonical IR or mic@3. It is NOT sufficient
   canonical typing: it cannot survive a wire round-trip, a different backend, or
   a fresh lowering context (which is exactly why `fn_env` inheriting a stale
   module SSA id silently untyped a const-dense load until Slice A's filter fix).

`CURRENT_CANONICAL_IR_ARRAY_MODEL=FRAGMENTED`.
`CANONICAL_DYNAMIC_ELEMENT_DTYPE=LOST`.
`MLIR_VALUE_DTYPE_TRACKING=LOWERING_LOCAL_ONLY`.

**Dtype-loss boundary (traced):** for `array<T>` / any mutable-fixed literal, `T`
is present in the AST `TypeAnn`, is read by `is_array_surface_type` at the
lowering dispatch (`lower.rs:1427`), and is then dropped when
`lower_array_surface_lit` (`lower.rs:3018`) emits opaque `vec_*` Calls. No
parallel canonical type table preserves it (grep for an IR-level
`array_elem`/`elem_dtype`/`ArrayType` table returns nothing).
→ **`DYNAMIC_ARRAY_DTYPE_FIRST_LOST_LAYER=AST_TO_IR_LOWERING`.**

---

## 3. The 20 questions — per engine, decision, gap, evidence

For each: `CURRENT_RUST_MLIR` / `CURRENT_SELFHOST` (pure-MIND native-ELF) /
`CURRENT_EVALUATOR` (tree eval) = observed reality; `CANONICAL_DECISION` = the
normative target; `GAP` = distance; `EVIDENCE` = citation/observation.

### Q1 — Semantic type of `[T; N]`
- CURRENT_RUST_MLIR = materialized as `ConstArray`/`ConstDenseTensor`/`std.vec`; **no first-class `Array<T,N>` IR node**.
- CURRENT_SELFHOST = native cells with a local dtype tag on some paths (`1d8b2d4b`/`96562008`); no canonical node.
- CURRENT_EVALUATOR = an in-memory element list; no canonical node.
- CANONICAL_DECISION = a fixed aggregate of `N` elements of scalar `T`, with `T` and `N` carried as a canonical compiler invariant (not re-derived per instruction/backend).
- GAP = the semantic type exists only implicitly and inconsistently (§2).
- EVIDENCE = `src/ir/mod.rs:462`; `src/eval/lower.rs:2982,3018`.

### Q2 — Where element type `T` is stored
- CURRENT_RUST_MLIR = const dense: `ConstDenseTensor.dtype` (canonical + wire). MLIR also mirrors it lowering-locally in `ValueKind::Tensor`. Dynamic/mutable: **nowhere canonical**.
- CURRENT_SELFHOST = native emitter local tag on supported fixed paths; not canonical.
- CURRENT_EVALUATOR = runtime value tag only.
- CANONICAL_DECISION = `T` lives once in the canonical aggregate type for ALL categories, and survives serialization/replay.
- GAP = present only for const dense; missing for dynamic/mutable.
- EVIDENCE = `src/ir/compact/v3/emit.rs` (dtype byte); §2.4 (ValueKind local).

### Q3 — Where length `N` is stored

The checker rejects an explicit `[T; N]` binding whose array literal has a different number of elements (diagnostic `E2001`). This applies to `let` and `const` bindings at module level and inside functions, branches, and loops. Parentheses around a literal do not suppress the check; nested fixed-array literals are checked against each declared extent. Nonliteral initializers are outside this literal-cardinality check. Regression: `tests/fixed_array_binding_lengths.rs`.

- CURRENT_RUST_MLIR = const: `ConstDenseTensor.shape` / `ConstArray.values.len()`. Dynamic: runtime `len` in `[addr|len|cap]`.
- CURRENT_SELFHOST = const cells: static count; dynamic length **not preserved across calls** (`e0a1dcc1` limitation).
- CURRENT_EVALUATOR = element-list length.
- CANONICAL_DECISION = fixed `N` from the type (compile-time); dynamic `N` from the descriptor `len`.
- GAP = fixed mutable `N` has no canonical home yet (§Q19); native dynamic `N` not call-stable.
- EVIDENCE = `e0a1dcc1` note; §2.

### Q4 — `array<T>` semantically
- CURRENT_RUST_MLIR / CURRENT_SELFHOST / CURRENT_EVALUATOR = a dynamic growable sequence, physically `std.vec`.
- CANONICAL_DECISION = dynamic growable sequence of `T`, `T` explicit in canonical IR.
- GAP = `T` is not in canonical IR (§2.3).
- EVIDENCE = `ARRAY_VEC_SENTINEL`, `lower.rs:1460,1490`.

### Q5 — Where dynamic `T` is stored
- CURRENT_RUST_MLIR = **nowhere canonical**; `vec_*` are all-i64.
- CURRENT_SELFHOST = n/a (native bridge fail-closes on typed dynamic f64).
- CURRENT_EVALUATOR = runtime value tag only.
- CANONICAL_DECISION = `TIER_A_DTYPE_IN_CANONICAL_IR` — a dtype-aware canonical dynamic-array representation (typed ops OR a canonical `ValueId → ArrayType{elem_dtype,size_kind}` table). Physical i64 slots are fine; a *semantic* i64 array is not.
- GAP = total for the dynamic path.
- EVIDENCE = §2.3; probe `dyn_array_f64` COMPILE_FAIL (parse), `dyn_array_i64` works.

### Q6 — `array<T>` runtime representation
- ALL = `[addr | len | cap]` heap record (`std.vec`).
- CANONICAL_DECISION = keep the descriptor; add the canonical element dtype above it.
- GAP = dtype only.
- EVIDENCE = std.vec; `lower.rs`.

### Q7 — Fixed-array runtime representation
- CURRENT_RUST_MLIR = const: `arith.constant dense<…> : tensor<Nxf64>` (Tier B). Mutable/local literal: routed to the **untyped std.vec heap** (float non-const → not extractable → surface lit).
- CURRENT_SELFHOST = contiguous 8-byte IEEE-754 cells (`1d8b2d4b`, `96562008`).
- CURRENT_EVALUATOR = element list.
- CANONICAL_DECISION = contiguous typed 8-byte cells; const may stay the dense-tensor constant.
- GAP = mutable/local fixed `[f64;N]` has no typed backing (falls to vec).
- EVIDENCE = probe "missing type information … array load base" (mutable/local `[f64;N]` falls to the untyped std.vec heap); §2.

### Q8 — Fixed-array call ABI — **PARTIAL**
- CURRENT_RUST_MLIR = fixed-array arguments lower and run for scalar elements and record elements on the supported parameter path. In particular, `tests/aggregate_const_run.rs` executes a `[Pair; 2]` literal across a call boundary and reads the second record. A declared `[Item; N]` record-array return can now be indexed through a call and read by field; scalar/unknown return shapes still refuse, and a struct-owned fixed array of records still refuses with E6009 during shared emission. The f64 call boundary remains unverified here.
- CURRENT_SELFHOST = **UNSUPPORTED**. `fixed_arg_i64`/`fixed_arg_f64` COMPILE_FAIL "unsupported construct".
- CURRENT_EVALUATOR = field mutation through a record array is explicitly
  unsupported; no full aggregate call parity is claimed.
- CANONICAL_DECISION = pass by fixed value aggregate; `N` is known from the callee signature / monomorphized instance. Do not add a fat pointer solely to carry `N`.
- GAP = self-host remains unsupported; Rust/MLIR f64 call parity is unverified.
- EVIDENCE = `tests/aggregate_const_run.rs` executes `[Pair;2]` across a call boundary and reads the second record; the historical `fixed_arg_f64` probe remains the open comparison.

### Q9 — Dynamic-array call ABI
- CURRENT_RUST_MLIR = the `[addr|len|cap]` descriptor passed as an opaque i64 handle; `len` survives via the descriptor.
- CURRENT_SELFHOST = native dynamic length not call-stable (`e0a1dcc1`).
- CURRENT_EVALUATOR = value passed directly.
- CANONICAL_DECISION = descriptor handle carrying `len`; element dtype from the canonical type.
- GAP = dtype absent; native `len` not call-stable.
- GROWTH = `vec_push` grows the record in place and returns the same handle, so an alias taken before a push reads the grown array (`tests/array_alias_push_run.rs`); the old buffer is freed after the copy (`tests/runtime_growth_buffer_run.rs`). An address from `vec_addr`, or from any other function that gives the address of a buffer, is valid only until the next operation that can grow or free that buffer. No compiler check marks a kept raw address yet: this rule is the only guard. Ownership of a record: a record with a capacity above 0 owns a buffer of the runtime allocator (`__mind_alloc`), and its next growth frees that buffer. A record with a capacity of 0 owns no buffer: a growth copies no element from it, frees nothing and takes a new buffer of 4 slots; the length does not change (`vec_new` makes such a record, with a length of 0). A record that a program builds by hand over other memory (an interior address, a static or a generation-checked buffer) is raw memory code outside this contract. When a `region` block tracks the old buffer (a record built over a region allocation), a growth gives the new buffer to the region: the region frees the new buffer at the exit, and the old buffer is freed at the growth. The `vec_push` of `std/vec.mind` returns a new record that shares the buffer.
- STRINGS_AND_MAPS = `string_push_byte`, `string_push_str`, `string_push_i64` and `map_insert` change the record in place and return the same handle, so every name of the record sees the change (`tests/container_records_run.rs`). `map_insert` of a key that is there replaces its value and keeps its place. A map and a set keep the order of the first insert of each key; `m.remove(k)` keeps the order of the others, and its cost is that of the pairs behind the key. The time of `m.insert(k, v)`, `m.get(k)`, `m.get_or(k, d)` and `m.contains_key(k)` does not grow with the map. A text key is compared by its bytes and belongs to the map: a later change of the text that was inserted, or of one that the map gave out, changes no key. A read gives the declared type of the value from any map expression, also for `f64` and `f32`; a key, a value or a set of another type is E2001. `keys()`, `values()`, `union`, `intersection` and `difference` give a new collection in the order of the receiver; `values()` of a map with float values is refused. `for k in m` counts the pairs once, at its start: do not remove a key of `m` inside of the loop, because the loop can pass over a pair, and a read behind the last pair ends the program with the exit status 77. `mindc test` and the native back end refuse a map (`tests/map_table_run.rs`, `tests/map_methods_run.rs`). The slice functions copy. Each evaluation of a String literal is a new record where a change can reach it. A push changes the text itself, the result is the same text; `string_slice` gives a copy: on a `base` of `"a"`, after `let same = string_push_byte(base, 98)`, `let copy = string_slice(base, 0, string_len(base))` and `string_push_byte(copy, 99)`, `base` and `same` are `"ab"` and `copy` is `"abc"` (`string_len(base) * 10 + string_len(copy)` is 23). `mindc check` warns (`push_alias`) where the old name is read beside the new one (`tests/push_result_name_run.rs`). A growth takes a new buffer and copies; the push functions of the runtime library do not free the old buffer (known limit), only a buffer that a `region` block tracks is freed, at the region exit.
- EVIDENCE = §Q6; `e0a1dcc1`.

**Rule for a program that pushes.** The result of `vec_push(v, x)` can be the same list as `v`, so
`let w = vec_push(v, x)` can give one list two names. Keep one name: assign the result back to the
name that you pushed onto, and read that name only. `mindc check` warns (`push_alias`) where the old
name is read beside the new one. This program builds with the MLIR back end and prints `2` and `4`:

```mind mlir
fn main() -> i64 {
    let mut v: array<i64> = [3];
    v = vec_push(v, 4);
    print(v.len());
    print(v[1]);
    return 0;
}
```

The native back end refuses the program, and `mindc test` does not run `vec_push` yet. With `v.push(4);` in the place of the assignment the native back end builds it: it takes `array<i64>` as a local, a parameter and a result, with a literal, `array<i64>.new()`, `push`, `pop`, `len`, `get`, `set`, `v[i]`, `v[i] = x` and `for x in v`, and an index outside of the list ends the program with the exit status 77, as in Q11. A list with another element type is refused by name.

### Q10 — Ownership / aliasing — **empirical**
- CURRENT_RUST_MLIR = a fixed-array assignment copies the container while preserving the identity of record elements. The measured discriminators are: mutating a copied `[Item; 1]` element through a record function is visible through the original (`99`); mutating a scalar fixed-array field through a copied `Bag` is visible through the owner (`5`); replacing the copied container's record element leaves the original unchanged (`42`); left-to-right record-call evaluation remains `1212`.
- A list (`array<T>` or `Vec<T>`) at a place of the type `[T; N]` gives a copy of its elements, at a `let`, an assignment, an argument and a result: `let b: [i64; 2] = a;` binds a value of its own, and a later store in `a` or in `b` is not seen through the other name. A record in the list stays the same record. A list of another length than `N` stops the program at that place with exit status 77. The name is a value from then on: a second name (`let c = b;`, the value of a block, of a branch or of an arm, the name of an arm), a new list, an element, a field and a payload take a copy too. A method, an index, a `for` and a function with a parameter `array<T>` read the list of the name itself, so a function that stores in such a parameter changes the name. A copy takes the memory of a new list. The tables `fixed_copies.txt`, `fixed_names.txt` and `second_names.txt` in `tests/fixtures/program_rows/` hold the cases.
- CURRENT_SELFHOST = not measured by this record; the native target remains a separate, review-only implementation with no promoted parity claim.
- CURRENT_EVALUATOR = field mutation is explicitly unsupported; the evaluator must not be described as implementing this identity contract.
- CANONICAL_DECISION = **record-identity-preserving container copy**. Fixed arrays are value containers: replacing an element in a copied container does not change the original container. Record elements are identity-bearing values, so copying a container copies record references; a field mutation through either copy is visible through the other. No recursive deep copy is implied. This contract is expressed through value results and never exposes an address as an integer, hash, or serialized field.
- GAP = the contract is fixed, but implementation coverage is partial: Rust/MLIR has the measured local, parameter, and declared record-array return read cases; struct-owned record arrays refuse with E6009, the evaluator rejects field mutation, and native parity is not established.
- EVIDENCE = `tests/aggregate_const_run.rs` (`record_alias_identity` → 99, `bag_alias_identity` → 5, `array_container_copy` → 42, `dynamic_evaluation_order` → 1212); the test executes a real shared artifact and retains the existing repeated-artifact identity check.

### Q11 — Runtime OOB — **THREE-way fork (confirmed)**
- CURRENT_RUST_MLIR = **TRAP** `_exit(77)` — aligned with the native backend by `80cb1f73` ("array OOB is a deterministic bounds trap, not a clamp"), which removed the `arith.maxsi`/`minsi` clamp to `[0, len-1]`. Probe: `a[-1]`→77; `a[5]`→77; in-bounds unchanged. (Until 2026-09-01 this line still described the removed clamp, and `tests/array_load_bounds_and_dtype.rs` still asserted it — the test was quarantined and had never run.)
- CURRENT_SELFHOST = **TRAP** `_exit(77)`. Probe: `a[-1]`→77; `a[5]`→77; `a[2]` in-bounds→30 (`e0a1dcc1`).
- CURRENT_EVALUATOR = **HARD ERROR**: "unsupported: array index -1 out of bounds (len 3)".
- CANONICAL_DECISION = **`ARRAY_OOB_CONTRACT=DETERMINISTIC_BOUNDS_TRAP`**. Remove the MLIR clamp; every runtime OOB is a deterministic trap. Compile-provable OOB may fail at compile time. `_exit(77)` is the current native *ABI* for the observable trap in differential tests — NOT the eternal language semantics (a future version may surface a typed panic/Result).
- GAP = the evaluator still HARD ERRORs where both compiled backends trap; MLIR and native now agree (trap), so the three-way fork is down to a two-way one between the interpreter and the compiled substrates.
- EVIDENCE = probes `oob_neg`/`oob_high`/`oob_inbounds`; clamp `lowering.rs:4534-4556`; native `e0a1dcc1`; evaluator error text.

### Q12 — Compile-time-provable OOB
- CURRENT = not systematically diagnosed at check for constant indices.
- CANONICAL_DECISION = may fail at compile time (allowed, not required for v1).
- GAP = optional; low priority.
- EVIDENCE = —.

### Q13 — Canonical IR node inventory
- CURRENT = `ConstArray`, `ConstDenseTensor`, `ArrayLoad`, `IndexAssign`, plus `std.vec` `Call`s.
- CANONICAL_DECISION = add a dtype-aware dynamic-array representation (typed ops OR a canonical typed-value table) — whichever yields the cleaner single invariant. Specify the invariant BEFORE choosing the encoding (§4).
- GAP = no canonical aggregate type; no typed dynamic ops.
- EVIDENCE = §2.

### Q14 — mic@3 wire
- CURRENT = `ConstDenseTensor` serializes dtype byte + fixed 8-byte-LE bits; `ConstArray` serializes i64 values; `vec_*` are generic `Call`s (no dtype on the wire).
- CANONICAL_DECISION = a typed dynamic array that needs canonical replay MUST encode its dtype (versioned, additive). Decided by semantic necessity, not fear of a byte change; any wire change re-proves the emit→parse→emit fixed point + keystone + oracle-parity + a version bump.
- GAP = dynamic dtype unrepresented on the wire.
- EVIDENCE = `src/ir/compact/v3/emit.rs`; §2.3.

### Q15 — Derived (non-canonical) lowering metadata
- CURRENT = MLIR `ValueKind` per-ValueId table; `const_dense_defs` (name→dense blob, **not** serialized — the node carries the bits).
- CANONICAL_DECISION = derived metadata stays derived; it must never be the sole home of element type (that is the §2 defect).
- GAP = today it is the sole home for many paths.
- EVIDENCE = `src/mlir/lowering.rs` ValueKind; `const_dense_defs` (Slice A).

### Q16 — Backend-only concerns
- CURRENT = MLIR `tensor<Nxf64>` typing + `tensor.extract`; native cell layout + `movsd`/native f64 load-store selection.
- CANONICAL_DECISION = legitimately backend-local; must be driven by the canonical aggregate type, not re-inferred.
- GAP = re-inference today (ValueKind reconstruction).
- EVIDENCE = `tensor.extract` `lowering.rs:4557-4564`.

### Q17 — Exact float bits
- CURRENT = canonical `ConstDenseTensor.data: Vec<u64>` (raw IEEE-754). Render reconstructs a host float + decimal text (`render_dense_elem`/`float_text`); a NaN is the canonical one in hexadecimal and `f32::from_bits(bits) as f64` is numeric widening, not bit transport.
- CANONICAL_DECISION = one shared bit-exact codec: raw IEEE bits → MLIR hex float literal, no host numeric conversion (step I).
- GAP = decimal render path on the const surface.
- EVIDENCE = `render_dense_elem`/`float_text`; #305 (sub-EPSILON destroyed).

### Q18 — Const arrays
- CURRENT = `ConstDenseTensor` (f64/f32) / `ConstArray` (literal i64). Struct-valued and computed i64-ABI constants are materialized at each use as a zero fixed aggregate plus ordered `ArrayStore` incarnations; no element is coerced to zero.
- CANONICAL_DECISION = **`TIER_B_CONST_DESIGN=KEEP`**, frozen at `3dd11ce8`.
- GAP = none for the Rust/MLIR const surfaces above; self-host struct-array parity remains tracked separately.
- EVIDENCE = `tests/const_f64_array_run.rs` (dlopen exec, exact bits incl. `-0.0` + dynamic index); `tests/aggregate_const_run.rs` (struct constant, nested struct array, signed scalar control, declared-after-use, repeated artifact identity).

### Q19 — Mutable arrays
- CURRENT_RUST_MLIR = `let mut a:[T;N]; a[i]=v` on a plain fixed `[T;N]` / const-literal `tensor<T[N]>` receiver **WORKS straight-line AND inside a LOOP body** (`for` / `while`, including nested). It lowers to `Instr::ArrayStore` (value-semantic — `tensor.insert` yields a FRESH aggregate incarnation); the fn-body statement dispatch rebinds the receiver name to that fresh id for straight-line writes, and the F2 region-exit machinery threads it across loop iterations — the mutated `[T;N]` becomes a value-semantic `tensor<NxT>` loop iter-arg (typed header/body/`^while_after` block-args), so every post-loop read observes every write (verified by `tests/array_store_run.rs`: `a[0]=9;return a[0]`→9, two-write→90, `tensor` literal→9, sibling→2, `for k in 0..3 {a[k]=k*10}`→20, `while` fill→7, nested for-in-for→6; and the post-bufferization LLVM IR carries NO per-iteration malloc/memcpy — the tensor iter-arg is a self-cycling memref-descriptor phi, so cross-substrate byte-identity holds). Inside a BRANCH body (`if`/`else`, including different indices per branch) it **also WORKS**: the mutated `[T;N]` is threaded as a value-semantic `tensor<NxT>` `^if_after` merge block-arg (the then/else edge carries the stored incarnation, the untouched edge the pre-if tensor), so a post-if read sees the taken branch's write and the not-taken path preserves the original (verified: `if T {a[0]=9} return a[0]`→9, sibling→2, `if F {a[0]=9}`→1, `if/else` both-store→taken edge, different-index→per-element; post-bufferize `memref.alloc`/`memref.copy` count matches the loop baseline = one-time materialisation, NO per-branch copy). `a[i]=v` now works straight-line, in a loop and in a branch. In a branch or a loop of a `region`, at every depth, it works for an array that the region declares; for a store that stands directly in the region, for an array from outside the region that later code may read, and in a block that gives a value, it is refused with E6009 at the store. Working mutable receivers (`array<T>` → `vec_set`, `bytes[N]` → `__mind_store_i8`) and all reads are unaffected. The **silent store-drop is eliminated** for a fixed-aggregate `a[i]=v`: a store that no later read can see is refused.
- CURRENT_SELFHOST = typed `[T;N]` + mutable writes on supported fixed paths (`96562008`), fail-closed elsewhere. main.mind self-uses zero surface `a[i]=v` (raw `__mind_store_i64` ABI), so `ArrayStore` is inert during self-compile — keystone byte-identical.
- CURRENT_EVALUATOR = OPEN.
- CANONICAL_DECISION = typed contiguous 8-byte cells; loads/stores via typed IR lowering to native memory ops. Un-drop IndexAssign — **DONE and COMPLETE: the real value-semantic store path (`Instr::ArrayStore` → `tensor.insert` + name rebind) is LANDED for straight-line, LOOP, AND BRANCH writes** (the design-reviewed Option A+: the aggregate is a value-semantic typed `tensor<NxT>` threaded through both the `While` loop-carried machinery — `IndexAssign` body arm + `record_loop_mut`, typed header/body/`^while_after` iter-args — and the `Instr::If` merge machinery — then/else `IndexAssign` arms + `record_then_write`/`record_else_write`, typed `^if_after` merge block-arg via `mlir_type`; the not-taken edge carries the pre-if tensor). The only remaining follow-on is `value_types` aggregate-type-invariant population for the fresh `dst` (see Step D, an internal-invariant hardening; the runtime behaviour is already correct + wedge-safe).
- GAP = NONE for a fixed-aggregate `a[i]=v` in statement position (straight-line / loop / branch all correct). A non-bare-Ident receiver (e.g. `f()[i]=v`) or a pure expression-position store still fails-closed by design (no silent-wrong).
- EVIDENCE = `Instr::ArrayStore` in `src/ir/mod.rs`; MLIR `tensor.insert` lowering + `loop_carry_mlir_type` / `mlir_type` block-arg typing in `src/mlir/lowering.rs`; emit + rebind at the fn-body `IndexAssign` statement dispatch, the `While`-body arm (`record_loop_mut`), AND the then/else `Instr::If` branch arms (`record_then_write`/`record_else_write`) in `src/eval/lower.rs`. Tests: `tests/array_store_run.rs` (straight-line + loop + branch all RUN correct), `tests/mic3_array_store_roundtrip.rs` (0x2B wire fixed point), `tests/cross_substrate_identity/array-store-loop/` (loop-carry byte-identity canary avx2==neon, no per-iteration copy).
- **`SILENT_STORE_DROP` = ELIMINATED** for a fixed-aggregate `a[i]=v` — every statement position (straight-line / loop / branch) stores correctly with the byte-identity wedge intact; genuinely-unsupported receiver shapes fail-closed, never silent-wrong.

### Q20 — Self-host / evaluator parity
- CURRENT_SELFHOST = native-ELF implements f64 arrays on several fixed surfaces (`1d8b2d4b` literals/indexed-reads/variable-index/arith/`.len()`/exact cells; `96562008` typed `[T;N]`+mutable+fail-closed; `71ecc358` float tensor strict L→R reduction) but diverges on OOB (trap vs clamp), aliasing (unsupported), and fixed-array args (unsupported).
- CURRENT_EVALUATOR = diverges on OOB (hard error).
- CANONICAL_DECISION = observable parity is REQUIRED on every overlapping supported surface; report the exact boundary — a gap is `DEFERRED_WITH_ISSUE`, never a fake `PASS`. Never infer parity from one backend.
- GAP = OOB + aliasing + call-ABI diverge across all three engines (§Q8/Q10/Q11).
- EVIDENCE = the probe matrix (§Audit F).

---

## 4. Invariant, specified BEFORE any encoding

The canonical-IR repair MUST satisfy this invariant, and the invariant is fixed
here before the encoding is chosen:

> **AGGREGATE-TYPE INVARIANT.** Every canonical ValueId that denotes an aggregate
> carries an `ArrayType { elem_dtype: DType, size: Fixed(N) | Dynamic }` that is
> (a) set at AST→IR lowering, (b) never reconstructed by a backend, (c) preserved
> byte-for-byte across mic@3 emit→parse→emit, and (d) identical across all
> backends. No aggregate ValueId may reach a backend without it.

Encoding is chosen to satisfy the invariant, not vice versa. Two admissible
encodings (pick the one that yields the single cleanest invariant, then commit):

- **(E1) canonical typed-value table** — `IRModule.value_types: BTreeMap<ValueId,
  ArrayType>`, serialized in mic@3 (versioned, additive). Element dtype carried
  ONCE per ValueId, not per op.
- **(E2) typed aggregate ops** — dtype-parameterized array/vec ops
  (`array_new<T>`, `array_get<T>`, …) replacing the sentinel `vec_*` Calls.

The arch test both must pass: adding `f32`/`f16`/`bf16`/`complex64` later must NOT
require another forest of `if dtype == …` patches across parser/lowering/MLIR/
runtime. If it would, the encoding is insufficient. `TIER_A_DTYPE_IN_CANONICAL_IR
=PASS` is a precondition for ANY typed dynamic-array lowering.

---

## 5. Audits A–H

- **A. Fixed vs dynamic.** Two categories, cleanly separated at the LANGUAGE
  layer (`[T;N]` vs `array<T>`); catastrophically merged at the CANONICAL IR
  layer (both collapse toward untyped carriers except const dense). §1, §2.
- **B. Record identity and container copy.** The canonical contract is a
  value-container copy that preserves record identity: element replacement is
  isolated, while record-field mutation is shared. Rust/MLIR executes the
  measured discriminators in §Q10; evaluator field mutation is unsupported and
  native parity is not claimed. §Q10.
- **C. Fixed-array call-boundary bounds.** The boundary is **PARTIAL**: the
  `[Pair; 2]` parameter/literal call and a declared `[Item; 2]` record-array
  return indexed by field in `tests/aggregate_const_run.rs` lower and run,
  while struct-owned record arrays refuse with E6009. `N` survives on the
  supported callee-signature path; unsupported aggregate shapes are explicit
  refusals rather than a claim of full coverage.
  §Q8.
- **D. Dynamic dtype-loss point.** `DYNAMIC_ARRAY_DTYPE_FIRST_LOST_LAYER=
  AST_TO_IR_LOWERING`: `T` is consumed by `is_array_surface_type` at the dispatch
  and never written to canonical IR; no parallel type table preserves it. §2.
- **E. Const/mutable relationship.** Const `[f64;N]` is healthy and frozen (Tier
  B, exact wire bits). Mutable/local `[f64;N]` is unrelated in the code: it falls
  to the untyped std.vec heap and (for the generic receiver) silently drops
  stores. The two share no typed backing today. §Q7, §Q18, §Q19.
- **F. OOB fork.** THREE-way confirmed: CLAMP (Rust/MLIR) / TRAP-77 (native) /
  HARD-ERROR (evaluator). Decision = DETERMINISTIC_BOUNDS_TRAP; kill the clamp.
  §Q11. Probe matrix:

  | case (len 3) | RUST_MLIR | NATIVE | EVALUATOR |
  |---|---|---|---|
  | `a[-1]` | 10 (→a[0], clamp) | exit 77 (trap) | error "index -1 out of bounds" |
  | `a[5]`  | 30 (→a[len-1], clamp) | exit 77 (trap) | — |
  | `a[2]`  | 30 | 30 | — |

- **G. Bit storage.** Const dense stores raw IEEE-754 `Vec<u64>` exactly; the
  render step reconstructs decimal (a NaN is the canonical one) — replace with a bit-exact
  codec. Mutable/dynamic have no bit-exact typed storage yet. §Q17.
- **H. mic@3.** Const dense carries dtype+bits on the wire (no change needed).
  Dynamic dtype is absent from the wire; adding it is additive+versioned when a
  typed dynamic array needs canonical replay. §Q14.

---

## 6. Performance & SOTA-generalization contracts

Typed IR stays typed; the backend emits native `load f64`/`store f64`/`movsd`
where equivalent — zero avoidable representation conversions, no boxing for
statically known fixed arrays, no runtime dtype lookup for statically typed
arrays, no redundant bitcasts. A compile-time-proven-in-range index elides the
bounds check. `CRITERION_MAX_REGRESSION=10%`, target ~0%. Generalization: the
aggregate layer is parameterized by (element dtype, layout), carried once — not
"i64 arrays + f64 exceptions".

---

## 7. Tokens

```
CURRENT_CANONICAL_IR_ARRAY_MODEL=FRAGMENTED
CANONICAL_DYNAMIC_ELEMENT_DTYPE=LOST
DYNAMIC_ARRAY_DTYPE_FIRST_LOST_LAYER=AST_TO_IR_LOWERING
MLIR_VALUE_DTYPE_TRACKING=LOWERING_LOCAL_ONLY
FIXED_ARRAY_ALIASING=CONTAINER_COPY_PRESERVES_RECORD_IDENTITY
FIXED_ARRAY_ALIASING_RUST_MLIR=MEASURED_LOCAL_AND_SUPPORTED_CALL_CASES
FIXED_ARRAY_ALIASING_EVALUATOR=FIELD_MUTATION_UNSUPPORTED
FIXED_ARRAY_ALIASING_NATIVE=PARITY_UNCLAIMED
FIXED_ARRAY_CALL_ABI=PARTIAL_[Pair;2]_AND_RETURNED_RECORD_ARRAY_READS_SUPPORTED_BAG_RECORD_FIELDS_E6009
ARRAY_OOB_SEMANTIC_FORK=CONFIRMED_THREE_WAY
ARRAY_OOB_CONTRACT=DETERMINISTIC_BOUNDS_TRAP
SILENT_STORE_DROP_TARGET=IMPOSSIBLE_OR_FAIL_CLOSED
TIER_B_CONST_DESIGN=KEEP
TIER_A_DTYPE_IN_CANONICAL_IR=REQUIRED_PRECONDITION
AGGREGATE_TYPE_INVARIANT=SPECIFIED (E1|E2 pending)

STEP_B_ARCHITECTURE_RECORD=PASS
ARCHITECTURE_GENERALIZES_BEYOND_F64=PASS
FOUR_LAYERS_SEPARATED=PASS
EVERY_SURFACE_HAS_EVIDENCE=PASS
NO_IMPLEMENTATION_CHANGE_IN_STEP_B=PASS
```

---

## 8. ROOT_ARCHITECTURAL_DEFECT

**The aggregate element type is represented inconsistently across paths, and the
canonical IR has no single home for it.** Type information survives *too far* in
some paths (const dense carries dtype+shape all the way to mic@3; the MLIR
ValueKind table re-derives dtype inside one backend) and disappears *too early* in
others (dynamic `array<T>` and mutable/local `[T;N]` collapse to an opaque,
untyped carrier — `std.vec` i64 handles — at AST→IR lowering, before canonical IR
even exists). Because there is no canonical aggregate type, every downstream
concern is forced to re-invent or fake one: backends re-infer it (ValueKind), the
call boundary can't type an array param (so fixed-array args don't lower at all),
OOB forks three ways because no shared contract is anchored to a shared type, and
mutable stores silently drop because the generic receiver has no typed store path.
The fragmentation IS the defect; f64 is merely the surface that exposed it.

## 9. TARGET_REPAIR

**Make the aggregate type a canonical compiler invariant, while allowing distinct
physical lowerings per backend.** Introduce `ArrayType{elem_dtype, size:
Fixed(N)|Dynamic}` on every aggregate ValueId (§4 invariant), set once at AST→IR
lowering, preserved through mic@3 (additive/versioned), identical across all
backends, and never reconstructed by a backend. Keep Tier B (const dense) as the
const materialization of that type. Route dynamic `array<T>` and mutable `[T;N]`
through the SAME canonical type with their own physical lowerings (heap descriptor
/ typed cells) — never through an untyped i64 carrier at the semantic layer.
Anchor ONE OOB contract (deterministic trap), ONE aliasing contract, and ONE
call ABI to that shared type, and gate every backend against a merge-blocking
differential-execution test so a fork like the OOB three-way divergence can never
recur. This satisfies the SOTA generalization test: a new dtype adds a `DType`
variant and its physical lowering, not a forest of special cases.

---

## 10. Implementation order (unchanged from Slice A; B complete)

A ✅ const `[f64;N]` Tier B (`3dd11ce8`). **B ✅ this record.** C OOB
clamp→deterministic trap (+ differential low/high/empty controls; remove the MLIR
clamp `lowering.rs:4534-4556`). D dtype-aware canonical dynamic-array IR (the §4
invariant; never the dtype-blind vec path). E early backend differential-execution
gate (merge-blocking). F mutable/local f64 on the typed IR (un-drop IndexAssign).
G dynamic indexed load/store. H function ABI / cross-module / return (implement
the remaining fixed-array call shape (struct-owned record arrays, which still
refuse today). I exact float-literal
codec (before the NaN/Inf battery). J full bit-exact battery. K self-host +
evaluator parity. L tensor consistency. M regression/keystone/mic3/criterion. N a
flattened-matrix numerical-research canary.
