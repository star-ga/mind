# Roadmap entries of 2026-12-01: layout, numbers and checked claims

This file extends [`docs/roadmap.md`](../roadmap.md) with the entries below.

Status: Proposed; implementation and validation pending.

Documentation only. This file adds no code. No performance claim. Existing priorities, release gates and maintainer approval gates do not change. The compiler independence program keeps priority over each entry.

Shared acceptance: each entry has a benchmark program written for this roadmap, with a seeded input and one SHA-256 of its result bytes. The base is the same program in the handle form of today. The target is the strongest row of the same program in other compiled languages on the same pinned host. The report shows wins and losses. A hand-written control sets each threshold before implementation. The result hash is the same SHA-256 on CPU, GPU, TPU and NPU. A substrate with no run record counts as unverified. A changed result byte fails the check. No address and no clock value enters a hash.

Scope limit: tensor elements and device buffers keep fixed strides and alignment. No entry changes the struct layout or the mic@3 format.

## Compact layout, scope allocation and checked claims (2026-12-01)

Status: Proposed; implementation and validation pending.

Based on recent research. The shared acceptance and the scope limit at the top of this file apply.

### Packed record log in the standard library (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.6.

Owned work: a standard-library module in MIND. It holds an append-only byte log inside a fixed-extent arena. Each record has one tag byte and a payload of its own size. Fields are little-endian integers of 8, 16, 32 and 64 bits and minimal ULEB128 integers for lengths. Fields are also f32 and f64 bit patterns and byte runs. A record has no padding, and unused bytes are zero. The writer builds each record at its final place. A nested record reserves a fixed length field and patches it. A cursor reads forward, and an offset table gives access by index. The format has its own magic value and version. It is not the mic@3 format.

Acceptance: the record log bench shows a measured gain in time and in peak memory against the handle form, with zero allocations for each record. A tree bench in parent-first order uses fewer bytes for each node than the index form. The log bytes have the same SHA-256 on CPU, GPU, TPU and NPU. Bare-metal targets keep a fixed extent (RFC 0018).

### Mark, rewind and in-place growth for arenas (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.6.

Owned work: three functions in the arena module. A mark reads the arena offset. A rewind restores it, so a scope frees its memory with one store. The top block grows in place with no copy. The extent stays fixed. Each arena start has a fixed offset for its arena index. A large arena asks the operating system for large pages. Neither changes a result.

Acceptance: a tree bench that builds and drops, and the allocator growth benches. A grow of the top block copies zero bytes. The peak memory of N rounds is equal to the peak of one round. The offsets and the results have the same SHA-256 on CPU, GPU, TPU and NPU.

### 32-bit pool links (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.7.

Owned work: a link field for the packed log, in two forms. An optional link is a pool index plus one, and zero is null. A link with no null form is a plain index with a sentinel node. The schema declares the width, so each value has one encoding. The node bytes do not depend on the load address. The module fixes the reuse order of freed slots. A pool with free keeps the generation check of RFC 0010.

Acceptance: a cache bench with links that change at each hit, and a graph walk bench. The time is at or below the 64-bit index form, and the link fields use half the bytes. The node bytes have the same SHA-256 on CPU, GPU, TPU and NPU, at each load address.

### Verified in-place image load (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.7.

Owned work: a standard-library check for a packed image. One pass checks the framing, each tag, each length, each link and each index. After a pass, the program reads the image in place with no copy. A bad image gives a refusal code and no partial result. The check proves structure only. Hashing and signed (opt-in) evidence stay with the evidence chain (RFC 0016).

Acceptance: an image load bench with zero allocations at load. A negative corpus in which the check refuses each malformed class, and mutants of the check that the tests kill. The image has the same SHA-256 on CPU, GPU, TPU and NPU.

### Compiler-checked claims report (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.7 for the report. The source mark follows the first check-removal stage of MOC-13.

Owned work: a report that lists, for each function of a native image, the bounds checks that remain. Later, a source mark on a function. The build refuses a marked function when a check remains. The refusal names the bound and one failing value. Later, the report joins the evidence chain. An assert stays a run-time check. No form lets a program assume a fact with no check.

Acceptance: the report count is exact on two bench hot loops, with one planted check as the positive control. With the mark, zero checks remain in the two loops and the measured time improves. A kernel lowered to GPU, TPU or NPU carries a proof of zero remaining checks. Its result has the same SHA-256 on CPU, GPU, TPU and NPU.

### Distinct-buffer facts for native vector loops (2026-12-01)

Status: Proposed; implementation and validation pending.

Text and a hand-written control only. Not scheduled. It follows the native vector stage of MOC-13.

Owned work: an admission rule for the native vector stage. A loop that loads and stores takes the vector form only when the compiler proves that the source and the destination are distinct blocks. With no proof, the loop stays scalar. The optional MLIR path receives the same fact.

Acceptance: an image filter bench on 8-bit data takes the vector form. The result is exact and has the same SHA-256 on CPU, GPU, TPU and NPU. A bench of a loop over two or more arrays records the start-address alignment of each array.

### In-range index types (2026-12-01)

Status: Proposed; implementation and validation pending.

Design text only. Not scheduled. It needs an RFC and a section of the language specification.

Owned work: an integer type whose value has a proof that it is below the length of one named array. The program checks the value one time at entry, and a use needs no check. Shape and axis indices can use the type. The work is part of the proof-based check removal of MOC-13.

Acceptance: a graph walk bench with zero remaining checks in the walk and a measured gain. Compile-fail tests for an index that enters with no check. The result has the same SHA-256 on CPU, GPU, TPU and NPU.

### Compile-time stacks and root checks with no annotation (2026-12-01)

Status: Proposed; implementation and validation pending.

Design text only. Not scheduled. It is an amendment of RFC 0010 under MOC-09.

Owned work: a region tier with a set of stacks whose sizes the compiler fixes, and a reference check that needs no lifetime annotation. The first check is a lint that refuses a raw address kept across a growth of its container. Bare-metal targets keep the rule of RFC 0018: no allocator that grows at run time.

Acceptance: a compile-fail corpus for the kept-address class, with one planted case as the positive control. A tree bench that builds and drops with zero allocator calls at run time. No regression of the compile-speed gates. The result has the same SHA-256 on CPU, GPU, TPU and NPU.

## Deterministic numbers, parallel loops, trap records and library base (2026-12-01)

Status: Proposed; implementation and validation pending.

Based on recent research. The shared acceptance and the scope limit at the top of this file apply.

### Value-deterministic parallel loops on native threads (2026-12-01)

Status: Proposed; implementation and validation pending.

Design text first. Earliest release: 0.10.7 for the single-thread reference form. Native threads follow in a later release.

Owned work: the data-parallel entry points of RFC 0011 on native threads. The partition depends only on the input length. The worker count is an explicit input and changes time only. Each leaf writes only its own slot. Results combine in one fixed tree, so the bytes of a float reduction do not change. A leaf has zero remaining checks, or the stop of the lowest leaf index is the result. The thread start uses direct system calls with no C library. No value passes through a queue.

Acceptance: the result bytes are equal for each tested worker count and equal to the single-thread result. A fold in completion order fails the gate (positive control). The result has the same SHA-256 on CPU, GPU, TPU and NPU. Speed rows compare with the parallel rows of other compiled languages on the same pinned host.

### One normative table of integer, conversion and evaluation-order results (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.6 for the text and the test matrix.

Owned work: one result per cell, in the language specification; RFC 0015 cites it and holds no copy. The cells cover each integer operator at each width, shift counts, division edges, float to integer conversion with NaN and out-of-range inputs, decimal literal rounding, the evaluation order and one language size limit. Each build mode has the same semantics. The standard library gets Euclidean remainder and division functions.

Acceptance: a test matrix runs each cell on the interpreter, the MLIR path and the native path at each level, on x86-64 and AArch64. Zero cells disagree. Each row has the same SHA-256 on CPU, GPU, TPU and NPU.

### Float fusion policy and bit-equal function versions (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.6 for the policy text and the image check. Function versions follow later.

Owned work: the compiler emits no fused multiply-add unless the program calls the named fused operation. That operation gives the correctly rounded fused result on each substrate, or the strict path refuses it. No estimate instruction is on the strict path. A function can have versions for wider instruction sets only when each version gives equal bytes. The first versions are exact integer kernels of the standard library.

Acceptance: an image check finds no fused instruction in a program that does not call the fused operation, with one positive control. Known fused-against-unfused test values give one result. Each version of a function gives the same bytes. Results have the same SHA-256 on CPU, GPU, TPU and NPU.

### Trap site records and structured diagnostics (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.7.

Owned work: one compare for each bounds check and one shared trap exit for each function. The trap exit writes a fixed record with a site number to standard error. A table in the build record maps the number to file and line. A stop inside the standard library names the calling line of the program. The exit status stays 77. The record text enters no hash. The compiler prints diagnostics as JSON with a code, a span and an optional help text today. This entry adds a reason class and one fix hint to that form, and it gives the form a version name. A native image holds no absolute build path.

Acceptance: a planted stop inside a standard-library function names the calling line. The structured form and the text form agree on each fixture. A planted build path fails the image check. Result hashes do not change, on CPU, GPU, TPU and NPU.

### Determinism and optimizer gate pack (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.6 for the first four gates.

Owned work: gates with one planted control each. A poison gate runs each program with two different fill bytes for fresh and reused memory. A level gate compares the interpreter, the MLIR path and each native level. Strict expected-failure fixtures record a known defect and fail when the defect is gone. An edge-literal gate covers the limit values of each integer width. Shape fixtures read the emitted bytes of each optimizer stage. A mutation drill removes each condition of an optimization. A differential fuzzer runs check removal on and off. Generated stress fixtures cover deep and long programs. One tool reports the first leaf and the first byte where two hash lists differ.

Acceptance: each gate turns red on its planted control. The poison gate and the level gate give one SHA-256 for each program, the same on CPU, GPU, TPU and NPU.

### Measurement controls for performance gates (2026-12-01)

Status: Proposed; implementation and validation pending.

No compiler change.

Owned work: controls of the one measurement protocol. Programs with unchanged image bytes give the run noise band. Each image runs in several interleaved placements. Each row records the page mode and the start-address alignment of each array. The harness discards warm-up runs. Time is the best run and memory is the worst peak, with payload bytes beside it. One program gives both the speed and the memory of a row. The report shows wins and losses.

Acceptance: a control of one image against itself gives an interval that contains 1.00. A planted slow-down fails the gate. No performance claim comes from a run with a failed control.

### Shared leaf modules of the standard library (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.7.

Owned work: leaf modules with no imports. They hold bit functions with defined edges, one fixed non-cryptographic hash. They hold byte and text views with one UTF-8 decoder, a checked binary cursor, base64 and a streaming JSON reader with one error state. The seeded generator is not a new one. It is the one counter-addressed seeded draw generator of the section "Parallel deterministic tensor and structured-output primitives (2026-12-01)" of the roadmap. That generator has one key schema. This entry adds no second generator. Duplicate copies in other modules become calls of the shared functions. A charter fixes the API style. Each API entry states its count of remaining checks.

Acceptance: test vectors for the hash, and the vectors of that generator, have the same SHA-256 on CPU, GPU, TPU and NPU. Each function has a bench row against its hand-written loop with no measured loss. The count of duplicate copies falls and never rises.

### Hash index for the ordered map, and handle checks (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.7.

Owned work: the map keeps insertion order. A side index gives constant-time lookup, update and removal with a fixed hash and no per-process seed. A library function checks a container header one time for each call. A freed generation reference stops with a trap site and does not return zero.

Acceptance: a word-count bench and a cache bench at or near the hand-written table. Iteration bytes are equal for each table size. A planted stale reference stops with its site. Results have the same SHA-256 on CPU, GPU, TPU and NPU.

### Native optimizer rows from layout and effect facts (2026-12-01)

Status: Proposed; implementation and validation pending.

Text and hand-written controls only. Not scheduled apart from the native optimizer stages.

Owned work: rows inside the stages of the native optimizer. Loads of an array address and length leave a loop that cannot grow the array. A loop-invariant divisor becomes one multiplier before the loop. Integer tail recursion becomes a loop, and the compiler inlines a base case one level. Address and length pass in two registers, and a two-value return uses a register pair. No row regroups float operations or changes which stop fires.

Acceptance: each row has a hand-written control, a shape fixture on the emitted bytes and a paired bench row. Output bytes are equal with the row on and off, and have the same SHA-256 on CPU, GPU, TPU and NPU.

### Claims ladder for checked functions (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.7 for the report columns. The marks follow the first check-removal stage of MOC-13.

Owned work: the claims report of the entry "Compiler-checked claims report (2026-12-01)" gets more columns. They are remaining checks for each kind, purity, a termination class and a stack bound for each root. The compiler judges a marked function with the bodies of its callees. The refusal prints the call chain and the missing fact. A stronger mark requires zero remaining checks of each kind. It is the admission rule for a kernel on GPU, TPU or NPU and for a parallel leaf. The RFC fixes the proof forms that each compiler version must prove.

Acceptance: exact counts on two bench loops with one planted check of each kind. The build refuses a kernel with a planted check for GPU, TPU and NPU. A program written to the fixed proof forms compiles on each compiler version.

### Documentation examples that compile (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.6.

Owned work: a gate for the language reference. Each code block compiles, or fails as marked, and prints its marked output. Each layout claim shows its bytes and its SHA-256. A translation guide maps common patterns of other languages to MIND. A limits chapter lists each limit with its rule. The gate writes one verdict list with the block hash, the compiler version and the verdict of each block.

Acceptance: one planted broken block turns the gate red. The count of checked blocks is in the gate output and never falls.

### Build record: content identity, checksums and embedded files (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.7 for content identity and checksums.

Owned work: the content hash of the standard library is in the image header, and a mismatch is a refusal. Each release has a checksum file at a stable name. Signed (opt-in) evidence stays with the evidence chain. Later, a compile-time read of a file with a literal path gives read-only static bytes, and the file hash enters the build record.

Acceptance: the loader refuses an image with a wrong standard-library hash (positive control). The checksum file verifies each release archive. An embedded file changes the build record hash when one byte of the file changes.

### Verified read-only views and arena state images (2026-12-01)

Status: Proposed; implementation and validation pending.

Earliest release: 0.10.8. It extends the entry "Verified in-place image load (2026-12-01)".

Owned work: a view over a file that the program maps read-only. The check of that entry runs in place, and the view type has no write path. The pages stay read-only for the life of the view. An arena that holds only pool links gives its used bytes as one state image for checkpoint and replay.

Acceptance: a bench that loads an image and answers one query, with zero copies and a peak memory near the image size. A write through the view does not compile. A restored state image gives the same result bytes as the first run, with the same SHA-256 on CPU, GPU, TPU and NPU.

### Export lifecycle for native libraries (2026-12-01)

Status: Proposed; implementation and validation pending.

Design text only. It is a section of RFC 0003.

Owned work: lifecycle rules for an exported library. This section is the single home of the lifecycle rule, and the other entries that need it cite it by this title. Initialization runs one time. A second initialization is a refusal with a fixed status, and it does not run the initialization again. Re-entry and a call from a second thread are refusals with fixed statuses. Exit permits a reload, and the next initialization after an exit runs one time again. A list of reserved names. An extern block states if its code is thread-safe.

Acceptance: tests for a second initialization, a re-entry, a call from a second thread and a reload. Each refusal has a fixed status and a trap site. A single valid initialization succeeds, so the refusals are not vacuous. The status of a second initialization is the same on CPU, GPU, TPU and NPU. A substrate with no run record is UNVERIFIED.

## Record storage and layout selection (2026-12-27)

Status: Proposed; implementation and validation pending. Research priority P1. No performance claim. Based on recent research. One workstream under MOC-09, C-3, RFC 0010 and the entries of this document; it adds no second borrow model, allocator or image format. Existing priorities and release gates do not change.

Starting point: a record in a list is an allocation of its own today, and the list holds its address. So the first gain is inline storage, before any choice between layouts.

### RL-1: Records inline in one allocation

Owned work: a list of records with fields of fixed width holds the records in one aligned block with a fixed stride. This form is legal only where no program can see the identity of a record. That needs the decision on the copy of a record, or a proof by the escape analysis of MOC-09. Everything else keeps the storage of today.

Acceptance: the programs of the conformance corpus give equal output with the form on and off. A program that changes a record through a second name is the negative control: with the legality check disabled, its test turns red. Allocation count, peak bytes and time are reported against the storage of today.

### RL-2: Disjoint fields and views

Owned work: an addendum to MOC-09. A view borrows one field of all records, or a range of them, and names its owner. Two mutable views of different fields are legal. A view ends at growth, move or release of its owner, and at a suspension with no lifetime proof. A `GenRef` stays the checked way for a longer life.

Acceptance: one accepted and one refused program for growth, release, overlap of two mutable views, an empty list, an absent view and a suspension. Each refusal has a mutant that turns its test red.

### RL-3: Layout report

Owned work: the compiler lists each loop over records with the fields that it reads and writes, the bytes that it moves and the layouts that are legal: records in a row (AoS), one array for each field (SoA), blocks of both (AoSoA) and a split of often and seldom used fields. The report changes no program.

Acceptance: the report agrees with a hand-made table for a scan of one field, an update of two fields and a full traversal. With the report off, the compiled bytes do not change.

### RL-4: Selected layouts

Owned work: an explicit request in the source comes first; its syntax goes through the RFC process. Automatic selection comes after it. The choice depends only on the source, the target description, the compiler version and, if given, a profile file named by its SHA-256. It never depends on a clock, an address or the build machine. The original layout stays for foreign interfaces, visible addresses, escaping references and each case that is not proven. The compiler removes a conversion between two layouts where both sides agree on one.

Acceptance:
- Two builds with equal inputs give the same choice and the same bytes, on x86-64 and on AArch64 hosts.
- Strict results have the same SHA-256 for each layout on CPU, GPU, TPU and NPU. A substrate with no run record is UNVERIFIED.
- The C layout of an exported record does not change.
- The record of the choice names target, offsets, strides, block width, reason and refused layouts. A checker accepts it, and a stride that was changed by hand is refused.
- Throughput, p95 latency, cache misses, memory bandwidth, allocation count, peak bytes, conversion cost, compile time and binary size are measured against records in a row, a hand-written SoA, a hand-written AoSoA and the storage of today. A result that is slower is reported too. Automatic selection stays off until it is not slower on each case of the set.
