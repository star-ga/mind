# MIND CLI Reference

## mindc - MIND Compiler

### Usage

```bash
mindc [OPTIONS] [FILE] [COMMAND]
```

### Commands

| Command | Description |
|---------|-------------|
| `build` | Build a MIND project (reads Mind.toml) |
| `run` | Build and run a MIND project |
| `conformance` | Run the Core v1 conformance suite |
| `ops` | Inspect compiler knowledge about Core profiles |
| `help` | Print help message |

### Options

| Flag | Description |
|------|-------------|
| `--version` | Print three lines: the compiler version with its commit, the build configuration and the sha256 digest of the binary |
| `--stability` | Print short description of the public stability model |
| `--emit-ir` | Emit a **lossy dataflow summary** of the IR (the text view drops control flow, calls, returns, and function bodies) — **not** the canonical artifact; use `--emit-mic3` for the canonical, exhaustive `mic@3` binary |
| `--emit-grad-ir` | Emit gradient IR (requires `--autodiff`) |
| `--emit-mlir` | Emit MLIR text (requires `mlir-lowering` feature) |
| `--emit-obj <PATH>` | Emit object file to specified path (requires `aot` feature) |
| `--func <NAME>` | Focus on a specific function (for autodiff/MLIR) |
| `--autodiff` | Run autodiff for selected function |
| `--verify-only` | Only verify pipeline without emitting artifacts |
| `--target <TARGET>` | Execution target: `cpu` or `gpu` (default: `cpu`) |
| `--diagnostic-format <FORMAT>` | Output format: `human`, `short`, or `json` (default: `human`) |
| `--color <WHEN>` | ANSI color: `auto`, `always`, or `never` |
| `-h, --help` | Print help |

### Feature Flags

Build `mindc` with additional features:

```bash
cargo build --bin mindc                    # Minimal (fast build)
cargo build --bin mindc --features aot     # AOT compilation support
cargo build --bin mindc --features autodiff # Autodiff support
cargo build --bin mindc --features full    # aot + autodiff + cpu-exec + cpu-conv + pkg + ffi-c
```

`full` is **not** every feature — it enables 9 of the 25 declared features and
notably omits `std-surface` and `cross-module-imports`, so a `mindc` built from
it rejects programs that use the `std` surface or `use std.foo` imports. The
feature set CI builds and gates, and the one to use for real work, is:

```bash
cargo build --release --no-default-features \
  --features "mlir-build std-surface cross-module-imports" --bin mindc
```

### Native backend memory profile (`mindc build --backend native`)

`--native-profile <default|bounded>` selects the memory layout of the emitted
native image. It is a build flag like `--backend`, and it is only accepted with
`--backend native`.

| Profile | Arena | Guard gap (no rights) | Stack | Address space that the start reserves | Seed used |
|---------|-------|-----------|-------|------------------|-----------|
| `default` | 1 GiB | 4 KiB | 4 GiB | 5,121 MiB | `testdata/selfhost_loop/stage1.elf` |
| `bounded` | 768 MiB | 1 MiB | 384 MiB | 1,153 MiB | `testdata/selfhost_loop_bounded/stage1.elf` |

In both profiles the header `PT_GNU_STACK` marks the stack as not executable, and
the code is the only executable segment. `bounded` images, and the bounded compiler seed itself, start and run under
`RLIMIT_AS` = 2 GiB; a `default` image does not and says so (status 70). No flag selects the layout in which the gates let the compiler
build its own source (768 MiB arena, 512 MiB stack): the `bounded` stack does not hold
that source. The arena and stack sizes come from one table in
`examples/mindc_mind/main.mind` (`nb_arena_bytes`, `nb_stack_bytes`,
`nb_guard_bytes`). The code that reserves both, the header that names them, the stack address and
the entry stack pointer all read that table, so the layout is never patched
after emission. The bridge checks that the artifact's
header names the requested layout before it writes the file.
`MINDC_NATIVE_ELF` still overrides the seed. Each build that uses it prints one
`warning[backend-native]` line with the path and the SHA-256 of that compiler,
and the x86-64 Linux host check still applies.

On Linux with two processors or more, the native compiler starts as soon as its text stands and works beside
the checks of the host. The program is written only after both agree. Messages, status and bytes are those of
the order of one processor. `MINDC_NATIVE_BESIDE=off` gives that order.

At the level full (`--release`) the native compiler gets the std text without the functions that the program
can not reach: the program, its note and each message are those of the whole text, `--verbose` prints how many
functions went, and `MINDC_NATIVE_REACH=off` hands over the whole text.

The program header names file parts only. The first code of an image reserves
the arena, the guard gap and the stack at fixed addresses, the same on every
machine, and opens the arena in steps as it is used, so an image starts on a
machine with less memory than the two sizes. When the system refuses, the image
writes `error: cannot reserve N MiB of memory` and ends with status 70, never
with a signal.

Memory of the arena that no allocation gave to the program has no promise: a plain
load or store there may end the program with signal 11. `__mind_free` ignores such an
address, and `__mind_realloc` gives a new zero block for it, also for the first
address behind the arena.

Known limit: with `vm.overcommit_memory=2` the system counts the stack as a
whole. A `default` image then needs about 4,100 MiB that can still be counted;
a `bounded` image needs about 390 MiB, so build with `--native-profile bounded`
for such a machine.

A native build of a project with no change keeps its file. When the sources, `Mind.toml`, the options, the
variables, `mindc` itself and the written file are the same, `mindc build` prints `native: kept`, starts no
compiler and says again what the optimiser said, also with `--verbose`. A build that gave a warning about the
program is not kept, and none is kept for a program with no `Mind.toml` or with `MIND_STDLIB_PATH`,
`MINDC_STD_DIR`, `MINDC_NATIVE_ELF` or a `MIND_EVIDENCE_` variable. `--no-cache` builds always.

How an image fails:

| Condition | Outcome |
|-----------|---------|
| the system refuses the reservation or the stack | `error: cannot reserve N MiB of memory` on stderr and exit status 70 before the first instruction of the program; a `default` image names the bounded profile in the line |
| the system refuses the next step of the arena | as a full arena: the next row |
| allocation the image cannot satisfy | A bounded image keeps 768 MiB in its arena and maps more memory on demand in 1 MiB steps, so a request above 768 MiB can succeed (768 MiB + 8 bytes does, unless `RLIMIT_AS` forbids the mapping). A request above 2^46 bytes, or one the host cannot map, cannot be satisfied. An allocation call written in user code then returns 0 and the program goes on only when the leading comment block of the source holds the opt-in line `// mind: native_alloc = ret0` and no `// mind: native_alloc = bump` line (the bump line wins); the program must then test the result. Without the opt-in line every site stops, as described next. At a library site or a literal site (struct or array literal), with or without the opt-in line, the bounded image writes `error: native arena exhausted` on stderr and exits with status 70, including when the arena is full to its last 8 bytes: the bounded allocator checks that header and payload fit before it writes anything. A default image ends in the same way at those sites when its 1 GiB arena is full. |
| stack overflow | SIGSEGV on the guard gap, which has no rights, in both profiles. A function with a frame of 4096 bytes or more touches each page of the frame in order when it starts, so no frame steps over the gap. |
| malformed layout request (raw seed protocol) | `error[native-layout]: ...` on stderr, exit status 64 + reason, no image written |

`examples/mindc_mind/self_host_bounded_profile_smoke.py` gates the profile, and
its `--bless` mode re-pins the bounded seed.

### Project manifest and source files

- A source file must resolve inside the project root. A symbolic link whose target is inside the root works. A link
  whose target is outside the root is refused (`resolves outside project root`): copy the file into the package.
- A package has one program entry (`[build] entry`). Every source file of the build links into one executable, so a
  second `fn main` in the source set is refused before the link: the error says a package has one program entry
  and names every file that defines `fn main`. For two executables, use a workspace with one package per
  executable.
- `[build]` reads these keys: `entry`, `output`, `optimization`, `target`, `emit`, `optimize`, `backend`.
  Any other key is ignored with one warning on stderr for each key, in sorted order, once for each run
  (`warning[build]: unknown key ... is ignored`); the build is the build with no such key. The two
  spellings `native-profile` and `native_profile` are refused when the manifest loads, with the key name
  and the list of valid keys. The memory profile is the flag `--native-profile`, never a manifest key.
  Unknown keys become errors in 0.11.0.

### Examples

```bash
# Compile to IR
mindc program.mind --emit-ir

# Verify without output
mindc program.mind --verify-only

# Generate gradient IR
mindc program.mind --func main --autodiff --emit-grad-ir

# Compile to object file
mindc program.mind --emit-obj output.o

# Build a project
cd my-project && mindc build

# Run a project
cd my-project && mindc run

# JSON diagnostics for tooling
mindc program.mind --diagnostic-format json --verify-only
```

### Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Compilation error (parse, type check, verification) |
| 2 | I/O error (file not found, permission denied) |
