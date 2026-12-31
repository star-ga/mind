# The jobs of `ci.yml`: local commands, and one full run for each tree

## 1. Which local command proves a job

Run these before a push. One clean run on the hosted runners is the goal, not a first look at an error.
"Linux" is an x86_64 Linux host. "+ LLVM" means that `/usr/lib/llvm-20/bin` or `/usr/lib/llvm-23/bin` is
first on `PATH`: one pass for each version is the same matrix as the hosted one.

| Job | Local command | Host |
|---|---|---|
| `format` | `cargo fmt --all -- --check` | any |
| `docs` | `RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-default-features --document-private-items` | any |
| `sdlc_integrity` | each `run:` line of the job (Python only, about 1 minute) | any |
| `mindcraft_check` | `cargo build --release --no-default-features --features "std-surface cross-module-imports" --bin mindc`, then `./target/release/mindc check std/ examples/` | Linux |
| `build_test`, Linux row | `python3 scripts/workflow_scan.py run_cargo_test_matrix`, then `cargo clippy --no-default-features --locked -- -D warnings`, and the same with `--features "mlir-lowering mlir-build cross-module-imports autodiff evidence-mldsa evidence-slhdsa"`, and `cargo +1.85 check --all-features --all-targets --locked` (the `rust-version` of `Cargo.toml`) | Linux |
| `executable_semantics_tier`, parts 1 to 6 | `scripts/exec_semantics_gate.sh exec --shard K/6` | Linux + LLVM |
| `executable_semantics_tier`, part 7 | `scripts/exec_semantics_gate.sh lowering pkg` | Linux |
| `mindcraft_self_host` | `scripts/preflight.sh --full` for the keystone and the main gates; a step that it does not hold: its `run:` text, with `MINDC_REL` and `MINDC_BIN` of a release build | Linux + LLVM |
| `cross_substrate_identity`, avx2 | `MIND_BENCH_REQUIRE=1 cargo test --locked --no-default-features --features "mlir-build std-surface cross-module-imports" --test cross_substrate_identity --test mindfuzz_cross_substrate` | Linux + LLVM |
| `mindcraft_self_host`, part 3, native canary gate | `MINDC_BIN=<release mindc> python3 scripts/run_gate.py --min-asserted 81 examples/mindc_mind/native_canary_gate.py`, then the same command with `--min-asserted 97` and `--self-test` | Linux |
| `cross_substrate_identity`, native-only fixtures (last step) | `MINDC_BIN=<mindc with mlir-build> python3 scripts/run_gate.py --min-asserted 22 examples/mindc_mind/native_canary_gate.py --route mlir` | Linux + LLVM |
| `executable_miscompile_gate` | a release `mindc` with `mlir-build`, then `python3 examples/native/ci_kernel_smoke.py` | Linux + LLVM |
| `std_mind_programs` | the `run:` text of `.github/actions/std-*` | Linux + LLVM 20 |
| `conformance` | a build with the features of the job, then `./target/release/mindc conformance --profile cpu` | Linux |
| `pqc_hybrid_signing` | `scripts/pqc_hybrid_ci.sh 1/2` and `scripts/pqc_hybrid_ci.sh 2/2` | Linux |
| `pqc_hybrid_cli`, Linux row | `scripts/pqc_hybrid_cli_ci.sh` | Linux |
| `ri_d1_mlir_free` | `scripts/ri_d1_mlir_free_gate.sh` (needs `strace`) | Linux |
| `release_profile`, the two x86_64 rows (glibc and musl) | the `docker run` of the job | Linux + Docker |
| `arch_mind` | `scripts/arch_gate.sh` with the pinned scanner | Linux with access to the scanner |

`scripts/preflight.sh --full` runs `format`, `mindcraft_check`, `build_test` (Linux), the three tiers, the
keystone and most text gates in one call.

`release.yml` has one step of this kind: `Native canary references are approved` runs
`python3 scripts/run_gate.py --min-asserted 1 examples/mindc_mind/native_canary_gate.py --release`. It is red
while a reference of a native-only fixture is proposed. No job of `ci.yml` runs it.

**No local host proves these.** Only the hosted runners do:

* `build_test` and `pqc_hybrid_cli` on Windows and on macOS (x86_64 and ARM);
* `cross_substrate_identity` for `neon`, so also `mindfuzz_cross_runner_identity`, which compares both, and the
  `neon` lines of the native-only fixtures;
* `release_profile` for Linux ARM64;
* `macos_universal` and `attest` of `release.yml`: `lipo` with both halves run, and the attested build provenance;
* `prior_run`, which reads the API of the hosting service.

A local green also differs from a hosted green in the compiler: the hosted jobs install the nightly of the day.

## 2. One full run for each tree

A pull request run tests a merge commit M of the head H into `main`. A fast-forward landing then puts H on
`main`. When `main` did not move, M and H have the same tree, and a second full run tests the same files.

Job `prior_run` (`scripts/ci_prior_run.py`) runs first on each event. On a push to `main` it looks for a pull
request run of H and names it only when all of this holds:

1. the run is `ci.yml`, of this repository, for H, completed with `success`;
2. every job in it is a `success`, and each `ci.yml` row of `.github/required-ci-jobs.tsv` has a job;
3. its `cross-substrate-evidence-*` artifacts end with one commit, M (`github.sha` of that run);
4. the commit object M has two parents, the second is H, and its tree is the tree of the checkout.

Then `build_test`, `mindcraft_self_host` and `executable_semantics_tier` are skipped, and the summary of the run
links the run that it relies on. In each other case they run: no run, a red, skipped or missing job, another
tree, a fork, a list that is cut, an API error, a failed `prior_run` job, a manual start, a pull request.
All other jobs always run. `sdlc_integrity` and `arch_mind` must: they read the commit and its parents, and
those differ between M and H.

**The release gate is unchanged.** `scripts/verify_ci_green.py` accepts a push run or a manual run of the exact
commit, and each required job in it must be a `success`. A skipped job is not, so a commit whose run on `main`
skipped the long jobs is BLOCKED for a release. Before the tag, start one full run on that commit
(`gh workflow run ci.yml --ref main`) and wait for green. The gate does not follow the link to the pull request
run on purpose: which commit that run tested is known only from the names of files that the run itself wrote.
That is enough to save a repeated run. It is weaker than the record of the hosting service that a release needs.

A newer push to a pull request cancels the older run of the same pull request. A run on `main` or a manual run
is never cancelled by another one.

## 3. Two rules of `arch_mind` for release 0.10.9

The gate asks for each of its nine rules: is the change no worse than its base? For this release two of them ask
something else. `.arch-mind/release_rules.tsv` has the numbers and the names, `scripts/arch_release_rules.py` the check.

- **Depth.** An import chain has 7 modules at most. The longest one had 5 in 0.10.8 and has 7 now, because files of std
  were cut into parts. The limit can go down and not up.
- **Purity.** At least 80 percent of the modules are pure. It was 85.3 percent in 0.10.8 and is 80.4 percent now. As soon
  as `Cargo.toml` has a version above 0.10.9, the floor is 85 percent, and "no worse than the base" is asked again.
- **By name.** A module that is pure on the base stays pure, and a new module is pure, but for the rows of the list. Eleven
  new modules use floats: `tests/float_modules_targets.rs` has the bits of their results. Three new modules call the
  system: a row has their calls, and another call is red. `std/toml.mind` was pure, and one function of it gives an
  `f64` now: its row has the signature, there is one such row at most, and it ends with 0.10.9.

These are weaker rules for one release. The other seven are as before. `scripts/arch_gate.sh --self-test` plants 14 cases
for them, and each is red for its own reason.

`tests/float_modules_targets.rs` runs in `build_test` on Linux x86-64, macOS x86-64, macOS ARM64 and Windows x86-64. The full
run on GitHub is its first run on macOS and on Windows. A red row names the call, the target and both bit patterns.

## 4. Switched-off text, kept from `ci.yml`

The fixed-arity extern step. Its script form is not tracked; the contract runs as
`dynamic_elf_is_deterministic_across_directories` in `tests/native_lane_extern_fixed.rs`:

```yaml
- name: Native fixed-arity extern determinism gate (native_extern_fixed_smoke.py)
  # Builds the closed-table extern corpus twice in two directories under
  # `--compiler` and requires byte-identical dynamic images: fixed
  # PT_INTERP, no build-id, no host or build-dir path. Every libc name
  # outside the nbx_row table refuses BY NAME. W1 #3 mutation pair:
  # drop the extern arm -> the corpus refuses; break determinism -> this
  # gate reds. D-§8#7 is approved only when this gate is green.
  run: |
    MINDC_BIN=$MINDC_REL/mindc \
      python3 scripts/run_gate.py --min-asserted 12 \
        examples/mindc_mind/native_extern_fixed_smoke.py \
        --compiler examples/mindc_mind/testdata/selfhost_loop/stage1.elf
  working-directory: ${{ github.workspace }}
```

The check of the minimum Rust version:

```yaml
MSRV check temporarily disabled - ar_archive_writer 0.5.x requires nightly features
Will re-enable when stable Rust supports edition 2024 let-chains
msrv:
  name: Minimum Supported Rust Version
  runs-on: ubuntu-24.04
  steps:
    - name: Checkout
      uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1

    - name: Install Rust 1.85
      uses: dtolnay/rust-toolchain@1.85

    - name: Check MSRV compiles
      run: cargo check --no-default-features
```
