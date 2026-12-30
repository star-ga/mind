# Installing mindc

`mindc` is the MIND compiler driver. Pre-built binaries are published for
Linux x86_64 (one for glibc, one for musl), Linux ARM64, macOS Intel, macOS
Apple Silicon, macOS universal (one file for both processors), and Windows
x86_64. A pre-built binary needs no Rust toolchain.

## One-line install

### Linux and macOS

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://mindlang.dev/install.sh | sh
```

`https://mindlang.dev/install.sh` serves a copy of `scripts/install.sh` in
this repository.

The script detects the OS and the architecture, downloads the matching GitHub
release asset, and installs `mindc` to `/usr/local/bin` when that directory is
writable. Otherwise it installs to `~/.local/bin`. `MIND_INSTALL_DIR` overrides
the directory.

On a musl system the script takes the static musl file (x86_64 only, from
v0.10.9). Alpine Linux has no `curl` at first: run `apk add curl` before the
command above. For ARM64 with musl there is no pre-built binary, and the script
stops with a message.

Pin a tag with `MIND_VERSION`. The script reads no positional arguments. Set
the variable on `sh`, the process that runs the script. A variable set before
`curl` goes to `curl`, and the script installs the latest release.

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://mindlang.dev/install.sh | MIND_VERSION=v0.10.9 sh
```

Preview the download and the install path. The script writes nothing.

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://mindlang.dev/install.sh | MIND_DRY_RUN=1 sh
```

The script downloads `<asset>.sha256` and checks the asset against it. On a
mismatch, or when it cannot download that file, it stops and installs nothing.
To install a release that publishes no `.sha256` file, set
`MIND_ALLOW_UNVERIFIED=1` on `sh`: when the server answers that the file does
not exist (HTTP 404), the script then installs without the check and prints a
warning. A mismatch, a network error and any other answer still stop the install. The asset names are in the manual table below.

Each request of the script takes `https` with TLS 1.2 or newer only, and so does each redirect.

The whole script is one function that its last line calls, so a download of
the script that stops part way runs no command.

The script unpacks the whole archive in a temporary directory, copies only
`mindc` to the install directory, and removes the temporary directory when it
exits. The other archive members (`std/`, `stdlib_manifest.txt`, `SHA256SUMS`)
are not installed. See "What the archive holds" below.

### Windows (PowerShell)

```powershell
irm https://mindlang.dev/install.ps1 | iex
```

`scripts/install.ps1` reads `-Version`, `-InstallDir` and `-DryRun`. A script
fetched with `irm` and run with `iex` does not receive arguments, so the pin
form is a script block:

```powershell
& ([scriptblock]::Create((irm https://mindlang.dev/install.ps1))) -Version v0.10.9
```

From a clone:

```powershell
powershell -File scripts/install.ps1 -Version v0.10.9
```

The script runs in Windows PowerShell 5.1 and in PowerShell 7. It downloads
`mindc-windows-x64.zip` and `mindc-windows-x64.zip.sha256` from the release
page of the tag, each over `https` only, also behind a redirect, and installs to `%USERPROFILE%\.local\bin` unless
`-InstallDir` names another directory. It does these steps in order:

1. It compares the SHA-256 of the zip with the first field of the first line
   of the `.sha256` file. On a mismatch it stops and installs nothing. If the
   release publishes no `.sha256` file (HTTP 404), it stops too, unless the
   environment variable `MIND_ALLOW_UNVERIFIED` is `1`: then it installs
   without the check and prints a warning. Any other error while it downloads
   that file stops the install.
2. It unpacks the whole zip in a new temporary directory and requires
   `mindc.exe` in it.
3. It copies only `mindc.exe` to the install directory and removes the
   temporary directory, with the other members of the zip (`std\`,
   `stdlib_manifest.txt`, `SHA256SUMS`). It removes that directory when a step
   fails too.
4. If no entry of your user `PATH` equals the install directory, it prepends
   the directory to your user `PATH`. The current shell keeps its old `PATH`.

`-DryRun` prints the asset URL, the checksum URL and the install path, and
writes nothing. Without `-Version` it still reads the latest tag from the
GitHub API.

Windows ARM64 and 32-bit Windows have no pre-built binary. The script stops
with a message on both.

## What a build needs

`mindc check`, `--emit-ir`, and `--emit-mlir` need nothing beyond the binary.

On x86-64 Linux, `mindc build` uses the native backend by default. That
backend needs no LLVM, no MLIR, and no clang. It emits an x86-64 Linux
executable for the native-lane-v1 subset. A program outside that subset is
refused.

`mindc run`, `mindc bench`, `--emit cdylib`, and `--emit object` need the MLIR
backend (`--backend mlir`, or `backend = "mlir"` under `[build]` in
Mind.toml). On any host other than x86-64 Linux, `mindc build` needs that same
selection. The MLIR route needs these tools on `PATH`:

- `mlir-opt` and `mlir-translate` (LLVM/MLIR)
- `clang`

If they are absent, codegen fails with a `tool not found` error. A build names
the missing tool and any installed copy under `/usr/lib/llvm-<N>/bin`. Tested
with LLVM/MLIR 23 (latest) and 20 (oldest supported). MLIR 18 builds most
programs but cannot bufferize a tensor carried across a loop or returned from
several exits, and it refuses the vector forms of the f32 sums in `std.blas`
(`dot_f32_v`, `dot_l1_f32_v` and `matmul_rmajor_f32_v`). On Debian/Ubuntu, LLVM/MLIR 20: `apt install mlir-20-tools
clang-20`, and put `/usr/lib/llvm-20/bin` on `PATH`. LLVM/MLIR 23: add the
signed `llvm-toolchain-noble-23` apt source, `apt install mlir-23-tools
clang-23`, and put `/usr/lib/llvm-23/bin` on `PATH`. On macOS:
`brew install llvm`, and add its `bin` to `PATH`.

## Manual install

1. Open the [Releases page](https://github.com/star-ga/mind/releases).
2. Download one asset. Each asset has a sibling `<asset>.sha256` file.

   | Platform | Asset |
   |----------|-------|
   | Linux x86_64 | `mindc-linux-x64.tar.gz` |
   | Linux x86_64 with musl (Alpine Linux) | `mindc-linux-x64-musl.tar.gz` |
   | Linux ARM64 | `mindc-linux-arm64.tar.gz` |
   | macOS Intel | `mindc-macos-x64.tar.gz` |
   | macOS Apple Silicon | `mindc-macos-arm64.tar.gz` |
   | macOS, both processors in one file | `mindc-macos-universal.tar.gz` |
   | Windows x86_64 | `mindc-windows-x64.zip` |

   The musl file and the universal file exist from v0.10.9.

3. Check the sibling `.sha256` file, and the attested build provenance (see below).
4. Extract the archive into an empty directory. It holds the binary (`mindc`,
   or `mindc.exe` in the Windows archive), `std/`, `stdlib_manifest.txt` and
   `SHA256SUMS` (see "What the archive holds"). Put the binary on `PATH`.

```sh
mkdir mindc-dist && tar -xzf mindc-linux-x64.tar.gz -C mindc-dist
sudo mv mindc-dist/mindc /usr/local/bin/mindc
mindc --version
```

```powershell
Expand-Archive .\mindc-windows-x64.zip -DestinationPath .\mindc-dist
Move-Item .\mindc-dist\mindc.exe $env:USERPROFILE\.local\bin\mindc.exe
mindc --version
```

## Verifying the download (SHA256)

Each asset has its own `<asset>.sha256` file. The release has no combined
checksum file for the assets. (The `SHA256SUMS` inside each archive covers the
`std/` files and the manifest, not the archive or the binary; see below.) The
Linux and macOS files are the output of
`sha256sum` or `shasum -a 256`. Run the check in the directory that holds the
asset.

```sh
sha256sum -c mindc-linux-x64.tar.gz.sha256
shasum -a 256 -c mindc-macos-arm64.tar.gz.sha256
```

```powershell
$expected = (Get-Content .\mindc-windows-x64.zip.sha256).Split()[0].ToLower()
$actual = (Get-FileHash .\mindc-windows-x64.zip -Algorithm SHA256).Hash.ToLower()
if ($actual -ne $expected) { throw "SHA-256 mismatch" }
```

## Verifying the attested build provenance

From v0.10.9, every file of a release (each asset and each `.sha256` file) has an
attested build provenance. It is a statement, stored by GitHub, that names the
SHA-256 of the file, this repository, the workflow that attested it, the tag and the
commit. That workflow is `release.yml`, and it builds nothing: a run of `ci.yml` builds
and tests the files at the commit of the tag, and `release.yml` takes them from that run,
compares them with the hash list of that run and attests them. Check a file with the
[GitHub CLI](https://cli.github.com/). Give the tag that you downloaded behind `refs/tags/`:

```sh
gh attestation verify mindc-linux-x64.tar.gz --repo star-ga/mind --signer-workflow star-ga/mind/.github/workflows/release.yml --source-ref refs/tags/v0.10.9
```

The command computes the SHA-256 of the file and exits with status 0 only when
`release.yml` of this repository attested exactly that file for that tag. A changed
file, a file from another place, or a file of another release has no such statement
and the command fails. The release job runs the same command on every file before it
publishes the release, and binds the commit too (`--source-digest`).

The `.sha256` file comes from the same page as the asset. It shows that the download is
whole and belongs to that `.sha256` file; it does not show who made it. The attested
build provenance shows that: which repository, workflow, tag and commit the file belongs to.

## What the archive holds

All archives hold the same members:

| Member | Content |
|--------|---------|
| `mindc` (`mindc.exe` in the zip) | The compiler binary. |
| `std/` | Every file under `std/` in the tag's tree, with the same relative paths. |
| `stdlib_manifest.txt` | A copy of `examples/mindc_mind/testdata/stdlib_manifest.txt` of the tag. |
| `SHA256SUMS` | The sha256 of every file under `std/` and of `stdlib_manifest.txt`. It does not list the binary: the sibling `<asset>.sha256` file covers the whole archive. |

`SHA256SUMS` is sorted with `LC_ALL=C`. It has one `<hash>  <path>` line (two
spaces) per file, in the same form on every platform, the Windows zip included.
The packer hashes each file in binary mode and writes the `*` that binary mode
prints before the path (Git Bash on Windows prints it by default) as a second
space. To recompute the file in the extracted directory and compare it with the
shipped one (use `shasum -a 256 -t` where `sha256sum` is missing; `-t` selects
text mode, which writes two spaces and no `*`):

```sh
find std stdlib_manifest.txt -type f | LC_ALL=C sort | xargs sha256sum -t | diff - SHA256SUMS
sha256sum -c SHA256SUMS
```

The `std/` directory is also compiled into the binary. `MINDC_STD_DIR` names a
directory of `<module>.mind` files that the native backend reads for its seed
modules (the `seed` rows of `stdlib_manifest.txt`) instead of the copy inside
the binary: `MINDC_STD_DIR=mindc-dist/std`. Each build that uses it prints one
`warning[backend-native]` line with the directory and the SHA-256 of the std
seed it supplies.

Each release leg checks its archive before it uploads anything, and so does the job
that joins the two macOS binaries into the universal one. The
`release_profile` job of `ci.yml` runs the same checks on the three Linux legs
before a tag exists (`.github/actions/release-artifact-smoke`). What each check
proves, and where:

| Check | Runs on | Proves |
|-------|---------|--------|
| G-b | All legs | `SHA256SUMS` lists exactly the files under `std/` and the manifest, and every listed hash matches. A line may be `<hash>  <path>` (what the packer writes) or `<hash> *<path>` (binary mode); both verify. |
| G-c | All legs | `stdlib_manifest.txt` is byte-equal to the manifest of the tag's tree, and `std/` holds exactly the modules the manifest names. |
| G-a | All legs | Every file under `std/`, and the manifest, is byte-equal to the file in the tag's tree, and its whole byte sequence occurs in the binary of the same archive. Occurrence shows that the bytes are inside the binary; `tests/std_bundled_module_table.rs` pins that every std file has a row in the binary's table. |
| G-d | The two x86-64 Linux legs only (glibc and musl) | A native build (`--backend native`) of a small program that imports `std.sha256`, with `MINDC_STD_DIR` set to the archive's `std/`, gives a file byte-identical to the build that uses the embedded std. The program prints the SHA-256 of the empty message, and a `MINDC_STD_DIR` that names an empty directory is refused. Only the seed modules take part in this build: an appended comment in each of the 21 seed modules of the tree the gate was written against changed the file. The other modules are covered by G-a. |

G-d runs on no other leg: the native backend runs an x86-64 compiler seed, and
the macOS, Linux ARM64 and Windows legs have no such rebuild check. For those
legs the claim is G-a, G-b and G-c.

`installers.yml` checks both installers on this layout: it packs a released
`mindc` with the same action, serves that archive to `install.sh` and
`install.ps1` in place of the download, and requires that the install directory
holds `mindc` (`mindc.exe`) and nothing else and that the installed binary
prints the release version. Those runs use an already released binary, so they
test the installers on the layout and not the new binary. On its Windows leg it
also unpacks the zip that Git Bash's `sha256sum` packed, and requires that
`SHA256SUMS` has one `<hash>  <path>` line per file, lists exactly the files of
the zip and verifies with `sha256sum -c`. That is the `SHA256SUMS` part of G-b
on the Windows runner before a tag; G-a, G-c and G-d need a binary built from
the tag's tree and run there only at the tag.

`installers-offline.yml` runs `install.sh` with no network against a stub
archive. It requires `https` with TLS 1.2 or newer in each request, an install on a matching checksum, a refusal on a
mismatch, on a checksum file that is not a SHA-256 hash and on a failed
checksum download, an install with no checksum file only on HTTP 404 with
`MIND_ALLOW_UNVERIFIED=1`, a refusal of a tag that is no plain tag name, the error `could not write` with status 1
for a directory where the user may not write, and no command run by any cut-off copy of the script read on standard input.

A last job of `installers.yml` builds the static musl binary from the tree and
serves it to `install.sh` in an Alpine Linux container. There the script must take
the musl file, and the installed binary must pass `mindc --version`, `mindc check`
and a native build whose program runs. The glibc binary of the latest release must
not start in that container.

## Build from source

Rust 1.85 or later (`rust-version` in `Cargo.toml`). This is the release
feature set:

```sh
cargo install --git https://github.com/star-ga/mind --tag v0.10.9 --locked --bin mindc --features "mlir-lowering mlir-build cross-module-imports autodiff evidence-mldsa evidence-slhdsa"
```

From a local clone of tag `v0.10.9`:

```sh
cargo build --release --locked --bin mindc --features "mlir-lowering mlir-build cross-module-imports autodiff evidence-mldsa evidence-slhdsa"
```

The binary is `target/release/mindc`.

## Verify your install

```sh
mindc --version
mindc --help
```

## Supported platforms

| Platform | Architecture | Binary |
|----------|-------------|--------|
| Linux | x86_64 | glibc 2.28 or newer. Needs glibc and libgcc_s. |
| Linux with musl (Alpine Linux) | x86_64 | Static musl binary. Needs no shared library. It runs on a glibc system too. |
| Linux | ARM64 | Pre-built. Same glibc 2.28 floor. |
| macOS | x86_64 | Separate archive, and in the universal binary. |
| macOS | arm64 | Separate archive, and in the universal binary. |
| Windows | x86_64 | `mindc-windows-x64.zip` |

The Linux binaries are built in a digest-pinned `manylinux_2_28` image. The
v0.10.2 Linux asset needed glibc 2.39. On x86-64 Linux the default native
`mindc build` needs no LLVM.

musl is a host only. `mindc` does not build for `x86_64-unknown-linux-musl`: a
`target` in Mind.toml that names it is refused, on every host. With the musl
binary, leave `target` out: a program that the native backend builds is static and
runs on both kinds of Linux.
