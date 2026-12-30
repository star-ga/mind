// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the “License”);
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an “AS IS” BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

/// The committed std manifest: its `seed` rows, in file order, name the std
/// modules the native backend feeds to the frozen pure-MIND compiler.
const STD_MANIFEST: &str = "examples/mindc_mind/testdata/stdlib_manifest.txt";

/// Generate `native_std_seed.rs`: one `include_bytes!` per `seed` row of the
/// manifest, in manifest order, so `mindc build --backend native` carries the
/// std seed sources inside the binary instead of reading `std/` relative to the
/// working directory. The manifest stays the single list; nothing here copies
/// it. A tree without the manifest (a packaged crate) gets an empty table, and
/// the bridge then refuses at runtime because the pinned blob hash cannot match.
fn generate_native_std_seed() {
    println!("cargo:rerun-if-changed={STD_MANIFEST}");
    println!("cargo:rerun-if-changed=build.rs");
    let root = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let mut rows = String::new();
    if let Ok(text) = std::fs::read_to_string(root.join(STD_MANIFEST)) {
        for line in text.lines() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let mut fields = line.split('\t');
            let (Some(module), Some("seed")) = (fields.next(), fields.next()) else {
                continue;
            };
            // The path is spelled through `CARGO_MANIFEST_DIR` when the crate
            // compiles, never baked in here: OUT_DIR is shared by every
            // checkout that shares a target directory, and an absolute path
            // would point one checkout's build at another checkout's std.
            let rel = format!("/std/{module}.mind");
            rows.push_str(&format!(
                "    ({module:?}, include_bytes!(concat!(env!(\"CARGO_MANIFEST_DIR\"), {rel:?}))),\n"
            ));
        }
    }
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    std::fs::write(out.join("native_std_seed.rs"), format!("&[\n{rows}]\n"))
        .expect("write native_std_seed.rs");
}

/// The two compiler seeds `src/build/native_bridge/seed.rs` embeds, with the
/// `MANIFEST.txt` that pins each one.
const NATIVE_SEEDS: [&str; 2] = [
    "examples/mindc_mind/testdata/selfhost_loop",
    "examples/mindc_mind/testdata/selfhost_loop_bounded",
];

/// The images of the tools written in MIND that `src/build/native_bridge/tool.rs` embeds.
const TOOL_IMAGES: &str = "tools/mind";

/// The compatibility marks `seed.rs` reads, in its `MARKS` bit order. `seed.rs`
/// compares this list (written to OUT_DIR) with its own and rescans on a difference.
const SEED_MARKS: [&[u8]; 11] = [
    b"\x48\xb8nbscope1",
    b"\x48\xb8nblane02",
    b"\x48\xb8nbextc01",
    b"\x48\xb8nbsext01",
    b"\x48\xb8nbprint1",
    b"\x48\xb8nblist01",
    b"\x48\xb8nbowns01",
    b"\x48\xb8nbrecs01",
    b"\x48\xb8nboptnt1",
    b"\x48\xb8nbsums01",
    b"\x48\xb8nbopen01",
];

/// Bit `i` is set when `bytes` carries `SEED_MARKS[i]` (`seed.rs`'s `marks_in`).
/// Every mark is `movabs rax, imm64`: two opcode bytes, then eight.
fn seed_marks_in(bytes: &[u8]) -> u16 {
    let mut found = 0;
    for w in bytes.windows(SEED_MARKS[0].len()) {
        for (bit, mark) in SEED_MARKS.iter().enumerate() {
            found |= u16::from(w == *mark) << bit;
        }
    }
    found
}

/// Verify each embedded compiler seed and each embedded tool image against its pin
/// when mindc is built; a mismatch fails the build. The pin is a
/// `name<TAB>size<TAB>sha256` row of the `MANIFEST.txt` beside the file
/// (`pins::pinned_files`). Only a build with `std-surface` embeds them, so only
/// that build checks them. The crate keeps its source-path `include_bytes!`.
/// OUT_DIR gets only `native_seed_marks.rs`: the mark list, then the size and
/// marks of each seed. `seed.rs` uses those marks only while the size and the
/// list equal its own, and a unit test rescans both seeds against them.
fn verify_native_seeds() {
    if std::env::var_os("CARGO_FEATURE_STD_SURFACE").is_none() {
        return;
    }
    let root = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let mut seeds = String::new();
    for dir in NATIVE_SEEDS.into_iter().chain([TOOL_IMAGES]) {
        // A folder counts with each file in it.
        println!("cargo:rerun-if-changed={dir}");
        let pinned = pins::pinned_files(&root.join(dir)).unwrap_or_else(|e| panic!("{e}"));
        if dir == TOOL_IMAGES {
            continue;
        }
        let Some((_, elf)) = pinned.iter().find(|(name, _)| name == "stage1.elf") else {
            panic!("{dir}/MANIFEST.txt has no `stage1.elf` size/sha256 row");
        };
        seeds.push_str(&format!("({}, {}), ", elf.len(), seed_marks_in(elf)));
    }
    let marks: Vec<String> = SEED_MARKS.iter().map(|m| format!("&{m:?}")).collect();
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let text = format!("([{}], [{seeds}])\n", marks.join(", "));
    std::fs::write(out.join("native_seed_marks.rs"), text).expect("write native_seed_marks.rs");
}

#[path = "build_support/pins.rs"]
mod pins;

#[path = "build_support/vid_source.rs"]
mod vid_source;

/// Fix the identity `src/version_id.rs` prints, as `MIND_VID_*`
/// compile-time values. The commit comes from git when the tree is the root of its
/// own work tree (`vid_source::pick_commit`), else from `MIND_BUILD_COMMIT`, else
/// it is `unknown`: a value that is not a full commit id is never printed.
/// The dirty flag is `vid_source::tracked_dirty`: a tracked file or the index differs
/// from the commit. A git call that fails gives `-dirty`, so an unreadable tree errs
/// towards it; an untracked file and a mode bit do not set it (cargo watches no path
/// for them). A tracked file that is removed is watched by its nearest folder that exists
/// (`vid_source::tracked_rerun_paths`), and the crate is built on each call while an entry
/// of the root is removed. Nothing here holds a time, a host name or a path, so two release
/// builds of one commit give one binary. This script re-runs when HEAD, its ref, the index
/// or any tracked file changes, so a stale commit or dirty flag is not carried into the
/// next build.
fn emit_version_id() {
    println!("cargo:rerun-if-env-changed=MIND_BUILD_COMMIT");
    let root = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let git = |args: &[&str]| vid_source::git_stdout(&root, args);
    let (commit, from_git) = vid_source::pick_commit(
        git(&["rev-parse", "--show-prefix"]).as_deref(),
        git(&["rev-parse", "HEAD"]).as_deref(),
        std::env::var("MIND_BUILD_COMMIT").ok().as_deref(),
    );
    let dirty = from_git && vid_source::tracked_dirty(&root);
    if from_git {
        for p in vid_source::git_rerun_paths(&root) {
            println!("cargo:rerun-if-changed={p}");
        }
        for p in vid_source::tracked_rerun_paths(&root) {
            println!("cargo:rerun-if-changed={p}");
        }
    }
    // Cargo spells a feature `std-surface` as `CARGO_FEATURE_STD_SURFACE`; no
    // feature of this crate has an underscore, so lowercasing and `_` -> `-` is exact.
    let mut features: Vec<String> = std::env::vars()
        .filter_map(|(k, _)| {
            k.strip_prefix("CARGO_FEATURE_")
                .map(|f| f.to_ascii_lowercase().replace('_', "-"))
        })
        .collect();
    features.sort_unstable();
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "unknown".to_string());
    let target = std::env::var("TARGET").unwrap_or_else(|_| "unknown".to_string());
    println!("cargo:rustc-env=MIND_VID_COMMIT={commit}");
    println!("cargo:rustc-env=MIND_VID_DIRTY={}", u8::from(dirty));
    println!("cargo:rustc-env=MIND_VID_PROFILE={profile}");
    println!("cargo:rustc-env=MIND_VID_FEATURES={}", features.join(","));
    println!("cargo:rustc-env=MIND_VID_TARGET={target}");
}

/// Ask the linker for a build ID in `mindc`, a hash of its content, on each host: the record of a
/// native build remembers the content of `mindc` only for a program that has one. The compilers of
/// some systems ask for it by themselves, others do not.
fn ask_for_a_build_id() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg-bins=-Wl,--build-id=sha1");
    }
}

fn main() {
    ask_for_a_build_id();
    generate_native_std_seed();
    emit_version_id();
    verify_native_seeds();
    if std::env::var("CARGO_FEATURE_FFI_EXAMPLES").is_ok() {
        println!("cargo:rerun-if-changed=examples/c/min.c");
        cc::Build::new()
            .file("examples/c/min.c")
            .warnings(false)
            .compile("mind_ffi_examples");
    }
}
