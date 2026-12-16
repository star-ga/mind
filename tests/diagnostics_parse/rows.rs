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

// Parser limit and host stack: the parser refuses nesting past 256 levels
// (`MAX_PARSE_DEPTH`, src/parser/limits.rs) and a tree taller than 200 chain links
// (`MAX_HEIGHT`) with E1108. Both binaries compile on one thread with a fixed stack, so
// every test that goes deep runs a binary and sets no stack size, in either profile;
// `host_stack_does_not_matter` runs the boundary under `ulimit -s 1024`.
//
// R-DEPTH (docs/errors.md): a level is one open form (the body block of an item, a
// block, a parenthesis, an argument list, an index, a prefix operator, a `&` type, an
// `else if` link); a name, a literal, a statement keyword and an item header are none.
// A row of `tests/fixtures/parse_depth_rows.tsv` gives the source of a shape and `w`,
// the count of levels that are open around it, so `k_max`, the deepest `k` that
// parses, is `256 - w` and `k_max + 1` is the first refusal. A shape is
// `(name, source for k levels, k_max)`.
pub(super) type Source = Box<dyn Fn(usize) -> String>;
/// `(name, source for k levels, k_max, the `:line:col:` of the first refusal)`.
pub(super) type Shape = (String, Source, usize, Option<String>);
pub(super) const LEVELS: usize = 256;

fn depth_shapes() -> Vec<Shape> {
    let tsv = include_str!("../fixtures/parse_depth_rows.tsv");
    // deferred: an array, struct or map literal and a `let` tuple lower only with
    // `std-surface` (row LOWER-ARRAYLIT), a `for` lowers only with it, and `loop`, `while`,
    // `region` and `invariant` parse only with it, so those rows run in the featured builds.
    let lit = |l: &&str| {
        [
            "empty_array",
            "empty_struct",
            "empty_map",
            "empty_let_tuple",
            "for_",
            "loop_break",
            "while_break",
            "region_",
            "nested_invariant",
        ]
        .iter()
        .any(|n| l.starts_with(n))
    };
    let skip = |l: &&str| l.starts_with('#') || (!cfg!(feature = "std-surface") && lit(l));
    let rows = tsv.lines().filter(|l| !skip(l));
    rows.map(|line| {
        let f: Vec<String> = line.split('\t').map(|s| s.replace("\\n", "\n")).collect();
        let k_max = LEVELS - f[1].parse::<usize>().expect("w");
        let (name, at) = (f[0].clone(), f[2].parse::<usize>().expect("at"));
        let (head, open) = (f[3].len(), f[4].len());
        let source = move |k: usize| {
            format!(
                "{}{}{}{}{}",
                f[3],
                f[4].repeat(k),
                f[5],
                f[6].repeat(k),
                f[7]
            )
        };
        // The refused token: `at` bytes into repetition k_max + 1 of `open`.
        let text = source(k_max + 1);
        let off = head + k_max * open + at;
        let line = 1 + text[..off].matches('\n').count();
        let col = 1 + text[..off]
            .rsplit('\n')
            .next()
            .map_or(0, |l| l.chars().count());
        (
            name,
            Box::new(source) as Source,
            k_max,
            Some(format!(":{line}:{col}:")),
        )
    })
    .collect()
}

pub(super) fn depth_shape(name: &str) -> Shape {
    depth_shapes()
        .into_iter()
        .find(|s| s.0 == name)
        .expect("shape")
}

pub(super) const MINDC: &str = env!("CARGO_BIN_EXE_mindc");
const MIND: &str = env!("CARGO_BIN_EXE_mind");

/// Run `bin` and return its exit status with stdout and stderr joined. `kib` limits
/// the main-thread stack with `ulimit -s` (Linux only: macOS caps the hard limit and
/// Windows has no `sh`).
pub(super) fn run(bin: &str, kib: Option<u32>, args: &[&str]) -> (Option<i32>, String) {
    let mut cmd = match kib.filter(|_| cfg!(target_os = "linux")) {
        Some(kib) => {
            let mut c = std::process::Command::new("sh");
            c.args(["-c", &format!("ulimit -s {kib} && exec \"$0\" \"$@\"")]);
            c.arg(bin);
            c
        }
        None => std::process::Command::new(bin),
    };
    let out = cmd.args(args).output().expect("spawn");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code(), text)
}

/// `mindc check` over `src`: its status and diagnostics.
pub(super) fn check_src(src: &str) -> (Option<i32>, String) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("probe.mind");
    std::fs::write(&path, src).expect("write source");
    run(MINDC, None, &["check", path.to_str().expect("utf-8 path")])
}

/// The shapes whose source `mindc` compiles to mic@3 at the limit; the others parse
/// but need not type-check.
fn compiles(name: &str) -> bool {
    matches!(
        name,
        "paren"
            | "block"
            | "else_if"
            | "add"
            | "as"
            | "and"
            | "or"
            | "arms"
            | "deep_add"
            | "deep_and"
            | "deep_block"
    )
}

/// Run every compiler path over `source(k)` for `k` at the limit, one past it and a
/// 100,000 bomb. A path ends in a status, never a signal or a panic. The limit
/// compiles; the other two give exit 1, `E1108` with the `refusal` text and no
/// artifact, also for `build` on the native backend, with no hint to the MLIR one.
pub(super) fn probe(kib: Option<u32>, (name, source, k_max, place): Shape, refusal: &str) {
    let dir = tempfile::tempdir().expect("tempdir");
    let name = name.as_str();
    for (tag, k) in [("limit", k_max), ("past", k_max + 1), ("bomb", 100_000)] {
        let out = dir.path().join(format!("{name}_{tag}.mic3"));
        let out = out.to_str().expect("utf-8 path");
        let path = dir.path().join(format!("{name}_{tag}.mind"));
        std::fs::write(&path, source(k)).expect("write source");
        let path = path.to_str().expect("utf-8 path");
        let bin = format!("{path}.bin");
        let mut paths = vec![vec!["check", path]];
        // deferred: lowering panics on an unknown variant pattern, so those rows only `check` here.
        if tag != "limit"
            || !name.starts_with("empty_payload") && !name.starts_with("empty_variant")
        {
            paths.push(vec![path, "--emit-mic3", out]);
        }
        if tag != "limit" {
            paths.push(vec!["build", path, "--emit", "binary", "--out", &bin]);
        }
        if tag == "limit" && matches!(name, "block" | "else_if") {
            let (code, text) = run(MINDC, kib, &["fmt", path]);
            assert_eq!(code, Some(0), "{name} fmt: {text}");
        }
        for args in paths {
            let (code, text) = run(MINDC, kib, &args);
            let what = format!("{name} {tag} {args:?}\n{text}");
            assert!(code.is_some(), "killed by a signal: {what}");
            assert!(!text.contains("panicked"), "{what}");
            if tag == "limit" {
                assert!(!text.contains("E1108"), "{what}");
                // `check` also asks for canonical formatting: only the block shapes keep
                // their nesting through `fmt`, so only they check clean.
                let emit = args[0] == path;
                let clean = args[0] == "check" && matches!(name, "block" | "else_if");
                if clean || (emit && compiles(name)) {
                    assert_eq!(code, Some(0), "{what}");
                }
            } else {
                assert_eq!(code, Some(1), "{what}");
                assert!(text.contains("E1108") && text.contains(refusal), "{what}");
                assert!(!text.contains("Select the MLIR backend"), "{what}");
                assert_no_artifact(&bin, &what);
                assert_no_artifact(out, &what);
                // `check` names the refused token: the one that opens level 257.
                let line = text.lines().find(|l| l.contains("E1108")).unwrap_or("");
                if let (Some(place), "check", "past") = (&place, args[0], tag) {
                    assert!(line.contains(place.as_str()), "want {place}: {what}");
                }
            }
        }
    }
}

/// A refused compile leaves no file at `path`.
fn assert_no_artifact(path: &str, what: &str) {
    assert!(!std::path::Path::new(path).exists(), "artifact: {what}");
}

/// The control of `assert_no_artifact`: a planted file makes it fail.
#[test]
fn artifact_assert_sees_a_planted_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let planted = dir.path().join("planted.mic3");
    std::fs::write(&planted, b"x").expect("plant");
    let path = planted.to_str().expect("utf-8 path").to_string();
    assert!(std::panic::catch_unwind(|| assert_no_artifact(&path, "control")).is_err());
}

/// The documented stack of the compile thread (docs/errors.md).
#[test]
fn compile_stack_is_the_documented_size() {
    let mib = if cfg!(debug_assertions) { 256 } else { 16 };
    assert_eq!(libmind::parser::limits::COMPILE_STACK, mib << 20);
}

#[test]
fn nesting_limit_boundary_is_pinned() {
    const DEEP: &str = "nesting is deeper than the parser limit of 256";
    for shape in depth_shapes() {
        probe(None, shape, DEEP);
    }
    // The refusal sits on the token that opens level 257: the 256th `(` of `return (((...`
    // (the body block is level 1), at column `11 + 256`, however many follow it.
    let paren = depth_shape("paren").1;
    for k in [256, 257, 100_000] {
        let (_, text) = check_src(&paren(k));
        assert!(text.contains(":2:267:"), "k={k}: {text}");
    }
    // An empty form is refused at its own opening token: `()` inside 255 parentheses.
    let unit = depth_shape("empty_unit").1;
    let (_, text) = check_src(&unit(255));
    assert!(text.contains(":2:268:"), "{text}");
}

/// Each position that holds one level: a `return` of 255 parentheses in `main` is 256
/// levels with the body block (T096) and 256 is 257 (T097); a const initializer and
/// a bare `mind eval` expression start at level 0.
#[test]
fn boundary_fixtures_t096_and_t097() {
    let paren = depth_shape("paren").1;
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("o.mic3");
    let out = out.to_str().expect("utf-8 path");
    for (k, want) in [(254, 0), (255, 0), (256, 1)] {
        let path = dir.path().join(format!("t{k}.mind"));
        std::fs::write(&path, paren(k)).expect("write source");
        let path = path.to_str().expect("utf-8 path");
        let (code, text) = run(MINDC, None, &[path, "--emit-mic3", out]);
        assert_eq!(code, Some(want), "k={k}: {text}");
        assert_eq!(text.contains("E1108"), want == 1, "k={k}: {text}");
    }
    // The deep-nesting source: 254 parentheses in the body of `main`, native, exits 1.
    #[cfg(all(target_os = "linux", feature = "std-surface"))]
    {
        let path = dir.path().join("dn69.mind");
        std::fs::write(&path, paren(254)).expect("write source");
        let img = dir.path().join("dn69.bin");
        let (p, i) = (path.to_str().expect("utf-8"), img.to_str().expect("utf-8"));
        let (code, text) = run(MINDC, None, &["build", p, "--emit", "binary", "--out", i]);
        assert_eq!(code, Some(0), "{text}");
        let status = std::process::Command::new(&img).status().expect("run");
        assert_eq!(status.code(), Some(1));
    }
}

/// The boundary of every shape on a host stack of 1 MiB.
#[cfg(target_os = "linux")]
#[test]
fn host_stack_does_not_matter() {
    for shape in depth_shapes()
        .into_iter()
        .chain(super::chains::chain_shapes())
    {
        probe(Some(1024), shape, "parser limit of");
    }
    // 256 KiB holds none of these compiles on a main thread, in a release build too.
    let deep_add = super::chains::chain_shapes()
        .into_iter()
        .find(|s| s.0 == "deep_add");
    for shape in [depth_shapes().remove(0), deep_add.expect("deep_add shape")] {
        probe(Some(256), shape, "parser limit of");
    }
}

/// The `mind` binary reads source with the same parser on the same fixed stack: a
/// bare expression starts at level 0, a `main` source holds one level more, and every
/// row of the fixture runs through `mind eval`. A parse error of `mind` has status 2,
/// the status of `mind eval "("`, for E1108 too.
#[test]
fn mind_binary_has_the_same_limit() {
    let eval = |src: String| run(MIND, None, &["eval", &src]);
    let (unclosed, _) = eval("(".into());
    assert_eq!(unclosed, Some(2), "a parse error of `mind eval`");
    let bare: Shape = (
        "bare".into(),
        Box::new(|k| format!("{}1{}", "(".repeat(k), ")".repeat(k))),
        LEVELS,
        None,
    );
    for (what, src, k_max, _) in std::iter::once(bare).chain(depth_shapes()) {
        let (code, text) = eval(src(k_max));
        assert!(code.is_some(), "{what} k={k_max}: {text}");
        // deferred: a closure value has no lowering (it panics in `mind eval`), so a limit row
        // only has to end in a status without E1108; the refusals below also never panic.
        assert!(!text.contains("E1108"), "{what}: {text}");
        // Linux caps ONE argument at 128 KiB and Windows caps the whole command line at 32,767
        // characters: only the bare expression goes deep, to 20,000, and to 15,000 on Windows.
        let bare_deep = if cfg!(windows) { 15_000 } else { 20_000 };
        let deeper = if what == "bare" { bare_deep } else { k_max + 1 };
        for k in [k_max + 1, deeper] {
            let (code, text) = eval(src(k));
            assert_eq!(code, unclosed, "{what} k={k}: {text}");
            assert!(text.contains("E1108"), "{what} k={k}: {text}");
            assert!(!text.contains("panicked"), "{what} k={k}: {text}");
        }
    }
}
