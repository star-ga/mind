// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Part of the MIND project (Machine Intelligence Native Design).

//! STRLIT-RODATA proofs 2 and 4: a module with no String literal keeps its mic@3 bytes and its MLIR
//! text. A literal-free path whose bytes differ has ONE class row (see the notes file), and it holds.
//! The CI keystone step runs this file beside `mic3_cli_emit`, which it was split from.

// The baselines are DATA built at 0105 (tests/fixtures/*.tsv), committed before the change; they
// are not pinned to HEAD. The literal-free MLIR/mic@3 baseline was built with mlir-build +
// std-surface + cross-module-imports (the std modules and `--emit-mlir` need all three) and with
// no `ffi-c-user`, which keeps only callable exports in mic@3 and adds C-ABI export wrappers to
// the MLIR: its rows exist only in that set, where the CI keystone step runs it. A bare
// `--no-default-features` build compiles a different file set and has no baseline.
#[cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]
mod common;

use std::path::PathBuf;

fn sha_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Classifier: does the source hold a String literal (expression, pattern or
/// print argument)? A parse failure falls back to "any double quote".
fn has_string_literal(src: &str) -> bool {
    match libmind::parser::parse(src) {
        // `assert cond, "message"` keeps its message as plain text on the node and
        // lowers it to a String literal (assert_trap), so it counts as a literal.
        Ok(m) => {
            let dump = format!("{m:?}");
            dump.contains("Str(\"") || dump.contains("msg: Some(\"")
        }
        Err(_) => src.contains('"'),
    }
}

#[cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports",
    not(feature = "ffi-c-user")
))]
mod gated {
    use super::common::{legs, require_mindc, scratch_dir};
    use super::{has_string_literal, repo_root, sha_hex};
    use libmind::ir::Instr;
    use libmind::ir::compact::v3::{emit_mic3, parse_mic3};
    use std::collections::HashMap;
    use std::process::Command;

    fn tempfile_path(name: &str) -> String {
        scratch_dir("mic3_unchanged_proofs")
            .join(format!("mindc_test_{name}"))
            .to_string_lossy()
            .into_owned()
    }

    fn walk_mind(dir: &std::path::Path, out: &mut Vec<String>) {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
            .map(|e| e.expect("entry").path())
            .collect();
        names.sort();
        for p in names {
            if p.is_dir() {
                walk_mind(&p, out);
            } else if p.extension().is_some_and(|e| e == "mind") {
                out.push(
                    p.strip_prefix(repo_root())
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
    }

    fn literal_free_files() -> Vec<String> {
        let mut all = Vec::new();
        for d in ["examples", "std", "tests"] {
            walk_mind(&repo_root().join(d), &mut all);
        }
        all.into_iter()
            .filter(|rel| {
                let src = std::fs::read_to_string(repo_root().join(rel)).unwrap_or_default();
                !has_string_literal(&src)
            })
            .collect()
    }

    /// `sha256:<hex>` of the artifact, or `err:<exit code>` when the compiler refuses.
    fn artifact(bin: &std::path::Path, rel: &str, flag: &str, tmp: &str) -> String {
        let mut cmd = Command::new(bin);
        cmd.current_dir(repo_root());
        if flag == "--emit-mic3" {
            cmd.args([rel, flag, tmp]);
        } else {
            cmd.args([rel, flag]);
        }
        let out = cmd.output().expect("run mindc");
        if !out.status.success() {
            return format!("err:{}", out.status.code().unwrap_or(-1));
        }
        if flag == "--emit-mic3" {
            format!(
                "sha256:{}",
                sha_hex(&std::fs::read(tmp).expect("mic3 output"))
            )
        } else {
            format!("sha256:{}", sha_hex(&out.stdout))
        }
    }

    /// (mic@3 digest, MLIR digest) of a path.
    type D = (String, String);

    /// A row of `tests/fixtures/strlit_unchanged_rebless.tsv`: path, the digests that the compiler
    /// under test builds (pinned), class, the 0105 digests (None: the baseline digests are they).
    type Row = (String, D, String, Option<D>);

    /// The module as the 0105 compiler names its record allocator (the walk of
    /// tests/alloc_checked_support/rows.rs).
    fn rename_back(instrs: &mut [Instr]) {
        for i in instrs {
            match i {
                Instr::Call { name, .. } if name == "__mind_alloc_checked" => {
                    *name = "__mind_alloc".into()
                }
                Instr::FnDef { body, .. } | Instr::Region { body, .. } => rename_back(body),
                Instr::While {
                    cond_instrs, body, ..
                } => [cond_instrs, body].into_iter().for_each(|b| rename_back(b)),
                Instr::If {
                    cond_instrs,
                    then_instrs,
                    else_instrs,
                    ..
                } => [cond_instrs, then_instrs, else_instrs]
                    .into_iter()
                    .for_each(|b| rename_back(b)),
                _ => {}
            }
        }
    }

    fn class_rows(text: &str) -> Vec<Row> {
        let mut seen = std::collections::HashSet::new();
        let is_sha = |d: &str| d.strip_prefix("sha256:").is_some_and(|h| h.len() == 64);
        let d = |a: &str, b: &str| (a.to_string(), b.to_string());
        let rows: Vec<Row> = text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
            .map(|l| {
                let c: Vec<&str> = l.split('\t').collect();
                assert_eq!(c.len(), 7, "{l:?}: a class row has 7 columns");
                assert!(seen.insert(c[0]), "{}: two class rows", c[0]);
                assert!(!c[4].trim().is_empty(), "{}: the reason is empty", c[0]);
                let old = (c[5] != "-" || c[6] != "-").then(|| {
                    assert!(is_sha(c[5]) && is_sha(c[6]), "{}: 0105 digests", c[0]);
                    d(c[5], c[6])
                });
                (c[0].into(), d(c[1], c[2]), c[3].into(), old)
            })
            .collect();
        assert!(!rows.is_empty(), "no class row");
        rows
    }

    /// The record-site flag and the digests of a path with the checked allocator named back (mic@3
    /// by structure; MLIR by text, the repeated allocator declaration line kept once).
    fn back(bin: &std::path::Path, rel: &str, tmp: &str) -> (bool, D) {
        let run = |flag: &str| {
            let mut cmd = Command::new(bin);
            cmd.current_dir(repo_root()).arg(rel).arg(flag);
            if flag == "--emit-mic3" {
                cmd.arg(tmp);
            }
            cmd.output().expect("run mindc")
        };
        let (m, l) = (run("--emit-mic3"), run("--emit-mlir"));
        let err = |o: &std::process::Output| format!("err:{}", o.status.code().unwrap_or(-1));
        let h = |b: &[u8]| format!("sha256:{}", sha_hex(b));
        let (mut site, mut mic3, mut mlir) = (false, err(&m), err(&l));
        if m.status.success() {
            let bytes = std::fs::read(tmp).expect("mic3 output");
            let mut module = parse_mic3(&bytes).expect("parse mic3");
            rename_back(&mut module.instrs);
            (site, mic3) = (
                bytes.windows(20).any(|w| w == b"__mind_alloc_checked"),
                h(&emit_mic3(&module)),
            );
        }
        if l.status.success() {
            let mut decl = false;
            let text = String::from_utf8(l.stdout).expect("MLIR text");
            let text: String = text
                .replace("__mind_alloc_checked", "__mind_alloc")
                .split_inclusive('\n')
                .filter(|l| {
                    let d = l.trim_end() == "  func.func private @__mind_alloc(i64) -> i64";
                    !(d && std::mem::replace(&mut decl, true))
                })
                .collect();
            mlir = h(text.as_bytes());
        }
        (site, (mic3, mlir))
    }

    /// The problem of one class row, if any. `got`: the compiler under test (the row pins it);
    /// `want`: the baseline row (None for a new path); `back`: `got` with the callee named back.
    fn judge(r: &Row, got: &D, want: Option<&D>, back: &(bool, D)) -> Option<String> {
        let ((site, b), err) = (back, got.0.starts_with("err:"));
        let refusal = |w: &D| w.0 == "err:101" || r.0.contains("_lane_refusals/");
        let ok = *got == r.1
            && match (r.2.as_str(), want, &r.3) {
                (_, Some(w), _) if w == got => false,
                ("alloc_or_trap", Some(w), None) => *site && b == w,
                ("source", Some(w), Some(d)) => d != w && b == d,
                ("new", None, d) => !err && d.as_ref().is_none_or(|d| b == d),
                ("form", Some(w), None) => w != got && !err,
                ("method", Some(w), None) => w != got && !err && legs::sum_file(&r.0),
                ("value", Some(w), None) => w != got && !err && !r.0.starts_with("std/"),
                ("refused", Some(w), None) => w != got && err && refusal(w),
                ("kernel", Some(w), None) => got.0 == w.0 && got.1 != w.1 && r.0 == "std/blas.mind",
                _ => false,
            };
        (!ok).then(|| format!("{r:?} site {site} got {got:?} renamed back {b:?} baseline {want:?}"))
    }

    /// `f(path, scratch file)` for each item, on six workers (each has its own scratch file).
    fn par_map<T: Send>(items: &[String], tag: &str, f: impl Fn(&str, &str) -> T + Sync) -> Vec<T> {
        let slots: Vec<_> = items.iter().map(|_| std::sync::Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for w in 0..6 {
                let (slots, next, f) = (&slots, &next, &f);
                sc.spawn(move || {
                    let tmp = tempfile_path(&format!("{tag}_{w}.mic3"));
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if i >= items.len() {
                            break;
                        }
                        *slots[i].lock().unwrap() = Some(f(&items[i], &tmp));
                    }
                    let _ = std::fs::remove_file(&tmp);
                });
            }
        });
        let done = |m: std::sync::Mutex<Option<T>>| m.into_inner().unwrap().expect("slot");
        slots.into_iter().map(done).collect()
    }

    pub fn unchanged_bytes() {
        let bin = require_mindc();
        let files = literal_free_files();
        let rows: Vec<String> = par_map(&files, "strlit_unchanged", |rel, tmp| {
            let a = |flag| artifact(&bin, rel, flag, tmp);
            format!("{rel}\t{}\t{}", a("--emit-mic3"), a("--emit-mlir"))
        });
        if let Ok(dst) = std::env::var("STRLIT_UNCHANGED_BLESS") {
            std::fs::write(dst, rows.join("\n") + "\n").expect("write baseline");
        } else {
            let digests = |text: &str| -> HashMap<String, D> {
                let cols = |l: &str| l.split('\t').map(String::from).collect::<Vec<_>>();
                text.lines()
                    .map(|l| (cols(l)[0].clone(), (cols(l)[1].clone(), cols(l)[2].clone())))
                    .collect()
            };
            let read = |f: &str| std::fs::read_to_string(repo_root().join(f)).expect(f);
            let (want, got) = (
                digests(&read("tests/fixtures/strlit_unchanged_baseline.tsv")),
                digests(&rows.join("\n")),
            );
            // Controls: the set is non-empty and holds compiled artifacts, not only refusals.
            assert!(
                rows.len() > 100,
                "literal-free set too small: {}",
                rows.len()
            );
            assert!(
                rows.iter().any(|r| r.contains("\tsha256:")),
                "no compiled row"
            );
            let classes = class_rows(&read("tests/fixtures/strlit_unchanged_rebless.tsv"));
            let new = classes.iter().filter(|r| r.2 == "new").count();
            assert_eq!(
                rows.len(),
                want.len() + new,
                "literal-free file set differs from the baseline"
            );
            let listed: HashMap<_, _> = classes.iter().map(|r| (r.0.as_str(), r)).collect();
            let mut bad: Vec<String> = Vec::new();
            for p in want.keys().filter(|p| !got.contains_key(*p)) {
                bad.push(format!("{p}: a baseline path left the literal-free set"));
            }
            for (p, _) in got.iter().filter(|(p, g)| want.get(*p) != Some(*g)) {
                if !listed.contains_key(p.as_str()) {
                    bad.push(format!(
                        "{p}: bytes moved for a module with no String literal, no class row"
                    ));
                }
            }
            for r in classes.iter().filter(|r| !got.contains_key(&r.0)) {
                bad.push(format!(
                    "{}: a class row names a path outside the literal-free set",
                    r.0
                ));
            }
            assert!(bad.is_empty(), "class rows: {bad:#?}");
            let named: Vec<String> = classes.iter().map(|r| r.0.clone()).collect();
            let backs = par_map(&named, "strlit_back", |rel, tmp| back(&bin, rel, tmp));
            for (r, b) in classes.iter().zip(&backs) {
                bad.extend(judge(r, &got[&r.0], want.get(&r.0), b));
            }
            assert!(bad.is_empty(), "class row proofs: {bad:#?}");
        }
    }
}

#[cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports",
    not(feature = "ffi-c-user")
))]
#[test]
fn mic3_and_mlir_bytes_unchanged_without_literal() {
    gated::unchanged_bytes();
}

#[test]
fn identity_rebless_only_for_literal_modules() {
    let root = repo_root().join("tests/cross_substrate_identity");
    let base =
        std::fs::read_to_string(repo_root().join("tests/fixtures/identity_baseline_0105.tsv"))
            .expect("identity baseline TSV");
    let rebless =
        std::fs::read_to_string(repo_root().join("tests/fixtures/identity_rebless_0106.tsv"))
            .unwrap_or_default();
    let rebless: Vec<Vec<&str>> = rebless
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| l.split('\t').collect())
        .collect();
    let mut checked = 0;
    for line in base.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        let (name, old) = (cols[0], cols[1]);
        let now =
            sha_hex(&std::fs::read(root.join(name).join("reference_hashes.toml")).expect("hashes"));
        checked += 1;
        if now == old {
            continue;
        }
        // workload, source .mind, old sha, new sha, reason
        let row = rebless
            .iter()
            .find(|r| r[0] == name)
            .unwrap_or_else(|| panic!("{name}: reference hashes changed with no re-bless row"));
        assert_eq!(row.len(), 5, "{name}: re-bless row needs 5 columns");
        assert_eq!(
            (row[2], row[3]),
            (old, now.as_str()),
            "{name}: re-bless row hashes"
        );
        assert!(
            !row[4].trim().is_empty(),
            "{name}: re-bless reason is empty"
        );
        let src = std::fs::read_to_string(repo_root().join(row[1])).expect("workload source");
        assert!(
            has_string_literal(&src),
            "{name}: re-bless of a module with no String literal"
        );
    }
    assert!(checked >= 30, "identity baseline too small: {checked}");
}

/// The MLIR text made from the decoded bytes of a module equals the text made from the live module.
/// The text is a function of the module, so two modules with equal bytes then have one text: a fact
/// that the back end reads is in the bytes, and the `trace_hash` binds it. `KNOWN` names the modules
/// that break the rule today: the types of parameters and results are not in the bytes. With the
/// types of the source in the decoded module their texts must be equal, so no other fact is missing.
/// A new name is red until it has its row, and a listed module whose texts became equal without the
/// types is red until its line goes.
#[cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]
mod decoded_text {
    use super::common::require_mindc;
    use super::repo_root;
    use libmind::ast::{Node, TypeAnn};
    use libmind::ir::compact::v3::parse_mic3;
    use libmind::ir::{IRModule, Instr};
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::Path;
    use std::process::Command;

    const KNOWN: &str = "tests/fixtures/mic3_decoded_mlir_known.tsv";
    /// The exact number of modules with a live text on 2026-12-23, without `RELEASE_ONLY`: a module
    /// that stops to build is red. Raise it when a new module builds.
    const MIN_COMPARED: usize = 1_619;
    /// An unlisted module of the corpus for the planted fault.
    const PLANT: &str = "examples/collatz.mind";
    /// A listed module for the planted fault.
    const LISTED_PLANT: &str = "examples/cos_dottie.mind";

    /// The compiler in MIND: a `mindc` with debug assertions needs minutes for its MLIR text, so this
    /// one file is compared in a release run only (the self-host job of CI).
    const RELEASE_ONLY: &str = "examples/mindc_mind/main.mind";

    /// The text of the MLIR back end, or None when it refuses the module.
    type Text = Option<String>;

    /// The mic@3 bytes and the live MLIR text of `rel`; None when the compiler writes no module.
    fn live(bin: &Path, rel: &str, tmp: &str) -> Option<(Vec<u8>, Text)> {
        let _ = std::fs::remove_file(tmp);
        let out = Command::new(bin)
            .current_dir(repo_root())
            .args([rel, "--emit-mic3", tmp, "--emit-mlir"])
            .output()
            .expect("run mindc");
        let bytes = std::fs::read(tmp).ok()?;
        let text = String::from_utf8(out.stdout).expect("MLIR text");
        Some((bytes, out.status.success().then_some(text)))
    }

    /// The MLIR text of a decoded module, on a stack for the deepest body, as `mindc` prints it.
    fn text_of(mut module: IRModule) -> Text {
        std::thread::Builder::new()
            .stack_size(1 << 29)
            .spawn(move || libmind::mlir::compile_ir_to_mlir_text(&mut module).ok())
            .expect("spawn")
            .join()
            .expect("the back end returns")
            .map(|t| t + "\n")
    }

    /// The first line that differs, for the report.
    fn first_difference(a: &Text, b: &Text) -> String {
        let (Some(a), Some(b)) = (a, b) else {
            let side = |t: &Text| if t.is_some() { "a text" } else { "a refusal" };
            return format!("live: {}, decoded: {}", side(a), side(b));
        };
        let at = a.lines().zip(b.lines()).find(|(x, y)| x != y);
        at.map_or("one text is longer".into(), |(x, y)| {
            format!("live `{}`, decoded `{}`", x.trim(), y.trim())
        })
    }

    fn known_rows(text: &str) -> BTreeMap<String, String> {
        let mut rows = BTreeMap::new();
        for l in text.lines().filter(|l| !l.starts_with('#')) {
            let (name, reason) = l.split_once('\t').expect("a row is name, tab, reason");
            assert!(!reason.trim().is_empty(), "{name}: the reason is empty");
            assert!(
                rows.insert(name.into(), reason.into()).is_none(),
                "{name}: two rows"
            );
        }
        rows
    }

    /// Put the types of the functions of `src` into the module, those of its std imports first.
    fn add_source_types(src: &str, module: &mut IRModule) {
        fn add(items: &[Node], module: &mut IRModule) {
            for item in items {
                match item {
                    Node::Import { path, .. } if path.len() == 2 && path[0] == "std" => {
                        let file = repo_root().join(format!("std/{}.mind", path[1]));
                        add_source_types(&std::fs::read_to_string(file).expect("std"), module);
                    }
                    Node::Block { stmts, .. } => add(stmts, module),
                    Node::FnDef(f, _) => {
                        let params = f.params.iter().map(|p| p.ty.clone()).collect();
                        let types = (params, f.ret_type.clone());
                        module.fn_signatures.insert(f.name.clone(), types);
                    }
                    _ => {}
                }
            }
        }
        add(&libmind::parser::parse(src).expect("parse").items, module);
    }

    /// The reason of a listed module whose LIVE text is wrong: an import of a neighbour file hides the
    /// signature of a std function with an `f64`, and the call gets `i64`. mlir-opt refuses such a text; a
    /// project build is right. The number of these rows only goes down.
    const LIVE_WRONG: &str = "the live text of the file alone is wrong";
    const LIVE_WRONG_ROWS: usize = 6;

    /// The first difference of two texts, and the one that stays with the types of the source.
    type Differs = (String, Option<String>);

    /// The problems of a run: `differs` holds the modules with two texts.
    fn judge(
        differs: &BTreeMap<String, Differs>,
        equal: &BTreeSet<String>,
        known: &BTreeMap<String, String>,
    ) -> Vec<String> {
        let new = differs.iter().filter(|(n, _)| !known.contains_key(*n));
        let mut bad: Vec<String> = new
            .map(|(n, (d, _))| format!("{n}: a fact of the module is not in its bytes: {d}"))
            .collect();
        let wrong = |n: &String| known.get(n).is_some_and(|r| r.starts_with(LIVE_WRONG));
        bad.extend(
            differs
                .iter()
                .filter_map(|(n, (_, typed))| match (typed, wrong(n)) {
                    (Some(d), false) => Some(format!(
                        "{n}: the types of the source do not close the difference: {d}"
                    )),
                    (None, true) => {
                        Some(format!("{n}: the live text is right now, change its line"))
                    }
                    _ => None,
                }),
        );
        if known.keys().filter(|n| wrong(n)).count() > LIVE_WRONG_ROWS {
            bad.push(format!(
                "more than {LIVE_WRONG_ROWS} rows say: {LIVE_WRONG}"
            ));
        }
        for n in known.keys().filter(|n| !differs.contains_key(*n)) {
            bad.push(if equal.contains(n) {
                format!("{n}: the texts are equal now, remove its line from {KNOWN}")
            } else {
                format!("{n}: a line of {KNOWN} names no compared module")
            });
        }
        bad
    }

    /// The tracked `.mind` files of the corpus.
    fn corpus() -> Vec<String> {
        let out = Command::new("git")
            .current_dir(repo_root())
            .args(["ls-files", "--", "examples", "std", "tests", "tools"])
            .output()
            .expect("git ls-files");
        assert!(out.status.success(), "git ls-files failed");
        let names = String::from_utf8(out.stdout).expect("utf-8 paths");
        let mind = names.lines().filter(|l| l.ends_with(".mind"));
        mind.map(String::from).collect()
    }

    /// Whether `rel` has a live text, and how the decoded text differs; None for no module. `plant`
    /// changes the decoded module.
    fn compare(
        bin: &Path,
        rel: &str,
        tmp: &str,
        plant: fn(&mut IRModule),
    ) -> Option<(bool, Option<Differs>)> {
        let (bytes, live) = live(bin, rel, tmp)?;
        let difference = |types: Option<&str>| {
            let mut module = parse_mic3(&bytes).expect("the bytes of mindc decode");
            plant(&mut module);
            if let Some(src) = types {
                add_source_types(src, &mut module);
            }
            let decoded = text_of(module);
            (decoded != live).then(|| first_difference(&live, &decoded))
        };
        let differs = difference(None).map(|at| {
            let src = std::fs::read_to_string(repo_root().join(rel)).expect("source");
            (at, difference(Some(&src)))
        });
        Some((live.is_some(), differs))
    }

    #[test]
    fn decoded_bytes_give_the_text_of_the_live_module() {
        let bin = require_mindc();
        let mut files = corpus();
        assert!(files.iter().any(|f| f == RELEASE_ONLY), "{RELEASE_ONLY}");
        if cfg!(debug_assertions) {
            println!("decoded text: {RELEASE_ONLY} is compared in a release run only");
            files.retain(|f| f != RELEASE_ONLY);
        }
        let dir = super::common::scratch_dir("mic3_decoded_text");
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = |w: usize| {
            let tmp = dir.join(format!("{w}.mic3")).to_string_lossy().into_owned();
            let take = || files.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
            std::iter::from_fn(take)
                .map(|rel| (rel.clone(), compare(&bin, rel, &tmp, |_| {})))
                .collect::<Vec<_>>()
        };
        let texts: Vec<_> = std::thread::scope(|sc| {
            let work = &work;
            let workers: Vec<_> = (0..6).map(|w| sc.spawn(move || work(w))).collect();
            let done = workers.into_iter().flat_map(|w| w.join().expect("worker"));
            done.collect()
        });
        let (mut differs, mut equal, mut compared) = (BTreeMap::new(), BTreeSet::new(), 0);
        for (rel, row) in texts {
            match row {
                Some((has_text, Some(at))) => {
                    compared += usize::from(has_text);
                    differs.insert(rel, at);
                }
                Some((true, None)) => {
                    compared += 1;
                    equal.insert(rel);
                }
                _ => {}
            }
        }
        println!(
            "decoded text: {compared} modules compared, {} differ",
            differs.len()
        );
        if let Ok(dst) = std::env::var("MIC3_DECODED_TEXT_REPORT") {
            let rows: String = differs
                .iter()
                .map(|(n, (d, _))| format!("{n}\t{d}\n"))
                .collect();
            std::fs::write(dst, rows).expect("write the report");
        }
        assert!(compared >= MIN_COMPARED, "only {compared} modules compared");
        assert!(
            equal.contains(PLANT),
            "{PLANT}: the plant needs equal texts"
        );
        let known = std::fs::read_to_string(repo_root().join(KNOWN)).expect(KNOWN);
        let bad = judge(&differs, &equal, &known_rows(&known));
        assert!(bad.is_empty(), "{} problems: {bad:#?}", bad.len());
    }

    #[test]
    fn a_changed_fact_in_the_decoded_module_is_seen() {
        let bin = require_mindc();
        let dir = super::common::scratch_dir("mic3_decoded_plant");
        let tmp = dir.join("plant.mic3").to_string_lossy().into_owned();
        let run = |rel: &str, plant: fn(&mut IRModule)| {
            let (has_text, differs) = compare(&bin, rel, &tmp, plant).expect("a module");
            assert!(has_text, "{rel}: a live text");
            differs
        };
        let none = |_: &mut IRModule| {};
        let change_type = |m: &mut IRModule| {
            let sig = m.instrs.iter().find_map(|i| match i {
                Instr::FnDef { name, params, .. } if !params.is_empty() => {
                    Some((name.clone(), params.len()))
                }
                _ => None,
            });
            let (name, n) = sig.expect("a function with a parameter");
            let types = (vec![TypeAnn::ScalarU32; n], Some(TypeAnn::ScalarI64));
            m.fn_signatures.insert(name, types);
        };
        assert!(run(PLANT, none).is_none(), "the control is equal");
        assert!(run(PLANT, change_type).is_some(), "a type is not seen");

        // A listed module differs, and the types of its source close the difference. When another
        // fact is lost too, they do not.
        let (_, typed) = run(LISTED_PLANT, none).expect("a listed module differs");
        assert_eq!(typed, None, "the types close it");
        let lose_a_body = |m: &mut IRModule| {
            let body = m.instrs.iter_mut().find_map(|i| match i {
                Instr::FnDef { body, .. } if !body.is_empty() => Some(body),
                _ => None,
            });
            body.expect("a function with a body").clear();
        };
        let (_, typed) = run(LISTED_PLANT, lose_a_body).expect("it differs");
        assert!(
            typed.is_some(),
            "a lost body in a listed module is not seen"
        );
    }

    #[test]
    fn the_known_list_only_gets_shorter() {
        let why = |n: &str| (n.to_string(), "why".to_string());
        let equal = BTreeSet::from(["b".to_string()]);
        let differs = |typed: Option<String>| BTreeMap::from([("a".into(), ("at".into(), typed))]);
        let said = |known: &[&str]| {
            let known = known.iter().map(|n| why(n)).collect();
            judge(&differs(None), &equal, &known)
        };
        assert!(said(&["a"]).is_empty());
        assert!(said(&[])[0].contains("not in its bytes"), "a new name");
        assert!(
            said(&["a", "b"])[0].contains("remove its line"),
            "an equal module"
        );
        assert!(
            said(&["a", "c"])[0].contains("no compared module"),
            "a gone module"
        );
        let other = judge(
            &differs(Some("x".into())),
            &equal,
            &BTreeMap::from([why("a")]),
        );
        assert!(
            other[0].contains("do not close"),
            "another lost fact in a listed module"
        );
        let live = BTreeMap::from([("a".to_string(), format!("{LIVE_WRONG}: row 739"))]);
        assert!(judge(&differs(Some("x".into())), &equal, &live).is_empty());
        assert!(
            judge(&differs(None), &equal, &live)[0].contains("right now"),
            "a repaired live text"
        );
        let many = (0..=LIVE_WRONG_ROWS).map(|i| (format!("m{i}"), LIVE_WRONG.to_string()));
        assert!(
            judge(&BTreeMap::new(), &equal, &many.collect())
                .iter()
                .any(|b| b.contains("more than")),
            "one row more"
        );
    }
}
