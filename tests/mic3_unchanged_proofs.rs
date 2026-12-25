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

    /// The record-site flag and the digests of a path with the checked allocator named back and
    /// without the types of its signatures, which the 0105 compiler does not write (mic@3 by
    /// structure; MLIR by text, the repeated allocator declaration line kept once).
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
            module.fn_signatures.clear();
            (site, mic3) = (
                bytes.windows(20).any(|w| w == b"__mind_alloc_checked"),
                h(&emit_mic3(&module)),
            );
        }
        if l.status.success() {
            let mut decl = false;
            let text = String::from_utf8(l.stdout).expect("MLIR text");
            let text: String = former_division_stop(&text)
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

    /// The MLIR text with the former condition of the division stop: it also stopped for the least
    /// value divided by -1 (`%dsub`), and now for a zero divisor only (`%disz`).
    fn former_division_stop(text: &str) -> String {
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        let stops = |i: usize| {
            lines
                .get(i + 1)
                .is_some_and(|l| l.contains("@__mind_div_trap"))
        };
        let former = |(i, l): (usize, &&str)| match stops(i) {
            true => l.replacen("scf.if %disz", "scf.if %dsub", 1),
            false => (*l).to_string(),
        };
        lines.iter().enumerate().map(former).collect()
    }

    /// A std module that calls a range check or the buffer release of std.arena, which the std of the 0105 compiler does not have.
    fn checks_a_range(rel: &str) -> bool {
        let text = std::fs::read_to_string(repo_root().join(rel)).expect(rel);
        let calls = [" std_bounds_", " std_wipe_free("];
        rel.starts_with("std/") && calls.iter().any(|c| text.contains(c))
    }

    /// The language forbids this program: its row of the conformance table says `reject`.
    fn forbidden(path: &str) -> bool {
        let rows = std::fs::read_to_string(repo_root().join("tests/lang_conformance/ROWS.tsv"));
        let rows = rows.expect("ROWS.tsv");
        let id = path.strip_prefix("tests/lang_conformance/");
        id.and_then(|p| p.strip_suffix(".mind")).is_some_and(|id| {
            let start = format!("{id}\treject\t");
            rows.lines().any(|l| l.starts_with(&start))
        })
    }

    /// The problem of one class row, if any. `got`: the compiler under test (the row pins it);
    /// `want`: the baseline row (None for a new path); `back`: `got` with the callee named back.
    fn judge(r: &Row, got: &D, want: Option<&D>, back: &(bool, D)) -> Option<String> {
        let ((site, b), err) = (back, got.0.starts_with("err:"));
        let lane = r.0.contains("_lane_refusals/") || forbidden(&r.0);
        let refusal = |w: &D| w.0 == "err:101" || lane || legs::refused_by_name(&r.0);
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
                // A std module that reads a record of its import: it compiles in a program only.
                ("refused", None, None) => err && got.1 == got.0 && r.0.starts_with("std/"),
                ("range", Some(w), None) => w != got && !err && checks_a_range(&r.0),
                ("types", Some(w), None) => got.0 != w.0 && b == w,
                ("division", Some(w), None) => got.0 == w.0 && got.1 != w.1 && b == w,
                ("kernel", Some(w), None) => b.0 == w.0 && got.1 != w.1 && r.0 == "std/blas.mind",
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

    /// The reason of a class row is asked from the compiler: another error is no store.
    #[test]
    fn a_store_is_known_by_its_error() {
        let rows = "tests/lang_conformance/";
        for (rel, store) in [
            ("types/neg_array_elem_float.mind", true),
            ("control/defer_body.mind", false),
            ("control/else_if.mind", false),
            ("types/neg_array_card_low.mind", false),
        ] {
            assert_eq!(
                legs::refused_by_name(&format!("{rows}{rel}")),
                store,
                "{rel}"
            );
        }
        let elements = "examples/mindc_mind/testdata/native_record_array/";
        for (rel, store) in [
            ("u8_aggregate_refuse.mind", true),
            ("u8_float_refuse.mind", true),
            ("u8_alias_refuse.mind", false),
            ("reference_u8.mind", false),
            ("../native_misc/a8_refuse_const_assign.mind", true),
            (
                "../native_scoped_fixed/sources/R10-extra-argument.mind",
                true,
            ),
        ] {
            assert_eq!(
                legs::refused_by_name(&format!("{elements}{rel}")),
                store,
                "{rel}"
            );
        }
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
            // Controls: only a program that the language forbids may be refused anew.
            assert!(forbidden("tests/lang_conformance/control/match_e2301.mind"));
            assert!(!forbidden("tests/lang_conformance/control/block_arg.mind"));
            // Controls: only the condition in front of a division stop gets its former name, and a
            // `division` row holds for this one change of the MLIR text and for no other.
            let stop = "scf.if %disz4 {\n  llvm.call @__mind_div_trap() : () -> ()\n";
            let other = "scf.if %disz4 {\n  llvm.call @other() : () -> ()\n";
            assert_eq!(
                former_division_stop(stop),
                stop.replacen("%disz", "%dsub", 1)
            );
            assert_eq!(former_division_stop(other), other);
            let d = |a: &str, b: &str| (a.to_string(), b.to_string());
            let row = ("p".to_string(), d("m", "new"), "division".to_string(), None);
            let holds =
                |got: D, former: D| judge(&row, &got, Some(&d("m", "old")), &(false, former));
            assert!(holds(d("m", "new"), d("m", "old")).is_none());
            assert!(holds(d("m", "new"), d("m", "another text")).is_some());
            assert!(holds(d("moved", "new"), d("moved", "old")).is_some());
            // A `types` row holds when the bytes without the types are the baseline, and only then.
            let row = ("p".to_string(), d("typed", "l"), "types".to_string(), None);
            let holds = |got: D, former: D| judge(&row, &got, Some(&d("m", "l")), &(false, former));
            assert!(holds(d("typed", "l"), d("m", "l")).is_none());
            assert!(holds(d("typed", "l"), d("other", "l")).is_some());
            assert!(holds(d("typed", "l"), d("m", "another text")).is_some());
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
            let new = classes.iter().filter(|r| !want.contains_key(&r.0)).count();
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

#[cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]
#[path = "support/mic3_decoded_text.rs"]
mod decoded_text;
