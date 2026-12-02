// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Every-byte integrity gate of `mindc verify`.
//!
//! For each artifact of a fixed set and each byte, the gate writes the artifact
//! with that byte XOR 0x01 and, separately, XOR 0xFF, runs the BUILT
//! `mindc verify` in the mode of the artifact's form, and judges the verdict:
//!
//! * plain (`--emit-mic3`): an accepted change must report `attested: no`;
//! * unsigned evidence (`--emit-evidence`, with a parent, with collapse
//!   receipts, with application keys): a change is refused, or the decoded body
//!   is unchanged and every changed MAP entry is in [`LISTED`] (the fields the
//!   verify note names as not authenticated), and the report shows the change;
//! * signed (`pqc-hybrid-ml-dsa-87-slh-dsa-256s`) and verified against both
//!   pinned keys: EVERY change is refused. No exception.
//!
//! The accepted counts per form and field class are pinned in a verdict table;
//! a change of any count fails until the table is edited in review.
//!
//! The gate proves in every run that it can fail: the unchanged artifacts pass
//! (positive controls), the pin is refused with another key pair, with one leg
//! only and on a stripped signature, the run count is `2 x bytes` with at least
//! one accepted change of each required listed class, and a planted strict
//! table (substrate removed from [`LISTED`]) MUST fail on the same rows.
//!
//! Test keys only: two seed pairs from the OS random source, per run, in a
//! temp dir that is removed. The changed-byte classifier is the test's own MAP
//! reader (`support/mic3_map.rs`), not the compiler's.

mod common;
#[path = "support/mic3_map.rs"]
mod mic3_map;

#[cfg(not(all(
    feature = "std-surface",
    feature = "evidence-mldsa",
    feature = "evidence-slhdsa"
)))]
#[test]
fn the_sweep_needs_both_signing_features() {
    assert!(
        std::env::var_os("MIND_TEST_REQUIRE_PQC").is_none(),
        "MIND_TEST_REQUIRE_PQC is set but std-surface + evidence-mldsa + evidence-slhdsa are \
         not all compiled in: the every-byte sweep did not run"
    );
}

#[cfg(all(
    feature = "std-surface",
    feature = "evidence-mldsa",
    feature = "evidence-slhdsa"
))]
mod sweep {
    use super::mic3_map::{Entry, emit, parse_map, scratch, verify, with_map};
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const P: [&str; 12] = [
        "tests/lang_conformance/expressions/op_mul.mind",
        "tests/lang_conformance/expressions/compound_bitshift.mind",
        "tests/lang_conformance/lexical/lex_int_sign_neg.mind",
        "tests/lang_conformance/items/fn_basic.mind",
        "tests/lang_conformance/control/return_early.mind",
        "tests/lang_conformance/control/block_arg.mind",
        "tests/lang_conformance/control/else_if.mind",
        "tests/lang_conformance/control/match_wildcard.mind",
        "tests/lang_conformance/types/array_index.mind",
        "tests/lang_conformance/types/const_array_ok.mind",
        "tests/lang_conformance/expressions/nan_ne.mind",
        "tests/lang_conformance/types/c_cast_i64_f64_inner.mind",
    ];
    const C: [&str; 2] = [
        "examples/gauss_collapse.mind",
        "examples/geometric_collapse.mind",
    ];

    /// Fields of an unsigned evidence artifact that no check authenticates.
    const LISTED: [&str; 5] = ["substrate", "toolchain", "parent", "app", "receipt"];

    /// Listed classes that must see at least one accepted change, per form.
    const REQUIRED: [(&str, &[&str]); 4] = [
        ("f2", &["substrate", "toolchain"]),
        ("f5", &["substrate", "toolchain", "parent"]),
        ("f6", &["substrate", "toolchain"]),
        ("f7", &["substrate", "toolchain", "app"]),
    ];

    /// Pinned verdict table of the per-pull-request set: (form, class, accepted).
    /// Measured on the head of this change (2026-11-27); signed forms: 0 accepted.
    const EXPECTED_PR: &[(&str, &str, usize)] = &[
        ("f1", "plain", 146),
        ("f2", "substrate", 18),
        ("f2", "toolchain", 36),
        ("f5", "parent", 384),
        ("f5", "substrate", 18),
        ("f5", "toolchain", 36),
        ("f6", "receipt", 1),
        ("f6", "substrate", 6),
        ("f6", "toolchain", 12),
        ("f7", "app", 176),
        ("f7", "substrate", 18),
        ("f7", "toolchain", 36),
    ];

    /// Pinned verdict table of the release set (`byte_sweep_full`).
    /// Measured 2026-11-27: 1,076,490 runs, 88 artifacts; signed forms: 0 accepted.
    const EXPECTED_FULL: &[(&str, &str, usize)] = &[
        ("f1", "plain", 276),
        ("f2", "substrate", 36),
        ("f2", "toolchain", 72),
        ("f5", "parent", 768),
        ("f5", "substrate", 36),
        ("f5", "toolchain", 72),
        ("f6", "receipt", 1),
        ("f6", "substrate", 6),
        ("f6", "toolchain", 12),
        ("f7", "app", 352),
        ("f7", "substrate", 36),
        ("f7", "toolchain", 72),
    ];

    struct Scope {
        p: Vec<usize>,
        signed_p: Vec<usize>,
        sup_p: Vec<usize>,
        sup_c: Vec<usize>,
    }

    struct Art {
        form: &'static str,
        prog: String,
        bytes: Vec<u8>,
        body_len: usize,
        args: Vec<String>,
        offsets: Vec<usize>,
    }

    struct Keys {
        env: Vec<(&'static str, String)>,
        mldsa: String,
        slhdsa: String,
    }

    #[derive(Debug)]
    struct Accepted {
        form: &'static str,
        prog: String,
        off: usize,
        xor: u8,
        classes: Vec<String>,
        same_report: bool,
        unattested: bool,
    }

    /// `n` random bytes as hex: the OS random source, else the std hasher seed.
    fn seed_hex(n: usize) -> String {
        use std::io::Read;
        let mut b = vec![0u8; n];
        let urandom = std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b));
        if urandom.is_err() {
            use std::hash::{BuildHasher, RandomState};
            b = (0..n)
                .map(|i| RandomState::new().hash_one(i) as u8)
                .collect();
        }
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    fn make_keys(dir: &Path, tag: &str) -> Keys {
        let env = vec![
            ("MIND_EVIDENCE_MLDSA87_KEY", seed_hex(32)),
            ("MIND_EVIDENCE_SLHDSA_KEY", seed_hex(96)),
        ];
        let out = dir.join(format!("keyprobe-{tag}.mic3"));
        emit(P[0], "--emit-evidence", &out, &[], &env);
        let v: serde_json::Value =
            serde_json::from_slice(&verify(&out, &["--json"]).stdout).expect("verify --json");
        let pk = |f: &str| {
            v[f].as_str()
                .unwrap_or_else(|| panic!("no {f}: {v}"))
                .to_string()
        };
        Keys {
            mldsa: pk("signature_mldsa87_pubkey"),
            slhdsa: pk("signature_slhdsa_pubkey"),
            env,
        }
    }

    fn pin(k: &Keys) -> Vec<String> {
        ["--signer-pubkey", &k.mldsa, "--signer-pubkey", &k.slhdsa]
            .map(String::from)
            .to_vec()
    }

    /// Every offset, or (`stride`) every offset outside the `signature.*`
    /// values plus every 16th byte inside them.
    fn offsets(bytes: &[u8], body_len: usize, stride: bool) -> Vec<usize> {
        if !stride {
            return (0..bytes.len()).collect();
        }
        let map = parse_map(bytes, body_len).expect("signed MAP parses");
        let blobs: Vec<(usize, usize)> = map
            .iter()
            .filter(|e| e.key.starts_with(b"signature."))
            .map(|e| e.span)
            .collect();
        (0..bytes.len())
            .filter(|o| {
                blobs
                    .iter()
                    .find(|(a, b)| a <= o && o < b)
                    .is_none_or(|(a, _)| (o - a) % 16 == 0)
            })
            .collect()
    }

    fn build(dir: &Path, s: &Scope, a: &Keys) -> Vec<Art> {
        let mut arts = Vec::new();
        let mut add = |form, prog: &str, body: &[u8], bytes: Vec<u8>, args: Vec<String>, stride| {
            assert_eq!(
                &bytes[..body.len()],
                body,
                "{form} {prog}: body is the plain twin"
            );
            arts.push(Art {
                form,
                prog: prog.to_string(),
                offsets: offsets(&bytes, body.len(), stride),
                body_len: body.len(),
                bytes,
                args,
            });
        };
        let o = |n: String| dir.join(n);
        let ev = |src: &str, n: String, extra: &[&str], env: &[(&str, String)]| {
            emit(src, "--emit-evidence", &o(n), extra, env)
        };
        for &i in &s.p {
            let src = P[i];
            let prev = o(format!("f2-{}.mic3", (i + 11) % 12));
            if !prev.exists() {
                ev(
                    P[(i + 11) % 12],
                    format!("f2-{}.mic3", (i + 11) % 12),
                    &[],
                    &[],
                );
            }
            let body = emit(src, "--emit-mic3", &o(format!("f1-{i}.mic3")), &[], &[]);
            let parent = ["--evidence-parent", prev.to_str().unwrap()];
            let n = i.to_string();
            let app = [
                "--evidence-attr",
                &format!("org.example.build_id={n}"),
                "--evidence-attr",
                &format!("org.example.ci.run=h5-{n}"),
            ]
            .map(String::from);
            let app: Vec<&str> = app.iter().map(String::as_str).collect();
            let none = Vec::new();
            add("f1", src, &body, body.clone(), none.clone(), false);
            add(
                "f2",
                src,
                &body,
                ev(src, format!("f2-{i}.mic3"), &[], &[]),
                none.clone(),
                false,
            );
            add(
                "f5",
                src,
                &body,
                ev(src, format!("f5-{i}.mic3"), &parent, &[]),
                none.clone(),
                false,
            );
            add(
                "f7",
                src,
                &body,
                ev(src, format!("f7-{i}.mic3"), &app, &[]),
                none.clone(),
                false,
            );
            if s.signed_p.contains(&i) {
                add(
                    "f3",
                    src,
                    &body,
                    ev(src, format!("f3-{i}.mic3"), &[], &a.env),
                    pin(a),
                    false,
                );
            }
            if s.sup_p.contains(&i) {
                add(
                    "f5s",
                    src,
                    &body,
                    ev(src, format!("f5s-{i}.mic3"), &parent, &a.env),
                    pin(a),
                    true,
                );
                add(
                    "f7s",
                    src,
                    &body,
                    ev(src, format!("f7s-{i}.mic3"), &app, &a.env),
                    pin(a),
                    true,
                );
            }
        }
        for (j, src) in C.iter().enumerate() {
            let body = emit(src, "--emit-mic3", &o(format!("c1-{j}.mic3")), &[], &[]);
            add(
                "f6",
                src,
                &body,
                ev(src, format!("f6-{j}.mic3"), &[], &[]),
                Vec::new(),
                false,
            );
            if s.sup_c.contains(&j) {
                add(
                    "f6s",
                    src,
                    &body,
                    ev(src, format!("f6s-{j}.mic3"), &[], &a.env),
                    pin(a),
                    true,
                );
            }
        }
        arts
    }

    fn report(path: &Path, args: &[String]) -> (Option<i32>, String) {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = verify(path, &args);
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        (
            out.status.code(),
            text.replace(path.to_str().unwrap(), "<A>"),
        )
    }

    fn class_of(key: &[u8]) -> String {
        let k = String::from_utf8_lossy(key);
        match k.as_ref() {
            "evidence_chain.substrate" => "substrate".into(),
            "evidence_chain.toolchain" => "toolchain".into(),
            "evidence_chain.parent" => "parent".into(),
            "evidence_chain.collapse_receipts" => "receipt".into(),
            r if r.starts_with("evidence_chain.") || r.starts_with("signature.") => r.into(),
            _ => "app".into(),
        }
    }

    /// The decoded difference of an accepted change: field classes it touched.
    fn classes(art: &Art, orig: &[Entry], changed: &[u8], off: usize) -> Vec<String> {
        if off < art.body_len {
            return vec!["body".into()];
        }
        let Some(map) = parse_map(changed, art.body_len) else {
            return vec!["unparsed".into()];
        };
        let mut seen: BTreeMap<String, ()> = BTreeMap::new();
        for e in orig.iter().chain(map.iter()) {
            let a = orig.iter().find(|x| x.key == e.key).map(|x| &x.val);
            let b = map.iter().find(|x| x.key == e.key).map(|x| &x.val);
            if a != b {
                seen.insert(class_of(&e.key), ());
            }
        }
        if seen.is_empty() {
            return vec!["none".into()];
        }
        seen.into_keys().collect()
    }

    /// The violations of `rows` under the listed set `listed`.
    fn violations(rows: &[Accepted], listed: &[&str]) -> Vec<String> {
        let mut bad = Vec::new();
        for r in rows {
            let why = match r.form {
                "f1" if !r.unattested => Some("plain change accepted without `attested: no`"),
                "f1" => None,
                f if f.ends_with('s') || f == "f3" => Some("signed + pinned change accepted"),
                _ if r.classes.iter().any(|c| !listed.contains(&c.as_str())) => {
                    Some("change outside the listed fields accepted")
                }
                _ if r.same_report && r.classes != ["receipt"] => {
                    Some("accepted with a report identical to the original")
                }
                _ => None,
            };
            if let Some(why) = why {
                bad.push(format!(
                    "{} {} off {} xor {:#04x} {:?}: {why}",
                    r.form, r.prog, r.off, r.xor, r.classes
                ));
            }
        }
        bad
    }

    fn run(arts: &[Art], dir: &Path) -> (Vec<Accepted>, Vec<usize>) {
        let jobs: Vec<(usize, usize, u8)> = arts
            .iter()
            .enumerate()
            .flat_map(|(k, a)| {
                a.offsets
                    .iter()
                    .flat_map(move |&o| [(k, o, 0x01), (k, o, 0xFF)])
            })
            .collect();
        let origs: Vec<(Vec<Entry>, String)> = arts
            .iter()
            .enumerate()
            .map(|(k, a)| {
                let p = dir.join(format!("orig-{k}.mic3"));
                std::fs::write(&p, &a.bytes).unwrap();
                let (rc, text) = report(&p, &a.args);
                assert_eq!(
                    rc,
                    Some(0),
                    "control: unchanged {} {} must verify\n{text}",
                    a.form,
                    a.prog
                );
                let map = if a.form == "f1" {
                    Vec::new()
                } else {
                    parse_map(&a.bytes, a.body_len).unwrap()
                };
                (map, text)
            })
            .collect();
        let next = AtomicUsize::new(0);
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
        let results: Vec<(Vec<Accepted>, Vec<usize>, Vec<String>)> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..workers)
                .map(|w| {
                    let (jobs, next, origs) = (&jobs, &next, &origs);
                    sc.spawn(move || {
                        let path: PathBuf = dir.join(format!("w{w}.mic3"));
                        let (mut acc, mut runs, mut odd) =
                            (Vec::new(), vec![0usize; arts.len()], Vec::new());
                        while let Some(&(k, off, xor)) =
                            jobs.get(next.fetch_add(1, Ordering::Relaxed))
                        {
                            let a = &arts[k];
                            let mut b = a.bytes.clone();
                            b[off] ^= xor;
                            std::fs::write(&path, &b).unwrap();
                            let (rc, text) = report(&path, &a.args);
                            runs[k] += 1;
                            match rc {
                                Some(1) => {}
                                Some(0) => acc.push(Accepted {
                                    form: a.form,
                                    prog: a.prog.clone(),
                                    off,
                                    xor,
                                    classes: if a.form == "f1" {
                                        vec!["plain".into()]
                                    } else {
                                        classes(a, &origs[k].0, &b, off)
                                    },
                                    same_report: text == origs[k].1,
                                    unattested: text.contains("attested:         no"),
                                }),
                                other => odd.push(format!(
                                    "{} {} off {off}: exit {other:?}\n{text}",
                                    a.form, a.prog
                                )),
                            }
                        }
                        (acc, runs, odd)
                    })
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().expect("sweep worker"))
                .collect()
        });
        let mut acc = Vec::new();
        let mut runs = vec![0usize; arts.len()];
        for (a, r, odd) in results {
            assert!(
                odd.is_empty(),
                "verify exited neither 0 nor 1: {}",
                odd.join("\n")
            );
            acc.extend(a);
            runs.iter_mut().zip(r).for_each(|(x, y)| *x += y);
        }
        (acc, runs)
    }

    fn table(rows: &[Accepted]) -> BTreeMap<(String, String), usize> {
        let mut t = BTreeMap::new();
        for r in rows {
            *t.entry((r.form.to_string(), r.classes.join("+")))
                .or_insert(0) += 1;
        }
        t
    }

    fn pin_controls(dir: &Path, a: &Keys, b: &Keys) {
        let signed = dir.join("f3-0.mic3");
        let (rc, text) = report(&signed, &pin(a));
        assert_eq!(rc, Some(0), "control: pinned A verifies\n{text}");
        assert!(
            text.contains("signature is valid and signer key is trusted"),
            "{text}"
        );
        let (rc, text) = report(&signed, &[]);
        assert_eq!(rc, Some(0), "control: unpinned signed verifies\n{text}");
        assert!(
            text.contains("without --signer-pubkey this says nothing about who signed it"),
            "{text}"
        );
        for (what, args) in [
            ("pinned with key pair B", pin(b)),
            ("one leg (ML-DSA-87) pinned", pin(a)[..2].to_vec()),
            ("one leg (SLH-DSA) pinned", pin(a)[2..].to_vec()),
        ] {
            let (rc, text) = report(&signed, &args);
            assert_eq!(rc, Some(1), "control: {what} must be refused\n{text}");
            assert!(
                text.contains("NOT in the trusted allowlist"),
                "{what}\n{text}"
            );
        }
        let bytes = std::fs::read(&signed).unwrap();
        let body = std::fs::read(dir.join("f1-0.mic3")).unwrap();
        let mut map = parse_map(&bytes, body.len()).unwrap();
        map.retain(|e| !e.key.starts_with(b"signature."));
        let stripped = dir.join("stripped.mic3");
        std::fs::write(&stripped, with_map(&body, &map)).unwrap();
        let (rc, text) = report(&stripped, &pin(a));
        assert_eq!(
            rc,
            Some(1),
            "control: stripped + pinned must be refused\n{text}"
        );
        assert!(
            text.contains("a pinned signer requires a valid signature"),
            "{text}"
        );
        let (rc, text) = report(&stripped, &[]);
        assert_eq!(
            rc,
            Some(0),
            "stripped, not pinned: unsigned but attested\n{text}"
        );
        assert!(
            text.contains("note: this artifact is unsigned, so no field in it is authenticated")
        );
    }

    fn gate(name: &str, s: Scope, expected: &[(&str, &str, usize)]) {
        let dir = scratch(name);
        let a = make_keys(&dir, "a");
        let b = make_keys(&dir, "b");
        let arts = build(&dir, &s, &a);
        pin_controls(&dir, &a, &b);
        let (acc, runs) = run(&arts, &dir);
        let total: usize = runs.iter().sum();
        for (art, n) in arts.iter().zip(&runs) {
            assert_eq!(
                *n,
                2 * art.offsets.len(),
                "count control: {} {}",
                art.form,
                art.prog
            );
            if !art.form.ends_with('s') {
                assert_eq!(
                    art.offsets.len(),
                    art.bytes.len(),
                    "every byte of {} {}",
                    art.form,
                    art.prog
                );
            }
        }
        let bad = violations(&acc, &LISTED);
        let strict: Vec<&str> = LISTED
            .iter()
            .copied()
            .filter(|c| *c != "substrate")
            .collect();
        let planted = violations(&acc, &strict).len();
        let measured = table(&acc);
        println!(
            "byte-sweep {name}: artifacts={} runs={total} accepted={} violations={} planted_violations={planted}",
            arts.len(),
            acc.len(),
            bad.len()
        );
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            bad.is_empty(),
            "the verifier accepted changes it must refuse:\n{}",
            bad.join("\n")
        );
        assert!(
            planted > 0,
            "planted strict table passed: the gate cannot fail (vacuous)"
        );
        for (form, need) in REQUIRED {
            for class in need {
                let n = measured
                    .get(&(form.to_string(), class.to_string()))
                    .copied()
                    .unwrap_or(0);
                assert!(
                    n > 0,
                    "count control: no accepted `{class}` change on {form}"
                );
            }
        }
        let want: BTreeMap<(String, String), usize> = expected
            .iter()
            .map(|(f, c, n)| ((f.to_string(), c.to_string()), *n))
            .collect();
        let rows: Vec<String> = measured
            .iter()
            .map(|((f, c), n)| format!("        (\"{f}\", \"{c}\", {n}),"))
            .collect();
        assert_eq!(
            measured,
            want,
            "verdict table changed; measured:\n{}",
            rows.join("\n")
        );
    }

    #[test]
    fn byte_sweep_per_pr() {
        let s = Scope {
            p: vec![0, 1, 3, 6, 8, 10],
            signed_p: vec![0],
            sup_p: vec![0],
            sup_c: vec![0],
        };
        gate("sweep-pr", s, EXPECTED_PR);
    }

    #[test]
    #[ignore = "release scope (12 programs, every signed byte); run by name at release"]
    fn byte_sweep_full() {
        let all: Vec<usize> = (0..12).collect();
        let s = Scope {
            p: all.clone(),
            signed_p: all.clone(),
            sup_p: all,
            sup_c: vec![0, 1],
        };
        gate("sweep-full", s, EXPECTED_FULL);
    }
}
