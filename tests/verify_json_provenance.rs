// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `provenance_authenticated` in the `mindc verify --json` report is the full
//! trust verdict of the signer: a valid signature over an intact trace_hash, a
//! pinned allowlist, and every signer key of the artifact in that allowlist
//! (both legs of the post-quantum hybrid). The `signature` field stays the
//! cryptographic result alone.
//!
//! Six rows. Each row runs the text report and the JSON report on the same
//! artifact and the same pins, and holds them to one verdict: the same exit
//! status, a non-zero exit status means the field is false, and the field is
//! true exactly when the text report prints the trusted-signer line.
//!
//! Test keys only: two seed pairs from the OS random source, per run, in a
//! temp dir. No private seed is printed.

mod common;
#[path = "support/mic3_map.rs"]
mod mic3_map;

#[cfg(not(all(
    feature = "std-surface",
    feature = "evidence-mldsa",
    feature = "evidence-slhdsa"
)))]
#[test]
fn the_rows_need_both_signing_features() {
    assert!(
        std::env::var_os("MIND_TEST_REQUIRE_PQC").is_none(),
        "MIND_TEST_REQUIRE_PQC is set but std-surface + evidence-mldsa + evidence-slhdsa are \
         not all compiled in: the provenance rows did not run"
    );
}

#[cfg(all(
    feature = "std-surface",
    feature = "evidence-mldsa",
    feature = "evidence-slhdsa"
))]
mod rows {
    use super::mic3_map::{Entry, Val, emit, parse_map, scratch, verify, with_map};
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;

    const TRUSTED_LINE: &str = "verified: signature is valid and signer key is trusted";

    struct Keys {
        mldsa: String,
        slhdsa: String,
    }

    struct Fixture {
        dir: PathBuf,
        /// Signed with key pair A.
        signed: PathBuf,
        /// The plain body of `signed` (the bytes before the MAP).
        body: Vec<u8>,
        /// The plain body of a program that returns another value.
        other_body: Vec<u8>,
        a: Keys,
        b: Keys,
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

    fn source(dir: &Path, name: &str, value: i64) -> String {
        let src = dir.join(format!("{name}.mind"));
        std::fs::write(
            &src,
            format!("fn main() -> i64 {{\n    return {value};\n}}\n"),
        )
        .unwrap();
        src.to_str().unwrap().to_string()
    }

    /// Sign `src` with a fresh key pair; return the artifact and its two public keys.
    fn sign(dir: &Path, src: &str, tag: &str) -> (PathBuf, Keys) {
        let env = vec![
            ("MIND_EVIDENCE_MLDSA87_KEY", seed_hex(32)),
            ("MIND_EVIDENCE_SLHDSA_KEY", seed_hex(96)),
        ];
        let out = dir.join(format!("signed-{tag}.mic3"));
        emit(src, "--emit-evidence", &out, &[], &env);
        let v: serde_json::Value =
            serde_json::from_slice(&verify(&out, &["--json"]).stdout).expect("verify --json");
        let pk = |f: &str| {
            v[f].as_str()
                .unwrap_or_else(|| panic!("no {f}: {v}"))
                .to_string()
        };
        let keys = Keys {
            mldsa: pk("signature_mldsa87_pubkey"),
            slhdsa: pk("signature_slhdsa_pubkey"),
        };
        (out, keys)
    }

    fn fixture() -> &'static Fixture {
        static F: OnceLock<Fixture> = OnceLock::new();
        F.get_or_init(|| {
            let dir = scratch("verify_json_provenance");
            let src = source(&dir, "p", 1337);
            let other = source(&dir, "q", 1338);
            let body = emit(&src, "--emit-mic3", &dir.join("p.mic3"), &[], &[]);
            let other_body = emit(&other, "--emit-mic3", &dir.join("q.mic3"), &[], &[]);
            let (signed, a) = sign(&dir, &src, "a");
            let (_, b) = sign(&dir, &src, "b");
            assert_ne!(a.mldsa, b.mldsa, "two key pairs");
            assert_ne!(a.slhdsa, b.slhdsa, "two key pairs");
            Fixture {
                dir,
                signed,
                body,
                other_body,
                a,
                b,
            }
        })
    }

    /// The MAP of the signed artifact.
    fn map(f: &Fixture) -> Vec<Entry> {
        let bytes = std::fs::read(&f.signed).unwrap();
        assert_eq!(
            &bytes[..f.body.len()],
            &f.body[..],
            "body is the plain twin"
        );
        parse_map(&bytes, f.body.len()).expect("signed MAP parses")
    }

    /// Write `body` + canonical `entries` as a new artifact.
    fn write(f: &Fixture, name: &str, body: &[u8], entries: &[Entry]) -> PathBuf {
        let p = f.dir.join(format!("{name}.mic3"));
        std::fs::write(&p, with_map(body, entries)).unwrap();
        p
    }

    fn lossy(b: &[u8]) -> String {
        String::from_utf8_lossy(b).into_owned()
    }

    /// One row: run the JSON and the text report with `pins`; check the exit
    /// status, the field, and that the two reports agree.
    fn check(row: &str, art: &Path, pins: &[&str], want_rc: i32, want_auth: bool) {
        let mut args: Vec<&str> = Vec::new();
        for p in pins {
            args.push("--signer-pubkey");
            args.push(p);
        }
        let text_out = verify(art, &args);
        args.push("--json");
        let json_out = verify(art, &args);
        let stdout = lossy(&json_out.stdout);
        let report = format!("{stdout}{}", lossy(&json_out.stderr));
        let v: serde_json::Value = serde_json::from_str(stdout.trim())
            .unwrap_or_else(|e| panic!("{row}: the JSON report does not parse ({e})\n{report}"));
        let auth = v["provenance_authenticated"]
            .as_bool()
            .unwrap_or_else(|| panic!("{row}: no provenance_authenticated\n{report}"));
        let text = format!("{}{}", lossy(&text_out.stdout), lossy(&text_out.stderr));
        let rc = json_out.status.code();
        assert_eq!(rc, Some(want_rc), "{row}: exit status\n{report}");
        assert_eq!(
            text_out.status.code(),
            rc,
            "{row}: the text and the JSON report exit differently\n{text}"
        );
        assert!(
            rc == Some(0) || !auth,
            "{row}: exit {rc:?} but provenance_authenticated is true\n{report}"
        );
        assert_eq!(auth, want_auth, "{row}: provenance_authenticated\n{report}");
        assert_eq!(
            text.contains(TRUSTED_LINE),
            auth,
            "{row}: the text report and the JSON report disagree on the signer\n{text}\n{report}"
        );
    }

    #[test]
    fn row_1_both_correct_pins_authenticate() {
        let f = fixture();
        check(
            "both pins correct",
            &f.signed,
            &[&f.a.mldsa, &f.a.slhdsa],
            0,
            true,
        );
    }

    #[test]
    fn row_2_correct_mldsa_and_wrong_slhdsa_pin_is_not_authenticated() {
        let f = fixture();
        check(
            "ML-DSA-87 pin correct, SLH-DSA pin wrong",
            &f.signed,
            &[&f.a.mldsa, &f.b.slhdsa],
            1,
            false,
        );
    }

    #[test]
    fn row_3_wrong_mldsa_and_correct_slhdsa_pin_is_not_authenticated() {
        let f = fixture();
        check(
            "ML-DSA-87 pin wrong, SLH-DSA pin correct",
            &f.signed,
            &[&f.b.mldsa, &f.a.slhdsa],
            1,
            false,
        );
    }

    #[test]
    fn row_4_no_pin_or_an_untrusted_signer_is_not_authenticated() {
        let f = fixture();
        check("no pin", &f.signed, &[], 0, false);
        check(
            "both pins of another key pair",
            &f.signed,
            &[&f.b.mldsa, &f.b.slhdsa],
            1,
            false,
        );
    }

    #[test]
    fn row_5_a_missing_or_changed_signature_component_is_not_authenticated() {
        let f = fixture();
        let pins = [f.a.mldsa.as_str(), f.a.slhdsa.as_str()];
        let full = map(f);
        assert!(
            full.iter().any(|e| e.key == b"signature.slhdsa"),
            "control: the SLH-DSA leg is present"
        );
        let mut dropped = full.clone();
        dropped.retain(|e| e.key != b"signature.slhdsa");
        let art = write(f, "leg-dropped", &f.body, &dropped);
        check("SLH-DSA leg removed", &art, &pins, 1, false);
        let mut changed = full.clone();
        let leg = changed
            .iter_mut()
            .find(|e| e.key == b"signature.mldsa87")
            .expect("control: the ML-DSA-87 leg is present");
        match &mut leg.val {
            Val::Bytes(sig) => *sig.last_mut().expect("non-empty signature") ^= 0x01,
            other => panic!("signature.mldsa87 is not bytes: {other:?}"),
        }
        let art = write(f, "leg-changed", &f.body, &changed);
        check(
            "one ML-DSA-87 signature byte changed",
            &art,
            &pins,
            1,
            false,
        );
    }

    #[test]
    fn row_6_a_changed_attribute_retired_scheme_or_changed_body_is_not_authenticated() {
        let f = fixture();
        let pins = [f.a.mldsa.as_str(), f.a.slhdsa.as_str()];
        let full = map(f);
        let set = |key: &[u8], val: Val| {
            let mut m = full.clone();
            let e = m
                .iter_mut()
                .find(|e| e.key == key)
                .unwrap_or_else(|| panic!("control: {} present", String::from_utf8_lossy(key)));
            e.val = val;
            m
        };
        let substrate = set(b"evidence_chain.substrate", Val::Str(b"gpu".to_vec()));
        let art = write(f, "substrate", &f.body, &substrate);
        check("signed attribute substrate changed", &art, &pins, 1, false);
        let retired = set(b"signature.scheme", Val::Str(b"ed25519".to_vec()));
        let art = write(f, "retired", &f.body, &retired);
        check("retired scheme tag", &art, &pins, 1, false);
        assert_ne!(f.other_body, f.body, "control: the two bodies differ");
        let art = write(f, "body", &f.other_body, &full);
        check("body of another program", &art, &pins, 1, false);
    }
}
