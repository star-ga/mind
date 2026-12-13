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
    assert!(text.contains("note: this artifact is unsigned, so no field in it is authenticated"));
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
    let mut want: BTreeMap<(String, String), usize> = expected
        .iter()
        .map(|(f, c, n)| ((f.to_string(), c.to_string()), *n))
        .collect();
    for a in arts
        .iter()
        .filter(|a| matches!(a.form, "f2" | "f5" | "f6" | "f7"))
    {
        let key = (a.form.to_string(), "toolchain".to_string());
        *want.entry(key).or_default() += toolchain_accepts(&a.bytes, a.body_len);
    }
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
