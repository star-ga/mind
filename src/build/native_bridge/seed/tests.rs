// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The seeds, their marks and their pins (`seed.rs`).

use super::*;

#[test]
fn lane_marker_is_distinct_complete_and_not_memory_profile_authority() {
    assert!(!has_mark(SCOPED_BINDINGS_MARK, NATIVE_LANE_V1_MARK));
    assert!(!has_mark(b"nblane02", NATIVE_LANE_V1_MARK));
    // The 0.10.3 seeds carry `nblane01`. That mark does not select the
    // lane: the host refuses the compiler before admission.
    assert!(!has_mark(b"\x48\xb8nblane01", NATIVE_LANE_V1_MARK));
    assert_eq!(NATIVE_LANE_V1_MARK, b"\x48\xb8nblane02");
    assert!(has_mark(
        b"prefix\x48\xb8nblane02suffix",
        NATIVE_LANE_V1_MARK
    ));
    // Neither a bounded-layout label nor the scoped-let marker alone
    // activates new rules. Real pins may be refreshed later, so do not
    // hardcode that every future committed seed must remain unmarked.
    assert!(!has_mark(b"bounded\x48\xb8nbscope1", NATIVE_LANE_V1_MARK));
}

#[test]
fn the_python_lane_gates_guard_the_mark_the_host_selects() {
    // Each lane gate answers BLOCKED for a compiler without its MARK. A guard
    // on another mark lets through a compiler that the host sends to the
    // frozen profile, and blocks one that the host selects.
    let m = NATIVE_LANE_V1_MARK;
    let label = std::str::from_utf8(&m[2..]).expect("the label is ASCII");
    let guard = format!("MARK = b\"\\x{:02x}\\x{:02x}{label}\"", m[0], m[1]);
    let any_lane_mark = "MARK = b\"\\x48\\xb8nblane";
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/mindc_mind");
    let mut guarded = 0;
    for entry in std::fs::read_dir(dir).expect("the gate directory is part of the checkout") {
        let path = entry.expect("a directory entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("py") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("a gate script is UTF-8");
        for line in text.lines().filter(|l| l.starts_with(any_lane_mark)) {
            assert_eq!(line, guard, "{}", path.display());
            guarded += 1;
        }
    }
    // Positive control: the two CI-wired lane gates were found and checked.
    assert!(guarded >= 2, "lane gate guards found: {guarded}");
}

#[test]
fn extern_fixed_marker_is_distinct_from_the_other_marks() {
    assert_eq!(EXTERN_FIXED_MARK.len(), NATIVE_LANE_V1_MARK.len());
    assert!(!has_mark(NATIVE_LANE_V1_MARK, EXTERN_FIXED_MARK));
    assert!(!has_mark(SCOPED_BINDINGS_MARK, EXTERN_FIXED_MARK));
    assert!(!has_mark(b"nbextc01", EXTERN_FIXED_MARK));
    assert!(has_mark(b"x\x48\xb8nbextc01y", EXTERN_FIXED_MARK));
    // main.mind's nb_cap_extern_fixed_v1 immediate spells exactly these bytes.
    let main = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/mindc_mind/main.mind"
    ))
    .expect("main.mind is part of the checkout");
    let imm: i64 = 3544442258627846766;
    assert!(main.contains(&format!(
        "pub fn nb_cap_extern_fixed_v1() -> i64 {{\n    {imm}\n}}"
    )));
    assert_eq!(&imm.to_le_bytes(), &EXTERN_FIXED_MARK[2..]);
}

#[test]
fn the_embedded_seeds_carry_the_native_lane_v1_and_scoped_binding_marks() {
    // `compiler_supports_native_lane_v1` reads these bytes when no
    // MINDC_NATIVE_ELF override is set. A seed without the `nblane02` mark
    // is refused before admission, so no program is judged without the
    // compiler's own rules. The reseed that embeds main.mind's
    // `nb_cap_native_lane_v1` must reach BOTH profiles.
    for (what, elf) in [("default", DEFAULT_SEED_ELF), ("bounded", BOUNDED_SEED_ELF)] {
        assert!(
            has_mark(elf, NATIVE_LANE_V1_MARK),
            "the embedded {what} seed does not carry the native-lane-v1 mark"
        );
        assert!(
            has_mark(elf, SCOPED_BINDINGS_MARK),
            "the embedded {what} seed does not carry the scoped-bindings mark"
        );
    }
}

#[test]
fn one_pass_finds_exactly_the_marks_each_scan_finds() {
    for mark in MARKS {
        assert_eq!((&mark[..4], mark.len()), (&MARK_PREFIX[..], MARKS[0].len()));
    }
    let mut one = b"x\x48\xb8nb\x48\xb8nblane0".to_vec();
    one.extend_from_slice(NATIVE_PRINT_MARK);
    let cut = &one[..one.len() - 1];
    for elf in [DEFAULT_SEED_ELF, BOUNDED_SEED_ELF, &one[..], cut, &b""[..]] {
        for (bit, mark) in MARKS.iter().enumerate() {
            let found = (marks_in(elf) >> bit) & 1 == 1;
            assert_eq!(found, has_mark(elf, mark), "mark {bit}");
        }
    }
    assert_eq!(
        (marks_in(&one), marks_in(cut)),
        (1 << 4, 0),
        "the print mark alone"
    );
    // Each lead of six bytes of the prefix, so that the mark stands behind each way to skip.
    for lead in 0..4usize.pow(6) {
        let lead = (0..6).map(|i| MARK_PREFIX[(lead >> (2 * i)) & 3]);
        for cut in 0..6 {
            let elf: Vec<u8> = lead
                .clone()
                .skip(cut)
                .chain(OWN_NAMES_MARK.to_vec())
                .collect();
            assert_eq!(marks_in(&elf), 1 << 6, "{elf:?}");
        }
    }
}

#[test]
fn the_marks_build_rs_found_are_the_marks_of_the_embedded_seeds() {
    let (list, seeds) = BUILT_SEED_MARKS;
    assert_eq!(list, MARKS, "build.rs scanned for another mark list");
    for (bounded, elf) in [(false, DEFAULT_SEED_ELF), (true, BOUNDED_SEED_ELF)] {
        let built = seeds[usize::from(bounded)];
        assert_eq!(built, (elf.len(), marks_in(elf)), "bounded={bounded}");
        assert_eq!(embedded_marks(elf, bounded), marks_in(elf));
    }
    // A seed of another size (a stale OUT_DIR) is scanned, not trusted.
    let cut = &DEFAULT_SEED_ELF[..DEFAULT_SEED_ELF.len() - 1];
    assert_eq!(embedded_marks(cut, false), marks_in(cut));
    assert_eq!(embedded_marks(b"", true), 0);
}

#[test]
fn the_pin_hash_agrees_with_the_seam_and_the_fips_vectors() {
    let check = |input: &[u8], want: &str| {
        let seam = crate::deps::mini_sha256(input);
        let seam: String = seam.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!((sha256_hex(input).as_str(), seam.as_str()), (want, want));
        let (front, back) = input.split_at(input.len() / 3);
        let parts = super::sha256(&[front, b"", back]);
        assert_eq!(parts, crate::deps::mini_sha256(input), "in parts");
    };
    // Empty, one block, a tail that pads into a second block, many blocks.
    check(
        b"",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    );
    check(
        b"abc",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );
    let two = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    check(
        two,
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
    );
    let million = vec![b'a'; 1_000_000];
    check(
        &million,
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
    );
}

#[test]
fn the_unpacked_seed_is_the_embedded_seed_and_is_removed_on_drop() {
    let elf = unpacked(BOUNDED_SEED_ELF).expect("unpack");
    let path = elf.path.clone();
    assert_eq!(std::fs::read(&path).expect("unpacked"), BOUNDED_SEED_ELF);
    drop(elf);
    assert!(!path.exists() && !path.parent().unwrap().exists());
}

#[test]
fn the_embedded_default_and_bounded_seeds_match_their_pins() {
    assert!(verified_seed(DEFAULT_SEED_ELF, DEFAULT_SEED_MANIFEST, "default").is_ok());
    assert!(verified_seed(BOUNDED_SEED_ELF, BOUNDED_SEED_MANIFEST, "bounded").is_ok());
}

#[test]
fn a_seed_differing_by_one_bit_is_refused() {
    let mut elf = DEFAULT_SEED_ELF.to_vec();
    elf[1000] ^= 1;
    let err = verified_seed(&elf, DEFAULT_SEED_MANIFEST, "default").unwrap_err();
    assert!(err.contains("does not match its pinned manifest"), "{err}");
}

#[test]
fn a_seed_with_a_different_length_is_refused() {
    let elf = &DEFAULT_SEED_ELF[..DEFAULT_SEED_ELF.len() - 1];
    assert!(verified_seed(elf, DEFAULT_SEED_MANIFEST, "default").is_err());
}

#[test]
fn the_embedded_std_seed_matches_the_manifest_pin() {
    let modules = super::super::frozen_std_seed_modules();
    assert_eq!(EMBEDDED_STD_SEED.len(), 29, "one entry per seed row");
    let sources = verified_std_seed(EMBEDDED_STD_SEED, &modules, STD_MANIFEST)
        .expect("embedded std seed must match SEED_BLOB_SHA256");
    assert_eq!(sources.len(), modules.len());
}

#[test]
fn a_changed_std_module_is_refused() {
    let modules = super::super::frozen_std_seed_modules();
    let mut altered: Vec<(&str, &'static [u8])> = EMBEDDED_STD_SEED.to_vec();
    altered[3].1 = b"fn tampered() -> i64 { return 0; }\n";
    let err = verified_std_seed(&altered, &modules, STD_MANIFEST).unwrap_err();
    assert!(err.contains("SEED_BLOB_SHA256"), "{err}");
}

#[test]
fn a_reordered_std_seed_is_refused() {
    let modules = super::super::frozen_std_seed_modules();
    let mut altered: Vec<(&str, &'static [u8])> = EMBEDDED_STD_SEED.to_vec();
    altered.swap(0, 1);
    assert!(verified_std_seed(&altered, &modules, STD_MANIFEST).is_err());
}

#[test]
fn the_generated_table_bakes_in_no_checkout_path() {
    // OUT_DIR is shared by every checkout that shares a target directory
    // and build.rs only reruns when the manifest changes, so a baked-in
    // absolute path made one checkout embed another checkout's std.
    let generated = include_str!(concat!(env!("OUT_DIR"), "/native_std_seed.rs"));
    assert!(
        !generated.contains(env!("CARGO_MANIFEST_DIR")),
        "{generated}"
    );
    assert_eq!(
        generated.matches("env!(\"CARGO_MANIFEST_DIR\")").count(),
        EMBEDDED_STD_SEED.len(),
        "{generated}"
    );
}

#[test]
fn a_manifest_without_pins_is_refused() {
    assert!(verified_seed(DEFAULT_SEED_ELF, "# nothing\n", "default").is_err());
    let modules = super::super::frozen_std_seed_modules();
    assert!(verified_std_seed(EMBEDDED_STD_SEED, &modules, "# nothing\n").is_err());
}
