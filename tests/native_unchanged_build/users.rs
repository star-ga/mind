// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record belongs to one user: its name and its hashes are under his key, and with no key there is
//! no record.

#[cfg(feature = "mlir-build")]
use crate::common;
#[cfg(feature = "mlir-build")]
use crate::native_bridge_support::MINDC;
use crate::place::Place;
use std::fs;
#[cfg(feature = "mlir-build")]
use std::process::Command;

/// A plain hash in a file of the project lets each reader try the few values that a variable can
/// have. So the name of a record and each hash of inputs in it are under the key of the user:
/// another user who builds the same project with the same inputs gets others.
#[test]
fn a_record_of_another_user_has_another_name() {
    let mut place = Place::new();
    place.builds_after("the first user", &[]);
    let first = place.record();
    place.home = place.dir.with_file_name("other");
    fs::create_dir(&place.home).expect("the folder of the other user");
    place.builds_after("the other user", &[]);
    let names = place.records();
    assert_eq!(names.len(), 2, "one name for both: {names:?}");
    assert!(names.contains(&first));
}

#[cfg(feature = "mlir-build")]
#[test]
fn an_llvm_record_of_another_user_has_other_hashes() {
    let place = Place::new();
    let words = |user: &str| {
        let home = place.dir.with_file_name(user);
        fs::create_dir_all(&home).expect("the folder of the user");
        let mut mindc = Command::new(MINDC);
        mindc.args(["build", "main.mind", "--backend", "mlir", "--out", "prog"]);
        mindc.current_dir(&place.dir).env("XDG_CACHE_HOME", &home);
        let done = mindc.env("MIND_INTDOT", "0").output().expect("mindc");
        if !common::gate::compiled("native_unchanged_build", &done) {
            return None;
        }
        let cache = place.dir.join("target/cpu/debug/.cache");
        let text = fs::read_to_string(cache.join("manifest.json")).expect("the manifest");
        let manifest: serde_json::Value = serde_json::from_str(&text).expect("its form");
        let key = manifest["entries"]["main.mind"].as_str().expect("a key");
        let record = fs::read(cache.join(format!("records/{key}.json"))).expect("the record");
        fs::metadata(cache.join(format!("objects/{key}.o"))).expect("the object");
        let record: serde_json::Value = serde_json::from_slice(&record).expect("its form");
        let inputs = &record["metadata"]["input_inventory"];
        let source = inputs["source_sha256"].as_str().expect("a hash");
        let inputs = inputs["dependencies"][0].as_str().expect("one hash");
        assert_eq!((key.len(), inputs.len(), source.len()), (64, 64, 64));
        Some([key, inputs, source].map(str::to_string))
    };
    let (Some(first), Some(again)) = (words("first"), words("first")) else {
        return;
    };
    assert_eq!(first, again, "the control: one user has one name");
    let other = words("other").expect("a build");
    assert_ne!(first[0], other[0], "the name of the record");
    assert_ne!(first[1], other[1], "the hash of the inputs");
    assert_ne!(first[2], other[2], "the hash of the source");
}

/// The key of the user cannot be made: his folder for caches is a file. Then no route writes a record
/// or keeps anything, and each build is still a build.
#[test]
fn with_no_key_of_the_user_nothing_is_recorded() {
    let mut place = Place::new();
    let real = std::mem::replace(&mut place.home, place.dir.with_file_name("a_file"));
    fs::write(&place.home, "").expect("a file");
    let cached = |place: &Place| {
        let found = fs::read_dir(place.dir.join("target/cpu/debug/.cache"));
        found.map_or(0, |found| found.count())
    };
    place.never_keeps("the native route");
    assert_eq!(cached(&place), 0, "the native route");
    #[cfg(feature = "mlir-build")]
    for _ in 0..2 {
        let mut mindc = Command::new(MINDC);
        mindc.args(["build", "main.mind", "--backend", "mlir", "--out", "prog"]);
        mindc.current_dir(&place.dir);
        let done = mindc.env("XDG_CACHE_HOME", &place.home).output();
        let done = done.expect("mindc starts");
        if !common::gate::compiled("native_unchanged_build", &done) {
            return;
        }
        let text = String::from_utf8_lossy(&done.stderr).into_owned();
        assert!(!text.contains("[CACHE HIT]"), "{text}");
        assert_eq!(cached(&place), 0, "the LLVM route");
    }
    // The control: with a folder both routes record.
    place.home = real;
    place.builds_after("with a key", &[]);
    assert_ne!(cached(&place), 0);
}
