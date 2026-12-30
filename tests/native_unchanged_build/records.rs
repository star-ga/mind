// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The record of a build tells nobody what the build was given, and only the user who wrote it can use it.

#[cfg(feature = "mlir-build")]
use crate::common;
use crate::native_bridge_support::{MINDC, repo_path};
use crate::place::{MARK, PROGRAM, Place, build_id};
use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
#[cfg(feature = "mlir-build")]
use std::process::Command;

/// The record is one line for this user alone: a form word, the state of the file of `mindc` (five
/// numbers and its build ID), its content and the seal over them, a salt and a digest. Behind it stand
/// the reports of the optimiser: here the numbers that a build with `--verbose` says.
#[test]
fn a_record_holds_no_name_and_no_value() {
    let place = Place::new();
    place.builds_after("the first build", &[]);
    let read = || fs::read_to_string(place.record()).expect("the record");
    let first = read();
    let (line, reports) = first.split_once('\n').expect("a line");
    let reports: Vec<&str> = reports.lines().collect();
    assert_eq!(reports.len(), 2, "{first}");
    assert_eq!(reports[0], "1 native: functions back at level off: 0");
    assert!(reports[1].starts_with("1 native: rewrites of loops dropped: rows 0, "));
    let words: Vec<&str> = line.split(' ').collect();
    assert_eq!((words.len(), words[0]), (6, "mindc-kept-1"), "{first}");
    let (stat, id) = words[1].rsplit_once(':').expect("a state");
    let numbers = |b: u8| b.is_ascii_digit() || b":.".contains(&b);
    assert!(
        stat.bytes().all(numbers) && stat.split(':').count() == 5,
        "{first}"
    );
    assert_eq!(id, build_id(MINDC), "the build ID of the program that ran");
    let (size, content) = words[2].split_once('|').expect("a size and a hash");
    assert_eq!(size, fs::metadata(MINDC).expect("mindc").len().to_string());
    for word in [content, words[3], words[4], words[5]] {
        assert!(
            word.len() == 64 && word.bytes().all(|b| b.is_ascii_hexdigit()),
            "{first}"
        );
    }
    let mode = fs::metadata(place.record()).expect("the record").mode();
    assert_eq!(mode & 0o7777, 0o600, "{mode:o}");
    assert!(!place.keeps(&["--no-cache"]));
    let second = read();
    assert_ne!(second, first, "a new salt for each record");
}

/// The names of all variables that `mindc` could read: each quoted word of capitals in its sources.
fn variables() -> BTreeSet<String> {
    let (mut folders, mut names) = (vec![repo_path("src")], BTreeSet::new());
    while let Some(folder) = folders.pop() {
        for path in fs::read_dir(folder)
            .expect("src")
            .flatten()
            .map(|entry| entry.path())
        {
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let text = fs::read_to_string(path).expect("a source");
                let is_name = |w: &&str| {
                    w.len() > 1
                        && w.starts_with(|c: char| c.is_ascii_uppercase())
                        && w.bytes()
                            .all(|b| b == b'_' || b.is_ascii_uppercase() || b.is_ascii_digit())
                };
                names.extend(text.split('"').filter(is_name).map(str::to_string));
            }
        }
    }
    names
}

#[test]
fn no_value_of_a_variable_is_in_a_file() {
    let mut place = Place::new();
    let names = variables();
    let value = |name: &String| (name.clone(), PathBuf::from(format!("{MARK}{name}")));
    let own: Vec<&String> = names
        .iter()
        .filter(|name| name.starts_with("MIND"))
        .collect();
    for name in [
        "MIND_EVIDENCE_MLDSA_KEY",
        "MIND_EVIDENCE_ED25519_KEY",
        "MINDC_STD_DIR",
    ] {
        assert!(
            own.iter().any(|own| *own == name),
            "{name} is not found: {own:?}"
        );
    }
    let mut taken = BTreeSet::new();
    for name in own {
        place.env = vec![value(name)];
        if place.build(&["--no-cache"]).is_ok() {
            taken.insert(name.clone());
        }
        assert_eq!(place.marked(), Vec::<PathBuf>::new(), "{name}");
    }
    assert!(
        taken.len() > 15,
        "most values do not stop a build: {taken:?}"
    );
    // All at once, without those that stop a build or turn the record off.
    let quiet = |n: &&String| match n.starts_with("MIND") {
        true => taken.contains(*n) && !n.starts_with("MIND_EVIDENCE_"),
        false => !["PATH", "HOME", "TMPDIR", "XDG_CACHE_HOME"].contains(&n.as_str()),
    };
    place.env = names.iter().filter(quiet).map(value).collect();
    place.env.push(value(&"MIND_NAME_OF_ANOTHER_TOOL".into()));
    place.builds_after("all variables", &[]);
    assert_eq!(
        place.records().len(),
        1,
        "a build with them leaves a record"
    );
    assert_eq!(place.marked(), Vec::<PathBuf>::new(), "all variables");
    // The search sees a value that a file holds.
    fs::write(place.record(), MARK).expect("a file");
    assert_eq!(place.marked(), [place.record()]);
}

/// The same for the LLVM route and its cache, with each variable that its key and its tools read.
#[cfg(feature = "mlir-build")]
#[test]
fn no_value_of_a_variable_is_in_a_file_of_the_llvm_route() {
    let sources = ["src/build/key_env.rs", "src/eval/mlir_build.rs"];
    let read = |path: &&str| fs::read_to_string(repo_path(path)).expect("a source");
    let text: String = sources.iter().map(read).collect();
    let mut cached = Vec::new();
    for name in variables()
        .iter()
        .filter(|name| text.contains(&format!("\"{name}\"")))
    {
        if ["PATH", "HOME", "TMPDIR", "XDG_CACHE_HOME"].contains(&name.as_str()) {
            continue;
        }
        let place = Place::new();
        let mut mindc = Command::new(MINDC);
        mindc.args(["build", "main.mind", "--backend", "mlir", "--out", "prog"]);
        mindc
            .current_dir(&place.dir)
            .env("XDG_CACHE_HOME", &place.home);
        let done = mindc.env(name, format!("{MARK}{name}")).output();
        let done = done.expect("mindc starts");
        assert_eq!(place.marked(), Vec::<PathBuf>::new(), "{name}");
        let records = fs::read_dir(place.dir.join("target/cpu/debug/.cache/records"));
        for record in records.into_iter().flatten().flatten() {
            let mode = record.metadata().expect("a record").mode();
            assert_eq!(mode & 0o7777, 0o600, "{name}: {mode:o}");
            cached.push(name.clone());
        }
        if name == "CPATH" && !common::gate::compiled("native_unchanged_build", &done) {
            return;
        }
    }
    assert!(
        cached.len() > 7,
        "most values do not stop a build: {cached:?}"
    );
    assert!(cached.contains(&"CPATH".into()) && cached.contains(&"MIND_INTDOT".into()));
}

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
        let inputs = &record["metadata"]["input_inventory"]["dependencies"];
        let inputs = inputs[0].as_str().expect("one hash");
        assert_eq!((key.len(), inputs.len()), (64, 64));
        Some([key.to_string(), inputs.to_string()])
    };
    let (Some(first), Some(again)) = (words("first"), words("first")) else {
        return;
    };
    assert_eq!(first, again, "the control: one user has one name");
    let other = words("other").expect("a build");
    assert_ne!(first[0], other[0], "the name of the record");
    assert_ne!(first[1], other[1], "the hash of the inputs");
}

/// With a variable for evidence keys nothing is read and nothing is written.
#[test]
fn a_key_for_evidence_turns_the_record_off() {
    let mut place = Place::new();
    for name in [
        "MLDSA_KEY",
        "MLDSA87_KEY",
        "SLHDSA_KEY",
        "ED25519_KEY",
        "VERIFY_PUBKEYS",
    ] {
        place.set(&format!("MIND_EVIDENCE_{name}"), MARK);
        place.never_keeps(name);
        assert!(!place.dir.join("target").exists(), "{name}: a record");
    }
    let key = place.env.clone();
    place.env.clear();
    place.builds_after("without a key", &[]);
    let state = |path: PathBuf| {
        let meta = fs::metadata(&path).expect("the record");
        (
            fs::read(&path).expect("the record"),
            meta.ino(),
            meta.mtime_nsec(),
        )
    };
    let before = state(place.record());
    place.env = key;
    place.never_keeps("a record is there");
    assert_eq!(state(place.record()), before);
}

/// What another user can write is no record: a cut one, a changed one, one that others can read,
/// one with another key.
#[test]
fn a_record_that_this_user_did_not_write_is_none() {
    let place = Place::new();
    place.builds_after("the first build", &[]);
    let line = fs::read_to_string(place.record()).expect("the record");
    let flip = |at: usize| {
        let other = if line.as_bytes()[at] == b'0' {
            "1"
        } else {
            "0"
        };
        format!("{}{other}{}", &line[..at], &line[at + 1..])
    };
    let ends: Vec<usize> = line.match_indices([' ', '\n']).map(|(at, _)| at).collect();
    for (what, text) in [
        ("a cut record", line[..line.len() / 2].to_string()),
        ("an empty record", String::new()),
        ("another state of mindc", flip(ends[1] - 1)),
        ("another content of mindc", flip(ends[2] - 1)),
        ("another seal", flip(ends[3] - 1)),
        ("another salt", flip(ends[4] - 1)),
        ("another digest", flip(ends[5] - 1)),
        ("another form", line.replace("kept-1", "kept-0")),
        ("a word more", line.replacen('\n', " x\n", 1)),
        ("a report more", format!("{line}x\n")),
        (
            "another report",
            line.replace("level off: 0", "level off: 1"),
        ),
        ("no report", line[..=ends[5]].to_string()),
        ("a record of another build", line.clone()),
    ] {
        if what == "a record of another build" {
            place.write("main.mind", &PROGRAM.replace('3', "5"));
        }
        // The control: the record as it was written stands, and only the change ends it.
        fs::write(place.record(), &line).expect("the record");
        assert_eq!(
            place.keeps(&[]),
            what != "a record of another build",
            "{what}"
        );
        fs::write(place.record(), text).expect("the record");
        place.builds_after(what, &[]);
    }
    fs::set_permissions(place.record(), fs::Permissions::from_mode(0o644)).expect("the mode");
    place.builds_after("a record that others can read", &[]);
    fs::write(place.home.join("mind/build-cache.key"), [7; 32]).expect("the key");
    place.builds_after("the key of another user", &[]);
    // A folder that is a link takes no record, and the build runs all the same.
    fs::remove_dir_all(place.dir.join("target")).expect("no records");
    std::os::unix::fs::symlink(&place.home, place.dir.join("target")).expect("a link");
    place.never_keeps("a link at target/");
}

/// Beside a program with no project a build writes the program and nothing else.
#[test]
fn a_program_with_no_project_has_no_record() {
    let place = Place::single();
    place.never_keeps("no project");
    let names = |dir: &Path| -> BTreeSet<String> {
        let found = fs::read_dir(dir).expect("a folder").flatten();
        found
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect()
    };
    assert_eq!(
        names(&place.dir),
        ["main.mind", "prog"].map(String::from).into()
    );
    assert_eq!(names(&place.home), BTreeSet::new());
}

/// The records before this form held the values of variables, in the folder `meta` of the cache. The
/// next build removes them with their objects, also with the record off, and leaves the newer ones.
#[test]
fn a_record_of_the_old_form_is_removed() {
    let old = format!("{{\n \"dep_hashes\": [\n  \"env=X {MARK}\"\n ]\n}}");
    let fill = |place: &Place| {
        for (level, name) in [("debug", 'a'), ("debug", 'b'), ("release", 'c')] {
            let (cache, name) = (
                format!("target/cpu/{level}/.cache"),
                name.to_string().repeat(64),
            );
            place.write(&format!("{cache}/meta/{name}.json"), &old);
            place.write(&format!("{cache}/objects/{name}.o"), MARK);
        }
    };
    for is_project in [true, false] {
        for key in [false, true] {
            let mut place = if is_project {
                Place::new()
            } else {
                Place::single()
            };
            fill(&place);
            assert_eq!(place.marked().len(), 6, "the search sees them");
            if key {
                place.set("MIND_EVIDENCE_MLDSA_KEY", "00");
            }
            assert!(!place.keeps(&[]));
            assert_eq!(
                place.marked(),
                Vec::<PathBuf>::new(),
                "project {is_project}, key {key}"
            );
            let left = place.dir.join("target").exists();
            assert_eq!(
                left,
                is_project && !key,
                "project {is_project}, key {key}: target/"
            );
        }
    }
    let place = Place::new();
    let newer = ["records/e.json", "objects/e.o"].map(|n| format!("target/cpu/debug/.cache/{n}"));
    for name in &newer {
        place.write(name, "newer");
    }
    assert!(!place.keeps(&[]));
    assert!(
        newer.iter().all(|name| place.dir.join(name).exists()),
        "the newer ones stay"
    );
}
