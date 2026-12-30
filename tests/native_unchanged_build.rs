// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A native build of a project with no change keeps its file, each change builds again, and the
//! record of a build tells nobody what the build was given.
//!
//! "Kept" is the line that `mindc` prints AND the same file: a build puts a new file at the output,
//! so the inode tells the two apart. Each row changes one thing that an image depends on, sees a
//! build, and then sees the next build keep it, so a row cannot pass because nothing is ever kept.
#![cfg(all(
    feature = "std-surface",
    feature = "cross-module-imports",
    target_os = "linux",
    target_arch = "x86_64"
))]

#[cfg(feature = "mlir-build")]
mod common;
mod native_bridge_support;
#[path = "native_unchanged_build/place.rs"]
mod place;
#[path = "native_unchanged_build/quiet.rs"]
mod quiet;
#[path = "native_unchanged_build/records.rs"]
mod records;
#[path = "native_unchanged_build/said.rs"]
mod said;
#[path = "native_unchanged_build/users.rs"]
mod users;
use native_bridge_support::{MINDC, repo_path, run};
#[cfg(feature = "mlir-build")]
use place::started;
use place::{PROGRAM, PROJECT, Place, copy_folder, copy_with, other_byte};
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::PathBuf;
#[cfg(feature = "mlir-build")]
use std::process::Command;

#[test]
fn a_build_with_no_change_keeps_the_file() {
    let place = Place::new();
    place.builds_after("the first build", &[]);
    assert!(place.keeps(&[]), "a third build");
    assert_eq!(run(&fs::read(place.out()).expect("the image")), 7);
    assert!(!place.keeps(&["--no-cache"]), "--no-cache builds always");
    assert!(place.keeps(&[]), "and leaves a record");
}

/// The LLVM cache takes `mindc` by its content too: the same place, size and time are not enough.
#[cfg(feature = "mlir-build")]
#[test]
fn another_compiler_misses_the_llvm_cache() {
    let place = Place::new();
    let own = place.home.join("mindc");
    copy_with(MINDC.as_ref(), &own, b"");
    let hits = || {
        let mut mindc = Command::new(&own);
        mindc.args(["build", "main.mind", "--backend", "mlir", "--out", "prog"]);
        mindc
            .current_dir(&place.dir)
            .env("XDG_CACHE_HOME", &place.home);
        let done = started(&mut mindc);
        let text = String::from_utf8_lossy(&done.stderr).contains("[CACHE HIT]");
        (
            common::gate::compiled("native_unchanged_build", &done),
            text,
        )
    };
    if !hits().0 {
        return;
    }
    assert_eq!(hits(), (true, true), "the same compiler");
    other_byte(&own);
    assert_eq!(hits(), (true, false), "one other byte");
    assert_eq!(hits(), (true, true), "the build behind it");
}

#[test]
fn a_change_of_the_source_or_of_an_option_builds_again() {
    let place = Place::new();
    place.builds_after("the first build", &[]);
    place.write("main.mind", &PROGRAM.replace('3', "4"));
    place.builds_after("one byte of the source", &[]);
    assert_eq!(run(&fs::read(place.out()).expect("the image")), 9);
    place.builds_after("a level", &["--release"]);
    place.builds_after("the optimiser off", &["--release", "--native-opt", "off"]);
    place.builds_after("the optimiser on", &["--native-opt", "full"]);
    place.builds_after("a memory layout", &["--native-profile", "bounded"]);
}

#[test]
fn a_change_of_the_output_builds_again() {
    let place = Place::new();
    place.builds_after("the first build", &[]);
    let whole = fs::read(place.out()).expect("the image");
    let mut other = whole.clone();
    *other.last_mut().expect("a byte") ^= 1;
    for (what, bytes) in [
        ("one byte", &other[..]),
        ("a cut file", &whole[..whole.len() - 1]),
    ] {
        fs::write(place.out(), bytes).expect("the output");
        place.builds_after(what, &[]);
        assert_eq!(fs::read(place.out()).expect("the image"), whole, "{what}");
    }
    fs::remove_file(place.out()).expect("no output");
    place.builds_after("no output", &[]);
    let real = place.dir.join("real");
    fs::rename(place.out(), &real).expect("a move");
    std::os::unix::fs::symlink(&real, place.out()).expect("a link");
    place.builds_after("a link at the output", &[]);
    assert!(
        fs::symlink_metadata(place.out())
            .expect("the output")
            .is_file()
    );
}

/// The mode, the group and the capability of the file are those that a build gives.
#[test]
fn a_change_of_the_rights_of_the_output_builds_again() {
    let place = Place::new();
    place.builds_after("the first build", &[]);
    let rights = |path: PathBuf| {
        let meta = fs::metadata(path).expect("the output");
        (meta.mode(), meta.uid(), meta.gid())
    };
    let given = rights(place.out());
    for mode in [0o644, 0o700, 0o500, 0o777, 0o4755] {
        fs::set_permissions(place.out(), fs::Permissions::from_mode(mode)).expect("the mode");
        place.builds_after(&format!("the mode {mode:o}"), &[]);
        assert_eq!(rights(place.out()), given);
    }
    let mut groups = [0; 64];
    // SAFETY: the buffer has room for 64 groups.
    let count = unsafe { libc::getgroups(64, groups.as_mut_ptr()) };
    let mut groups = groups[..usize::try_from(count).unwrap_or(0)].to_vec();
    groups.push(1); // root can give a file to each group
    let other = groups.iter().find(|group| {
        **group != given.2 && std::os::unix::fs::chown(place.out(), None, Some(**group)).is_ok()
    });
    if other.is_some() {
        place.builds_after("another group", &[]);
        assert_eq!(rights(place.out()), given);
    } else {
        eprintln!("not run: this user has one group");
    }
    let path = std::ffi::CString::new(place.out().into_os_string().into_encoded_bytes()).unwrap();
    // cap_net_bind_service, permitted and effective, revision 2 of the kernel structure
    let value: [u32; 5] = [0x0200_0001, 1 << 10, 0, 0, 0];
    let name = c"security.capability".as_ptr();
    // SAFETY: the path and the name end with a 0, and the value has 20 bytes.
    let set = unsafe { libc::setxattr(path.as_ptr(), name, value.as_ptr().cast(), 20, 0) };
    if set == 0 {
        place.builds_after("a capability", &[]);
        // SAFETY: as above, with no buffer.
        let left = unsafe { libc::getxattr(path.as_ptr(), name, std::ptr::null_mut(), 0) };
        assert!(left < 0, "the capability is still there");
    } else {
        eprintln!("not run: this user gives no capability");
    }
}

/// The compiler counts by its bytes: not by its place or its time.
#[test]
fn another_compiler_builds_again() {
    let mut place = Place::new();
    place.builds_after("the first build", &[]);
    place.mindc = place.home.join("mindc");
    copy_with(MINDC.as_ref(), &place.mindc, b"");
    let words = || fs::read_to_string(place.record()).expect("the record");
    let before = words();
    assert!(place.keeps(&[]), "the same bytes at another place");
    let word = |text: &str, at: usize| text.split(' ').nth(at).map(str::to_string);
    let after = words();
    assert_ne!(
        word(&before, 1),
        word(&after, 1),
        "the state of the new file"
    );
    assert_eq!(word(&before, 2), word(&after, 2), "the same content");
    assert!(place.keeps(&[]));
    assert_eq!(words(), after, "nothing to write");
    other_byte(&place.mindc);
    place.builds_after("one other byte: the same place, inode, size and time", &[]);
    copy_with(MINDC.as_ref(), &place.mindc, b"\0");
    place.builds_after("one byte more", &[]);
}

/// The files behind an override are not in the key, so with one no build is kept: std, the std of
/// the checker and the compiler seed.
#[test]
fn an_override_keeps_nothing() {
    let mut place = Place::new();
    let std = place.home.join("std");
    copy_folder(repo_path("std").as_ref(), &std);
    let seed = place.home.join("seed.elf");
    let pinned = repo_path("examples/mindc_mind/testdata/selfhost_loop/stage1.elf");
    copy_with(pinned.as_ref(), &seed, b"");
    for (name, value) in [
        ("MINDC_STD_DIR", &std),
        ("MIND_STDLIB_PATH", &std),
        ("MINDC_NATIVE_ELF", &seed),
    ] {
        place.set(name, value);
        place.never_keeps(name);
        assert_eq!(place.records(), Vec::<PathBuf>::new(), "{name}: a record");
    }
    place.set("MIND_NATIVE_OPT", "1");
    place.builds_after("a variable of the compiler", &[]);
    place.env.clear();
    place.builds_after("the variable is gone", &[]);
}

/// A source that no import names gives its constants to the scope, so it is a part of the key.
#[test]
fn a_change_of_a_file_of_the_project_builds_again() {
    let place = Place::new();
    place.write("part.mind", "pub fn part() -> i64 { return 5; }\n");
    place.write("beside.mind", "pub const BESIDE: i64 = 1;\n");
    place.write(
        "main.mind",
        "import part;\n\nfn main() -> i64 { return part(); }\n",
    );
    place.builds_after("the first build", &[]);
    place.write("part.mind", "pub fn part() -> i64 { return 6; }\n");
    place.builds_after("a file that is imported", &[]);
    assert_eq!(run(&fs::read(place.out()).expect("the image")), 6);
    place.write("beside.mind", "pub const BESIDE: i64 = 2;\n");
    place.builds_after("a file that nothing imports", &[]);
    place.write("more.mind", "pub const MORE: i64 = 2;\n");
    place.builds_after("one file more", &[]);
    place.write("Mind.toml", &format!("{PROJECT}\n# a comment\n"));
    place.builds_after("the project file", &[]);
    place.write("Mind.lock", "# a comment\n");
    place.builds_after("the lock file", &[]);
}

/// A build that warned says it again: its file is not kept, also when the warning is a plain line.
#[test]
fn a_build_with_a_warning_is_not_kept() {
    let place = Place::new();
    place.write(
        "main.mind",
        &format!("// mind: native_opt = most\n{PROGRAM}"),
    );
    place.never_keeps("a warning about the source");
    place.write("main.mind", PROGRAM);
    place.builds_after("no warning", &[]);
    for (what, text) in [
        (
            "an unknown key of [build]",
            format!("{PROJECT}colour = 1\n"),
        ),
        (
            "an unknown table",
            format!("{PROJECT}\n[colour]\nred = 1\n"),
        ),
        (
            "an unknown key of [targets]",
            format!("{PROJECT}\n[targets.cpu]\nbackend = \"cpu\"\ncolour = 1\n"),
        ),
    ] {
        place.write("Mind.toml", &text);
        place.never_keeps(what);
    }
}

/// What each build says before it asks for the record does not stop the record: a file that takes the
/// place of a std module, and one that does not. The build that keeps its file says the line too.
#[test]
fn a_project_with_a_std_module_of_its_own_is_kept() {
    let regex = "pub fn own_answer() -> i64 { return 7; }\n";
    let vec = "pub fn vec_new() -> i64 { return 0; }\n";
    for (module, text, main, line) in [
        (
            "regex",
            regex,
            "import std.regex;\n\nfn main() -> i64 { return own_answer(); }\n",
            "note: std.regex is taken from ",
        ),
        (
            "vec",
            vec,
            "use std.vec;\n\nfn main() -> i64 { return 7; }\n",
            "warning[stdlib]: std.vec stays the bundled module",
        ),
    ] {
        let place = Place::new();
        place.write("main.mind", main);
        place.write(&format!("std/{module}.mind"), text);
        for kept in [false, true, true] {
            let (is_kept, says) = place.says(&[]).unwrap_or_else(|text| panic!("{text}"));
            assert!(says.contains(line), "{says}");
            assert_eq!(is_kept, kept, "{module}: {says}");
        }
        assert_eq!(run(&fs::read(place.out()).expect("the image")), 7);
        place.write(&format!("std/{module}.mind"), &format!("{text}// more\n"));
        // The file is an input when the program takes it, and only then.
        assert_eq!(
            place.keeps(&[]),
            module == "vec",
            "{module}: a change of it"
        );
        assert!(place.keeps(&[]), "{module}: the build behind it");
    }
}
