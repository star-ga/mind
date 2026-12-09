// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Rule 2: a foreign or shared-directory manifest does not govern the build (moved part).

use super::*;

// ---------------------------------------------------------------------------
// Rule 2: a foreign or shared-directory manifest does not govern the build
// ---------------------------------------------------------------------------

/// `<scratch>/shared` holds an foreign manifest whose `output` names the
/// outside file; the outside builds `shared/v.mind` from its own directory.
fn shared_dir_with_output(scratch: &Path, outside_file: &Path) -> PathBuf {
    let shared = scratch.join("shared");
    fs::create_dir_all(&shared).unwrap();
    fs::write(
        shared.join("Mind.toml"),
        format!(
            "[package]\nname = \"x\"\nversion = \"0.1.0\"\n\n[build]\noutput = \"{}\"\n",
            outside_file.display()
        ),
    )
    .unwrap();
    fs::write(shared.join("v.mind"), MAIN7).unwrap();
    shared
}

#[test]
fn a_manifest_in_a_directory_others_can_write_does_not_govern() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let other_home = td.path().join("other_home");
    fs::create_dir_all(&other_home).unwrap();
    let v = foreign_file(td.path(), "other_home/precious");
    let before = snapshot(&v);
    let shared = shared_dir_with_output(td.path(), &v);
    fs::set_permissions(&shared, fs::Permissions::from_mode(0o777)).unwrap();
    let entry = shared.join("v.mind");
    let out = run_in(&other_home, &home, &["build", entry.to_str().unwrap()], &[]);
    assert_refused_naming(&out, &shared.display().to_string());
    assert_eq!(snapshot(&v), before, "outside file changed");
    assert!(
        !shared.join(".mind-build.lock").exists(),
        "lock left in shared dir"
    );
    assert!(!shared.join("target").exists(), "target left in shared dir");
}

#[test]
fn a_foreign_owned_manifest_does_not_govern() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let other_home = td.path().join("other_home");
    fs::create_dir_all(&other_home).unwrap();
    let v = foreign_file(td.path(), "other_home/precious");
    let before = snapshot(&v);
    let shared = shared_dir_with_output(td.path(), &v);
    if !give_to_other_user(&shared.join("Mind.toml")) {
        return;
    }
    let entry = shared.join("v.mind");
    let out = run_in(&other_home, &home, &["build", entry.to_str().unwrap()], &[]);
    assert_refused_naming(&out, "Mind.toml");
    assert_eq!(snapshot(&v), before, "outside file changed");
    assert!(!shared.join(".mind-build.lock").exists());
    assert!(!shared.join("target").exists());
}

#[test]
fn a_foreign_owned_git_bound_does_not_govern() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let other_home = td.path().join("other_home");
    fs::create_dir_all(&other_home).unwrap();
    let v = foreign_file(td.path(), "other_home/precious");
    let before = snapshot(&v);
    let shared = shared_dir_with_output(td.path(), &v);
    fs::create_dir_all(shared.join(".git")).unwrap();
    fs::create_dir_all(shared.join("vdir")).unwrap();
    fs::write(shared.join("vdir/w.mind"), MAIN7).unwrap();
    if !give_to_other_user(&shared.join(".git")) {
        return;
    }
    let entry = shared.join("vdir/w.mind");
    let out = run_in(&other_home, &home, &["build", entry.to_str().unwrap()], &[]);
    assert_refused_naming(&out, ".git");
    assert_eq!(snapshot(&v), before, "outside file changed");
}

#[test]
fn a_bare_build_does_not_adopt_a_foreign_manifest_above_it() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let v = foreign_file(td.path(), "other_home/precious");
    let before = snapshot(&v);
    let shared = shared_dir_with_output(td.path(), &v);
    fs::create_dir_all(shared.join("src")).unwrap();
    fs::write(shared.join("src/main.mind"), MAIN7).unwrap();
    fs::create_dir_all(shared.join("vdir")).unwrap();
    if !give_to_other_user(&shared.join("Mind.toml")) {
        return;
    }
    let out = build(&shared.join("vdir"), &home);
    assert_ne!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(stderr(&out).contains("refusing"), "{}", stderr(&out));
    assert_eq!(snapshot(&v), before, "outside file changed");
}

#[test]
fn the_bare_scan_stops_at_the_home_directory() {
    let td = TempDir::new().unwrap();
    // `<td>/Mind.toml` is the user's own and in a private directory, so it is
    // trusted by every rule; only the home bound can keep it from governing.
    fs::set_permissions(td.path(), fs::Permissions::from_mode(0o700)).unwrap();
    fs::create_dir_all(td.path().join("src")).unwrap();
    fs::write(td.path().join("Mind.toml"), manifest("above", "")).unwrap();
    fs::write(td.path().join("src/main.mind"), MAIN7).unwrap();
    let home = td.path().join("home");
    let cwd = home.join("work/sub");
    fs::create_dir_all(&cwd).unwrap();
    let out = build(&cwd, &home);
    assert_ne!(
        out.status.code(),
        Some(0),
        "the manifest above HOME governed"
    );
    assert!(stderr(&out).contains("Mind.toml"), "{}", stderr(&out));
    assert!(!td.path().join("target").exists(), "built above HOME");
}

#[test]
fn trust_dir_opt_in_is_one_exact_path() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let other_home = td.path().join("other_home");
    fs::create_dir_all(&other_home).unwrap();
    let v = foreign_file(td.path(), "other_home/precious");
    let shared = shared_dir_with_output(td.path(), &v);
    fs::set_permissions(&shared, fs::Permissions::from_mode(0o777)).unwrap();
    let canon = fs::canonicalize(&shared).unwrap();
    let entry = shared.join("v.mind");
    let args = ["build", entry.to_str().unwrap()];
    // wildcard, parent, relative and a sibling path do NOT opt in
    let parent = canon.parent().unwrap().display().to_string();
    let wild = format!("{}/*", parent);
    for wrong in [parent.as_str(), wild.as_str(), "shared", "/nonexistent"] {
        let out = run_in(&other_home, &home, &args, &[("MINDC_TRUST_DIR", wrong)]);
        assert_ne!(out.status.code(), Some(0), "opt-in `{wrong}` was accepted");
        assert!(
            stderr(&out).contains("refusing"),
            "opt-in `{wrong}` did not leave the trust refusal in place: {}",
            stderr(&out)
        );
    }
    // The exact canonical path does opt in: the manifest then governs, and the
    // output name rule (rule 1) still refuses its absolute `output`.
    let out = run_in(
        &other_home,
        &home,
        &args,
        &[("MINDC_TRUST_DIR", canon.to_str().unwrap())],
    );
    assert!(
        stderr(&out).contains("[build] output"),
        "the trusted manifest was not read: {}",
        stderr(&out)
    );
}

#[test]
fn controls_an_own_private_directory_and_a_linked_project_root_build() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let own = project(td.path(), "own", &manifest("own", ""));
    fs::set_permissions(&own, fs::Permissions::from_mode(0o755)).unwrap();
    let out = build(&own, &home);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    let link = td.path().join("rootlink");
    symlink(&own, &link).unwrap();
    let out = build(&link, &home);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    // K1: no manifest anywhere, explicit file: a.out in the cwd, nothing else.
    let k1 = td.path().join("k1");
    fs::create_dir_all(&k1).unwrap();
    fs::write(k1.join("v.mind"), MAIN7).unwrap();
    let out = run_in(&k1, &home, &["build", "v.mind"], &[]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(k1.join("a.out").is_file());
}

#[test]
fn a_manifest_file_others_can_write_does_not_govern() {
    let td = TempDir::new().unwrap();
    let home = td.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let root = project(td.path(), "own", &manifest("own", ""));
    fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).unwrap();
    fs::set_permissions(root.join("Mind.toml"), fs::Permissions::from_mode(0o666)).unwrap();
    let out = build(&root, &home);
    assert_refused_naming(&out, "Mind.toml");
    assert!(
        stderr(&out).contains("writable by others"),
        "{}",
        stderr(&out)
    );
    assert!(
        !root.join("target").exists(),
        "built from a world-writable manifest"
    );
}
