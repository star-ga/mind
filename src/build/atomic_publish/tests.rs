// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Tests of the writer: links, modes, temporary names and the folder of a build.

use super::*;
use std::os::unix::fs::{PermissionsExt, symlink};
use tempfile::TempDir;

const UMASK_CHILD: &str = "MINDC_UMASK_TEST_CHILD";

/// A requested mode passes the umask, as a file made by `open(2)` does. The
/// check runs in a child copy of this test binary: the umask is per process.
#[test]
fn publish_mode_passes_the_umask() {
    if let Some(dir) = std::env::var_os(UMASK_CHILD) {
        // SAFETY: umask(2) only sets the file mode mask of this child process.
        unsafe { libc::umask(0o077) };
        let dest = Path::new(&dir).join("a.out");
        publish_bytes(&dest, b"x", Some(0o755), true).unwrap();
        let mode = fs::metadata(&dest).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "a.out has mode {mode:o} under umask 077");
        return;
    }
    let td = TempDir::new().unwrap();
    let out = crate::project::child_env::command(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "build::atomic_publish::tests::publish_mode_passes_the_umask",
            "--test-threads=1",
        ])
        .env(UMASK_CHILD, td.path())
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}");
    assert!(text.contains("1 passed"), "the child ran no test: {text}");
}

/// A pipe stands for `/dev/null`: written by its own name and through a link, it stays a pipe.
#[test]
fn a_device_is_no_output() {
    use std::os::unix::fs::FileTypeExt;
    let td = TempDir::new().unwrap();
    let pipe = td.path().join("pipe");
    let name = std::ffi::CString::new(pipe.to_str().unwrap()).unwrap();
    // SAFETY: mkfifo(3) reads the path, a text that ends in 0 and lives in this frame.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let link = td.path().join("link");
    symlink(&pipe, &link).unwrap();
    for dest in [&pipe, &link] {
        let error = publish_bytes(dest, b"NEW", Some(0o755), true).unwrap_err();
        assert!(error.to_string().contains("name a file"), "{error}");
        let error = written_output(td.path(), dest).unwrap_err();
        assert!(error.to_string().contains("name a file"), "{error}");
        let error = clear_output_links([Path::new("-o"), dest]).unwrap_err();
        assert!(error.to_string().contains("name a file"), "{error}");
        assert!(fs::metadata(dest).unwrap().file_type().is_fifo());
    }
    assert!(written_output(td.path(), td.path()).is_err(), "a folder");
    assert_eq!(fs::read_dir(td.path()).unwrap().count(), 2, "no left over");
}

#[test]
fn publish_replaces_a_file_link_and_leaves_its_target() {
    let td = TempDir::new().unwrap();
    let victim = td.path().join("victim");
    fs::write(&victim, "ORIGINAL").unwrap();
    let dest = td.path().join("artifact");
    symlink(&victim, &dest).unwrap();
    publish_bytes(&dest, b"NEW", Some(0o755), true).unwrap();
    assert_eq!(fs::read(&victim).unwrap(), b"ORIGINAL");
    assert_eq!(fs::read(&dest).unwrap(), b"NEW");
    assert!(
        !fs::symlink_metadata(&dest)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(
        fs::metadata(&dest).unwrap().permissions().mode() & 0o777,
        0o755
    );
}

#[test]
fn unsynced_publish_replaces_a_link_keeps_the_mode_and_skips_the_flush() {
    let td = TempDir::new().unwrap();
    let victim = td.path().join("victim");
    fs::write(&victim, "ORIGINAL").unwrap();
    let dest = td.path().join("artifact");
    symlink(&victim, &dest).unwrap();
    let syncs = || SYNCS.with(std::cell::Cell::get);
    let before = syncs();
    publish_bytes(&dest, b"NEW", Some(0o755), false).unwrap();
    assert_eq!(syncs(), before, "the unsynced publish flushed");
    publish_bytes(&dest, b"NEWER", Some(0o755), true).unwrap();
    assert_eq!(syncs(), before + 1, "the synced publish did not flush");
    assert_eq!(fs::read(&victim).unwrap(), b"ORIGINAL");
    assert_eq!(fs::read(&dest).unwrap(), b"NEWER");
    assert_eq!(
        fs::metadata(&dest).unwrap().permissions().mode() & 0o777,
        0o755
    );
    let left: Vec<_> = fs::read_dir(td.path()).unwrap().flatten().collect();
    assert_eq!(left.len(), 2, "a temporary file was left behind");
}

#[test]
fn publish_keeps_the_mode_of_the_file_it_replaces() {
    let td = TempDir::new().unwrap();
    let dest = td.path().join("manifest");
    fs::write(&dest, "OLD").unwrap();
    fs::set_permissions(&dest, fs::Permissions::from_mode(0o640)).unwrap();
    publish_bytes(&dest, b"NEW", None, true).unwrap();
    let mode = fs::metadata(&dest).unwrap().permissions().mode() & 0o777;
    assert_eq!((fs::read(&dest).unwrap(), mode), (b"NEW".to_vec(), 0o640));
}

/// A link at the destination gives no mode: the new file has the mode of a new file.
#[test]
fn publish_takes_no_mode_from_the_target_of_a_link() {
    let td = TempDir::new().unwrap();
    let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
    let (named, dest, fresh) = (
        td.path().join("named"),
        td.path().join("dest"),
        td.path().join("fresh"),
    );
    fs::write(&named, "OLD").unwrap();
    fs::set_permissions(&named, fs::Permissions::from_mode(0o666)).unwrap();
    symlink(&named, &dest).unwrap();
    publish_bytes(&dest, b"NEW", None, true).unwrap();
    publish_bytes(&fresh, b"NEW", None, true).unwrap();
    assert_eq!(fs::read(&named).unwrap(), b"OLD");
    assert_eq!(mode(&dest), mode(&fresh));
    // Control: the mode of the named file is not the one of a new file.
    assert_ne!(mode(&named), mode(&fresh), "the umask is 0");
}

/// The rows are (old mode, same owner, same group, new mode).
#[test]
fn the_kept_mode_is_cut_only_where_somebody_would_gain_a_right() {
    for (old, owner, group, new) in [
        (0o460, true, true, 0o460),
        (0o604, true, true, 0o604),
        (0o660, false, true, 0o660),
        (0o664, false, true, 0o664),
        (0o640, false, true, 0o640),
        (0o604, false, true, 0o604),
        (0o460, false, true, 0o440),
        (0o406, false, true, 0o404),
        (0o664, true, false, 0o644),
        (0o660, true, false, 0o600),
        (0o460, false, false, 0o400),
        (0o777, false, false, 0o777),
    ] {
        let got = super::kept_mode(old, owner, group);
        assert_eq!(got, new, "from {old:o}: {got:o}");
    }
}

/// A file of another owner in the group of this process keeps the rights of the group.
/// Only root can make such a file.
#[test]
fn a_new_owner_in_the_same_group_keeps_the_rights_of_the_group() {
    use std::os::unix::fs::{MetadataExt, chown};
    // SAFETY: geteuid(2) has no argument and no error.
    let user = unsafe { libc::geteuid() };
    if user != 0 {
        eprintln!("NOT RUN: only root gives a file another owner");
        return;
    }
    let td = TempDir::new().unwrap();
    let dest = td.path().join("lock");
    for (old, new) in [(0o660, 0o660), (0o664, 0o664), (0o460, 0o440)] {
        fs::write(&dest, "OLD").unwrap();
        chown(&dest, Some(user + 1), None).unwrap();
        fs::set_permissions(&dest, fs::Permissions::from_mode(old)).unwrap();
        publish_bytes(&dest, b"NEW", None, true).unwrap();
        let md = fs::metadata(&dest).unwrap();
        assert_eq!((md.uid(), md.mode() & 0o777), (user, new), "from {old:o}");
    }
}

/// The file of another group: after the publish the group of this process has no right
/// that it did not have. The rows need a second group; root has any.
#[test]
fn a_new_group_gets_only_the_rights_that_everybody_had() {
    use std::os::unix::fs::{MetadataExt, chown};
    let td = TempDir::new().unwrap();
    let dest = td.path().join("manifest");
    fs::write(&dest, "OLD").unwrap();
    let own = fs::metadata(&dest).unwrap().gid();
    let mut groups = [0; 128];
    // SAFETY: getgroups(2) writes at most 128 ids to the array.
    let n = unsafe { libc::getgroups(128, groups.as_mut_ptr()) };
    let root = [own + 1]
        .into_iter()
        .filter(|_| unsafe { libc::geteuid() } == 0);
    let known = groups[..usize::try_from(n).unwrap()].iter().copied();
    let Some(other) = known.chain(root).find(|g| *g != own) else {
        eprintln!("NOT RUN: this user has one group only");
        return;
    };
    for (old, new) in [
        (0o460, 0o400),
        (0o640, 0o600),
        (0o664, 0o644),
        (0o604, 0o600),
    ] {
        chown(&dest, None, Some(other)).unwrap();
        fs::set_permissions(&dest, fs::Permissions::from_mode(old)).unwrap();
        publish_bytes(&dest, b"NEW", None, true).unwrap();
        let md = fs::metadata(&dest).unwrap();
        assert_eq!(md.gid(), own, "the new file has the group of the process");
        assert_eq!(md.mode() & 0o777, new, "from {old:o}");
    }
}

#[test]
fn write_atomic_does_not_follow_a_link_at_the_old_tmp_name() {
    let td = TempDir::new().unwrap();
    let victim = td.path().join("victim");
    fs::write(&victim, "ORIGINAL").unwrap();
    let dest = td.path().join("manifest.json");
    // The fixed sibling name the previous writer used.
    symlink(&victim, dest.with_extension("tmp")).unwrap();
    write_atomic(&dest, b"{}").unwrap();
    assert_eq!(fs::read(&victim).unwrap(), b"ORIGINAL");
    assert_eq!(fs::read(&dest).unwrap(), b"{}");
}

/// A name of the process id and a count could be taken by another user before the write.
#[test]
fn nobody_can_take_the_temporary_name_before_the_write() {
    let td = TempDir::new().unwrap();
    for n in 0..2_000 {
        let name = format!(".mind-publish.{}.{n}.tmp", std::process::id());
        symlink("victim", td.path().join(name)).unwrap();
    }
    write_atomic(&td.path().join("kept"), b"x").unwrap();
    assert!(!td.path().join("victim").exists());
}

#[test]
fn publish_leaves_no_temporary_file_when_the_rename_fails() {
    let td = TempDir::new().unwrap();
    let dest = td.path().join("dir_in_the_way");
    fs::create_dir(&dest).unwrap();
    assert!(publish_bytes(&dest, b"x", None, true).is_err());
    let left: Vec<_> = fs::read_dir(td.path()).unwrap().flatten().collect();
    assert_eq!(left.len(), 1, "a temporary file was left behind");
}

#[test]
fn confine_dir_refuses_a_link_that_leads_outside_and_creates_nothing_behind_it() {
    let td = TempDir::new().unwrap();
    let root = td.path().join("proj");
    let outside = td.path().join("outside");
    fs::create_dir_all(&root).unwrap();
    fs::create_dir_all(&outside).unwrap();
    symlink(&outside, root.join("target")).unwrap();
    let err = confine_dir(&root, &root.join("target/debug"), true).unwrap_err();
    assert!(
        format!("{err:#}").contains("resolves outside the project root"),
        "{err:#}"
    );
    assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
}

#[test]
fn confine_dir_refuses_an_inside_link_and_allows_a_linked_root() {
    let td = TempDir::new().unwrap();
    let root = td.path().join("proj");
    fs::create_dir_all(root.join("kept")).unwrap();
    fs::create_dir_all(root.join("target")).unwrap();
    for link in ["target/debug", "out"] {
        symlink(root.join("kept"), root.join(link)).unwrap();
        for (dir, create) in [(link.to_string(), true), (format!("{link}/a/b"), false)] {
            let err = confine_dir(&root, &root.join(dir), create).unwrap_err();
            let text = format!("{err:#}");
            assert!(text.contains("goes through the link"), "{text}");
            assert!(
                text.contains(&root.join(link).display().to_string()),
                "{text}"
            );
        }
    }
    assert_eq!(fs::read_dir(root.join("kept")).unwrap().count(), 0);
    let alias = td.path().join("alias");
    symlink(&root, &alias).unwrap();
    let got = confine_dir(&alias, &alias.join("target/release"), true).unwrap();
    assert_eq!(got, root.canonicalize().unwrap().join("target/release"));
}

#[test]
fn confine_dir_check_only_does_not_create() {
    let td = TempDir::new().unwrap();
    let root = td.path().join("proj");
    fs::create_dir_all(&root).unwrap();
    confine_dir(&root, &root.join("target/cpu/debug/.cache"), false).unwrap();
    assert!(!root.join("target").exists());
}

#[test]
fn clear_output_links_clears_each_spelling_of_the_output_operand() {
    let td = TempDir::new().unwrap();
    let victim = td.path().join("victim");
    fs::write(&victim, "ORIGINAL").unwrap();
    let plant = |name: &str| {
        let leaf = td.path().join(name);
        symlink(&victim, &leaf).unwrap();
        leaf.display().to_string()
    };
    let (a, b, c, d, e) = (plant("a"), plant("b"), plant("c"), plant("d"), plant("e"));
    let spellings: [(&str, Vec<String>); 4] = [
        ("a", vec!["-o".into(), a.clone()]),
        ("b", vec![format!("-o{b}")]),
        ("c", vec!["--output".into(), c.clone()]),
        ("d", vec![format!("--output={d}")]),
    ];
    // Control: an operand that no output flag names is left alone.
    clear_output_links(["-c".to_string(), e.clone()]).unwrap();
    assert!(
        fs::symlink_metadata(&e).is_ok(),
        "cleared a link no flag named"
    );
    for (name, args) in spellings {
        clear_output_links(&args).unwrap();
        let gone = fs::symlink_metadata(td.path().join(name)).is_err();
        assert!(gone, "{args:?} left the link in place");
    }
    assert_eq!(fs::read(&victim).unwrap(), b"ORIGINAL");
}

#[test]
fn confine_dir_returns_the_canonical_folder_and_refuses_one_others_can_write() {
    let td = TempDir::new().unwrap();
    let real = td.path().join("real_proj");
    fs::create_dir_all(&real).unwrap();
    let root = td.path().join("proj");
    symlink(&real, &root).unwrap();
    let got = confine_dir(&root, &root.join("target/debug"), true).unwrap();
    assert_eq!(got, real.canonicalize().unwrap().join("target/debug"));
    let mode = fs::metadata(&got).unwrap().permissions().mode() & 0o777;
    assert_eq!(
        mode & 0o022,
        0,
        "a folder the build made is group or world writable"
    );
    fs::set_permissions(&got, fs::Permissions::from_mode(0o777)).unwrap();
    let err = confine_dir(&root, &root.join("target/debug"), true).unwrap_err();
    assert!(format!("{err:#}").contains("writable by others"), "{err:#}");
}

#[test]
fn create_plain_dir_refuses_a_link_leaf() {
    let td = TempDir::new().unwrap();
    let real = td.path().join("real");
    fs::create_dir_all(&real).unwrap();
    let link = td.path().join("objects");
    symlink(&real, &link).unwrap();
    assert!(create_plain_dir(&link).is_err());
    assert!(create_plain_dir(&td.path().join("fresh/objects")).is_ok());
}

#[test]
fn a_folder_that_takes_no_file_is_named_with_the_reason_of_the_system() {
    let td = TempDir::new().unwrap();
    let dest = td.path().join("missing/artifact");
    let text = format!("{:#}", publish_bytes(&dest, b"x", None, true).unwrap_err());
    let reason = std::io::Error::from_raw_os_error(libc::ENOENT).to_string();
    assert!(text.contains(&dest.display().to_string()), "{text}");
    assert!(text.ends_with(&reason), "{text}");
}
