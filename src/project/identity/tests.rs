// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Unit tests for the project-boundary trust rule.

use super::find_project_root_for_file_checked_at;
use std::fs;
use tempfile::TempDir;

fn manifest(root: &std::path::Path) {
    fs::write(
        root.join("Mind.toml"),
        "[package]\nname = \"archive\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
}

#[test]
fn archive_invocation_root_adopts_nested_entry_without_git() {
    let td = TempDir::new().unwrap();
    manifest(td.path());
    let entry = td.path().join("docs").join("mindc-repros");
    fs::create_dir_all(&entry).unwrap();

    let got = find_project_root_for_file_checked_at(&entry, Some(td.path()))
        .unwrap()
        .expect("invocation-root manifest governs nested archive entry");
    assert_eq!(got, fs::canonicalize(td.path()).unwrap());
}

#[test]
fn archive_invocation_root_does_not_adopt_entry_outside_boundary() {
    let td = TempDir::new().unwrap();
    manifest(td.path());
    let outside = TempDir::new().unwrap();
    let entry = outside.path().join("docs");
    fs::create_dir_all(&entry).unwrap();

    assert!(
        find_project_root_for_file_checked_at(&entry, Some(td.path()))
            .unwrap()
            .is_none(),
        "a manifest cannot govern an entry outside the invocation root"
    );
}

#[test]
fn archive_invocation_does_not_adopt_unrelated_parent_manifest() {
    let td = TempDir::new().unwrap();
    manifest(td.path());
    let invocation = td.path().join("project");
    let entry = invocation.join("docs");
    fs::create_dir_all(&entry).unwrap();

    assert!(
        find_project_root_for_file_checked_at(&entry, Some(&invocation))
            .unwrap()
            .is_none(),
        "a parent manifest outside the invocation root must remain unrelated"
    );
}

#[cfg(unix)]
#[test]
fn trusted_dir_rule_refuses_a_directory_others_can_write() {
    use super::require_trusted_project_dir;
    use std::os::unix::fs::PermissionsExt;

    let td = TempDir::new().unwrap();
    manifest(td.path());
    fs::set_permissions(td.path(), fs::Permissions::from_mode(0o755)).unwrap();
    require_trusted_project_dir(td.path(), "Mind.toml").expect("own 0755 directory");
    fs::set_permissions(td.path(), fs::Permissions::from_mode(0o700)).unwrap();
    require_trusted_project_dir(td.path(), "Mind.toml").expect("own 0700 directory");
    fs::set_permissions(td.path(), fs::Permissions::from_mode(0o777)).unwrap();
    let err = require_trusted_project_dir(td.path(), "Mind.toml").unwrap_err();
    let text = format!("{err:#}");
    assert!(text.contains("writable by others"), "{text}");
    assert!(text.contains("Mind.toml"), "{text}");
    assert!(text.contains("MINDC_TRUST_DIR"), "{text}");
}

#[cfg(unix)]
#[test]
fn trusted_dir_rule_judges_group_write_by_the_private_group_rule() {
    use super::{effective_uid, private_group, require_trusted_project_dir};
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let td = TempDir::new().unwrap();
    manifest(td.path());
    fs::set_permissions(td.path(), fs::Permissions::from_mode(0o770)).unwrap();
    let gid = fs::metadata(td.path()).unwrap().gid();
    // The directory's group is the one this process made it in: whether it
    // is private depends on the host, the verdict must follow that answer.
    let verdict = require_trusted_project_dir(td.path(), "Mind.toml");
    assert_eq!(verdict.is_ok(), private_group(gid, effective_uid()));
    if let Err(err) = verdict {
        assert!(
            format!("{err:#}").contains("writable by its group"),
            "{err:#}"
        );
    }
    fs::set_permissions(td.path(), fs::Permissions::from_mode(0o750)).unwrap();
    require_trusted_project_dir(td.path(), "Mind.toml").expect("group read only");
}

#[cfg(unix)]
#[test]
fn a_folder_of_another_owner_is_distrusted_whatever_its_mode() {
    use super::distrust_as;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let td = TempDir::new().unwrap();
    fs::set_permissions(td.path(), fs::Permissions::from_mode(0o755)).unwrap();
    let md = fs::metadata(td.path()).unwrap();
    assert_eq!(distrust_as(&md, md.uid()), None, "the owner trusts it");
    let why = distrust_as(&md, md.uid() + 1).expect("another user must not");
    assert!(why.contains("is owned by uid"), "{why}");
}

#[test]
fn a_group_is_private_only_when_all_three_conditions_hold() {
    use super::group_is_private;
    let me = ["me".to_string()];
    assert!(group_is_private(7, "me", 7, &me, 0));
    assert!(group_is_private(7, "me", 7, &[], 0));
    assert!(
        !group_is_private(8, "me", 7, &me, 0),
        "not the primary group"
    );
    let two = ["me".to_string(), "other".to_string()];
    assert!(!group_is_private(7, "me", 7, &two, 0), "a second member");
    assert!(
        !group_is_private(7, "me", 7, &me, 1),
        "another entry has it as primary"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn a_group_that_cannot_be_looked_up_is_not_private() {
    use super::{effective_uid, private_group};
    assert!(!private_group(u32::MAX - 1, effective_uid()));
}

#[cfg(unix)]
#[test]
fn trusted_dir_rule_refuses_a_manifest_others_can_write() {
    use super::require_trusted_project_dir;
    use std::os::unix::fs::PermissionsExt;

    let td = TempDir::new().unwrap();
    manifest(td.path());
    fs::set_permissions(td.path(), fs::Permissions::from_mode(0o755)).unwrap();
    let file = td.path().join("Mind.toml");
    fs::set_permissions(&file, fs::Permissions::from_mode(0o644)).unwrap();
    require_trusted_project_dir(td.path(), "Mind.toml").expect("own 0644 manifest");
    fs::set_permissions(&file, fs::Permissions::from_mode(0o666)).unwrap();
    let err = require_trusted_project_dir(td.path(), "Mind.toml").unwrap_err();
    assert!(
        format!("{err:#}").contains("it is writable by others"),
        "{err:#}"
    );
}

#[cfg(unix)]
#[test]
fn trusted_dir_rule_refuses_a_missing_marker() {
    use super::require_trusted_project_dir;
    let td = TempDir::new().unwrap();
    assert!(require_trusted_project_dir(td.path(), "Mind.toml").is_err());
}

#[cfg(target_os = "linux")]
#[test]
fn mount_root_is_a_device_boundary() {
    use super::is_mount_root;
    // `/proc` is its own filesystem, a plain scratch folder is not.
    assert!(is_mount_root(std::path::Path::new("/proc")));
    let td = TempDir::new().unwrap();
    assert!(!is_mount_root(td.path()));
}

#[cfg(unix)]
#[test]
fn archive_invocation_rejects_entry_symlink_escape() {
    use std::os::unix::fs::symlink;

    let td = TempDir::new().unwrap();
    manifest(td.path());
    let outside = TempDir::new().unwrap();
    fs::create_dir_all(outside.path().join("docs")).unwrap();
    symlink(outside.path(), td.path().join("docs")).unwrap();

    assert!(
        find_project_root_for_file_checked_at(&td.path().join("docs"), Some(td.path()))
            .unwrap()
            .is_none(),
        "a symlinked entry outside the invocation root must be refused"
    );
}

/// A manifest that another build removes during the search. Unix only: no other
/// system has a trust check that can fail on the removed file.
#[cfg(unix)]
mod vanished {
    use super::super::{find_project_root_governed, manifest_governs_with, scan_for_manifest_from};
    use super::manifest;
    use std::fs;
    use std::path::{Path, PathBuf};
    use tempfile::TempDir;

    /// `manifest_governs` while another build removes the manifest of `gone`
    /// between the two looks.
    fn vanishing_in(gone: PathBuf) -> impl FnMut(&Path) -> anyhow::Result<bool> {
        move |dir: &Path| {
            manifest_governs_with(dir, || {
                if dir == gone {
                    fs::remove_file(dir.join("Mind.toml")).unwrap();
                }
            })
        }
    }

    /// A canonical folder with a manifest, and `sub` below it with its own.
    fn nested() -> (TempDir, PathBuf, PathBuf) {
        let td = TempDir::new().unwrap();
        let above = td.path().canonicalize().unwrap();
        let sub = above.join("sub");
        fs::create_dir(&sub).unwrap();
        manifest(&above);
        manifest(&sub);
        (td, above, sub)
    }

    #[test]
    fn a_manifest_that_vanishes_before_the_trust_check_is_no_project() {
        let td = TempDir::new().unwrap();
        assert!(!manifest_governs_with(td.path(), || {}).unwrap(), "none");
        manifest(td.path());
        assert!(manifest_governs_with(td.path(), || {}).unwrap(), "trusted");
        let file = td.path().join("Mind.toml");
        let got = manifest_governs_with(td.path(), || fs::remove_file(&file).unwrap());
        assert!(!got.expect("a vanished manifest is not refused"));
        assert!(!file.exists(), "the step between the looks did not run");
    }

    #[test]
    fn the_current_directory_scan_passes_a_vanished_manifest() {
        let (_td, above, sub) = nested();
        let got = scan_for_manifest_from(sub.clone(), vanishing_in(sub.clone()));
        assert_eq!(got.unwrap(), above);
        assert!(!sub.join("Mind.toml").exists());
    }

    #[test]
    fn the_search_below_a_git_root_passes_a_vanished_manifest() {
        let (_td, above, sub) = nested();
        fs::create_dir(above.join(".git")).unwrap();
        let got = find_project_root_governed(&sub, None, vanishing_in(sub.clone()));
        assert_eq!(got.unwrap(), Some(above));
        assert!(!sub.join("Mind.toml").exists());
    }

    #[test]
    fn a_vanished_entry_manifest_leaves_the_invocation_root() {
        let (_td, above, sub) = nested();
        let got = find_project_root_governed(&sub, Some(&above), vanishing_in(sub.clone()));
        assert_eq!(got.unwrap(), Some(above));
        assert!(!sub.join("Mind.toml").exists());
    }

    #[test]
    fn a_vanished_invocation_manifest_is_no_project() {
        let (_td, above, sub) = nested();
        fs::remove_file(sub.join("Mind.toml")).unwrap();
        let got = find_project_root_governed(&sub, Some(&above), vanishing_in(above.clone()));
        assert_eq!(got.unwrap(), None);
        assert!(!above.join("Mind.toml").exists());
    }

    #[test]
    fn a_manifest_that_is_still_there_keeps_the_refusal() {
        use super::super::{effective_uid, private_group};
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let td = TempDir::new().unwrap();
        manifest(td.path());
        let file = td.path().join("Mind.toml");
        let mode = |m| fs::set_permissions(&file, fs::Permissions::from_mode(m)).unwrap();
        mode(0o666);
        let err = manifest_governs_with(td.path(), || {}).unwrap_err();
        assert!(format!("{err:#}").contains("it is writable by others"));
        mode(0o660);
        let gid = fs::metadata(&file).unwrap().gid();
        let verdict = manifest_governs_with(td.path(), || {});
        assert_eq!(verdict.is_ok(), private_group(gid, effective_uid()));

        // Gone and back, this time open to others.
        mode(0o644);
        let err = manifest_governs_with(td.path(), || {
            fs::remove_file(&file).unwrap();
            manifest(td.path());
            mode(0o666);
        })
        .unwrap_err();
        assert!(format!("{err:#}").contains("it is writable by others"));
    }

    #[test]
    fn a_link_that_dangles_at_the_trust_check_keeps_the_refusal() {
        use std::os::unix::fs::symlink;

        let (td, elsewhere) = (TempDir::new().unwrap(), TempDir::new().unwrap());
        manifest(elsewhere.path());
        let target = elsewhere.path().join("Mind.toml");
        symlink(&target, td.path().join("Mind.toml")).unwrap();
        let err =
            manifest_governs_with(td.path(), || fs::remove_file(&target).unwrap()).unwrap_err();
        assert!(format!("{err:#}").contains("it cannot be inspected"));
    }

    /// The second look fails for another reason than absence: the folder became a
    /// file. It holds for root too, unlike the permission case below.
    #[test]
    fn a_second_look_that_fails_keeps_the_refusal() {
        let td = TempDir::new().unwrap();
        let dir = td.path().join("project");
        fs::create_dir(&dir).unwrap();
        manifest(&dir);
        let err = manifest_governs_with(&dir, || {
            fs::remove_dir_all(&dir).unwrap();
            fs::write(&dir, "").unwrap();
        })
        .unwrap_err();
        assert!(format!("{err:#}").contains("cannot be inspected"));
    }

    #[test]
    fn a_folder_that_cannot_be_read_keeps_the_refusal() {
        use super::super::effective_uid;
        use std::os::unix::fs::PermissionsExt;

        if effective_uid() == 0 {
            eprintln!("skipped: root reads a folder of any mode");
            return;
        }
        let td = TempDir::new().unwrap();
        manifest(td.path());
        let mode = |m| fs::set_permissions(td.path(), fs::Permissions::from_mode(m)).unwrap();
        let got = manifest_governs_with(td.path(), || mode(0o000));
        mode(0o700);
        let err = got.unwrap_err();
        assert!(format!("{err:#}").contains("it cannot be inspected"));
    }
}
