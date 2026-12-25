// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two ways by which another account can write a folder that `super::distrust_as` trusts: an entry
//! of an access list, and a group that only the listing of the host calls private. A build says so
//! and goes on; release 0.11 refuses such a folder unless `MINDC_TRUST_DIR` names it.

use std::fs::Metadata;
use std::os::unix::fs::MetadataExt;
use std::path::Path;

use crate::diagnostics::release_notice;

/// Print the warning about `path`, which this user owns and `super::distrust_as` trusts.
pub(crate) fn warn(path: &Path, md: &Metadata) {
    if !group_writes(md) {
        return;
    }
    let place = path.display();
    if has_extended_acl(path) {
        release_notice::warn(
            "build",
            "build.folder_access_list",
            &format!("an entry of the access list of {place} lets another account write it"),
        );
    }
    if group_of_another_name(md, super::effective_uid()) {
        release_notice::warn(
            "build",
            "build.folder_group_name",
            &format!("the group that can write {place} has not the name of your account"),
        );
    }
}

/// An access list shows as the group bits (its mask), so without them no entry of it can write.
/// The bits of a link say nothing.
fn group_writes(md: &Metadata) -> bool {
    !md.is_symlink() && md.mode() & 0o020 != 0
}

/// True when the group of `md` can write it and is not named for the user `euid`: neither its name
/// is the name of the user nor its number the uid.
pub(crate) fn group_of_another_name(md: &Metadata, euid: u32) -> bool {
    group_writes(md) && !named_for_user(md.gid(), euid)
}

#[cfg(target_os = "linux")]
fn named_for_user(gid: u32, euid: u32) -> bool {
    if gid == euid {
        return true;
    }
    let _one = super::ACCOUNTS.lock();
    // SAFETY: the lock is held, and each pointer is checked before it is read.
    unsafe {
        let (pw, gr) = (libc::getpwuid(euid), libc::getgrgid(gid));
        !pw.is_null()
            && !gr.is_null()
            && super::libc_text((*pw).pw_name) == super::libc_text((*gr).gr_name)
    }
}

// Other unix hosts trust no group, so nothing is left to doubt.
#[cfg(not(target_os = "linux"))]
fn named_for_user(_gid: u32, _euid: u32) -> bool {
    false
}

/// True when `path` has an access ACL beyond its mode bits. No ACL support on
/// the file system answers false; any other lookup failure answers true.
#[cfg(target_os = "linux")]
fn has_extended_acl(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Ok(c_path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return true;
    };
    let name = c"system.posix_acl_access";
    // SAFETY: both strings are NUL-terminated; a null buffer of size 0 asks for the size only.
    let size = unsafe { libc::getxattr(c_path.as_ptr(), name.as_ptr(), std::ptr::null_mut(), 0) };
    let errno = std::io::Error::last_os_error().raw_os_error();
    size > 0 || (size < 0 && !matches!(errno, Some(libc::ENODATA | libc::ENOTSUP)))
}

// shortcut: other unix hosts read no ACL here; upgrade with acl_get_file where one is needed.
#[cfg(not(target_os = "linux"))]
fn has_extended_acl(_path: &Path) -> bool {
    false
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn a_writing_group_is_doubted_by_its_name_only() {
        let td = tempfile::tempdir().unwrap();
        let md = |mode| {
            fs::set_permissions(td.path(), fs::Permissions::from_mode(mode)).unwrap();
            fs::metadata(td.path()).unwrap()
        };
        let gid = md(0o770).gid();
        assert!(!group_of_another_name(&md(0o770), gid), "number of the uid");
        assert!(
            group_of_another_name(&md(0o770), u32::MAX - 1),
            "no such user"
        );
        assert!(
            !group_of_another_name(&md(0o750), u32::MAX - 1),
            "it only reads"
        );
    }
}
