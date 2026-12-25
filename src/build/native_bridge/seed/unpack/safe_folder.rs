// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The rule for the temporary folder of an image: nobody else can put a file in its place.
//!
//! The folder and each folder above it belong to root or to this user, and nobody else can write
//! there. In a folder with the sticky bit others can write, because only the owner of an entry can
//! move it. A group can write when it is the primary group of this user and has no other member.

use crate::project::identity::{effective_uid, private_group};
use std::os::unix::fs::MetadataExt as _;
use std::path::{Path, PathBuf};

/// The path of `temp` with no link in it, when that folder and each folder above it are safe. An
/// empty path is the current folder. The image goes to the returned path and not to `temp`,
/// because a link in `temp` can change after the check.
pub(super) fn real_and_safe(temp: &Path) -> Result<PathBuf, String> {
    let name = format!("the temporary folder '{}'", temp.display());
    let real = std::fs::canonicalize(temp.join("."));
    let real = real.map_err(|e| format!("cannot read {name}: {e}"))?;
    let me = effective_uid();
    for folder in real.ancestors() {
        let at = folder.display();
        let state = std::fs::metadata(folder)
            .map_err(|e| format!("cannot read the folder '{at}' of {name}: {e}"))?;
        let (owner, group) = (state.uid(), state.gid());
        let private = || private_group(group, me);
        if let Some(why) = fault(owner, group, state.mode() & 0o7777, me, private) {
            return Err(if folder == temp {
                format!("{name} {why}")
            } else {
                format!("the folder '{at}' in the path of {name} {why}")
            });
        }
        // Only the owner of an entry moves it in a folder with the sticky bit.
        if owner == me && state.mode() & 0o1000 == 0 {
            crate::project::identity::doubt::warn(folder, &state);
        }
    }
    Ok(real)
}

/// Why a user who is not `me` and not root can change the entries of a folder with this state.
fn fault(
    owner: u32,
    group: u32,
    mode: u32,
    me: u32,
    private: impl FnOnce() -> bool,
) -> Option<String> {
    if owner != 0 && owner != me {
        return Some(
            "belongs to another user, not to root and not to you. Set TMPDIR to a folder of your own"
                .to_string(),
        );
    }
    let who = match mode {
        _ if mode & 0o1000 != 0 => return None,
        _ if mode & 0o002 != 0 => "each user can write to it".to_string(),
        _ if mode & 0o020 != 0 && !private() => {
            format!("the group {group} can write to it, and that group is not yours alone")
        }
        _ => return None,
    };
    Some(format!(
        "has mode {mode:o}: {who}, and it has no sticky bit. Set TMPDIR to a folder of your own, \
         or run `chmod +t` on this one"
    ))
}

#[cfg(test)]
mod tests {
    use super::fault;

    /// The verdict for user 7 on a folder of `owner` and group 70, which is his alone or not.
    fn of(owner: u32, mode: u32, private: bool) -> Option<String> {
        fault(owner, 70, mode, 7, || private)
    }

    #[test]
    fn a_folder_of_root_or_of_this_user_that_nobody_else_can_write_is_safe() {
        for owner in [0, 7] {
            for mode in [0o700, 0o755, 0o500, 0o1777, 0o1775, 0o1773] {
                assert_eq!(of(owner, mode, false), None, "{owner} {mode:o}");
            }
            assert_eq!(of(owner, 0o775, true), None, "the own group");
        }
    }

    #[test]
    fn each_other_folder_is_refused_with_its_reason() {
        for mode in [0o700, 0o755, 0o1777] {
            let why = of(8, mode, true).expect("a folder of another user");
            assert!(why.starts_with("belongs to another user, "), "{why}");
        }
        for owner in [0, 7] {
            for mode in [0o777, 0o757, 0o702] {
                let why = of(owner, mode, true).expect("others can write");
                assert!(why.starts_with(&format!("has mode {mode:o}: each user ")));
            }
            let why = of(owner, 0o775, false).expect("a shared group");
            assert!(why.starts_with("has mode 775: the group 70 can "), "{why}");
        }
    }
}
