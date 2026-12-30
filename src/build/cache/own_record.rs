// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The content of the running `mindc`, remembered for each project of this user.
//!
//! One line stands beside the key of the user: the state of the file, its content, and the seal of
//! the user over both. It holds while the state is the same, so one build after an installation, and
//! not each, hashes 30 MB. A line that is wrong in any way is none, and the file is hashed.

use std::fs;
use std::io::Read as _;
use std::path::Path;

use super::cache_auth::{KEY_LEN, key_dir, open_no_follow, same_mac, sidecar_mac, user_key};
use crate::build::atomic_publish::publish_bytes;

const FORM: &str = "mindc-own-1";
const NAME: &str = "compiler.id";
/// The line has about 250 bytes.
const MOST: u64 = 1024;

/// The content that an earlier process read of the file in this `state`.
pub(super) fn recall(state: &str) -> Option<String> {
    let (folder, key) = (key_dir()?, user_key(false)?);
    read(&folder, &key, state)
}

/// Remember the `content` of the file in this `state`. A failure costs the next build its time.
pub(super) fn remember(state: &str, content: &str) {
    if let Some((folder, key)) = key_dir().zip(user_key(true)).filter(|_| !state.is_empty()) {
        let line = format!("{FORM} {state} {content} {}\n", seal(&key, state, content));
        let _ = publish_bytes(&folder.join(NAME), line.as_bytes(), Some(0o600), false);
    }
}

fn read(folder: &Path, key: &[u8; KEY_LEN], state: &str) -> Option<String> {
    let path = folder.join(NAME);
    let plain = fs::symlink_metadata(&path).is_ok_and(|of| of.is_file());
    let mut text = String::new();
    let file = open_no_follow(&path).ok().filter(|_| plain)?;
    file.take(MOST).read_to_string(&mut text).ok()?;
    let words: Vec<&str> = text.strip_suffix('\n')?.split(' ').collect();
    let [FORM, was, content, given] = words[..] else {
        return None;
    };
    let stands = !state.is_empty() && was == state && same_mac(given, &seal(key, was, content));
    stands.then(|| content.to_string())
}

fn seal(key: &[u8; KEY_LEN], state: &str, content: &str) -> String {
    sidecar_mac(key, &[FORM, state, content].map(str::as_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_stands_for_its_state_and_its_key_only() {
        let folder = tempfile::tempdir().unwrap();
        let (key, path) = ([7u8; KEY_LEN], folder.path().join(NAME));
        let read = |key: [u8; KEY_LEN], state: &str| read(folder.path(), &key, state);
        assert_eq!(read(key, "1:2:id"), None, "no line");
        let line = |content: &str, of: &str| {
            let given = seal(&key, "1:2:id", of);
            fs::write(&path, format!("{FORM} 1:2:id {content} {given}\n")).unwrap();
        };
        line("5|aa", "5|aa");
        assert_eq!(read(key, "1:2:id"), Some("5|aa".to_string()));
        assert_eq!(read(key, "1:3:id"), None, "another state of the file");
        assert_eq!(
            read([8; KEY_LEN], "1:2:id"),
            None,
            "the key of another user"
        );
        line("5|bb", "5|aa");
        assert_eq!(
            read(key, "1:2:id"),
            None,
            "a content that the seal does not cover"
        );
        fs::write(&path, format!("{FORM}  5|aa {}\n", seal(&key, "", "5|aa"))).unwrap();
        assert_eq!(read(key, ""), None, "a program with no state");
    }
}
