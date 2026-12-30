// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");

//! The identity of a `mindc`, one for the build cache and for the record of a native build: the
//! bytes of its file. A place, a size and a time name no content: another compiler can have all
//! three. A failure is `None`, which callers treat as "no cache" and never as a fixed value.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The version of the package and the content of the file `exe`: `<version>|<size>|<hash>`.
pub fn compiler_identity_string(exe: &Path) -> Option<String> {
    let is_self = std::env::current_exe().is_ok_and(|current| current == exe);
    let content = if is_self {
        running_content(None)?.1
    } else {
        content(exe)?
    };
    Some(format!("{}|{content}", env!("CARGO_PKG_VERSION")))
}

/// The state of the file of this process, and its content. `known` is such an answer of an earlier
/// process: its content stands while the state is the same. The state is the device, the inode, the
/// size, the time of the last write and the time of the last change (which no call sets) and the
/// build ID of this program: two images can be mounted in turn at one place with all five equal.
/// With no build ID the state is empty, and nothing is remembered.
pub(crate) fn running_content(known: Option<(&str, &str)>) -> Option<(String, String)> {
    static CONTENT: OnceLock<Option<String>> = OnceLock::new();
    let exe = running()?;
    let state = state(stat(&fs::metadata(&exe).ok()?), super::build_id::own());
    let hashed = || CONTENT.get_or_init(|| own_content(&exe, &state)).clone();
    Some((state.clone(), remembered(known, &state, hashed)?))
}

/// The content that `known` has for this `state`, or else the one that `hashed` gives.
fn remembered(
    known: Option<(&str, &str)>,
    state: &str,
    hashed: impl FnOnce() -> Option<String>,
) -> Option<String> {
    let stands = known.filter(|(was, _)| !state.is_empty() && *was == state);
    stands.map_or_else(hashed, |(_, content)| Some(content.to_string()))
}

/// The content of the file `exe` of this process, whose state is `state`.
fn own_content(exe: &Path, state: &str) -> Option<String> {
    #[cfg(feature = "std-surface")]
    if let Some(known) = super::own_record::recall(state) {
        return Some(known);
    }
    let content = content(exe)?;
    #[cfg(feature = "std-surface")]
    super::own_record::remember(state, &content);
    #[cfg(not(feature = "std-surface"))]
    let _ = state;
    Some(content)
}

fn state(stat: Option<String>, build_id: Option<String>) -> String {
    let both = stat.zip(build_id);
    both.map_or_else(String::new, |(stat, id)| format!("{stat}:{id}"))
}

/// The file of this process, on Linux also when another one stands at its path now.
fn running() -> Option<PathBuf> {
    let own = Path::new("/proc/self/exe");
    if cfg!(target_os = "linux") && own.exists() {
        return Some(own.to_path_buf());
    }
    std::env::current_exe().ok()
}

#[cfg(unix)]
fn stat(of: &fs::Metadata) -> Option<String> {
    use std::os::unix::fs::MetadataExt as _;
    let written = (of.mtime(), of.mtime_nsec());
    let changed = (of.ctime(), of.ctime_nsec());
    Some(format!(
        "{}:{}:{}:{}.{}:{}.{}",
        of.dev(),
        of.ino(),
        of.size(),
        written.0,
        written.1,
        changed.0,
        changed.1
    ))
}

#[cfg(not(unix))]
fn stat(_: &fs::Metadata) -> Option<String> {
    None
}

/// `<size>|<hash>`. A `mindc` has 40 MB, so eight threads hash a part each, and the hash is the one
/// of these eight.
fn content(path: &Path) -> Option<String> {
    const PARTS: u64 = 8;
    let size = fs::metadata(path).ok()?.len();
    let step = size.div_ceil(PARTS);
    let part = |at: u64| {
        let mut file = File::open(path).ok()?;
        file.seek(SeekFrom::Start(at)).ok()?;
        let mut bytes = Vec::with_capacity(usize::try_from(step).ok()?);
        file.take(step).read_to_end(&mut bytes).ok()?;
        Some(hash(&bytes))
    };
    let parts = std::thread::scope(|threads| {
        let start = |k| threads.spawn(move || part(k * step));
        let started: Vec<_> = (0..PARTS).map(start).collect();
        let done = started.into_iter().map(|thread| thread.join().ok()?);
        done.collect::<Option<String>>()
    });
    Some(format!("{size}|{}", hash(parts?.as_bytes())))
}

/// SHA-256, from the faster crate where the build has it.
fn hash(bytes: &[u8]) -> String {
    #[cfg(feature = "std-surface")]
    let text = super::sha::hex(&<sha2::Sha256 as sha2::Digest>::digest(bytes));
    #[cfg(not(feature = "std-surface"))]
    let text = super::sha256_hex(bytes);
    text
}

#[cfg(test)]
mod tests {
    use super::{content, remembered, state};

    /// Two read-only images can be mounted in turn at one place: the device, the inode, the size
    /// and both times of the two `mindc` are equal, and only the build ID tells them apart.
    #[test]
    fn two_programs_with_five_equal_values_are_two() {
        let folder = tempfile::tempdir().unwrap();
        let [first, second] = ["first", "other"].map(|text| {
            let path = folder.path().join(text);
            std::fs::write(&path, text).unwrap();
            path
        });
        let state = |id: &str| state(Some("1:2:5:3.0:4.0".into()), Some(id.into()));
        let (was, old) = (state("aa"), content(&first).unwrap());
        let known = Some((&*was, &*old));
        // The control: the same program is remembered, and nothing is hashed.
        assert_eq!(remembered(known, &state("aa"), || None), Some(old.clone()));
        let now = remembered(known, &state("bb"), || content(&second));
        assert_eq!(now, content(&second));
        assert_ne!(now, Some(old), "the content of the other program");
    }

    #[test]
    fn a_program_with_no_build_id_is_hashed_each_time() {
        let none = state(Some("1:2:5:3.0:4.0".into()), None);
        assert_eq!((&*none, &*state(None, Some("aa".into()))), ("", ""));
        let hashed = || Some("new".to_string());
        assert_eq!(remembered(Some((&none, "old")), &none, hashed), hashed());
    }
}
