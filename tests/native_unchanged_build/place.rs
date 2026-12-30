// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A folder with a program, the folder of the user who builds it, and copies of `mindc`.

use crate::native_bridge_support::MINDC;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;

pub const PROGRAM: &str = "fn twice(x: i64) -> i64 { return x + x; }\n\
                       fn main() -> i64 { return twice(3) + 1; }\n";
pub const PROJECT: &str =
    "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
pub const MARK: &str = "SeCrEt4711";

/// A folder with a program, and the folder of the user who builds it.
pub struct Place {
    _temp: tempfile::TempDir,
    pub dir: PathBuf,
    pub home: PathBuf,
    pub mindc: PathBuf,
    pub env: Vec<(String, PathBuf)>,
}

impl Place {
    /// A project of one file.
    pub fn new() -> Self {
        let place = Self::single();
        place.write("Mind.toml", PROJECT);
        place
    }

    /// A program with no project. The name of the folder of the user is a value of `HOME`.
    pub fn single() -> Self {
        let temp = tempfile::tempdir().expect("a folder");
        let (dir, home) = (temp.path().join("p"), temp.path().join(MARK));
        fs::create_dir(&dir).expect("the folder of the program");
        fs::create_dir(&home).expect("the folder of the user");
        let (mindc, env) = (MINDC.into(), Vec::new());
        let place = Self {
            _temp: temp,
            dir,
            home,
            mindc,
            env,
        };
        place.write("main.mind", PROGRAM);
        place
    }

    pub fn write(&self, name: &str, text: &str) {
        let path = self.dir.join(name);
        fs::create_dir_all(path.parent().expect("a folder")).expect("a folder");
        fs::write(path, text).expect("a file");
    }

    pub fn set(&mut self, name: &str, value: impl Into<PathBuf>) {
        self.env = vec![(name.into(), value.into())];
    }

    pub fn out(&self) -> PathBuf {
        self.dir.join("prog")
    }

    /// The `mindc` that builds the program, with the variables of this place and no others.
    pub fn command(&self, options: &[&str]) -> Command {
        let mut mindc = Command::new(&self.mindc);
        mindc.env_clear();
        mindc.envs(self.env.iter().map(|(name, value)| (name, value)));
        let temp = Some(&self.home).filter(|home| home.is_dir());
        mindc.env("PATH", "/usr/bin:/bin");
        mindc.env("TMPDIR", temp.unwrap_or(&self.dir));
        mindc
            .env("HOME", &self.home)
            .env("XDG_CACHE_HOME", &self.home);
        mindc.args(["build", "main.mind", "--backend", "native", "--out", "prog"]);
        mindc.args(options).current_dir(&self.dir);
        mindc
    }

    /// One build: is the file of the build before kept? `Err`: the build is refused.
    pub fn build(&self, options: &[&str]) -> Result<bool, String> {
        self.says(options).map(|(kept, _)| kept)
    }

    /// The same, with all that the build says.
    pub fn says(&self, options: &[&str]) -> Result<(bool, String), String> {
        let inode = |path: &Path| fs::symlink_metadata(path).map(|m| m.ino()).ok();
        let before = inode(&self.out());
        let done = started(&mut self.command(options));
        let text = String::from_utf8_lossy(&done.stderr).into_owned();
        if !done.status.success() {
            return Err(text);
        }
        let (kept, wrote) = (
            text.contains("native: kept "),
            text.contains("native: wrote "),
        );
        assert_ne!(kept, wrote, "one of the two lines: {text}");
        let same = before == inode(&self.out());
        assert_eq!(kept, same, "the line and the file: {text}");
        Ok((kept, text))
    }

    pub fn keeps(&self, options: &[&str]) -> bool {
        self.build(options)
            .unwrap_or_else(|text| panic!("{options:?}: {text}"))
    }

    /// `change` makes the next build a build, and the one behind it keeps the file.
    pub fn builds_after(&self, change: &str, options: &[&str]) {
        assert!(!self.keeps(options), "{change}: kept");
        assert!(
            self.keeps(options),
            "{change}: the build behind it is not kept"
        );
    }

    /// Two builds that keep nothing.
    pub fn never_keeps(&self, why: &str) {
        assert!(!self.keeps(&[]) && !self.keeps(&[]), "{why}: kept");
    }

    /// The records of the builds without `--release`.
    pub fn records(&self) -> Vec<PathBuf> {
        let folder = fs::read_dir(self.dir.join("target/cpu/debug/.cache/kept"));
        let found = folder.into_iter().flatten().flatten();
        found.map(|entry| entry.path()).collect()
    }

    pub fn record(&self) -> PathBuf {
        let found = self.records();
        assert_eq!(found.len(), 1, "one record for one output: {found:?}");
        found[0].clone()
    }

    /// Each file below the two folders whose name or bytes hold the marker.
    pub fn marked(&self) -> Vec<PathBuf> {
        let (mut folders, mut found) = (vec![self.dir.clone(), self.home.clone()], Vec::new());
        while let Some(folder) = folders.pop() {
            for entry in fs::read_dir(folder).expect("a folder").flatten() {
                let path = entry.path();
                let kind = entry.file_type().expect("its kind");
                let bytes = kind.is_file().then(|| fs::read(&path).expect("its bytes"));
                let holds = |bytes: &[u8]| bytes.windows(MARK.len()).any(|w| w == MARK.as_bytes());
                if holds(entry.file_name().as_encoded_bytes()) || bytes.is_some_and(|b| holds(&b)) {
                    found.push(path.clone());
                }
                if kind.is_dir() {
                    folders.push(path);
                }
            }
        }
        found
    }
}

/// The end of `mindc`. A test beside this one can fork while a copy of `mindc` is open for its
/// writer: the copy starts when that child has started its own program.
pub fn started(mindc: &mut Command) -> std::process::Output {
    for _ in 0..100 {
        match mindc.output() {
            Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            done => return done.expect("mindc starts"),
        }
    }
    panic!("mindc is busy for 5 seconds");
}

/// The build ID in the file of a `mindc`: the 20 bytes behind the head of the note that holds it.
pub fn build_id(mindc: &str) -> String {
    let head = [&[4, 0, 0, 0, 20, 0, 0, 0, 3, 0, 0, 0], &b"GNU\0"[..]].concat();
    let bytes = fs::read(mindc).expect("mindc");
    let at = bytes.windows(head.len()).position(|w| w == head);
    let at = at.expect("the link of mindc writes a build ID") + head.len();
    let id = bytes[at..at + 20].iter();
    id.map(|byte| format!("{byte:02x}")).collect()
}

/// Change the last byte of a `mindc`, which belongs to the table of the sections and which no start
/// reads. The place, the inode, the size and the time of the last write stay.
pub fn other_byte(mindc: &Path) {
    use std::io::{Seek, SeekFrom, Write};
    let time = fs::metadata(mindc)
        .and_then(|m| m.modified())
        .expect("a time");
    let last = *fs::read(mindc).expect("mindc").last().expect("a byte");
    let mut file = fs::File::options().write(true).open(mindc).expect("mindc");
    file.seek(SeekFrom::End(-1)).expect("the last byte");
    file.write_all(&[last ^ 1]).expect("the last byte");
    file.set_modified(time).expect("a time");
}

/// A copy of `from` with `tail` behind its last byte.
pub fn copy_with(from: &Path, to: &Path, tail: &[u8]) {
    let bytes = [&fs::read(from).expect("the original"), tail].concat();
    fs::write(to, bytes).expect("the copy");
    fs::set_permissions(to, fs::Permissions::from_mode(0o755)).expect("its mode");
}

pub fn copy_folder(from: &Path, to: &Path) {
    fs::create_dir(to).expect("a folder");
    for file in fs::read_dir(from).expect("a folder").flatten() {
        if file.path().is_file() {
            fs::copy(file.path(), to.join(file.file_name())).expect("a file");
        }
    }
}
