// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A native build of a project with no change keeps its file.
//!
//! A build leaves a [`Record`] in the folder of the build cache, for this user alone (mode 0600): a
//! random salt, and one SHA-256 under the key of this user over all that the image depends on and
//! over the file that was written. Its name is a hash of the output under the same key. No name and no
//! value of an input stands in it, and no reader can try one. The next build is
//! done when the same digest comes out: the same project files, sources, options, variables and
//! bytes of `mindc` (they hold std and the compiler seed), and an output with the bytes, the rights
//! and the attributes that the build gave it. The record also remembers the hash of `mindc`.
//!
//! A build can report functions that a check sent back to the level off, and with `--verbose` each
//! rewrite that was dropped. It names each std module outside of the seed by the hash of its source, as
//! the note of the image does. These reports stand behind the record, under the same digest, and a
//! build that keeps its file says again the one that it was asked for.
//!
//! No record is read or written with no project, with an override of `key_env`, with a variable for
//! evidence keys, and on a host with no `/proc`. A build that warned leaves none: the next one says
//! it again. What cannot be read gives no digest, and the build runs.

use super::reports::Reports;
use super::seed::sha256_hex;
use super::{Governed, NativeRequest};
use crate::build::native_scope::Scope;
use crate::build::{atomic_publish, cache, source_key};
use crate::diagnostics::build_warnings;
use crate::project::BuildTarget;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

const FORM: &str = "mindc-kept-1";

/// The place of the record of an output, and what the image at that output depends on.
pub(super) struct Record {
    user: [u8; 32],
    root: PathBuf,
    place: PathBuf,
    out: PathBuf,
    project: Vec<String>,
    inputs: Vec<String>,
}

impl Record {
    /// The record of the build `req` that writes `out`. It is made before the sources are read, so
    /// a project file that changes while the build runs is seen in [`Self::write`]. What the build
    /// took from the manifest before is an input by its value.
    pub(super) fn open(req: &NativeRequest, governed: Governed, out: &str) -> Option<Self> {
        let (root, manifest) = governed?;
        let mut inputs = source_key::env_dep_entries()?;
        let own = |name: &std::ffi::OsStr| name.as_encoded_bytes().starts_with(b"MIND");
        for (name, value) in std::env::vars_os().filter(|(name, _)| own(name)) {
            if name.as_encoded_bytes().starts_with(b"MIND_EVIDENCE_") {
                return None;
            }
            inputs.push(format!("env={name:?} {value:?}"));
        }
        inputs.sort();
        let level = req.optimize.unwrap_or(manifest.build.optimize);
        let out = std::path::absolute(out).ok()?;
        let route = (req.emit, req.target, req.package, req.workspace_root);
        let levels = (req.optimize, level, req.native_opt, req.profile);
        inputs.push(format!("native={route:?} {levels:?} {root:?} {out:?}"));
        let folder = cache::cache_root(root, BuildTarget::Cpu, level);
        let folder = atomic_publish::confine_dir(root, &folder, false).ok()?;
        let user = cache::user_key(true)?;
        let name = cache::sidecar_mac(&user, &[b"output", out.as_os_str().as_encoded_bytes()]);
        Some(Self {
            user,
            root: root.clone(),
            place: folder.join("kept").join(name),
            out,
            project: project_files(root),
            inputs,
        })
    }

    /// The record with the sources of the build: `entry` (its path and its text) and its `scope`. A
    /// program with no scope is its entry.
    pub(super) fn with_sources(mut self, entry: (&Path, &[u8]), scope: &Scope) -> Option<Self> {
        let (path, text) = (entry.0.canonicalize().ok()?, sha256_hex(entry.1));
        self.inputs.push(format!("entry={path:?} {text}"));
        self.inputs.extend(sources(scope));
        Some(self)
    }

    /// Is the output the file that a build of these inputs wrote? Then one line says so, and the
    /// report of that build stands behind it.
    pub(super) fn is_kept(&self, verbose: bool) -> bool {
        let Some((size, reports)) = self.kept() else {
            return false;
        };
        let out = self.out.display();
        eprintln!("native: kept {out} ({size} bytes): nothing changed since it was built");
        Reports::of_text(&reports).say(verbose);
        true
    }

    /// The size of the output that stands, and the text of its reports.
    fn kept(&self) -> Option<(usize, String)> {
        let (record, reports) = self.stored()?;
        let mut image = Vec::new();
        let rights = read(&self.out, &mut image)?;
        let compiler = self.compiler(Some(&record))?;
        let given = (&image[..], &*reports, &rights);
        let now = self.digest(&record[4], &record[1..4], &compiler[1], given)?;
        if !cache::same_mac(&record[5], &now) {
            return None;
        }
        // The same `mindc` as another file: the next build finds this one.
        if compiler[0] != record[1] {
            let _ = self.write(&image, &reports);
        }
        Some((image.len(), reports))
    }

    /// The words of the record: the form, the state, the content and the seal of `mindc`, the salt
    /// and the digest, and the reports behind them. A file that others can read is no record.
    fn stored(&self) -> Option<([String; 6], String)> {
        let mut bytes = Vec::new();
        let rights = read(&self.place, &mut bytes)?;
        let text = String::from_utf8(bytes).ok()?;
        let (line, reports) = text.split_once('\n')?;
        let words: Vec<String> = line.split(' ').map(String::from).collect();
        let words: [String; 6] = words.try_into().ok()?;
        (words[0] == FORM && rights.is_private()).then(|| (words, reports.to_string()))
    }

    /// Record that `image` is at the output, and the `reports` of its build. A failure only costs the
    /// next build its time.
    fn write(&self, image: &[u8], reports: &str) -> Option<()> {
        if project_files(&self.root) != self.project {
            return None;
        }
        let rights = read(&self.out, &mut Vec::new())?;
        let compiler = self.compiler(self.stored().map(|(words, _)| words).as_ref())?;
        let salt = cache::hex(&cache::random_key().ok()?);
        let digest = self.digest(&salt, &compiler, &compiler[1], (image, reports, &rights))?;
        atomic_publish::create_plain_dir(self.place.parent()?).ok()?;
        let line = format!("{FORM} {} {salt} {digest}\n{reports}", compiler.join(" "));
        // Not flushed: a record that a power cut tears is no record.
        atomic_publish::publish_bytes(&self.place, line.as_bytes(), Some(0o600), false).ok()
    }

    /// The signature over the `salt` and the words `known` of `mindc` as the record has them, the
    /// content of this `mindc`, the file at the output (its bytes, the reports of its build, its rights)
    /// and all inputs.
    fn digest(
        &self,
        salt: &str,
        known: &[String],
        mindc: &str,
        (image, reports, rights): (&[u8], &str, &Rights),
    ) -> Option<String> {
        let (image, rights) = (sha256_hex(image), rights.text() + &Rights::new()?.text());
        let mut fields = vec![FORM, salt, mindc, &image, reports, &rights];
        let parts = [known, &self.project, &self.inputs];
        fields.extend(parts.into_iter().flatten().map(String::as_str));
        let fields: Vec<&[u8]> = fields.into_iter().map(str::as_bytes).collect();
        Some(cache::sidecar_mac(&self.user, &fields))
    }

    /// The state of the file of this `mindc`, its content, and the seal of the user over both. The
    /// content that a `record` remembers stands when its seal is right and the state is the same, so
    /// one build of a project, and not each, hashes 40 MB.
    fn compiler(&self, record: Option<&[String; 6]>) -> Option<[String; 3]> {
        let seal = |state: &str, content: &str| {
            cache::sidecar_mac(&self.user, &[FORM, state, content].map(str::as_bytes))
        };
        let known = record.filter(|r| cache::same_mac(&r[3], &seal(&r[1], &r[2])));
        let (state, content) = cache::running_content(known.map(|r| (&*r[1], &*r[2])))?;
        let seal = seal(&state, &content);
        Some([state, content, seal])
    }
}

/// The files of the project that fix its sources and its libraries, by their bytes.
fn project_files(root: &Path) -> Vec<String> {
    let hash = |name| fs::read(root.join(name)).map(|bytes| sha256_hex(&bytes));
    let files =
        ["Mind.toml", "Mind.lock"].map(|name| format!("project={name} {:?}", hash(name).ok()));
    let mut files = Vec::from(files);
    files.extend(source_key::path_dep_entries(root));
    files
}

#[cfg(feature = "cross-module-imports")]
fn sources(scope: &Scope) -> Vec<String> {
    let sources = scope.iter().flat_map(|scope| scope.sources()).enumerate();
    let part = |(at, source): (usize, &crate::project::single_file_scope::CapturedSource)| {
        let (module, path) = (source.module_path(), source.path());
        let hash = sha256_hex(source.source().as_bytes());
        format!("source={at:04} {module} {path:?} {hash}")
    };
    sources.map(part).collect()
}

#[cfg(not(feature = "cross-module-imports"))]
fn sources(_: &Scope) -> Vec<String> {
    Vec::new()
}

/// Who may do what with a file: its mode, its owner and its group, and each extended attribute (an
/// access list, a capability, a label). Of this process: the mode that it takes away from a new
/// file, its user and its group.
struct Rights {
    mode: u32,
    owner: (u32, u32),
    attributes: Vec<(Vec<u8>, Vec<u8>)>,
}

impl Rights {
    fn text(&self) -> String {
        format!("{:o} {:?} {:?}\n", self.mode, self.owner, self.attributes)
    }
}

#[cfg(target_os = "linux")]
impl Rights {
    fn new() -> Option<Self> {
        let status = fs::read_to_string("/proc/self/status").ok()?;
        let mask = status
            .lines()
            .find_map(|line| line.strip_prefix("Umask:"))?;
        Some(Self {
            mode: u32::from_str_radix(mask.trim(), 8).ok()?,
            // SAFETY: both only read an id of this process.
            owner: unsafe { (libc::geteuid(), libc::getegid()) },
            attributes: Vec::new(),
        })
    }

    fn of(file: &File) -> Option<Self> {
        use std::os::fd::AsRawFd as _;
        use std::os::unix::fs::MetadataExt as _;
        const MOST: usize = 65536; // the limit of Linux for the list and for one value
        let meta = file.metadata().ok()?;
        let (fd, mut names) = (file.as_raw_fd(), vec![0u8; MOST]);
        // SAFETY: the buffer has MOST bytes.
        let size = unsafe { libc::flistxattr(fd, names.as_mut_ptr().cast(), MOST) };
        let none = || std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOTSUP);
        names.truncate(match usize::try_from(size) {
            Ok(size) => size,
            Err(_) if none() => 0,
            Err(_) => return None,
        });
        let value = |name: &[u8]| {
            let mut value = vec![0u8; MOST];
            // SAFETY: `name` ends with its 0, and the buffer has MOST bytes.
            let size = unsafe {
                libc::fgetxattr(fd, name.as_ptr().cast(), value.as_mut_ptr().cast(), MOST)
            };
            value.truncate(usize::try_from(size).ok()?);
            Some((name.to_vec(), value))
        };
        Some(Self {
            mode: meta.mode(),
            owner: (meta.uid(), meta.gid()),
            attributes: names
                .split_inclusive(|b| *b == 0)
                .map(value)
                .collect::<Option<_>>()?,
        })
    }

    /// A file that only this user can read or write.
    fn is_private(&self) -> bool {
        self.mode & 0o077 == 0 && self.owner.0 == crate::project::identity::effective_uid()
    }
}

#[cfg(not(target_os = "linux"))]
impl Rights {
    fn new() -> Option<Self> {
        None
    }
    fn of(_: &File) -> Option<Self> {
        None
    }
    fn is_private(&self) -> bool {
        false
    }
}

/// The bytes of the plain file at `path`, and its rights. A link is none.
fn read(path: &Path, bytes: &mut Vec<u8>) -> Option<Rights> {
    fs::symlink_metadata(path).ok().filter(|m| m.is_file())?;
    let mut options = File::options();
    options.read(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, libc::O_NOFOLLOW);
    let mut file = options.open(path).ok()?;
    std::io::Read::read_to_end(&mut file, bytes).ok()?;
    Rights::of(&file)
}

/// Write the image: a new exclusive file plus a rename, mode 0755, no flush. A link at `out` is
/// replaced. Then record it with the `reports` of the build.
pub(super) fn publish(out: &str, image: &[u8], record: Option<&Record>, reports: &Reports) {
    let _ = Path::new(out).parent().map(fs::create_dir_all);
    if let Err(e) = atomic_publish::publish_bytes(Path::new(out), image, Some(0o755), false) {
        eprintln!("error[backend-native]: cannot write output '{out}': {e:#}");
        std::process::exit(2);
    }
    // A build that warned leaves no record: the next one says it again.
    let record = record.filter(|_| build_warnings::given() == 0);
    let _ = record.and_then(|record| record.write(image, &reports.text()));
    eprintln!(
        "native: wrote {out} ({} bytes) via the pure-MIND native-ELF backend \
         (zero MLIR/LLVM/clang)",
        image.len()
    );
}

/// Remove the records with values below the project, or beside a program with none.
pub(super) fn remove_old(governed: Governed, paths: &[String]) {
    let entry = paths.first().and_then(|entry| fs::canonicalize(entry).ok());
    let beside = entry.as_deref().and_then(Path::parent);
    if let Some(root) = governed.map(|(root, _)| root.as_path()).or(beside) {
        cache::remove_old_records(root);
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "unchanged_tests.rs"]
mod tests;
