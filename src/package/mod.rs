// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the “License”);
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an “AS IS” BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

mod install;
mod manifest;

pub use install::install_package;
pub use manifest::MindManifest;

use std::collections::BTreeMap;
use std::fs;
use std::fs::File;
use std::io::Cursor;
use std::io::Read;

use std::path::Component;
use std::path::Path;
use std::path::PathBuf;

use anyhow::anyhow;

use anyhow::Context;

use anyhow::Result;

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use sha2::Digest;
use sha2::Sha256;

use tar::Archive;
use tar::Builder;
use tar::Header;

pub fn build_package(out_path: &str, files: &[&str], manifest: &MindManifest) -> Result<()> {
    if manifest.files.len() != files.len() {
        return Err(anyhow!(
            "manifest lists {} files but {} were provided",
            manifest.files.len(),
            files.len()
        ));
    }

    let mut checksums = BTreeMap::new();

    let out_file =
        File::create(out_path).with_context(|| format!("unable to create {}", out_path))?;
    let encoder = GzEncoder::new(out_file, Compression::default());
    let mut builder = Builder::new(encoder);

    for (source, listed_name) in files.iter().zip(manifest.files.iter()) {
        if Path::new(listed_name).is_absolute() {
            return Err(anyhow!("manifest entry {listed_name} must be relative"));
        }
        let data = fs::read(source).with_context(|| format!("failed to read artifact {source}"))?;
        let mut hasher = Sha256::new();
        hasher.update(&data);
        let checksum = format!("{:x}", hasher.finalize());
        let filename = Path::new(listed_name)
            .file_name()
            .ok_or_else(|| anyhow!("manifest entry {listed_name} has no file name"))?;

        let mut header = Header::new_gnu();
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        builder.append_data(&mut header, filename, Cursor::new(data))?;

        checksums.insert(listed_name.clone(), checksum);
    }

    let mut manifest = manifest.clone();
    manifest.checksums = Some(checksums);

    let manifest_toml = manifest.to_toml()?;
    let manifest_bytes = manifest_toml.as_bytes();
    let mut header = Header::new_gnu();
    header.set_size(manifest_bytes.len() as u64);
    header.set_mode(0o644);
    header.set_cksum();
    builder.append_data(&mut header, "package.toml", Cursor::new(manifest_bytes))?;

    builder.finish()?;
    let mut encoder = builder.into_inner()?;
    encoder.try_finish()?;
    Ok(())
}

/// Largest `package.toml` accepted; the build side writes a few hundred bytes.
const MAX_MANIFEST_BYTES: u64 = 1 << 20;
const MANIFEST_NAME: &str = "package.toml";

pub fn inspect_package(path: &str) -> Result<MindManifest> {
    let file = File::open(path).with_context(|| format!("unable to open package {path}"))?;
    let decoder = GzDecoder::new(file);
    let mut archive = Archive::new(decoder);

    for entry in archive.entries()? {
        let entry = entry?;
        if member_name(&entry.path()?).ok().as_deref() != Some(MANIFEST_NAME) {
            continue;
        }
        if !entry.header().entry_type().is_file() {
            return Err(anyhow!("{MANIFEST_NAME} in package is not a regular file"));
        }
        return parse_manifest(&read_capped(entry, MAX_MANIFEST_BYTES)?);
    }
    Err(anyhow!("{MANIFEST_NAME} not found in package"))
}

/// The install folder `~/.mind/packages/<name>-<version>`; refuses a name or
/// version that is not a plain identifier (they become one path component).
pub fn default_install_dir(manifest: &MindManifest) -> Result<PathBuf> {
    validate_identity(manifest)?;
    Ok(packages_root()?.join(format!("{}-{}", manifest.name, manifest.version)))
}

fn packages_root() -> Result<PathBuf> {
    let home = dirs::home_dir().ok_or_else(|| anyhow!("unable to determine home directory"))?;
    Ok(home.join(".mind").join("packages"))
}

/// Name by the package-name rule, version by `[0-9A-Za-z.+-]{1,64}`.
fn validate_identity(manifest: &MindManifest) -> Result<()> {
    crate::build::validate_package_name(&manifest.name).map_err(|e| anyhow!("{e}"))?;
    let version = &manifest.version;
    let valid = (1..=64).contains(&version.len())
        && version
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b".+-".contains(&b));
    if !valid {
        return Err(anyhow!(
            "invalid package version {version:?}: must match [0-9A-Za-z.+-]{{1,64}}"
        ));
    }
    Ok(())
}

/// The one plain file name of an archive member (`./` prefixes dropped);
/// a nested, absolute or `..` path is refused.
fn member_name(path: &Path) -> Result<String> {
    let mut parts = path.components().filter(|c| *c != Component::CurDir);
    match (parts.next(), parts.next()) {
        (Some(Component::Normal(name)), None) => name
            .to_str()
            .map(str::to_owned)
            .ok_or_else(|| anyhow!("package entry {} is not UTF-8", path.display())),
        _ => Err(anyhow!(
            "package entry {} must be a plain file name",
            path.display()
        )),
    }
}

/// Read at most `limit` bytes; more is an error, never a silent cut.
fn read_capped(reader: impl Read, limit: u64) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    reader.take(limit.saturating_add(1)).read_to_end(&mut buf)?;
    if buf.len() as u64 > limit {
        return Err(anyhow!("package entry is larger than {limit} bytes"));
    }
    Ok(buf)
}

fn parse_manifest(bytes: &[u8]) -> Result<MindManifest> {
    let text = std::str::from_utf8(bytes).context("package.toml is not UTF-8")?;
    Ok(toml::from_str(text)?)
}
