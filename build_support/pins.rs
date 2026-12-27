// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The files that `MANIFEST.txt` of a folder pins, one row for each: `name<TAB>size<TAB>sha256`.

use std::path::Path;

/// The name and the bytes of each pinned file in `dir`, in the order of the rows. An error when a
/// file is not its row, when a row is broken, and when an `.elf` file of the folder has no row.
pub fn pinned_files(dir: &Path) -> Result<Vec<(String, Vec<u8>)>, String> {
    use sha2::Digest as _;
    let at =
        |name: &str, e: std::io::Error| format!("cannot read {}: {e}", dir.join(name).display());
    let manifest = "MANIFEST.txt";
    let text = std::fs::read_to_string(dir.join(manifest)).map_err(|e| at(manifest, e))?;
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let name = line.split('\t').next().unwrap_or_default();
        let bytes = std::fs::read(dir.join(name)).map_err(|e| at(name, e))?;
        let sha = sha2::Sha256::digest(&bytes);
        let sha: String = sha.iter().map(|b| format!("{b:02x}")).collect();
        let row = format!("{name}\t{}\t{sha}", bytes.len());
        if line != row {
            return Err(format!(
                "{} is not the file that its row in {manifest} pins (file `{row}`, row `{line}`)",
                dir.join(name).display()
            ));
        }
        files.push((name.to_string(), bytes));
    }
    for entry in std::fs::read_dir(dir).map_err(|e| at("", e))? {
        let name = entry.map_err(|e| at("", e))?.file_name();
        let name = name.to_string_lossy();
        if name.ends_with(".elf") && !files.iter().any(|(pinned, _)| *pinned == name) {
            return Err(format!(
                "{} has no row in {manifest}",
                dir.join(&*name).display()
            ));
        }
    }
    Ok(files)
}
