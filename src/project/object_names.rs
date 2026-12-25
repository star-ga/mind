// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Object file names of one build. Two inputs never share an object file: a
//! second `util.c`, or a second `mod.mind` in another folder, would overwrite
//! the first one and leave its names undefined at the link.

use std::collections::BTreeSet;
use std::path::Path;

/// The names taken so far, compared without case (a folder may ignore it).
#[derive(Default)]
pub(super) struct ObjectNames(BTreeSet<String>);

impl ObjectNames {
    /// `preferred`, or `preferred-2`, `preferred-3`, ... when it is taken.
    /// The claim order is the input order, so the names repeat from build to
    /// build.
    pub(super) fn claim(&mut self, preferred: &str) -> String {
        let mut name = preferred.to_string();
        let mut next = 2usize;
        while !self.0.insert(name.to_lowercase()) {
            name = format!("{preferred}-{next}");
            next += 1;
        }
        name
    }

    /// The object name of one `.mind` source: the file stem, or for a target
    /// with a declared `sources` list the root-relative path with `_` for each
    /// separator. A name that is taken falls back to that path form.
    pub(super) fn claim_source(
        &mut self,
        source: &Path,
        project_root: &Path,
        explicit: bool,
    ) -> String {
        let stem = source.file_stem().map(|s| s.to_string_lossy().into_owned());
        let relative = || {
            let rel = source.strip_prefix(project_root).unwrap_or(source);
            rel.with_extension("")
                .components()
                .filter_map(|c| c.as_os_str().to_str())
                .collect::<Vec<_>>()
                .join("_")
        };
        let preferred = match stem {
            Some(stem) if !explicit && !self.0.contains(&stem.to_lowercase()) => stem,
            _ => relative(),
        };
        if preferred.is_empty() {
            return preferred;
        }
        self.claim(&preferred)
    }
}

#[cfg(test)]
mod tests {
    use super::ObjectNames;
    use std::path::Path;

    #[test]
    fn two_inputs_never_share_an_object_name() {
        let mut names = ObjectNames::default();
        let root = Path::new("p");
        assert_eq!(
            names.claim_source(Path::new("p/geo/mod.mind"), root, false),
            "mod"
        );
        assert_eq!(
            names.claim_source(Path::new("p/net/mod.mind"), root, false),
            "net_mod"
        );
        assert_eq!(names.claim("util"), "util");
        assert_eq!(names.claim("Util"), "Util-2");
    }
}
