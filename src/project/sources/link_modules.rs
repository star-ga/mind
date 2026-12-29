// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A `.mind` link is a module under its own name (`src/net.mind` to
//! `os/net_linux.mind` is `net`), though the walk lists a source by its target.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use super::module_path_of;
use crate::ast::Node;
use crate::project::private_linkage::LinkagePlan;

fn hidden(name: &OsStr) -> bool {
    name.to_string_lossy().starts_with('.')
}

/// Is this entry of the walk hidden and no module? A hidden `.mind` file is a source like any
/// other, unless it can not be one: a link that leads nowhere (the lock of an editor), a file
/// that is not text or does not parse (`._name.mind`), or a second program entry (a copy).
pub(super) fn hidden_no_module(name: &OsStr, path: &Path) -> bool {
    if !hidden(name) {
        return false;
    }
    // A link has the kind of the file that it leads to, whatever its own name says.
    let source = |path: &Path| path.extension().is_some_and(|ext| ext == "mind");
    let linked = || path.canonicalize().is_ok_and(|target| source(&target));
    if !path.is_file() || !(source(path) || linked()) {
        return true;
    }
    let text = fs::read_to_string(path).ok();
    let Some(module) = text.and_then(|text| crate::parser::parse(&text).ok()) else {
        return true;
    };
    let main = |item: &Node| matches!(item, Node::FnDef(fd, _) if fd.name == "main");
    module.items.iter().any(main)
}

/// The sources that get an object each, and their linkage. A file that is in the set under two
/// module names (itself and a link to it, or two links) is one object: it defines its symbols
/// once, and both names mean them. The file under its own path stays, else the first link. The
/// plan marks under each name what that name does not call: what one of them keeps global stays.
pub(in crate::project) fn one_unit_a_file<'a>(
    sources: impl Iterator<Item = (&'a Path, &'a str)>,
    mut linkage: LinkagePlan,
) -> (Vec<(&'a Path, &'a str)>, LinkagePlan) {
    let mut sources: Vec<_> = sources.collect();
    let file = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let mut kept = BTreeMap::new();
    for &(path, _) in &sources {
        let target = file(path);
        let own = path == target;
        let slot = kept.entry(target).or_insert(path);
        if own {
            *slot = path;
        }
    }
    sources.retain(|&(path, _)| {
        let stays = kept.get(&file(path)).copied().unwrap_or(path);
        if stays != path {
            let other = linkage.remove(path).unwrap_or_default();
            if let Some(internal) = linkage.get_mut(stays) {
                internal.retain(|name| other.contains(name));
            }
        }
        stays == path
    });
    crate::project::link::twice::note(sources.iter().map(|(path, _)| *path));
    (sources, linkage)
}

/// Add what the walk does not list: a hidden entry, which is still the program,
/// and each link, a `(link, target)` pair, whose name a walked source imports
/// and its target does not have. A link that nothing imports by its name adds
/// nothing, so its target stays the one translation unit.
pub(super) fn add_unwalked(
    sources: &mut Vec<PathBuf>,
    links: &[(PathBuf, PathBuf)],
    src_dir: &Path,
    entry: &Path,
) {
    if entry.file_name().is_some_and(hidden) && !sources.iter().any(|file| file == entry) {
        sources.push(entry.to_path_buf());
    }
    if links.is_empty() {
        return;
    }
    let bare = |module: &str| module.strip_prefix("crate.").unwrap_or(module).to_string();
    let named: BTreeMap<String, PathBuf> = sources
        .iter()
        .map(|file| (bare(&module_path_of(file, src_dir)), file.clone()))
        .collect();
    let mut imports = BTreeSet::new();
    for file in sources.iter() {
        // A source that cannot be read or parsed is reported by its own compile.
        let Ok(text) = fs::read_to_string(file) else {
            continue;
        };
        if let Ok((_, paths)) = crate::parser::parse_with_imports(&text) {
            imports.extend(paths.iter().map(|path| bare(path)));
        }
    }
    // Two links of one name to one file are one module.
    let mut added = BTreeSet::new();
    let walked = sources.len();
    for (link, target) in links {
        let name = bare(&module_path_of(link, src_dir));
        // A name that another file has too: the import can mean two files.
        let two = named.get(&name).is_some_and(|file| file != target);
        // A link with the file name of its target is found by that name already.
        let found = link.file_stem() == target.file_stem() || named.contains_key(&name);
        if target == entry || (found && !two) {
            continue;
        }
        // An import of one word finds a file by its name, so it can mean this link too.
        let stem = |file: &Path| file.file_stem().and_then(OsStr::to_str).map(str::to_string);
        let same_name = |file: &&PathBuf| *file != target && stem(file) == stem(link);
        let rival = match named.get(&name).filter(|_| two) {
            Some(file) => Some(file),
            None => {
                let mut below = sources[..walked].iter();
                below.find(|file| file.parent() != Some(src_dir) && same_name(file))
            }
        };
        let by_stem = rival
            .and_then(|file| stem(file))
            .is_some_and(|stem| imports.contains(&stem));
        let names = |import: &String| {
            let rest = import.strip_prefix(name.as_str());
            let own = rest.is_some_and(|rest| rest.is_empty()) || !named.contains_key(import);
            own && rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
        };
        if (by_stem || imports.iter().any(names)) && added.insert((name.clone(), target)) {
            sources.push(link.clone());
        }
    }
}
