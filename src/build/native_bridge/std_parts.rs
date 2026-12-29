// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The std modules that a program imports and that the pinned seed does not hold.
//!
//! The seed is the same in every native build, so a module more in it changes every image. A module
//! outside of it joins only the build of a program that imports it, directly or through another std
//! module. It stands behind the seed and in front of the program, below `user_lo`: so it is std by
//! its place, and the compiler leaves out what nothing calls. The order is the one of the names.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::seed::sha256_hex;
use crate::ast::{Module, Node};
use crate::build::native_scope::NativeSourceSet;
use crate::ir::native_lane_profile::imported_std_modules;
use crate::project::stdlib::{
    STDLIB_MIND_SOURCES, declarations_of, given_on, own_std_name, std_import_roots, std_source,
};
use crate::project::toolchain_pin::MLIR_OR;

/// One module of this build: its name behind `std.`, its text, and whether the text is a file of the
/// project, which stands in the program already.
pub(super) struct StdPart {
    pub(super) module: &'static str,
    pub(super) source: Vec<u8>,
    pub(super) own: bool,
}

/// The modules that the sources of `set` import, those that these import, and those that a std module
/// gives on to them (`given_on`). One that the project supplies itself (`src/std/<m>.mind`) is that
/// file, as in the MLIR build, and no shipped text stands beside it. Each other one of `seed`, whose
/// texts are `seeds`, is left out. The text is the file in `MINDC_STD_DIR` when that is set, as for
/// the seed, else the one that the MLIR build takes. A program that does not parse gives nothing
/// here: admission refuses it.
pub(super) fn of(
    set: &NativeSourceSet,
    seed: &[&str],
    seeds: &[Vec<u8>],
) -> Result<Vec<StdPart>, String> {
    let project = match set {
        NativeSourceSet::Project { sources } => &sources[..],
        NativeSourceSet::SingleFile { .. } => &[],
    };
    let supplied: Vec<String> = project
        .iter()
        .map(|s| own_std_name(&s.module_path).to_string())
        .collect();
    let dir = std::env::var_os("MINDC_STD_DIR").map(PathBuf::from);
    let parse = |text: &&[u8]| {
        let text = std::str::from_utf8(text).ok()?;
        Some(crate::parser::one_parse::parse(text)?.0.clone())
    };
    let programs: Vec<Module> = set.ordered().iter().filter_map(parse).collect();
    let mut wanted = Vec::new();
    for ast in &programs {
        wanted.extend(imported_std_modules(ast).into_iter().map(str::to_string));
    }
    let given = Given::of(&programs, seed, seeds, dir.as_deref(), &supplied);
    wanted.extend(given.modules()?);
    let mut found: BTreeMap<&'static str, (Vec<u8>, bool)> = BTreeMap::new();
    while let Some(name) = wanted.pop() {
        let shipped = STDLIB_MIND_SOURCES.iter();
        let mut shipped = shipped.filter_map(|(path, _)| path.strip_prefix("std."));
        let Some(module) = shipped.find(|m| *m == name) else {
            continue;
        };
        let path = format!("std.{module}");
        let own = project
            .iter()
            .find(|s| own_std_name(&s.module_path) == path);
        if let Some(own) = own {
            found.insert(module, (own.source.clone(), true));
            continue;
        }
        if seed.contains(&module) || found.contains_key(module) {
            continue;
        }
        let text = match &dir {
            Some(dir) => {
                let file = dir.join(format!("{module}.mind"));
                std::fs::read_to_string(&file).map_err(|e| {
                    let file = file.display();
                    format!("cannot read std module '{file}': {e} (MINDC_STD_DIR is set)")
                })?
            }
            None => std_source(&path).unwrap_or_default().to_string(),
        };
        let file = format!("std/{module}.mind");
        match crate::parser::parse_with_diagnostics_in_file(&text, Some(&file)) {
            Ok(ast) => {
                let plain = given_on::plain(&ast).into_iter();
                wanted.extend(plain.filter_map(|p| Some(p.strip_prefix("std.")?.to_string())));
            }
            Err(errors) => super::refuse_parse(&errors, &text),
        }
        found.insert(module, (text.into_bytes(), false));
    }
    let parts = found.into_iter();
    Ok(parts
        .map(|(module, (source, own))| StdPart {
            module,
            source,
            own,
        })
        .collect())
}

/// The std modules that others give on to a program, read from the texts of this build.
struct Given<'p> {
    programs: &'p [Module],
    texts: BTreeMap<String, Module>,
}

impl<'p> Given<'p> {
    /// Only a module with a `pub import` is parsed, and what it names. One of `supplied` stands in
    /// `programs`, so the shipped text gives nothing on for it.
    fn of(
        programs: &'p [Module],
        seed: &[&str],
        seeds: &[Vec<u8>],
        dir: Option<&Path>,
        supplied: &[String],
    ) -> Self {
        let mut texts = BTreeMap::new();
        let mut open: Vec<String> = programs.iter().flat_map(std_import_roots).collect();
        while let Some(path) = open.pop() {
            let Some(module) = path.strip_prefix("std.") else {
                continue;
            };
            if supplied.contains(&path) {
                continue;
            }
            let place = seed.iter().position(|m| *m == module);
            let text = match (place.and_then(|at| seeds.get(at)), dir) {
                (Some(text), _) => String::from_utf8_lossy(text).into_owned(),
                (_, Some(dir)) => {
                    std::fs::read_to_string(dir.join(format!("{module}.mind"))).unwrap_or_default()
                }
                _ => std_source(&path).unwrap_or_default().to_string(),
            };
            let named = texts.values().any(|m| given_on::passes(m).contains(&path));
            if texts.contains_key(&path) || !named && !text.contains("pub import ") {
                continue;
            }
            if let Ok(ast) = crate::parser::parse(&text) {
                texts.insert(path, ast);
                open.extend(texts.values().flat_map(given_on::passes));
            }
        }
        Self { programs, texts }
    }

    /// The names of the modules that join. A name of one of them that one file of the program
    /// defines and another file calls is refused: the image has one table of names, and the call
    /// would take the function of the program where the MLIR build takes the one of std.
    fn modules(&self) -> Result<Vec<String>, String> {
        let programs: Vec<&Module> = self.programs.iter().collect();
        let joined = given_on::joined(&programs, |path| self.texts.get(path));
        let words = |program| {
            let mut words = given_on::Words::default();
            words.add(program);
            words
        };
        let files: Vec<given_on::Words> = programs.into_iter().map(words).collect();
        for path in &joined {
            let names = self.texts.get(path).and_then(given_on::functions);
            for name in names.into_iter().flatten() {
                let defined = files.iter().any(|file| file.defined.contains(name));
                let elsewhere = |file: &given_on::Words| {
                    file.used.contains(name) && !file.defined.contains(name)
                };
                if defined && files.iter().any(elsewhere) {
                    return Err(format!(
                        "`{name}` is a function of `{path}` and one of this program, and a file \
                         without a function of that name calls it: a native build has one table of \
                         names, so the call could take the wrong one. Give the function of the \
                         program another name{MLIR_OR}. No artifact written. (lane.call.ambiguous)"
                    ));
                }
            }
        }
        let names = joined.iter().filter_map(|path| path.strip_prefix("std."));
        Ok(names.map(str::to_string).collect())
    }
}

/// The refusal of a name that two std texts of this build declare, or a text and the compiler: the
/// compiler has one table of names for std, and the last definition would win without a word. Two
/// `extern "C"` declarations of a name are one C function. The first `seed` texts are pinned, so only
/// a name of a text behind them counts, or of one of `others`, which is not the shipped text.
pub(super) fn shared_name(
    modules: &[&str],
    sources: &[Vec<u8>],
    seed: usize,
    others: &[usize],
) -> Result<(), String> {
    let free = |at: usize| at >= seed || others.contains(&at);
    if modules.len() == seed && others.is_empty() {
        return Ok(());
    }
    let mut names: BTreeMap<String, (usize, bool)> = BTreeMap::new();
    for (at, source) in sources.iter().enumerate() {
        let text = std::str::from_utf8(source).unwrap_or_default();
        let whole;
        let ast = match declarations_of(modules[at], text) {
            Some(shipped) => shipped,
            None => {
                whole = crate::parser::parse(text)
                    .map_err(|_| format!("std/{}.mind does not parse", modules[at]))?;
                &whole
            }
        };
        for (name, foreign) in declared(&ast.items) {
            let refuse = |other: &str| {
                Err(format!(
                    "`std.{}` and {other} both declare `{name}`, and a native build has one table \
                     of names for the standard library, so one of them would stand for the other. \
                     Leave the import of `std.{}` out{MLIR_OR}. No artifact written. \
                     (scope.std_name_declared_twice)",
                    modules[at], modules[at]
                ))
            };
            if free(at) && !foreign && crate::number_fns::reserved(&name) {
                return refuse("the compiler");
            }
            match names.get(&name) {
                Some(&(other, c))
                    if (free(at) || free(other)) && other != at && !(c && foreign) =>
                {
                    return refuse(&format!("`std.{}`", modules[other]));
                }
                Some(_) => {}
                None => {
                    names.insert(name, (at, foreign));
                }
            }
        }
    }
    Ok(())
}

/// Each name that `items` declare, and whether it is a C function.
fn declared(items: &[Node]) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Node::FnDef(f, _) => out.push((f.name.clone(), false)),
            Node::Const { name, .. }
            | Node::StructDef { name, .. }
            | Node::EnumDef { name, .. }
            | Node::TypeAlias { name, .. } => out.push((name.clone(), false)),
            Node::ExternBlock { fns, .. } => out.extend(fns.iter().map(|f| (f.name.clone(), true))),
            Node::Block { stmts, .. } => out.extend(declared(stmts)),
            _ => {}
        }
    }
    out
}

/// The lines of the std note: the hash of the program's own source, then each module with the hash
/// of its source, and with the hash of the bundled text where the build took another one.
pub(super) fn evidence(parts: &[StdPart], program: &[u8]) -> String {
    let mut out = format!("program {}\n", sha256_hex(program));
    for part in parts {
        let name = format!("std.{}", part.module);
        let used = sha256_hex(&part.source);
        let shipped = STDLIB_MIND_SOURCES.iter().find(|(path, _)| *path == name);
        let shipped = shipped.map(|(_, text)| sha256_hex(text.as_bytes()));
        out.extend([&name, " ", &used]);
        if let Some(shipped) = shipped.filter(|shipped| *shipped != used) {
            out.extend([" bundled ", &shipped]);
        }
        out.push('\n');
    }
    out
}

/// `elf` with `text` as one more note. The notes move to the end of the file, for behind the old
/// ones can stand the literals or the loader path; the header gives them no place in memory.
pub(super) fn with_note(mut elf: Vec<u8>, text: &str) -> Option<Vec<u8>> {
    let word = |elf: &[u8], at: usize| {
        let bytes = elf.get(at..at.checked_add(8)?)?;
        usize::try_from(u64::from_le_bytes(bytes.try_into().ok()?)).ok()
    };
    let table = word(&elf, 32)?;
    let count = usize::from(u16::from_le_bytes(elf.get(56..58)?.try_into().ok()?));
    let mut rows = (0..count).map(|i| table + i * 56);
    let row = rows.find(|row| elf.get(*row..row + 4) == Some(&[4, 0, 0, 0]))?;
    let (from, size) = (word(&elf, row + 8)?, word(&elf, row + 32)?);
    let mut notes = elf.get(from..from.checked_add(size)?)?.to_vec();
    notes.extend((super::elf_note::STD_NOTE.len() as u32).to_le_bytes());
    notes.extend((text.len() as u32).to_le_bytes());
    notes.extend(1u32.to_le_bytes());
    for bytes in [super::elf_note::STD_NOTE, text.as_bytes()] {
        notes.extend(bytes);
        notes.resize(notes.len().next_multiple_of(4), 0);
    }
    elf.resize(elf.len().next_multiple_of(4), 0);
    for (field, value) in [(8, elf.len()), (16, 0), (24, 0), (32, notes.len()), (40, 0)] {
        elf[row + field..row + field + 8].copy_from_slice(&(value as u64).to_le_bytes());
    }
    elf.extend(notes);
    Some(elf)
}

#[cfg(test)]
#[path = "std_parts_tests.rs"]
mod tests;
