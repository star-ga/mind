// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The types that can come to a module by the files that it imports: those that a public
//! declaration names, with what they hold. What each file and each type brings is worked out once
//! for the program, and a module asks it with its own imports.

use std::collections::{BTreeMap, BTreeSet};
use std::slice::from_ref;

use super::Records;
use crate::ast::TypeAnn;
use crate::project::module_table::{ExportedFn, ModuleTable};
use crate::qualified_enums::{Registry, canonical_module, last_part};
use crate::type_checker::alias_cycles::names;

/// The types that can hold a value of a type that they do not say.
const OPEN: [&str; 6] = ["Vec", "Map", "map", "array", "Option", "Result"];

/// What brings types to a module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    /// The public declarations of an imported file.
    File,
    /// An open list or map of a file: it can hold each type of the file, also a hidden one, and
    /// each that comes to it.
    Open,
    /// A value of a type.
    Type,
}

type Place = (Kind, String);

/// What each place brings, as numbers of `places`.
#[derive(Clone, Debug, Default)]
pub(crate) struct Graph {
    numbers: BTreeMap<Place, usize>,
    places: Vec<Place>,
    brings: Vec<BTreeSet<usize>>,
    /// What a file keeps to itself, by its name: the file, and what such a function, constant or
    /// type brings to a module that names it all the same.
    hidden: BTreeMap<String, Vec<(usize, BTreeSet<usize>)>>,
}

impl Graph {
    fn number(&mut self, kind: Kind, name: &str) -> usize {
        let place = (kind, name.to_string());
        *self.numbers.entry(place).or_insert_with_key(|place| {
            self.places.push(place.clone());
            self.brings.push(BTreeSet::new());
            self.places.len() - 1
        })
    }

    /// The places that `start` brings, step by step, or the files alone that files give on.
    fn reached(&self, start: &[usize], only_files: bool) -> Vec<bool> {
        let mut reached = vec![false; self.places.len()];
        let mut next = start.to_vec();
        while let Some(place) = next.pop() {
            if (!only_files || self.places[place].0 == Kind::File) && !reached[place] {
                reached[place] = true;
                next.extend(&self.brings[place]);
            }
        }
        reached
    }
}

struct Maker<'a> {
    registry: &'a Registry,
    records: &'a Records,
    table: Option<&'a ModuleTable>,
    /// The bare names of the types outside of `std`: no other name means one.
    known: BTreeSet<&'a str>,
    graph: Graph,
    /// A place with the place of an open list of its file, and what its declarations name.
    told: Vec<(usize, usize, BTreeSet<usize>)>,
}

impl<'a> Maker<'a> {
    fn make(mut self) -> Graph {
        let registry = self.registry;
        let types = registry.declared_types.iter();
        for source in types.filter(|source| !source.starts_with("std.")) {
            self.of_type(source);
        }
        let files = registry.module_imports.iter();
        let files = files.filter(|(file, _)| !file.starts_with("std."));
        for (file, imports) in files {
            self.of_file(file, imports);
        }
        let opening = self.opening();
        let is_open = |graph: &Graph, told: &BTreeSet<usize>| {
            told.iter()
                .any(|place| opening[*place] || graph.places[*place].0 == Kind::Open)
        };
        for (place, open, told) in std::mem::take(&mut self.told) {
            if is_open(&self.graph, &told) {
                self.graph.brings[place].insert(open);
            }
            self.graph.brings[place].extend(told);
        }
        let mut hidden = std::mem::take(&mut self.graph.hidden);
        for (file, told) in hidden.values_mut().flatten() {
            if is_open(&self.graph, told) {
                let name = self.graph.places[*file].1.clone();
                told.insert(self.graph.number(Kind::Open, &name));
            }
        }
        Graph {
            hidden,
            ..self.graph
        }
    }

    /// The types that `source` holds: its fields, its parts and the type behind an alias.
    fn of_type(&mut self, source: &str) {
        let Some((scope, _)) = source.rsplit_once('.') else {
            return;
        };
        let registry = self.registry;
        let fields = self.records.get(source).map(|(_, types)| types.as_slice());
        let target = registry.alias_written.get(source).map(from_ref);
        let mut held: Vec<&TypeAnn> = [fields, target].into_iter().flatten().flatten().collect();
        if let Some(key) = registry.type_keys.get(source) {
            let start = format!("{key}::");
            let parts = registry.payload_types.range(start.clone()..);
            let parts = parts.take_while(|(key, _)| key.starts_with(&start));
            held.extend(parts.flat_map(|(_, types)| types));
        }
        let told = self.told(held, scope);
        let number = self.graph.number(Kind::Type, source);
        self.graph.brings[number].extend(told);
    }

    /// The types, the imports and the declarations of a file.
    fn of_file(&mut self, file: &str, imports: &[String]) {
        let registry = self.registry;
        let (number, open) = (
            self.graph.number(Kind::File, file),
            self.graph.number(Kind::Open, file),
        );
        let start = format!("{file}.");
        let types = registry.declared_types.range(start.clone()..);
        for source in types.take_while(|source| source.starts_with(&start)) {
            if !source[start.len()..].contains('.') {
                let of = self.graph.number(Kind::Type, source);
                self.graph.brings[open].insert(of);
                if registry.hides(source) {
                    self.hide(&source[start.len()..], number, BTreeSet::from([of]));
                } else {
                    self.graph.brings[number].insert(of);
                }
            }
        }
        let passed_on = registry.passed_on.get(file).map_or(&[][..], Vec::as_slice);
        for (from, paths) in [(number, passed_on), (open, imports)] {
            for of in paths.iter().filter_map(|path| registry.file_of(path)) {
                let of = self.graph.number(Kind::File, &of);
                self.graph.brings[from].insert(of);
            }
        }
        let mut told = BTreeSet::new();
        let Some(exports) = self.table.and_then(|table| table.get(file)) else {
            return;
        };
        let has = |names: &[String], name: &str| names.iter().any(|other| other == name);
        let is_shown = |name: &str| {
            !has(&exports.unshown, name)
                && (has(&exports.exported, name) || has(&exports.withheld, name))
        };
        for function in exports.exported_fns.iter().chain(&exports.kept_methods) {
            let of = exports.fn_params.get(&function.name);
            let of = of.and_then(|(_, of)| Some(format!("{file}.{}", of.as_ref()?)));
            let of = of.filter(|of| registry.declared_types.contains(of));
            let named = self.told(signature(function), file);
            if let Some(of) = of {
                // The method of a type of this file is one of the type.
                let of = self.graph.number(Kind::Type, &of);
                self.graph.brings[of].extend(&named);
                self.told.push((of, open, named));
            } else if is_shown(&function.name) {
                told.extend(named);
            } else {
                self.hide(&function.name, number, named);
            }
        }
        for function in &exports.exported_externs {
            let types = function.param_types.iter().chain(&function.ret_type);
            told.extend(self.told(types, file));
        }
        let consts = registry.const_types.range(start.clone()..);
        let consts = consts.map_while(|(key, ty)| Some((key.strip_prefix(&start)?, ty)));
        for (name, ty) in consts.filter(|(name, _)| !name.contains('.')) {
            let named = self.told([ty], file);
            match is_shown(name) {
                true => told.extend(named),
                false => self.hide(name, number, named),
            }
        }
        self.told.push((number, open, told));
    }

    fn hide(&mut self, name: &str, file: usize, brings: BTreeSet<usize>) {
        let hidden = self.graph.hidden.entry(name.to_string());
        hidden.or_default().push((file, brings));
    }

    /// What the types `all`, which the file `scope` writes, name.
    fn told<'t>(
        &mut self,
        all: impl IntoIterator<Item = &'t TypeAnn>,
        scope: &str,
    ) -> BTreeSet<usize> {
        let mut told = Vec::new();
        for ty in all {
            names(ty, &mut |name| told.push(name));
        }
        let place = |name: &str| {
            let is_known = self.known.contains(last_part(name));
            let meant = is_known.then(|| self.registry.meaning_of(name, scope));
            let is_open = OPEN.contains(&last_part(name));
            match meant.flatten().filter(|source| !source.starts_with("std.")) {
                Some(source) => Some(self.graph.number(Kind::Type, &source)),
                None => is_open.then(|| self.graph.number(Kind::Open, scope)),
            }
        };
        told.into_iter().filter_map(place).collect()
    }

    /// Does an open list or map stand behind a place, also through the types that it holds?
    fn opening(&self) -> Vec<bool> {
        let mut holders = vec![Vec::new(); self.graph.places.len()];
        let mut next = Vec::new();
        for (holder, brings) in self.graph.brings.iter().enumerate() {
            if self.graph.places[holder].0 == Kind::Type {
                for held in brings {
                    holders[*held].push(holder);
                    let is_open = self.graph.places[*held].0 == Kind::Open;
                    next.extend(is_open.then_some(holder));
                }
            }
        }
        let mut opening = vec![false; holders.len()];
        while let Some(place) = next.pop() {
            if !std::mem::replace(&mut opening[place], true) {
                next.extend(&holders[place]);
            }
        }
        opening
    }
}

fn signature(function: &ExportedFn) -> impl Iterator<Item = &TypeAnn> {
    function.param_types.iter().chain(&function.ret_type)
}

impl Registry {
    /// The file of an import path outside of std: `use b.f;` names the file `b`.
    fn file_of(&self, path: &str) -> Option<String> {
        let of_item = path.rsplit_once('.').map(|(file, _)| file);
        let known = |path: &str| {
            let short = path.strip_prefix("crate.").unwrap_or(path).to_string();
            let mut both = [canonical_module(path), short].into_iter();
            both.find(|path| self.module_imports.contains_key(path))
        };
        let file = [Some(path), of_item].into_iter().flatten().find_map(known);
        file.filter(|file| !file.starts_with("std."))
    }

    fn graph(&self, records: &Records) -> Graph {
        let sources = self.declared_types.iter();
        let sources = sources.filter(|source| !source.starts_with("std."));
        crate::project::active_module_table::with(|table| {
            let maker = Maker {
                registry: self,
                records,
                table,
                known: sources.map(|source| last_part(source)).collect(),
                graph: Graph::default(),
                told: Vec::new(),
            };
            maker.make()
        })
    }

    /// The types that can come to a module with `imports` that names the paths `written`, of those
    /// whose bare name an import has.
    pub(crate) fn coming(
        &self,
        imports: &[String],
        records: &Records,
        written: &BTreeSet<String>,
    ) -> BTreeSet<String> {
        let exported = &self.exported_types;
        let graph = exported.graph.get_or_init(|| self.graph(records));
        let file = |path: &str| {
            let place = (Kind::File, self.file_of(path)?);
            graph.numbers.get(&place).copied()
        };
        let mut start: Vec<usize> = imports.iter().filter_map(|path| file(path)).collect();
        // What a file keeps to itself comes where the module names it all the same.
        let named = written.iter().filter_map(|path| {
            let (of, name) = path
                .rsplit_once('.')
                .map_or((None, path.as_str()), |(of, name)| (Some(of), name));
            Some((of, graph.hidden.get(name)?))
        });
        let mut named = named.peekable();
        if named.peek().is_some() {
            let files = graph.reached(&start, true);
            for (of, hidden) in named {
                let of = of.map(file);
                let is_it = |place: usize| files[place] && of.is_none_or(|of| of == Some(place));
                let hidden = hidden.iter().filter(|(place, _)| is_it(*place));
                start.extend(hidden.flat_map(|(_, brings)| brings));
            }
        }
        let named: BTreeSet<&str> = imports.iter().map(|import| last_part(import)).collect();
        let places = graph.places.iter().zip(graph.reached(&start, false));
        let types = places.filter(|((kind, _), is_reached)| *is_reached && *kind == Kind::Type);
        let types = types.filter(|((_, source), _)| named.contains(last_part(source)));
        types.map(|((_, source), _)| source.clone()).collect()
    }
}
