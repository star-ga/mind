// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Calls from a lane-checked user image into the std seed (the seed tier).
//!
//! The native image is `[std seed blob][user region]` and the native compiler
//! compiles the whole blob, so a seed function needs admission, not a new
//! lowering. A user call binds to a PUBLIC function of a seed module the image
//! imports (`import std.<m>`: the MLIR build links only imported modules), or of one that such a
//! module gives on; a user function with the name of a directly imported one makes it
//! `lane.call.ambiguous`. Every seed function that body calls is then reached too, whatever its
//! visibility (the image is one flat namespace). Only reached functions are typed and walked, under
//! the rules for user functions: source first, then their own lowering. An image that calls no
//! seed function never parses the seed. A refusal in a reached function names its module.
//!
//! Seed `extern "C"` declarations (one rule; `examples/mindc_mind/nbx_bind.mind`
//! is its compiler twin). A reached seed body binds a seed declaration when it
//! calls that name and the selected compiler carries the `nbsext01` mark. Each
//! seed declaration of a called name is typed by `admit_extern`; whether its
//! symbol has a row is the compiler's decision. A declaration no reached body
//! calls is not read. A user body never binds one.

use super::admit::{Admitted, source_facts, walk_function};
use super::admit_extern::admit_extern_fn;
use super::admit_ir::check_ir;
use super::records::Records;
use super::signature::{extern_gate, signature};
use super::std_open;
use super::types::{
    Callees, Check, Functions, LaneProfileRejection, PRINT_HELPERS, intrinsic_arity,
};
use crate::ast::{self, Node};
use crate::ir::IRModule;
use std::cell::OnceCell;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

/// The std seed modules (manifest `seed` rows, in blob order) and their bytes,
/// parsed at most once and only when the image calls into them.
pub struct LaneSeed<'a> {
    modules: &'a [&'a str],
    sources: &'a [Vec<u8>],
    parsed: OnceCell<Option<SeedTexts<'a>>>,
    /// The selected compiler carries the `nbsext01` mark.
    binds_externs: bool,
    /// The selected compiler carries the `nbprint1` mark (`with_print`).
    print: bool,
    /// The selected compiler carries the `nbowns01` mark (`with_own_names`).
    own_names: bool,
    /// The selected compiler carries the `nbrecs01` mark (`with_records`).
    records: bool,
    /// The selected compiler carries the `nbsums01` mark (`with_sums`).
    sums: bool,
    /// The modules whose text is not the shipped one: their sizes are proved (`with_others`).
    others: &'a [usize],
    /// The std modules that the project supplies itself: an import of one names no module here.
    supplied: &'a [&'a str],
}

impl<'a> LaneSeed<'a> {
    pub fn new(modules: &'a [&'a str], sources: &'a [Vec<u8>]) -> Self {
        LaneSeed {
            modules,
            sources,
            parsed: OnceCell::new(),
            binds_externs: false,
            print: false,
            own_names: false,
            records: false,
            sums: false,
            others: &[],
            supplied: &[],
        }
    }

    /// `others`: the modules with another text than the shipped one. `supplied`: those that the
    /// project has a file for.
    pub fn with_others(mut self, others: &'a [usize], supplied: &'a [&'a str]) -> Self {
        self.others = others;
        self.supplied = supplied;
        self
    }

    /// The std modules that `source` imports from here.
    pub(crate) fn imported<'s>(&self, source: &'s ast::Module) -> BTreeSet<&'s str> {
        let mut imported = imported_std_modules(source);
        imported.retain(|m| !self.supplied.contains(m));
        imported
    }

    pub fn supplied(&self) -> &'a [&'a str] {
        self.supplied
    }

    /// `marked` is the selected compiler's `nbsext01` mark: it binds the seed
    /// `extern "C"` declarations that reached seed bodies call. Without it such
    /// a call stays `lane.call.unknown` in its seed body.
    pub fn binding_seed_externs(mut self, marked: bool) -> Self {
        self.binds_externs = marked;
        self
    }

    /// Admit the builtin `print` statement: only for a selected compiler that
    /// carries the `nbprint1` mark (src/build/native_bridge/seed.rs).
    pub fn with_print(mut self, print: bool) -> Self {
        self.print = print;
        self
    }

    /// Let a program define a function with the name of one that a reached seed body calls: only for
    /// a selected compiler that carries the `nbowns01` mark, in which the seed body calls its own.
    pub fn with_own_names(mut self, own_names: bool) -> Self {
        self.own_names = own_names;
        self
    }

    /// Admit records: only for a selected compiler that carries the `nbrecs01` mark.
    pub fn with_records(mut self, records: bool) -> Self {
        self.records = records;
        self
    }

    /// Admit `Option<T>` and `Result<T, E>`: only for a selected compiler that carries the `nbsums01` mark.
    pub fn with_sums(mut self, sums: bool) -> Self {
        self.sums = sums;
        self
    }

    pub fn own_names(&self) -> bool {
        self.own_names
    }

    pub fn modules(&self) -> &'a [&'a str] {
        self.modules
    }

    pub fn sources(&self) -> &'a [Vec<u8>] {
        self.sources
    }

    /// The text of a refusal's `seed_module` (`std/<m>.mind`).
    pub fn text(&self, seed_module: &str) -> Option<&'a str> {
        let name = seed_module.strip_prefix("std/")?.strip_suffix(".mind")?;
        let i = self.modules.iter().position(|m| *m == name)?;
        std::str::from_utf8(self.sources.get(i)?).ok()
    }

    fn parsed(&self) -> Check<&SeedTexts<'a>> {
        let parse = || SeedTexts::of(self.modules, self.sources);
        self.parsed.get_or_init(parse).as_ref().ok_or(UNPARSED)
    }
}

/// The reached seed functions and their signatures (the seed tier), and the
/// part of it a user body may call.
struct Reached<'s> {
    functions: BTreeMap<String, SeedFn<'s>>,
    tier: Functions,
    visible: Functions,
    /// The seed `extern "C"` declarations the reached bodies call.
    externs: Functions,
    /// The records of std that the program sees: those of the functions it calls.
    records: Records,
    /// What a seed body below an open function sees of the records of std (`Records::words`), and
    /// what each other one sees: `String` alone.
    words: Records,
    text: Records,
    /// The functions that a call reaches past no open function (`std_open`).
    closed: BTreeSet<String>,
}

fn reach<'s>(source: &ast::Module, seed: &'s LaneSeed) -> Check<Reached<'s>> {
    let mut reached = Reached {
        functions: BTreeMap::new(),
        tier: Functions::new(),
        visible: Functions::new(),
        externs: Functions::new(),
        records: Records::with_sums(seed.sums),
        words: Records::words(BTreeSet::new(), seed.sums),
        text: Records::words(BTreeSet::new(), seed.sums),
        closed: BTreeSet::new(),
    };
    let mut user = BTreeMap::new();
    for item in &source.items {
        if let Node::FnDef(def, _) = item {
            user.insert(def.name.as_str(), &**def);
        }
    }
    let imported = seed.imported(source);
    let mut wanted = BTreeSet::new();
    calls(&source.items, &mut wanted);
    wanted.retain(|n| intrinsic_arity(n).is_none());
    if wanted.is_empty() || imported.is_empty() {
        return Ok(reached);
    }
    let texts = seed.parsed()?;
    let known = texts.declarations();
    let index = index(known.iter().copied());
    let std_records = names::std_records(seed)?;
    reached.words = Records::words(std_records.clone(), seed.sums);
    // A user call binds only to a public function of an imported seed module, or of one that such a
    // module gives on; any other call stays unresolved and refuses `lane.call.unknown` at its own
    // call site. A name that is only given on stays the one of the program that defines it.
    let given = names::given_on(&imported, seed.modules, &known);
    let direct = |f: &SeedFn| f.public && imported.contains(seed.modules[f.module]);
    let bindable = |f: &SeedFn| direct(f) || f.public && given.contains(seed.modules[f.module]);
    let bound = |n: &String| {
        // With `nbowns01` the function of the program wins over each one of std, as on the MLIR route.
        let own = user.contains_key(n.as_str());
        let binds = |f: &SeedFn| !own && bindable(f) || !seed.own_names && direct(f);
        index.get(n.as_str()).is_some_and(|d| d.iter().any(binds))
    };
    let mut queue = Vec::new();
    let mut called = BTreeSet::new();
    for name in wanted.iter().filter(|name| bound(name)).cloned() {
        match user.get(name.as_str()) {
            // The user image and a bindable seed function both define the
            // name. The seed body is neither typed nor reached: its entry
            // carries the user signature only so the chain sees two tiers and
            // refuses `lane.call.ambiguous` at the call site, whatever the seed
            // signature. A user signature outside the lane refuses first.
            Some(def) => {
                if let Ok(sig) = signature(def, &reached.records) {
                    reached.visible.insert(name, sig);
                }
            }
            None => {
                // The list speaks of the shipped text.
                let module = index[name.as_str()][0].module;
                let shipped = !seed.others.contains(&module);
                let closed = !(shipped && std_open::is_open(seed.modules[module], &name));
                queue.push((name, closed));
            }
        }
    }
    while let Some((name, closed)) = queue.pop() {
        // A function that a closed call reaches too is walked again as one.
        let known = reached.functions.contains_key(&name);
        if known && (!closed || reached.closed.contains(&name)) {
            continue;
        }
        if closed {
            reached.closed.insert(name.clone());
        }
        let defs = &index[name.as_str()];
        let mut found = defs[0];
        let refuse = |r: LaneProfileRejection, f: SeedFn| {
            r.located(f.span.start())
                .in_seed(seed.modules[f.module], &name)
        };
        if let Some(&second) = defs.get(1) {
            let duplicate = LaneProfileRejection::new("lane.call.ambiguous");
            return Err(refuse(duplicate, second));
        }
        let sig = signature(found.def, reached.seen_by(&name)).map_err(|r| refuse(r, found))?;
        found.def = texts.body(found.module, found.span)?;
        // A seed body's call reaches the seed definition even when the user
        // image defines the same name; for a compiler without `nbowns01` the
        // body walk then refuses it as `lane.call.ambiguous`.
        let mut next = BTreeSet::new();
        calls(&found.def.body, &mut next);
        called.extend(next.iter().cloned());
        let next = next.into_iter().filter(|n| index.contains_key(n.as_str()));
        queue.extend(next.map(|name| (name, closed)));
        if bindable(&found) && wanted.contains(&name) {
            let seen = names::seen(found.def, &std_records, &mut reached.records);
            let seen = seen.map_err(|r| refuse(r, found))?;
            reached.visible.insert(name.clone(), seen);
        }
        reached.tier.insert(name.clone(), sig);
        reached.functions.insert(name, found);
    }
    if !seed.binds_externs {
        return Ok(reached);
    }
    // Every seed declaration of a called name is typed by its ABI classes; the
    // last one read sets the signature. The compiler refuses a declaration
    // that does not match its row (`nbx_bind.mind`).
    let externs = extern_index(known.iter().copied());
    for name in called {
        for d in externs.get(name.as_str()).into_iter().flatten() {
            let (_, sig) = admit_extern_fn(d.decl, d.callconv)
                .map_err(|r| r.located(d.at).in_seed(seed.modules[d.module], &name))?;
            reached.externs.insert(name.clone(), sig);
        }
    }
    Ok(reached)
}

impl Reached<'_> {
    /// The records that the body of the seed function `name` sees.
    fn seen_by(&self, name: &str) -> &Records {
        if self.closed.contains(name) {
            &self.text
        } else {
            &self.words
        }
    }

    /// The source leg for every reached seed body: its parameters over the constants of its module.
    ///
    /// Every reached seed body is walked at loop depth 0. The size proof is off for a shipped
    /// text, which was written with those dynamic sizes, and on for each other one.
    fn walk(&self, callees: Callees, seed: &LaneSeed) -> Check<()> {
        let refuse = |r: LaneProfileRejection, f: &SeedFn<'_>, name: &str| {
            r.located(f.span.start())
                .in_seed(seed.modules[f.module], name)
        };
        let mut globals = BTreeMap::new();
        for (name, f) in &self.functions {
            let callees = Callees {
                records: self.seen_by(name),
                ..callees
            };
            let own = match globals.entry(f.module) {
                Entry::Occupied(own) => own.into_mut(),
                Entry::Vacant(own) => own.insert(seed.constants(f.module, callees)?.0),
            };
            let prove = seed.others.contains(&f.module);
            walk_function(f.def, &self.tier[name], own, callees, prove)
                .map_err(|r| refuse(r, f, name))?;
        }
        Ok(())
    }

    /// The IR leg: each module's reached functions lowered together. Guarded: types can be unknown there.
    fn lowered(&self, callees: Callees, seed: &LaneSeed) -> Check<()> {
        // No reached seed function: nothing to lower, and the seed stays unparsed.
        if self.tier.is_empty() {
            return Ok(());
        }
        let texts = seed.parsed()?;
        let known = texts.declarations();
        for (index, module) in seed.modules.iter().enumerate() {
            let own: Functions = self
                .tier
                .iter()
                .filter(|(name, _)| self.functions[*name].module == index)
                .map(|(name, sig)| (name.clone(), sig.clone()))
                .collect();
            let Some(first) = own.keys().next() else {
                continue;
            };
            let in_seed = |r: LaneProfileRejection| {
                let name = r.function.clone().unwrap_or_else(|| first.clone());
                r.in_seed(module, &name)
            };
            let parsed = texts.whole(index)?;
            let records = names::seen_records(parsed, seed.modules, &known);
            let records = records.filter(|_| seed.records).cloned();
            let functions = own.keys().map(|name| {
                let f = self.functions[name];
                Node::FnDef(Box::new(f.def.clone()), f.span)
            });
            let constants = seed.constants(index, callees)?.1.into_iter().cloned();
            let items = records.chain(constants).chain(functions).collect();
            let lowering = ast::Module {
                items,
                spelling: parsed.spelling.clone(),
            };
            // The source walk judged each body: a call that a literal of a record writes is one of
            // an open function.
            let callees = Callees {
                records: &self.words,
                ..callees
            };
            let ir = crate::eval::lower_to_ir_guarded(&lowering, Default::default())
                .map_err(|_| in_seed(LaneProfileRejection::new("lane.seed.lowering")))?;
            check_ir(&ir, &own, callees).map_err(in_seed)?;
        }
        Ok(())
    }
}

/// The terminal edges of one admitted image, as name -> arity: its admitted
/// `extern "C"` tier, every reached seed function and every seed declaration
/// a reached seed body binds (`seed_externs`: the image is then dynamic). The
/// closure check binds all three; seed omission sees `externs` only.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct LaneEdges {
    pub externs: BTreeMap<String, usize>,
    pub seed: BTreeMap<String, usize>,
    pub seed_externs: BTreeMap<String, usize>,
    /// The runtime helpers of an admitted `print` or list that no tier defines; the closure
    /// binds them like intrinsics.
    pub print: BTreeMap<String, usize>,
}

/// The user facts and the reached seed tier for one image.
fn admitted<'s>(
    source: &ast::Module,
    seed: &'s LaneSeed,
    extern_fixed: bool,
    behind_refusal: bool,
) -> Check<(Reached<'s>, Admitted)> {
    extern_gate(source, extern_fixed)?;
    let reached = reach(source, seed)?;
    let mut records = reached.records.clone();
    if seed.records {
        records.declare(&source.items);
    }
    records.sums &= !super::sums::own_names(&source.items);
    records.behind_refusal = behind_refusal;
    let facts = source_facts(source, &reached.visible, seed.print, &records)?;
    Ok((reached, facts))
}

/// Source-first admission with the std seed tier; `extern_fixed` is the `nbextc01` mark.
pub fn profile_lane_admits_source_seeded(
    source: &ast::Module,
    seed: &LaneSeed,
    extern_fixed: bool,
) -> Check<()> {
    let (reached, facts) = admitted(source, seed, extern_fixed, false)?;
    let shadow = reached.shadow(&facts, seed.own_names);
    reached.walk(shadow.callees(&reached.tier), seed)
}

/// The first form of a program of the lane that the compiler refuses without a reason, when the lane
/// can tell it (`pointer_casts`). Only for the words of a refusal: nothing is refused here.
pub fn refused_form(
    source: &ast::Module,
    seed: &LaneSeed,
    extern_fixed: bool,
) -> Option<LaneProfileRejection> {
    admitted(source, seed, extern_fixed, true).err()
}

/// Source and IR admission with the std seed tier. Returns the image's terminal edges.
pub fn profile_lane_admits_seeded(
    source: &ast::Module,
    ir: &IRModule,
    seed: &LaneSeed,
    extern_fixed: bool,
) -> Check<LaneEdges> {
    let (reached, facts) = admitted(source, seed, extern_fixed, false)?;
    let shadow = reached.shadow(&facts, seed.own_names);
    let seed_callees = shadow.callees(&reached.tier);
    reached.walk(seed_callees, seed)?;
    let callees = facts.callees(&reached.visible);
    check_ir(ir, &facts.user, callees)?;
    reached.lowered(seed_callees, seed)?;
    let print = PRINT_HELPERS
        .iter()
        .filter(|(n, _)| callees.print && callees.lookup(n).is_empty())
        .map(|&(n, arity)| (n.to_string(), arity))
        .chain(super::lists::edges(ir, &callees))
        .collect();
    let arity = |table: &Functions| -> BTreeMap<String, usize> {
        table
            .iter()
            .map(|(n, sig)| (n.clone(), sig.arity()))
            .collect()
    };
    // A name of both texts is a node of the user image: only the seed bodies mean the seed one.
    let mut seed_edges = arity(&reached.tier);
    seed_edges.retain(|name, _| !facts.user.contains_key(name));
    Ok(LaneEdges {
        externs: arity(&facts.externs),
        seed: seed_edges,
        seed_externs: arity(&reached.externs),
        print,
    })
}

#[path = "seed_index.rs"]
mod index;
use index::{SeedFn, calls, extern_index, index};
#[path = "seed_texts.rs"]
mod texts;
use texts::{SeedTexts, UNPARSED};

#[path = "seed_names.rs"]
mod names;
pub(crate) use names::imported_std_modules;

#[cfg(test)]
#[path = "seed_tests.rs"]
mod tests;
