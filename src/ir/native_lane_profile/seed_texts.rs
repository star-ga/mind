// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The parsed texts of the std seed. A module that this compiler ships is known by its
//! declarations; its whole text is parsed when a call reaches one of its bodies.

use super::super::types::{Check, LaneProfileRejection};
use crate::ast::{FnDefData, Module, Node, Span};
use crate::project::stdlib::{declared_std_module, std_source};
use std::cell::OnceCell;

/// A seed text that does not parse.
pub(super) const UNPARSED: LaneProfileRejection = LaneProfileRejection::new("lane.seed.unparsed");

/// One seed module: its declarations when they are known without its bodies, and its whole parse.
struct SeedText<'a> {
    text: &'a str,
    declared: Option<&'static Module>,
    whole: OnceCell<Option<Module>>,
}

impl SeedText<'_> {
    fn whole(&self) -> Option<&Module> {
        let parse = || crate::parser::parse(self.text).ok();
        self.whole.get_or_init(parse).as_ref()
    }
}

/// Every seed module, in blob order.
pub(super) struct SeedTexts<'a>(Vec<SeedText<'a>>);

impl<'a> SeedTexts<'a> {
    /// `None` when a text does not parse: each one that is not the shipped one is parsed here.
    pub(super) fn of(modules: &[&str], sources: &'a [Vec<u8>]) -> Option<Self> {
        (modules.len() == sources.len()).then_some(())?;
        let alone = no_project_scope();
        let texts = modules.iter().zip(sources).map(|(module, bytes)| {
            let text = std::str::from_utf8(bytes).ok()?;
            let one = SeedText {
                text,
                declared: alone.then(|| shipped(module, text)).flatten(),
                whole: OnceCell::new(),
            };
            (one.declared.is_some() || one.whole().is_some()).then_some(one)
        });
        texts.collect::<Option<_>>().map(Self)
    }

    /// The items of each module; the body of a function can be left out ([`SeedTexts::whole`]).
    pub(super) fn declarations(&self) -> Vec<&Module> {
        let known = self.0.iter().map(|t| t.declared.or_else(|| t.whole()));
        known.flatten().collect()
    }

    /// The whole parse of module `index`.
    pub(super) fn whole(&self, index: usize) -> Check<&Module> {
        self.0[index].whole().ok_or(UNPARSED)
    }

    /// The function that module `index` has at `span`, with its body.
    pub(super) fn body(&self, index: usize, span: Span) -> Check<&FnDefData> {
        let mut items = self.whole(index)?.items.iter();
        let found = items.find_map(|item| match item {
            Node::FnDef(def, at) if *at == span => Some(&**def),
            _ => None,
        });
        found.ok_or(UNPARSED)
    }

    /// How many modules are parsed whole.
    #[cfg(test)]
    pub(super) fn whole_count(&self) -> usize {
        self.0.iter().filter(|t| t.whole.get().is_some()).count()
    }
}

/// The declarations of the shipped `module`, when `text` is its text.
fn shipped(module: &str, text: &str) -> Option<&'static Module> {
    let path = format!("std.{module}");
    (std_source(&path)? == text).then(|| declared_std_module(&path))?
}

/// The names of a project can decide how a text is read, so its scope reads each text itself.
fn no_project_scope() -> bool {
    #[cfg(feature = "cross-module-imports")]
    if crate::project::active_module_table::with(|table| table.is_some()) {
        return false;
    }
    crate::ir::with_global_enums(|enums| enums.names.is_empty())
}

#[cfg(test)]
mod tests {
    use super::super::LaneSeed;
    use crate::ir::native_lane_profile::profile_lane_admits_source_seeded;

    /// A shipped module is parsed whole when a call reaches one of its bodies, and the verdict is
    /// the one of the whole texts: a comment behind a text makes it another text than the shipped one.
    // Mutants: each text is parsed whole; the declarations give the body.
    #[test]
    fn only_a_module_that_a_call_reaches_is_parsed_whole() {
        let modules = ["cli", "io", "ring", "sha256", "vec"];
        let text = |m| std::fs::read(format!("{}/std/{m}.mind", env!("CARGO_MANIFEST_DIR")));
        let shipped: Vec<Vec<u8>> = modules.iter().map(|m| text(m).unwrap()).collect();
        let more = |text: &Vec<u8>| [&text[..], b"\n// more\n"].concat();
        let others: Vec<_> = shipped.iter().map(more).collect();
        let source = "import std.sha256;\nfn main() -> i64 { return sha256(0, 0, 0); }";
        let ast = crate::parser::parse(source).unwrap();
        for (sources, whole) in [(&shipped, 1), (&others, modules.len())] {
            let seed = LaneSeed::new(&modules, sources);
            let verdict = profile_lane_admits_source_seeded(&ast, &seed, false);
            assert_eq!(verdict, Ok(()), "{whole}");
            assert_eq!(seed.parsed().ok().unwrap().whole_count(), whole);
        }
    }
}
