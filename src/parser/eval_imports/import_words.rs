// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which imported module a written word means, as `codec` in `codec.f()`.
//!
//! The type check of a build, its link names and `mindc test` all ask here, and the order of the
//! import lines never decides:
//!
//! 1. An import that `as` renames holds its new name. Another one holds its whole path and its
//!    last segment.
//! 2. Of the imports that hold the word, the one whose whole path is the word means it, when its
//!    module declares the member.
//! 3. Else the one that `as` gave the word, when its module declares the member.
//! 4. Else the only one that declares it.
//! 5. Where two declare it, the word names two modules.
//!
//! A module declares what it gives out: its own `pub` and exported names and those that it passes
//! on. An import that `as` renames is still read by its last segment, but only where no other
//! import holds that word. Where the holders of a word do not declare the member, the only renamed
//! import of that segment that does is read. A function of the file has no members and takes no
//! word. A type, a constant, a module-level `let` or a `module` block of the word takes it from a
//! renamed import, and a reference that only such an import would answer is refused.
//!
//! A module that has the member and keeps it, a function without `pub` or a constant that an
//! `export` list leaves out, counts only where no module of the word gives the name out.

use std::collections::BTreeSet;

use crate::ast::{Module, Node};

/// An import as it is written: its path, and the name that `as` gives it.
pub(crate) type Import = (String, Option<String>);

/// The pairs of a resolved path and the path as the file writes it.
type AsWrittenPaths = BTreeSet<(String, String)>;

#[cfg(feature = "cross-module-imports")]
thread_local! {
    static AS_WRITTEN: std::cell::RefCell<AsWrittenPaths> =
        const { std::cell::RefCell::new(BTreeSet::new()) };
}

/// `mindc test` type-checks a file with each import path resolved from the source root. While this
/// lives, [`Words::of`] knows how those paths are written.
#[cfg(feature = "cross-module-imports")]
pub(crate) struct AsWritten;

#[cfg(feature = "cross-module-imports")]
impl AsWritten {
    pub(crate) fn install(paths: AsWrittenPaths) -> Self {
        AS_WRITTEN.with(|cell| *cell.borrow_mut() = paths);
        Self
    }
}

#[cfg(feature = "cross-module-imports")]
impl Drop for AsWritten {
    fn drop(&mut self) {
        AS_WRITTEN.with(|cell| cell.borrow_mut().clear());
    }
}

/// The import lines of a file, those of its `module` blocks too, and the names of the file that
/// take a word from a renamed import: all who ask read this one list.
#[derive(Debug, Default)]
pub(crate) struct Words {
    imports: Vec<Import>,
    taken: BTreeSet<String>,
    written: AsWrittenPaths,
}

impl Words {
    pub(crate) fn of(module: &Module) -> Self {
        let mut words = Self::default();
        #[cfg(feature = "cross-module-imports")]
        AS_WRITTEN.with(|cell| words.written.clone_from(&cell.borrow()));
        for item in &module.items {
            crate::type_checker::nerve_walk::walk(item, &mut |node| {
                if let Node::Import { path, alias, .. } = node {
                    words.imports.push((path.join("."), alias.clone()));
                }
            });
        }
        words.take(&module.items);
        let blocks = module.spelling.module_headers.iter();
        words
            .taken
            .extend(blocks.map(|(_, path)| path.replace("::", ".")));
        words
    }

    /// The types and values that `items` declare; a `module` block is transparent.
    fn take(&mut self, items: &[Node]) {
        for item in items {
            match item {
                Node::Let { name, .. }
                | Node::Const { name, .. }
                | Node::ExternConst { name, .. }
                | Node::TypeAlias { name, .. }
                | Node::StructDef { name, .. }
                | Node::EnumDef { name, .. } => {
                    self.taken.insert(name.clone());
                }
                Node::Block { stmts, .. } => self.take(stmts),
                _ => {}
            }
        }
    }

    /// True when an import holds `word` by its new name, its whole path or its last segment.
    pub(crate) fn holds(&self, word: &str) -> bool {
        self.imports.iter().any(|(path, alias)| {
            alias.as_deref() == Some(word) || path.rsplit('.').next() == Some(word)
        })
    }

    /// The module that `word` means in this file; `declares` says whether the module of a path
    /// gives out the member.
    pub(crate) fn meant<'p>(&'p self, word: &str, declares: impl Fn(&str) -> bool) -> Meant<'p> {
        let taken = self.taken.contains(word);
        meant(word, &self.imports, &self.written, taken, declares)
    }

    /// [`Words::meant`] where a module can have the member and keep it: `asks` says whether the
    /// module of a path gives it out, and whether it has it without giving it out.
    #[cfg(feature = "cross-module-imports")]
    pub(crate) fn meant_given<'p>(
        &'p self,
        word: &str,
        asks: impl Fn(&str) -> (bool, bool),
    ) -> Meant<'p> {
        let (given, kept) = (std::cell::Cell::new(false), std::cell::Cell::new(false));
        let found = self.meant(word, |path| {
            let (gives, keeps) = asks(path);
            given.set(given.get() || gives);
            kept.set(kept.get() || keeps);
            gives
        });
        if given.get() || !kept.get() {
            return found;
        }
        self.meant(word, |path| {
            let (gives, keeps) = asks(path);
            gives || keeps
        })
    }
}

/// What a written word means for one member.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Meant<'p> {
    One(&'p str),
    /// Two modules of the word declare the member.
    Two,
    /// Only a renamed import declares the member, and a name of the file takes the word.
    Taken,
    /// No import holds the word, or none of several is singled out.
    Unknown,
}

fn below_root(path: &str) -> &str {
    path.strip_prefix("crate.").unwrap_or(path)
}

/// [`Words::meant`]; `taken` says that a name of the file takes `word`.
fn meant<'p>(
    word: &str,
    imports: &'p [Import],
    written: &AsWrittenPaths,
    taken: bool,
    declares: impl Fn(&str) -> bool,
) -> Meant<'p> {
    // `mindc test` writes each path from the root: `crate.lib`, `crate.src.lib`.
    // The word can be written from the root too: `crate.lib.K`.
    let below = below_root(word);
    let whole = |path: &str| {
        let wrote = |w: &str| written.contains(&(path.to_string(), w.to_string()));
        below_root(path) == below || wrote(word) || wrote(below)
    };
    let named = |path: &str| whole(path) || path.rsplit('.').next() == Some(word);
    let (mut held, mut away, mut own) = (BTreeSet::new(), BTreeSet::new(), None);
    let mut given = BTreeSet::new();
    for (path, alias) in imports {
        let path = path.as_str();
        match alias {
            Some(alias) if alias != word => {
                if named(path) {
                    away.insert(path);
                }
                continue;
            }
            Some(_) => {
                given.insert(path);
            }
            None if !named(path) => continue,
            None => {}
        }
        held.insert(path);
        if whole(path) {
            own = Some(path);
        }
    }
    away.retain(|path| !held.contains(path));
    // Nothing to choose between: no question to `declares`, which reads the modules behind a path.
    if let (1, true, Some(one)) = (held.len(), away.is_empty(), held.first()) {
        return Meant::One(one);
    }
    let declaring: Vec<&str> = held.iter().copied().filter(|p| declares(p)).collect();
    if let Some(own) = own.filter(|own| declaring.contains(own)) {
        return Meant::One(own);
    }
    // The name that `as` gave stands before the last segment of another import.
    let new: Vec<&str> = declaring
        .iter()
        .copied()
        .filter(|p| given.contains(p))
        .collect();
    if let [one] = new[..] {
        return Meant::One(one);
    }
    match declaring[..] {
        [one] => return Meant::One(one),
        [_, _, ..] => return Meant::Two,
        [] => {}
    }
    let renamed: Vec<&str> = away.iter().copied().filter(|p| declares(p)).collect();
    match renamed[..] {
        [_] if taken => return Meant::Taken,
        [one] => return Meant::One(one),
        [_, _, ..] => return Meant::Two,
        [] => {}
    }
    let only = |set: &BTreeSet<&'p str>| set.first().copied().filter(|_| set.len() == 1);
    let fallback = match held.is_empty() {
        true => only(&away),
        false => own.or_else(|| only(&held)),
    };
    fallback.map_or(Meant::Unknown, Meant::One)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(word: &str, lines: &[(&str, &str)], declaring: &[&str]) -> Option<String> {
        let imports = lines.iter().map(|(path, alias)| {
            let alias = (!alias.is_empty()).then(|| alias.to_string());
            (path.to_string(), alias)
        });
        let mut imports: Vec<Import> = imports.collect();
        let declares = |path: &str| declaring.contains(&path);
        let read =
            |imports: &[Import]| match meant(word, imports, &BTreeSet::new(), false, declares) {
                Meant::One(path) => Some(path.to_string()),
                Meant::Two => Some("two".to_string()),
                Meant::Taken | Meant::Unknown => None,
            };
        let first = read(&imports);
        imports.reverse();
        assert_eq!(read(&imports), first, "the order of the lines decides");
        first
    }

    #[test]
    fn a_renamed_import_holds_its_new_name_alone() {
        let lines = [("left", "codec"), ("codec", "new_codec")];
        let both = ["left", "codec"];
        assert_eq!(of("codec", &lines, &both).as_deref(), Some("left"));
        assert_eq!(of("new_codec", &lines, &both).as_deref(), Some("codec"));
    }

    #[test]
    fn the_whole_path_wins_where_it_declares_the_member() {
        let lines = [("codec", ""), ("a.codec", "")];
        let both = ["codec", "a.codec"];
        assert_eq!(of("codec", &lines, &both).as_deref(), Some("codec"));
        assert_eq!(
            of("codec", &lines, &["a.codec"]).as_deref(),
            Some("a.codec")
        );
        let claim = [("limits", "codec"), ("codec", "")];
        let both = ["limits", "codec"];
        assert_eq!(of("codec", &claim, &both).as_deref(), Some("codec"));
        let std = [("std.map", ""), ("map", "")];
        assert_eq!(of("map", &std, &["std.map", "map"]).as_deref(), Some("map"));
        let root = [("crate.codec", ""), ("crate.a.codec", "")];
        let both = ["crate.codec", "crate.a.codec"];
        assert_eq!(of("codec", &root, &both).as_deref(), Some("crate.codec"));
    }

    #[test]
    fn two_that_declare_it_without_a_whole_path_are_two_modules() {
        let lines = [("x.codec", ""), ("y.codec", "")];
        let both = ["x.codec", "y.codec"];
        assert_eq!(of("codec", &lines, &both).as_deref(), Some("two"));
        assert_eq!(
            of("codec", &lines, &["y.codec"]).as_deref(),
            Some("y.codec")
        );
        assert_eq!(of("codec", &lines, &[]), None);
        let renamed = [("x.codec", "codec"), ("y.codec", "codec")];
        assert_eq!(of("codec", &renamed, &both).as_deref(), Some("two"));
    }

    #[test]
    fn the_name_that_as_gave_stands_before_a_last_segment() {
        let lines = [("left", "codec"), ("a.codec", "")];
        let both = ["left", "a.codec"];
        assert_eq!(of("codec", &lines, &both).as_deref(), Some("left"));
        assert_eq!(
            of("codec", &lines, &["a.codec"]).as_deref(),
            Some("a.codec")
        );
        let std = [("std.detmath", ""), ("tools", "detmath")];
        let both = ["std.detmath", "tools"];
        assert_eq!(of("detmath", &std, &both).as_deref(), Some("tools"));
    }

    /// What `codec.f` means in the file `source`, where every module declares `f`.
    fn in_file(source: &str) -> Option<String> {
        let module = crate::parser::parse(source).expect("parse");
        match Words::of(&module).meant("codec", |_| true) {
            Meant::One(path) => Some(path.to_string()),
            Meant::Two => Some("two".to_string()),
            Meant::Taken => Some("taken".to_string()),
            Meant::Unknown => None,
        }
    }

    #[test]
    fn a_function_does_not_take_a_word_and_a_type_a_value_and_a_module_block_do() {
        let renamed = "import a.codec as c;\n";
        for kept in [
            "fn codec() -> i64 { return 1; }",
            "fn f() -> i64 { let codec: i64 = 1; return codec; }",
        ] {
            assert_eq!(
                in_file(&format!("{renamed}{kept}")).as_deref(),
                Some("a.codec")
            );
        }
        for takes in [
            "struct codec { a: i64 }",
            "enum codec { A, B }",
            "const codec: i64 = 3;",
            "module codec { fn g() -> i64 { return 1; } }",
        ] {
            let file = format!("{renamed}{takes}");
            assert_eq!(in_file(&file).as_deref(), Some("taken"), "{takes}");
            // The new name and an import that keeps the word are not touched.
            let kept = format!("import a.codec;\n{takes}");
            assert_eq!(in_file(&kept).as_deref(), Some("a.codec"), "{takes}");
            let new = format!("import b.other as codec;\n{takes}");
            assert_eq!(in_file(&new).as_deref(), Some("b.other"), "{takes}");
        }
        let two = "import a.codec as c;\nimport b.codec as d;\n";
        assert_eq!(in_file(two).as_deref(), Some("two"));
    }

    #[test]
    fn one_holder_without_a_renamed_one_is_not_asked_for_the_member() {
        let imports = [("x.codec".to_string(), None)];
        let found = meant("codec", &imports, &BTreeSet::new(), false, |path| {
            panic!("asked for {path}")
        });
        assert_eq!(found, Meant::One("x.codec"));
    }

    #[test]
    fn a_path_written_from_the_root_is_held_by_itself() {
        let lines = [("crate.a.codec", "")];
        let found = of("crate.a.codec", &lines, &["crate.a.codec"]);
        assert_eq!(found.as_deref(), Some("crate.a.codec"));
    }

    #[test]
    fn a_resolved_path_is_whole_where_its_written_form_is_the_word() {
        let imports =
            ["std.codec", "crate.src.codec"].map(|path| (path.to_string(), None::<String>));
        let paths = [("crate.src.codec".to_string(), "codec".to_string())];
        let found = meant("codec", &imports, &paths.into(), false, |_| true);
        assert_eq!(found, Meant::One("crate.src.codec"));
        let found = meant("codec", &imports, &BTreeSet::new(), false, |_| true);
        assert_eq!(found, Meant::Two);
    }

    #[test]
    fn a_path_from_the_root_means_the_same_module_in_the_import_and_in_the_word() {
        for path in ["src.provider", "crate.src.provider"] {
            for word in ["src.provider", "crate.src.provider"] {
                let found = of(word, &[(path, "")], &[path]);
                assert_eq!(found.as_deref(), Some(path), "{word}");
            }
        }
        assert_eq!(of("crate.other", &[("crate.src.provider", "")], &[]), None);
    }

    #[test]
    fn a_name_that_as_took_away_is_read_where_no_holder_has_the_member() {
        let lines = [("a.codec", "c")];
        assert_eq!(
            of("codec", &lines, &["a.codec"]).as_deref(),
            Some("a.codec")
        );
        let lines = [("left", "codec"), ("codec", "new_codec")];
        assert_eq!(of("codec", &lines, &["codec"]).as_deref(), Some("codec"));
        assert_eq!(of("codec", &lines, &[]).as_deref(), Some("left"));
    }
}
