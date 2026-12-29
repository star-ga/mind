// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One parse for each text of a native build.
//!
//! The steps in front of the admission each read the same text, and most of them change nothing in it.
//! What a parse gives depends on its text and on the names of the project scope: so a tree is kept only
//! while a [`Kept`] lives, and that ends before the files of a project are joined. Without a [`Kept`]
//! each call parses, as before.

use std::cell::RefCell;
use std::rc::Rc;

use crate::ast::Module;

/// The tree of a text, and the paths of its imports as `parse_with_imports` gives them.
pub(crate) type Tree = Rc<(Module, Vec<String>)>;

thread_local! {
    static TREES: RefCell<Option<Vec<(String, Tree)>>> = const { RefCell::new(None) };
}

/// While this lives, [`parse`] reads each text of this thread one time.
pub(crate) struct Kept;

impl Kept {
    pub(crate) fn open() -> Self {
        TREES.set(Some(Vec::new()));
        Self
    }

    /// From here on each call parses again.
    #[cfg(feature = "std-surface")]
    pub(crate) fn end() {
        TREES.set(None);
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        TREES.set(None);
    }
}

/// The tree of `text`; `None` for a text that does not parse.
pub(crate) fn parse(text: &str) -> Option<Tree> {
    let known = |trees: &Vec<(String, Tree)>| {
        let found = trees.iter().find(|(of, _)| of == text);
        found.map(|(_, tree)| tree.clone())
    };
    if let Some(tree) = TREES.with_borrow(|trees| trees.as_ref().and_then(known)) {
        return Some(tree);
    }
    #[cfg(all(test, feature = "std-surface"))]
    tests::MADE.set(tests::MADE.get() + 1);
    let tree = Rc::new(super::parse_with_imports(text).ok()?);
    TREES.with_borrow_mut(|trees| {
        if let Some(trees) = trees {
            trees.push((text.to_string(), tree.clone()));
        }
    });
    Some(tree)
}

/// [`parse`] for the last reader of `text`: the tree is its own.
#[cfg(feature = "std-surface")]
pub(crate) fn take(text: &str) -> Option<Module> {
    let tree = parse(text)?;
    TREES.with_borrow_mut(|trees| {
        if let Some(trees) = trees {
            trees.retain(|(of, _)| of != text);
        }
    });
    Some(Rc::unwrap_or_clone(tree).0)
}

#[cfg(all(test, feature = "std-surface"))]
pub(crate) mod tests {
    use super::{Kept, parse, take};

    thread_local! {
        /// How many texts this thread really parsed here.
        pub(crate) static MADE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    // Mutant: a tree outlives its scope.
    #[test]
    fn a_text_that_does_not_parse_has_no_tree_and_no_tree_outlives_its_scope() {
        let program = "import std.vec;\nfn f() -> i64 { return 1; }";
        let open = Kept::open();
        assert!(parse("fn f( {").is_none() && take("fn f( {").is_none());
        let before = MADE.get();
        let first = parse(program).expect("it parses");
        assert_eq!(first.1, ["std.vec"]);
        assert_eq!(take(program).as_ref(), Some(&first.0));
        assert_eq!(MADE.get() - before, 1);
        for ended in [true, false] {
            assert!(parse(program).is_some() && parse(program).is_some());
            assert_eq!(MADE.get() - before, if ended { 2 } else { 4 });
            Kept::end();
        }
        drop(open);
        drop(Kept::open());
        assert!(parse(program).is_some() && parse(program).is_some());
        assert_eq!(MADE.get() - before, 6);
    }
}
