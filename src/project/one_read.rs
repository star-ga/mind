// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Each source of a project is parsed one time in a run of `mindc check`.
//!
//! A check of a file alone reads the import closure of its project, and a check of a folder does it
//! for each file that has an error. The files are read again each time, and a tree is taken only
//! for the same bytes, so a file that changes in the run counts as it is at that moment.
//!
//! What a parse gives depends on its text and on the names of the installed project scope: a tree
//! is kept and given only where nothing is installed.

#[cfg(feature = "cross-module-imports")]
use std::borrow::{Borrow, Cow};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::io;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "cross-module-imports")]
use std::sync::OnceLock;

use crate::ast::Module;
#[cfg(feature = "cross-module-imports")]
use crate::ast::Node;
#[cfg(feature = "cross-module-imports")]
use crate::project::active_module_table;
#[cfg(feature = "cross-module-imports")]
use crate::project::module_table::{ModuleExports, collect_module_exports};

/// An import line: its path, and whether it has `pub`.
#[cfg(feature = "cross-module-imports")]
pub(crate) type ImportLine = (Vec<String>, bool);

/// A parsed module, own or shared.
#[cfg(feature = "cross-module-imports")]
pub(crate) trait Tree: Borrow<Module> + Clone + From<Module> + Into<Shared> {
    /// Each import of the module, wherever it stands, in the order of a walk.
    fn import_lines(&self) -> Cow<'_, [ImportLine]> {
        Cow::Owned(import_lines(self.borrow()))
    }

    /// What the module exports under the path `path`.
    fn exports(&self, path: &str) -> Arc<ModuleExports> {
        Arc::new(collect_module_exports(path, self.borrow()))
    }
}

#[cfg(feature = "cross-module-imports")]
impl Tree for Module {}

/// A tree that no reader changes, with what the tables of each scope ask it.
#[derive(Debug, Clone)]
pub(crate) struct Shared(Arc<Facts>);

#[derive(Debug)]
struct Facts {
    module: Module,
    #[cfg(feature = "cross-module-imports")]
    import_lines: OnceLock<Vec<ImportLine>>,
    #[cfg(feature = "cross-module-imports")]
    exports: OnceLock<Arc<ModuleExports>>,
}

#[cfg(any(test, feature = "cross-module-imports"))]
impl Shared {
    /// Is this the same tree, and not only an equal one?
    pub(crate) fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl From<Module> for Shared {
    fn from(module: Module) -> Self {
        Self(Arc::new(Facts {
            module,
            #[cfg(feature = "cross-module-imports")]
            import_lines: OnceLock::new(),
            #[cfg(feature = "cross-module-imports")]
            exports: OnceLock::new(),
        }))
    }
}

impl Deref for Shared {
    type Target = Module;

    fn deref(&self) -> &Module {
        &self.0.module
    }
}

#[cfg(feature = "cross-module-imports")]
impl Borrow<Module> for Shared {
    fn borrow(&self) -> &Module {
        self
    }
}

#[cfg(feature = "cross-module-imports")]
impl Tree for Shared {
    fn import_lines(&self) -> Cow<'_, [ImportLine]> {
        Cow::Borrowed(self.0.import_lines.get_or_init(|| import_lines(self)))
    }

    /// Kept as the first one that asks with nothing installed gets it: a type of a field may be
    /// read in the installed scope. A tree has one path in a run, else each answer is its own.
    fn exports(&self, path: &str) -> Arc<ModuleExports> {
        let kept = &self.0.exports;
        let made = || Arc::new(collect_module_exports(path, self));
        if !nothing_installed() {
            return made();
        }
        let kept = kept.get_or_init(made);
        let same = kept.module_path == path;
        if same { kept.clone() } else { made() }
    }
}

#[cfg(feature = "cross-module-imports")]
fn import_lines(module: &Module) -> Vec<ImportLine> {
    let mut lines = Vec::new();
    for item in &module.items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| {
            if let Node::Import { path, public, .. } = node {
                lines.push((path.clone(), *public));
            }
        });
    }
    lines
}

/// What a parse says of a text.
pub(crate) struct Parsed {
    /// `None` when the text does not parse.
    pub(crate) module: Option<Shared>,
    /// The parser's own record of the imports of this parse. Empty when the text does not parse.
    pub(crate) imports: Vec<String>,
}

impl Parsed {
    fn of(text: &str) -> Self {
        let (module, imports) = match crate::parser::parse_with_imports(text) {
            Ok((module, imports)) => (Some(module.into()), imports),
            Err(_) => (None, Vec::new()),
        };
        Self { module, imports }
    }
}

/// A text and what its parse says.
#[derive(Clone)]
pub(crate) struct Source {
    pub(crate) text: Arc<str>,
    pub(crate) parsed: Arc<Parsed>,
}

type Kept = HashMap<PathBuf, Source>;

thread_local! {
    static KEPT: RefCell<Option<Kept>> = const { RefCell::new(None) };
}

/// While this lives, a source of this thread is parsed one time.
pub(crate) struct OneRun(Option<Kept>);

impl OneRun {
    pub(crate) fn open() -> Self {
        Self(KEPT.replace(Some(Kept::new())))
    }
}

impl Drop for OneRun {
    fn drop(&mut self) {
        KEPT.set(self.0.take());
    }
}

/// The file at `path` as it is now.
pub(crate) fn read(path: &Path) -> io::Result<Source> {
    Ok(source(path, &fs::read_to_string(path)?))
}

/// The `text` that was read at `path`.
pub(crate) fn source(path: &Path, text: &str) -> Source {
    let known = KEPT.with_borrow(|kept| {
        let found = kept.as_ref()?.get(path)?;
        (*found.text == *text).then(|| found.clone())
    });
    // The same path is asked under an installed scope too: that parse is its own.
    if let Some(known) = known.filter(|_| nothing_installed()) {
        return known;
    }
    #[cfg(test)]
    tests::MADE.set(tests::MADE.get() + 1);
    let made = Source {
        text: text.into(),
        parsed: Arc::new(Parsed::of(text)),
    };
    if nothing_installed() {
        KEPT.with_borrow_mut(|kept| {
            let kept = kept.as_mut();
            kept.map(|kept| kept.insert(path.to_path_buf(), made.clone()))
        });
    }
    made
}

/// No table, no enum and no module path of a project is installed that a parse could ask.
fn nothing_installed() -> bool {
    #[cfg(feature = "cross-module-imports")]
    if active_module_table::with(|table| table.is_some())
        || crate::qualified_enums::current_module_path().is_some()
    {
        return false;
    }
    crate::ir::with_global_enums(|enums| enums.names.is_empty())
}

#[cfg(test)]
#[path = "one_read_tests.rs"]
mod tests;
