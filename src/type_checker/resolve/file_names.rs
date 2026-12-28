// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a file declares, for the rules that judge a name as a whole: a constant, a type, the
//! head of a `::` path, a dimension of a shape. The items of its `module` blocks count too.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use super::bare_variants::PREDECLARED;
use super::module_syms::collect_enum_variants;
use super::{FxMap, FxSet, collect_shape_vars};
use crate::ast::{Module, Node, TypeAnn};
use crate::parser::forms::Forms;

#[derive(Default)]
pub(super) struct FileNames {
    consts: FxSet,
    fns: FxSet,
    /// Read where a type is: a `let` can hide its name. Empty in a file without a type.
    lets: FxSet,
    types: bool,
    structs: FxSet,
    enums: FxMap<FxSet>,
    /// Alias -> the name of the type that it stands for.
    aliases: FxMap<String>,
    /// Traits and `module` blocks: a path can start with one.
    heads: FxSet,
    /// Each word of each import.
    imports: FxSet,
    /// The path of each imported module.
    #[cfg(feature = "cross-module-imports")]
    modules: Vec<String>,
    /// Is a module imported that is not one of std?
    pub(super) outside: bool,
    /// The names that a type annotation declares as a dimension.
    dims: BTreeSet<String>,
    /// The names of a file that declares nothing but lets: the dimensions are not collected.
    bare: bool,
}

thread_local! {
    static FILE: RefCell<Option<Rc<FileNames>>> = const { RefCell::new(None) };
    static BARE: Rc<FileNames> = Rc::new(FileNames {
        bare: true,
        ..FileNames::default()
    });
}

/// The names of one file while it is checked; the outer ones come back on drop.
pub(super) struct Scope(Option<Rc<FileNames>>);

impl Drop for Scope {
    fn drop(&mut self) {
        FILE.with(|file| file.replace(self.0.take()));
    }
}

pub(super) fn enter(module: &Module, forms: Forms) -> Scope {
    if !super::module_lets::collected() {
        let bare = !forms.declares && module.spelling.module_headers.is_empty();
        let names = bare.then(|| BARE.with(Rc::clone));
        return Scope(FILE.with(|file| file.replace(names)));
    }
    let mut names = FileNames::default();
    collect_enum_variants(module, &mut names.enums);
    names.types = forms.types || !names.enums.is_empty();
    #[cfg(feature = "cross-module-imports")]
    names
        .modules
        .extend(crate::qualified_enums::module_imports(module));
    for (_, header) in &module.spelling.module_headers {
        names.heads.extend(header.split('.').map(str::to_string));
    }
    for item in &module.items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| names.note(node));
    }
    Scope(FILE.with(|file| file.replace(Some(Rc::new(names)))))
}

/// The names of the file under check, `None` outside of a check of a whole file.
pub(super) fn current() -> Option<Rc<FileNames>> {
    let names = FILE.with(|file| file.borrow().clone());
    if names.is_none() {
        super::module_lets::ask();
    }
    names
}

impl FileNames {
    fn dim(&mut self, ty: &TypeAnn) {
        collect_shape_vars(ty, &mut self.dims);
    }

    fn note(&mut self, node: &Node) {
        match node {
            // Also one inside a function: the build refuses that form by its own name.
            Node::EnumDef { name, variants, .. } => {
                let set = self.enums.entry(name.clone()).or_default();
                set.extend(variants.iter().map(|v| v.name.clone()));
            }
            Node::Const {
                name, ty: Some(ty), ..
            }
            | Node::ExternConst { name, ty, .. } => {
                self.consts.insert(name.clone());
                self.dim(ty);
            }
            Node::Const { name, .. } => {
                self.consts.insert(name.clone());
            }
            Node::FnDef(fd, _) => {
                self.fns.insert(fd.name.clone());
                for param in &fd.params {
                    self.dim(&param.ty);
                }
                if let Some(ty) = &fd.ret_type {
                    self.dim(ty);
                }
            }
            Node::ExternBlock { fns, .. } => {
                self.fns.extend(fns.iter().map(|f| f.name.clone()));
            }
            Node::Let { name, ann, .. } => {
                if self.types {
                    self.lets.insert(name.clone());
                }
                if let Some(ty) = ann {
                    self.dim(ty);
                }
            }
            Node::StructDef { name, fields, .. } => {
                self.structs.insert(name.clone());
                for field in fields {
                    self.dim(&field.ty);
                }
            }
            Node::TypeAlias {
                name,
                target: TypeAnn::Named(of) | TypeAnn::Generic { name: of, .. },
                ..
            } => {
                self.aliases.insert(name.clone(), of.clone());
            }
            Node::TraitDef { name, .. } => {
                self.heads.insert(name.clone());
            }
            Node::Import { path, alias, .. } => {
                self.outside |= path.first().is_some_and(|first| first != "std");
                self.imports.extend(path.iter().chain(alias).cloned());
            }
            _ => {}
        }
    }

    pub(super) fn constant(&self, name: &str) -> bool {
        self.consts.contains(name)
    }

    #[cfg(feature = "std-surface")]
    pub(super) fn has_enum(&self) -> bool {
        !self.enums.is_empty()
    }

    #[cfg(feature = "std-surface")]
    #[cfg(feature = "cross-module-imports")]
    pub(super) fn has_variant(&self, name: &str) -> bool {
        self.enums.values().any(|variants| variants.contains(name))
    }

    pub(super) fn imports(&self, name: &str) -> bool {
        self.imports.contains(name)
    }

    pub(super) fn dimension(&self, name: &str) -> bool {
        if self.bare {
            super::module_lets::ask();
        }
        self.dims.contains(name)
    }

    pub(super) fn structure(&self, name: &str) -> bool {
        self.structs.contains(name)
    }

    /// Is `name` a trait or a word of the header of a `module` block?
    pub(super) fn block(&self, name: &str) -> bool {
        self.heads.contains(name)
    }

    /// A struct, an enum, an alias of one of them: what is written of it as a value.
    pub(super) fn only_a_type(&self, name: &str) -> Option<&'static str> {
        let hidden =
            self.consts.contains(name) || self.fns.contains(name) || self.lets.contains(name);
        if hidden {
            return None;
        }
        let target = self.target(name);
        if self.structs.contains(target) {
            Some("a struct")
        } else if self.enums.contains_key(target) {
            Some("an enum")
        } else {
            None
        }
    }

    /// The name behind a chain of aliases; `name` itself when it is no alias.
    fn target<'a>(&'a self, mut name: &'a str) -> &'a str {
        for _ in 0..self.aliases.len() {
            match self.aliases.get(name) {
                Some(next) => name = next,
                None => break,
            }
        }
        name
    }

    /// The enum that `head` names here, and whether it has the variant.
    pub(super) fn variant<'a>(&'a self, head: &'a str, name: &str) -> Option<(&'a str, bool)> {
        let target = self.target(head);
        if let Some(variants) = self.enums.get(target) {
            return Some((target, variants.contains(name)));
        }
        if self.structs.contains(target) {
            return None;
        }
        let of = PREDECLARED.iter().find(|(of, _)| *of == target)?;
        Some((
            target,
            of.1.contains(&name) || self.imports_variant(of.0, name),
        ))
    }

    /// Has an imported enum with the built-in name `of` the variant `name`?
    fn imports_variant(&self, of: &str, name: &str) -> bool {
        #[cfg(feature = "cross-module-imports")]
        return crate::ir::with_global_enums(|global| {
            let enums = &global.qualified;
            let key = enums.imported_enum_key(of, &self.modules);
            let variant = key.ok().flatten().map(|key| format!("{key}::{name}"));
            variant.is_some_and(|variant| enums.variant_tags.contains_key(&variant))
        });
        #[cfg(not(feature = "cross-module-imports"))]
        {
            let _ = (of, name);
            false
        }
    }

    /// Does the file declare or import something with the name `head`?
    pub(super) fn declares(&self, head: &str) -> bool {
        self.structs.contains(head)
            || self.enums.contains_key(head)
            || self.aliases.contains_key(head)
            || self.heads.contains(head)
            || self.fns.contains(head)
            || self.consts.contains(head)
            || self.imports.contains(head)
    }
}
