// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Owner-aware canonical spelling of project types.
//!
//! Module `defs` names its struct `Bank`; a module that imports `defs` names
//! the same struct `defs.Bank`. A type read from an imported signature or
//! field is spelled in its owner's scope, so comparing spellings refused a
//! value of the right type. This pass rewrites every project alias to its
//! target and every project struct, enum or alias name to its source key
//! (`crate.defs.Bank`), so both spellings meet. A type that the reading
//! module declares keeps its bare spelling, because the checker's local
//! tables key it bare. A name the registry does not know keeps its spelling.

use std::collections::BTreeSet;

mod behind_imports;
mod owner_types;
pub(crate) use behind_imports::declared_behind;
pub(crate) use owner_types::{hidden_number_in, resolve_owner_types};

use super::{Registry, current_module_path};
use crate::ast::TypeAnn;
use crate::eval::int_types::{Numbers, numbers_of};
#[cfg(feature = "std-surface")]
use crate::eval::type_aliases::each_name;

/// `ty` as the current module (importing `imports`) writes it: project
/// aliases resolved, other project types named by source key.
pub(crate) fn canonical_type_here(ty: &TypeAnn, imports: &[String]) -> TypeAnn {
    let current = current_module_path();
    let current = current.as_deref();
    crate::ir::with_global_enums(|global| {
        let marked = marked(global, ty, current);
        let ty = marked.as_ref().unwrap_or(ty);
        (global.qualified).canonical_type_in(ty, current, imports, current)
    })
}

/// `ty`, written in `module`, where the project has several structs of one name: each name that the
/// module does not see is the name of no struct (`own_layouts`), and never one of the reader.
fn marked(global: &crate::ir::GlobalEnums, ty: &TypeAnn, module: Option<&str>) -> Option<TypeAnn> {
    #[cfg(feature = "std-surface")]
    {
        let layouts = &global.owned_layouts;
        let module = module.filter(|_| !layouts.is_empty())?;
        let of = |name: &str| crate::project::std_struct_schema::marked(layouts, module, name);
        Some(each_name(ty.clone(), &|name| of(name).map(TypeAnn::Named)))
    }
    #[cfg(not(feature = "std-surface"))]
    {
        let _ = (global, ty, module);
        None
    }
}

/// `ty` as module `owner` writes it (an imported signature or field type),
/// spelled for the current module.
pub(crate) fn canonical_type_from(ty: &TypeAnn, owner: &str) -> TypeAnn {
    type_of_owner(ty, owner, current_module_path().as_deref())
}

/// [`canonical_type_from`] for the module `reader`; `None` for a type that several modules read.
pub(crate) fn type_of_owner(ty: &TypeAnn, owner: &str, reader: Option<&str>) -> TypeAnn {
    crate::ir::with_global_enums(|global| {
        let registry = &global.qualified;
        let marked = marked(global, ty, Some(owner));
        let ty = marked.as_ref().unwrap_or(ty);
        registry.canonical_type_in(ty, Some(owner), registry.imports_of(owner), reader)
    })
}

/// The enum that `name` names in the current module (the spelling of a type, or the key of the
/// registry), spelled for that module, and whether a variant of it holds a value.
pub(crate) fn enum_here(name: &str) -> Option<(String, bool)> {
    let current = current_module_path();
    crate::ir::with_global_enums(|global| {
        let registry = &global.qualified;
        let source = registry.source_of(name, current.as_deref())?;
        let boxed = registry.boxed.contains(registry.type_keys.get(&source)?);
        let spelled = match source.rsplit_once('.') {
            Some((owner, bare)) if current.as_deref() == Some(owner) => bare.to_string(),
            _ => source,
        };
        Some((spelled, boxed))
    })
}

/// The module that declares the type that `name` names in the current module.
pub(crate) fn declaring_module(name: &str) -> Option<String> {
    let current = current_module_path();
    let source = crate::ir::with_global_enums(|global| {
        global.qualified.source_of(name, current.as_deref())
    })?;
    Some(source.rsplit_once('.')?.0.to_string())
}

/// The module that the qualifier `written` of a `lib.K` names in the current module.
pub(crate) fn import_named(written: &str) -> Option<String> {
    let current = current_module_path()?;
    crate::ir::with_global_enums(|global| {
        let registry = &global.qualified;
        registry.owner_for(written, registry.imports_of(&current), Some(&current))
    })
}

/// Every `(owner, declared type)` of a module-level constant named `name`.
/// Lowering inlines a cross-module constant by its bare name, so each module
/// that declares one is a candidate.
pub(crate) fn imported_const_declared_types(name: &str) -> Vec<(String, TypeAnn)> {
    crate::ir::with_global_enums(|global| {
        global
            .qualified
            .const_types
            .iter()
            .filter_map(|(key, ty)| {
                let (owner, declared) = key.rsplit_once('.')?;
                (declared == name).then(|| (owner.to_string(), ty.clone()))
            })
            .collect()
    })
}

/// Call `read` with `module.name` and the declared type of each constant of the project.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn each_const_type(read: &mut dyn FnMut(&str, &TypeAnn)) {
    crate::ir::with_global_enums(|global| {
        let types = global.qualified.const_types.iter();
        types.for_each(|(key, ty)| read(key, ty));
    });
}

/// Declared types of constants, each with its module.
pub(crate) type ConstTypes = Vec<(String, TypeAnn)>;

/// The entries of the constant `name`: the written types (`module.name`) and those that a module
/// gives it where none is written (`module.name:`), of `module` where that is known. That is one
/// look-up for each key, else one scan for both.
pub(crate) fn const_type_entries(module: Option<&str>, name: &str) -> (ConstTypes, ConstTypes) {
    crate::ir::with_global_enums(|global| {
        let types = &global.qualified.const_types;
        if let Some(module) = module {
            let entry = |key: String| {
                let found = types.get(&key).map(|ty| (module.to_string(), ty.clone()));
                found.into_iter().collect::<ConstTypes>()
            };
            let written = entry(format!("{module}.{name}"));
            return (written, entry(format!("{module}.{name}:")));
        }
        let (mut written, mut unwritten) = (ConstTypes::new(), ConstTypes::new());
        for (key, ty) in types {
            let Some((owner, declared)) = key.rsplit_once('.') else {
                continue;
            };
            if declared == name {
                written.push((owner.to_string(), ty.clone()));
            } else if declared.strip_suffix(':') == Some(name) {
                unwritten.push((owner.to_string(), ty.clone()));
            }
        }
        (written, unwritten)
    })
}

impl Registry {
    /// `ty` as written in module `scope` (which imports `imports`), spelled
    /// for the module `reader`. A cyclic alias keeps the original type.
    pub(super) fn canonical_type_in(
        &self,
        ty: &TypeAnn,
        scope: Option<&str>,
        imports: &[String],
        reader: Option<&str>,
    ) -> TypeAnn {
        self.canonical_rec(ty, scope, imports, reader, &mut BTreeSet::new())
            .unwrap_or_else(|| ty.clone())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.type_keys.is_empty()
    }

    /// The source key of the type that `name` names in module `scope`.
    fn source_of(&self, name: &str, scope: Option<&str>) -> Option<String> {
        if !name.contains("::") {
            let imports = scope.map_or(&[][..], |scope| self.imports_of(scope));
            let source = self.declared_source(name, scope, imports);
            if source.is_some() || name.contains('.') {
                return source;
            }
        }
        let mut keys = self.type_keys.iter();
        keys.find(|(_, key)| *key == name)
            .map(|(source, _)| source.clone())
    }

    /// The source key of the type that the bare `name` is in module `scope`, outside of the
    /// functions that have a type parameter of that name. `use lib.Name` gives it too.
    pub(crate) fn meaning_of(&self, name: &str, scope: &str) -> Option<String> {
        let imports = self.imports_of(scope);
        let item = |import: &String| {
            let source = super::canonical_module(import);
            (super::last_part(import) == name && self.declared_types.contains(&source))
                .then_some(source)
        };
        let source = self.declared_source(name, Some(scope), imports);
        let source = source.or_else(|| self.imported_source(name, imports));
        source.or_else(|| imports.iter().find_map(item))
    }

    /// The numbers of the enum that `name` is in module `scope`.
    pub(crate) fn numbers_of(&self, name: &str, scope: &str) -> Option<Numbers> {
        let named = TypeAnn::Named(name.to_string());
        let imports = self.imports_of(scope);
        match self.canonical_type_in(&named, Some(scope), imports, None) {
            TypeAnn::Named(key) => Some(numbers_of(&self.numbers, key.rsplit(['.', ':']).next()?)),
            _ => None,
        }
    }

    /// The enum that module `scope` can name by its variant `bare` alone.
    pub(crate) fn enum_of(&self, bare: &str, scope: &str) -> Option<String> {
        let keys = self.visible_enum_keys(self.imports_of(scope), Some(scope));
        let has = |key: &String| self.variant_tags.contains_key(&format!("{key}::{bare}"));
        keys.into_iter().find(has)
    }

    /// Imports recorded for `owner` when the registry was built.
    pub(super) fn imports_of(&self, owner: &str) -> &[String] {
        self.module_imports
            .get(owner)
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    fn canonical_rec(
        &self,
        ty: &TypeAnn,
        scope: Option<&str>,
        imports: &[String],
        reader: Option<&str>,
        resolving: &mut BTreeSet<String>,
    ) -> Option<TypeAnn> {
        let mut rec =
            |inner: &TypeAnn| self.canonical_rec(inner, scope, imports, reader, resolving);
        Some(match ty {
            TypeAnn::Named(name) => {
                return self.canonical_name(name, scope, imports, reader, resolving);
            }
            TypeAnn::Slice { mutable, element } => TypeAnn::Slice {
                mutable: *mutable,
                element: Box::new(rec(element)?),
            },
            TypeAnn::Array { element, length } => TypeAnn::Array {
                element: Box::new(rec(element)?),
                length: *length,
            },
            TypeAnn::Ref { mutable, target } => TypeAnn::Ref {
                mutable: *mutable,
                target: Box::new(rec(target)?),
            },
            TypeAnn::Generic { name, args } => TypeAnn::Generic {
                name: name.clone(),
                args: args.iter().map(&mut rec).collect::<Option<Vec<_>>>()?,
            },
            TypeAnn::Tuple { elements } => TypeAnn::Tuple {
                elements: elements.iter().map(&mut rec).collect::<Option<Vec<_>>>()?,
            },
            TypeAnn::SparseTensor {
                layout,
                element,
                shape,
            } => TypeAnn::SparseTensor {
                layout: *layout,
                element: Box::new(rec(element)?),
                shape: shape.clone(),
            },
            TypeAnn::RawPtr { mutable, pointee } => TypeAnn::RawPtr {
                mutable: *mutable,
                pointee: Box::new(rec(pointee)?),
            },
            TypeAnn::FnPtr { params, ret } => TypeAnn::FnPtr {
                params: params.iter().map(&mut rec).collect::<Option<Vec<_>>>()?,
                ret: match ret {
                    Some(ret) => Some(Box::new(rec(ret)?)),
                    None => None,
                },
            },
            _ => ty.clone(),
        })
    }

    fn canonical_name(
        &self,
        name: &str,
        scope: Option<&str>,
        imports: &[String],
        reader: Option<&str>,
        resolving: &mut BTreeSet<String>,
    ) -> Option<TypeAnn> {
        let Some(source) = self.declared_source(name, scope, imports) else {
            return Some(TypeAnn::Named(name.to_string()));
        };
        let (owner, bare) = source.rsplit_once('.')?;
        if let Some(target) = self.alias_targets.get(&source) {
            if !resolving.insert(source.clone()) {
                return None;
            }
            let resolved = self.canonical_rec(
                target,
                Some(owner),
                self.imports_of(owner),
                reader,
                resolving,
            );
            resolving.remove(&source);
            return resolved;
        }
        Some(TypeAnn::Named(if reader == Some(owner) {
            bare.to_string()
        } else {
            source.clone()
        }))
    }

    /// The source key of the project type `name` names inside `scope`: an
    /// existing source key, a qualified spelling, a type `scope` declares, or
    /// a type exactly one of `imports` exports.
    pub(super) fn declared_source(
        &self,
        name: &str,
        scope: Option<&str>,
        imports: &[String],
    ) -> Option<String> {
        if self.declared_types.contains(name) {
            return Some(name.to_string());
        }
        if name.contains('.') {
            return self
                .type_source_in(name, imports, scope)
                .filter(|source| self.declared_types.contains(source));
        }
        if let Some(module) = scope {
            let local = format!("{module}.{name}");
            if self.declared_types.contains(&local) {
                return Some(local);
            }
        }
        if self.is_type_param(name, scope, imports) {
            return None;
        }
        self.imported_source(name, imports)
    }

    /// The type `name` that exactly one of `imports` exports.
    fn imported_source(&self, name: &str, imports: &[String]) -> Option<String> {
        if !self.exported_types.may_give(name) {
            return None;
        }
        let given = |import: &String| self.exported_types.given_by(import, name);
        let hits: BTreeSet<&String> = imports.iter().filter_map(given).collect();
        (hits.len() == 1).then(|| hits.into_iter().next().cloned())?
    }
}

impl Registry {
    /// Each type alias of the project: its source key and the target that its module wrote.
    pub(crate) fn written_aliases(&self) -> impl Iterator<Item = (&String, &TypeAnn)> {
        self.alias_written.iter()
    }
}
