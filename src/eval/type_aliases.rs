// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the “License”);
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an “AS IS” BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Owner-preserving type-alias resolution for checker and lowering metadata.
//!
//! Source type spellings stay in the AST. MLIR ABI lowering consumes the
//! structural `TypeAnn` target through `IRModule::fn_signatures`; scalar
//! coercion helpers use the same scoped targets while lowering function bodies.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Node, TypeAnn};
#[cfg(feature = "std-surface")]
use crate::eval::slice_abi::lists;

#[cfg(feature = "cross-module-imports")]
pub(crate) mod full_names;

thread_local! {
    /// Aliases owned by the module currently being lowered. Lowering has many
    /// recursive statement paths, so keeping the owner-scoped table here lets
    /// scalar coercion helpers canonicalize annotations without flattening
    /// aliases from sibling source modules into one global namespace.
    static ACTIVE_ALIASES: std::cell::RefCell<LocalTypeAliases> =
        std::cell::RefCell::new(LocalTypeAliases::default());
}

/// Module-local aliases collected once and reused by all signature/type users
/// in a pass. Checker and lowering signatures share this local alias policy.
#[derive(Clone, Default)]
pub(crate) struct LocalTypeAliases {
    aliases: BTreeMap<String, TypeAnn>,
    /// The module declares a struct, an enum or a type parameter `usize`: the name is not the
    /// builtin type there.
    own_usize: bool,
    /// The module declares a type `Vec`: `Vec<T>` is no list there.
    #[cfg(feature = "std-surface")]
    own_vec: bool,
    /// The type parameters of the module's functions: no imported alias has their place.
    #[cfg(feature = "cross-module-imports")]
    own_params: BTreeSet<String>,
    #[cfg(feature = "cross-module-imports")]
    imports: Vec<String>,
}

impl LocalTypeAliases {
    pub(crate) fn new(items: &[Node]) -> Self {
        let mut aliases = BTreeMap::new();
        collect_local_type_aliases(items, &mut aliases);
        Self {
            aliases,
            own_usize: declares_usize(items),
            #[cfg(feature = "std-surface")]
            own_vec: lists::owns_vec(items),
            #[cfg(feature = "cross-module-imports")]
            own_params: type_params(items),
            #[cfg(feature = "cross-module-imports")]
            imports: collect_imports(items),
        }
    }

    pub(crate) fn resolve(&self, ty: &TypeAnn) -> TypeAnn {
        resolve_or_original(ty, &self.aliases, self.own_usize)
    }

    /// [`Self::resolve`], then read the result through the project registry:
    /// every visible project alias, at any nesting depth, becomes its target
    /// and every other project type its source key, so `array<defs.Q>` and
    /// `array<i32>` compare equal when `defs` exports `type Q = i32`.
    pub(crate) fn resolve_with_imports(&self, ty: &TypeAnn) -> TypeAnn {
        self.read_through_registry(self.resolve(ty))
    }

    #[cfg(feature = "cross-module-imports")]
    fn read_through_registry(&self, ty: TypeAnn) -> TypeAnn {
        // The registry asks the active aliases for a full name.
        let mut names = self.aliases.keys();
        let full = names.any(|name| name.contains('.') && !full_names::has(name));
        let _active = full.then(|| self.install());
        crate::qualified_enums::canonical_type_here(&ty, &self.imports)
    }

    #[cfg(not(feature = "cross-module-imports"))]
    fn read_through_registry(&self, ty: TypeAnn) -> TypeAnn {
        ty
    }

    /// Make this module's aliases available to recursive lowering helpers.
    /// The guard restores the prior owner on every exit path, including a
    /// materialization refusal or a nested lowering invocation.
    pub(crate) fn install(&self) -> ActiveAliasesGuard {
        ACTIVE_ALIASES.with(|active| {
            let previous = std::mem::replace(&mut *active.borrow_mut(), self.clone());
            ActiveAliasesGuard(previous)
        })
    }
}

pub(crate) struct ActiveAliasesGuard(LocalTypeAliases);

impl Drop for ActiveAliasesGuard {
    fn drop(&mut self) {
        ACTIVE_ALIASES.with(|active| {
            *active.borrow_mut() = std::mem::take(&mut self.0);
        });
    }
}

/// Resolve a type annotation against the current source module, then resolve a
/// visible owner-qualified imported alias from the project registry. Cycles
/// preserve the original named annotation, matching `LocalTypeAliases`.
pub(crate) fn resolve_active(ty: &TypeAnn) -> TypeAnn {
    #[cfg(feature = "cross-module-imports")]
    if super::open_params::any() {
        // `T` of the function that is called or runs hides each alias `T`, at any depth.
        return beside_params(ty, &super::open_params::is_open, &resolve_in_file);
    }
    resolve_in_file(ty)
}

/// [`resolve_active`] for a question about a scalar. No alias makes a scalar of a tensor, so `None` says so
/// before its shape is copied.
#[cfg(feature = "std-surface")]
pub(crate) fn resolve_scalar(ty: &TypeAnn) -> Option<TypeAnn> {
    let shaped = matches!(ty, TypeAnn::Tensor { .. } | TypeAnn::DiffTensor { .. });
    (!shaped).then(|| resolve_active(ty))
}

/// `read` of the type `ty`, in which each name that `open` takes is a type parameter of a function
/// and no alias.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn beside_params(
    ty: &TypeAnn,
    open: &dyn Fn(&str) -> bool,
    read: &dyn Fn(&TypeAnn) -> TypeAnn,
) -> TypeAnn {
    let hide = |name: &str| open(name).then(|| TypeAnn::Named(format!("<{name}>")));
    let show = |name: &str| {
        let inner = name.strip_prefix('<')?.strip_suffix('>')?;
        Some(TypeAnn::Named(inner.to_string()))
    };
    each_name(read(&each_name(ty.clone(), &hide)), &show)
}

/// [`resolve_active`] with the aliases that the current file sees.
fn resolve_in_file(ty: &TypeAnn) -> TypeAnn {
    ACTIVE_ALIASES.with(|active| {
        let active = active.borrow();
        // An imported alias with the name of a builtin type is the user's.
        #[cfg(feature = "cross-module-imports")]
        if let TypeAnn::Named(name) = ty {
            if name == "usize" && !active.aliases.contains_key(name) {
                if let Some(target) =
                    crate::qualified_enums::resolve_alias_target(name, &active.imports)
                {
                    return target;
                }
            }
        }
        let resolved = active.resolve(ty);
        #[cfg(feature = "cross-module-imports")]
        let resolved = imported(resolved, &active);
        resolved
    })
}

/// `ty` with each imported alias that is written by its name replaced by its target, at any
/// depth: the element of `array<Byte>` as the parameter `Byte`.
#[cfg(feature = "cross-module-imports")]
fn imported(ty: TypeAnn, active: &LocalTypeAliases) -> TypeAnn {
    use crate::qualified_enums::{resolve_alias_target, writes_type};
    each_name(ty, &|name| {
        let is_param = active.own_params.contains(name) && !writes_type(name);
        (!is_param).then(|| resolve_alias_target(name, &active.imports))?
    })
}

/// `ty` with each name in it, at any depth, replaced by what `of` gives for it.
pub(crate) fn each_name(ty: TypeAnn, of: &dyn Fn(&str) -> Option<TypeAnn>) -> TypeAnn {
    match ty {
        TypeAnn::Named(name) => of(&name).unwrap_or(TypeAnn::Named(name)),
        // The parser reads this word itself, and a program can give the name to a type.
        TypeAnn::ScalarBool => of("bool").unwrap_or(TypeAnn::ScalarBool),
        ty => each_part(ty, &|part| each_name(part, of)),
    }
}

/// `ty` with each type that it directly holds replaced by `of` of that one.
pub(crate) fn each_part(ty: TypeAnn, of: &dyn Fn(TypeAnn) -> TypeAnn) -> TypeAnn {
    let one = |inner: Box<TypeAnn>| Box::new(of(*inner));
    let all = |list: Vec<TypeAnn>| list.into_iter().map(of).collect();
    match ty {
        TypeAnn::Slice { mutable, element } => TypeAnn::Slice {
            mutable,
            element: one(element),
        },
        TypeAnn::Array { element, length } => TypeAnn::Array {
            element: one(element),
            length,
        },
        TypeAnn::Ref { mutable, target } => TypeAnn::Ref {
            mutable,
            target: one(target),
        },
        TypeAnn::Generic { name, args } => TypeAnn::Generic {
            name,
            args: all(args),
        },
        TypeAnn::Tuple { elements } => TypeAnn::Tuple {
            elements: all(elements),
        },
        other => other,
    }
}

#[cfg(feature = "cross-module-imports")]
fn type_params(items: &[Node]) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for item in items {
        match item {
            Node::FnDef(def, _) => found.extend(def.type_params.iter().cloned()),
            Node::Block { stmts, .. } => found.extend(type_params(stmts)),
            Node::ImplBlock { methods, .. } => found.extend(type_params(methods)),
            _ => {}
        }
    }
    found
}

/// [`resolve_active`] as a type record states it: each visible imported alias as its target
/// at any depth, every other imported type with its module, and a list by its one name.
#[cfg(feature = "std-surface")]
pub(crate) fn resolve_record(ty: &TypeAnn) -> TypeAnn {
    let resolved = resolve_active(ty);
    ACTIVE_ALIASES.with(|active| {
        let active = active.borrow();
        let ty = active.read_through_registry(resolved);
        match active.own_vec {
            true => ty,
            false => lists::one_name(ty),
        }
    })
}

/// The `type` items of a function body on top of the active aliases, until the guard goes.
#[cfg(feature = "std-surface")]
pub(crate) fn install_body(body: &[Node]) -> Option<ActiveAliasesGuard> {
    let mut own = BTreeMap::new();
    collect_local_type_aliases(body, &mut own);
    (!own.is_empty()).then(|| {
        let mut all = ACTIVE_ALIASES.with(|active| active.borrow().clone());
        all.aliases.extend(own);
        all.install()
    })
}

#[cfg(feature = "cross-module-imports")]
fn collect_imports(items: &[Node]) -> Vec<String> {
    let mut imports = Vec::new();
    for item in items {
        match item {
            Node::Import { path, .. } => imports.push(path.join(".")),
            Node::Block { stmts, .. } => imports.extend(collect_imports(stmts)),
            _ => {}
        }
    }
    imports
}

fn collect_local_type_aliases(items: &[Node], aliases: &mut BTreeMap<String, TypeAnn>) {
    for item in items {
        match item {
            Node::TypeAlias { name, target, .. } => {
                aliases.insert(name.clone(), target.clone());
            }
            Node::Block { stmts, .. } => collect_local_type_aliases(stmts, aliases),
            _ => {}
        }
    }
}

fn declares_usize(items: &[Node]) -> bool {
    items.iter().any(|item| match item {
        Node::StructDef { name, .. } | Node::EnumDef { name, .. } => name == "usize",
        Node::FnDef(def, _) => def.type_params.iter().any(|name| name == "usize"),
        Node::Block { stmts, .. } => declares_usize(stmts),
        Node::ImplBlock { methods, .. } => declares_usize(methods),
        _ => false,
    })
}

fn resolve_or_original(
    ty: &TypeAnn,
    aliases: &BTreeMap<String, TypeAnn>,
    own_usize: bool,
) -> TypeAnn {
    // A seeded name is not read as the builtin; an alias of that name is read before the seed.
    let mut resolving = BTreeSet::new();
    if own_usize && !aliases.contains_key("usize") {
        resolving.insert("usize".to_string());
    }
    resolve(ty, aliases, &mut resolving).unwrap_or_else(|| ty.clone())
}

/// Resolve aliases and wrapped element/target types. A cycle returns `None`
/// through the entire enclosing type, so callers preserve the original named
/// annotation and the existing MLIR missing-type refusal remains fail-closed.
fn resolve(
    ty: &TypeAnn,
    aliases: &BTreeMap<String, TypeAnn>,
    resolving: &mut BTreeSet<String>,
) -> Option<TypeAnn> {
    match ty {
        TypeAnn::Named(name) => {
            // A chain of names is followed by a loop, so that its length takes no stack.
            let mut name = name;
            let mut chain = Vec::new();
            let mut cycle = false;
            while let Some(TypeAnn::Named(next)) = aliases.get(name) {
                cycle = !resolving.insert(name.clone());
                if cycle {
                    break;
                }
                chain.push(name);
                name = next;
            }
            let resolved = match aliases.get(name) {
                _ if cycle => None,
                // `usize` is `u64` (docs/specs/v1.0.md): this line alone says it, and every
                // reader of a type that asks for `u64` gets the sign of both.
                None => {
                    let builtin = name == "usize" && !resolving.contains(name);
                    let known = if builtin { "u64" } else { name };
                    Some(TypeAnn::Named(known.to_string()))
                }
                Some(target) if resolving.insert(name.clone()) => {
                    let resolved = resolve(target, aliases, resolving);
                    resolving.remove(name);
                    resolved
                }
                Some(_) => None,
            };
            for seen in chain {
                resolving.remove(seen);
            }
            resolved
        }
        TypeAnn::ScalarBool if aliases.contains_key("bool") => {
            resolve(&TypeAnn::Named("bool".to_string()), aliases, resolving)
        }
        TypeAnn::Slice { mutable, element } => Some(TypeAnn::Slice {
            mutable: *mutable,
            element: Box::new(resolve(element, aliases, resolving)?),
        }),
        TypeAnn::Array { element, length } => Some(TypeAnn::Array {
            element: Box::new(resolve(element, aliases, resolving)?),
            length: *length,
        }),
        TypeAnn::Ref { mutable, target } => Some(TypeAnn::Ref {
            mutable: *mutable,
            target: Box::new(resolve(target, aliases, resolving)?),
        }),
        TypeAnn::Generic { name, args } => Some(TypeAnn::Generic {
            name: name.clone(),
            args: args
                .iter()
                .map(|arg| resolve(arg, aliases, resolving))
                .collect::<Option<Vec<_>>>()?,
        }),
        TypeAnn::Tuple { elements } => Some(TypeAnn::Tuple {
            elements: elements
                .iter()
                .map(|element| resolve(element, aliases, resolving))
                .collect::<Option<Vec<_>>>()?,
        }),
        TypeAnn::SparseTensor {
            layout,
            element,
            shape,
        } => Some(TypeAnn::SparseTensor {
            layout: *layout,
            element: Box::new(resolve(element, aliases, resolving)?),
            shape: shape.clone(),
        }),
        TypeAnn::RawPtr { mutable, pointee } => Some(TypeAnn::RawPtr {
            mutable: *mutable,
            pointee: Box::new(resolve(pointee, aliases, resolving)?),
        }),
        TypeAnn::FnPtr { params, ret } => Some(TypeAnn::FnPtr {
            params: params
                .iter()
                .map(|param| resolve(param, aliases, resolving))
                .collect::<Option<Vec<_>>>()?,
            ret: match ret {
                Some(ret) => Some(Box::new(resolve(ret, aliases, resolving)?)),
                None => None,
            },
        }),
        _ => Some(ty.clone()),
    }
}
