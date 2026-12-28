// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a written type says of the parts of a form, and the declaration behind a call of its
//! arguments and its end.

use super::super::End;
use super::{Local, NOTHING, Need, VALUE, Walk};
use crate::ast::{FnDefData, Literal, Node, TypeAnn};

/// The function that `value.method()` calls on a value of the type `ty`: the build makes the
/// methods of an `impl` functions of the file before the types are checked.
fn lifted_name(ty: &str, method: &str) -> String {
    format!("{}_{method}", ty.to_lowercase())
}

impl<'a, 'f> Walk<'a, 'f> {
    pub(super) fn typed<'t>(&self, ann: &'t TypeAnn) -> Need<'t> {
        Need {
            judged: self.facts.has_value(ann),
            tail: false,
            ty: Some(ann),
        }
    }

    pub(super) fn typed_or_value<'t>(&self, ann: Option<&'t TypeAnn>) -> Need<'t> {
        ann.map_or(VALUE, |ann| self.typed(ann))
    }

    /// The need of part `at` of `whole`: an element, a payload, the target of a reference.
    pub(super) fn part<'t>(&self, whole: &Node, need: Need<'t>, at: usize) -> Need<'t>
    where
        'a: 't,
    {
        let ann = match (whole, need.ty.map(|ann| self.facts.resolve(ann))) {
            (Node::Tuple { .. }, Some(TypeAnn::Tuple { elements })) => elements.get(at),
            (
                Node::ArrayLit { .. },
                Some(TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. }),
            ) => Some(&**element),
            (Node::ArrayLit { .. }, Some(TypeAnn::Generic { args, .. })) => args.first(),
            (Node::Call { callee, .. }, Some(TypeAnn::Generic { args, .. })) => {
                args.get(usize::from(callee == "Err"))
            }
            (Node::Ref { .. }, Some(TypeAnn::Ref { target, .. })) => Some(&**target),
            _ => None,
        };
        self.typed_or_value(ann)
    }

    /// The name of the type of `node`, when the declarations of the file tell it.
    pub(super) fn type_name(&self, node: &'a Node) -> Option<&'a str> {
        let named = |ann: &'a TypeAnn| match self.facts.resolve(ann) {
            TypeAnn::Ref { target, .. } => match self.facts.resolve(target) {
                TypeAnn::Named(name) => Some(&**name),
                _ => None,
            },
            TypeAnn::Named(name) => Some(&**name),
            _ => None,
        };
        match node {
            Node::Paren(inner, _) | Node::Ref { inner, .. } => self.type_name(inner),
            Node::StructLit { name, .. } => Some(name),
            Node::Lit(Literal::Ident(name), _) => match self.local(name)? {
                Local::Typed(ann) => named(ann),
                Local::Of(name) => Some(name),
                _ => None,
            },
            Node::FieldAccess {
                receiver, field, ..
            } => named(
                self.facts
                    .fields
                    .get(&(self.type_name(receiver)?, &**field))?,
            ),
            Node::Call { callee, .. } => match self.own_fns(node, callee)? {
                [def] => named(def.ret_type.as_ref()?),
                _ => None,
            },
            Node::IndexAccess { receiver, .. } => named(self.element(receiver)?),
            _ => None,
        }
    }

    /// The written type of `list`, without `&`, when the declarations tell it.
    pub(super) fn declared(&self, list: &'a Node) -> Option<&'a TypeAnn> {
        let ann = match list {
            Node::Paren(inner, _) | Node::Ref { inner, .. } => return self.declared(inner),
            Node::Lit(Literal::Ident(name), _) => match self.local(name)? {
                Local::Typed(ann) => ann,
                _ => return None,
            },
            Node::FieldAccess {
                receiver, field, ..
            } => *self
                .facts
                .fields
                .get(&(self.type_name(receiver)?, &**field))?,
            _ => return None,
        };
        Some(match self.facts.resolve(ann) {
            TypeAnn::Ref { target, .. } => self.facts.resolve(target),
            ann => ann,
        })
    }

    /// The type of an element of `list`, when a written type tells it.
    fn element(&self, list: &'a Node) -> Option<&'a TypeAnn> {
        match self.declared(list)? {
            TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => Some(element),
            TypeAnn::Generic { name, args } if name == "Vec" => args.first(),
            _ => None,
        }
    }

    /// The functions of the file that the call `node` can run.
    fn own_fns(&self, node: &Node, callee: &'a str) -> Option<&'f [&'a FnDefData]> {
        self.is_own(node, callee)
            .then(|| self.facts.fns.get(&("", callee)).map(|defs| &**defs))?
    }

    /// Does `callee` name a function, not a local, and is it one of this file?
    fn is_own(&self, node: &Node, callee: &str) -> bool {
        let span = (node.span().start(), node.span().end());
        !self.facts.foreign.contains(&span) && self.local(callee).is_none()
    }

    /// The types of the parameters of the imported function that the call `node` runs, and
    /// whether it gives no value.
    #[cfg(feature = "cross-module-imports")]
    fn imported(&self, node: &Node, callee: &str) -> Option<(Vec<TypeAnn>, bool)> {
        use crate::project::active_module_table::{qualified_import_fn, qualified_owner, with};
        // `mindc test` binds a qualified call by its span; a build records the module name.
        let qualified = qualified_import_fn(node.span(), callee).or_else(|| {
            let owner = qualified_owner(node.span())??;
            with(|table| {
                let exports = &table?.get(&owner)?.exported_fns;
                exports.iter().find(|f| f.name == callee).cloned()
            })
        });
        let bare = || {
            let own = self.facts.fns.contains_key(&("", callee)) || !self.is_own(node, callee);
            (!own).then(|| crate::type_checker::cm_lookup_fn(callee))?
        };
        let found = qualified.or_else(bare)?;
        let gives_none = match &found.ret_type {
            Some(ann) if self.facts.has_value(ann) => false,
            Some(_) => with(|table| table.is_none_or(|t| t.unit_gives_none(callee))),
            None => with(|table| table.is_some_and(|t| t.gives_none(callee))),
        };
        Some((found.param_types, gives_none))
    }

    #[cfg(not(feature = "cross-module-imports"))]
    fn imported(&self, _: &Node, _: &str) -> Option<(Vec<TypeAnn>, bool)> {
        None
    }

    /// Visit `value`, the `part` of `owner`, which is no declaration of this file. An imported
    /// struct or variant tells whether its part is unit.
    /// `stored` says that the value goes into a container that holds values.
    pub(super) fn visit_part(&mut self, value: &'a Node, owner: &str, part: &str, stored: bool) {
        let takes_unit = || {
            let owner = owner.rsplit(['.', ':']).next().unwrap_or(owner);
            #[cfg(feature = "cross-module-imports")]
            let taken = crate::project::active_module_table::with(|table| {
                table.is_some_and(|t| t.takes_unit(owner, part))
            });
            #[cfg(not(feature = "cross-module-imports"))]
            let taken = owner.is_empty() && part.is_empty();
            taken
        };
        if self.visit(value, VALUE.at_end()) == End::Unit && !takes_unit() {
            self.report(value, stored);
        }
    }

    /// The types of the parameters of the call `node`, when its declaration is known. A
    /// parameter whose type is a type parameter takes unit too.
    fn param_types(&self, node: &'a Node) -> Option<Vec<TypeAnn>> {
        let of = |def: &FnDefData, from: usize| -> Vec<TypeAnn> {
            let any =
                |ann: &TypeAnn| matches!(ann, TypeAnn::Named(n) if def.type_params.contains(n));
            let unit = || TypeAnn::Named(super::super::ANY.into());
            let types = def.params[from.min(def.params.len())..].iter();
            types
                .map(|p| if any(&p.ty) { unit() } else { p.ty.clone() })
                .collect()
        };
        match node {
            Node::MethodCall {
                receiver, method, ..
            } => {
                if let Some(name) = self.type_name(receiver) {
                    if let Some(def) = self.facts.fns.get(&(name, &**method)) {
                        return Some(of(def.first()?, 1));
                    }
                    let lifted = lifted_name(name, method);
                    let def = self.facts.fns.get(&("", &*lifted))?;
                    return Some(of(def.first()?, 1));
                }
                match &**receiver {
                    Node::Lit(Literal::Ident(name), _) if self.local(name).is_none() => {
                        let variant = self.facts.variant(&format!("{name}.{method}"))?;
                        Some(variant.payload.clone())
                    }
                    _ => None,
                }
            }
            Node::Call { callee, .. } => {
                if let Some(Local::Closure(closure)) = self.local(callee) {
                    return Some(closure.params.iter().map(|p| p.ty.clone()).collect());
                }
                if let Some(defs) = self.own_fns(node, callee) {
                    // Of several functions with this name, one that takes unit decides.
                    let takes_unit =
                        |d: &&&FnDefData| d.params.iter().any(|p| !self.facts.has_value(&p.ty));
                    return Some(of(defs.iter().find(takes_unit).or(defs.first())?, 0));
                }
                let variant = self.facts.variant(callee).map(|v| v.payload.clone());
                variant.or_else(|| Some(self.imported(node, callee)?.0))
            }
            _ => None,
        }
    }

    /// Does a method `method` of the file, whatever its type is, take unit as argument `at`? The
    /// type of a receiver is not always known here.
    fn takes_unit(&self, method: &str, at: usize) -> bool {
        self.facts.fns.iter().any(|((owner, name), defs)| {
            let head = name.strip_suffix(method);
            let is_it = !owner.is_empty() && head == Some("")
                || owner.is_empty() && head.is_some_and(|head| head.ends_with('_'));
            is_it
                && defs.iter().any(|def| {
                    let param = def.params.get(at + 1);
                    param.is_some_and(|p| !self.facts.has_value(&p.ty))
                })
        })
    }

    /// Visit the arguments of the call `node`.
    pub(super) fn arguments(&mut self, node: &'a Node, args: &'a [Node], need: Need<'_>) {
        // The end of any other form does not depend on the parameter.
        let depends = |arg: &Node| match arg {
            Node::Lit(Literal::Ident(name), _) => self.is_unit(name),
            Node::Block { .. } | Node::If { .. } | Node::Match { .. } | Node::Region { .. } => true,
            Node::Paren(..) | Node::Ref { .. } => true,
            Node::Call { .. } | Node::MethodCall { .. } => true,
            Node::Tuple { .. } | Node::ArrayLit { .. } => true,
            _ => false,
        };
        let mut types = None;
        if args.iter().any(depends) {
            types = self.param_types(node);
        }
        for (at, arg) in args.iter().enumerate() {
            let need = match &types {
                Some(types) => self.typed_or_value(types.get(at)),
                None => self.part(node, need, at),
            };
            match (need.ty, node) {
                (None, Node::MethodCall { method, .. }) if self.takes_unit(method, at) => {
                    self.visit(arg, NOTHING);
                }
                (
                    None,
                    Node::MethodCall {
                        receiver, method, ..
                    },
                ) => {
                    let stored =
                        matches!(method.as_str(), "push" | "insert") && self.stores(receiver, arg);
                    self.visit_part(arg, method, &at.to_string(), stored);
                }
                (None, Node::Call { callee, .. }) => {
                    self.visit_part(arg, callee, &at.to_string(), false);
                }
                _ => {
                    self.visit(arg, need);
                }
            }
        }
    }

    /// Does this call stop the process: C `exit`, `_exit` or `abort`, or `std.posix._exit`? A
    /// function of the program with such a name takes their place.
    fn stops(&self, node: &Node, callee: &str) -> bool {
        if !matches!(callee, "exit" | "_exit" | "abort") || self.local(callee).is_some() {
            return false;
        }
        if self.is_own(node, callee) {
            if self.facts.fns.keys().any(|key| *key == ("", callee)) {
                return false;
            }
            if self.facts.externs.contains(callee) {
                return true;
            }
        }
        self.imported_stop(node, callee)
    }

    #[cfg(feature = "cross-module-imports")]
    fn imported_stop(&self, node: &Node, callee: &str) -> bool {
        use crate::project::active_module_table::{
            lookup_visible_fn_owned, qualified_owner, visible_externs,
        };
        let posix = |owner: Option<&str>| owner == Some("std.posix") && callee == "_exit";
        if let Some(owner) = qualified_owner(node.span()) {
            return posix(owner.as_deref());
        }
        let current = crate::qualified_enums::current_module_path();
        match lookup_visible_fn_owned(current.as_deref(), callee) {
            Some((owner, _)) => posix(owner.as_deref()),
            None => visible_externs(current.as_deref())
                .iter()
                .any(|e| e.name == callee),
        }
    }

    #[cfg(not(feature = "cross-module-imports"))]
    fn imported_stop(&self, _: &Node, _: &str) -> bool {
        false
    }

    /// The end of the call `node`. An imported function counts where the answer
    /// is asked for: at the end of a judged form and at a place with a written type.
    pub(super) fn end_of_call(&self, node: &'a Node, need: Need<'_>) -> End {
        let own_never =
            |callee: &str| self.facts.never.contains(callee) && self.is_own(node, callee);
        if matches!(node, Node::Call { callee, .. } if own_never(callee) || self.stops(node, callee))
        {
            return End::Never;
        }
        let typed = need.tail || need.judged && need.ty.is_some();
        let unit = match node {
            Node::Call { callee, .. } => match self.local(callee) {
                Some(Local::Closure(c)) => {
                    Walk::gives_none(self.facts, c.ret_type.as_ref(), &c.params, &c.body)
                }
                _ if self.facts.unit.contains(&("", &**callee)) => self.is_own(node, callee),
                _ if typed => self.imported(node, callee).is_some_and(|(_, none)| none),
                _ => false,
            },
            Node::MethodCall {
                receiver, method, ..
            } => self.type_name(receiver).is_some_and(|name| {
                self.facts.unit.contains(&(name, &**method))
                    || (self.facts.unit).contains(&("", &*lifted_name(name, method)))
            }),
            _ => false,
        };
        if unit { End::Unit } else { End::Value }
    }
}
