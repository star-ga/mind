// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The values with parts: literals of arrays and tuples, the arguments of a call, a method and a
//! variant, and the names that a pattern binds (the walk of the parent module).

use super::{Env, Type, Walk, bind, element};
use crate::ast::{Literal, MatchArm, Node, Pattern, Span, TypeAnn};

/// A part of a tuple or of generic arguments that no declaration proves.
fn unproven() -> TypeAnn {
    TypeAnn::Named("_".to_string())
}

fn generic(name: &str, args: Vec<TypeAnn>) -> TypeAnn {
    TypeAnn::Generic {
        name: name.to_string(),
        args,
    }
}

impl Walk<'_> {
    pub(super) fn array(
        &mut self,
        elements: &[Node],
        env: &mut Env,
        want: Option<&TypeAnn>,
    ) -> Type {
        let wanted = want.and_then(element);
        let mut first: Type = None;
        for item in elements {
            let got = self.visit(item, env, wanted);
            if wanted.is_none() {
                self.fit(item.span(), first.as_ref(), &got);
            }
            first = first.or(got);
        }
        // A literal takes the container that its place wants; with none it is an array.
        match want {
            Some(w) if element(w).is_some() => Some(w.clone()),
            _ => first.map(|element| TypeAnn::Array {
                element: Box::new(element),
                length: elements.len() as u32,
            }),
        }
    }

    pub(super) fn tuple(
        &mut self,
        elements: &[Node],
        env: &mut Env,
        want: Option<&TypeAnn>,
    ) -> Type {
        let wanted: &[TypeAnn] = match want {
            Some(TypeAnn::Tuple { elements }) => elements,
            _ => &[],
        };
        let elements = elements
            .iter()
            .enumerate()
            .map(|(i, e)| self.visit(e, env, wanted.get(i)).unwrap_or_else(unproven))
            .collect();
        Some(TypeAnn::Tuple { elements })
    }

    pub(super) fn arms(
        &mut self,
        scrutinee: &Node,
        arms: &[MatchArm],
        env: &mut Env,
        want: Option<&TypeAnn>,
    ) -> Type {
        let on = self.visit(scrutinee, env, None);
        let mut first = None;
        let pre = self.ways();
        let mut ends = Vec::new();
        for arm in arms {
            let mut env = env.clone();
            self.pattern(&arm.pattern, on.clone(), &mut env);
            self.hide(&arm.pattern);
            if let Some(guard) = &arm.guard {
                self.visit(guard, &mut env, None);
            }
            let next = self.visit(&arm.body, &mut env, want);
            let body = std::slice::from_ref(&arm.body);
            ends.push(self.way(&pre, body, Some(&arm.pattern)));
            first = self.join(arm.span, want, first, next);
        }
        // Literal patterns with no arm for the rest leave a way past all of them.
        let number = |arm: &MatchArm| matches!(arm.pattern, Pattern::Literal(_));
        let rest = |arm: &MatchArm| {
            arm.guard.is_none() && matches!(arm.pattern, Pattern::Wildcard | Pattern::Ident(_))
        };
        if arms.iter().any(number) && !arms.iter().any(rest) {
            ends.push(pre.clone());
        }
        self.meet(pre, &ends);
        first
    }

    /// The declared payload of the variant that `path` names (`E::A`, or `A` of one enum).
    fn payload(&self, path: &str) -> Option<&Vec<TypeAnn>> {
        if let Some((owner, variant)) = path.rsplit_once("::") {
            return self.payloads.get(&(owner.to_string(), variant.to_string()));
        }
        let mut named = self.payloads.iter().filter(|((_, v), _)| v == path);
        named.next().filter(|_| named.next().is_none()).map(|p| p.1)
    }

    fn pattern(&mut self, pattern: &Pattern, ty: Type, env: &mut Env) {
        match pattern {
            Pattern::Ident(name) => bind(env, name, ty),
            Pattern::Tuple(parts) => {
                for (i, part) in parts.iter().enumerate() {
                    let ty = match &ty {
                        Some(TypeAnn::Tuple { elements }) => elements.get(i).cloned(),
                        _ => None,
                    };
                    self.pattern(part, ty, env);
                }
            }
            Pattern::EnumVariant { path, args } => {
                let payload = match (path.rsplit("::").next(), &ty) {
                    (Some("Some" | "Ok"), Some(TypeAnn::Generic { args, .. })) => {
                        args.first().cloned().into_iter().collect()
                    }
                    (Some("Err"), Some(TypeAnn::Generic { args, .. })) => {
                        args.get(1).cloned().into_iter().collect()
                    }
                    _ => self.payload(path).cloned().unwrap_or_default(),
                };
                for (i, part) in args.iter().enumerate() {
                    self.pattern(part, payload.get(i).cloned(), env);
                }
            }
            Pattern::EnumStruct { path, fields } => {
                for (field, part) in fields {
                    let ty = self.fields.get(&(path.clone(), field.clone())).cloned();
                    self.pattern(part, ty, env);
                }
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    fn arguments(&mut self, args: &[Node], want: &[TypeAnn], env: &mut Env) {
        for (i, a) in args.iter().enumerate() {
            self.visit(a, env, want.get(i));
        }
    }

    /// A declared function, a variant of an enum, or a container function of the library.
    pub(super) fn call(&mut self, callee: &str, args: &[Node], span: Span, env: &mut Env) -> Type {
        // A container function of the library knows its element type from the container.
        if let ("vec_push" | "vec_set" | "vec_get", [on, rest @ ..]) = (callee, args) {
            if !self.local.contains(callee) {
                let on = self.visit(on, env, None);
                return self.container(on, callee.trim_start_matches("vec_"), rest, env);
            }
        }
        if let Some((params, ret)) = self.callees.declared_at(callee, span) {
            self.arguments(args, &params, env);
            return ret;
        }
        if let Some(payload) = self.payload(callee).cloned() {
            self.arguments(args, &payload, env);
            let owner = callee.rsplit_once("::").map(|(owner, _)| owner.to_string());
            return owner.map(TypeAnn::Named);
        }
        match (callee, args) {
            ("Some" | "Ok" | "Err", [value]) => {
                let got = self.visit(value, env, None)?;
                let (name, args) = match callee {
                    "Some" => ("Option", vec![got]),
                    "Ok" => ("Result", vec![got, unproven()]),
                    _ => ("Result", vec![unproven(), got]),
                };
                Some(generic(name, args))
            }
            _ => {
                self.arguments(args, &[], env);
                None
            }
        }
    }

    /// `push`, `set` and `get` of a vector, `insert` and `get` of a map.
    fn container(&mut self, on: Type, name: &str, args: &[Node], env: &mut Env) -> Type {
        let held = on.as_ref().and_then(element).cloned();
        let held_at = match name {
            "push" => Some(0),
            "set" | "insert" => Some(1),
            _ => None,
        };
        for (i, a) in args.iter().enumerate() {
            let want = held.as_ref().filter(|_| held_at == Some(i));
            self.visit(a, env, want);
        }
        if name == "get" { held } else { on }
    }

    pub(super) fn method(
        &mut self,
        receiver: &Node,
        method: &str,
        args: &[Node],
        span: Span,
        env: &mut Env,
    ) -> Type {
        // `bytes[N].zero()` with a constant N.
        if method == "zero" && args.is_empty() {
            if let Node::IndexAccess {
                receiver: base,
                index,
                ..
            } = receiver
            {
                if matches!(base.as_ref(), Node::Lit(Literal::Ident(n), _) if n == "bytes") {
                    let n = crate::opt::fold::const_int(index);
                    return n.map(|n| TypeAnn::Named(format!("bytes[{n}]")));
                }
            }
        }
        // A receiver of no proven type names no method.
        let Some(on) = self.visit(receiver, env, None) else {
            self.arguments(args, &[], env);
            return None;
        };
        if element(&on).is_some() {
            return self.container(Some(on), method, args, env);
        }
        let name = match &on {
            TypeAnn::Named(owner) => format!("{}_{method}", owner.to_lowercase()),
            _ => method.to_string(),
        };
        let found = self
            .callees
            .declared_at(&name, span)
            .or_else(|| self.callees.declared_at(method, span));
        // A method of a value of std is not judged by a function of the program with its name.
        let std =
            matches!(&on, TypeAnn::Named(o) if self.callees.std_beside_own(o, method).is_some());
        let (params, ret) = found.filter(|_| !std).unwrap_or_default();
        self.fit(receiver.span(), params.first(), &Some(on));
        self.arguments(args, params.get(1..).unwrap_or_default(), env);
        ret
    }
}
