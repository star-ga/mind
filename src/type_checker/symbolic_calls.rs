// SPDX-License-Identifier: Apache-2.0

//! Check RFC 0012 symbolic dimensions at the point where a call occurs.
//! Only scope boundaries need special handling. All other expressions use
//! the shared, exhaustive child iterator, including parentheses and operators.

use super::{
    FnTensorSigs, Pretty, TypeEnv, check_call_symbolic_dims, infer_expr, nerve_walk,
    pattern_bound_idents, valuetype_from_ann,
};
use crate::ast::{Node, Param};

pub(super) fn check(
    item: &Node,
    sigs: &FnTensorSigs,
    env: &TypeEnv,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    Checker {
        sigs,
        src,
        file,
        errs,
    }
    .visit(item, env);
}

struct Checker<'a> {
    sigs: &'a FnTensorSigs,
    src: &'a str,
    file: Option<&'a str>,
    errs: &'a mut Vec<Pretty>,
}

impl Checker<'_> {
    fn body(&mut self, nodes: &[Node], mut env: TypeEnv) {
        for node in nodes {
            self.visit(node, &env);
            match node {
                Node::Let {
                    name, ann, value, ..
                } => {
                    // An opaque binding hides any same-named outer tensor.
                    let ty = match ann {
                        Some(ty) => valuetype_from_ann(ty),
                        None => infer_expr(value, &env).ok().map(|(ty, _)| ty),
                    };
                    if let Some(ty) = ty {
                        env.insert(name.clone(), ty);
                    } else {
                        env.remove(name);
                    }
                }
                Node::LetTuple { names, .. } => {
                    for name in names {
                        env.remove(name);
                    }
                }
                _ => {}
            }
        }
    }

    fn function(&mut self, params: &[Param], body: &[Node], mut env: TypeEnv) {
        for param in params {
            if let Some(ty) = valuetype_from_ann(&param.ty) {
                env.insert(param.name.clone(), ty);
            } else {
                env.remove(&param.name);
            }
        }
        self.body(body, env);
    }

    fn visit(&mut self, node: &Node, env: &TypeEnv) {
        match node {
            Node::FnDef(fd, _) => self.function(&fd.params, &fd.body, env.clone()),
            Node::Closure(cd, _) => {
                let mut captures = env.clone();
                captures.retain(|name, _| cd.captures.contains(name));
                self.function(&cd.params, &cd.body, captures);
            }
            Node::Block { stmts, .. } => self.body(stmts, env.clone()),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.visit(cond, env);
                self.body(then_branch, env.clone());
                if let Some(nodes) = else_branch {
                    self.body(nodes, env.clone());
                }
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.visit(start, env);
                self.visit(end, env);
                let mut local = env.clone();
                local.remove(var);
                self.body(body, local);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.visit(collection, env);
                let mut local = env.clone();
                local.remove(var);
                self.body(body, local);
            }
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => {
                self.visit(cond, env);
                self.body(body, env.clone());
            }
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.body(body, env.clone()),
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.visit(scrutinee, env);
                for arm in arms {
                    let mut local = env.clone();
                    let mut names = Vec::new();
                    pattern_bound_idents(&arm.pattern, &mut names);
                    for name in names {
                        local.remove(&name);
                    }
                    if let Some(guard) = &arm.guard {
                        self.visit(guard, &local);
                    }
                    self.visit(&arm.body, &local);
                }
            }
            _ => {
                if let Node::Call { callee, args, span } = node {
                    check_call_symbolic_dims(
                        callee, args, *span, self.sigs, env, self.src, self.file, self.errs,
                    );
                }
                nerve_walk::for_each_child(node, &mut |child| self.visit(child, env));
            }
        }
    }
}
