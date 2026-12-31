// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The scoped walk that decides every `==` / `!=` of one module.
//!
//! The walk owns an explicit heap worklist so deeply nested std modules do not
//! consume the compiler thread stack. Each statement list carries the facts in
//! scope; a binding is applied when the walk reaches the next statement, after
//! the bound value's own sub-walk has released its copy of the scope, so a
//! binding does not copy the scope map.
//!
//! Each walk also records every string stored into a declared non-string
//! slot (see [`super::flows`]). While a walk records a slot the previous ones
//! had not, the module is walked again with every recorded slot read as
//! maybe a string, so every comparison is decided against every store in the
//! module, including a store of a value that is a string only through an
//! earlier store. Slots are only ever added and are finite, so this ends.

use std::collections::BTreeSet;
use std::rc::Rc;

use crate::ast::{BinOp, FnDefData, Literal, Module, Node, Pattern, Span};
use crate::eval::int_types::float_words::float_words;

use super::facts::{Class, Decls, Env, Fact, site, tuple_parts};
use super::slots::Contradicted;
use super::written_numbers::Numbers;
use super::{MethodTargets, Ordinals, Refused, RefusedKind, Targets, decide_print};

mod by_declaration;

use by_declaration::{is_plain_number, returns_without};

/// What a statement list belongs to: the function whose `return` it holds
/// (`None` at module level and in a closure).
struct Scope<'a> {
    owner: Option<&'a str>,
}

/// A local binding made by a statement: its name, the fact of its initial
/// value, and whether its type is declared.
type Binding<'a> = (&'a String, Fact, bool, Option<Fact>);

enum Task<'a> {
    Stmts {
        stmts: &'a [Node],
        index: usize,
        env: Env,
        scope: Rc<Scope<'a>>,
        /// The bindings made by the previous statement, applied on entry.
        bind: Vec<Binding<'a>>,
    },
    Node {
        node: &'a Node,
        env: Env,
        scope: Rc<Scope<'a>>,
    },
}

struct Walk<'a> {
    decls: Decls,
    ordinals: &'a Ordinals,
    targets: Targets,
    /// Method calls on a string (see `super::desugar_string_method`).
    methods: MethodTargets,
    refused: Vec<Refused>,
    /// Stores of strings into declared non-string slots seen by this walk.
    flows: Contradicted,
    pending: Vec<Task<'a>>,
    /// The names of a float type that hold an integer as it is (`float_words`).
    words: BTreeSet<usize>,
}

/// Record equality nodes with two string operands, and every comparison that would compare string
/// handles. Since assigned names are excluded for their whole declaration, branch-local facts
/// never need an optimistic join. Beside them the numbers that the build writes into patterns.
pub(super) fn collect_targets(
    module: &Module,
    ordinals: &Ordinals,
) -> (Targets, MethodTargets, Vec<Refused>, Numbers) {
    let items: Vec<&Node> = module.items.iter().collect();
    let mut decls = Decls::new(module, &items);
    decls.impls.extend(crate::eval::callees::far_impl_names());
    let runs = [module.items.as_slice()];
    let (targets, methods, mut refused, decls) = fixpoint(decls, ordinals, &runs);
    let numbers = decls.pattern_numbers.take();
    decls.tell_lowering();
    by_declaration::add_refused(decls, ordinals, module, &mut refused);
    (targets, methods, refused, numbers)
}

/// Walk `runs` (statement lists of one module, each walked in order) until a walk records no slot
/// the previous ones had not, starting from `decls`; the last walk's decisions and the final slots.
pub(super) fn fixpoint<'a>(
    decls: Decls,
    ordinals: &'a Ordinals,
    runs: &[&'a [Node]],
) -> (Targets, MethodTargets, Vec<Refused>, Decls) {
    let (targets, methods, refused, decls, _) = fixpoint_with_elements(decls, ordinals, runs);
    (targets, methods, refused, decls)
}

/// As [`fixpoint`], also returning the element facts the last walk stores a contradicting value
/// into: the module's own element stores, apart from the ones `decls` was seeded with.
pub(super) fn fixpoint_with_elements<'a>(
    mut decls: Decls,
    ordinals: &'a Ordinals,
    runs: &[&'a [Node]],
) -> (Targets, MethodTargets, Vec<Refused>, Decls, Vec<Fact>) {
    // shortcut: one whole-module walk per round of newly recorded slots, so N stores in a chain
    // cost N walks. Upgrade to a worklist over the slots if a module ever needs many rounds.
    let mut proven = false;
    loop {
        proven = proven || decls.prove_built(runs);
        let Walk {
            decls: mut walked,
            targets,
            methods,
            refused,
            flows,
            ..
        } = Walk::run(decls, ordinals, runs);
        let own = flows.elements.clone();
        if !walked.contradicted.absorb(flows) {
            return (targets, methods, refused, walked, own);
        }
        decls = walked;
    }
}

impl<'a> Walk<'a> {
    fn run(decls: Decls, ordinals: &'a Ordinals, runs: &[&'a [Node]]) -> Self {
        let mut walk = Walk {
            decls,
            ordinals,
            targets: Targets::new(),
            methods: MethodTargets::new(),
            refused: Vec::new(),
            flows: Contradicted::default(),
            pending: Vec::new(),
            words: BTreeSet::new(),
        };
        for run in runs.iter().rev() {
            walk.push_stmts(run, Env::default(), None);
        }
        walk.decls.misplaced.take();
        walk.decls.forget_records();
        walk.decls.beside_floats.take();
        walk.decls.unfit.take();
        walk.decls.kept.take();
        walk.decls.pattern_numbers.take();
        while let Some(task) = walk.pending.pop() {
            match task {
                Task::Stmts {
                    stmts,
                    index,
                    mut env,
                    scope,
                    bind,
                } => {
                    for (name, fact, declared, says) in bind {
                        walk.decls.bind_site(&mut env, name, fact, declared, says);
                    }
                    if let Some(stmt) = stmts.get(index) {
                        let owner = scope.owner;
                        walk.decls.judge_reads(stmts, index, &env);
                        walk.stmt(stmts, index, stmt, env, scope);
                        walk.decls.own_misplaced(owner);
                    }
                }
                Task::Node { node, env, scope } => {
                    let owner = scope.owner;
                    walk.node(node, env, scope);
                    walk.decls.own_misplaced(owner);
                }
            }
        }
        walk.flows.unfit = walk.decls.unfit.take();
        walk.flows
            .number_ways
            .extend(walk.decls.sure_numbers.take());
        walk.flows.kept = walk.decls.kept.take();
        walk.decls.settle_followed(runs);
        walk.decls.settle_unread(runs);
        walk.decls.settle_one_layout(runs);
        walk.decls.settle_floats();
        let misplaced = walk.decls.misplaced.take();
        walk.refused.extend(misplaced.into_values());
        walk
    }

    fn push_stmts(&mut self, stmts: &'a [Node], env: Env, owner: Option<&'a str>) {
        self.push_block(stmts, env, &Rc::new(Scope { owner }));
    }

    fn push_block(&mut self, stmts: &'a [Node], env: Env, scope: &Rc<Scope<'a>>) {
        self.pending.push(Task::Stmts {
            stmts,
            index: 0,
            env,
            scope: scope.clone(),
            bind: Vec::new(),
        });
    }

    fn push_node(&mut self, node: &'a Node, env: Env, scope: &Rc<Scope<'a>>) {
        self.pending.push(Task::Node {
            node,
            env,
            scope: scope.clone(),
        });
    }

    /// Continue with the statement after `index`, applying `bind` first.
    fn push_next(
        &mut self,
        stmts: &'a [Node],
        index: usize,
        env: Env,
        scope: &Rc<Scope<'a>>,
        bind: Vec<Binding<'a>>,
    ) {
        self.pending.push(Task::Stmts {
            stmts,
            index: index + 1,
            env,
            scope: scope.clone(),
            bind,
        });
    }

    fn stmt(
        &mut self,
        stmts: &'a [Node],
        index: usize,
        stmt: &'a Node,
        env: Env,
        scope: Rc<Scope<'a>>,
    ) {
        match stmt {
            Node::Let {
                name,
                mutable,
                ann,
                value,
                ..
            } => {
                // The place of the value is judged for each name: a held integer has its warning.
                let mut fact = self.decls.let_fact(ann.as_ref(), value, &env);
                if ann.is_none() {
                    fact = self.decls.named_fact(name, fact, value, &env);
                }
                if self.words.contains(&site(name)) {
                    fact = self.decls.word_fact(value, &env).unwrap_or(fact);
                }
                self.decls.begins(name, ann, value, &env, &mut self.flows);
                let says = self.decls.let_says(ann.as_ref(), value, &env);
                let bind = vec![(name, fact, ann.is_some(), says)];
                let mut next = env.clone();
                let kept = (!mutable).then_some(&**value);
                self.decls
                    .note_whole(&mut next, name, ann.as_ref(), (kept, None));
                self.decls
                    .note_whole_name(&mut next, name, ann.as_ref(), (value, &env));
                self.push_next(stmts, index, next, &scope, bind);
                self.push_node(value, env, &scope);
            }
            Node::LetTuple {
                names, value, span, ..
            } => {
                let fact = self.decls.value_fact(value, &env);
                (self.decls).count_names_of((value, &fact), names.len(), *span, &env);
                self.decls.takes_apart(names, value, &env, &mut self.flows);
                let says = fact.is_read_back().then(|| fact.clone());
                let facts = tuple_parts(fact, names.len());
                let bind = names
                    .iter()
                    .zip(facts)
                    .map(|(name, fact)| (name, fact, false, says.clone()))
                    .collect();
                self.push_next(stmts, index, env.clone(), &scope, bind);
                self.push_node(value, env, &scope);
            }
            Node::FnDef(fd, _) => {
                self.push_next(stmts, index, env, &scope, Vec::new());
                self.enter_fn(fd);
            }
            // Nobody reads the number again: the name keeps its type for the code beside this.
            Node::Assign { name, value, .. }
                if is_plain_number(&env, name) && returns_without(name, stmts.get(index + 1)) =>
            {
                self.push_next(stmts, index, env.clone(), &scope, Vec::new());
                self.push_node(value, env, &scope);
            }
            _ => {
                self.push_next(stmts, index, env.clone(), &scope, Vec::new());
                self.push_node(stmt, env, &scope);
            }
        }
    }

    fn node(&mut self, node: &'a Node, env: Env, scope: Rc<Scope<'a>>) {
        let decls = &self.decls;
        decls.record_flows(node, &env, scope.owner, &mut self.flows);
        let found = decls.change_of_constant(node, &env);
        if let Some(mut refused) = found.or_else(|| decls.border(node, &env)) {
            refused.function = scope.owner.map(str::to_string);
            self.refused.push(refused);
            if super::borders::is_operator(node) {
                return self.push_children(node, &env, &scope);
            }
        }
        match node {
            // A store into a binding: a local one in scope (`local_fact`), or
            // a module-level one.
            Node::Assign { name, value, .. } => {
                let (decls, flows) = (&self.decls, &mut self.flows);
                decls.record_local_assign(name, value, &env, flows);
                decls.record_global_assign(name, value, &env, flows);
                decls.move_table(name, value, &env, flows);
                self.push_node(value, env, &scope);
            }
            Node::Block { stmts, .. } => self.push_block(stmts, env, &scope),
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.push_block(body, env, &scope),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                if let Some(branch) = else_branch {
                    self.push_block(branch, env.clone(), &scope);
                }
                self.push_block(then_branch, env.clone(), &scope);
                self.push_node(cond, env, &scope);
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                let bounds = [start, end].map(|bound| self.decls.value_fact(bound, &env).num());
                let count = Fact::number(bounds[0].join(bounds[1]));
                self.loop_body(body, var, (count, None), &env, &scope);
                self.push_node(end, env.clone(), &scope);
                self.push_node(start, env, &scope);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                let fact = self.decls.row_fact(var, collection, &env, &mut self.flows);
                let says = self.decls.element_says(collection, &env);
                let mut row = env.clone();
                self.decls
                    .note_whole(&mut row, var, None, (None, Some(collection)));
                self.decls.note_held_row(&mut row, var, collection, &env);
                self.loop_body(body, var, (fact, says), &row, &scope);
                self.push_node(collection, env, &scope);
            }
            Node::While { cond, body, .. } => {
                self.push_block(body, env.clone(), &scope);
                self.push_node(cond, env, &scope);
            }
            Node::Match {
                scrutinee,
                arms,
                span,
            } => {
                // A string literal arm compares bytes on every backend
                // (`__mind_string_eq`), so the scrutinee must be a string.
                let literal_arm = arms
                    .iter()
                    .any(|arm| matches!(arm.pattern, Pattern::Literal(Literal::Str(_))));
                if literal_arm && self.decls.classify(scrutinee, &env) != Class::Str {
                    self.refuse(BinOp::Eq, RefusedKind::Pattern, *span, &scope);
                }
                let scrutinee_fact = self.decls.value_fact(scrutinee, &env);
                for arm in arms.iter().rev() {
                    let mut arm_env = env.clone();
                    let (pattern, flows) = (&arm.pattern, &mut self.flows);
                    self.decls.matched(pattern, scrutinee, &env, flows);
                    self.decls
                        .bind_pattern(&arm.pattern, scrutinee_fact.clone(), &mut arm_env);
                    self.push_node(&arm.body, arm_env.clone(), &scope);
                    if let Some(guard) = &arm.guard {
                        self.push_node(guard, arm_env, &scope);
                    }
                }
                self.push_node(scrutinee, env, &scope);
            }
            Node::Binary {
                op,
                left,
                right,
                span,
            } => {
                if matches!(op, BinOp::Eq | BinOp::Ne) {
                    match self.decls.rewritten(left, right, &env) {
                        Ok(Some(by)) => {
                            let at = node as *const Node as usize;
                            self.targets.insert(self.ordinals.equalities[&at], by);
                        }
                        Ok(None) => {}
                        Err(kind) => self.refuse(*op, kind, *span, &scope),
                    }
                }
                self.push_children(node, &env, &scope);
            }
            Node::Closure(data, _) => {
                let closure_scope = Scope { owner: None };
                let closure_env = self.decls.closure_env(data, &env);
                self.pending.push(Task::Stmts {
                    stmts: &data.body,
                    index: 0,
                    env: closure_env,
                    scope: Rc::new(closure_scope),
                    bind: Vec::new(),
                });
            }
            Node::FnDef(fd, _) => self.enter_fn(fd),
            Node::SetLit { .. } | Node::MapLit { .. } => {
                for key in super::text_keys::keys(node) {
                    let at = key as *const Node as usize;
                    let Some(&ordinal) = self.ordinals.print_args.get(&at) else {
                        continue;
                    };
                    if matches!(self.decls.value_fact(key, &env), Fact::Str(_)) {
                        self.targets.insert(ordinal, None);
                    }
                }
                self.push_children(node, &env, &scope);
            }
            Node::Print { args, .. } => {
                for arg in args {
                    let at = arg as *const Node as usize;
                    let Some(&ordinal) = self.ordinals.print_args.get(&at) else {
                        continue;
                    };
                    if let Some(found) = self.decls.number_way(arg, "", &env) {
                        let function = scope.owner.map(str::to_string);
                        self.refused.push(Refused { function, ..found });
                        continue;
                    }
                    match decide_print(self.decls.value_fact(arg, &env)) {
                        Ok(true) => {
                            self.targets.insert(ordinal, None);
                        }
                        Ok(false) => self.targets.extend(self.decls.i64_mark(ordinal, arg, &env)),
                        Err(kind) => self.refused.push(Refused {
                            op: BinOp::Eq,
                            kind,
                            span: arg.span(),
                            function: scope.owner.map(str::to_string),
                            what: String::new(),
                        }),
                    }
                }
                self.push_children(node, &env, &scope);
            }
            Node::As { expr, ty, span } if self.decls.refused_cast(expr, ty, &env) => {
                self.refuse(BinOp::Eq, RefusedKind::Cast, *span, &scope);
                self.push_children(node, &env, &scope);
            }
            Node::FieldAccess {
                receiver,
                field,
                span,
            } if field == "length" && self.decls.classify(receiver, &env) == Class::Str => {
                self.refuse(BinOp::Eq, RefusedKind::Member, *span, &scope);
                self.push_children(node, &env, &scope);
            }
            Node::Call {
                callee, args, span, ..
            } => {
                self.decls.note_address(callee, args);
                if let Some((name, code)) = self.decls.refusing_project_fn(callee, &env) {
                    self.refused.push(Refused {
                        op: BinOp::Eq,
                        kind: RefusedKind::Callee(code),
                        span: *span,
                        function: Some(name.to_string()),
                        what: String::new(),
                    });
                }
                self.push_children(node, &env, &scope);
            }
            Node::MethodCall {
                receiver, method, ..
            } => {
                if let Some(passes) = self.decls.string_method(receiver, method, &env) {
                    let at = node as *const Node as usize;
                    self.methods.insert(self.ordinals.methods[&at], passes);
                }
                self.push_children(node, &env, &scope);
            }
            _ => self.push_children(node, &env, &scope),
        }
    }

    fn refuse(&mut self, op: BinOp, kind: RefusedKind, span: Span, scope: &Scope<'a>) {
        let function = scope.owner.map(str::to_string);
        self.refused.push(Refused {
            op,
            kind,
            span,
            function,
            what: String::new(),
        });
    }

    /// Walk a function body with its parameters bound.
    fn enter_fn(&mut self, fd: &'a FnDefData) {
        let fn_env = self.decls.fn_env(fd);
        self.decls.record_tail_flow(fd, &fn_env, &mut self.flows);
        let owner = Some(super::facts::fn_key(&fd.name));
        self.decls.own_misplaced(owner);
        for held in float_words(fd) {
            if let Node::Let { name, .. } = held {
                self.words.insert(site(name));
            }
        }
        self.push_stmts(&fd.body, fn_env, owner);
    }

    fn loop_body(
        &mut self,
        body: &'a [Node],
        var: &String,
        (fact, says): (Fact, Option<Fact>),
        env: &Env,
        scope: &Rc<Scope<'a>>,
    ) {
        let mut body_env = env.clone();
        self.decls.bind_site(&mut body_env, var, fact, false, says);
        self.push_block(body, body_env, scope);
    }

    fn push_children(&mut self, node: &'a Node, env: &Env, scope: &Rc<Scope<'a>>) {
        let children = super::super::closures::node_children_ref(node);
        for child in children.into_iter().rev() {
            self.push_node(child, env.clone(), scope);
        }
    }
}
