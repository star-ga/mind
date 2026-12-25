// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `const S = { a };` of the file, without a written type.

use super::Walk;
use super::names::NAMED;
use super::types::{Kind, Want};
use super::uses::Found;
use crate::ast::Node;

/// Is `item` a constant without a type, or does it hold one?
pub(super) fn has_constant(item: &Node) -> bool {
    match item {
        Node::Const { ty, .. } => ty.is_none(),
        Node::Block { stmts, .. } => stmts.iter().any(has_constant),
        _ => false,
    }
}

impl Walk<'_> {
    /// `const name = { a };` of the file has no written type: what do the functions take it as?
    /// Another file can read it too, so it is refused where no use here tells.
    pub(super) fn constant(&mut self, name: &str, value: &mut Node) -> Want {
        if !self.gives_one(value) {
            self.node(value, &Want::Value);
            return self.type_of(value);
        }
        let file = std::mem::take(&mut self.file);
        let own = |item: &&Node| !matches!(item, Node::Const { name: own, .. } if own == name);
        let items: Vec<&Node> = file.iter().filter(own).collect();
        // The constants that take the value over stand in any order.
        let mut names = vec![name.to_string()];
        let mut known = 0;
        while known < names.len() {
            known = names.len();
            let all = items.iter().filter(|n| matches!(n, Node::Const { .. }));
            all.for_each(|item| NAMED.hand_on(&mut names, item));
        }
        self.locals.push((name.to_string(), Want::Unknown));
        let mut found = Found::new(self.is_number(value), names.clone());
        self.uses(&names, &items, &mut found);
        self.locals.pop();
        self.file = file;
        let used = match found.wants.is_empty() {
            true => Want::Unknown,
            false => self.used(&found),
        };
        self.node(value, &used);
        match self.types.kind(&used) {
            Kind::Set => used,
            _ => self.type_of(value),
        }
    }
}
