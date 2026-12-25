// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Stores into a field: what a pointer stored there does to the record, and a field that a
//! value from outside the region replaces, which holds nothing of the region from then on.

use super::parts::{ALL, only_fields};
use super::{Scan, Var};
use crate::ast::{Literal, Node};

impl Scan<'_> {
    /// A pointer stored at `receiver.f` or `receiver[i]`: only a container made in
    /// the region may take it, and that container then holds a pointer itself.
    pub(super) fn store_into(&mut self, receiver: &Node) {
        let var = match receiver {
            Node::Lit(Literal::Ident(n), _) => self.resolve(n),
            _ => Var::Outer(String::new()),
        };
        if let Var::Local(id) = var {
            self.dirty.insert((id, ALL));
        }
        if matches!(var, Var::Local(_)) && !self.alias.contains(&var) {
            self.flow.insert(var);
        } else {
            self.leak = true;
        }
    }

    /// Note a statement of the region's own list, after it was judged. One that stands in a
    /// branch, a loop or a block replaces nothing: it may not run.
    pub(super) fn settle(&mut self, stmt: &Node) {
        match stmt {
            Node::Let { value, .. } if matches!(value.as_ref(), Node::StructLit { .. }) => {
                if let Some(&(_, id)) = self.scopes.last() {
                    self.records.insert(id);
                }
            }
            Node::FieldAssign {
                receiver,
                field,
                value,
                ..
            } => self.replace(receiver, field, value),
            _ => {}
        }
    }

    /// `record.field = from`: the field is settled when `record` is a record literal of the
    /// region that has no other name and no other store into this field, and `from` is a
    /// name from outside that holds nothing of the region.
    fn replace(&mut self, receiver: &Node, field: &str, value: &Node) {
        let (Node::Lit(Literal::Ident(record), _), Node::Lit(Literal::Ident(from), _)) =
            (receiver, value)
        else {
            return;
        };
        let (Var::Local(id), Var::Outer(_)) = (self.resolve(record), self.resolve(from)) else {
            return;
        };
        if !self.records.contains(&id) || self.ptr(value) {
            return;
        }
        let mut stores = 0;
        let only = self.body.iter().all(|s| {
            let mut count = |f: &str| stores += usize::from(f == field);
            only_fields(s, record, &mut count, &mut |_| false)
        });
        if only && stores == 1 {
            self.settled.insert((id, field.to_string()));
        }
    }

    /// `true` when `receiver.field` is read after the store that settled it.
    pub(super) fn is_settled(&self, receiver: &Node, field: &str) -> bool {
        let Node::Lit(Literal::Ident(name), _) = receiver else {
            return false;
        };
        let Var::Local(id) = self.resolve(name) else {
            return false;
        };
        self.settled.contains(&(id, field.to_string()))
    }
}
