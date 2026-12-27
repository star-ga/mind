// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The constructions of a variant: the number of values and the named fields.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use std::collections::BTreeSet;

use super::{BUILT_IN, Pass};
use crate::ast::{Node, Pattern, Span};

/// `v1, v2, ..`, one for each value of a variant.
pub(super) fn values(count: usize) -> String {
    let all: Vec<String> = (1..=count).map(|i| format!("v{i}")).collect();
    all.join(", ")
}

impl Pass<'_, '_, '_> {
    /// A call of `E::V` or of a bare variant.
    pub(super) fn call(&mut self, callee: &str, args: &[Node], span: Span) {
        let given = args.len();
        if callee.contains(['.', ':']) {
            return self.variant_call(callee, args, span);
        }
        if self.names.imports || self.names.fns.contains(callee) {
            return;
        }
        let enums = self.enums;
        let mut own: Vec<(&str, usize)> = enums
            .local
            .iter()
            .filter(|owner| !owner.contains("::"))
            .filter_map(|owner| Some((owner.as_str(), enums.variants(owner)?.get(callee)?.0)))
            .collect();
        // Several enums: the check of the types reports the name at its place (E2002).
        if own.len() > 1 {
            return;
        }
        let built_in = BUILT_IN
            .iter()
            .filter(|(e, v, _)| *v == callee && !enums.types.contains(*e));
        own.extend(built_in.map(|&(e, _, count)| (e, count)));
        if let (Some((owner, _)), false) = (own.first(), given == 0) {
            self.named(&format!("{owner}::{callee}"), &[], args);
        }
        if let Some(&(owner, count)) = own
            .first()
            .filter(|_| own.iter().all(|(_, count)| *count != given))
            // Asked last, since it reads the std sources: such a function is what the call means.
            .filter(|_| !crate::type_checker::resolve::is_fn_without_import(callee))
        {
            self.count(&format!("{owner}::{callee}"), count, given, span);
        }
    }

    pub(super) fn variant_call(&mut self, spelled: &str, args: &[Node], span: Span) {
        let Some((owner, variant)) = self.resolve(spelled) else {
            return;
        };
        // An unknown name can be a function of an `impl` block.
        let shape = self
            .enums
            .variants(&owner)
            .and_then(|all| all.get(&variant));
        let Some((count, fields)) = shape else {
            return;
        };
        let key = format!("{owner}::{variant}");
        if *count != args.len() {
            self.count(&key, *count, args.len(), span);
        } else {
            self.named(&key, fields, args);
        }
    }

    /// The names of the arguments of a variant: its fields, in their order, where it has names.
    fn named(&mut self, key: &str, fields: &[String], args: &[Node]) {
        use crate::parser::lost::named::{first_name, message, misnamed, no_names};
        let given = &self.names.arguments;
        let Some((first, name)) = first_name(self.src, given, args) else {
            return;
        };
        let fields: Vec<&str> = fields.iter().map(String::as_str).collect();
        let (at, said) = match misnamed(self.src, given, args, &fields) {
            Some((at, name, field)) => (at, message(name, field)),
            None if fields.is_empty() => (first, no_names(name, key)),
            None => return,
        };
        self.refuse(args[at].span(), "E1107", said);
    }

    fn count(&mut self, key: &str, count: usize, given: usize, span: Span) {
        let form = match count {
            0 => key.to_string(),
            _ => format!("{key}({})", values(count)),
        };
        let message = format!("`{key}` takes {count} value(s), {given} given; write `{form}`");
        self.refuse(span, "E2007", message);
    }

    /// `None { }` is `None`, as in a value, unless the file declares that name itself.
    pub(super) fn braced_none(&self, pattern: &mut Pattern) {
        let empty = matches!(pattern, Pattern::EnumStruct { path, fields }
            if path == "None" && fields.is_empty());
        if empty && !self.enums.types.contains("None") {
            *pattern = Pattern::Ident("None".to_string());
        }
    }

    /// The literal of a variant with named fields names each of them once.
    pub(super) fn literal(&mut self, name: &str, given: &[&str], span: Span) {
        let Some((owner, variant)) = self.resolve(name) else {
            return;
        };
        let shape = self
            .enums
            .variants(&owner)
            .and_then(|all| all.get(&variant));
        let Some((_, own)) = shape.filter(|(_, own)| !own.is_empty()) else {
            return;
        };
        let missing = own.iter().filter(|f| !given.contains(&f.as_str()));
        let missing: Vec<&str> = missing.map(String::as_str).collect();
        let mut seen = BTreeSet::new();
        let twice = given.iter().find(|f| !seen.insert(**f));
        let unknown = given.iter().find(|f| !own.iter().any(|o| o == *f));
        let wrong = if let Some(field) = unknown {
            format!("has no field `{field}`")
        } else if let Some(field) = twice {
            format!("names the field `{field}` twice")
        } else if !missing.is_empty() {
            format!("misses the field(s) {}", missing.join(", "))
        } else {
            return;
        };
        let message = format!(
            "this literal of `{owner}::{variant}` {wrong}; write `{owner}::{variant} {{ {} }}` with \
             a value for each field",
            own.join(", ")
        );
        self.refuse(span, "E2005", message);
    }
}
