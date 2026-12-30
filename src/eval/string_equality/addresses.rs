// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A text, a list, a map or a set where a number is written: it runs as an address.

use super::RefusedKind;
use super::borders::{is_text, refused};
use super::elements::bare;
use super::facts::{Class, Decls, Env, Fact, fact_class};
use super::kinds::{Aside, Num};
use crate::ast::{Literal, Module, Node, Span};
use crate::eval::string_record::std_method;
use crate::type_checker::nerve_walk;

/// A text and a record with the name of the text type: which of the two the name means is not
/// decided here. A text and a value of the type `bytes` are one record of std.
pub(super) fn may_be_text(a: &Fact, b: &Fact) -> bool {
    let named = |fact: &Fact| match fact {
        Fact::Record(name) => matches!(bare(name), "String" | "string"),
        Fact::Elems(of, Aside(true)) => **of == Fact::Never,
        _ => false,
    };
    matches!(a, Fact::Str(_)) && named(b) || matches!(b, Fact::Str(_)) && named(a)
}

/// How a message names a value with `fact` that no number is, `None` where that is not known.
pub(super) fn held(fact: &Fact) -> Option<&'static str> {
    match fact {
        Fact::Map(..) => Some("a map"),
        // `bytes`, whose elements are not known here, has its rule in `type_checker::bytes_length`.
        Fact::Elems(element, _) if **element != Fact::Never => Some("an array"),
        fact if is_text(fact) => Some("a text"),
        _ => None,
    }
}

/// Does `module` load from an address or store at one itself? An address is meant there.
pub(crate) fn loads_memory(module: &Module) -> bool {
    let raw = |node: &Node| {
        matches!(node, Node::Call { callee, .. }
            if callee.starts_with("__mind_load") || callee.starts_with("__mind_store"))
    };
    let mut items = module.items.iter();
    items.any(|item| nerve_walk::any(item, &raw))
}

/// The values that `node` gives on its ways, itself where it has one way.
fn ends<'n>(node: &'n Node, found: &mut Vec<&'n Node>) {
    let mut last = |list: &'n [Node]| list.last().map_or((), |end| ends(end, found));
    match node {
        Node::Paren(inner, _) => ends(inner, found),
        Node::Block { stmts, .. } => last(stmts),
        Node::If {
            then_branch,
            else_branch: Some(other),
            ..
        } => {
            last(then_branch);
            last(other);
        }
        Node::Match { arms, .. } => arms.iter().for_each(|arm| ends(&arm.body, found)),
        node => found.push(node),
    }
}

impl Decls {
    /// Keeps the function of std `callee` its argument `at` as it is, whatever type it has? The
    /// element of a list or a map without a written type is one, and no number to calculate with.
    pub(super) fn keeps_any(
        &self,
        callee: &str,
        at: usize,
        args: &[&Node],
        facts: &[Fact],
        env: &Env,
    ) -> bool {
        let name = callee.rsplit('.').next().unwrap_or(callee);
        let judged = std_method::judged(name);
        let kept = judged.is_none_or(|all| all.get(at).is_none_or(Option::is_none));
        let of_numbers = match (&facts[0], at) {
            (Fact::Map(_, key), 1) => key.0.is_number(),
            (Fact::Map(of, _) | Fact::Elems(of, _) | Fact::Vec(of), _) => of.is_number(),
            _ => false,
        };
        kept && !(of_numbers && self.written_type(args[0], env).is_some())
    }

    /// [`Decls::misplace`] of a value with `fact` where `declared` stands. An `i64` holds the
    /// address, and `string_len(n)` reads it rightly there; a file that loads from addresses itself
    /// means it. Release 0.10 takes it for each integer and `bool`: a warning.
    pub(super) fn misplace_address(
        &self,
        found: (String, bool),
        (declared, fact): (&Fact, &Fact),
        span: Span,
    ) {
        let words = found.0.as_str();
        let float = matches!(declared.num(), Num::Float)
            || matches!(declared.num(), Num::Is(name) if name.starts_with('f'));
        // The bound of a range and an index have no declared type: an address is wrong there.
        let open = declared.is_number() && declared.num() == Num::Open;
        let integer = words.starts_with("a number") || words.starts_with("a `bool`");
        let holds = !float && !open && integer;
        let address = ["a text", "an array", "a map"]
            .iter()
            .any(|kind| words.ends_with(&format!("this is {kind}")));
        if held(fact).is_some() && self.loads() || address && holds {
            let text = words.ends_with("a text");
            self.report(refused(RefusedKind::ReadAs(text), span, found.0));
        } else {
            self.misplace(Some(found), span);
        }
    }

    /// The end of `value` that gives a text where another end gives a number.
    fn text_beside_number<'n>(&self, value: &'n Node, env: &Env) -> Option<&'n Node> {
        let mut found = Vec::new();
        ends(value, &mut found);
        let facts: Vec<Fact> = found.iter().map(|end| self.value_fact(end, env)).collect();
        let number = |fact: &Fact| fact.is_number() && fact_class(fact) == Class::NotStr;
        let text = facts.iter().position(is_text)?;
        facts.iter().any(number).then(|| found[text])
    }

    /// Refuse `value`, which gives a text on one way and a number on another one, where a number
    /// is declared.
    pub(super) fn fits_each_way(&self, declared: &Fact, fact: &Fact, value: &Node, env: &Env) {
        if !declared.is_number() || *fact != Fact::MaybeStr {
            return;
        }
        if let Some(text) = self.text_beside_number(value, env) {
            let what = "a number, and this is a text".to_string();
            self.misplace(Some((what, false)), text.span());
        }
    }

    /// Does `symbol` add a text to a `bytes` value, or to a name with a type that may hold one?
    pub(super) fn joins_texts(
        &self,
        symbol: &str,
        operands: [Option<&Node>; 2],
        facts: &[Option<Fact>; 2],
        env: &Env,
    ) -> bool {
        let named = |node: &Node| match node {
            Node::Lit(Literal::Ident(name), span) => self
                .local(name, *span, env)
                .and_then(|bound| bound.site)
                .is_some_and(|(_, declared)| declared),
            _ => false,
        };
        let text = |(node, fact): (&Option<&Node>, &Option<Fact>)| match fact {
            Some(Fact::Str(_)) => true,
            Some(Fact::Elems(of, Aside(true))) => **of == Fact::Never,
            Some(Fact::MaybeStr) => node.is_some_and(named),
            _ => false,
        };
        let known = facts.iter().flatten().any(|fact| *fact == Fact::STR);
        symbol == "+" && known && operands.iter().zip(facts).all(text)
    }

    /// Does `symbol` calculate with an operand that is a text on one way and a number on another?
    pub(super) fn text_on_a_way(
        &self,
        symbol: &str,
        operands: [Option<&Node>; 2],
        facts: &[Option<Fact>; 2],
        env: &Env,
    ) -> bool {
        let either = |(node, fact): (&Option<&Node>, &Option<Fact>)| {
            *fact == Some(Fact::MaybeStr)
                && node.is_some_and(|node| self.text_beside_number(node, env).is_some())
        };
        !matches!(symbol, "==" | "!=" | "!" | "&&" | "||") && operands.iter().zip(facts).any(either)
    }
}
