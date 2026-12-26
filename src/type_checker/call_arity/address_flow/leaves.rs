// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Where a program gives a number out: `print`, the result of `main` or of a script, the exit
//! status and a text that is built from a number. An address of a literal that surely leaves on
//! the straight line of `main` is E2001. Any other one is a warning: the program is built as it
//! was.

use super::Flow;
use super::facts::Kind;
use super::values::{Handle, NEG, SUM, Val};
use crate::ast::{Node, Span};
use crate::diagnostics::VALUE_CHANGE_CODE;
use crate::type_checker::{SCALAR_INTO_STRUCT_CODE, TYPE_ERR_CODE};

impl<'a> Flow<'a> {
    /// The address of the text or record at `at` can leave the program; `sure`: on each way here.
    fn leaves(&mut self, at: Span, what: &str, sure: bool) {
        // On the straight line of `main`, also through the functions that it calls.
        let line = self.in_main || self.certain.contains(&at.start());
        let sure = sure && self.asides == 0 && line;
        let refused = |found: &(Span, String, &str)| found.2 == TYPE_ERR_CODE;
        if !sure && self.found.get(&at.start()).is_some_and(refused) {
            return;
        }
        let (message, code) = if sure {
            let message = format!(
                "type mismatch: expected a number, found {what}; the program would give out its \
                 address, which differs from run to run. Write the number, or give the value a \
                 type of its own"
            );
            (message, TYPE_ERR_CODE)
        } else {
            let message = format!(
                "{what} can leave the program as a number, and its address differs from run to \
                 run. Write the number, or give the value a type of its own"
            );
            (message, VALUE_CHANGE_CODE)
        };
        self.found.insert(at.start(), (at, message, code));
    }

    /// `val` is printed. An address as it is written is not looked at here: `print` reads it.
    pub(super) fn shown(&mut self, val: &Val<'a>) {
        let always = self.asides == 0;
        match val {
            Val::Address(at, what @ (SUM | NEG)) => self.leaves(*at, what, true),
            Val::Maybe(at) => self.leaves(*at, SUM, false),
            Val::Params(bits) if always => self.now.shown |= bits,
            Val::Made(bits, true) if always => self.now.made |= bits,
            Val::Params(bits) | Val::Made(bits, _) => self.now.some |= bits,
            _ => {}
        }
    }

    /// `val` is the result of the program or its exit status: no address is a number there.
    pub(super) fn handed_out(&mut self, val: &Val<'a>) {
        if let Some(at) = val.surely() {
            let what = match val {
                Val::Address(_, what) => *what,
                _ => SUM,
            };
            self.leaves(at, what, true);
        }
        let always = self.asides == 0;
        match val {
            Val::Maybe(at) => self.leaves(*at, SUM, false),
            Val::Params(bits) | Val::Made(bits, true) if always => self.now.made |= bits,
            Val::Params(bits) | Val::Made(bits, _) => self.now.some |= bits,
            _ => {}
        }
    }

    pub(super) fn on_one_way(&mut self, run: impl FnOnce(&mut Self)) {
        self.asides += 1;
        run(self);
        self.asides -= 1;
    }

    pub(super) fn print(&mut self, args: &'a [Node]) {
        for arg in args {
            let val = self.expr(arg);
            self.shown(&val);
        }
    }

    /// The calls that write their argument as `print` does, end the program with it, or put its
    /// digits into a text.
    pub(super) fn written(&mut self, callee: &str, args: &[Val<'a>]) {
        match callee {
            "println" | "eprint" | "eprintln" => args.iter().for_each(|val| self.shown(val)),
            "exit" | "_exit" => args.iter().for_each(|val| self.handed_out(val)),
            "string_push_i64" => {
                let number = args.iter().skip(1);
                number.for_each(|val| self.shown(&val.clone().kept()));
            }
            _ => {}
        }
    }

    /// `val` as the value of a place that is written with a type of `kind`.
    pub(super) fn place(&mut self, kind: Kind<'a>, val: Val<'a>) -> Val<'a> {
        match (kind, val) {
            (Kind::Number, Val::Handle(Handle { span, what, .. })) => Val::Address(span, what),
            (
                Kind::Number,
                val @ (Val::Address(..)
                | Val::Maybe(_)
                | Val::Params(_)
                | Val::Made(..)
                | Val::Summed(_)),
            ) => val,
            (Kind::Number, Val::Literal(_) | Val::Plain) => Val::Plain,
            (Kind::Number, _) => Val::Other,
            (Kind::Handle(to), Val::Literal(span)) => Val::Wrong(span, to.what),
            (Kind::Handle(_), val @ (Val::Handle(_) | Val::Wrong(..))) => val,
            (Kind::Handle(to), val) => {
                self.used(&val);
                Val::Handle(to)
            }
            (Kind::Open, val) => val,
        }
    }

    /// The program reads the address `val`.
    pub(super) fn read(&mut self, val: &Val<'a>) {
        if let Val::Handle(handle) = val {
            self.now.read |= handle.bit;
        }
        if let Val::Wrong(span, what) = val {
            let code = match *what {
                super::facts::RECORD => SCALAR_INTO_STRUCT_CODE,
                _ => TYPE_ERR_CODE,
            };
            let message = format!("type mismatch: expected {what}, found a number");
            self.found.insert(span.start(), (*span, message, code));
        }
        self.used(val);
    }

    /// `val` goes to a place where it is not followed.
    pub(super) fn used(&mut self, val: &Val<'a>) {
        if let Val::Params(bits) = val {
            self.now.used |= bits;
        }
    }
}
