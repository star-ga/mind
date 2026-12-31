// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The call of a method of a map or a set: one function of the runtime, by the table of
//! `map_methods`.

use super::map_methods::{self, Gives};
use super::{
    LoweringContext, MAP_SENTINEL, MAP_STR_SENTINEL, SET_SENTINEL, SET_STR_SENTINEL,
    collection_sentinel_for_ty, lower_entry,
};
use crate::ast::{Node, Span, TypeAnn};
use crate::eval::struct_resolver::release_0108;
use crate::ir::{IRModule, Instr, ValueId};

const UNTYPED: &str = "method of a map or a set whose type is not known (bind the value to a name \
                       with a written type: `let m: map<K, V> = ..`)";

/// Lower `receiver.method(args)` when `sentinel` gives a map or a set for the receiver. `None`:
/// it is another method.
pub(super) fn lower(
    (receiver, method, args, span): (&Node, &str, &[Node], Span),
    sentinel: Option<&'static str>,
    ir: &mut IRModule,
    context: &mut LoweringContext,
    lower: impl Fn(&Node, &mut IRModule, &mut LoweringContext) -> ValueId,
) -> Option<ValueId> {
    // The integer pass writes the type beside each receiver that it knows.
    let whole = receiver;
    let (receiver, of, typed) = match receiver {
        Node::As { expr, ty, .. } if matches!(ty, TypeAnn::Generic { .. }) => {
            (&**expr, collection_sentinel_for_ty(ty), Some(ty))
        }
        _ => (receiver, sentinel, None),
    };
    let (typed, plain) = (typed.is_some(), typed.is_none_or(release_0108::is_plain));
    let (kind, text) = match of? {
        MAP_SENTINEL => ("map", false),
        MAP_STR_SENTINEL => ("map", true),
        SET_SENTINEL => ("set", false),
        SET_STR_SENTINEL => ("set", true),
        _ => return None,
    };
    let found = map_methods::method(kind, method)?;
    if found.added && !typed && map_methods::is_own(kind, method, args.len()) {
        return None;
    }
    if release_0108::is_on() && (found.added && !plain || release_0108::is_unseen(whole)) {
        lower_entry::refuse(context, UNTYPED, span);
        return Some(ir.fresh());
    }
    // An insert and a count need the kind of the keys only.
    let free = !found.added && matches!(found.gives, Gives::Number | Gives::Same);
    if !typed && !free {
        lower_entry::refuse(context, UNTYPED, span);
        return Some(ir.fresh());
    }
    // A method that reads takes a surplus argument with a warning, but a function of the program with
    // that number of arguments is meant first. Any other number is no method of a set.
    let reads = matches!(found.gives, Gives::Number) && args.len() > found.takes.len();
    let read = reads && !map_methods::is_own(kind, method, args.len());
    if kind == "set" && args.len() != found.takes.len() && !read {
        return None;
    }
    let mut given = vec![lower(receiver, ir, context)];
    given.extend(args.iter().map(|arg| lower(arg, ir, context)));
    given.truncate(found.takes.len() + 1);
    let function = found.function(text);
    if kind == "set" && function.starts_with("map_insert") {
        // A set is a map with the value 1.
        let one = ir.fresh();
        ir.instrs.push(Instr::ConstI64(one, 1));
        given.push(one);
    }
    let dst = ir.fresh();
    ir.instrs.push(Instr::legacy_call(dst, function, given));
    Some(dst)
}
