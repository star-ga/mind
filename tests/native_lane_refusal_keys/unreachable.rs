// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The refusal keys of the native lane that no source program reaches, with the reason.

/// Keys whose program an earlier check stops, with its code. Each one keeps its fixture. The last
/// part is a program that the check takes and the lane refuses with the key.
pub const EARLIER: &[(&str, &str, Option<&str>)] = &[
    ("lane.source.duplicate_parameter", "E2720", None),
    ("lane.source.loop_exit_scope", "E2401", None),
    (
        "lane.type.branch_mismatch",
        "E2001",
        Some("fn main() -> i64 { let c = 1; if c { 1 } else { 2.0 }\nreturn 0; }\n"),
    ),
];

/// Keys no source program reaches through `mindc build --backend native`: an
/// earlier refusal or a lowering invariant comes first, or the bridge's
/// lowering never produces the data the check reads. Each stays in
/// the source as defence in depth; the unit tests in the profile reach the IR
/// ones by editing lowered IR. A key moves to `ROWS` once a program reaches it.
pub const UNREACHABLE: &[(&str, &str)] = &[
    (
        "lane.call.changed_argument",
        "only a compiler with the nbrecs01 mark reaches it, the committed seeds predate the mark and refuse lane.type.named first; unit test a_change_whose_old_value_is_read_is_refused_in_main and the rows push_refused_*",
    ),
    (
        "lane.source.print_argument",
        "only a compiler with the nbprint1 mark reaches it, the committed seeds predate the mark and refuse lane.source.print first; profile unit test print_needs_the_print_mark_and_its_argument_contract",
    ),
    (
        "lane.source.print_collision",
        "only a compiler with the nbprint1 mark reaches it, the committed seeds predate the mark and refuse lane.source.print first; profile unit test print_needs_the_print_mark_and_its_argument_contract",
    ),
    (
        "lane.source.print_order",
        "only a compiler with the nbprint1 mark reaches it, the committed seeds predate the mark and refuse lane.source.print first; profile unit test print_needs_the_print_mark_and_its_argument_contract",
    ),
    (
        "lane.source.duplicate_parameter",
        "the parser refuses the second name first (E2720)",
    ),
    (
        "lane.source.loop_exit_scope",
        "the type check refuses a `break` or a `continue` outside of a loop first (E2401)",
    ),
    (
        "lane.type.branch_mismatch",
        "the type check asks for one type on each way of a value that code reads first (E2001)",
    ),
    (
        "lane.source.duplicate_function",
        "the bridge's ambiguity guard refuses a duplicate definition first (closure.duplicate_definition)",
    ),
    (
        "lane.ir.aggregate_metadata",
        "module value types come only from aggregates, which the source walker refuses",
    ),
    (
        "lane.ir.function_binding",
        "lowering emits one function per admitted top-level fn, with its declared parameters",
    ),
    (
        "lane.ir.loop_arity",
        "lowering builds a loop's live, init and exit lists from one list",
    ),
    (
        "lane.ir.loop_binding",
        "lowering carries each loop variable once and passes all of them at every exit",
    ),
    (
        "lane.ir.loop_exit_scope",
        "the type check refuses a break or continue outside a loop first (E2401)",
    ),
    (
        "lane.ir.nested_function",
        "lane.source.nested_function refuses a nested fn first",
    ),
    (
        "lane.ir.parameter_binding",
        "lowering binds parameters in declared order; the parser refuses duplicates (E2720)",
    ),
    (
        "lane.ir.semantic_type",
        "the bridge lowers without a canonical plan, so no function carries semantic-type metadata",
    ),
    (
        "lane.ir.ssa",
        "lowering of an admitted program is well-formed SSA; only a lowering defect reaches it",
    ),
    (
        "lane.ir.unsupported",
        "every construct lowering to these instructions refuses at the source first",
    ),
    (
        "lane.ir.untyped_value",
        "every value an admitted program's lowering reads is defined before use",
    ),
    (
        "lane.ir.array",
        "the IR walker admits ConstArray and ArrayLoad before its catch-all, so it never asks names.rs to name them",
    ),
    (
        "lane.ir.array_base",
        "the source walker admits a read only from a let-bound array literal, which lowers to the ConstArray the load reads",
    ),
    (
        "lane.ir.array_store",
        "an element store refuses at the source first (lane.source.index_store)",
    ),
    (
        "lane.ir.region",
        "a region block refuses at the source first (lane.source.region)",
    ),
    (
        "lane.ir.simd",
        "source lowering emits no vector instruction; only IR parsed from text carries one",
    ),
    (
        "lane.ir.sparse_attr",
        "source lowering emits no sparse attribute; only IR parsed from text carries one",
    ),
    (
        "lane.ir.tensor",
        "every tensor construct refuses at the source first (lane.type.tensor, lane.source.tensor)",
    ),
    (
        "lane.source.try",
        "`?` parses only in a function returning Result or Option, and that signature refuses first (lane.type.generic)",
    ),
    (
        "lane.source.unsupported",
        "names.rs names every construct the source walker's catch-all passes it; its fallback is defence in depth",
    ),
    (
        "lane.type.unsupported",
        "names.rs renames every annotation the scalar check refuses; its fallback names only types that check admits",
    ),
    (
        "lane.seed.unparsed",
        "every std seed module the bridge reads parses; the seed unit tests reach it with a module that does not",
    ),
    (
        "lane.seed.lowering",
        "a reached seed function is lowered only after the source walk admits it; only a lowering defect reaches it",
    ),
];
