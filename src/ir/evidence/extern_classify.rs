//! The call-site rule of the evidence label: whose code a call reaches, and what it reads.

use std::collections::BTreeSet;

use super::ScopeConsts;
use crate::intrinsics::{Det, intrinsic_determinism};
use crate::ir::ValueId;

/// True when the evidence must say `nondeterministic` for a call: code the module does
/// not hold runs, and nothing in the module can witness what it does. Two-valued by
/// specification (RFC 0019 §3.3: decline to attest = `nondeterministic`).
///
/// `deferred:` a third verdict `Unknown`. It needs, in order: an amendment of RFC 0019
/// §3.3; an answer for std, which declares 484 `extern "C"` symbols (a bare `Unknown`
/// makes every std-using artifact unattestable); and a determinism contract on
/// `ExternFnDecl` carried INTO mic@3, inside the trace_hash preimage — a contract that
/// stops at the AST, as `ast::ExternFn::is_unsafe` does, is worthless.
///
/// A name on the pure list counts only when the call reaches OUR code. A name that the
/// program declares `extern` is code of the program, whatever the name is and with or
/// without a `bind` clause. A row of `Det::Open` is not ours to vouch for either.
/// The one exception is `__mind_argv(i)` with `i` proven below
/// `__mind_argc()`: `i` is the constant 0 (`argv[0]` is the first argument or the
/// null terminator) and no loop carries it, because a loop body names a variable by
/// its start id. A constant below 0 counts too: the call ends the program before it
/// reads an argument (`std_bounds_stop` in std.arena), so it has no result to vary.
pub(super) fn call_is_unclassified(
    name: &str,
    args: &[ValueId],
    externs: &BTreeSet<String>,
    consts: &ScopeConsts,
) -> bool {
    let tail = name.rsplit(['.', ':']).next().unwrap_or(name);
    let fixed = |i: &ValueId| {
        consts.provable(*i).is_some_and(|slot| slot <= 0) && !consts.carried.contains(i)
    };
    let ours = match intrinsic_determinism(tail) {
        Some(Det::Pure) | None => true,
        Some(Det::Open) => tail == "__mind_argv" && args.first().is_some_and(fixed),
        Some(Det::World) => false,
    };
    !ours || externs.contains(name)
}

/// A call whose result says how much a write took: less than asked for on a full disk,
/// an error on a closed descriptor. The effect stays pure; a result that is read does not.
pub(crate) fn is_write(name: &str) -> bool {
    let tail = name.rsplit(['.', ':']).next().unwrap_or(name);
    // The walk to the called bodies names a function of a project module `<module>/<name>` too.
    let tail = name.strip_prefix("std.io/").unwrap_or(tail);
    ["__mind_write", "print_bytes", "eprint_bytes", "file_write"].contains(&tail)
}
