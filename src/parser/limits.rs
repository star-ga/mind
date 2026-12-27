//! Parser limits that keep a later pass off the stack's edge (nesting depth and tree
//! height, both `E1108`), the fixed stack of the compile thread that holds them and the
//! memo that stops the `tensor.*` call retry from doubling per level. A MIND parser replaces them.

use super::{P, ParseError};
use crate::ast::Node;

/// Deepest nesting accepted: 256 levels, one per open form (R-DEPTH, docs/errors.md).
/// The deepest source in `std/`, `examples/` and `tests/` is 74.
const MAX_PARSE_DEPTH: usize = 256;
/// Frames that are no level: the item that holds the source, and the leaf at the bottom
/// (a name or a literal). A form that opens on the last frame would be level 257.
const NON_LEVEL_FRAMES: usize = 2;
/// Highest path through the tree the parser accepts: one unit per binary operator (two per
/// `&&` and `||`), cast, second and later trailer or `match` arm (its index, as lowering nests
/// the arms into an `else` chain); an open level costs none. The Pratt and trailer loops build
/// left-deep trees without recursing, so `MAX_PARSE_DEPTH` never sees a long chain.
const MAX_HEIGHT: usize = 200;
/// Stack of the one compile thread of `mindc` and `mind`: twice the measured need of 256 levels and 200 links.
pub const COMPILE_STACK: usize = (if cfg!(debug_assertions) { 256 } else { 16 }) << 20;
/// Cause code of both refusals: the spec catalog row "Nesting too deep".
pub(super) const PARSE_DEPTH_EXCEEDED: &str = "E1108";

/// Run `f`, the whole compile of a binary, on one thread with `COMPILE_STACK`, so no
/// limit depends on the host stack (2026-12-05; the pure-MIND parser replaces it).
pub fn on_compile_stack(f: fn()) {
    let t = std::thread::Builder::new()
        .name("main".into())
        .stack_size(COMPILE_STACK)
        .spawn(f);
    if let Err(payload) = t.expect("failed to start the compile thread").join() {
        std::panic::resume_unwind(payload);
    }
}

impl<'a> P<'a> {
    /// Run one recursive production `f` one level deeper, refusing at the limit.
    pub(super) fn nest<T>(
        &mut self,
        f: fn(&mut Self) -> Result<T, ParseError>,
    ) -> Result<T, ParseError> {
        self.room()?;
        self.depth += 1;
        let r = self.sub(f);
        self.depth -= 1;
        r
    }

    /// Refuse a new frame, or a form that opens on the last frame, at the limit.
    pub(super) fn room(&self) -> Result<(), ParseError> {
        if self.depth < MAX_PARSE_DEPTH + NON_LEVEL_FRAMES {
            return Ok(());
        }
        Err(self.refuse(format!(
            "nesting is deeper than the parser limit of {MAX_PARSE_DEPTH}"
        )))
    }

    /// Run `f` for an `if`, closure or `region` value with no atom frame: its block is the level.
    pub(super) fn blocked<T>(&mut self, f: fn(&mut Self) -> T) -> T {
        self.depth -= 1;
        let r = f(self);
        self.depth += 1;
        r
    }

    /// Refuse a `(`, `[` or `{` at the cursor that opens a form on the last frame.
    pub(super) fn opens(&self, ch: u8) -> Result<(), ParseError> {
        let form = self.at(ch) && matches!(ch, b'(' | b'[' | b'{');
        if form { self.room() } else { Ok(()) }
    }

    /// The `E1108` refusal at the cursor.
    fn refuse(&self, message: String) -> ParseError {
        let mut e = self.err(message);
        e.cause_code = Some(PARSE_DEPTH_EXCEEDED);
        e
    }

    /// Run `f` on a fresh height, then keep the larger: siblings never stack.
    pub(super) fn sub<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let (r, inner) = self.measured(f);
        self.height = self.height.max(inner);
        r
    }

    /// Run `f` on a fresh height; return it beside the result. The outer height stays.
    pub(super) fn measured<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> (T, usize) {
        let outer = std::mem::take(&mut self.height);
        let r = f(self);
        (r, std::mem::replace(&mut self.height, outer))
    }

    /// Put one node on top of the subtree parsed so far, refusing at the limit.
    pub(super) fn bump(&mut self) -> Result<(), ParseError> {
        self.reach(self.height + 1)
    }

    /// Raise the height to at least `height`, refusing at the limit.
    pub(super) fn reach(&mut self, height: usize) -> Result<(), ParseError> {
        self.height = self.height.max(height);
        if self.height > MAX_HEIGHT {
            return Err(self.refuse(format!(
                "expression is taller than the parser limit of {MAX_HEIGHT}"
            )));
        }
        Ok(())
    }

    /// Parse a `tensor.*` call by its dedicated form, else as a generic call. A
    /// depth refusal ends the parse. A form that failed once is not tried again at
    /// that offset, so nested calls with one bad argument cost O(n^2), not O(2^n).
    pub(super) fn tensor_or_call(
        &mut self,
        name: &str,
        start: usize,
        form: fn(&mut Self, usize) -> Result<Node, ParseError>,
    ) -> Result<Node, ParseError> {
        let saved = self.pos;
        if !self.form_failed.contains(&start) {
            match self.ungrouped(|p| form(p, start)) {
                Err(e) if e.cause_code == Some(PARSE_DEPTH_EXCEEDED) => return Err(e),
                Err(_) => {
                    self.form_failed.insert(start);
                }
                ok => return ok,
            }
        }
        self.pos = saved;
        self.parse_generic_call(name.into(), start)
    }

    /// The offset after the `>` that pairs with the `<` at `open`, or `None` when none does. The
    /// first call pairs all of them in one pass, so a file with many `set<` is not read for each.
    pub(super) fn angle_end(&mut self, open: usize) -> Option<usize> {
        let b = self.b;
        let angles = self.angles.get_or_insert_with(|| angle_pairs(b));
        let at = angles.binary_search_by_key(&open, |pair| pair.0).ok()?;
        Some(angles[at].1).filter(|&end| end != 0)
    }
}

/// Each `<` of `b` in source order, with the offset after its `>`, or 0 when none closes it.
fn angle_pairs(b: &[u8]) -> Vec<(usize, usize)> {
    const PART: usize = 256;
    let (mut pairs, mut open) = (Vec::new(), Vec::new());
    // Most parts of a text have no bracket, and `contains` passes over such a part at once.
    let parts = b.chunks(PART).enumerate();
    for (n, part) in parts.filter(|(_, part)| part.contains(&b'<') || part.contains(&b'>')) {
        for (i, c) in part.iter().enumerate() {
            let at = n * PART + i;
            match c {
                b'<' => {
                    open.push(pairs.len());
                    pairs.push((at, 0));
                }
                b'>' => {
                    if let Some(last) = open.pop() {
                        pairs[last].1 = at + 1;
                    }
                }
                _ => {}
            }
        }
    }
    pairs
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "at offset {}: {}", self.offset, self.message)
    }
}
