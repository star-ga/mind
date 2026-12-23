"""The two source rules of lockstep_lint.py that are not about a walker family, each with planted controls.

Header after push: a String header read of a name after a push from the same name.
Walk table: nw_row of nb_walk.mind says which words of a node hold nodes. The shared walk goes only there, so a kind
with no row, or with a row that misses a child, hides a write or a loop exit from each question. This rule reads the
kinds from nb_ast.mind and the children from the node constructors of the parser, and compares them with the rows.
"""
from __future__ import annotations

import os
import re

FN_RE = re.compile(r"^(?:pub )?fn ([A-Za-z0-9_]+)\(")


def load(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read().split("\n")


def function_table(lines):
    """Return [(name, start_idx, end_idx)] using next-fn-start as the robust boundary.

    MIND has no nested fns, so the line before the next `fn` def ends the body. This is
    immune to braces embedded in strings/comments (brace-tracking is not)."""
    starts = [(i, m.group(1)) for i, l in enumerate(lines) for m in [FN_RE.match(l)] if m]
    out = []
    for idx, (s, name) in enumerate(starts):
        e = starts[idx + 1][0] - 1 if idx + 1 < len(starts) else len(lines) - 1
        out.append((name, s, e))
    return out


def strip_code(line):
    """Blank out // comments and "..." string contents so brace-counting is reliable
    (both comments and string literals in this file contain stray { } braces)."""
    out = []
    i, in_str, esc = 0, False, False
    while i < len(line):
        c = line[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            i += 1
            continue
        if c == "/" and i + 1 < len(line) and line[i + 1] == "/":
            break  # rest of line is a comment
        out.append(c)
        i += 1
    return "".join(out)


# Header-read rule: a String header field read (string_addr/cap/len or .addr/.cap/.len) of a
# name AFTER `let y: String = string_push_*(name, ..)` in the same fn. Under an in-place
# container form the old name sees the new header, so the read must come before the push.
PUSH_RE = re.compile(r"let (\w+)\s*:\s*String\s*=\s*string_push_\w*\((\w+)\s*,")


def header_reads_after_push(lines, fns):
    """Return [(fn, push_line, read_line)] (1-based) for every such read."""
    hits = []
    for name, s, e in fns:
        for i in range(s, e + 1):
            m = PUSH_RE.search(strip_code(lines[i]))
            if not m or m.group(1) == m.group(2):
                continue
            v = re.escape(m.group(2))
            read = re.compile(r"\bstring_(?:addr|cap|len)\(" + v + r"\)|\b" + v + r"\.(?:addr|cap|len)\b")
            hits += [(name, i + 1, j + 1) for j in range(i + 1, e + 1) if read.search(strip_code(lines[j]))]
    return hits


# Planted control of the header-after-push rule, run on every invocation: (fn body, expected hits).
_HDR_PLANTS = (
    ("let w: String = string_push_str(v, c);\nlet a: i64 = string_addr(v);", 1),
    ("let w: String = string_push_byte(v, 7);\nlet a: i64 = string_cap(v);", 1),
    ("let w: String = string_push_str(v, c);\nlet a: i64 = string_len(v);", 1),
    ("let w: String = string_push_str(v, c);\nlet a: i64 = v.addr + v.cap;\nlet b: i64 = v.len;", 2),
    ("let a: i64 = string_addr(v);\nlet w: String = string_push_str(v, c);", 0),
    ("let v: String = string_push_str(v, c);\nlet a: i64 = string_addr(v);", 0),
    ("let w: String = string_push_str(v, c);\nlet a: i64 = string_addr(w);", 0),
)


def header_rule_rc(lines, rc, out=print):
    """Report the header-after-push verdict of lines through out; return 1 on a hit, else rc."""
    hits = header_reads_after_push(lines, function_table(lines))
    for fn, a, b in hits:
        out(f"FAIL header-after-push: {fn}: L{b} reads the header of the name pushed at L{a}")
    if not hits:
        out("PASS header-after-push: no String header read after a push from the same name")
    return 1 if hits else rc


def header_rule_selftest():
    """0 when every plant gives its expected hit count and the exit code follows the hits; else 1."""
    bad = []
    for i, (body, want) in enumerate(_HDR_PLANTS):
        lines = (f"fn plant{i}(v: String, c: String) -> i64 {{\n" + body + "\n0\n}\nfn tail() -> i64 {\n"
                 "let a: i64 = string_addr(v);\n0\n}").split("\n")
        got = len(header_reads_after_push(lines, function_table(lines)))
        if got != want:
            bad.append(f"plant{i}: {got} hits, want {want}")
    hit = ["fn p() -> i64 {", "let w: String = string_push_str(v, c);", "string_cap(v)", "}"]
    clean = ["fn p() -> i64 {", "string_cap(v)", "}"]
    for name, lines, rc, want in (("hit", hit, 0, 1), ("clean", clean, 0, 0), ("clean rc 1", clean, 1, 1)):
        if header_rule_rc(lines, rc, out=lambda _msg: None) != want:
            bad.append(f"exit code of the {name} plant is not {want}")
    for b in bad:
        print(f"FAIL header-after-push self-check: {b}")
    if not bad:
        print(f"PASS header-after-push self-check: {len(_HDR_PLANTS) + 3} planted controls")
    return 1 if bad else 0


# ===== The walk table =====
KIND_RE = re.compile(r"pub fn ast_(\w+)\(\) -> i64 \{\n    (\d+)\n\}")
ROW_RE = re.compile(r"if k == ast_(\w+)\(\) \{\s*return (\d+);")
STORE_RE = re.compile(r"__mind_store_i64\(n \+ (\d+), (.+)\);")
# The files that make nodes with their words. Each other maker calls a constructor of these.
MAKERS = ("nb_parse_node.mind", "nb_parse_result.mind", "nb_parse_payload.mind")
# A constructor parameter that is no node: a span end, a length, a width, an index or a flag.
PLAIN_RE = re.compile(r"\d+|\w*(lo|hi|len|count|width|word|op|has_pay)")
# How a list hangs on its node, by the constructor parameter that holds its address.
LISTS = {(24, "stmts_addr"): 8, (24, "items_addr"): 8, (32, "args_vec_addr"): 16, (32, "elems_addr"): 16,
         (32, "fields_addr"): 32, (32, "params_addr"): 64}
# Numbers of nb_ast.mind that are no node kind: the annotation word of a fn with no result type.
NO_KIND = {"no_result"}
# Kinds with a literal value or no word at all, made by ast_new_leaf.
LEAVES = {"int_lit", "ident", "float_lit", "str_lit", "break", "continue", "struct_def", "unsupported"}


def made_rows(texts):
    """{kind: row} from the constructors: the words at +24, +32, +40 that hold a node or a list of nodes."""
    rows = dict.fromkeys(LEAVES, 0)
    for text in texts:
        for fn in re.split(r"^(?=pub fn )", text, flags=re.M):
            stores = {int(o): v for o, v in STORE_RE.findall(fn)}
            kind = re.fullmatch(r"ast_(\w+)\(\)", stores.get(0, ""))
            if not kind or kind.group(1) in LEAVES:
                continue
            row = 0
            for bit, off in ((1, 24), (2, 32), (4, 40)):
                value = stores.get(off, "0")
                if (off, value) in LISTS:
                    row += LISTS[off, value]
                elif value.startswith("ent_syn_node(") or not PLAIN_RE.fullmatch(value):
                    row += bit
            rows[kind.group(1)] = row
    return rows


def walk_table_gaps(ast_text, walk_text, maker_texts):
    """The faults of the table: a kind with no row, a row of no kind, a row that differs from the constructor."""
    kinds = {k for k, _ in KIND_RE.findall(ast_text)} - NO_KIND
    rows = {k: int(r) for k, r in ROW_RE.findall(walk_text[walk_text.index("pub fn nw_row("):walk_text.index("pub fn nw_keeps(")])}
    made = made_rows(maker_texts)
    out = [f"ast_{k} has no row" for k in sorted(kinds - rows.keys())]
    out += [f"the row of ast_{k} names no kind" for k in sorted(rows.keys() - kinds)]
    out += [f"ast_{k} has no constructor that this rule can read" for k in sorted(kinds - made.keys())]
    out += [f"ast_{k} has the row {rows[k]}, its constructor makes {made[k]}" for k in sorted(kinds & rows.keys() & made.keys())
            if rows[k] != made[k]]
    return out if kinds else ["no node kinds read"]


def walk_table_texts(folder):
    names = ("nb_ast.mind", "nb_walk.mind") + MAKERS
    texts = [open(os.path.join(folder, n), encoding="utf-8").read() for n in names]
    return texts[0], texts[1], texts[2:]


def walk_table_rc(folder, rc):
    """Report the verdict of the table in folder; return 1 on a gap, else rc. A folder with no table has no rule."""
    if not os.path.exists(os.path.join(folder, "nb_walk.mind")):
        print("walk table: no nb_walk.mind beside the file")
        return rc
    gaps = walk_table_gaps(*walk_table_texts(folder))
    for g in gaps:
        print(f"FAIL walk table: {g}")
    if not gaps:
        print("PASS walk table: each node kind has the row that its constructor makes")
    return 1 if gaps else rc


def walk_table_selftest(folder):
    """0 when each planted fault gives a gap that names its kind; else 1."""
    ast_text, walk_text, makers = walk_table_texts(folder)
    new_kind = ast_text + "\npub fn ast_planted() -> i64 {\n    99\n}\n"
    plants = (("a new kind", (new_kind, walk_text, makers), "ast_planted has no row"),
              ("a lost row", (ast_text, walk_text.replace("k == ast_index_assign()", "k == 0 - 7"), makers), "ast_index_assign has no row"),
              ("a lost child", (ast_text, re.sub(r"(k == ast_if\(\) \{\s*return) 7", r"\1 6", walk_text), makers), "ast_if has the row 6"),
              ("a lost list", (ast_text, re.sub(r"(k == ast_call\(\) \{\s*return) 17", r"\1 1", walk_text), makers), "ast_call has the row 1"),
              ("a new child", (ast_text, walk_text, [t.replace("__mind_store_i64(n + 40, 0);", "__mind_store_i64(n + 40, extra);") for t in makers]),
               "ast_while has the row 3, its constructor makes 7"))
    bad = [name for name, args, want in plants if not any(g.startswith(want) for g in walk_table_gaps(*args))]
    if walk_table_gaps(ast_text + "\npub fn ast_no_result() -> i64 {\n    1\n}\n", walk_text, makers) != walk_table_gaps(ast_text, walk_text, makers):
        bad.append("an annotation word")
    for b in bad:
        print(f"FAIL walk table self-check: {b} gives a wrong verdict")
    if not bad:
        print(f"PASS walk table self-check: {len(plants) + 1} planted controls")
    return 1 if bad else 0
