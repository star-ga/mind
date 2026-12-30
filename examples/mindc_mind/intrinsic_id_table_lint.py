#!/usr/bin/env python3
"""Native intrinsic id table contract and bootstrap subset of the compiler files (pure text analysis).

The native emitter names each `__mind_*` intrinsic by a small integer id:
nb_intrinsic_id / nb_sys_intrinsic_id map a callee name to the id, and
nb_emit_intrinsic selects the machine code by `if kind == ID { .. }`. An id with
no arm falls through to the trailing `__mind_read` sequence (id 9).

Two lanes that each append ids from the same "next free" number merge as clean
text and still collide: one name then emits the other name's code, or an id
whose arm was displaced falls through to a read syscall. That happened once
(float bit intrinsics and the syscall block both claimed 20 and 21); git
reported no conflict. This lint makes that shape fail before anything is built:

  1. every id is returned for exactly ONE name across both mapping functions;
  2. every id except the fall-through id 9 has exactly ONE top-level
     `if kind == ID` arm in the dispatch function;
  3. every `if kind == ID` arm at any depth (below the stream-sentinel range
     >= 1008) names a mapped id.

Kinds 60..121 live in the compiler parts (COMPILER_COMPONENTS), so the lint reads the
composed unit (main.mind + parts): every part map `nb*_intrinsic_id` /
`nb*_sys_intrinsic_id` joins rule 1, its ids must lie in 60..121 (and main.mind's
outside it), and the top-level `if kind == ID` arms of the part `nb*_emit` /
`nb*_sys_emit` fns are the dispatch arms of those ids (rules 2 and 3).

The dispatch function is read out of main.mind, not hand-named: nb_emit_intrinsic,
or the function it forwards `(code, kind, ..)` to when it holds no arm itself (the
source-image context refactor moved every arm into nb_emit_intrinsic_ctx and left
nb_emit_intrinsic a one-line wrapper, after which this lint saw 0 arms for every
id). A dispatch arm is a statement of that function's body (4-space indent); the
nested `if ctx != 0` stream re-routes of ids 8 and 9 are not second arms.

Every run first mutates the text in memory (a duplicate id, a dropped arm, an orphan
arm, a duplicate id across two parts). Each mutant edits only the body of its own
function and must be rejected with the problem text that names its defect, so a lint
that cannot fail, or that rejects a mutant for another reason, is caught.

The same run also checks the BOOTSTRAP SUBSET of every compiler file (main.mind and
COMPILER_COMPONENTS): each form must be accepted by BOTH drivers of the compiler, the
native driver and its mic@3 twin (the nfn driver of mic3_flip_smoke.py). The twin
accepts a `||` / `&&` only as the ONE top-level operator of a `let` value, an
assignment or a tail expression (`let c: i64 = A || B;`, `c = A && B;`, `A || B`). It
refuses one in an `if` / `while` condition, in a `return`, in a call argument or
inside parentheses, and any chain of three or more terms; a refused fn makes the
twin return no module, and the whole-module flip goes red. Write `&&` as nested ifs
and `||` as repeated early exits. Planted lines (each refused form red, each
accepted form green) are checked on every run.

WORDS.md lists each kind, cell word and flag that parts share, with its owner; the same run compares it with the
sources and plants faults (word_problems). The codes of the terms of the proof have their owners there too (term_problems).
Each folder of testdata is named by a script (folder_problems).
"""
from __future__ import annotations

import ast
import collections
import io
import os
import pathlib
import re
import subprocess
import sys
import tarfile

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from _selfhost_sources import _REPO, COMPILER_COMPONENTS, MAIN, compiler_library  # noqa: E402

MAP_FNS = ("nb_intrinsic_id", "nb_sys_intrinsic_id")
EMIT_FN = "nb_emit_intrinsic"
FALLTHROUGH_ID = 9
PART_KINDS = range(60, 122)
PART_MAP = re.compile(r"^pub fn (nb[a-z]_(?:sys_)?intrinsic_id)\(", re.M)
PART_EMIT = re.compile(r"^pub fn (nb[a-z]_(?:sys_)?emit)\(", re.M)


def fn_body(src: str, name: str) -> str:
    start = src.find(f"pub fn {name}(")
    if start < 0:
        raise SystemExit(f"FAIL  {name} not found in the composed compiler unit")
    end = src.find("\n}\n", start)
    return src[start:end]


def dispatch_fn(src: str) -> tuple[str, str]:
    """(name, body) of the function holding the `if kind == ID` dispatch."""
    name, seen = EMIT_FN, set()
    while True:
        body = fn_body(src, name)
        fwd = re.search(r"^    (\w+)\(code, kind\b", body, re.M)
        if re.search(r"\bif kind == \d+ \{", body) or fwd is None or name in seen:
            return name, body
        seen.add(name)
        name = fwd.group(1)


def returned_ids(src: str, fns) -> list[int]:
    return [int(x) for fn in fns for x in re.findall(r"\breturn (\d+);", fn_body(src, fn))]


def problems(src: str) -> list[str]:
    out: list[str] = []
    main_ids = returned_ids(src, MAP_FNS)
    part_ids = returned_ids(src, PART_MAP.findall(src))
    ids = collections.Counter(main_ids + part_ids)
    out += [f"main.mind map returns part kind {i} (60..121 belong to the parts)" for i in main_ids if i in PART_KINDS]
    out += [f"a part map returns {i}, outside the part kinds 60..121" for i in part_ids if i not in PART_KINDS]
    emit_fn, body = dispatch_fn(src)
    part_bodies = [fn_body(src, fn) for fn in PART_EMIT.findall(src)]
    if not part_bodies:
        out.append("no part emit fn found (the parts were not composed)")
    body += "".join(part_bodies)
    arms = collections.Counter(int(x) for x in re.findall(r"^    if kind == (\d+) \{", body, re.M))
    every_arm = collections.Counter(int(x) for x in re.findall(r"\bif kind == (\d+) \{", body))
    for i, n in sorted(ids.items()):
        if n != 1:
            out.append(f"id {i} is returned for {n} names (ids must be unique)")
    for i in sorted(ids):
        if i == FALLTHROUGH_ID:
            continue
        if arms[i] != 1:
            out.append(f"id {i} has {arms[i]} emit arms in {emit_fn} (want exactly 1)")
    for a in sorted(every_arm):
        if a < 1008 and a not in ids:
            out.append(f"emit arm `kind == {a}` names no mapped id")
    if not ids:
        out.append("no intrinsic ids found (the parser lost the table)")
    return out


def _edit_in_fn(src: str, fn: str, old: str, new: str) -> str:
    """Replace the first `old` inside the body of the ONE function `fn` (the span fn_body returns), so a
    mutant never lands in another function that happens to hold the same text."""
    start = src.find(f"pub fn {fn}(")
    body = fn_body(src, fn)
    if old not in body:
        raise SystemExit(f"FAIL  mutant anchor `{old.strip()}` not found in {fn}")
    return src[:start] + body.replace(old, new, 1) + src[start + len(body):]


def _names(found: list[str], expect: str) -> bool:
    """The ONE expect check of the self-test: a mutant counts only by the text of its own defect."""
    return any(expect in p for p in found)


def selftest(src: str) -> int:
    first_id = int(re.search(r"\breturn (\d+);", fn_body(src, "nb_sys_intrinsic_id")).group(1))
    emit_fn, _ = dispatch_fn(src)
    arm = f"\n    if kind == {first_id} {{"
    base = returned_ids(src, MAP_FNS) + returned_ids(src, PART_MAP.findall(src))
    # (name, mutated text, the problem text that `problems` must return for it)
    mutants = [
        ("duplicate id", _edit_in_fn(src, "nb_sys_intrinsic_id", f"return {first_id};", "return 1;"),
         f"id 1 is returned for {base.count(1) + 1} names"),
        ("dropped arm", _edit_in_fn(src, emit_fn, arm, "\n    if kind == 999 {"),
         f"id {first_id} has 0 emit arms"),
        ("orphan arm", _edit_in_fn(src, emit_fn, arm, f"\n    if kind == 777 {{\n        return code;\n    }}{arm}"),
         "emit arm `kind == 777` names no mapped id"),
        # Two emitter lanes take the same next free part id: 60 in nb_x86_vex AND nb_shm (one more name each).
        ("duplicate id across two parts", _claim(_claim(src, "nbv", True), "nbs", False),
         f"id 60 is returned for {base.count(60) + 2} names"),
    ]
    bad = 0
    for name, text, expect in mutants:
        found = problems(text)
        caught = _names(found, expect)
        print(f"  {'PASS' if caught else 'FAIL'}  selftest mutant rejected: {name}")
        if not caught:
            print(f"        expected a problem with `{expect}`, got {found[:3]}")
        bad += not caught
    # Control of the expect check: a text that `problems` did not return must not count as caught.
    if _names(problems(mutants[0][1]), f"id 1 is returned for {base.count(1) + 2} names"):
        print("  FAIL  selftest control: the expect check takes a text that `problems` did not return")
        bad += 1
    return bad


def _claim(src: str, part: str, arm: bool) -> str:
    """`part` maps one name to id 60 (and, with `arm`, emits it): an emitter lane's shape."""
    stub = f"pub fn {part}_intrinsic_id(buf: i64, lo: i64, hi: i64) -> i64 {{\n"
    out = src.replace(stub, stub + "    if hi > lo {\n        return 60;\n    }\n", 1)
    if arm:
        emit = f"pub fn {part}_emit(code: String, kind: i64, ids: i64, dst_id: i64, ctx: i64) -> String {{\n"
        out = out.replace(emit, emit + "    if kind == 60 {\n        return code;\n    }\n", 1)
    if out.count("return 60;") <= src.count("return 60;"):
        raise SystemExit(f"FAIL  mutant anchor for {part}_intrinsic_id not found")
    return out


# ===== The table of the shared walk (run by lockstep_lint.py) =====
# nw_row of nb_walk.mind says which words of a node hold nodes. The shared walk goes only there, so a kind with no row,
# or with a row that misses a child, hides a write or a loop exit from each question. The rule reads the kinds from
# nb_ast.mind and the children from the node constructors of the parser, and compares them with the rows.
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
# Numbers of nb_ast.mind that are no node kind: the annotation words of a fn without a written result type.
NO_KIND = {"no_result", "unit_result", "read_result"}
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


# ===== The fixed sizes of the compiler image (run by stdlib_manifest_lint.py) =====
# Each fixed size of the compiler image has one row in TABLE_LIST that says what happens at its end.
TABLE_LIST = "testdata/fixed_tables.tsv"
# What may happen at the end of a table of fixed size. `unnamed` is a refusal without its reason: UNNAMED_PIN only goes down.
TABLE_ENDS = {"fits", "named", "sink", "sound", "bounded", "code", "walk", "unnamed"}
UNNAMED_PIN = 20
_TABLE_BOUNDS = {62, 63, 64, 127, 128, 255, 256, 257, 511, 512, 1023, 1024, 2047, 2048, 4095, 4096, 8191, 8192, 16384, 32768, 65535, 65536}


def fixed_table_sites(sources):
    """{(file, fn, kind, size): count} of the compiler image: a block of constant size (256 bytes or more), a `*_cap` function, a compare with a table size."""
    sites = collections.Counter()
    for name, text in sources:
        fn = ""
        for line in text.split("\n"):
            code = line.split("//")[0]
            if head := re.match(r"(?:pub )?fn (\w+)", code):
                fn = head.group(1)
                if fn.endswith("_cap"):
                    sites[(name, fn, "cap", fn)] += 1
            for m in re.finditer(r"__mind_alloc\(([\d +*()]+)\)", code):
                size = 1 if "+" not in m.group(1) else 0
                for term in m.group(1).replace("(", "").replace(")", "").split("+"):
                    product = 1
                    for factor in term.split("*"):
                        product *= int(factor or 1)
                    size = product if "+" not in m.group(1) else size + product
                if size >= 256:
                    sites[(name, fn, "block", str(size))] += 1
            for m in re.finditer(r">=? (\d+) \{", code):
                if int(m.group(1)) in _TABLE_BOUNDS:
                    sites[(name, fn, "bound", m.group(1))] += 1
    return sites


def fixed_table_errors(sources=None, rows_text=None):
    """Each fixed size of the image has one row in TABLE_LIST, and each row has its site."""
    sources = image_sources() if sources is None else sources
    rows_text = (_HERE / TABLE_LIST).read_text(encoding="utf-8") if rows_text is None else rows_text
    rows, errors = {}, []
    for line in rows_text.split("\n"):
        if line and line[0] != "#":
            f, fn, kind, size, count, end, _why = line.split("\t")
            rows[(f, fn, kind, size)] = int(count)
            if end not in TABLE_ENDS:
                errors.append(f"{TABLE_LIST}: {f} {fn} {size}: a table may not end with `{end}`")
    unnamed = sum(line.split("\t")[5] == "unnamed" for line in rows_text.split("\n") if line and line[0] != "#")
    if unnamed != UNNAMED_PIN:
        errors.append(f"{TABLE_LIST}: {unnamed} refusals without a reason, UNNAMED_PIN is {UNNAMED_PIN} (it only goes down)")
    sites = fixed_table_sites(sources)
    for key in sorted(set(sites) | set(rows)):
        if sites.get(key, 0) != rows.get(key, 0):
            errors.append(f"fixed size {' '.join(key)}: {sites.get(key, 0)} in the source, {rows.get(key, 0)} in {TABLE_LIST} "
                          "(use nb_table.mind, or add the row that says what happens at its end)")
    return errors


def image_sources():
    """The text of main.mind and of each part of the compiler image, drivers left out."""
    names = ["main.mind", *(pathlib.Path(c).name for c in COMPILER_COMPONENTS if "driver" not in c)]
    return [(n, (_HERE / n).read_text(encoding="utf-8")) for n in names]


def fixed_table_cases():
    """(label, passed) of the self-test: the committed image passes; a new table, a second one, a lost row and a bad end are each red."""
    image, rows = image_sources(), (_HERE / TABLE_LIST).read_text(encoding="utf-8")
    first = next(line for line in rows.split("\n") if "\tsink\t" in line)
    return (
        ("fixed tables: the committed image and its list agree", not fixed_table_errors(image, rows)),
        ("fixed tables: a new block with no row is refused", bool(fixed_table_errors([*image, ("nb_new.mind", "pub fn f() -> i64 {\n    __mind_alloc(512 * 8)\n}")], rows))),
        ("fixed tables: a new bound with no row is refused", bool(fixed_table_errors([*image, ("nb_new.mind", "pub fn f(n: i64) -> i64 {\n    if n >= 4096 {\n        return 0;\n    }\n    n\n}")], rows))),
        ("fixed tables: a new `_cap` function with no row is refused", bool(fixed_table_errors([*image, ("nb_new.mind", "pub fn f_cap() -> i64 {\n    4096\n}")], rows))),
        ("fixed tables: a table that drops its rows is refused", bool(fixed_table_errors(image, rows.replace(first, first.replace("\tsink\t", "\tdrops\t"))))),
        ("fixed tables: a row without its site is refused", bool(fixed_table_errors(image, rows + "main.mind\tgone\tblock\t4096\t1\tsink\tx\n"))))


LOGIC_OP = re.compile(r"\|\||&&")
CONDITION_HEAD = re.compile(r"^(?:\} else )?(?:if|while) |\bif [^{]*\{|^return\b")
SET_FORM = re.compile(r"^(?:let (?:mut )?\w+(?:: [\w\[\]; ]+)? = |\w+ = )(.*);$")


def _code(line: str) -> str:
    """The line without its `//` comment and with string contents blanked."""
    out, quote, i = [], "", 0
    while i < len(line):
        c = line[i]
        if quote:
            if c == "\\":
                i += 2
                continue
            if c == quote:
                quote = ""
                out.append(c)
        elif c == '"':
            quote = c
            out.append(c)
        elif line.startswith("//", i):
            break
        else:
            out.append(c)
        i += 1
    return "".join(out).rstrip()


def _top_level_ops(expr: str) -> int:
    """Logical operators of expr outside any parenthesis or bracket."""
    depth, n = 0, 0
    for i, c in enumerate(expr):
        depth += c in "(["
        depth -= c in ")]"
        n += depth == 0 and expr[i:i + 2] in ("||", "&&")
    return n


def subset_problems(path: str, text: str) -> list[str]:
    """Every `||` / `&&` use of one compiler file that the mic@3 twin refuses."""
    lines = [_code(ln) for ln in text.split("\n")]
    out = []
    for no, line in enumerate(lines, 1):
        st = line.strip()
        ops = len(LOGIC_OP.findall(st))
        if ops == 0:
            continue
        nxt = next((ln.strip() for ln in lines[no:] if ln.strip()), "")
        set_form = SET_FORM.match(st)
        expr = set_form.group(1) if set_form else st
        tail = not st.endswith((";", "{", "}", ",")) and nxt.startswith("}")
        if CONDITION_HEAD.search(st):
            why = "a || / && in an if, while or return (use nested ifs / early exits)"
        elif ops > 1:
            why = f"a chain of {ops + 1} terms (two terms at most)"
        elif not (set_form or tail) or _top_level_ops(expr) != 1:
            why = "a || / && that is not the one top-level operator of a let, assignment or tail"
        else:
            continue
        out.append(f"{path}:{no}: {why}: {st[:90]}")
    return out


SUBSET_RED = ("    if a == 1 || b == 2 {", "    if a == 1 && b == 2 {", "    } else if a || b {",
              "    while i < a && i < b {", "    let d: i64 = a == 1 || b == 2 || c == 3;",
              "    return a == 1 || b == 2;", "    let d: i64 = if a || b {",
              "    let d: i64 = if a == 0 && b == 0 { 1 } else { 0 };", "    let d: i64 = (a || b) + c;",
              "    g(a == 1 || b == 2, c)", "    a == 1 || b == 2 && c == 3")
SUBSET_GREEN = ("    let d: i64 = a == 1 || b == 2;", "    d = a && b;", "    a == 1 || b == 2",
                "    let s: String = \"a || b && c\"; // if a || b {", "    if a == 1 {")


def subset_selftest() -> int:
    bad = 0
    for planted in SUBSET_RED + SUBSET_GREEN:
        text = f"fn g() -> i64 {{\n{planted}\n}}\n"
        want = planted in SUBSET_RED
        got = bool(subset_problems("planted", text))
        print(f"  {'PASS' if got == want else 'FAIL'}  subset selftest {'red' if want else 'green'}: {planted.strip()}")
        bad += got != want
    return bad


# ===== WORDS.md: one owner for each number that parts share =====
WORDS = "WORDS.md"
WORD_ROW = re.compile(r"^\| (kind|cell|home|plan|walk|flag|pass|byte|literal|name|if|loop|callee|term) \| (\d+)(-?)(\d*) \| ([^|]+) \| [^|]+ \|(?: ([^|]*) \|)?$", re.M)
KIND_DEF = re.compile(r"^pub fn nb\w*_kind(?:_(?!top)\w+)?\(\) -> i64 \{\n    (\d+)\n\}", re.M)
KIND_FN = re.compile(r"^pub fn nb\w*_(?:id|kind)\(buf: i64, lo: i64[^)]*\) -> i64 \{\n(.*?)^\}", re.M | re.S)
CELL_USE = re.compile(r"__mind_(store|load)_i64\((?:lcell|clcell0?|cell) \+ (\d+)")
HOME_USE = re.compile(r"__mind_(store|load)_i64\(hc \+ (\d+)")
PLAN_USE = re.compile(r"__mind_(store|load)_i64\(hp \+ (\d+)")
WALK_USE = re.compile(r"__mind_(store|load)_i64\(w \+ (\d+)")  # in the functions nbhc_ and nbhv_ alone; elsewhere `w` is another table
PASS_USE = re.compile(r"nbo_pass_mask\(\) & (\d+)\)")
BYTE_USE = re.compile(r"(?:__mind_store_i64\(t(?: \+ i \* 8)?, |^    )(\d+) \+ (?:\(\d+ \+ |letter )")  # the text of a made name: its first byte, then more
FN_HEAD = re.compile(r"(?:pub )?fn (\w+)\(")
KIND_NAME = re.compile(r"nb\w*_(?:id|kind)(?:_(?!top)\w+)?$")
CALLEE_USE = re.compile(r"\bnbtc_word\((\d+)\)|\b(\d{9})\b")
CALLEE = 5 + 51 * 65536 + 48 * 16777216  # the bytes 5, the letter, `3`, `0`
COUNTED = ("cell", "home", "plan", "walk", "pass", "byte", "callee")  # the sources give the functions of these rows; those of the others are written by hand
# The parts that name the cell of a function `cell`; elsewhere that name is another table.
CELL_PARTS = ("nb_branch_memo.mind", "nb_frame_array.mind", "nb_frame_array_block.mind")
# The one reader of the bits 6 and up, and the writer of word +184.
HIGH_FLAGS = {"nb_opt_level.mind": 1, "nb_assert.mind": 1}


# A code that is calculated: its text, its function, the name and the values, the function that keeps the others away and its texts.
CODE_ROW = re.compile(r"^\| `([^`]+)` \| (\w+) \| (\w+)((?: \d+)+) \| (\w+) ([^|]+) \|$", re.M)


# The functions that take the kind of a term as a number; each other one names the kind, and reads nbhq_op only to compare.
TERM_MAKERS = ("nbhq_op", "nbhq_term", "nbhq_two", "nbhq_pair")


def call_words(text: str, start: int) -> list[str]:
    """The arguments of the call whose `(` stands at start - 1."""
    words, depth = [""], 1
    for c in text[start:]:
        depth += (c == "(") - (c == ")")
        if depth == 0:
            break
        if c == "," and depth == 1:
            words.append("")
        else:
            words[-1] += c
    return [w.strip() for w in words]


def code_number(node, name: str, value: int) -> int:
    """The number of a calculated code when `name` holds `value`; `/` cuts, as for i64."""
    if isinstance(node, ast.BinOp):
        a, b = code_number(node.left, name, value), code_number(node.right, name, value)
        return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b, ast.Div: a // (b or 1)}[type(node.op)]
    return value if isinstance(node, ast.Name) and node.id == name else node.value


def term_problems(texts: dict, table: str) -> list[str]:
    """What WORDS.md says about the codes of nbhq_pair against the sources."""
    out, own, used = [], {}, set()
    for space, lo, _, hi, owner, _ in WORD_ROW.findall(table):
        own.update({n: owner.split(", ") for n in range(int(lo), int(hi or lo) + 1)} if space == "term" else {})
    code_rows = {(text, fn): (name, values.split(), keeper, re.findall(r"`([^`]+)`", keeps)) for text, fn, name, values, keeper, keeps in CODE_ROW.findall(table)}
    code = re.sub(r'"(?:\\.|[^"\\\n])*"|//.*', "", "\n".join(texts.values()))
    # A function ends where the next one starts, with `pub` or without: no call stands outside of a body.
    heads = [*re.finditer(r"\bfn\s+(\w+)", code)]
    bodies = [(h[1], code[h.start():end]) for h, end in zip(heads, [*(h.start() for h in heads[1:]), len(code)])]
    fns, seen = dict(bodies), set()
    twice = collections.Counter(fn for fn, _ in bodies)
    out += [f"{fn} stands {twice[fn]} times, so its codes have more than one owner" for fn in sorted({f for o in own.values() for f in o}) if twice[fn] > 1]
    for fn, body in bodies:
        kinds = [call_words(body, m.end())[1] for m in re.finditer(r"\bnbhq_(?:two|term)\s*\(", body)]
        if fn not in TERM_MAKERS and (re.search(r"(?<!== )\bnbhq_op\b", body) or not all(re.fullmatch(r"nbhq_\w+\(\)", k) for k in kinds)):
            out.append(f"{fn} makes a term without nbhq_pair, so its code has no owner")
        for m in re.finditer(r"\bnbhq_pair\s*\(", body) if fn != "nbhq_pair" else ():
            text = call_words(body, m.end())[1]
            values = [text]
            if not text.isdigit():
                seen.add((text, fn))
                name, values, keeper, keeps = code_rows.get((text, fn), ("", [], "", []))
                if not values:
                    out.append(f"the code `{text}` of {fn} is calculated and has no row")
                out += [f"the code `{text}` of {fn}: `{k}` is gone from {keeper}" for k in keeps if k not in fns.get(keeper, "")]
                values = [code_number(ast.parse(text, mode="eval").body, name, int(v)) for v in values]
            for n in map(int, values):
                used.add(n)
                if fn not in own.get(n, []):
                    out.append(f"term {n} " + (f"belongs to {', '.join(own[n])}, but {fn} gives it" if n in own else f"has no row, used by {fn}") + f" (`{text}`)")
        given = collections.defaultdict(set)
        for m in re.finditer(r"\bnbhx_to_reg\(m, (\w+), (nbhq_pair\([^()]*\))\)", body):
            given[m[2]].add(m[1])
        out += [f"{fn} gives one term to the registers {', '.join(sorted(regs))}: {term}" for term, regs in given.items() if len(regs) > 1]
    out += [f"term {n} has a row and no use" for n in sorted(own.keys() - used)]
    out += [f"the code `{text}` of {fn} has a row and no use" for text, fn in sorted(code_rows.keys() - seen)]
    return out


def term_plants(texts: dict, table: str) -> list[tuple]:
    """(name, sources, table, the text of its problem) for each planted fault of the codes."""
    def put(old: str, new: str, rows: str = table) -> tuple:
        # A function can move to another part: the one part that has the text takes the fault.
        names = [n for n in texts if n.startswith("nb_opt_home_") and old in texts[n]]
        if len(names) != 1:
            raise SystemExit(f"FAIL  {len(names)} parts have the text of a planted fault: {old}")
        return {**texts, names[0]: texts[names[0]].replace(old, new)}, rows
    out = [("two owners for a code", texts, table + "\n| term | 98 | nbhx_new | x |\n", "term 98 has two rows"),
           ("a code with no row", *put("nbhq_pair(t, 104,", "nbhq_pair(t, 199,"), "term 199 has no row"),
           ("the code of another calculation", *put("nbhq_pair(t, 100,", "nbhq_pair(t, 97,"), "term 97 belongs to nbhx_block, but nbhx_column gives it"),
           ("a calculated code with no row", *put("nbhq_pair(t, 34, 0, a,", "nbhq_pair(t, sel + 31, 0, a,"), "the code `sel + 31` of nbhx_group is calculated and has no row"),
           ("one term for two registers", *put("nbhq_pair(t, 100,", "nbhq_pair(t, 99,"), "nbhx_column gives one term to the registers 0, 1"),
           ("a term without its code", *put("nbhq_pair(t, 104, 0,", "nbhq_two(t, nbhq_op() + 98,"), "nbhx_rem makes a term without nbhq_pair"),
           ("a term without its code, the sum turned round", *put("nbhq_pair(t, 104, 0,", "nbhq_two(t, 98 + nbhq_op(),"), "nbhx_rem makes a term without nbhq_pair"),
           ("a term with the sum as a number", *put("nbhq_pair(t, 104, 0,", "nbhq_two(t, 114,"), "nbhx_rem makes a term without nbhq_pair"),
           ("a second function with the name of an owner", *put("pub fn nbhx_rem(", "fn nbhx_rem(m: i64) -> i64 {\n    m\n}\npub fn nbhx_rem("), "nbhx_rem stands 2 times"),
           ("a calculated code whose limit is gone", *put(" * (sel >= 4) as i64;", ";"), "`* (sel >= 4) as i64;` is gone from nbhx_one_wide")]
    for head in ("fn", "pub fn"):
        for text, want in (("98", "term 98 belongs to nbhx_column, but nbhx_mine gives it"), ("150", "term 150 has no row, used by nbhx_mine"),
                           ("m + 90", "the code `m + 90` of nbhx_mine is calculated and has no row")):
            mine = f"{head} nbhx_mine(m: i64, t: i64) -> i64 {{\n    nbhx_to_reg(m, 1, nbhq_pair(t, {text}, 0, nbhx_reg(m, 0), nbhx_reg(m, 0)))\n}}\n"
            out.append((f"`{head}` that gives the code `{text}`", *put("// One-byte opcodes. 1 = known.\n", mine + "// One-byte opcodes. 1 = known.\n"), want))
    for old, new, want in (("sel", "sel + 8", "term 14 belongs to nbhx_two"), ("26 - width / 64", "28 - width / 64", "term 27 belongs to nbhx_two"),
                           ("28 + sel / 7", "34 + sel / 7", "term 35 belongs to nbhx_group"), ("36 + sel", "46 + sel", "term 50 belongs to nbhx_f64"),
                           ("90 + rows", "97 + rows", "term 98 belongs to nbhx_column"), ("op - 38", "op - 62", "term 26 belongs to nbhx_alu")):
        out.append((f"`{new}` for `{old}`", *put(f"nbhq_pair(t, {old},", f"nbhq_pair(t, {new},", table.replace(f"| `{old}` |", f"| `{new}` |")), want))
    return out


def word_uses(texts: dict) -> dict:
    """(space, number) to {function: [loads, stores]}, counted in the sources."""
    uses = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for f, text in texts.items():
        fn = "?"
        for line in text.split("\n"):
            head = FN_HEAD.match(line)
            fn = head[1] if head else fn
            code = re.sub(r"//.*", "", line)
            for space, use in (("cell", CELL_USE), ("home", HOME_USE), ("plan", PLAN_USE), ("walk", WALK_USE)):
                if space == "walk" and not fn.startswith(("nbhc_", "nbhv_")):
                    continue
                for m in use.finditer(code):
                    if space != "cell" or f in CELL_PARTS or "(cell +" not in m[0]:
                        uses[space, int(m[2])][fn][m[1] == "store"] += 1
            for space, use, at in (("pass", PASS_USE, 0), ("byte", BYTE_USE, 1)):
                for n in use.findall(code):
                    uses[space, int(n)][fn][at] += 1
            for letter, word in CALLEE_USE.findall(code):
                if letter or int(word) & 0xFFFF00FF == CALLEE:
                    uses["callee", int(letter or int(word) >> 8 & 255)][fn]["__mind_store_i64(" in code] += 1
            kind = re.match(r" +(?:return )?(\d+);?$", code.rstrip()) if KIND_NAME.match(fn) else None
            if kind and int(kind[1]) >= PART_KINDS.start and f != "main.mind":
                uses["kind", int(kind[1])][fn][1] += 1
            made = re.match(r" +(?:return )?(\d+) \+ \w+;?$", code.rstrip()) if KIND_NAME.match(fn) else None
            for n in range(int(made[1]) + 1, int(made[1]) + 9) if made and int(made[1]) >= PART_KINDS.start else ():
                uses["kind", n][fn][1] += 1  # `return 200 + size;` gives 201 to 208
    return {k: {fn: tuple(v) for fn, v in d.items()} for k, d in uses.items()}


def words_of(fns: dict) -> str:
    """The last column of a row: each function with its loads and stores."""
    return ", ".join(f"{fn} {a}/{b}" for fn, (a, b) in sorted(fns.items()))


def function_problems(uses: dict, table: str, names: set) -> list[str]:
    """Each row names its functions. A second owner of a word shows as a function, or a store, that its row does not have."""
    out, rows = [], {(space, int(lo)): fns.strip() for space, lo, _, _, _, fns in WORD_ROW.findall(table) if space != "term"}
    for (space, n), fns in sorted(rows.items()):
        if space in COUNTED and n and fns != words_of(uses.get((space, n), {})):
            out.append(f"{space} {n}: the row names `{fns}`, the sources have `{words_of(uses.get((space, n), {}))}`")
        gone = [x for x in re.findall(r"\b[a-z]\w+", fns) if x not in names]
        if space == "kind":
            out += [f"kind {n}: the row does not name {fn}, which gives it" for fn in uses.get((space, n), {}) if not re.search(rf"\b{fn}\b", fns)]
        if gone or not fns:
            out.append(f"{space} {n}: the row names {', '.join(gone) or 'no function'}, which no source has")
    return out + [f"{space} {n} has no row, used by {words_of(fns)}" for (space, n), fns in sorted(uses.items()) if space in ("pass", "byte") and (space, n) not in rows]


def word_clashes(base: dict, here: dict, there: dict) -> list[str]:
    """A number that is new on both sides of a merge with other functions: git joins the two without a word."""
    return [f"{space} {n} is new on both sides. Here: {words_of(here[space, n])}. There: {words_of(there[space, n])}"
            for space, n in sorted(set(here) & set(there) - set(base)) if set(here[space, n]) != set(there[space, n])]


def sources_at(ref: str) -> dict:
    """The parts of the compiler as they stand at a commit."""
    tar = subprocess.run(["git", "archive", ref, "examples/mindc_mind"], cwd=_REPO, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        return {pathlib.Path(m.name).name: t.extractfile(m).read().decode("utf-8") for m in t if re.fullmatch(r"examples/mindc_mind/(main|nb\w*|tc_\w+)\.mind", m.name)}


def against_rc(ref: str, base: str | None) -> int:
    """Before a merge of `ref`: 0 when no number is new on both sides with other functions."""
    base = base or subprocess.run(["git", "merge-base", "HEAD", ref], cwd=_REPO, capture_output=True, text=True, check=True).stdout.strip()
    here = {f.name: f.read_text(encoding="utf-8") for f in _HERE.glob("*.mind") if re.match(r"main\.|nb|tc_", f.name)}
    old, ours, theirs = word_uses(sources_at(base)), word_uses(here), word_uses(sources_at(ref))
    found = word_clashes(old, ours, theirs)
    for p in found:
        print(f"  FAIL  {WORDS}: {p}")
    print(f"  {'FAIL' if found or not (ours and theirs) else 'PASS'}  against {ref} over {base[:9]}: {len(set(ours) | set(theirs))} names, {len(found)} faults")
    return int(bool(found) or not (ours and theirs))


def word_problems(texts: dict, table: str) -> list[str]:
    """What WORDS.md says against the sources. texts: file name to text."""
    out, own = [], {}
    for space, lo, dash, hi, owner, _ in WORD_ROW.findall(table):
        for n in range(int(lo), int(hi or lo) + 1):
            if (space, n) in own:
                out.append(f"{space} {n} has two rows: {own[space, n]} and {owner}")
            own[space, n] = owner
    seen = collections.defaultdict(set)
    for f, text in texts.items():
        code = re.sub(r"//.*", "", text)
        for n in (n for n in KIND_DEF.findall(code) if int(n) >= PART_KINDS.start):
            seen["kind", int(n)].add(f)
        for body in KIND_FN.findall(code) if f != "main.mind" else ():
            for a, b in re.findall(r"return (\d+);|^    (\d+)$", body, re.M):
                if int(a or b) >= PART_KINDS.start:
                    seen["kind", int(a or b)].add(f)
        for how, n in CELL_USE.findall(code):
            if f in CELL_PARTS or re.search(rf"\((?:lcell|clcell0?) \+ {n}\b", code):
                seen["cell", int(n)] |= {f} if how == "store" else set()
        for how, n in HOME_USE.findall(code):
            seen["home", int(n)] |= set()
        for how, n in HOME_USE.findall(re.sub(r"^pub fn hm_new_ctx\(.*?^\}", "", code, flags=re.M | re.S)):  # it clears each word
            seen["home", int(n)] |= {f} if how == "store" else set()
        for how, n in PLAN_USE.findall(code):
            seen["plan", int(n)] |= {f} if how == "store" else set()
        for part in re.split(r"(?m)^(?=(?:pub )?fn )", code):
            for how, n in WALK_USE.findall(part) if re.match(r"(?:pub )?fn nbh[cv]_", part) else ():
                seen["walk", int(n)] |= {f} if how == "store" else set()
        for letter, word in CALLEE_USE.findall(code):
            if letter or int(word) & 0xFFFF00FF == CALLEE:
                seen["callee", int(letter or int(word) >> 8 & 255)] |= set()
        high = len(re.findall(r"\b(?:flags|uses_argv) (?:/ 64|>> 6)\b", code))
        if high != HIGH_FLAGS.get(f, 0):
            out.append(f"{f} reads the bits 6 and up of the flags word {high} times, want {HIGH_FLAGS.get(f, 0)} (nbo_user_lo)")
    for (space, n), parts in sorted(seen.items()):
        owner = own.get((space, n))
        if owner is None:
            out.append(f"{space} {n} has no row, used by {', '.join(sorted(parts)) or 'a reader'}")
        elif owner != "any part" and not parts <= set(owner.split(", ")):
            out.append(f"{space} {n} belongs to {owner}, but {', '.join(sorted(parts))} gives it")
    # A bank kind (70 to 83, 94 to 99), a row kernel (200 or 210 + the record size) the two of the columns and `%new` are made from the name, so no `return` shows them.
    made = {"nb_x86_ymm_bank.mind", "nb_x86_ymm_epi.mind", "nb_group_sum_acc.mind, nb_group_sum_bank.mind", "nb_opt_rows_emit.mind", "nb_opt_cols_kernel.mind", "nb_opt_clear_code.mind"}
    out += [f"{space} {n} has a row and no use" for (space, n), owner in sorted(own.items())
            if space in ("kind", "cell", "home", "plan", "walk", "callee") and (space, n) not in seen and owner not in made and n]
    cell = re.search(r"pub fn nbwm_cell\(\) -> i64 \{\n    let c: i64 = __mind_alloc\((\d+)\);(.*?)^\}", texts["nb_branch_memo.mind"], re.M | re.S)
    top = max(n for space, n in own if space == "cell")
    if int(cell[1]) != top + 8:
        out.append(f"the cell of a function has {cell[1]} bytes, its last word is +{top}")
    room = re.search(r"let hp: i64 = nbh_fill\(__mind_alloc\((\d+)\), (\d+), 0\);", texts["nb_opt_home.mind"])
    last = max(n for space, n in own if space == "plan")
    if (int(room[1]), int(room[2])) != (last + 8, last // 8 + 1):
        out.append(f"the record of the register homes has {room[1]} bytes, its last word is +{last}")
    walk = re.search(r"let w: i64 = __mind_alloc\((\d+)\);", texts["nb_opt_home_walk.mind"])
    if int(walk[1]) != max(n for space, n in own if space == "walk") + 8:
        out.append(f"the record of the walk has {walk[1]} bytes, WORDS.md has another end")
    out += function_problems(word_uses(texts), table, {fn for text in texts.values() for fn in FN_HEAD.findall(text)})
    out += [f"word +{n} of the cell of a function does not start as 0" for n in range(128, top + 8, 8) if f"(c + {n}, 0)" not in cell[2]]
    return out + term_problems(texts, table)


# ===== the parts: a line in the docs, an import for each call, a text for each planted fault =====
PART_DOCS = ("PARTS.md", "PARTS_FRONT.md")


def call_problems(texts: dict) -> list[str]:
    """Each call names a function of its own file or of a part that the file imports. The native build joins all parts and does not
    see a missing import; the build of each part as a module does. texts: main.mind and the parts of the list."""
    code = {f: re.sub(r"//[^\n]*", "", re.sub(r'"(?:\\.|[^"\\\n])*"', '""', t)) for f, t in texts.items()}
    home, out = {}, []
    for f, text in texts.items():
        for fn in re.findall(r"^(?:pub )?fn (\w+)\(", text, re.M):
            home.setdefault(fn, set()).add(f)
    for f, text in sorted(code.items()):
        near = {f, *(f"{m}.mind" for m in re.findall(r"^(?:pub )?import (\w+);", text, re.M))}
        out += [f"{f} calls {fn} and does not import {min(home[fn])[:-5]}" for fn in sorted(set(re.findall(r"\b([a-z_]\w*)\s*\(", text)))
                if fn in home and not home[fn] & near]
    return out


def part_problems(texts: dict, docs: str, faults: list, rows: set) -> list[str]:
    """Each part has a line in the docs. The old text of each planted fault (testdata/native_lsra/MUTANTS.txt) stands one time in its file
    and one time in the compiler, and its rows exist; a fault that finds no text is never planted."""
    out = [f"{f} has a line in neither {' nor '.join(PART_DOCS)}" for f in sorted(texts) if f != "main.mind" and f"`{f}`" not in docs]
    whole = "\0".join(texts.values())
    for m in faults:
        here, all_ = texts.get(m["file"], "").count(m["old"]), whole.count(m["old"])
        out += [f"planted fault {m['id']}: its text stands {here} times in {m['file']} and {all_} times in the compiler"] if (here, all_) != (1, 1) else []
        out += [f"planted fault {m['id']}: no row {r}" for r in m["red"] + m["green"] if r not in rows]
    return out


def parts_rc(files: tuple) -> int:
    """The three questions above on this tree, and one planted fault for each."""
    texts = {pathlib.PurePath(f).name: (_REPO / f).read_text(encoding="utf-8") for f in files}
    docs = "".join((_HERE / d).read_text(encoding="utf-8") for d in PART_DOCS)
    lsra = _HERE / "testdata/native_lsra"
    faults = ast.literal_eval((lsra / "MUTANTS.txt").read_text(encoding="utf-8"))
    from native_lane_value_shapes_smoke import NATIVE_ONLY_CASES  # the runner knows each row; its import starts nothing
    rows = {row["id"] for row in NATIVE_ONLY_CASES}
    cut = {**texts, "nb_opt_home_exec.mind": texts["nb_opt_home_exec.mind"].replace("import nb_opt_home_blocks;\n", "")}
    plants = [("an import that is gone", call_problems(cut), "nb_opt_home_exec.mind calls nbhx_blocks and does not import nb_opt_home_blocks"),
              ("a part with no line", part_problems(texts, docs.replace("`nb_opt_home_blocks.mind`", ""), [], rows), "nb_opt_home_blocks.mind has a line in neither"),
              ("a planted fault with an old text", part_problems(texts, docs, [{**faults[0], "old": "no such text"}], rows), "its text stands 0 times")]
    problems = call_problems(texts) + part_problems(texts, docs, faults, rows)
    for name, got, expect in plants:
        problems += [] if _names(got, expect) else [f"the planted case is not seen: {name}"]
    for p in problems:
        print(f"  FAIL  parts: {p}")
    print(f"  {'FAIL' if problems else 'PASS'}  parts: {len(texts)} files, each call has its import, each part its line, each of {len(faults)} planted faults its text")
    return int(bool(problems))


def words_rc() -> int:
    """0 when WORDS.md is true and each planted fault is found."""
    texts = {pathlib.Path(f).name: (_REPO / f).read_text(encoding="utf-8") for f in (MAIN, *COMPILER_COMPONENTS)}
    table = (_HERE / WORDS).read_text(encoding="utf-8")
    found = word_problems(texts, table)  # said first: a planted text that is gone stops the run
    for p in found:
        print(f"  FAIL  {WORDS}: {p}")

    def with_(name: str, old: str, new: str) -> dict:
        if texts[name].count(old) != 1:
            raise SystemExit(f"FAIL  {name} has the text of a planted fault {texts[name].count(old)} times: {old}")
        return {**texts, name: texts[name].replace(old, new)}

    trap = "        return 0 - 1;\n    }\n    121\n}"
    top = {space: max(int(n) for s, n, *_ in WORD_ROW.findall(table) if s == space) for space in ("cell", "plan")}
    room = "nbh_fill(__mind_alloc({}), {}, 0)".format
    free = max(int(hi or lo) for s, lo, _, hi, *_ in WORD_ROW.findall(table) if s == "kind") + 1
    plants = [
        ("a kind of another part", with_("nb_assert.mind", trap, trap.replace("121", "94")), table, "kind 94 belongs to nb_x86_ymm_epi.mind"),
        ("a kind with no row", with_("nb_assert.mind", trap, trap.replace("121", str(free))), table, f"kind {free} has no row"),
        ("a word of another part", with_("nb_assert.mind", "(lcell + 184,", "(lcell + 168,"), table, "cell 168 belongs to nb_frame_array.mind"),
        ("a word past the cell", with_("nb_assert.mind", "(lcell + 184,", f"(lcell + {top['cell'] + 8},"), table, f"cell {top['cell'] + 8} has no row"),
        ("two rows for one word", texts, table + "| cell | 168 | nb_new.mind | x | nb_new 0/1 |\n", "cell 168 has two rows"),
        ("a HOME word of another part", with_("main.mind", "(hc + 96, held)", "(hc + 88, held)"), table, "home 88 belongs to nb_opt_home_image2.mind"),
        ("a word of the register homes with two owners", with_("nb_opt_home.mind", "(hp + 248, t)", "(hp + 256, t)"), table, "plan 256 belongs to nb_opt_home_image2.mind"),
        ("a record of the register homes that is too small", with_("nb_opt_home.mind", room(top["plan"] + 8, top["plan"] // 8 + 1), room(top["plan"], top["plan"] // 8)), table, f"its last word is +{top['plan']}"),
        ("the addresses at the word of the frame blocks", with_("nb_opt_addr.mind", "(hp + 280, nbh_fill", "(hp + 272, nbh_fill"), table, "plan 272 belongs to nb_opt_home.mind"),
        ("a second store of a word in the file of its owner", with_("nb_opt_home.mind", "    __mind_store_i64(hp + 8, n_params);\n", "    __mind_store_i64(hp + 8, n_params);\n    __mind_store_i64(hp + 248, 0);\n"), table, "plan 248: the row names"),
        ("a word of the walk that a second part takes", with_("nb_opt_home_check.mind", "    __mind_store_i64(w + 40, 1);\n", "    __mind_store_i64(w + 72, 1);\n"), table, "walk 72: the row names"),
        ("a first byte of made names with two owners", with_("nb_loop_test_tree.mind", "4 + (48 + i) * 256", "2 + (48 + i) * 256"), table, "byte 2: the row names"),
        ("a hidden callee with no row", with_("nb_masked_copy.mind", "nbtc_word(67)", "nbtc_word(68)"), table, "callee 68 has no row"),
        ("a second reader of the high bits", with_("nb_loop_keep.mind", "nbo_user_lo(flags)", "flags / 64"), table, "nb_loop_keep.mind reads the bits 6 and up"),
        *term_plants(texts, table),
    ]
    one, two, same = {("plan", 280): {"nbh_a": (0, 1)}}, {("plan", 280): {"nbh_b": (1, 1)}}, {("plan", 280): {"nbh_a": (2, 1)}}
    bad = 0
    for name, got, want in (("a word that is new on both sides", word_clashes({}, one, two), 1), ("the same step on both sides", word_clashes({}, one, same), 0),
                            ("a word that the base has", word_clashes(one, one, two), 0), ("a word of one side", word_clashes({}, one, {}), 0)):
        print(f"  {'PASS' if len(got) == want else 'FAIL'}  {WORDS}: before a merge, {name}: {len(got)} red")
        bad += len(got) != want
    for name, sources, rows, expect in plants:
        caught = _names(word_problems(sources, rows), expect)
        print(f"  {'PASS' if caught else 'FAIL'}  {WORDS}: planted {name}")
        bad += not caught
    if not found:
        print(f"  PASS  {WORDS}: {len(WORD_ROW.findall(table))} rows, each number and word with one owner")
    return bad + len(found)


# ===== The folders of testdata: a script names each one =====
# Programs in a folder that no script names are run by no test. These folders have another reader, or wait for one.
FOLDERS_ELSE = {
    "seed_ledger": "the ledger of tools/seed_ledger, which ci.yml builds and runs",
    "string_borrowed": "the C side of string_borrowed_check.md, built by hand",
    "side_by_side": "OPEN: its run.sh is started by hand, no smoke runs it",
}


def named_folders(script: str) -> set[str]:
    """Each part of a path in the strings of a script. A comment and a docstring name nothing."""
    tree = ast.parse(script)
    docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    return {part for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
            for part in n.value.split("/") if re.fullmatch(r"\w+", part)}


def folder_problems(folders: set, scripts: dict, others: dict) -> list[str]:
    named = set().union(*map(named_folders, scripts.values()))
    return ([f"testdata/{f}: no script names this folder, so no test runs what it holds" for f in sorted(folders - named - others.keys())]
            + [f"testdata/{f}: a row of FOLDERS_ELSE, but a script names it" for f in sorted(others.keys() & named)]
            + [f"testdata/{f}: a row of FOLDERS_ELSE and no folder" for f in sorted(others.keys() - folders)])


def folders_rc() -> int:
    """0 when each folder has its reader and each planted fault is found."""
    folders = {p.name for p in (_HERE / "testdata").iterdir() if p.is_dir() and any(p.iterdir())}
    scripts = {p.name: p.read_text(encoding="utf-8") for p in sorted(_HERE.glob("*.py")) if p.name != pathlib.Path(__file__).name}
    new, want = folders | {"native_planted"}, "testdata/native_planted: no script names this folder"
    plants = [("a new folder", new, scripts, FOLDERS_ELSE, want),
              ("a folder that a comment and a docstring name", new, {**scripts, "x.py": '"""testdata/native_planted"""\n# "testdata/native_planted/a.mind"\n'}, FOLDERS_ELSE, want),
              ("a folder whose name is a part of another one", new, {**scripts, "x.py": 'F = "testdata/native_planted_2/a.mind"\n'}, FOLDERS_ELSE, want),
              ("a row of a folder that a script names", folders, scripts, {**FOLDERS_ELSE, "native_forms": "x"}, "testdata/native_forms: a row of FOLDERS_ELSE, but"),
              ("a row of no folder", folders, scripts, {**FOLDERS_ELSE, "gone": "x"}, "testdata/gone: a row of FOLDERS_ELSE and no folder")]
    bad = 0
    for name, *given, expect in plants:
        caught = _names(folder_problems(*given), expect)
        print(f"  {'PASS' if caught else 'FAIL'}  folders of testdata: planted {name}")
        bad += not caught
    found = folder_problems(folders, scripts, FOLDERS_ELSE)
    if folder_problems(new, {**scripts, "x.py": 'F = "testdata/native_planted/a.mind"\n'}, FOLDERS_ELSE) != found:
        found.append("a folder that a script names is red")
    for p in found:
        print(f"  FAIL  folders of testdata: {p}")
    if not found:
        print(f"  PASS  folders of testdata: {len(folders)} folders, {len(FOLDERS_ELSE)} with another reader or none yet: {', '.join(FOLDERS_ELSE)}")
    return bad + len(found)


def main(argv: list[str]) -> int:
    if argv[:1] == ["--against"] and len(argv) in (2, 3):
        return against_rc(argv[1], argv[2] if len(argv) == 3 else None)
    files = (MAIN,) + COMPILER_COMPONENTS
    bad = subset_selftest()
    subset = [p for f in files for p in subset_problems(f, (_REPO / f).read_text(encoding="utf-8"))]
    for p in subset:
        print(f"  FAIL  bootstrap subset: {p}")
    if not subset:
        print(f"  PASS  bootstrap subset: {len(files)} compiler files use || / && only in forms both drivers accept")
    bad += len(subset)
    src = compiler_library().decode("utf-8")
    bad += selftest(src)
    found = problems(src)
    for p in found:
        print(f"  FAIL  {p}")
    if not found:
        n = len(returned_ids(src, MAP_FNS))
        parts = len(PART_MAP.findall(src))
        print(f"  PASS  {n} intrinsic ids unique, each with exactly one emit arm (fall-through id {FALLTHROUGH_ID});"
              f" {len(returned_ids(src, PART_MAP.findall(src)))} part ids over {parts} part maps")
    bad += words_rc() + parts_rc(files)
    bad += folders_rc()
    return 1 if (found or bad) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
