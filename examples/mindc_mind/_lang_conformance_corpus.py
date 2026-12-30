"""The corpus side of the language conformance gate: the constants, the loaders of ROWS.tsv and KNOWN_GAPS.tsv and the
compiler lookup. A part of lang_conformance_gate.py, moved unchanged out of it to keep each file under 400 lines. It also has
the reader of the native canary programs (_native_canary_table.py)."""
from __future__ import annotations

import os
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]

CORPUS = REPO / "tests" / "lang_conformance"
STATUS = REPO / "docs" / "lang-conformance-status.md"
LATER = "later"  # check accepts a form of 0.10.8 with the warning LATER_TEXT; its rows have a count of their own
LATER_GAP = (LATER, "check warns")
LATER_TEXT = "release 0.11 refuses it"
LATER_MOST = 1  # the rows of this class: lower it with each row that goes, never raise it
CLASSES = ("conformance-gap", "native-only-gap", "loose", "unkeyed-refusal", LATER)
ROW_FIELDS = ("id", "check", "build", "exit", "stdout", "code", "spec", "construct")
GAP_FIELDS = ("id", "class", "key")
TIMEOUTS = {"check": 60, "build": 120, "run": 10}
CHECK_STATUS = {0: "accept", 1: "reject"}
BUILD_REFUSAL = (1, 3)  # compilation error, native backend refusal

class CorpusError(Exception):
    pass


def resolve_mindc() -> pathlib.Path | None:
    raw = os.environ.get("MINDC_BIN")
    path = pathlib.Path(raw) if raw else REPO / "target" / "release" / "mindc"
    return path if path.is_file() and os.access(path, os.X_OK) else None


def _tsv(path: pathlib.Path, fields: tuple[str, ...]) -> list[dict]:
    """Rows of a tab-separated file with a header line; blank lines and `#` lines are not rows."""
    if not path.is_file():
        raise CorpusError(f"{path.name}: file is missing")
    lines = path.read_text(encoding="utf-8").splitlines()
    body = [ln for ln in lines if ln and not ln.startswith("#")]
    if not body or tuple(body[0].split("\t")) != fields:
        raise CorpusError(f"{path.name}: header must be {' '.join(fields)}")
    rows = []
    for n, ln in enumerate(body[1:], 2):
        cells = ln.split("\t")
        if len(cells) != len(fields):
            raise CorpusError(f"{path.name}: data line {n} has {len(cells)} fields, not {len(fields)}")
        rows.append(dict(zip(fields, cells)))
    return rows


def load_rows(corpus: pathlib.Path) -> list[dict]:
    rows = _tsv(corpus / "ROWS.tsv", ROW_FIELDS)
    seen = set()
    for r in rows:
        rid = r["id"]
        if rid in seen:
            raise CorpusError(f"ROWS.tsv: row {rid} is given twice")
        seen.add(rid)
        if not re.fullmatch(r"[a-z0-9-]+/[A-Za-z0-9_]+", rid) or not (corpus / f"{rid}.mind").is_file():
            raise CorpusError(f"ROWS.tsv: row {rid} names no program {rid}.mind")
        if r["check"] not in ("accept", "reject") or r["build"] not in ("accept", "reject"):
            raise CorpusError(f"ROWS.tsv: row {rid}: check and build are accept or reject")
        if r["check"] == "reject" and r["build"] != "reject":
            raise CorpusError(f"ROWS.tsv: row {rid}: a reject row has build reject")
        if r["build"] == "reject" and (r["exit"] != "-" or r["stdout"] != "-"):
            raise CorpusError(f"ROWS.tsv: row {rid}: a row with build reject has no run value")
        if r["check"] == "accept" and r["code"] != "-":
            raise CorpusError(f"ROWS.tsv: row {rid}: an accept row names no error code")
        if r["exit"] != "-" and not (r["exit"].isdigit() and int(r["exit"]) <= 255):
            raise CorpusError(f"ROWS.tsv: row {rid}: exit is 0..255 or -")
        if r["stdout"] != "-" and not re.fullmatch(r"(?:[^\\]|\\[\\nt])*", r["stdout"]):  # the form of stdout_field
            raise CorpusError(f"ROWS.tsv: row {rid}: stdout is - or a text with the escapes \\\\, \\n and \\t")
        if r["code"] != "-" and not re.fullmatch(r"E\d{4}", r["code"]):
            raise CorpusError(f"ROWS.tsv: row {rid}: code is E#### or -")
    on_disk = {str(p.relative_to(corpus).with_suffix("")) for p in corpus.glob("*/*.mind")}
    if on_disk - seen:
        raise CorpusError(f"ROWS.tsv: programs with no row: {', '.join(sorted(on_disk - seen))}")
    first: dict[bytes, str] = {}  # a twin would count one gap two times
    for r in rows:
        text = (corpus / f"{r['id']}.mind").read_bytes()
        if text in first:
            raise CorpusError(f"ROWS.tsv: rows {first[text]} and {r['id']} have byte-equal programs")
        first[text] = r["id"]
    return rows


def load_gaps(corpus: pathlib.Path) -> tuple[dict[str, tuple[str, str]], int]:
    rows = _tsv(corpus / "KNOWN_GAPS.tsv", GAP_FIELDS)
    gaps = {}
    for g in rows:
        if g["id"] in gaps:
            raise CorpusError(f"KNOWN_GAPS.tsv: row {g['id']} is listed twice")
        if g["class"] not in CLASSES or not g["key"]:
            raise CorpusError(f"KNOWN_GAPS.tsv: row {g['id']}: class is one of {', '.join(CLASSES)}, key is not empty")
        gaps[g["id"]] = (g["class"], g["key"])
    return gaps, len(gaps)


# ---- the reader of the native canary programs ----
TOKEN = re.compile(r'\s+|//[^\n]*|("(?:[^"\\]|\\.)*"|\x27(?:[^\x27\\]|\\.)\x27|\d[\d_]*(?:\.\d+)?[eE][+-]?\d+|'
                   r'\d[\d_]*\.\d+|\d[\d_]*|[A-Za-z_]\w*|->|[=!<>]=|&&|\|\||<<|>>|\.\.|'
                   r'[-+*/%]=|[-+*/%&|^~!<>=(){}\[\],;:.])')
LEVELS = (("||",), ("&&",), ("==", "!=", "<", "<=", ">", ">="), ("|",), ("^",), ("&",), ("<<", ">>"), ("+", "-"), ("*", "/", "%"))


class Program:
    """A reader of the gated programs: .used holds the forms, with value types, of each function that main reaches."""

    def __init__(self, text: str) -> None:
        self.toks, self.i, at = [], 0, 0
        while at < len(text):
            m = TOKEN.match(text, at)
            if not m:
                raise CorpusError(f"no token at {text[at:at + 20]!r}")
            self.toks += [m.group(1)] if m.group(1) else []
            at = m.end()
        self.toks.append("<end>")
        self.used, self.fns, self.consts, self.env, self.cond, todo, seen = set(), {}, {}, {}, False, ["main"], set()
        self.records: dict[str, dict[str, str]] = {}  # struct name: the type of each field
        self.items()
        while todo:
            name = todo.pop()
            if name in self.fns and name not in seen:
                seen.add(name)
                self.calls: list[str] = []
                self.function(name)
                todo += self.calls

    def take(self, want: str = "") -> str:
        self.i += 1
        if want and self.toks[self.i - 1] != want or self.i > len(self.toks):
            raise CorpusError(f"{want!r} expected after {' '.join(self.toks[max(0, self.i - 9):self.i])!r}")
        return self.toks[self.i - 1]

    def got(self, tok: str) -> bool:
        hit = self.toks[self.i] == tok
        self.i += hit
        return hit

    def type(self) -> str:
        if not self.got("["):
            return self.take()
        while not self.got("]"):
            self.take()
        return "array"

    def items(self) -> None:
        """The constants and signatures of the top level; a body is read when main reaches it."""
        while (kind := self.take()) != "<end>":
            if kind == "const":
                name = self.take()
                self.consts[name] = self.type() if self.got(":") else "no type"
            elif kind == "fn":
                self.fns[self.toks[self.i]] = self.i + 1
            elif kind == "struct":
                self.records[self.toks[self.i]] = self.fields(self.i + 2)
            self.used |= {kind} & {"import", "export", "extern"}
            if kind in ("fn", "export", "extern", "struct", "enum"):
                while self.take() != "{":
                    pass
                depth = 1
                while depth:
                    depth += {"{": 1, "}": -1}.get(self.take(), 0)

    def fields(self, at: int) -> dict[str, str]:
        """The fields of the struct whose first field stands at token `at`; the place of the reader does not move."""
        back, self.i, out = self.i, at, {}
        while not self.got("}"):
            name = self.take()
            self.take(":")
            out[name] = self.type()
            self.got(",")
        self.i = back
        return out

    def kind(self, ty: str) -> str:
        """A type as the table writes it: each struct is a `record`."""
        return "record" if ty in self.records else ty

    def result(self, name: str) -> str:
        at = next(k for k in range(self.fns[name], len(self.toks)) if self.toks[k] in ("->", "{"))
        return self.toks[at + 1] if self.toks[at] == "->" else "unit"

    def function(self, name: str) -> None:
        self.i, self.env = self.fns[name], {}
        self.take("(")
        while not self.got(")"):
            arg = self.take()
            self.take(":")
            self.env[arg] = self.type()
            self.used.add(f"parameter {self.kind(self.env[arg])}")
            self.got(",")
        if self.got("->"):
            self.type()
        self.used.add(f"result {self.kind(self.result(name))}")
        self.block(self.result(name) != "unit")

    def block(self, value: bool) -> str:
        env, last = dict(self.env), "unit"
        self.take("{")
        while not self.got("}"):
            last = self.statement(value)
        self.env = env
        return last

    def statement(self, value: bool) -> str:
        tok, nxt = self.toks[self.i], self.toks[self.i + 1]
        form = {"while": "while", "for": "for", "break": "break", "continue": "continue", "return": "return"}.get(tok)
        if form:
            self.used.add(self.take())
        if tok == "let":
            self.let()
        elif tok == "while":
            self.condition()
            self.block(False)
        elif tok == "for":
            self.env[self.take()] = "i64"
            self.take("in")
            self.expr()
            self.take("..")
            self.expr()
            self.block(False)
        elif tok == "if":
            self.take()
            got = self.branches(value)
            self.used.add(f"if last value {self.kind(got)}" if value and self.toks[self.i] == "}" and got != "unit" else "if")
            return got
        elif form:
            if tok == "return" and self.toks[self.i] not in (";", "}"):
                self.expr()
        elif nxt in ("=", "+=", "-=", "*=", "/=", "%="):
            self.used.add(f"{self.kind(self.env[self.take()])} {self.take()}")
            self.expr()
        else:
            got = self.expr()
            if self.toks[self.i] in ("=", "+=", "-=", "*=", "/=", "%="):  # the place in front of it was a field
                self.used.add(f"field of a record {self.take()}")
                self.expr()
            return "unit" if self.got(";") else got
        self.got(";")
        return "unit"

    def let(self) -> None:
        self.take()
        self.used.add("let mut" if self.got("mut") else "let")
        name = self.take()
        ty = self.type() if self.got(":") else ""
        self.take("=")
        got = self.expr()
        self.used.add("let _" if name == "_" else f"local {self.kind(ty or got)}" + ("" if ty else " with no type"))
        self.used |= {"name bound again"} if name in self.env and name != "_" else set()
        self.env[name] = ty or got

    def condition(self) -> None:
        self.cond = True
        self.used.add(f"condition {self.expr()}")
        self.cond = False

    def branches(self, value: bool) -> str:
        self.condition()
        got = self.block(value)
        if self.got("else"):
            nested = self.got("if")
            self.used.add("else if" if nested else "else")
            other = self.branches(value) if nested else self.block(value)
            got = other if got == "unit" else got
        return got

    def expr(self, level: int = 0) -> str:
        if level == len(LEVELS):
            return self.unary()
        left = self.expr(level + 1)
        while (op := self.toks[self.i]) in LEVELS[level]:
            self.take()
            self.expr(level + 1)
            self.used.add(f"{'condition' if self.cond else 'value'} {op}" if level < 2 else f"{left} {op}")
            left = "bool" if level < 3 else left
        return left

    def unary(self) -> str:
        op = self.toks[self.i]
        if op in ("-", "!", "~"):
            self.take()
            literal = self.toks[self.i][0].isdigit()
            got = self.unary()
            self.used.add(f"{op} literal {got}" if literal else f"{op} {got}")
            return got
        got = self.primary()
        while self.toks[self.i] in ("[", ".", "as"):
            how = self.take()
            if how == "[":
                self.expr()
                self.take("]")
                self.used.add("index")
                got = "i64"
            else:
                name, record = self.type(), self.records.get(got)
                self.used.add(f"cast {got} {name}" if how == "as" else "field of a record" if record else f"field {name}")
                got = name if how == "as" else record[name] if record else "i64"
        return got

    def primary(self) -> str:
        tok = self.take()
        if tok == "(":
            got = self.expr()
            self.take(")")
            return got
        if tok == "[":
            while not self.got("]"):
                self.expr()
                self.got(",")
            return "array"
        if tok == "if":
            outer, self.cond = self.cond, False
            got = self.branches(True)
            self.cond = outer
            self.used.add(f"if value {self.kind(got)}")
            return got
        if tok[0] == "'" or re.fullmatch(r"\d.*[eE].*", tok):
            got = "i64" if tok[0] == "'" else "f64"
            self.used.add("literal character" if got == "i64" else "literal f64 with an exponent")
            return got
        if tok[0] == '"' or tok[0].isdigit() or tok in ("true", "false"):
            got = "String" if tok[0] == '"' else "bool" if tok[0] in "tf" else "f64" if "." in tok else "i64"
            self.used |= {f"literal {tok if got == 'bool' else got}"} | {f"escape {e}" for e in re.findall(r"\\.", tok)}
            return got
        if self.got("("):
            return self.call(tok)
        if tok in self.records and self.got("{"):
            while not self.got("}"):
                self.take()
                self.take(":")
                self.expr()
                self.got(",")
            self.used.add("literal record")
            return tok
        self.used |= {f"constant {self.consts[tok]}"} if tok in self.consts and tok not in self.env else set()
        return self.env.get(tok) or self.consts.get(tok) or tok

    def call(self, name: str) -> str:
        outer, self.cond, args = self.cond, False, []
        while not self.got(")"):
            args.append(self.expr())
            self.got(",")
        self.cond = outer
        self.calls.append(name)
        self.used |= {f"print {a}" for a in args} if name == "print" else {"call user" if name in self.fns else f"call {name}"}
        return self.result(name) if name in self.fns else "f64" if name.endswith("to_f64") else "i64"
