"""The corpus side of the language conformance gate: the constants, the loaders of ROWS.tsv and KNOWN_GAPS.tsv and the
compiler lookup. A part of lang_conformance_gate.py, moved unchanged out of it to keep each file under 400 lines."""
from __future__ import annotations

import os
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]

CORPUS = REPO / "tests" / "lang_conformance"
STATUS = REPO / "docs" / "lang-conformance-status.md"
CLASSES = ("conformance-gap", "native-only-gap", "loose", "unkeyed-refusal")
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
