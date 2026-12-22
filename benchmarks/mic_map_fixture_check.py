"""Fixture validity gate for the MIC/MAP size benchmark.

Every payload that mic_map_benchmark_v2.py measures must be accepted by the
rules of its format's parser before a size or token figure is published for
it.  An id reference that points at a value which does not exist yet (or never
will) is a FAIL, never a dropped row.  The mic@2 rules below mirror
src/ir/compact/v2/parse.rs: ids are implicit and sequential from 0 over
`a`, `p` and node lines together; a node input must be an earlier id; the
output id must name an existing value; type refs must name a defined type.

Run alone (self-check with planted mutants):  python3 benchmarks/mic_map_fixture_check.py
Called from mic_map_benchmark_v2.py before any number is written.

// shortcut: MIC-B and the mic@1 benchmark dialect are checked for id references
// only (not for the full production grammar); upgrade when the compiler parsers
// are callable from Python.
"""
from __future__ import annotations

import re
import sys
from typing import Any

_ARITY = {"m": 2, "+": 2, "-": 2, "*": 2, "/": 2, "r": 1, "s": 1, "sig": 1,
          "th": 1, "gelu": 1, "ln": 1, "t": 1}


class FixtureError(ValueError):
    """A payload breaks a reference rule of its format."""


def parse_mic2(text: str) -> dict[str, Any]:
    """Parse mic@2 text with the production reference rules; raise FixtureError."""
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    if not lines or lines[0] != "mic@2":
        raise FixtureError("mic@2: missing or wrong header")
    types: list[tuple[str, list[str]]] = []
    values: list[dict[str, Any]] = []
    output = None
    for no, line in enumerate(lines[1:], start=2):
        if output is not None:
            raise FixtureError(f"mic@2:{no}: content after output line")
        tok = line.split()
        head = tok[0]
        if head == "O":
            if len(tok) != 2 or not tok[1].isdigit():
                raise FixtureError(f"mic@2:{no}: invalid output line")
            if int(tok[1]) >= len(values):
                raise FixtureError(
                    f"mic@2:{no}: output references undefined value {tok[1]} "
                    f"(max: {len(values) - 1})")
            output = int(tok[1])
        elif head in ("a", "p"):
            if len(tok) != 3 or not re.fullmatch(r"T\d+", tok[2]):
                raise FixtureError(f"mic@2:{no}: invalid {head} line")
            if int(tok[2][1:]) >= len(types):
                raise FixtureError(f"mic@2:{no}: type {tok[2]} not defined")
            values.append({"kind": head, "name": tok[1], "type": int(tok[2][1:])})
        elif re.fullmatch(r"T\d+", head):
            if int(head[1:]) != len(types) or len(tok) < 2:
                raise FixtureError(f"mic@2:{no}: type indices must be sequential")
            types.append((tok[1], tok[2:]))
        else:
            ins = [int(t) for t in tok[1:] if t.isdigit()]
            for i in ins:
                if i >= len(values):
                    raise FixtureError(
                        f"mic@2:{no}: forward reference: input {i} not yet "
                        f"defined (current max: {len(values) - 1})")
            if head not in _ARITY:
                raise FixtureError(f"mic@2:{no}: unknown opcode: {head}")
            if len(ins) != _ARITY[head]:
                raise FixtureError(f"mic@2:{no}: opcode '{head}' needs {_ARITY[head]} inputs")
            values.append({"kind": "node", "op": head, "inputs": ins})
    if output is None:
        raise FixtureError("mic@2: missing output line")
    return {"types": types, "values": values, "output": output}


def check_mic2_equals_ir(text: str, ir: dict[str, Any]) -> None:
    """The parsed mic@2 graph must be the graph of the reference IR dict."""
    g = parse_mic2(text)
    opmap = {"matmul": "m", "add": "+", "relu": "r"}
    want_types = [(t["dtype"], ["B" if d is None else str(d) for d in t["shape"]])
                  for t in ir["types"]]
    if g["types"] != want_types:
        raise FixtureError("mic@2: type table differs from the reference IR")
    if len(g["values"]) != len(ir["nodes"]) or g["output"] != ir["outputs"][0]:
        raise FixtureError("mic@2: value count or output differs from the reference IR")
    for v, n in zip(g["values"], ir["nodes"]):
        if n["op"] == "param":
            ok = (v["kind"] == "p" and v["name"] == ir["symbols"][n["symbol"]]
                  and v["type"] == n["type"])
        else:
            ok = v["kind"] == "node" and v["op"] == opmap[n["op"]] and v["inputs"] == n["inputs"]
        if not ok:
            raise FixtureError(f"mic@2: value {n['id']} differs from the reference IR")


def check_mic1_refs(text: str, label: str = "mic@1") -> None:
    """Id references of the benchmark's mic@1 dialect (S/T/N lines, N inputs, O)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines or lines[0] != "mic@1":
        raise FixtureError(f"{label}: missing or wrong header")
    counts = {"S": 0, "T": 0, "N": 0}
    done = False
    for no, line in enumerate(lines[1:], start=2):
        tok = line.split()
        m = re.fullmatch(r"([STN])(\d+)", tok[0])
        if m:
            kind, idx = m.group(1), int(m.group(2))
            if idx != counts[kind]:
                raise FixtureError(f"{label}:{no}: {kind} ids must be sequential")
            if kind == "N":
                for ref in tok[2:]:
                    r = re.fullmatch(r"([STN])(\d+)", ref)
                    if r and int(r.group(2)) >= counts[r.group(1)]:
                        raise FixtureError(f"{label}:{no}: undefined reference {ref}")
            counts[kind] += 1
        elif tok[0] == "O":
            r = re.fullmatch(r"N(\d+)", tok[1]) if len(tok) == 2 else None
            if not r or int(r.group(1)) >= counts["N"]:
                raise FixtureError(f"{label}:{no}: output references undefined value")
            done = True
        else:
            raise FixtureError(f"{label}:{no}: unknown line {tok[0]}")
    if not done:
        raise FixtureError(f"{label}: missing output line")


def check_map_session(session: str) -> None:
    """The module a MAP session loads must have valid references.

    This does not make the session itself a valid transcript (see the labels in
    the benchmark README); it only refuses a module with dangling ids.
    """
    m = re.search(r"<<EOF\n(.*?)\nEOF", session, re.S)
    if not m:
        raise FixtureError("map_session: no embedded module found")
    check_mic1_refs(m.group(1) + "\n", "map_session module")


def uleb128(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _uleb(buf: bytes, pos: int) -> tuple[int, int]:
    val = shift = 0
    while True:
        if pos >= len(buf):
            raise FixtureError("mic-b: truncated varint")
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not b & 0x80:
            return val, pos
        shift += 7


def check_micb_refs(blob: bytes) -> None:
    """Id references of the benchmark's MIC-B reference layout."""
    if blob[:5] != b"MICB\x02":
        raise FixtureError("mic-b: bad magic or version")
    pos = 5
    nstr, pos = _uleb(blob, pos)
    for _ in range(nstr):
        n, pos = _uleb(blob, pos)
        pos += n
    nsym, pos = _uleb(blob, pos)
    for _ in range(nsym):
        i, pos = _uleb(blob, pos)
        if i >= nstr:
            raise FixtureError("mic-b: symbol string index out of range")
    ntyp, pos = _uleb(blob, pos)
    for _ in range(ntyp):
        pos += 1  # dtype byte
        rank, pos = _uleb(blob, pos)
        for _ in range(rank):
            i, pos = _uleb(blob, pos)
            if i >= nstr:
                raise FixtureError("mic-b: dim string index out of range")
    nval, pos = _uleb(blob, pos)
    for vid in range(nval):
        if pos >= len(blob):
            raise FixtureError("mic-b: truncated value table")
        tag = blob[pos]
        pos += 1
        if tag == 0x01:
            s, pos = _uleb(blob, pos)
            t, pos = _uleb(blob, pos)
            if s >= nstr or t >= ntyp:
                raise FixtureError(f"mic-b: value {vid} has a bad name or type index")
        elif tag == 0x02:
            pos += 1  # opcode byte
            nin, pos = _uleb(blob, pos)
            for _ in range(nin):
                i, pos = _uleb(blob, pos)
                if i >= vid:
                    raise FixtureError(f"mic-b: value {vid} forward reference to {i}")
        else:
            raise FixtureError(f"mic-b: value {vid} has unknown tag {tag}")
    out, pos = _uleb(blob, pos)
    if out >= nval or pos != len(blob):
        raise FixtureError("mic-b: output id out of range or trailing bytes")


def check_all(*, ir: dict[str, Any], mic_v1: str, mic_v2: str, mic_b: bytes,
              map_session: str) -> None:
    """Raise FixtureError on the first invalid sample."""
    check_mic1_refs(mic_v1)
    check_mic2_equals_ir(mic_v2, ir)
    check_micb_refs(mic_b)
    check_map_session(map_session)


def _expect_red(name: str, fn, *args) -> None:
    try:
        fn(*args)
    except FixtureError:
        return
    raise AssertionError(f"planted mutant not caught: {name}")


def selfcheck(mic_v2: str, ir: dict[str, Any]) -> None:
    """Planted mutants must turn the gate red (the gate is not known to work until it fails)."""
    if "r 4\nO 5" not in mic_v2:
        raise AssertionError("selfcheck expects the corrected sample")
    for name, bad in {
        "self-reference": mic_v2.replace("+ 3 2", "+ 4 2"),
        "output past end": mic_v2.replace("O 5", "O 6"),
        "swapped operand": mic_v2.replace("+ 3 2", "+ 2 3"),
        "forward ref": mic_v2.replace("r 4", "r 5"),
        "undefined type": mic_v2.replace("p bias T2", "p bias T9"),
    }.items():
        _expect_red(name, check_mic2_equals_ir, bad, ir)
    _expect_red("old fixture", check_mic2_equals_ir,
                mic_v2.replace("+ 3 2", "+ 4 2").replace("r 4", "r 5").replace("O 5", "O 6"), ir)


def main() -> int:
    sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    import mic_map_benchmark_v2 as b
    check_all(ir=b.SAMPLE_IR_DICT, mic_v1=b.SAMPLE_MIC_V1_TEXT, mic_v2=b.SAMPLE_MIC_V2_TEXT,
              mic_b=b.serialize_mic_b(b.SAMPLE_IR_DICT), map_session=b.MAP_SESSION)
    selfcheck(b.SAMPLE_MIC_V2_TEXT, b.SAMPLE_IR_DICT)
    print("fixture check: ok (mic@1, mic@2, MIC-B, MAP module valid; 6 planted mutants red)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
