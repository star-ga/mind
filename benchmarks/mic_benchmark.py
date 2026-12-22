#!/usr/bin/env python3
"""
MIC vs JSON vs TOML Benchmark
Compares token efficiency, file size, and parse speed

It also holds the fixture rules of mic_map_benchmark_v2.py: every payload that the
maintained benchmark measures must be accepted by the rules of its format's parser
before a size or token figure is published for it.  An id reference that points at a
value which does not exist yet (or never will) is a FAIL, never a dropped row.  The
mic@2 rules mirror src/ir/compact/v2/parse.rs: ids are implicit and sequential from 0
over `a`, `p` and node lines together; a node input must be an earlier id; the output
id must name an existing value; type refs must name a defined type.

Self-check with planted mutants:  python3 benchmarks/mic_benchmark.py --check-fixtures

// shortcut: MIC-B and the mic@1 benchmark dialect are checked for id references
// only (not for the full production grammar); upgrade when the compiler parsers
// are callable from Python.
"""

import json
import re
import sys
import time
from typing import Any

try:
    import toml
    HAS_TOML = True
except ImportError:
    HAS_TOML = False

# Sample IR module - simple neural network layer
SAMPLE_IR = {
    "version": 1,
    "symbols": ["input", "weight", "bias", "output"],
    "types": [
        {"id": 0, "dtype": "f32", "shape": [None, 784]},
        {"id": 1, "dtype": "f32", "shape": [784, 256]},
        {"id": 2, "dtype": "f32", "shape": [256]},
        {"id": 3, "dtype": "f32", "shape": [None, 256]},
    ],
    "nodes": [
        {"id": 0, "op": "param", "symbol": 0, "type": 0},
        {"id": 1, "op": "param", "symbol": 1, "type": 1},
        {"id": 2, "op": "param", "symbol": 2, "type": 2},
        {"id": 3, "op": "matmul", "inputs": [0, 1], "type": 3},
        {"id": 4, "op": "add", "inputs": [3, 2], "type": 3},
        {"id": 5, "op": "relu", "inputs": [4], "type": 3},
    ],
    "outputs": [5]
}

# Equivalent MIC format
SAMPLE_MIC = """mic@1
S0 "input"
S1 "weight"
S2 "bias"
S3 "output"
T0 [f32;B,784]
T1 [f32;784,256]
T2 [f32;256]
T3 [f32;B,256]
N0 param S0 T0
N1 param S1 T1
N2 param S2 T2
N3 matmul N0 N1 T3
N4 add N3 N2 T3
N5 relu N4 T3
O N5
"""

def count_tokens(text):
    """Approximate token count (GPT-style tokenization estimate)"""
    # Rough estimate: ~4 chars per token for code
    return len(text) // 4

def benchmark_format(name, serialize_fn, parse_fn, data, iterations=1000):
    """Benchmark a format"""
    # Serialize
    start = time.perf_counter()
    for _ in range(iterations):
        serialized = serialize_fn(data)
    serialize_time = (time.perf_counter() - start) / iterations * 1000  # ms
    
    # Parse
    start = time.perf_counter()
    for _ in range(iterations):
        parsed = parse_fn(serialized)
    parse_time = (time.perf_counter() - start) / iterations * 1000  # ms
    
    size = len(serialized) if isinstance(serialized, (str, bytes)) else len(str(serialized))
    tokens = count_tokens(serialized if isinstance(serialized, str) else serialized.decode())
    
    return {
        "name": name,
        "size_bytes": size,
        "tokens": tokens,
        "serialize_ms": serialize_time,
        "parse_ms": parse_time,
    }

def mic_serialize(data):
    """Serialize to MIC format"""
    lines = ["mic@1"]
    for i, sym in enumerate(data["symbols"]):
        lines.append(f'S{i} "{sym}"')
    for t in data["types"]:
        shape = ",".join("B" if s is None else str(s) for s in t["shape"])
        lines.append(f'T{t["id"]} [{t["dtype"]};{shape}]')
    for n in data["nodes"]:
        if n["op"] == "param":
            lines.append(f'N{n["id"]} param S{n["symbol"]} T{n["type"]}')
        elif n["op"] in ("matmul", "add"):
            inputs = " ".join(f'N{i}' for i in n["inputs"])
            lines.append(f'N{n["id"]} {n["op"]} {inputs} T{n["type"]}')
        elif n["op"] == "relu":
            lines.append(f'N{n["id"]} relu N{n["inputs"][0]} T{n["type"]}')
    for o in data["outputs"]:
        lines.append(f'O N{o}')
    return "\n".join(lines)

def mic_parse(text):
    """Parse MIC format (simplified)"""
    result = {"symbols": [], "types": [], "nodes": [], "outputs": []}
    for line in text.strip().split("\n"):
        if line.startswith("mic@"):
            result["version"] = int(line[4:])
        elif line.startswith("S"):
            result["symbols"].append(line.split('"')[1])
        elif line.startswith("T"):
            result["types"].append(line)
        elif line.startswith("N"):
            result["nodes"].append(line)
        elif line.startswith("O"):
            result["outputs"].append(line)
    return result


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
    """Id references of the benchmark's MIC-B reference layout (patent I.5)."""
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


def check_fixtures() -> int:
    """Check the payloads of mic_map_benchmark_v2.py, then its planted mutants."""
    import mic_map_benchmark_v2 as b
    check_all(ir=b.SAMPLE_IR_DICT, mic_v1=b.SAMPLE_MIC_V1_TEXT, mic_v2=b.SAMPLE_MIC_V2_TEXT,
              mic_b=b.serialize_mic_b(b.SAMPLE_IR_DICT), map_session=b.MAP_SESSION)
    selfcheck(b.SAMPLE_MIC_V2_TEXT, b.SAMPLE_IR_DICT)
    print("fixture check: ok (mic@1, mic@2, MIC-B, MAP module valid; 6 planted mutants red)")
    return 0


def main() -> int:
    """Print the MIC vs JSON vs TOML comparison."""
    if not HAS_TOML:
        print("Note: toml not installed, skipping TOML benchmarks")
    print("=" * 60)
    print("MIC vs JSON vs TOML Benchmark")
    print("=" * 60)
    print()

    # JSON benchmark
    json_result = benchmark_format(
        "JSON",
        lambda d: json.dumps(d),
        lambda s: json.loads(s),
        SAMPLE_IR
    )

    # JSON compact
    json_compact_result = benchmark_format(
        "JSON (compact)",
        lambda d: json.dumps(d, separators=(',', ':')),
        lambda s: json.loads(s),
        SAMPLE_IR
    )

    # MIC benchmark
    mic_result = benchmark_format(
        "MIC",
        mic_serialize,
        mic_parse,
        SAMPLE_IR
    )

    # TOML benchmark (if available)
    results = [json_result, json_compact_result, mic_result]

    if HAS_TOML:
        # TOML needs string keys
        toml_data = json.loads(json.dumps(SAMPLE_IR))
        toml_result = benchmark_format(
            "TOML",
            lambda d: toml.dumps(d),
            lambda s: toml.loads(s),
            toml_data
        )
        results.append(toml_result)

    # Print results
    print(f"{'Format':<15} {'Size (bytes)':<14} {'Tokens':<10} {'Serialize':<12} {'Parse':<10}")
    print("-" * 60)

    for r in results:
        print(f"{r['name']:<15} {r['size_bytes']:<14} {r['tokens']:<10} {r['serialize_ms']:.3f} ms     {r['parse_ms']:.3f} ms")

    print()
    print("=" * 60)
    print("Comparison vs JSON")
    print("=" * 60)

    json_size = json_result["size_bytes"]
    json_tokens = json_result["tokens"]

    for r in results:
        size_ratio = json_size / r["size_bytes"]
        token_ratio = json_tokens / r["tokens"]
        print(f"{r['name']:<15} Size: {size_ratio:.2f}x  Tokens: {token_ratio:.2f}x")

    print()
    print("=" * 60)
    print("Sample Outputs")
    print("=" * 60)

    print("\n--- MIC Format ---")
    print(mic_serialize(SAMPLE_IR))

    print("\n--- JSON Format ---")
    print(json.dumps(SAMPLE_IR, indent=2)[:500] + "...")

    print()
    print("=" * 60)
    print("MIC Advantages for AI Agents")
    print("=" * 60)
    print(f"- Token reduction: {json_tokens / mic_result['tokens']:.1f}x fewer tokens than JSON")
    print(f"- Size reduction: {json_size / mic_result['size_bytes']:.1f}x smaller than JSON")
    print("- Line-oriented: easy git diffs, one node per line")
    print("- Stable IDs: safe for incremental patching")
    print("- Human readable: no nested brackets/braces")
    return 0


if __name__ == "__main__":
    sys.exit(check_fixtures() if sys.argv[1:] == ["--check-fixtures"] else main())
