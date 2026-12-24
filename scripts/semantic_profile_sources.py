"""The source side of semantic_profile.py: the committed tables, the constructs they list, the profile rule, the programs
that a gate runs and the rule when a program uses a construct.
Every reader takes the root of a tree: the self-test plants in a copy. A source with no row raises CorpusError."""
from __future__ import annotations

import ast
import contextlib
import dataclasses
import functools
import hashlib
import os
import pathlib
import re
import sys
import tomllib

HERE = pathlib.Path(__file__).resolve().parent
REPO, MM = HERE.parent, "examples/mindc_mind"
sys.path[:0] = [str(HERE), str(REPO / MM)]
sys.dont_write_bytecode = True  # the tree tracks no Python build products

import native_lane_op_differential_smoke as opdiff  # noqa: E402
from _lang_conformance_corpus import CorpusError, load_gaps, load_rows  # noqa: E402
from _native_canary_table import IMPORT, fixture_roots, fn_text, inventory_error, load_table, reference, source_text  # noqa: E402
from _value_shape_data import EXIT_CASES_BASE, HOST_REFUSES  # noqa: E402
from lang_conformance_cd_gate import load_gaps as load_cd_gaps  # noqa: E402
from workflow_scan import workflow_jobs  # noqa: E402

CORPUS, FIXTURES, NATIVE_ONLY = "tests/lang_conformance", "tests/cross_substrate_identity", "tests/native_canaries/fixtures"
CANARIES, SHAPES = f"{MM}/testdata/native_canaries/NATIVE_CANARIES.tsv", f"{MM}/native_lane_value_shapes_smoke.py"
SHAPE_ROWS = (f"{MM}/testdata/native_libc_rows/ROWS.txt", f"{MM}/testdata/guard_run_rows/ROWS.txt")
COVERAGE, INTRINSICS, DETERMINISM = "docs/identity_coverage.toml", "src/intrinsics.rs", "docs/determinism.md"
AST, SCALARS, TENSOR_OPS, FP_MODE = "src/ast/mod.rs", "src/types/value.rs", "src/ops/core_v1.rs", "src/ir/fp_mode.rs"
SEED, LANE_ROWS = f"--compiler {MM}/testdata/selfhost_loop_bounded/stage1.elf", "tests/native_lane_refusal_keys.rs"
LANE_KEYS, CI, XSI = f"{MM}/testdata/lane_keys.txt", ".github/workflows/ci.yml", "cross_substrate_identity"  # the job, on 2 machines
TARGETS = ("check", "check-mind", "native-x86-64", "mlir-x86-64", "mlir-arm64", "interpreter")
MLIR, MACHINES = ("mlir-x86-64", "mlir-arm64"), tuple((XSI, line) for line in (
    "runs-on: ${{ matrix.runner }}", "runner: ubuntu-24.04 substrate: avx2", "runner: ubuntu-24.04-arm substrate: neon"))
NO_CODE, CPU_ONLY = "no-code", "The open-source `mindc` in this repo emits for the CPU."

EXAMPLES = ".github/actions/std-example-programs"
# Gate key -> (what it reads, what a green row proves, the gate, ((job of ci.yml, end of its command, other texts), ...)).
GATES = {
    "LC": (f"{CORPUS}/ROWS.tsv, KNOWN_GAPS.tsv", "check, native build and run give the verdict of the specification",
           f"{MM}/lang_conformance_gate.py", (("mindcraft_self_host", f"{MM}/lang_conformance_gate.py"),)),
    "CD": (f"{CORPUS}/ROWS.tsv, CD_KNOWN_GAPS.tsv", "the check driver written in MIND gives the check verdict",
           f"{MM}/lang_conformance_cd_gate.py", (("mindcraft_self_host", f"{MM}/lang_conformance_cd_gate.py"),)),
    "OD": (f"{MM}/native_lane_op_differential_smoke.py", "native (bounded), MLIR and interpreter give the value of a model",
           f"{MM}/native_lane_op_differential_smoke.py", (("mindcraft_self_host", f"{MM}/native_lane_op_differential_smoke.py {SEED}"),
            (XSI, f"native_lane_op_differential_smoke.py --paths mlir,eval {SEED}", "if: matrix.substrate == 'neon'"))),
    "VS": (f"{SHAPES}, _value_shape_data.py", "native (bounded) and MLIR images give a value computed on its own",
           SHAPES, tuple(("mindcraft_self_host", f"{SHAPES} --shard {k}/3 {SEED}") for k in (1, 2, 3))),
    "NC": (CANARIES, "a gated fixture gives the reference output; a refused one the listed key",
           f"{MM}/native_canary_gate.py", (("mindcraft_self_host", f"{MM}/native_canary_gate.py"),)),
    "XS": (f"{FIXTURES}/*/reference_hashes.toml", "MLIR output has the committed hash on x86-64 and on arm64",
           "tests/cross_substrate_identity.rs", ((XSI, "--test cross_substrate_identity -- --nocapture", "cargo test"), *MACHINES)),
    "NM": (f"{NATIVE_ONLY}/*/reference_hashes.toml", "MLIR output has the hash of the reference file on x86-64 and on arm64",
           f"{MM}/native_canary_gate.py", ((XSI, "native_canary_gate.py --route mlir", "if: ${{ !cancelled() }}"), *MACHINES)),
    "EX": ("examples/<name>/main.mind, the names that the gate runs", "the MLIR image exits with 0 and prints the known answer",
           f"{EXAMPLES}/action.yml", (("std_mind_programs", f"uses: ./{EXAMPLES}"),)),
}

FLOAT = r"(?<![A-Za-z0-9])(?:bf16|f16|f32|f64)(?![A-Za-z0-9])"
INT = r"(?<![A-Za-z0-9_])(?:[iu](?:8|16|32|64|size))(?![A-Za-z0-9_])"
Q16 = r"(?i)(?<![A-Za-z0-9])q16(?![A-Za-z0-9])"
# A step that keeps the status of a red command (`|| fail=1`, a trap) and ends with it: no line sets it back or ends before.
KEEPS = (r"run: \|\n +(set \+e; fail=0; trap 'fail=1' ERR|fail=0)( +#.*)?\n"
         r"((?!.*(fail=(?!1\b)|\bexit(?! 1\b))).*\n)*? +exit \$fail\n(?! {10})")
REDUCTIONS = ("Sum", "Mean", "Dot", "MatMul", "Conv2d")
RULE = """The profile of a construct is read from its text (a program or a module without comments and strings; for a
kernel, an intrinsic, a type and an operator the name and the operand class). The first rule that holds decides, the
weakest contract first:

1. `relaxed`: it calls an operation that `src/ir/fp_mode.rs` does not hold strict: a name of its lists of relaxed or
   not reproducible calls, or a tensor reduction or contraction (sum, mean, dot, matmul, conv2d) on floats;
2. `float-strict`: it names `f16`, `bf16`, `f32` or `f64`, or holds a float literal;
3. `q16`: it names `q16`, the fixed-point type, and no float;
4. `strict-int`: all other text. No value in it is a float.

An operator or a tensor operation has one row for each operand class, thus it can stand in more than one profile."""


@dataclasses.dataclass(frozen=True)
class Construct:
    name: str
    profile: str
    what: str
    kind: str  # program, op, type, std, kernel, intrinsic, tensor-op
    token: str = ""  # the text that names it in a program
    aliases: tuple[str, ...] = ()  # the rows of ROWS.tsv that are about it, by the name of the row
    workload: str = ""
    native_only: bool = False


@dataclasses.dataclass(frozen=True)
class Proof:
    """One program that a gate runs, with the targets where the gate demands the right value."""
    key: str
    test: str
    text: str
    targets: tuple[str, ...]


def read(root: pathlib.Path, rel: str) -> str:
    path = root / rel
    if not path.is_file():
        raise CorpusError(f"{rel}: file is missing")
    text = path.read_text(encoding="utf-8", errors="replace")  # one row of the corpus is about bytes that are not UTF-8
    if not text.strip():
        raise CorpusError(f"{rel}: file is empty")
    return text


def some(rows, what: str):
    if not rows:
        raise CorpusError(f"{what}: no row")
    return rows


@functools.lru_cache(maxsize=None)
def code_of(text: str) -> str:
    """The text of a MIND program without comments and without the inside of strings."""
    return re.sub(r'"(?:[^"\\\n]|\\.)*"|//[^\n]*', lambda m: '""' if m.group(0)[0] == '"' else "", text)


def relaxed_calls(root: pathlib.Path) -> frozenset[str]:
    text = read(root, FP_MODE)
    names: set[str] = set()
    for const in ("RELAXED_F32_INTRINSICS", "RELAXED_RUNTIME_F32_EXTERNS", "NONSTRICT_BARE_BUILTINS"):
        if not (found := re.search(r"const %s: &\[&str\] = &\[(.*?)\];" % const, text, re.S)):
            raise CorpusError(f"{FP_MODE}: no list {const}")
        names |= set(re.findall(r'"(\w+)"', found.group(1)))
    if gone := [op for op in REDUCTIONS if f"Instr::{op}" not in text]:
        raise CorpusError(f"{FP_MODE}: no rule for Instr::{gone[0]}")
    return frozenset(some(names, FP_MODE))


@functools.lru_cache(maxsize=None)
def profile_of(code: str, relaxed: frozenset[str]) -> str:
    """The one profile rule (RULE is its text)."""
    calls = set(re.findall(r"(\w+)\s*\(", code)) - set(re.findall(r"\bfn (\w+)", code))
    floats = re.search(FLOAT, code) or re.search(r"(?<![\w.])\d[\d_]*\.\d", code)
    if calls & relaxed or (floats and calls & {r.lower() for r in REDUCTIONS}):
        return "relaxed"
    return "float-strict" if floats else "q16" if re.search(Q16, code) else "strict-int"


def _enum(text: str, name: str) -> list[str]:
    body = re.search(r"pub enum %s \{(.*?)\n\}" % name, text, re.S)
    return some(re.findall(r"^    (\w+)(?:\(.*\))?,", body.group(1) if body else "", re.M), f"{AST} {name}")


def operators(root: pathlib.Path) -> list[Construct]:
    text, tokens = read(root, AST), {tag: tok for tok, tag in opdiff._OP_NAME.items()}
    short, out = {"shl": "left", "shr": "right"}, []
    for enum, prefix, classes in (("BinOp", "", ("strict-int", "float-strict")), ("LogicalOp", "logic_", ("strict-int",)),
                                  ("BitOp", "bit_", ("strict-int",)),
                                  ("TensorElemOp", "ew_", ("strict-int", "float-strict", "q16"))):
        for variant in (v.lower() for v in _enum(text, enum)):
            if variant not in tokens:
                raise CorpusError(f"{AST} {enum}: no token is known for {variant}")
            token = {"LogicalOp": tokens[variant] * 2, "TensorElemOp": "." + tokens[variant]}.get(enum, tokens[variant])
            on = "tensor elements" if enum == "TensorElemOp" else "bool" if enum == "LogicalOp" else "scalars"
            out += [Construct(f"op/{prefix}{variant}", p, f"`{token}` on {on}", "op", token,
                              (f"_{short.get(variant, variant)}",)) for p in classes]
    for node, name, token, on, classes in (("Neg", "neg", "-", "scalars", ("strict-int", "float-strict")),
                                           ("Not", "not", "!", "bool", ("strict-int",)),
                                           ("BitNot", "bit_not", "~", "integers", ("strict-int",))):
        if not re.search(r"^    %s \{" % node, text, re.M):
            raise CorpusError(f"{AST}: no unary node {node}")
        out += [Construct(f"op/{name}", p, f"unary `{token}` on {on}", "op", token, (f"_unary_{name}",)) for p in classes]
    return out


def _registry(root: pathlib.Path) -> list[tuple[str, bool]]:
    """(name, only the native backend has it) of each row of the intrinsic registry."""
    text = re.search(r"STD_SURFACE_INTRINSICS: &\[IntrinsicSpec\] = &\[(.*?)\n\];", read(root, INTRINSICS), re.S)
    text = re.sub(r"^\s*//[^\n]*", "", text.group(1), flags=re.M) if text else ""
    found = list(re.finditer(r'IntrinsicSpec::(\w+)\(\s*"(\w+)"|physical_name: "(\w+)"', text))
    ends, only = [m.start() for m in found[1:]] + [len(text)], "profiles: &[IntrinsicProfile::FrozenNative]"
    out = [(m[2] or m[3], (m[1] or "").startswith("frozen_native") or only in text[m.start():end]) for m, end in zip(found, ends)]
    if len(out) != text.count("IntrinsicSpec::") + text.count("IntrinsicSpec {"):
        raise CorpusError(f"{INTRINSICS}: a row of the registry is not read")
    return some(out, INTRINSICS)


def _tensor_ops(root: pathlib.Path) -> list[Construct]:
    rows = re.findall(r'OpSignature \{\s*name: "([\w.]+)",.*?allowed_dtypes: &\[(.*?)\],.*?summary: "(.*?)"',
                      read(root, TENSOR_OPS), re.S)
    out = []
    for name, dtypes, summary in some(rows, TENSOR_OPS):
        reduces = name.rsplit(".", 1)[-1] in {r.lower() for r in REDUCTIONS}
        classes = {"strict-int" if re.search(r"::I\d", d) else "relaxed" if reduces else "float-strict"
                   for d in dtypes.split(",") if d.strip()} or {"strict-int", "float-strict"}  # empty: the operands decide
        out += [Construct(f"tensor-op/{name}", p, summary, "tensor-op") for p in sorted(classes)]
    return out


def constructs(root: pathlib.Path, rows: list[dict]) -> list[Construct]:
    relaxed = relaxed_calls(root)
    out = [Construct(r["id"], profile_of(code_of(read(root, f"{CORPUS}/{r['id']}.mind")), relaxed), r["construct"],
                     "program") for r in some(rows, "ROWS.tsv")]
    out += operators(root)
    names = re.search(r'PRIM_SCALAR_NAMES: &str = "([^"]*)"', read(root, SCALARS))
    for t in some(names.group(1).split() if names else [], f"{SCALARS} PRIM_SCALAR_NAMES"):
        out.append(Construct(f"type/{t}", profile_of(t, relaxed), f"scalar type `{t}`", "type", t,
                             (f"types/prim_{t}", f"types/prim_{t}_ext", f"types/c_{t}_inner", f"types/array_{t}")))
    cover = tomllib.loads(read(root, COVERAGE))
    if {p.stem for p in (root / "std").glob("*.mind")} != {m["name"] for m in cover.get("module", [])}:
        raise CorpusError(f"{COVERAGE}: the modules are not the files of std/")
    for m in some(cover.get("module"), f"{COVERAGE} module"):
        n = m["name"]
        out.append(Construct(f"std/{n}", profile_of(code_of(read(root, f"std/{n}.mind")), relaxed), f"import of `std.{n}`",
                             "std", n, (f"lexical/std_{n}", f"lexical/std_{n}_import"), m.get("workload", "")))
    kernels = {k["name"]: k.get("workload", "") for k in some(cover.get("kernel"), f"{COVERAGE} kernel")}
    if len(kernels) != len(cover["kernel"]):
        raise CorpusError(f"{COVERAGE}: a kernel is given twice")
    for name, native_only in _registry(root):
        kind = "kernel" if name in kernels else "intrinsic"
        out.append(Construct(f"{kind}/{name}", profile_of(name, relaxed), f"call of `{name}`", kind, name,
                             workload=kernels.pop(name, ""), native_only=native_only))
    if kernels:
        raise CorpusError(f"{COVERAGE}: kernels with no registry row: {', '.join(sorted(kernels))}")
    return out + _tensor_ops(root)


def _shape_rows(root: pathlib.Path) -> list[dict]:
    """The literal rows of the value-shape gate; a value that is not a literal reads as Ellipsis."""
    rows = [r for rel in SHAPE_ROWS for r in some(ast.literal_eval(read(root, rel)), rel)]
    for node in (n for n in ast.walk(ast.parse(read(root, SHAPES))) if isinstance(n, ast.Dict)):
        row = dict.fromkeys((k.value for k in node.keys if isinstance(k, ast.Constant)), ...)
        for k, v in zip(node.keys, node.values):
            with contextlib.suppress(ValueError):
                row |= {ast.literal_eval(k): ast.literal_eval(v)}
        rows += [row] if "id" in row and "fixture" in row else []
    return rows


def reached(code: str, entry: frozenset[str] = frozenset({"main"})) -> str:
    """The text outside of the functions, and each function that a name in `entry` reaches through calls."""
    fns, rest, at = {}, "", 0
    for m in re.finditer(r"\bfn (\w+)(?:[^{;]|;\s*\w+\s*\])*(?={)", code):  # not a declaration: it ends with `;`
        if m.start() < at:
            continue
        depth, end = 0, m.end()
        for brace in re.finditer(r"[{}]", code[m.end():]):
            depth, end = depth + (1 if brace.group() == "{" else -1), m.end() + brace.end()
            if not depth:
                break
        fns[m.group(1)], rest, at = code[m.start():end], rest + code[at:m.start()], end
    rest, todo = rest + code[at:], sorted(entry & set(fns))
    if not todo:
        raise CorpusError("no function of the program is called by its gate")
    while todo:
        text = fns.pop(todo.pop(), "")
        rest, todo = f"{rest}\n{text}", todo + sorted(set(re.findall(r"\w+", text)) & set(fns))
    return rest


def ran(r: dict) -> bool:
    """True when the value-shape gate builds the row through `mindc build` in CI and demands a value from its image. A
    row with no front door feeds the compiler part alone: `mindc build` may refuse the program."""
    never = ("refusal", "stderr_required", "compiler_driver", "pending_seed", "runner_prefix", "encoder_table")
    return (not any(k in r for k in never) and ("expect_exit" in r or "expect_stdout" in r) and r["fixture"] is not ...
            and r.get("front_door") in (True, "mlir"))


def proofs(root: pathlib.Path) -> tuple[list[Proof], dict[str, dict]]:
    """The programs that a gate runs, in the order of preference, and the rows of the canary table by name."""
    out = [Proof("OD", c.cid, code_of(c.source), MLIR + ("native-x86-64",) * (not c.allow_native_refusal)
                 + ("interpreter",) * (not c.expect_eval)) for c in opdiff.build_corpus()
           if not c.modules and c.expect_exit != opdiff.TRAP_EXIT]  # a trap shows no value: each type gives the same status
    out += [Proof("VS", cid, code_of(src), ("native-x86-64",) * (cid not in HOST_REFUSES) + ("mlir-x86-64",)) for cid, src, _ in EXIT_CASES_BASE]
    table = {r["id"]: r for r in some(load_table(root / CANARIES), CANARIES)}
    if wrong := inventory_error(root / FIXTURES, list(table.values())):
        raise CorpusError(wrong)
    suite = "".join(read(root, str(p.relative_to(root))) for p in [
        root / "tests/cross_substrate_identity.rs", *sorted((root / FIXTURES).glob("*.rs")),
        *sorted((root / "tests/xsi_quant").glob("*.rs"))])
    loaded = set(re.findall(r'b"(\w+)"', suite))  # the functions that the tests call in the built libraries
    only = {p.parent.name for p in fixture_roots(root / FIXTURES)[1].glob("*/reference_hashes.toml")}  # not in the suite
    for rid, r in sorted(table.items(), key=lambda row: (row[0] in only, row[0])):
        _, bad = reference(root / FIXTURES, rid)
        if bad or rid not in only and f'"{rid}"' not in suite:
            raise CorpusError(bad or f"{FIXTURES}/{rid}: no test names it")
        text = source_text(root, r["source"])
        code = code_of(text if r["fns"] == "*" else "".join(fn_text(text, f) for f in r["fns"].split(",")))
        whole = "".join(f"\n{ln}" for ln in IMPORT.findall(text))  # the suite builds the whole source, the row may cut it
        called = {"main"} if r["driver"] == "-" else set(
            re.findall(r"(\w+)\(", read(root, f"tests/native_canaries/{r['driver']}"))) - {"main"}
        if rid in only:  # the MLIR step of the canary gate builds each of them, also one that the native backend refuses
            out.append(Proof("NM", rid, reached(code, called), MLIR))
        else:
            of_ir = "trace_hash" in read(root, f"{FIXTURES}/{rid}/reference_hashes.toml")  # the hash of the IR shows no run
            out.append(Proof("XS", rid, *((code, ()) if of_ir else (reached(code, loaded) + whole, MLIR))))
        out.append(Proof("NC", rid, *((reached(code, called), ("native-x86-64",)) if r["status"] == "gated" else (code, ()))))
    for r in filter(ran, _shape_rows(root)):
        text = read(root, f"{MM}/{r['fixture']}") if r["fixture"].startswith("testdata/") else r["fixture"]
        out.append(Proof("VS", r["id"], code_of(text), ("mlir-x86-64" if r.get("front_door") == "mlir" else "native-x86-64",)))
    for name in some(re.findall(r"^ +run_example (\w+)$", read(root, GATES["EX"][2]), re.M), GATES["EX"][2]):
        out.append(Proof("EX", name, code_of(read(root, f"examples/{name}/main.mind")), ("mlir-x86-64",)))
    return [p if p.key in ("XS", "NC", "NM") else dataclasses.replace(p, text=reached(p.text)) for p in out], table


@functools.lru_cache
def _error_codes(folder: str) -> frozenset[str]:
    files = (pathlib.Path(at) / f for at, _, names in os.walk(folder, followlinks=True) for f in names if f.endswith(".rs"))
    return frozenset(c for p in files for c in re.findall(r"\bE\d{4}\b", p.read_text(encoding="utf-8")))


def known_codes(root: pathlib.Path) -> set[str]:
    """The error codes that the compiler source names and the refusal keys that a test or the key table lists."""
    lane = set(re.findall(r'\(\s*"(lane\.[\w.]+)"', read(root, LANE_ROWS))) | set(
        re.findall(r"^\d+ (lane\.[\w.]+)$", read(root, LANE_KEYS), re.M))
    return some(_error_codes(str((root / "src").resolve())), "src error codes") | some(lane, LANE_ROWS)


def unwired(root: pathlib.Path) -> list[str]:
    """The gates that the job named for them does not run on a pull request. These do not count: a comment, a `--self-test`, an
    `echo`, a command that run_gate.py does not run, with `||` (but see KEEPS) or with another end (an option, `; true`), a step
    that records the hashes (MIND_BENCH_BLESS) or goes on after a red command (`set +e`), a step or a job with continue-on-error,
    `false` or `github` (the event) in its `if:` or a part that its matrix has not. check_gate_wiring.py pins the rest of ci.yml."""
    if not re.search(r"^  pull_request:", read(root, CI), re.M):
        return [f"{CI}: no gate runs on a pull request"]
    jobs = {}
    for job, body in workflow_jobs(root / CI).items():
        text = re.sub(r"\\\n", " ", re.sub(r"^ *#.*\n", "", body, flags=re.M))
        every = [re.sub(r"set \+e;| \|\| fail=1$", "", s, flags=re.M) if re.search(KEEPS, s) else s
                 for s in re.split(r"^      (?=- )", text, flags=re.M)]  # the head of the job, then its steps
        on = [s for s in every if not re.search(r"^ +(?:if:.*(?:false|github)|continue-on-error:|MIND_BENCH_BLESS:|set \+\w*e)", s, re.M)
              and all(re.search(rf"^ +{k}:.*\b{v}\b", every[0], re.M) for k, v in re.findall(r"\bmatrix\.(\w+) == '?(\w+)", s))]
        jobs[job] = [" ".join((ln + "".join(re.findall(r"^ +if:.*", s, re.M))).split()) for s in on
                     for ln in re.split(r"\n(?! +(?:runner|substrate): )", s)
                     if every[0] in on and not re.search(r"--self-test|\|\||\becho\b", ln)]
    return [f"{key}: job {job} of ci.yml does not run `{end}`" for key, (*_, steps) in GATES.items() for job, end, *texts in steps
            if not any(all(n in ln for n in texts) and re.search((r"run_gate\.py(?: --\S+ \d+)* \S*" if ".py" in end else "")
                       + re.escape(end) + "(?: if:|$)", ln) for ln in jobs.get(job, []))]


def stamp(root: pathlib.Path) -> list[tuple[str, int, str]]:
    """(source, files, sha256 over the sorted names and contents) of each source."""
    groups = [f"{CORPUS}/ROWS.tsv", f"{CORPUS}/KNOWN_GAPS.tsv", f"{CORPUS}/CD_KNOWN_GAPS.tsv", f"{CORPUS}/*/*.mind", CANARIES,
              f"{FIXTURES}/*/reference_hashes.toml", GATES["NM"][0], COVERAGE, "std/*.mind", INTRINSICS, AST, SCALARS, TENSOR_OPS,
              FP_MODE, *dict.fromkeys(g[2] for g in GATES.values()), f"{MM}/_value_shape_data.py", *SHAPE_ROWS, "tests/xsi_quant/*.rs",
              "tests/native_canaries/*.mind", LANE_ROWS, LANE_KEYS]
    out = []
    for g in groups:
        files = sorted(root.glob(g), key=lambda p: str(p.relative_to(root)))
        body = "".join(f"{p.relative_to(root)}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n" for p in some(files, g))
        out.append((g, len(files), hashlib.sha256(body.encode()).hexdigest()))
    return out


def code_in(key: str, codes: set[str]) -> str:
    """The code at the head of a measured key, else NO_CODE (the table then holds a text, not a code)."""
    word = re.sub(r"^ERROR:.*?\b(E\d{4})\b.*", r"\1", key).split(" ")[0]
    if re.fullmatch(r"E\d{4}|lane\.\S+", word) and word not in codes:
        raise CorpusError(f"unknown code {word}")
    return word if word in codes else NO_CODE


def uses(c: Construct, code: str) -> bool:
    """True when the program text uses the construct."""
    if not c.token or c.token not in code:
        return c.kind == "program"  # it stands for itself
    if c.kind == "op":  # the token between two operands, in a text whose operands are all of the class of the row
        if (c.profile == "float-strict") != bool(re.search(FLOAT, code)) or c.profile == "q16":
            return False
        unary = r"(?:[=(,\[{;&|<>+*/%%^-]|\b(?:return|if|while|match))\s*%s[A-Za-z_(]"  # an operand, not a literal
        token = "!(?!__mind_)" if c.token == "!" else re.escape(c.token)  # an intrinsic gives an i64, not a bool
        return bool(re.search((unary if "_unary_" in c.aliases[0] else r"[\w)\]] %s [\w(!-]") % token, code))
    if c.kind == "std":
        return bool(re.search(r"^\s*(?:import|use) std\.%s\b" % c.token, code, re.M))
    if c.kind == "type":  # in the place of a type: a variable may have the same name
        return bool(re.search(r"(?::|->|\bas)\s*[\[&]*%s\b" % c.token, code))
    return bool(re.search(r"\b%s\s*\(" % c.token, code))


def shows(c: Construct, code: str) -> bool:
    """True when the result of a run of the program can depend on the construct. For a program of ROWS.tsv, the construct is
    the program: `main` must reach each function of it and read each name that it binds or declares (but not an import)."""
    if c.kind != "program":  # the result of these calls says nothing of the bytes: the program must read or write them
        seen = re.match("__mind_(?:store_|alloc$)", c.token) and re.search(r"\b__mind_(?:load_\w+|write)\(", code)
        return uses(c, code) and bool(seen or not re.match("__mind_(?:store_|alloc$|free$|sys_close$)", c.token))
    run = reached(code)
    return code.count("fn ") == run.count("fn ") and all(
        len(re.findall(rf"\b{n}\b", run)) > 1 for n in re.findall(r"\b(?:let (?:mut )?|(?:enum|struct|trait|module) )(?!_\b)(\w+)", run))


def from_rows(c: Construct, rows: dict[str, dict], texts: dict[str, str], profiles: dict[str, str],
               cells: dict[str, dict[str, str]]) -> dict[str, str]:
    """The check and native cells that the programs of ROWS.tsv give a construct. A program must use it, for a native value
    where `main` reaches it. A use that works stands first; a refusal counts only from a program about it, by its name."""
    use = [i for i, r in rows.items() if r["check"] == "accept" and uses(c, texts[i])]
    if c.kind == "op":  # a program that is not about the operator says nothing of its operand class
        about = use = [i for i in use if i.startswith("expressions/") and i.endswith(c.aliases[0]) and profiles[i] == c.profile]
    else:
        about = [i for i in c.aliases if i in use]
    order = sorted(use, key=lambda i: (c.aliases.index(i) if i in c.aliases else len(c.aliases), len(i), i))
    out = {}
    for t in ("check", "check-mind", "native-x86-64"):
        found = [cells[i][t] for i in order if cells[i][t].startswith("works")
                 and (t != "native-x86-64" or shows(c, reached(texts[i])))]
        found += [cells[i][t] for i in order if i in about and cells[i][t].startswith("refused")]
        out[t] = [*found, "no test"][0]
    return out
