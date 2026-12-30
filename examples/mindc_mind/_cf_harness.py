"""Low-level helpers of self_host_native_cf_smoke.py: the stdin image, the
frozen-seed compiler derivations, the native/MLIR runners, the exec retry, the
verdict counter, the fixture header reader and the token budget of the bounded
layouts, which self_host_bounded_profile_smoke.py reads too. Importing this
module runs nothing; the gate script owns the sections and the rows."""

import errno
import hashlib
import os
import pathlib
import re
import resource
import signal
import struct
import subprocess
import sys
import time

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
from _selfhost_sources import BOUNDED_LAYOUT, compiler_library, self_mode_image, start_child  # noqa: E402
import _cf_corpus as C  # noqa: E402
from _cf_giant import (  # noqa: E402
    capacity_cases,
    deep_cases,
    deep_default_cases,
    deep_v1_cases,
    default_capacity_cases,
    dense_cases,
    extreme_cases,
    flat_cases,
    flat_matrix_cases,
    giant_program,
    reassign_program,
    straight_line_program,
)

STD_MODULES = [
    "arena", "async", "blas", "cli", "fs", "io", "io_canon", "iouring",
    "json", "map", "net", "process", "reactor", "regex", "ring", "sha256",
    "string", "time", "toml", "toml_date", "toml_dump", "toml_float", "toml_number", "toml_scan", "toml_string", "toml_table", "toml_value", "tui", "vec",
]
SEED = _HERE / "testdata" / "selfhost_loop" / "stage1.elf"
FIXTURES = _HERE / "testdata" / "native_cf"
MLIR_LIMIT = "break/continue outside a loop"


def std_blob() -> bytes:
    return b"\n".join((_REPO / "std" / f"{m}.mind").read_bytes() for m in STD_MODULES) + b"\n"


BLOB = std_blob()


def image(src: bytes, seeded: bool = True) -> bytes:
    """stdin image: [user_lo][len][std blob ++ program]. The generated corpus
    calls no std function, so it is fed UNSEEDED (user_lo = 0, every function a
    root) to keep the gate inside run_gate's time budget; every fixture and
    capacity case takes the production seeded image."""
    blob = BLOB if seeded else b""
    comb = blob + src
    return struct.pack("<qq", len(blob), len(comb)) + comb


def nice():
    os.nice(15)


ETXTBSY_TRIES, ETXTBSY_WAIT = 250, 0.02  # up to 5 s for a writer to let go
_etxtbsy_retries = [0]


def exec_run(argv, payload=None, **kw):
    """start_child for every exec this gate performs, retried while the target
    is busy (ETXTBSY). The gate writes ELFs (stage1, the bounded compiler, every
    program) and execs them from a thread pool; a sibling thread's fork holds a
    copy of a just-written file's write descriptor until its child execs, and an
    exec of that file in the window fails with ETXTBSY. The window closes within
    milliseconds, so the exec is retried; any other OSError, or a writer that
    never lets go, still fails the gate."""
    for _ in range(ETXTBSY_TRIES - 1):
        try:
            return start_child(argv, payload, **kw)
        except OSError as e:
            if e.errno != errno.ETXTBSY:
                raise
            _etxtbsy_retries[0] += 1
            time.sleep(ETXTBSY_WAIT)
    return start_child(argv, payload, **kw)


def compiler_source() -> bytes:
    """The one source both derivations compile: the std blob, this tree's compiler library and the driver."""
    return BLOB + compiler_library() + b"\n" + (_HERE / "selfhost_driver.mind").read_bytes()


def derive_stage1(td: pathlib.Path) -> pathlib.Path:
    comb = compiler_source()
    img = struct.pack("<qq", len(BLOB), len(comb)) + comb
    r = exec_run([str(SEED)], self_mode_image(img, SEED), capture_output=True, timeout=1800, preexec_fn=nice)
    if r.returncode != 0 or r.stdout[:4] != b"\x7fELF":
        raise SystemExit(f"BLOCKED: frozen seed could not compile this tree (rc={r.returncode}): "
                         f"{r.stderr[-300:]!r}")
    out = td / "stage1.elf"
    out.write_bytes(r.stdout)
    out.chmod(0o755)
    return out


CAP_CPU = 600  # CPU seconds per whole-program capacity compile
AS_CAP = 2 << 30  # the downstream consumer harness runs every compile and program under this


def v2_header() -> bytes:
    magic = int.from_bytes(b"MINDLAY\x01", "little", signed=True)
    return b"".join(int(v).to_bytes(8, "little", signed=True) for v in (magic, *BOUNDED_LAYOUT))


def derive_stage1_bounded(td: pathlib.Path) -> pathlib.Path:
    """The bounded production compiler: the frozen DEFAULT seed given the v2 header
    emits this tree's compiler with the bounded layout (768 MiB arena, 384 MiB stack)."""
    comb = compiler_source()
    img = v2_header() + struct.pack("<qq", len(BLOB), len(comb)) + comb
    r = exec_run([str(SEED)], self_mode_image(img, SEED), capture_output=True, timeout=1800, preexec_fn=nice)
    if r.returncode != 0 or r.stdout[:4] != b"\x7fELF":
        raise SystemExit(f"BLOCKED: frozen seed could not emit the bounded compiler (rc={r.returncode}): "
                         f"{r.stderr[-300:]!r}")
    out = td / "stage1_bounded.elf"
    out.write_bytes(r.stdout)
    out.chmod(0o755)
    return out


def capped():
    os.nice(15)
    resource.setrlimit(resource.RLIMIT_AS, (AS_CAP, AS_CAP))


def right(got, want, may_refuse) -> bool:
    """`want` is the value of the program, or ("refused", 3) with or without the key (or the whole text) that the refusal must name.
    may_refuse: a refusal of a budget is right too, but no refusal of the lane."""
    if want[0] == "refused":
        return got[:2] == want[:2] and (len(want) == 2 or f"({want[2]})" in got[2] or got[2].endswith(f"]: {want[2]}"))
    return got == want or (may_refuse and got[:2] == ("refused", 3) and "(lane." not in got[2])


def refusal_result(rc: int, out: bytes, err: str):
    """Only a diagnosed rc-3 exit with no emitted bytes is a clean refusal."""
    if rc == 3 and (out or not err.strip()):
        return ("invalid-refusal", rc, f"stdout={len(out)} B stderr={err.strip()[-120:]!r}")
    return ("refused", rc, err.strip()[-240:])


def native_bounded(stage1b, src: bytes, td: pathlib.Path, seeded: bool = True, v2: bool = True,
                   cpu: int = 0):
    """Compile with the bounded compiler (v2 header, RLIMIT_AS 2 GiB) and run the
    program under the same cap. ('crash', signal) for a compiler killed by a
    signal, ('refused', rc, stderr tail) for a compiler that wrote no ELF.
    v2=False feeds a default-layout (v1) image instead of the bounded request.
    cpu > 0 also caps the compile at that many CPU seconds (RLIMIT_CPU, so a
    loaded box does not trip it): ('compile-cpu-budget', cpu) past it."""
    img = (v2_header() if v2 else b"") + image(src, seeded)

    def capped_cpu():
        capped()
        if cpu > 0:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 10))
    try:
        r = exec_run([str(stage1b)], img, capture_output=True, timeout=900, preexec_fn=capped_cpu)
    except subprocess.TimeoutExpired:
        return ("compile-timeout", 900)
    if r.returncode in (-signal.SIGXCPU, -signal.SIGKILL) and cpu > 0:
        return ("compile-cpu-budget", cpu)
    if r.returncode < 0:
        return ("crash", -r.returncode)
    if r.returncode != 0 or r.stdout[:4] != b"\x7fELF":
        return refusal_result(r.returncode, r.stdout, r.stderr.decode(errors="replace"))
    p = td / "b.elf"
    p.write_bytes(r.stdout)
    p.chmod(0o755)
    return run_bin(p, timeout=120, preexec_fn=capped)


def native_compile(stage1: pathlib.Path, src: bytes, seeded: bool = True):
    r = exec_run([str(stage1)], image(src, seeded), capture_output=True, timeout=600,
                       preexec_fn=nice)
    ok = r.returncode == 0 and r.stdout[:4] == b"\x7fELF"
    return ok, r.returncode, r.stdout, r.stderr.decode(errors="replace")


def run_bin(path: pathlib.Path, timeout: int = 60, preexec_fn=None):
    try:
        r = exec_run([str(path)], capture_output=True, timeout=timeout, preexec_fn=preexec_fn)
    except subprocess.TimeoutExpired:
        return ("timeout", b"")
    return (r.returncode & 255 if r.returncode >= 0 else r.returncode, r.stdout)


def native(stage1, src: bytes, td: pathlib.Path, seeded: bool = True):
    ok, rc, elf, err = native_compile(stage1, src, seeded)
    if not ok:
        return refusal_result(rc, elf, err), None
    p = td / "n.elf"
    p.write_bytes(elf)
    p.chmod(0o755)
    return run_bin(p), elf


def mlir(mindc: str, src: str, td: pathlib.Path):
    p = td / "p.mind"
    p.write_text(src)
    o = td / "m.elf"
    r = exec_run([mindc, "build", str(p), "--backend", "mlir", "--emit", "binary", "--out", str(o)],
                       capture_output=True, timeout=600, preexec_fn=nice, cwd=str(td))
    if r.returncode != 0 or not o.exists():
        return ("nobuild", r.stderr.decode(errors="replace").strip()[-200:])
    return run_bin(o)


def header(src: str, key: str):
    m = re.search(r"^// " + key + r":[ ]?(.*)$", src, re.M)
    return None if m is None else m.group(1).strip()


class Report:
    def __init__(self):
        self.fails = []
        self.passed = 0

    def check(self, cond: bool, msg: str) -> bool:
        """One verdict line per checked case."""
        if cond:
            self.passed += 1
            print(f"  PASS  {msg}")
        else:
            print(f"  FAIL  {msg}")
            self.fails.append(msg)
        return cond


MANIFEST = "stage1.manifest"


def _tree_id() -> str:
    r = subprocess.run(["git", "-C", str(_REPO), "rev-parse", "HEAD^{tree}"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "none"


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def elf_ok(path: pathlib.Path) -> bool:
    """A real property of a derived compiler: the file exists, holds bytes and starts with the ELF magic."""
    return path.is_file() and path.stat().st_size > 0 and path.read_bytes()[:4] == b"\x7fELF"


def write_manifest(td: pathlib.Path) -> None:
    """Bind the two derived compilers to this tree (git tree id, sha256 of the compiled source) and to their bytes."""
    rows = [("tree", _tree_id()), ("source", hashlib.sha256(compiler_source()).hexdigest())]
    rows += [(f.name, _sha(f)) for f in (td / "stage1.elf", td / "stage1_bounded.elf")]
    (td / MANIFEST).write_text("".join(f"{k} {v}\n" for k, v in rows), encoding="utf-8")


def check_manifest(elf: pathlib.Path) -> str | None:
    """None when `elf` is the file --derive-only wrote for THIS tree, else the reason it is not (the caller exits 2)."""
    mf = elf.parent / MANIFEST
    if not mf.is_file():
        return f"{elf} has no {MANIFEST} beside it (--derive-only DIR writes it)"
    rows = dict(ln.split(" ", 1) for ln in mf.read_text(encoding="utf-8").splitlines() if " " in ln)
    if rows.get(elf.name) != _sha(elf):
        return f"{elf} is not the file --derive-only wrote (sha256 differs from {mf})"
    if rows.get("source") != hashlib.sha256(compiler_source()).hexdigest():
        return f"{elf} was derived from another compiler source than this tree's"
    here = _tree_id()
    if "none" not in (here, rows.get("tree", "none")) and rows["tree"] != here:
        return f"{elf} was derived on git tree {rows['tree']}, this tree is {here}"
    return None


CORPUS = ("11,12", 160, "13", 80)  # the corpus seeds, count, shadow seeds and shadow count of a default run


def corpus_cases(seeds: str, count: int, shadow_seeds: str, shadow_count: int) -> list:
    """(name, source, expected, mlir_pinned) of the mix profile for each seed, then of the shadow profile."""
    out = [c for sd in seeds.split(",") if sd for c in C.corpus(int(sd), count)]
    return out + [c for sd in shadow_seeds.split(",") if sd for c in C.corpus(int(sd), shadow_count, "shadow")]


# Every generated case of every group, by source `<group>[.<part>]`. The gate runs the cases of a group ONLY
# through these entries (scripts/gate_split_wiring.py reads the gate's AST for that), `--list-cases` prints them,
# and testdata/native_cf_cases.tsv pins them: a case dropped here turns the wiring lint red.
def default_programs() -> list:
    """(label, (source, expected)) of the default-profile programs that have a size parameter, not a generator."""
    return ([("giant fn (2500-arm else-if chain in a loop)", giant_program(2500))]
            + [(f"giant straight-line fn ({b} x let/if-return/store = {4 * b} statements)", straight_line_program(b))
               for b in (200, 700)]
            + [(f"let-env capacity ({n} {shape} reassignments, past the SSA path's 512-entry let-env)",
                reassign_program(n, shape)) for n, shape in ((520, "straight"), (300, "pairs"), (600, "loop"))])


SOURCES = {
    "fixtures": lambda: sorted(FIXTURES.glob("*.mind")),
    "corpus": lambda *a: corpus_cases(*(a or CORPUS)),
    "capdefault": extreme_cases,
    "capdefault.programs": default_programs,
    "bounded": lambda: dense_cases() + extreme_cases(),
    "flat": flat_cases,
    "flat.matrix": flat_matrix_cases,
    "deep": deep_cases,
    "deep.v1": deep_v1_cases,
    "deepdefault": deep_default_cases,
    "deepdefault.capacity": default_capacity_cases,
    "capacity": capacity_cases,
}


def case_rows() -> list[str]:
    """`<source>\t<case label>` for each case of each source; the label is element 0 of the case (a fixture: its name).
    The corpus is one row for each seed and profile with its program count (`cf_11 x160`): its names are numbers."""
    rows = []
    for k, fn in SOURCES.items():
        labels = [c.name if isinstance(c, pathlib.Path) else c[0] for c in fn()]
        if k == "corpus":
            labels = [f"{p} x{sum(1 for n in labels if n.rsplit('_', 1)[0] == p)}" for p in dict.fromkeys(n.rsplit("_", 1)[0] for n in labels)]
        rows += [f"{k}\t{label}" for label in labels]
    assert all(r.count("\t") == 1 and "\n" not in r for r in rows), "a case label holds a tab or a newline"
    return rows


# ---- the token budget of the bounded layouts ----
# The budget constants are read from the part that owns them (one source).
STACK_PART = _HERE / "nb_stack_budget.mind"
# The lexer's token rules (nb_lex_main.mind scan_one): blanks and `//` comments are
# no token; an identifier, a number, a two-byte operator, a char literal and a
# string literal are one token each; any other byte is one token.
_TOKEN = re.compile(
    rb"[ \t\r\n]+|//[^\n]*|([A-Za-z_][A-Za-z0-9_]*|0[xXoObB][0-9A-Fa-f_]+|[0-9][0-9_]*(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
    rb"|->|==|<=|>=|!=|<<|>>|&&|\|\||'\\.'|'[^'\\]'|\"(?:\\.|[^\"\\])*\"|.)", re.S)


def stack_consts() -> dict[str, int]:
    """The constants of the token budget (nb_stack_budget.mind, the arena reserve of main.mind) by name."""
    text = STACK_PART.read_text() + (_HERE / "main.mind").read_text()
    return {name: int(re.search(rf"pub fn nb_{name}\(\) -> i64 \{{\n +(\d+)\n\}}", text).group(1))
            for name in ("stack_tok_bytes", "stack_len_bytes", "stack_base", "user_tok_bytes", "std_tok_bytes",
                         "arena_tok_bytes", "arena_reserve")}


def token_stats(src: bytes) -> tuple[int, int]:
    """(tokens incl. EOF, longest token in budget units: bytes, a string literal's / 8)."""
    count, longest = 1, 0
    for m in _TOKEN.finditer(src):
        tok = m.group(1)
        if tok is not None:
            count += 1
            longest = max(longest, len(tok) // 8 if tok[:1] == b'"' and len(tok) > 1 else len(tok))
    return count, longest


def std_share(layout=BOUNDED_LAYOUT) -> int:
    """Stack bytes that a compiler of `layout` keeps for the std text in front (nb_std_stack_share)."""
    return (layout[1] - stack_consts()["stack_base"]) // 20


def std_token_budget(std: bytes) -> tuple[int, int]:
    """(tokens of the std text, the most tokens that its own part of the bounded stack holds)."""
    c = stack_consts()
    count, longest = token_stats(std)
    return count - 1, (std_share() - longest * c["stack_len_bytes"]) // c["std_tok_bytes"]


def stack_budget(src: bytes, lo: int, layout=BOUNDED_LAYOUT) -> tuple[int, int]:
    """(tokens, stack bytes nb_stack_short budgets for the std text src[:lo] and the user text src[lo:]):
    the bound a row measures against."""
    c = stack_consts()
    count, longest = token_stats(src[lo:])
    return token_stats(src)[0], (c["stack_base"] + std_share(layout) + count * c["user_tok_bytes"]
                                 + longest * c["stack_len_bytes"])


def stack_token_limit(longest: int = 8, std: bool = True, layout=BOUNDED_LAYOUT) -> int:
    """Most user tokens (incl. EOF) that the stack of `layout` admits; std False: with no std text in front."""
    c = stack_consts()
    room = layout[1] - c["stack_base"] - longest * c["stack_len_bytes"]
    if std:
        return (room - std_share(layout)) // c["user_tok_bytes"]
    return room // c["stack_tok_bytes"]
