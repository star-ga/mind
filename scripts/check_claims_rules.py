"""Part of scripts/check_claims.py: the claim rules added after that file reached
the 800-line ceiling of tests/module_size_ratchet.rs. check_claims.py loads this
file by its path (it runs under `python3 -I`, which puts no script directory on
sys.path). A sibling repo must check out BOTH files: when this one is missing,
check_claims.py fails closed and names it (a sparse checkout of check_claims.py
alone no longer runs the gate).

1. ACTIVE_FORBIDDEN: active Ed25519 and false-signing phrases, merged with the
   manifest's [forbidden_phrases]. phrase_regex() matches a phrase across a line
   break, a run of spaces, emphasis marks, a backtick, a hyphen, `&nbsp;`, a
   markdown link, and the prefix of a wrapped blockquote or comment line.
2. CODE_SURFACES: Rust comments and the reference-hash TOML comments carry the
   same signing claims, so they get the same `evidence` phrases.
3. pass-print: the programs in examples/compliance/ run no check, so a fixed
   verdict string (PASS, OK, valid, verified) there is always false.
4. verify-labels: RFC 0017 §3 shows only the `signature:` labels and the
   `mindc verify` flags that src/bin/mindc.rs defines (read from the source).
5. verify-samples: every line of a `mindc verify` sample block on a surface is a
   line that run_verify prints (its print templates, read from the source).
6. ed25519-sentence: a sentence that names Ed25519 also says that it is retired,
   refused, historical or verify-only.
7. ci-tool: a sentence that says CI enforces, runs or checks `cargo-<tool>` names a
   tool that a non-comment line of .github/**/*.yml runs as `cargo <tool>`.
Rules 5 and 6 run on the mind tree only (it holds src/bin/mindc.rs): a sibling
repo uses Ed25519 for its own products and has no verifier source.
The planted cases of these rules are test data in tests/check_claims_plants.toml.
"""
from __future__ import annotations

import fnmatch
import re
from pathlib import Path

ACTIVE_FORBIDDEN = (
    "Ed25519 digital signature on all attestations",
    "Ed25519 signed, tamper-evident attestation",
    "Ed25519 signing on release artifacts",
    "Ed25519 signing of the chain is the next milestone",
    "crypto-agile Ed25519", "keys are now emitted and verified", "one Ed25519 chain",
    "one Ed25519 pubkey", "validates the Ed25519 signature", "validate the Ed25519 signature",
    "Ed25519 signature is valid", "Ed25519 signature over", "signature: Ed25519 [OK]",
    "Ed25519 `signature.*`", "`signature.*` Ed25519", "(Ed25519 via",
    # 2026-12-01 confirm review: signing shipped (opt-in) and Ed25519 is retired.
    "signing is RFC 0016 Phase C, pending", "Ed25519 signing of these lines",
    "keys and Ed25519 signing", "(Ed25519-only)",
    # Releases are not signed; a signature is opt-in ("signed (opt-in)").
    "signed release artifact",
    # RFC 0017 sample lines that `mindc verify` never printed or accepted.
    "unsigned (local build)", "mindc verify --check-sig",
    # A crypto-agile Ed25519 choice and the
    # Ed25519 container or milestone, each in a line put back alone.
    "crypto-agility: Ed25519", "MAP+Ed25519", "Ed25519 signing of the embedded chain",
)
# Verdict tokens `mindc verify` never prints (RFC 0017 and RFC 0024 samples).
VERIFY_FORBIDDEN = ("[MISMATCH]", "[OK —", "[OK — matches recomputed]", "[OK — proof re-derived]")

# Between two words of a phrase: spaces and line breaks, emphasis, a backtick, a
# hyphen, `&nbsp;`, a link target `](url)` or `[`, or a line break followed by a
# blockquote or comment prefix.
_GAP = r"(?:[\s*_`\-\[]|&nbsp;|&#160;|\]\([^)\n]*\)|\n[ \t]*(?:>+|/{2,}!?|#+))+"


def phrase_regex(ph: str) -> re.Pattern[str]:
    """A phrase in any of the wrapped shapes above; it never starts inside a word."""
    head = r"(?<![A-Za-z0-9])" if ph[:1].isalnum() else ""
    return re.compile(head + _GAP.join(map(re.escape, ph.split())), re.IGNORECASE)


def forbidden_phrases(caps: dict) -> list[tuple[str, str]]:
    """Manifest phrases plus ACTIVE_FORBIDDEN (the fail-safe for another manifest)."""
    phrases = [(cat, ph) for cat, lst in caps.get("forbidden_phrases", {}).items() for ph in lst]
    seen = {ph.lower() for _, ph in phrases}
    for cat, lst in (("evidence", ACTIVE_FORBIDDEN), ("verify-sample", VERIFY_FORBIDDEN)):
        for ph in lst:
            if ph.lower() not in seen:
                phrases.append((cat, ph))
                seen.add(ph.lower())
    return phrases


def phrase_hits(text: str, phrases: list[tuple[str, str]]) -> list[tuple[int, str, str]]:
    """(line, category, phrase) for each phrase found in `text`."""
    low = text.lower()
    hits = []
    for cat, ph in phrases:
        first = ph.split()[0].strip("`*_()[]").lower()
        if first and first not in low:
            continue  # cheap pre-filter: the first word is not in the file at all
        m = phrase_regex(ph).search(text)
        if m:
            hits.append((text.count("\n", 0, m.start()) + 1, cat, ph))
    return hits


CODE_SURFACES = ("src/**/*.rs", "tests/cross_substrate_identity/**/*.toml")
# The retired RFC 8032 code itself: its comments describe that algorithm, not MIND signing.
CODE_EXEMPT = ("src/ir/compact/v3/ed25519.rs",)


def check_code_surfaces(root: Path, phrases: list[tuple[str, str]]) -> list[str]:
    """The signing (`evidence`) phrases in Rust comments and reference-hash TOML comments."""
    files = sorted({p for g in CODE_SURFACES for p in root.glob(g)
                    if p.is_file() and p.relative_to(root).as_posix() not in CODE_EXEMPT})
    phrases = [(cat, ph) for cat, ph in phrases if cat == "evidence"]
    drift = []
    for f in files:
        for line, cat, ph in phrase_hits(f.read_text(encoding="utf-8", errors="replace"), phrases):
            drift.append(f"DRIFT [{cat}] {f.relative_to(root)}:{line}: forbidden phrase reappeared: {ph!r}")
    if files:
        print(f"[{'FAIL' if drift else 'PASS'}] code surfaces: {len(files)} files read")
    return drift


PASS_PRINT_GLOBS = ("examples/compliance/*.mind",)
# A string literal or a line comment; only the literals are output.
_TOKEN_RX = re.compile(r'"((?:[^"\\\n]|\\.)*)"|//[^\n]*')
_PRINT_CALL_RX = re.compile(r"\bprint(?:ln)?\s*\(")
_VERDICT_RX = re.compile(r"\b(?:PASS(?:ED)?|verified|OK|valid|success(?:ful)?)\b", re.IGNORECASE)


def check_pass_prints(root: Path) -> list[str]:
    """A fixed verdict string in a program that runs no check is false, in any print shape."""
    drift = []
    for f in sorted({p for g in PASS_PRINT_GLOBS for p in root.glob(g) if p.is_file()}):
        rel, text = f.relative_to(root), f.read_text(encoding="utf-8", errors="replace")
        n_prints = len(_PRINT_CALL_RX.findall("\n".join(
            ln for ln in text.splitlines() if not ln.lstrip().startswith("//"))))
        hits = [
            f"DRIFT [pass-print] {rel}:{text.count(chr(10), 0, m.start()) + 1}: a fixed "
            f"verdict print for a check this program does not run: {m.group(1)!r}"
            for m in _TOKEN_RX.finditer(text) if m.group(1) and _VERDICT_RX.search(m.group(1))
        ]
        if not n_prints:
            hits.append(f"DRIFT [pass-print] {rel}: no print(\"...\") found; nothing was examined")
        print(f"[{'FAIL' if hits else 'PASS'}] pass-print {rel} ({n_prints} prints)")
        drift += hits
    return drift


RFC0017 = "docs/rfcs/0017-mindc-verify.md"
MINDC = "src/bin/mindc.rs"
VERIFY_TEXT_RS = "src/bin/mindc/verify_text.rs"
VERIFY_TEXT_TXT = "src/bin/mindc/verify_text.txt"
EVIDENCE = "src/ir/compact/v3/evidence.rs"


def derived_verify(src: str, evidence: str) -> tuple[str | None, set[str], set[str], set[str]]:
    """(signature-line prefix, failure labels, valid scheme labels, verify flags)."""
    pre = re.search(r'println!\("(signature:\s+)\{sig_label\}"\)', src)
    fails = {
        re.sub(r"\{\w+\}", "<scheme>", m.group(1) or m.group(2))
        for m in re.finditer(
            r'SignatureStatus::\w+(?:\([^)]*\))?\s*=>\s*\(\s*'
            r'(?:"([^"]+)"\.to_string\(\)|format!\("([^"]+)"\))', src)
    }
    valid = set(re.findall(r'const SIG_SCHEME_PQC_HYBRID: &str = "([^"]+)"', evidence))
    body = re.search(r"\n    Verify \{\n(.*?)\n    \},", src, re.S)
    flags = {"--help"}
    for m in re.finditer(r'#\[arg\(long(?: = "([\w-]+)")?[^\]]*\]\s*(\w+):', body.group(1) if body else ""):
        flags.add("--" + (m.group(1) or m.group(2).replace("_", "-")))
    return (pre.group(1) if pre else None), fails, valid, flags


def check_verify_labels(root: Path) -> list[str]:
    """RFC 0017 §3 shows what `mindc verify` prints and accepts, nothing else."""
    rfc, src, ev = root / RFC0017, root / MINDC, root / EVIDENCE
    if not (rfc.is_file() and src.is_file()):
        return []  # a sibling tree without the verifier or its RFC
    bad = f"DRIFT [verify-labels] {RFC0017}"
    pre, fails, valid, flags = derived_verify(
        src.read_text(encoding="utf-8"), ev.read_text(encoding="utf-8") if ev.is_file() else "")
    if not (pre and fails and valid and len(flags) > 1):
        return [f"{bad}: cannot derive the labels and flags from {MINDC} and {EVIDENCE}"]
    text = rfc.read_text(encoding="utf-8")
    sec = re.search(r"\n## 3\..*?(?=\n## 4\.)", text, re.S)
    if not sec:
        return [f"{bad}: section 3 (guide-level explanation) not found"]
    start = text.count("\n", 0, sec.start()) + 2
    drift, n_sig, n_cmd = [], 0, 0
    for i, line in enumerate(sec.group(0).splitlines()[1:], start):
        if line.startswith("signature:"):
            n_sig += 1
            value = re.sub(r"^retired \(\w+\)$", "retired (<scheme>)", line[len(pre):].strip())
            if not line.startswith(pre) or value not in fails | valid:
                drift.append(f"{bad}:{i}: mindc verify never prints {line.strip()!r} "
                             f"(it prints {pre!r} + one of {sorted(fails | valid)})")
        if re.match(r"\s*mindc verify\b", line):
            n_cmd += 1
            for flag in sorted(set(re.findall(r"--[\w-]+", line)) - flags):
                drift.append(f"{bad}:{i}: mindc verify has no flag {flag} (it has {sorted(flags)})")
    kinds = [set(re.findall(r"`([^`]+)`", p)) for p in sec.group(0).split("\n\n") if "in its place" in p]
    if not kinds:
        drift.append(f"{bad}: no paragraph names the labels shown 'in its place'")
    for k in kinds:
        if k != fails:
            drift.append(f"{bad}: the labels shown in its place are {sorted(k)}, the CLI prints {sorted(fails)}")
    if not (n_sig and n_cmd):
        drift.append(f"{bad}: section 3 shows no signature line or no mindc verify command")
    print(f"[{'FAIL' if drift else 'PASS'}] verify-labels {RFC0017} ({n_sig} signature lines, {n_cmd} commands)")
    return drift


_FMT_RX = re.compile(r'\b(e?)println!\(\s*"((?:[^"\\]|\\.)*)"', re.S)
_FREE = {"r", "reason", "k", "v"}  # stdout values that may hold spaces
_TOKEN = r"(?:<[^<>\n]+>|\S+)"  # one value, or a `<...>` placeholder of the docs


def _rust_str(raw: str) -> str:
    raw = re.sub(r"\\\n\s*", "", raw)
    return re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t"}.get(m.group(1), m.group(1)), raw)


def _template_rx(fmt: str, stderr: bool, labels: str) -> re.Pattern[str] | None:
    """A print template as a line regex; None when it has no literal head (`{}`)."""
    if fmt.startswith("{") and not fmt.startswith("{{"):
        return None  # matches any line, so it can confirm nothing
    out = ""
    for part in re.split(r"(\{\{|\}\}|\{[^{}]*\})", fmt):
        if part in ("{{", "}}"):
            out += re.escape(part[0])
        elif part.startswith("{"):
            name = part[1:-1].split(":")[0]
            out += labels if name == "sig_label" else ".+" if stderr or name in _FREE else _TOKEN
        else:
            out += re.escape(part)
    return re.compile(out)


def verify_templates(root: Path) -> list[re.Pattern[str]]:
    """Every line run_verify can print, from mindc.rs, verify_text.rs and verify_text.txt."""
    src = (root / MINDC).read_text(encoding="utf-8")
    body = re.search(r"\nfn run_verify\(.*?\n\}\n", src, re.S)
    ev = root / EVIDENCE
    _, fails, valid, _ = derived_verify(src, ev.read_text(encoding="utf-8") if ev.is_file() else "")
    labels = "(?:" + "|".join(re.escape(x).replace(re.escape("<scheme>"), r"\S+")
                              for x in sorted(fails | valid)) + ")"
    texts = [body.group(0) if body else ""]
    texts += [(root / VERIFY_TEXT_RS).read_text(encoding="utf-8")] if (root / VERIFY_TEXT_RS).is_file() else []
    pats = [_template_rx(_rust_str(m.group(2)), bool(m.group(1)), labels)
            for t in texts for m in _FMT_RX.finditer(t)]
    vt = root / VERIFY_TEXT_TXT
    for line in (vt.read_text(encoding="utf-8").splitlines() if vt.is_file() else []):
        pats.append(_template_rx(line.split("\t", 1)[1], True, labels) if "\t" in line else None)
    return [p for p in pats if p]


_FENCE_RX = re.compile(r"^\s*(```|~~~)")
_CMD_RX = re.compile(r"^\s*(?:\$\s*)?(?:[A-Z_][A-Z0-9_]*=\S*\s+)*mindc\b|^\s*(?:#|\.\.\.|…)")


def check_verify_samples(root: Path, files: list[Path]) -> list[str]:
    """Each line of a `mindc verify` sample block is a line run_verify prints."""
    if not (root / MINDC).is_file():
        return []  # a sibling tree: no verifier source to read the templates from
    pats = verify_templates(root)
    keys = {m.group(1) for p in pats if (m := re.match(r"([a-z_]+):", p.pattern))}
    if len(pats) < 10 or not {"artifact", "signature", "trace_hash"} <= keys:
        return [f"DRIFT [verify-samples] cannot read the print templates of run_verify from {MINDC}"]
    drift, n_blocks, n_lines = [], 0, 0
    for f in files:
        lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        opens = [i for i, ln in enumerate(lines) if _FENCE_RX.match(ln)]
        for a, b in zip(opens[::2], opens[1::2]):
            block = list(enumerate(lines[a + 1:b], a + 2))
            if not any(re.match(r"\s*(?:\$\s*)?mindc\s+verify\b", ln) or
                       (re.match(r"([a-z_]+):\s", ln) and ln.split(":")[0] in keys) for _, ln in block):
                continue
            n_blocks += 1
            for i, ln in block:
                if not ln.strip() or _CMD_RX.match(ln):
                    continue
                n_lines += 1
                if not any(p.fullmatch(ln.rstrip()) for p in pats):
                    drift.append(f"DRIFT [verify-samples] {f.relative_to(root)}:{i}: mindc verify never "
                                 f"prints {ln.strip()!r} (no print template of run_verify in {MINDC} matches)")
    if not n_blocks:
        drift.append("DRIFT [verify-samples] no mindc verify sample block found; nothing was examined")
    print(f"[{'FAIL' if drift else 'PASS'}] verify-samples: {n_blocks} blocks, {n_lines} output lines")
    return drift


_ED_NAME = re.compile(r"(?<![A-Za-z0-9_])ed25519(?![A-Za-z0-9_])|(?<!-u )(?<!unset )MIND_EVIDENCE_ED25519_KEY",
                      re.IGNORECASE)
_ED_MARK = re.compile(r"retir|refus|histor|verify[- ]only", re.IGNORECASE)
# The exempt list: each topic only in the file that carries it.
ED_EXEMPT = (("docs/rfcs/0013-*.md", r"\bTLS\b|\bX\.?509\b"),
             ("docs/rfcs/0020-*.md", r"\bMUST NOT\b"))
_ITEM_RX = re.compile(r"(?:[-*+]\s|\d+[.)]\s)")
_SENT_RX = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`*_\[(\"])|;\s+")


def sentences(text: str) -> list[tuple[int, str]]:
    """(first line, text) per sentence or clause: a heading, a table cell or a code line
    is one unit; a paragraph or list item is split at `.` / `!` / `?` and at `;`."""
    out: list[tuple[int, str]] = []
    buf: list[tuple[int, str]] = []
    fence = False

    def flush() -> None:
        if buf:
            out.extend((buf[0][0], s) for s in _SENT_RX.split(" ".join(t for _, t in buf)))
            buf.clear()
    for n, raw in enumerate(text.splitlines(), 1):
        s = re.sub(r"^(?:>\s?)+|^/{2,}!?\s?", "", raw.strip()).strip()
        if _FENCE_RX.match(s):
            flush()
            fence = not fence
        elif fence or s.startswith("#"):
            flush()
            out.append((n, s))
        elif s.startswith("|"):
            flush()
            out.extend((n, c) for c in s.split("|") if c.strip())
        elif not s:
            flush()
        else:
            if _ITEM_RX.match(s):
                flush()
            buf.append((n, s))
    flush()
    return out


def check_ed25519_sentences(root: Path, files: list[Path]) -> list[str]:
    """A sentence that names Ed25519 says retired, refused, historical or verify-only."""
    if not (root / MINDC).is_file():
        return []  # a sibling repo names Ed25519 for its own products
    drift, named = [], 0
    for f in files:
        rel = f.relative_to(root).as_posix()
        exempt = [rx for g, rx in ED_EXEMPT if fnmatch.fnmatch(rel, g)]
        for n, s in sentences(f.read_text(encoding="utf-8", errors="replace")):
            if not _ED_NAME.search(s):
                continue
            named += 1
            if not _ED_MARK.search(s) and not any(re.search(rx, s) for rx in exempt):
                drift.append(f"DRIFT [ed25519-sentence] {rel}:{n}: names Ed25519 but does not say "
                             f"retired, refused, historical or verify-only: {s[:160]!r}")
    print(f"[{'FAIL' if drift else 'PASS'}] ed25519-sentence: {named} sentences name Ed25519")
    return drift


_CI_CLAIM_RX = re.compile(r"\bCI\s+(?:enforces|runs|checks|gates)\b")
_CARGO_TOOL_RX = re.compile(r"(?<![\w-])cargo-([a-z][a-z0-9]*(?:-[a-z0-9]+)*)")
CI_WORKFLOW_GLOBS = (".github/**/*.yml", ".github/**/*.yaml")


def check_ci_tool_claims(root: Path, files: list[Path]) -> list[str]:
    """A tool that a doc says CI runs is run by a workflow step (a comment or an install is not a run)."""
    wf = sorted({p for g in CI_WORKFLOW_GLOBS for p in root.glob(g) if p.is_file()})
    runs = "\n".join(ln for p in wf for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()
                     if not ln.lstrip().startswith("#"))
    drift, named = [], 0
    for f in sorted({*files, *(p for p in root.glob("*.md") if p.is_file())}):
        rel = f.relative_to(root).as_posix()
        for n, s in sentences(f.read_text(encoding="utf-8", errors="replace")):
            if not _CI_CLAIM_RX.search(s):
                continue
            for tool in dict.fromkeys(_CARGO_TOOL_RX.findall(s)):
                named += 1
                if not re.search(rf"\bcargo[ \t]+(?:\+\S+[ \t]+)?{re.escape(tool)}(?![\w-])", runs):
                    drift.append(f"DRIFT [ci-tool] {rel}:{n}: says CI runs cargo-{tool}, but no step of "
                                 f"the {len(wf)} workflow files runs `cargo {tool}`")
    if named:
        print(f"[{'FAIL' if drift else 'PASS'}] ci-tool: {named} CI tool claims, {len(wf)} workflow files")
    return drift


def check_all(root: Path, phrases: list[tuple[str, str]], files: list[Path]) -> list[str]:
    return (check_code_surfaces(root, phrases) + check_pass_prints(root) + check_verify_labels(root)
            + check_verify_samples(root, files) + check_ed25519_sentences(root, files)
            + check_ci_tool_claims(root, files))
