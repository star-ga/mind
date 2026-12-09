#!/usr/bin/env python3
"""Gate tests for scripts/check_claims.py: each case breaks one input and requires red.

All seven suites live in ONE file on purpose (scripts/check_gate_wiring.py holds the
harness surface to a ceiling); suites 6 and 7 read tests/check_claims_plants.toml.

SUITE 1 - the cost claim is DERIVED from config/token_pricing.toml and the benchmark
  (README once printed $6,780/year over a $396 method); each input is mutated in turn.
SUITE 2 - a count PRINTED on a surface equals the derived count (`surface_regex`):
  the number, the sentence and the surface file are mutated; the live manifest is wired.
SUITE 3 - a floor keeps ratcheting: a lag past the declared maximum, or none, is red.
SUITE 4 - a documented installer pipeline hands its variable to the installer
  (`MIND_VERSION=v curl URL | sh` gives it to curl only); the right form runs beside it.
SUITE 5 - the identity coverage list is complete and true: removed, doubled, unknown,
  missing-workload, non-pinning and both-workload-and-reason rows are red.
SUITE 6 - the planted cases of scripts/check_claims_rules.py (test data, not in the file
  under test): each phrase and Ed25519 sentence in ten shapes, code surfaces, fixed
  verdict prints, mindc verify samples and labels; retirement and plain lines stay green.
SUITE 7 - each sibling repo's declared checkout shape of this repo runs the whole gate;
  a sparse shape without scripts/check_claims_rules.py fails closed and names it.

Run:  python3 tests/check_claims_gate_tests.py
Exit: 0 = all cases pass, 1 = a case failed (prints the offending case).
"""
from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CHECK = REPO / "scripts" / "check_claims.py"
PRICING = REPO / "config" / "token_pricing.toml"
CAPS = REPO / "config" / "capabilities.toml"

# A minimal surface tree: the synthetic README must pass the phrase and canonical-IR
# checks to isolate the cost assertion; MODE=phrases skips [counts] (needs a real tree).
COST_README_TEMPLATE = """# Fixture surface

Canonical IR: mic@1 text, mic@3 binary.

| Format | Tokens | Annual (1M IRs) |
|--------|--------|-----------------|
{table}

**{claim}.**
"""


def cost_table(pricing: dict, results: dict) -> str:
    """The published cost TABLE, rendered from the benchmark output (once hand-typed)."""
    cost = results["cost_model"]
    lines = []
    for display, label in pricing["claim"].get("table_labels", {}).items():
        lines.append(
            f"| {display} | {cost['per_format_tokens'][label]} "
            f"| ${cost['per_format_annual_usd'][label]:,.0f} |"
        )
    return "\n".join(lines)


def cost_run_gate(root: Path) -> tuple[int, str]:
    env = dict(os.environ)
    env["CHECK_CLAIMS_ROOT"] = str(root)
    env["CHECK_CLAIMS_CAPS"] = str(REPO / "config" / "capabilities.toml")
    env["CHECK_CLAIMS_SURFACES"] = "README.md"
    env["CHECK_CLAIMS_MODE"] = "phrases"
    proc = subprocess.run(
        [sys.executable, str(CHECK)],
        env=env, capture_output=True, text=True, check=False,
    )
    return proc.returncode, proc.stdout + proc.stderr


def build_fixture(tmp: Path, *, claim: str, pricing_text: str, results: dict,
                  table: str | None = None) -> None:
    (tmp / "config").mkdir(parents=True, exist_ok=True)
    (tmp / "benchmarks").mkdir(parents=True, exist_ok=True)
    (tmp / "config" / "token_pricing.toml").write_text(pricing_text, encoding="utf-8")
    (tmp / "benchmarks" / "mic_map_benchmark_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    pricing = tomllib.loads(pricing_text)
    if table is None:
        table = cost_table(pricing, results)
    body = COST_README_TEMPLATE.format(claim=claim, table=table)
    # Every surface the config declares must carry the claim, so the fixture
    # mirrors the real repo's surface list rather than assuming README alone.
    surfaces = pricing["claim"].get("surfaces", ["README.md"])
    for rel in surfaces:
        path = tmp / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    (tmp / "README.md").write_text(body, encoding="utf-8")


def expected_claim(pricing: dict, results: dict) -> str:
    """Independent re-derivation of the sentence (NOT imported from check_claims.py)."""
    m = pricing["measurement"]
    field = m["token_field"]
    rows = {r["label"]: r for r in results["measurements"]}
    base = rows[m["baseline_label"]][field]
    cand = rows[m["candidate_label"]][field]
    price = pricing["pricing"]["input_usd_per_1k_tokens"]
    volume = pricing["workload"]["ir_operations_per_year"]
    saving = (base - cand) * volume / 1000.0 * price
    return pricing["claim"]["template"].format(
        price_per_1k=f"{price:g}",
        price_as_of=pricing["pricing"]["as_of"],
        annual_savings=f"{saving:,.0f}",
        volume_human=pricing["workload"]["volume_human"],
    )


def cost_main() -> int:
    if not PRICING.is_file():
        print(f"FAIL setup: {PRICING} does not exist — the price input must be committed")
        return 1
    pricing_text = PRICING.read_text(encoding="utf-8")
    pricing = tomllib.loads(pricing_text)
    results_path = REPO / pricing["measurement"]["results_json"]
    if not results_path.is_file():
        print(f"FAIL setup: {results_path} does not exist — benchmark output must be committed")
        return 1
    results = json.loads(results_path.read_text(encoding="utf-8"))
    good = expected_claim(pricing, results)

    failures: list[str] = []

    def case(name: str, *, claim: str, results_mut: dict, pricing_mut: str, want_ok: bool,
             table: str | None = None) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            build_fixture(tmp, claim=claim, pricing_text=pricing_mut,
                          results=results_mut, table=table)
            rc, out = cost_run_gate(tmp)
            ok = rc == 0
            if ok != want_ok:
                failures.append(
                    f"{name}: expected {'PASS' if want_ok else 'FAIL'}, got rc={rc}\n{out}"
                )
            elif not want_ok and "DRIFT [cost-claim]" not in out:
                # The ARITHMETIC tag, not the phrase category: capabilities.toml also lists
                # the $6,780 headline, so the phrase hit alone would hide a deleted check.
                failures.append(
                    f"{name}: failed for the wrong reason (no DRIFT [cost-claim])\n{out}"
                )
            # scripts/gate_assert.py counts a PASS/FAIL line as one assertion (`ok `/`BAD`
            # once counted as nothing: nine cases published `asserted=0`).
            print(f"  [{'PASS' if ok == want_ok else 'FAIL'}] {name} (rc={rc})")

    # 1. Agreement: the derived sentence on the surface passes.
    case("agreement", claim=good, results_mut=results, pricing_mut=pricing_text, want_ok=True)

    # 2. The historical defect: a hand-typed headline the benchmark never produced.
    case(
        "stale_headline_6780",
        claim="MIC saves $6,780/year per million IR operations vs JSON",
        results_mut=results, pricing_mut=pricing_text, want_ok=False,
    )

    # 3. Benchmark output moves, README does not.
    moved = json.loads(json.dumps(results))
    for row in moved["measurements"]:
        if row["label"] == pricing["measurement"]["candidate_label"]:
            row[pricing["measurement"]["token_field"]] += 40
    case("benchmark_moved", claim=good, results_mut=moved, pricing_mut=pricing_text, want_ok=False)

    # 4. Price input moves, README does not.
    repriced = pricing_text.replace(
        f"input_usd_per_1k_tokens = {pricing['pricing']['input_usd_per_1k_tokens']}",
        "input_usd_per_1k_tokens = 0.03",
    )
    if repriced == pricing_text:
        failures.append("repricing mutation did not apply — check the config key spelling")
    case("price_moved", claim=good, results_mut=results, pricing_mut=repriced, want_ok=False)

    # 5. Fail closed when the tokenizer view is missing: a chars/4 estimate must
    #    never silently back a dollar figure.
    untokenized = json.loads(json.dumps(results))
    for row in untokenized["measurements"]:
        row[pricing["measurement"]["token_field"]] = None
    case("tokenizer_missing", claim=good, results_mut=untokenized, pricing_mut=pricing_text, want_ok=False)

    # 6. A hand-edited cost block in the benchmark output cannot override the
    #    gate's own arithmetic.
    forged = json.loads(json.dumps(results))
    forged.setdefault("cost_model", {})["annual_savings_usd"] = 6780.0
    case("forged_cost_block", claim=good, results_mut=forged, pricing_mut=pricing_text, want_ok=False)

    # 7. The table under the headline is derived too: a row hand-edited back to the
    #    old chars/4 estimate must go red even though the sentence still agrees.
    stale_table = "\n".join(
        # 67 tokens / $117 are the pre-fix chars/4 numbers for this row.
        "| TOON | 67 | $117 |" if line.startswith("| TOON ") else line
        for line in cost_table(pricing, results).splitlines()
    )
    case("stale_table_row", claim=good, results_mut=results, pricing_mut=pricing_text,
         want_ok=False, table=stale_table)

    # 8. The ONE silent path, kept narrow: a sibling repo with no token_pricing.toml
    #    publishes no cost claim. Every other missing input above fails closed.
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        build_fixture(tmp, claim=good, pricing_text=pricing_text, results=results)
        (tmp / "config" / "token_pricing.toml").unlink()
        rc, out = cost_run_gate(tmp)
        if rc != 0 or "no cost claim to verify" not in out:
            failures.append(f"sibling_without_config: expected a clean skip, got rc={rc}\n{out}")
        print(f"  [{'PASS' if rc == 0 else 'FAIL'}] sibling_without_config (rc={rc})")

    # 9. The real repo tree must satisfy the gate end to end.
    rc = subprocess.run([sys.executable, str(CHECK)], cwd=REPO,
                        capture_output=True, text=True, check=False)
    if rc.returncode != 0:
        failures.append(f"repo_tree: check_claims.py failed on the real tree\n{rc.stdout}{rc.stderr}")
    print(f"  [{'PASS' if rc.returncode == 0 else 'FAIL'}] repo_tree (rc={rc.returncode})")

    if failures:
        print("\ncheck_claims cost gate: FAILED")
        for f in failures:
            print("-" * 70)
            print(f)
        return 1
    print("\ncheck_claims cost gate: OK — the published figure is derived, not typed")
    return 0

# ==========================================================================
# SUITE 2 — a count PRINTED on a public surface must equal the derived count
# ==========================================================================

FIXTURE_FILES = 12

MANIFEST_TEMPLATE = """
[ir]
canonical_text   = "mic@1"
canonical_binary = "mic@3"

[counts.fixture_files]
declared          = {declared}
mode              = "floor"
{floor_line}kind              = "glob_count"
globs             = ["tests/**/*.rs"]
surface           = "README.md"
surface_regex     = '([\\d,]+)\\+ test files'
surface_mode      = "{surface_mode}"
surface_tolerance = {surface_tolerance}
note              = "fixture"
"""

SURFACE_README_TEMPLATE = """# Fixture surface

Canonical IR: mic@1 text, mic@3 binary.

{sentence}
"""


def write_tree(root: Path, sentence: str, n_files: int = FIXTURE_FILES) -> None:
    (root / "tests").mkdir(parents=True, exist_ok=True)
    for i in range(n_files):
        (root / "tests" / f"t{i:03d}.rs").write_text(
            "#[test]\nfn t() {}\n", encoding="utf-8"
        )
    (root / "README.md").write_text(
        SURFACE_README_TEMPLATE.format(sentence=sentence), encoding="utf-8"
    )


def surface_run_gate(root: Path, caps: Path, surfaces: str = "README.md", mode: str = "full") -> tuple[int, str]:
    env = dict(os.environ, CHECK_CLAIMS_MODE=mode)
    env["CHECK_CLAIMS_ROOT"] = str(root)
    env["CHECK_CLAIMS_CAPS"] = str(caps)
    env["CHECK_CLAIMS_SURFACES"] = surfaces
    proc = subprocess.run(
        [sys.executable, str(CHECK)],
        env=env, capture_output=True, text=True, check=False,
    )
    return proc.returncode, proc.stdout + proc.stderr


def surface_case(
    label: str,
    *,
    sentence: str,
    want_red: bool,
    surface_mode: str = "floor",
    surface_tolerance: int = 0,
    n_files: int = FIXTURE_FILES,
    drop_surface: bool = False,
) -> bool:
    """One fixture run. Returns True when the gate behaved as required."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        write_tree(root, sentence, n_files)
        surfaces = "README.md"
        if drop_surface:
            (root / "README.md").unlink()
            # The forbidden-phrase leg needs SOME surface, or the gate exits 2
            # ("no surfaces found") for an unrelated reason and proves nothing.
            (root / "OTHER.md").write_text(
                "Canonical IR: mic@1 text, mic@3 binary.\n", encoding="utf-8"
            )
            surfaces = "OTHER.md"
        caps = root / "caps.toml"
        caps.write_text(
            MANIFEST_TEMPLATE.format(
                declared=3, floor_line="floor_tolerance   = 99\n",
                surface_mode=surface_mode, surface_tolerance=surface_tolerance
            ),
            encoding="utf-8",
        )
        rc, out = surface_run_gate(root, caps, surfaces)

    red = rc != 0
    right_reason = "DRIFT [counts/fixture_files]" in out
    ok = red == want_red and (right_reason if want_red else True)
    print(f"[{'PASS' if ok else 'FAIL'}] {label}: rc={rc} want_red={want_red}")
    if not ok:
        print(out)
    return ok


def live_wiring() -> bool:
    """The LIVE manifest must wire the surface leg to the README test counts."""
    caps = tomllib.loads(CAPS.read_text(encoding="utf-8"))
    counts = caps.get("counts", {})
    ok = True
    for name in ("rust_test_files", "rust_test_fns"):
        spec = counts.get(name, {})
        wired = bool(spec.get("surface_regex"))
        print(f"[{'PASS' if wired else 'FAIL'}] live manifest: counts[{name}] "
              f"parses its surface number")
        ok &= wired
        if not wired:
            continue
        # The regex must actually match the declared surface TODAY: a pattern
        # that matches nothing is a check that asserts nothing.
        surface = REPO / spec["surface"]
        hits = re.findall(spec["surface_regex"], surface.read_text(encoding="utf-8"))
        print(f"[{'PASS' if hits else 'FAIL'}] live manifest: counts[{name}] "
              f"regex matches {spec['surface']} (hits={len(hits)})")
        ok &= bool(hits)
    return bool(ok)


def surface_main() -> int:
    n = FIXTURE_FILES
    results = [
        # Agreement: the surface prints exactly what the tree holds.
        surface_case("floor: surface number equals derived",
             sentence=f"A suite across {n}+ test files.", want_red=False),
        # The defect: the surface under-claims far beyond the staleness bound.
        surface_case("floor: stale surface number is DRIFT",
             sentence=f"A suite across {n - 5}+ test files.", want_red=True),
        # A surface may lag by at most the declared bound.
        surface_case("floor: lag within tolerance passes",
             sentence=f"A suite across {n - 2}+ test files.",
             surface_tolerance=3, want_red=False),
        surface_case("floor: lag beyond tolerance is DRIFT",
             sentence=f"A suite across {n - 5}+ test files.",
             surface_tolerance=3, want_red=True),
        # Over-claiming is drift in floor mode whatever the tolerance.
        surface_case("floor: over-claim is DRIFT",
             sentence=f"A suite across {n + 1}+ test files.",
             surface_tolerance=99, want_red=True),
        # exact mode is two-sided.
        surface_case("exact: equal passes",
             sentence=f"A suite across {n}+ test files.",
             surface_mode="exact", want_red=False),
        surface_case("exact: off by one is DRIFT",
             sentence=f"A suite across {n + 1}+ test files.",
             surface_mode="exact", want_red=True),
        # Vacuity: a surface that no longer prints the claim must fail CLOSED,
        # never silently stop being checked.
        surface_case("sentence removed from surface is DRIFT",
             sentence="A suite of tests.", want_red=True),
        surface_case("declared surface missing is DRIFT",
             sentence=f"A suite across {n}+ test files.",
             drop_surface=True, want_red=True),
        # Every printed occurrence is checked, not just the first.
        surface_case("second stale occurrence is DRIFT",
             sentence=(f"A suite across {n}+ test files.\n\n"
                       f"Elsewhere: {n - 5}+ test files."),
             want_red=True),
        live_wiring(),
    ]
    failed = results.count(False)
    # Advisory, NOT a `ran=<n> fail=<k>` marker (smoke_wiring_lint.py refuses a typed
    # total): the per-case [PASS]/[FAIL] lines are the evidence the shim counts.
    print(f"check_claims surface-count gate: cases={len(results)} failed={failed}")
    if failed:
        print("FAILED — the surface-count comparison is not load-bearing")
        return 1
    print("OK — every mutation of a printed count reddens the gate")
    return 0


# ==========================================================================
# SUITE 3 — a floor that lags the tree has stopped being a ratchet
# ==========================================================================
# A floor entry declares `floor_tolerance`, its maximum lag below the tree; a lag past
# it, or no bound, is DRIFT (FLOORS ARE RATCHETS in scripts/check_claims.py: floor 13
# against 42 std/ files once let ~70% of std/ be deleted under a [PASS]).


def floor_case(
    label: str,
    *,
    declared: int,
    want_red: bool,
    floor_tolerance: int | None = 0,
    expect: str = "",
    n_files: int = FIXTURE_FILES,
) -> bool:
    """One manifest-floor fixture run. True when the gate behaved as required."""
    floor_line = "" if floor_tolerance is None else f"floor_tolerance   = {floor_tolerance}\n"
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # The surface prints the derived count exactly, so the SURFACE leg is
        # silent and every red below is attributable to the manifest leg.
        write_tree(root, f"A suite across {n_files}+ test files.", n_files)
        caps = root / "caps.toml"
        caps.write_text(
            MANIFEST_TEMPLATE.format(
                declared=declared, floor_line=floor_line,
                surface_mode="floor", surface_tolerance=99,
            ),
            encoding="utf-8",
        )
        rc, out = surface_run_gate(root, caps)

    red = rc != 0
    ok = red == want_red and (expect in out if want_red else True)
    print(f"[{'PASS' if ok else 'FAIL'}] {label}: rc={rc} want_red={want_red}")
    if not ok:
        print(out)
    return ok


def live_floors() -> bool:
    """Every floor in the LIVE manifest must carry its ratchet bound (the bound EXISTS)."""
    caps = tomllib.loads(CAPS.read_text(encoding="utf-8"))
    ok = True
    floors = [n for n, spec in caps.get("counts", {}).items()
              if spec.get("mode") == "floor"]
    for name in floors:
        spec = caps["counts"][name]
        bounded = "floor_tolerance" in spec
        print(f"[{'PASS' if bounded else 'FAIL'}] live manifest: counts[{name}] "
              f"declares its ratchet bound")
        ok &= bounded
    print(f"[{'PASS' if floors else 'FAIL'}] live manifest: floor entries found "
          f"({len(floors)})")
    return bool(ok and floors)


def floor_main() -> int:
    n = FIXTURE_FILES
    results = [
        # The ratchet still bites downward: the tree may not fall below.
        floor_case("floor breached by the tree is DRIFT",
                   declared=n + 1, want_red=True, floor_tolerance=0,
                   expect="floor breached"),
        # Exactly current, no slack: the healthy state.
        floor_case("floor equal to the tree passes",
                   declared=n, want_red=False, floor_tolerance=0),
        # The defect: a floor far below the tree used to print [PASS].
        floor_case("floor stale beyond its bound is DRIFT",
                   declared=3, want_red=True, floor_tolerance=0,
                   expect="ratchets nothing"),
        # A declared amount of slack is allowed, and no more.
        floor_case("floor lag within its bound passes",
                   declared=n - 2, want_red=False, floor_tolerance=3),
        floor_case("floor lag beyond its bound is DRIFT",
                   declared=n - 5, want_red=True, floor_tolerance=3,
                   expect="ratchets nothing"),
        # Fail-closed: an unbounded floor asserts nothing about growth.
        floor_case("floor without a bound is DRIFT",
                   declared=n, want_red=True, floor_tolerance=None,
                   expect="floor_tolerance"),
        live_floors(),
    ]
    failed = results.count(False)
    print(f"check_claims floor-ratchet gate: cases={len(results)} failed={failed}")
    if failed:
        print("FAILED — a stale floor is still reported as a pass")
        return 1
    print("OK — a floor that stops ratcheting reddens the gate")
    return 0


# ==========================================================================
# SUITE 4 — a documented installer pipeline hands its variable to the installer
# ==========================================================================

INSTALL_URL = "https://example.invalid/install.sh"
INSTALL_CAPS = '[ir]\ncanonical_text   = "mic@1"\ncanonical_binary = "mic@3"\n'
INSTALL_README = "Canonical IR: mic@1 text, mic@3 binary.\n"


def doc(*lines: str) -> str:
    """A page that shows each line as a command in one fenced block."""
    return "# Install\n\n```sh\n" + "\n".join(lines) + "\n```\n"


def install_case(
    label: str,
    files: dict[str, str],
    *,
    red_in: str | None = None,
    vacuous: bool = False,
    examined: tuple[str, int] | None = None,
) -> bool:
    """One fixture tree. A red case names the file the DRIFT line must point at,
    and the line must be the wrong-side finding: the "page shows no command" line
    would otherwise hide a missed command on a one-command page (`vacuous` marks
    the case that wants that line). A green case that names `examined` must show
    the check counted that many pipe-to-shell commands on that file."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        files = {"README.md": "", **files}
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text + (INSTALL_README if rel == "README.md" else ""),
                            encoding="utf-8")
        caps = root / "caps.toml"
        caps.write_text(INSTALL_CAPS, encoding="utf-8")
        env = dict(os.environ, CHECK_CLAIMS_ROOT=str(root), CHECK_CLAIMS_CAPS=str(caps),
                   CHECK_CLAIMS_SURFACES="README.md:docs/**/*.md", CHECK_CLAIMS_MODE="phrases")
        proc = subprocess.run([sys.executable, str(CHECK)], env=env,
                              capture_output=True, text=True, check=False)
    out = proc.stdout + proc.stderr
    if red_in is not None:
        drift = [ln for ln in out.splitlines() if ln.startswith(f"DRIFT [installer] {red_in}:")]
        empty = [ln for ln in drift if "shows no installer command" in ln]
        ok = proc.returncode != 0 and bool(empty if vacuous else set(drift) - set(empty))
    else:
        ok = proc.returncode == 0 and (
            examined is None
            or f"installer env {examined[0]} ({examined[1]} pipe-to-shell" in out)
    print(f"[{'PASS' if ok else 'FAIL'}] {label}: rc={proc.returncode} red_in={red_in}")
    if not ok:
        print(out)
    return ok


def live_install() -> bool:
    """The LIVE page must show the pin on the installer, and the gate must count it.

    Fixture cases alone would stay green if the real page lost its pin example
    or the surface glob stopped reaching it.
    """
    text = (REPO / "docs" / "install.md").read_text(encoding="utf-8")
    pinned = re.search(r"\|\s*MIND_VERSION=v\d+\.\d+\.\d+\s+sh\b", text) is not None
    proc = subprocess.run([sys.executable, str(CHECK)], cwd=REPO,
                          capture_output=True, text=True, check=False)
    counted = re.search(r"\[PASS\] installer env docs/install\.md \([1-9]\d* pipe-to-shell",
                        proc.stdout) is not None
    for what, ok in (("docs/install.md pins on the installer", pinned),
                     ("the gate counts its installer commands", counted),
                     ("the gate is green on the real tree", proc.returncode == 0)):
        print(f"[{'PASS' if ok else 'FAIL'}] live: {what}")
    return pinned and counted and proc.returncode == 0


def install_main() -> int:
    good = f"curl -sSL {INSTALL_URL} | MIND_VERSION=v0.10.3 sh"
    bad = f"MIND_VERSION=v0.10.3 curl -sSL {INSTALL_URL} | sh"
    page = "docs/install.md"
    results = [
        # The healthy page, and the controls that must not turn red.
        install_case("pin on sh passes", {page: doc(good)}, examined=(page, 1)),
        install_case("dry run on sh passes",
                     {page: doc(f"curl -sSL {INSTALL_URL} | MIND_DRY_RUN=1 sh")},
                     examined=(page, 1)),
        install_case("export before curl reaches sh and passes",
                     {page: doc(f"export MIND_VERSION=v0.10.3; curl -sSL {INSTALL_URL} | sh")},
                     examined=(page, 1)),
        install_case("a variable for curl itself passes",
                     {page: doc(f"HTTPS_PROXY=http://p:3128 curl -sSL {INSTALL_URL} | sh")},
                     examined=(page, 1)),
        install_case("a sibling repo without the page passes", {}),
        # The defect, in every shape a page can show it.
        install_case("pin before curl is DRIFT", {page: doc(bad)}, red_in=page),
        install_case("dry run before curl is DRIFT",
                     {page: doc(f"MIND_DRY_RUN=1 curl -sSL {INSTALL_URL} | sh")}, red_in=page),
        install_case("any MIND_ variable is DRIFT, not only the pin",
                     {page: doc(f"MIND_INSTALL_DIR=/opt/m curl -sSL {INSTALL_URL} | sh")},
                     red_in=page),
        install_case("wget is DRIFT",
                     {page: doc(f"MIND_VERSION=v0.10.3 wget -qO- {INSTALL_URL} | sh")},
                     red_in=page),
        install_case("env prefix is DRIFT",
                     {page: doc(f"env MIND_VERSION=v0.10.3 curl -sSL {INSTALL_URL} | sh")},
                     red_in=page),
        install_case("bash and sudo sinks are DRIFT",
                     {page: doc(f"MIND_VERSION=v0.10.3 curl -sSL {INSTALL_URL} | sudo -E bash -s --")},
                     red_in=page),
        install_case("a non-curl first stage is DRIFT",
                     {page: doc("MIND_VERSION=v0.10.3 cat scripts/install.sh | sh")},
                     red_in=page),
        install_case("shell prompt prefix is DRIFT", {page: doc("$ " + bad)}, red_in=page),
        install_case("inline code in prose is DRIFT",
                     {page: f"# Install\n\nRun `{bad}` to pin.\n"}, red_in=page),
        install_case("backslash continuation is DRIFT",
                     {page: doc(f"MIND_VERSION=v0.10.3 curl -sSL \\\n  {INSTALL_URL} | sh")},
                     red_in=page),
        install_case("trailing pipe continuation is DRIFT",
                     {page: doc(f"MIND_VERSION=v0.10.3 curl -sSL {INSTALL_URL} |\n  sh")},
                     red_in=page),
        install_case("a table cell shows the pipe escaped and is DRIFT",
                     {page: doc(good) + f"\n| Linux | `{bad.replace('|', chr(92) + '|')}` |\n"},
                     red_in=page),
        install_case("a table cell with the pin on sh passes",
                     {page: doc(good) + f"\n| Linux | `{good.replace('|', chr(92) + '|')}` |\n| Shell | sh |\n"},
                     examined=(page, 2)),
        install_case("irm piped to iex passes",
                     {page: doc(good, f"irm {INSTALL_URL} | iex")}, examined=(page, 2)),
        install_case("a script parameter on iex is DRIFT",
                     {page: doc(good, f"irm {INSTALL_URL} | iex -Version v0.10.3")}, red_in=page),
        install_case("a script parameter on irm is DRIFT",
                     {page: doc(good, f"irm {INSTALL_URL} -Version v0.10.3 | Invoke-Expression")},
                     red_in=page),
        # First-match masking: a good command earlier must not hide a bad one.
        install_case("a good command first does not hide a bad one",
                     {page: doc(good, "", bad)}, red_in=page),
        # Sibling sites: every surface the gate reads carries its own proof.
        install_case("README.md surface is DRIFT",
                     {page: doc(good), "README.md": doc(bad)}, red_in="README.md"),
        install_case("a second docs page is DRIFT",
                     {page: doc(good), "docs/other.md": doc(bad)}, red_in="docs/other.md"),
        install_case("usage comment of scripts/install.sh is DRIFT",
                     {page: doc(good), "scripts/install.sh": f"#!/bin/sh\n#   {bad}\n"},
                     red_in="scripts/install.sh"),
        install_case("usage comment of scripts/install.ps1 is DRIFT",
                     {page: doc(good), "scripts/install.ps1": f"# Usage:\n#   {bad}\n"},
                     red_in="scripts/install.ps1"),
        # Vacuity: the page that exists to show the command shows none.
        install_case("docs/install.md without an installer command is DRIFT",
                     {page: "# Install\n\nDownload a release.\n"}, red_in=page, vacuous=True),
        live_install(),
    ]
    failed = results.count(False)
    print(f"check_claims installer-env gate: cases={len(results)} failed={failed}")
    if failed:
        print("FAILED — a variable on the download tool is still reported as a pass")
        return 1
    print("OK — an installer variable on the wrong side of the pipe reddens the gate")
    return 0


def identity_case(label: str, edit, want: str | None) -> bool:
    """Gate on a copy of the live inputs with the list edited; want=None is green."""
    ident = REPO / "docs" / "identity_coverage.toml"
    text = ident.read_text(encoding="utf-8")
    sources = [r["source"] for r in tomllib.loads(text)["module"] if "source" in r]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "README.md").write_text(COST_README_TEMPLATE.format(table="", claim="x"), encoding="utf-8")
        stems = [f"std/{m.name}" for m in (REPO / "std").glob("*.mind")]
        for rel in ["src/intrinsics.rs", "tests/cross_substrate_identity", *sources, *stems]:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (shutil.copytree if (REPO / rel).is_dir() else shutil.copy)(REPO / rel, root / rel)
        (root / "docs").mkdir()
        (root / "docs" / ident.name).write_text(edit(text), encoding="utf-8")
        rc, out = cost_run_gate(root)
    ok = rc == 0 if want is None else rc != 0 and f"DRIFT [identity] {want}" in out
    print(f"[{'PASS' if ok else 'FAIL'}] {label}: rc={rc}")
    if not ok:
        print(out)
    return ok


def identity_main() -> int:
    K = "__mind_blas_dot_q16_v"
    row = lambda kind, name: rf'\[\[{kind}\]\]\nname = "{name}"\n[^\n]*\n(?:source = [^\n]*\n)?\n?'
    cut = lambda kind, name: lambda t: re.sub(row(kind, name), "", t, count=1)
    twice = lambda kind, name: lambda t: t + "\n" + re.search(row(kind, name), t).group(0).rstrip("\n") + "\n"
    swap = lambda old, new: lambda t: t.replace(old, new)
    cases = [
        ("the live list is green", lambda t: t, None),
        ("a module row removed", cut("module", "aes_gcm"), "module 'aes_gcm' is on neither side"),
        ("a kernel row removed", cut("kernel", K), f"kernel '{K}' is on neither side"),
        ("a module row doubled", twice("module", "aes_gcm"), "module 'aes_gcm' is listed twice"),
        ("a kernel row doubled", twice("kernel", K), f"kernel '{K}' is listed twice"),
        ("an unknown module", lambda t: t + '\n[[module]]\nname = "no_such"\nreason = "x"\n', "module 'no_such' is not in the tree"),
        ("a workload that does not exist", swap('"dot-l2-q16"', '"no-such-workload"'), f"kernel '{K}': workload 'no-such-workload' does not exist"),
        ("a workload that does not call the kernel", swap('"dot-l2-q16"', '"dot-l1-q16"'), f"kernel '{K}': workload 'dot-l1-q16' does not pin it"),
        ("a row with both workload and reason", swap('name = "aes_gcm"\n', 'name = "aes_gcm"\nworkload = "collatz"\n'), "module 'aes_gcm': give exactly one"),
    ]
    failed = [identity_case(f"{label} is DRIFT" if want else label, edit, want) for label, edit, want in cases].count(False)
    print(f"check_claims identity-coverage gate: cases={len(cases)} failed={failed}")
    return int(bool(failed))


PLANTS = REPO / "tests" / "check_claims_plants.toml"
PLANT_SURFACES = "README.md:docs/**/*.md:examples/compliance/*.mind"


def plant_cases(d: dict, rule_phrases: list[str]) -> list[tuple[str, dict, bool, str, bool, tuple]]:
    """(label, files, want_red, line starts the gate must print ('|'-separated), link the
    verifier kit, (checkout of this repo the gate runs from: None = REPO, surfaces))."""
    rd, own = (lambda text: {"README.md": f"mic@1 mic@3\n\n{text}\n"}), (None, PLANT_SURFACES)
    shape = lambda t, s: (lambda b: b.upper() if s.get("upper") else b)(
        s.get("prefix", "") + (t.replace(s["old"], s["new"], s.get("count", 1)) if "old" in s else t))
    cases = []
    for kit, lst in ((False, dict.fromkeys([*d["phrases"], *rule_phrases])), (True, d.get("sentences", []))):
        for t, s in ((t, s) for t in lst for s in d["shape"]):
            rel = s.get("file", "README.md")
            files = rd(shape(t, s)) if rel == "README.md" else {**rd(""), rel: shape(t, s) + '\nfn main() { print("x"); }\n'}
            cases.append((f"{t!r} {s['name']}", files, True, f"[FAIL] surface {rel}|DRIFT [ed25519-sentence] {rel}:", kit, own))
    cases += [(f"green: {g!r}", rd(g), False, "[PASS] surface README.md", True, own) for g in d.get("green", [])]
    cases += [(c["label"], {**rd(""), **c["files"]}, c["red"], c["must"], c.get("kit", False), own) for c in d.get("plant", [])]
    for c in d.get("live", []):
        live = (REPO / c["file"]).read_text(encoding="utf-8")
        if c["old"] not in live:
            raise ValueError(f"plant {c['label']}: {c['old']!r} is not in {c['file']}")
        cases.append((c["label"], {**rd(""), c["file"]: live.replace(c["old"], c["new"], 1)}, True, c["must"], True, own))
    for c in d.get("consumer", []):  # suite 7: the gate from each sibling's declared checkout shape
        sparse = [f for f in c["files"] if not f.endswith("check_claims_rules.py")] or None
        for name, plant, files, red, must in (
                ("declared shape", "", c["files"], False, "check_claims: OK — 1 surfaces"),
                ("declared shape, planted", c["plant"], c["files"], True, f"[FAIL] surface {c['surface']}"),
                *([("without the rules file", "", sparse, True, "check_claims: MISSING scripts/check_claims_rules.py")]
                  if c["files"] else [])):
            cases.append((f"consumer {c['name']} {name} ({c['declared']})", {c["surface"]: f"mic@1 mic@3\n{plant}\n"},
                          red, must, False, (files or None, c["surfaces"])))
    return cases


def phrase_main() -> int:
    """Suites 6 and 7: each case of tests/check_claims_plants.toml on a fresh tree."""
    sys.path.append(str(REPO / "scripts"))  # check_claims_rules.py by name; appended, so no stdlib name is shadowed
    rules = importlib.import_module("check_claims_rules")
    d = tomllib.loads(PLANTS.read_text(encoding="utf-8"))
    cases = plant_cases(d, [ph for _, ph in rules.forbidden_phrases(tomllib.loads(CAPS.read_text(encoding="utf-8")))])
    failed = 0
    for label, files, red, must, kit, (checkout, surfaces) in cases:
        with tempfile.TemporaryDirectory() as td:
            root, mind = Path(td) / "tree", Path(td) / "mind"
            for rel, src in [*((r, REPO / r) for r in (d.get("kit", []) if kit else ())), *((r, None) for r in files)]:
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).unlink(missing_ok=True)
                (root / rel).symlink_to(src) if src else (root / rel).write_text(files[rel], encoding="utf-8")
            for rel in checkout or ():  # a sparse checkout of this repo, as the sibling declares it
                (mind / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(REPO / rel, mind / rel)
            base = mind if checkout else REPO
            env = dict(os.environ, CHECK_CLAIMS_ROOT=str(root), CHECK_CLAIMS_CAPS=str(base / "config" / "capabilities.toml"),
                       CHECK_CLAIMS_SURFACES=surfaces, CHECK_CLAIMS_MODE="phrases")
            proc = subprocess.run([sys.executable, str(base / "scripts" / "check_claims.py")], env=env,
                                  capture_output=True, text=True, check=False)
        rc, out = proc.returncode, proc.stdout + proc.stderr
        ok = (rc != 0) == red and any(ln.startswith(tuple(must.split("|"))) for ln in out.splitlines())
        failed += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: rc={rc}" + ("" if ok else f"\n{out}"))
    print(f"check_claims phrase and consumer-shape gate: cases={len(cases)} failed={failed}")
    return int(bool(failed))


def main() -> int:
    """All suites, every verdict, run unconditionally: no short-circuit."""
    print("=== check_claims: the cost claim must be derived ===")
    cost_rc = cost_main()
    print("\n=== check_claims: a printed count must equal the derived count ===")
    surface_rc = surface_main()
    print("\n=== check_claims: a floor must keep ratcheting ===")
    floor_rc = floor_main()
    print("\n=== check_claims: an installer variable must reach the installer ===")
    install_rc = install_main()
    print("\n=== check_claims: an identity coverage row must be true and complete ===")
    identity_rc = identity_main()
    print("\n=== check_claims: a planted claim reddens the gate, in every shape and sibling checkout ===")
    phrase_rc = phrase_main()
    if cost_rc or surface_rc or floor_rc or install_rc or identity_rc or phrase_rc:
        print(f"\ncheck_claims gate tests: FAILED "
              f"(cost={'FAIL' if cost_rc else 'PASS'}, "
              f"surface={'FAIL' if surface_rc else 'PASS'}, "
              f"floor={'FAIL' if floor_rc else 'PASS'}, "
              f"install={'FAIL' if install_rc else 'PASS'}, "
              f"identity={'FAIL' if identity_rc else 'PASS'}, "
              f"phrase={'FAIL' if phrase_rc else 'PASS'})")
        return 1
    print("\ncheck_claims gate tests: OK — all seven comparisons bite")
    return 0


if __name__ == "__main__":
    sys.exit(main())
