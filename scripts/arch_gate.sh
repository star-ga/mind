#!/usr/bin/env bash
# arch_gate.sh - architectural-governance gate (arch-mind).
#
# Re-scans the tree with arch-mind's MIND reflection at pinned commit c12d08b3
# (c12d08b31a166b774abb775a4b1974dbe2b8b6e0) and enforces .arch-mind/rules.mind.
# Fails closed when:
#   1. the arch-mind binary is missing or does not match the pinned tool hashes,
#   2. .arch-mind/rules.mind is missing or empty,
#   3. sidecar-scan fails or writes nothing,
#   4. check-rules reports 0 rules, or
#   5. any rule regresses against origin/main in its rule direction (merge-
#      procedure interim rule: no rule may get worse than origin/main, while
#      not demanding absolute floors main has never met),
#   6. ARCH_BASE_REF is set and is not a proper ancestor of HEAD, or
#   7. the run is a GitHub Actions run and ARCH_BASE_REF is not set.
# Base (ARCH_BASE_REF; .github/workflows/ci.yml names it for each event): the
# main tip that this change lands on, never a later main, never a commit from
# inside the change. pull_request: HEAD^1, the base parent of the merge commit.
# push: the tip before the push, so a push of several commits is one unit (for
# a fast-forward of one pull request: the two trees of its pull request run).
# workflow_dispatch: HEAD^1, the tip commit only. A base that is not a proper
# ancestor of HEAD (forced push, new branch, no `before`) fails the job, with
# no fallback. MIND-CI (mindci.toml) names origin/main.
# Prints asserted=<rules enforced>.
# --self-test: the same gate on two planted changes of this tree. A new file with no evidence call passes. A lost
# evidence call beside a new file is red, on EVIDENCE_FLOOR.
set -uo pipefail

ARCH_MIND_PIN="c12d08b31a166b774abb775a4b1974dbe2b8b6e0"
CLI_SHA256="bffd3bc841817978de80ac24e81c04c7a119ab823a3c1e31bae618a0c1579660"
REFLECT_SHA256="980ad5c540067c7f98c7ef7e2b519b39836125d7e5d1b2f4c63159bc2cadbf79"
ENGINE_SHA256="910ed02c361d08d774c50168722ee0f121121939e83626701607cce01e2ad153"

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT" || exit 1

if [ "${1:-}" = "--self-test" ]; then
  T="$(mktemp -d "${TMPDIR:-/tmp}/arch-self.XXXXXX")" || exit 1; trap 'rm -rf "$T"' EXIT; bad=0
  planted() { # planted NAME WANTED-STATUS WANTED-TEXT: commits what the caller planted in $T/tree and runs the gate on it
    git -C "$T/tree" add -A && git -C "$T/tree" -c user.name=self-test -c user.email=self@test.invalid commit -q --no-verify -m "$1" || return 1
    ARCH_BASE_REF=HEAD^1 bash "$T/tree/scripts/arch_gate.sh" > "$T/log" 2>&1; local got=$?
    if [ "$got" = "$2" ] && grep -q "$3" "$T/log"; then echo "self-test: $1: status $got, as wanted"; else
      tail -n 14 "$T/log"; echo "::error::self-test: $1: status $got, want $2 with '$3'"; bad=1; fi
    git -C "$T/tree" reset -q --hard HEAD^1; }
  git clone -q --shared --no-hardlinks . "$T/tree" && git -C "$T/tree" checkout -q --detach "$(git rev-parse HEAD)" || exit 1
  NEW='pub fn arch_self_test_sign(a: i64) -> i64 {\n    if a < 0 { return 0 - 1; }\n    if a > 0 { return 1; }\n    return 0;\n}\n'
  printf "$NEW" > "$T/tree/std/arch_self_test.mind"; planted "a new file with no evidence call" 0 "OK: all"
  printf "$NEW" > "$T/tree/std/arch_self_test.mind"; sed -i '0,/\bevidence_[a-z_]*(/s/\bevidence_\([a-z_]*\)(/lost_\1(/' "$T/tree/std/os_evidence.mind"
  planted "a lost evidence call beside a new file" 1 "FAIL\] EVIDENCE_FLOOR"
  [ "$bad" = 0 ] && echo "asserted=2"; exit "$bad"
fi

AM="${ARCH_MIND:-}"
if [ -z "$AM" ]; then
  if command -v arch-mind >/dev/null 2>&1; then AM="$(command -v arch-mind)"
  elif [ -x "$HOME/arch-mind/bin/arch-mind" ]; then AM="$HOME/arch-mind/bin/arch-mind"
  elif [ -x "$ROOT/../arch-mind/bin/arch-mind" ]; then AM="$ROOT/../arch-mind/bin/arch-mind"
  fi
fi
if [ -z "$AM" ]; then
  echo "::error::arch-mind not found (set ARCH_MIND or put arch-mind on PATH)"
  exit 1
fi
AM_BIN="$(command -v "$AM" 2>/dev/null || printf '%s' "$AM")"
if [ ! -f "$AM_BIN" ] || [ ! -x "$AM_BIN" ]; then
  echo "::error::arch-mind binary is missing or not executable: $AM"
  exit 1
fi

AM_ROOT="$(cd "$(dirname "$AM_BIN")/.." 2>/dev/null && pwd)"
if [ ! -d "$AM_ROOT/tools" ]; then
  echo "::error::arch-mind tools directory missing under $AM_ROOT"
  exit 1
fi
if [ -e "$AM_ROOT/.git" ]; then
  am_head="$(git -C "$AM_ROOT" rev-parse HEAD 2>/dev/null || true)"
  if [ "$am_head" != "$ARCH_MIND_PIN" ]; then
    echo "::error::arch-mind HEAD is '$am_head', expected pinned '$ARCH_MIND_PIN'"
    exit 1
  fi
fi
printf '%s  %s\n%s  %s\n%s  %s\n' \
  "$CLI_SHA256" "$AM_ROOT/tools/arch_mind_cli.py" \
  "$REFLECT_SHA256" "$AM_ROOT/tools/mind_reflect.py" \
  "$ENGINE_SHA256" "$AM_ROOT/tools/rules_engine.py" | sha256sum -c - >/dev/null 2>&1 || {
  echo "::error::arch-mind tool sha256 mismatch against pinned commit ${ARCH_MIND_PIN:0:8}"
  exit 1
}

[ -s .arch-mind/rules.mind ] || { echo "::error::.arch-mind/rules.mind missing or empty"; exit 1; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/arch-gate.XXXXXX")" || exit 1
trap 'rm -rf "$WORK"' EXIT

FIX=.arch-mind/last_summary.json
rm -f "$FIX"
LOG="$WORK/head-scan.log"
"$AM_BIN" sidecar-scan --repo . --lang mind --out "$FIX" > "$LOG" 2>&1 || {
  tail -n 20 "$LOG"
  echo "::error::arch-mind sidecar-scan failed"
  exit 1
}
[ -s "$FIX" ] || { echo "::error::scan produced no fixture"; exit 1; }

out=$("$AM_BIN" check-rules --repo . --fixture "$FIX" --rules .arch-mind/rules.mind --mode enforce 2>&1)
rc=$?
echo "$out"
n=$(sed -n '/^rules: \([0-9][0-9]*\).*/{s//\1/p;q;}' <<<"$out")
[ -n "$n" ] && [ "$n" -ge 1 ] || {
  echo "::error::check-rules reported no rules; a pass would assert nothing"
  exit 1
}

BASE_REF="${ARCH_BASE_REF:-}"
if [ -z "$BASE_REF" ]; then
  # On a push to main the default base (origin/main) is HEAD: a pass would assert nothing.
  if [ -n "${GITHUB_ACTIONS:-}" ]; then
    echo "::error::ARCH_BASE_REF is not set in CI; the workflow must name the base"
    exit 1
  fi
  if git rev-parse --verify "origin/main^{commit}" >/dev/null 2>&1; then
    BASE_REF="origin/main"
  elif git rev-parse --verify "main^{commit}" >/dev/null 2>&1; then
    BASE_REF="main"
  else
    echo "::error::cannot resolve origin/main or main for baseline rule comparison"
    exit 1
  fi
else
  HEAD_SHA="$(git rev-parse --verify "HEAD^{commit}" 2>/dev/null)" || {
    echo "::error::HEAD does not resolve to a commit"
    exit 1
  }
  # A named base is the tree that HEAD landed on. A base equal to HEAD asserts
  # nothing. A base outside the history of HEAD (forced push) is another line.
  # A base that is no commit here (new branch: 40 zeros) gets the same refusal.
  BASE_SHA="$(git rev-parse --verify "${BASE_REF}^{commit}" 2>/dev/null)" || BASE_SHA="no such commit"
  if [ "$BASE_SHA" = "no such commit" ] || [ "$BASE_SHA" = "$HEAD_SHA" ] || ! git merge-base --is-ancestor "$BASE_SHA" "$HEAD_SHA"; then
    echo "::error::ARCH_BASE_REF '$BASE_REF' ($BASE_SHA) is not a proper ancestor of HEAD ($HEAD_SHA)"
    exit 1
  fi
  echo "arch-mind base: $BASE_REF = $BASE_SHA, a proper ancestor of HEAD $HEAD_SHA"
fi

BASE_DIR="$WORK/base"
mkdir -p "$BASE_DIR" || exit 1
git archive "$BASE_REF" | tar -x -C "$BASE_DIR" || {
  echo "::error::failed to archive baseline ref '$BASE_REF'"
  exit 1
}
[ -s "$BASE_DIR/.arch-mind/rules.mind" ] || {
  echo "::error::baseline '$BASE_REF' is missing .arch-mind/rules.mind"
  exit 1
}

BASE_FIX="$WORK/base_summary.json"
BASE_LOG="$WORK/base-scan.log"
"$AM_BIN" sidecar-scan --repo "$BASE_DIR" --lang mind --out "$BASE_FIX" > "$BASE_LOG" 2>&1 || {
  tail -n 20 "$BASE_LOG"
  echo "::error::baseline arch-mind sidecar-scan failed on '$BASE_REF'"
  exit 1
}
[ -s "$BASE_FIX" ] || { echo "::error::baseline scan produced no fixture"; exit 1; }

HEAD_SCAN="$WORK/head_scan.json"
BASE_SCAN="$WORK/base_scan.json"
"$AM_BIN" scan --fixture "$FIX" --out "$HEAD_SCAN" >/dev/null 2>&1 || {
  echo "::error::failed to compute Q16 metric snapshot for working tree"
  exit 1
}
"$AM_BIN" scan --fixture "$BASE_FIX" --out "$BASE_SCAN" >/dev/null 2>&1 || {
  echo "::error::failed to compute Q16 metric snapshot for baseline '$BASE_REF'"
  exit 1
}
[ -s "$HEAD_SCAN" ] && [ -s "$BASE_SCAN" ] || {
  echo "::error::metric snapshot is empty"
  exit 1
}

# The two density metrics divide evidence calls and protected symbols by all branches and symbols of the product, so a
# new file with no such duty lowers them though nothing is lost. For these two, "no worse than the base" is asked twice:
# the number of calls and of marks of the whole head is not below the base, and the share holds in the files that the
# base has as product. For that the head is scanned once more without its new product files: the .mind files that the
# change adds (a renamed file is not an added one), and the folders that leave the scope `tooling`. The floors of
# rules.mind hold for the whole head. A tree with uncommitted .mind files gets no such second look.
OLD_SCAN="$HEAD_SCAN"
if [ -z "$(git status --porcelain -- '*.mind' .arch-mind/rules.mind)" ]; then
  git diff -z --name-only --diff-filter=A -M -l0 "$BASE_REF" HEAD -- '*.mind' > "$WORK/new.list" || {
    echo "::error::the list of added files failed"; exit 1; }
  python3 - "$BASE_DIR/.arch-mind/rules.mind" .arch-mind/rules.mind "$BASE_DIR" >> "$WORK/new.list" <<'PY' || exit 1
import re
import sys
from pathlib import Path

SCOPE = re.compile(r'\[arch_scope\(tooling\)\]\s*const\s+\w+\s*:\s*str\s*=\s*"([^"]*)"')
base, head = ({f.strip().rstrip("/") for m in SCOPE.findall(Path(p).read_text(encoding="utf-8")) for f in m.split(",") if f.strip()}
              for p in sys.argv[1:3])
for f in sorted(head - base):
    if any((Path(sys.argv[3]) / f).rglob("*.mind")):
        print(f"::error::{f} is product in the base: it can not enter the scope tooling", file=sys.stderr)
        sys.exit(1)
sys.stdout.write("".join(f + "\0" for f in sorted(base - head)))
PY
  if [ -s "$WORK/new.list" ]; then
    OLD_DIR="$WORK/old"; OLD_SCAN="$WORK/old_scan.json"
    mkdir -p "$OLD_DIR" && git archive HEAD | tar -x -C "$OLD_DIR" || { echo "::error::failed to archive HEAD"; exit 1; }
    while IFS= read -r -d '' f; do rm -rf -- "${OLD_DIR:?}/${f:?}"; done < "$WORK/new.list"
    "$AM_BIN" sidecar-scan --repo "$OLD_DIR" --lang mind --out "$WORK/old_summary.json" >/dev/null 2>&1 \
      && "$AM_BIN" scan --fixture "$WORK/old_summary.json" --out "$OLD_SCAN" >/dev/null 2>&1 && [ -s "$OLD_SCAN" ] || {
      echo "::error::scan of the head without its new files failed"
      exit 1
    }
  fi
fi

python3 - "$AM_ROOT/tools" "$BASE_DIR/.arch-mind/rules.mind" ".arch-mind/rules.mind" "$BASE_SCAN" "$HEAD_SCAN" "$BASE_REF" "$OLD_SCAN" "$BASE_FIX" "$FIX" <<'PY'
import json
import sys
from pathlib import Path

tools_dir, base_rules_path, head_rules_path, base_scan_path, head_scan_path, base_ref, old_scan_path, base_fix, head_fix = sys.argv[1:]
sys.path.insert(0, tools_dir)
import rules_engine as eng  # noqa: E402

base_rules = eng.load_rules(Path(base_rules_path))
head_rules = eng.load_rules(Path(head_rules_path))
if not base_rules or not head_rules:
    print("::error::0 rules loaded from rules.mind", file=sys.stderr)
    sys.exit(1)

base_by_name = {r.name: r for r in base_rules}
head_by_name = {r.name: r for r in head_rules}
for name, br in base_by_name.items():
    if name not in head_by_name:
        print(f"::error::rule {name} from {base_ref} was deleted in working tree", file=sys.stderr)
        sys.exit(1)
    hr = head_by_name[name]
    if (hr.metric, hr.op) != (br.metric, br.op):
        print(
            f"::error::rule {name} changed metric/op from {(br.metric, br.op)} to {(hr.metric, hr.op)}",
            file=sys.stderr,
        )
        sys.exit(1)
    if br.op in ("ge", "gt") and hr.threshold_raw < br.threshold_raw:
        print(
            f"::error::rule {name} lowered floor from {br.threshold_raw} to {hr.threshold_raw}",
            file=sys.stderr,
        )
        sys.exit(1)
    if br.op in ("le", "lt") and hr.threshold_raw > br.threshold_raw:
        print(
            f"::error::rule {name} raised ceiling from {br.threshold_raw} to {hr.threshold_raw}",
            file=sys.stderr,
        )
        sys.exit(1)
    if br.op in ("eq", "ne") and hr.threshold_raw != br.threshold_raw:
        print(
            f"::error::rule {name} changed target from {br.threshold_raw} to {hr.threshold_raw}",
            file=sys.stderr,
        )
        sys.exit(1)

base_scan = json.loads(Path(base_scan_path).read_text(encoding="utf-8"))
head_scan = json.loads(Path(head_scan_path).read_text(encoding="utf-8"))
old_scan = json.loads(Path(old_scan_path).read_text(encoding="utf-8"))
base_sum, head_sum = (json.loads(Path(p).read_text(encoding="utf-8"))["_aggregated_for_phase_a"] for p in (base_fix, head_fix))
DENSITY = {"evidence_chain_density": "sum_evidence_calls", "governance_kernel_coverage": "sum_protected_decls"}

print(f"arch-mind baseline comparison against {base_ref} (pin={eng.__file__}):")
regressions = []
for rule in head_rules:
    if rule.metric not in base_scan or rule.metric not in head_scan:
        print(f"::error::metric {rule.metric!r} missing from scan output", file=sys.stderr)
        sys.exit(1)
    bq = int(base_scan[rule.metric])
    hq = int(head_scan[rule.metric])
    b_raw = bq // eng.Q16_ONE
    h_raw = hq // eng.Q16_ONE
    thresh_q16 = rule.threshold_raw * eng.Q16_ONE
    base_abs_ok = eng._compare(bq, rule.op, thresh_q16)
    head_abs_ok = eng._compare(hq, rule.op, thresh_q16)

    if rule.op in ("ge", "gt"):
        dir_ok = hq >= bq
    elif rule.op in ("le", "lt"):
        dir_ok = hq <= bq
    elif rule.op == "eq":
        if bq == thresh_q16:
            dir_ok = hq == thresh_q16
        else:
            dir_ok = abs(hq - thresh_q16) <= abs(bq - thresh_q16)
    elif rule.op == "ne":
        dir_ok = head_abs_ok if base_abs_ok else True
    else:
        dir_ok = False

    note = ""
    if rule.metric in DENSITY and rule.op == "ge":
        oq, bn, hn = int(old_scan[rule.metric]), int(base_sum[DENSITY[rule.metric]]), int(head_sum[DENSITY[rule.metric]])
        dir_ok = (dir_ok or (oq >= bq and head_abs_ok)) and hn >= bn
        note = f" count {bn} -> {hn}, files of the base alone q16={oq}"

    # Any rule that passed its absolute floor on base must still pass its
    # absolute floor on head AND not get worse than base. Rules whose absolute
    # floor main has not yet met must not get worse than base.
    rule_ok = dir_ok and (head_abs_ok or not base_abs_ok)
    verdict = "PASS" if rule_ok else "FAIL"
    print(
        f"  [{verdict}] {rule.name:<24} {rule.metric:<28} {rule.op} {rule.threshold_raw:>5} "
        f"base={b_raw:>5} (q16={bq}) -> head={h_raw:>5} (q16={hq}){note}"
    )
    if not rule_ok:
        regressions.append(rule.name)

if regressions:
    print(
        f"::error::arch-mind regression vs {base_ref} on {len(regressions)} rule(s): "
        + ", ".join(regressions),
        file=sys.stderr,
    )
    sys.exit(1)
print(f"OK: all {len(head_rules)} rules no worse than {base_ref}.")
PY
cmp_rc=$?
[ "$cmp_rc" -eq 0 ] || exit "$cmp_rc"
echo "asserted=$n"
