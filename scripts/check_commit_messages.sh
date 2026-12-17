#!/usr/bin/env bash
# check_commit_messages.sh <rev-range> — no model or tool credit in commit
# HISTORY. Companion to scripts/check_no_ai_attribution.sh (which scans tracked
# FILE contents) and to scripts/commit-msg-hook.sh (which checks the message
# being written locally). All three source ONE definition,
# scripts/ai_attribution_patterns.sh, so the file gate and the message gate can
# never disagree about what a credit is.
#
# Why this exists: nothing checked commit messages at all. There was no
# commit-msg hook, and no CI step read `git log` — so the very same credit the
# file gate rejects inside a comment could ride into a PUBLIC repo's permanent
# history in the message beside it, where (unlike a file) it cannot be edited
# out without rewriting every descendant commit.
#
# Three rules, applied to the FULL message (%B, i.e. subject + body + trailers)
# and to the author/committer identities:
#   1. the shared attribution patterns (bare codename, vendor-next-to-verb,
#      vendor-next-to-provenance-noun in either order);
#   2. ANY co-authorship trailer, whatever name follows it — this project is
#      single-author by policy, so the trailer is forbidden by shape, not by who
#      it credits (that also makes the rule un-evadable by renaming);
#   3. a "Generated with/by <tool>" footer line.
#
# GATE-EVIDENCE RULE (Constitution XII.2): exit 0 answers "did anything that ran
# fail", never "did the gate run anything". A rev-range that resolves to nothing
# — a wrong base ref, a force-pushed before-sha, a shallow clone — would
# otherwise print nothing and exit 0 while asserting nothing at all. So the
# commit COUNT is derived first and printed always, an empty range is reported as
# empty rather than as a pass, and any git failure fails CLOSED.
set -uo pipefail

FORCE_IDENTITY=0
if [ "${1:-}" = "--identity" ]; then
  FORCE_IDENTITY=1
  shift
fi

RANGE="${1:-}"
if [ -z "$RANGE" ]; then
  echo "usage: $0 [--identity] <rev-range>   e.g. $0 origin/main..HEAD" >&2
  echo "       (a range, not a single rev: a lone sha scans the whole ancestry)" >&2
  exit 2
fi

cd "$(git rev-parse --show-toplevel)" || exit 1

PATTERNS_FILE="scripts/ai_attribution_patterns.sh"
if [ ! -f "$PATTERNS_FILE" ]; then
  echo "::error::missing $PATTERNS_FILE - the gate has no patterns to apply and"
  echo "         cannot pass. Restore it; do not inline a second copy."
  exit 1
fi
# shellcheck source=scripts/ai_attribution_patterns.sh
. "$PATTERNS_FILE"
if [ -z "${PATTERN:-}" ] || [ -z "${PATTERN_CREDIT:-}" ] ||
   [ -z "${PATTERN_COAUTHOR:-}" ] || [ -z "${PATTERN_GENERATED:-}" ] ||
   [ -z "${EXPECTED_AUTHOR_IDENTITY_REGEX:-}" ] ||
   [ -z "${OWNER_IDENTITY_PAIR_REGEX:-}" ]; then
  echo "::error::$PATTERNS_FILE defined no usable pattern set - refusing to pass"
  echo "         on an empty pattern (that would scan every commit for nothing)."
  exit 1
fi

# Count FIRST, and read git's own exit status: `git rev-list` prints nothing both
# for a legitimately empty range and for a range it could not resolve.
errfile=$(mktemp "${TMPDIR:-/tmp}/ccm-revlist.XXXXXX")
trap 'rm -f "$errfile"' EXIT
count=$(git rev-list --count "$RANGE" 2>"$errfile")
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "::error::commit-message gate could not resolve the range '$RANGE'"
  echo "         (git rev-list exited $rc) - failing closed rather than reporting"
  echo "         a pass over commits it never read:"
  sed 's/^/         /' "$errfile" >&2
  exit 1
fi
if [ "$count" = 0 ]; then
  echo "commit-message gate: scanned 0 commits (empty range) - range '$RANGE'"
  echo "resolved to no commits, so this gate asserted nothing. That is a correct"
  echo "PASS only because there was provably nothing to check."
  exit 0
fi

shas=$(git rev-list "$RANGE" 2>/dev/null)
rc=$?
if [ "$rc" -ne 0 ] || [ -z "$shas" ]; then
  echo "::error::rev-list --count said $count commits but the enumeration"
  echo "         returned $( [ -z "$shas" ] && echo none || echo 'an error' ) (rc=$rc) - failing closed."
  exit 1
fi

offenders=0
scanned=0
# Historical cutoffs before exact author identity enforcement (the rule landed
# 2026-10-31). An ancestor of an anchor predates the rule and is exempt from the
# identity check only; the message rules above still apply to it.
# Main's line, 2026-10-28:
IDENTITY_ANCHOR="2d6e74f852f396ad9326a088a8d0af5ac1cf4e74"
# The compiler-delivery line's last pre-rule merge, 2026-10-28: it carries 58
# commits authored 2026-10-15..22 as "STARGA Inc." that cannot be re-authored
# without rewriting published history.
IDENTITY_ANCHOR_DELIVERY="18125e0d29231f56132f750dad4cef13c508d7d4"
anchors=""
for a in "$IDENTITY_ANCHOR" "$IDENTITY_ANCHOR_DELIVERY"; do
  git cat-file -e "${a}^{commit}" 2>/dev/null && anchors="$anchors $a"
done
# Exact-SHA identity exemptions: ONE commit each, never its ancestors. A row is
# "<40-hex sha>|<reason>". It lifts the AUTHOR identity check of that one commit
# and drops exactly ONE message line, byte-equal to HOUSE_TRAILER_LINE, the trailer
# that names the house identity itself (a squash merge adds it). The committer check, the attribution patterns, every
# other co-author trailer and the "Generated with" rule all still apply to it.
# A row is a public-history fact, not a standing permission: under --identity (the
# whole-window audit) a row whose commit is not in the range fails the gate, so
# a row cannot outlive the commit it excuses (a history rewrite removes it).
IDENTITY_EXACT=(
  "6192fa31edf478d0b14f6135db9df00f1a4ada25|squash merge of 2026-11-23, public"
)
HOUSE_TRAILER_LINE="Co-authored-by: STARGA Inc <noreply@star.ga>"
exact_seen=""
COMMITTER_REGEX="${EXPECTED_COMMITTER_IDENTITY_REGEX:-$EXPECTED_AUTHOR_IDENTITY_REGEX}"

while read -r sha; do
  [ -z "$sha" ] && continue
  scanned=$((scanned + 1))
  subject=$(git log -1 --format=%s "$sha")
  # %B is the raw message: subject, body and every trailer. The author and
  # committer identities are appended as synthetic lines so a credit hidden in a
  # NAME rather than in the message text is caught by the same rules.
  text=$(git log -1 --format='%B%nAuthor: %an <%ae>%nCommitter: %cn <%ce>' "$sha")
  exact_reason=""
  for row in "${IDENTITY_EXACT[@]}"; do
    if [ "${row%%|*}" = "$sha" ]; then
      exact_reason="${row#*|}"
      exact_seen="$exact_seen $sha"
      # ONE line, the first byte-equal match: a second copy still hits rule 2.
      text=$(printf '%s\n' "$text" |
             HL="$HOUSE_TRAILER_LINE" awk '$0 == ENVIRON["HL"] && !d { d = 1; next } { print }') || {
        echo "::error::could not filter the message of $sha - failing closed."
        exit 1
      }
      echo "identity exemption (exact sha; author check and the one house co-author line): $sha - $exact_reason"
    fi
  done
  hits=$(printf '%s\n' "$text" |
         grep -inE -e "$PATTERN" -e "$PATTERN_CREDIT" \
                   -e "$PATTERN_COAUTHOR" -e "$PATTERN_GENERATED")
  grc=$?
  if [ "$grc" -gt 1 ]; then
    echo "::error::grep failed (rc=$grc) on $sha - the gate did not run; refusing to pass."
    exit 1
  fi
  id_err=""
  check_id=1
  if [ "$FORCE_IDENTITY" -eq 0 ]; then
    for a in $anchors; do
      git merge-base --is-ancestor "$sha" "$a" 2>/dev/null && { check_id=0; break; }
    done
  fi
  if [ "$check_id" -eq 1 ]; then
    author_ident=$(git log -1 --format='%an <%ae>' "$sha")
    committer_ident=$(git log -1 --format='%cn <%ce>' "$sha")
    # The owner pair passes whole or not at all: author AND committer both match
    # it. Any other form falls through to the house checks below and stays red.
    if grep -qE "$OWNER_IDENTITY_PAIR_REGEX" <<<"$author_ident" &&
       grep -qE "$OWNER_IDENTITY_PAIR_REGEX" <<<"$committer_ident"; then
      :
    elif [ -z "$exact_reason" ] && ! grep -qE "$EXPECTED_AUTHOR_IDENTITY_REGEX" <<<"$author_ident"; then
      id_err="author '${author_ident}' does not match ${EXPECTED_AUTHOR_IDENTITY_REGEX}"
    elif ! grep -qE "$COMMITTER_REGEX" <<<"$committer_ident"; then
      id_err="committer '${committer_ident}' does not match ${COMMITTER_REGEX}"
    fi
  fi
  if [ -n "$hits" ] || [ -n "$id_err" ]; then
    offenders=$((offenders + 1))
    echo "::error::${sha} ${subject}"
    if [ -n "$hits" ]; then
      printf '%s\n' "$hits" | sed 's/^/    msg:/'
    fi
    if [ -n "$id_err" ]; then
      printf '    identity: %s\n' "$id_err"
    fi
  fi
done <<< "$shas"

if [ "$scanned" != "$count" ]; then
  echo "::error::enumerated $scanned commits but the range holds $count - the gate"
  echo "         did not see the whole range; failing closed."
  exit 1
fi

if [ "$FORCE_IDENTITY" -eq 1 ]; then
  for row in "${IDENTITY_EXACT[@]}"; do
    case " $exact_seen " in
      *" ${row%%|*} "*) ;;
      *)
        offenders=$((offenders + 1))
        echo "::error::stale identity row ${row%%|*} (${row#*|}) is not in '$RANGE';"
        echo "         remove it from IDENTITY_EXACT (the commit is gone or the range is wrong)."
        ;;
    esac
  done
fi

echo "commit-message gate: scanned $count commits in '$RANGE', $offenders offending"
if [ "$offenders" -gt 0 ]; then
  echo ""
  echo "A commit message may not credit a model or a tool with authoring or"
  echo "reviewing this work, and may not carry a co-authorship trailer (this"
  echo "project is single-author by policy) or a 'Generated with' footer."
  echo "Describe the CHANGE, not what produced it: 'external correctness review"
  echo "finding 2' rather than a tool name beside a PR/finding number."
  echo ""
  echo "Unpushed commits: rewrite the messages (git rebase -i / git commit"
  echo "--amend) BEFORE pushing - history on a public repo cannot be edited"
  echo "afterwards without rewriting every descendant commit."
  exit 1
fi
exit 0
