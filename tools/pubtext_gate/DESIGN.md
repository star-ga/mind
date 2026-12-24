# pubtext_gate: the public-text gate

Status: first slice. The tool, its data files, its fixtures and this design. No CI file
changes yet: they land after the 0.10.5 tag (main is docs-only until then).

## What it refuses

It reads the Markdown files under `docs/` and the root files `ROADMAP*.md` / `roadmap*.md`
(any case, `.md` any case) and refuses:

| Rule | Finding |
|------|---------|
| R1 | A URL (`http:`, `https:`, `ftp:`, `ftps:`, a bare `www.` word, a link target that starts with two slashes) whose host is not on `ALLOW_HOSTS.tsv`, also when an entity or a backslash escape spells a part of it |
| R2 | An arXiv id (`arxiv.org`, `arXiv:<id>`, `arXiv NNNN.NNNN`) or a DOI (`doi.org/`, `doi:10.`, bare `10.NNNN/x`) |
| R3 | An attribution form: `et al`; `Source:` followed by a term not on `ALLOW_TERMS.tsv`; `by <Name>` on a line that says paper or preprint |
| R4 | Agent-instruction text: the phrases of `RULE_PHRASES.tsv` |
| R5 | A private name (digest rows from `--private-terms`, plain names from `--leak-terms`; the committed `PRIVATE_TERMS.tsv` holds none) |

Allowed: `Based on recent research`, `Source: recent research`, problem names, the
integration targets of `ALLOW_TERMS.tsv` (for example KiCad). A rule 5 finding prints
`<redacted>` instead of the excerpt, and so does every other finding of that line, so a
CI log never shows the name. Control bytes of a file path print as spaces.

Output: one line per finding, `file:line:rule:excerpt`, in path order. Exit 0 clean, 1 on a
finding, 2 on a usage error (bad flag, unreadable or empty data file, no rule 5 name, no
Markdown file in scope, or a folder in scope that was not read: a gate that read nothing is
not a pass).

## Files

| File | Role |
|------|------|
| `main.mind` | entry, flags, exit code |
| `ptg_mem.mind`, `ptg_data.mind` | byte primitives, TSV rows |
| `ptg_url.mind`, `ptg_form.mind`, `ptg_auth.mind`, `ptg_dec.mind`, `ptg_ids.mind`, `ptg_attr.mind`, `ptg_phr.mind` | the rules |
| `ptg_walk.mind`, `ptg_scan.mind`, `ptg_rep.mind` | scope, scan, report and baseline |
| `ptg_self.mind` | the self-test |
| `ALLOW_HOSTS.tsv`, `ALLOW_TERMS.tsv`, `RULE_PHRASES.tsv`, `PRIVATE_TERMS.tsv` | data, one row per entry, each row with a reason or note |
| `fixtures/bad`, `fixtures/good`, `fixtures/deep`, `fixtures/EXPECT.tsv`, `fixtures/PRIVATE_TERMS.tsv` | planted controls |
| `fixtures/base`, `fixtures/BASELINE.tsv`, `fixtures/EXPECT_BASE.tsv` | baseline control of the self-test |

Every module is under 400 lines. The tool is pure MIND, built with the native back end of
the released `mindc`; no Python, shell or Rust file is part of it.

## Controls

`pubtext_gate --selftest --data tools/pubtext_gate` scans `fixtures/bad` and `fixtures/good`.
It passes only when the bad scan reports exactly the rows of `EXPECT.tsv` (none missing, none
extra), each of the eight rule ids has a row, a rule 5 line is redacted, and the good scan
reports nothing. The baseline arm scans `fixtures/base` with `fixtures/BASELINE.tsv`: the one listed line
must be known and silent, and an unlisted line, an edited line, a line listed under another rule and a
line listed under another file must still print. A baseline that admits too much, or too little, fails
the self-test. The good fixtures hold the allowed forms and the near misses of every rule
(`metal`, `et alia`, `resource:`, `in-source:`, `local client`, a version path that looks like
a DOI, a template URL, a made-up private name that differs by one letter). The fixtures use a
made-up private name. The guard arm requires status 2 for a folder below level 24 and for a
root that does not open, one output line for a path with a newline, no row in the committed
`PRIVATE_TERMS.tsv`, and a refusal of a malformed digest row.

## Baseline

mind main is clean in strict mode (0 findings) with `ALLOW_HOSTS.tsv`: the 8 specification and
standard addresses of older docs (x86-64 psABI, Intel manuals, glibc startup source, one quoted vendor
install command, one elided example address) have one allow-list row each with a reason; the arXiv ids,
the DOI and the `et al` form were removed from the older docs, so mind needs no baseline. The `--baseline` flag stays for repositories that carry old findings. A
baseline lists `file`, `rule`, `sha256 of the line`; a listed finding counts as known (summary line
`known=N`) and does not fail the run; a new line, an edited listed line or a line listed under
another file or rule fails. The rows carry no excerpt, so a baseline does not republish a citation.
Mint one with `pubtext_gate --root . --mint-baseline`. The self-test guards the baseline arm.
mind-spec main needs no baseline (0 findings).

## CI wiring plan (lands after the 0.10.5 tag)

The gate must run on docs-only pushes. `ci.yml` has `paths-ignore: ['**.md', 'docs/**']`, so
the gate cannot live there. `docs-claims.yml` is unfiltered, runs on push to main, on
pull requests and on dispatch, and its job `docs-claims` is already a required release gate
(`scripts/check_release_gating.py`, `.github/required-ci-jobs.tsv`).

### mind

1. Add a composite action `.github/actions/pubtext-gate/action.yml`, modelled on
   `.github/actions/seed-ledger`. Inputs: `baseline` (path, default empty), `leak-terms`
   (secret text, default empty).
2. The action fetches the released `mindc-linux-x64.tar.gz` and its `.sha256` from the GitHub
   release pinned in `tools/pubtext_gate/MINDC_PIN.tsv` (version and sha256, committed at
   landing time), checks the digest, and unpacks it into `$RUNNER_TEMP`. No cargo build, so the
   docs-only job stays at seconds.
3. It copies `tools/pubtext_gate/.` to a scratch directory outside the tree (the root
   `Mind.toml` must not govern the tool) and runs
   `mindc build --backend native --release --emit=binary --out=$RUNNER_TEMP/pubtext_gate`.
4. It runs `pubtext_gate --selftest --data <data dir>` first; a red self-test stops the job
   before the real scan.
5. It runs `pubtext_gate --root . --data <data dir>` (strict, no baseline) with
   `--private-terms <file>` (or `--leak-terms <file>`) written from the CI secret. A run
   with neither ends with status 2, so a job without the secret (a fork pull request) does
   not report a clean rule 5.
6. `docs-claims.yml` gets one step `uses: ./.github/actions/pubtext-gate`. The gate-wiring lint
   (`scripts/check_gate_wiring.py`) lists the step so a deleted step is a build error, and the
   `docs-claims` row of `required-ci-jobs.tsv` already covers the job.
7. A mutation proof step (like the other docs gates): run the tool on the bad fixtures and
   require exit 1 with the expected row count. The self-test already does this inside the tool.

### mind-spec

mind-spec has no compiler build and no cargo. It reuses the mind action:

    - uses: actions/checkout@<pinned sha>
    - uses: star-ga/mind/.github/actions/pubtext-gate@<commit sha of the landing>

The action reads its data files from its own checkout (`${{ github.action_path }}`; to be proven on the first landing run), so
mind-spec carries no copy of the lists and no compiler. The job goes into
`.github/workflows/spec-checks.yml` (pull requests and push to main) with `baseline` empty.
The reference is pinned to a commit sha, never to a branch. Other repos (mind-ray, mind-nerve)
use the same two lines with their own baseline file, which they mint once.

### Not wired in this slice

- No CI, workflow or required-job file is changed.
- nn_universe is a paper repository: its `docs/` holds 97 legitimate citations. It needs a
  narrower scope (roadmap file only, a `--only <prefix>` flag) or a baseline before it can use
  the action. Not in the first wiring.

## Limits

- R5 compares whole tokens (letters, digits, `-`, `_`). A longer token that merely contains the
  name (`<name>-tools`) is not found. Add its digest, or use `--leak-terms`.
- Text in code fences is scanned like prose. A URL in a command line needs an allowed host.
- A person name in a heading (a problem name) is not found: the gate cannot tell a problem name
  from an author. R3 covers `by <Name>` next to paper or preprint only.
- "local CLI" is refused in every form (row of `RULE_PHRASES.tsv`). The plain forms "local CLI use" and
  "local CLI tool" are listed as scope `phrase` rows of `ALLOW_TERMS.tsv`; add a row there for another
  plain form. Extend `RULE_PHRASES.tsv` for new agent-text forms; no code change is needed.
- A URL host is the text after the last `@` of the authority (`https://star.ga@evil.example/x` is judged
  as `evil.example`); a backslash ends the authority, as in a browser.
- The host is delimited as a browser delimits it: it ends at `/ \ ? # :`, at the byte that closes what
  opened the URL, or at a byte no host can hold. A host with any other byte that is not part of a name is
  a finding; only the listed sentence marks at its end are dropped. A comma-joined pair of addresses with
  no blank is therefore one address and a finding.
- Each line is judged as written and as a reader decodes it (character references, backslash escapes,
  tabs in a quoted attribute value). The named references are those that spell an ASCII mark; a host
  with any other name keeps its `&` and is a finding.
- A path with a `..` segment is admitted by a whole-host row only, never by a `host/path` row.
- Symbolic links are not followed. A file over 8 MiB is a usage error, never cut.
- A link target with no scheme is read as two slashes (`/` or `\`) at the start of a line or after
  `(`, a quote, `<`, `=`, `,`, `;` or `]:`, with any blanks between.
- An address split over two lines is found only when the first line holds the scheme and two slashes in
  a quoted value that the line does not close (a finding), or the second line starts with its two slashes.
- Rules 2 to 5 read the line as written, not decoded.
- The baseline matches the exact line bytes; a reflowed legacy line is a new finding.
