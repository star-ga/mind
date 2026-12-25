# Contributing to MIND

Thank you for your interest in contributing to MIND! This document provides guidelines and information for contributors.

## Code of Conduct

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

## Getting Started

### Prerequisites

- **Rust**: stable toolchain (1.85+), nightly for some optional features
- **Tools**: `cargo`, `rustfmt`, `clippy`
- **Optional**: LLVM/MLIR for backend features

### System Requirements

| Platform | Status | Notes |
|----------|--------|-------|
| Linux (x86_64) | Fully supported | Primary development platform |
| macOS (x86_64/ARM64) | Fully supported | CI tested |
| Windows (x86_64) | Fully supported | CI tested |

### Setup

```bash
git clone https://github.com/star-ga/mind.git
cd mind
cargo build --no-default-features
cargo test --no-default-features

# Enable the repo's tracked hooks (opt-in: git never installs hooks from a
# clone automatically). ONE command, ONE directory — `.githooks/` holds every
# hook, and each runs the same script CI runs:
#
#   pre-commit   identity guard, `cargo fmt --check` when Rust is staged, the
#                ANATOMY.md refresh (on main only, or with MIND_ANATOMY_REFRESH=1;
#                a PR branch never touches ANATOMY.md), the capability-manifest
#                claims gate, and the two whole-tree hygiene gates (no
#                model/tool credit in a file; JSON is never an evidence-hash
#                preimage), and the source-only gate.
#   commit-msg   the same attribution rules over the MESSAGE you just wrote —
#                a co-authorship trailer, a "Generated with" footer, or a
#                model/tool credited with the work. A file can be corrected by
#                the next commit; a message cannot be corrected without
#                rewriting every descendant.
#   post-commit  } dispatchers for machine-local hooks (see below). Nothing
#   post-merge   } machine-specific belongs in a tracked file of a public repo.
git config core.hooksPath .githooks
```

`core.hooksPath` selects **exactly one** directory, and git says nothing when a
hook is merely absent — so pointing it at `.githooks` used to drop whatever you
had installed under `.git/hooks`, silently. Keep machine-specific hooks (index
refreshers, local tooling, absolute paths) as executables in `.git/hooks.local/`
and the tracked `post-commit` / `post-merge` will chain them:

```bash
mkdir -p .git/hooks.local
# example: move an existing local hook across, then make it executable
mv .git/hooks/post-commit .git/hooks.local/post-commit 2>/dev/null || true
chmod +x .git/hooks.local/* 2>/dev/null || true
# a different directory, if you prefer:
# git config mind.localHooksPath /path/to/dir
```

`python3 scripts/check_gate_wiring.py` fails if a hook goes missing from
`.githooks`, if a gate step disappears from `.github/workflows/docs-claims.yml`,
or if that workflow loses its row in `.github/required-ci-jobs.tsv` — the row
that makes these gates part of what a release is verified against rather than
advisory. `python3 scripts/test_gate_wiring.py` proves that lint goes red for
each of those mutations.

A commit message is the one artifact a later commit cannot correct: on a public
repo it can only be changed by rewriting every descendant commit. Install the
hook.

## Development Workflow

### Toolchain Requirements

- No default features must compile: `cargo check --no-default-features`
- Format with rustfmt: `cargo fmt --all`
- Lint with clippy: `cargo clippy --no-default-features -- -D warnings`

### CI Gates

All PRs must pass these checks:

| Check | Command |
|-------|---------|
| Format | `cargo fmt --all -- --check` |
| Build | `cargo build --no-default-features` |
| Test | `cargo test --no-default-features` |
| Clippy | `cargo clippy --no-default-features -- -D warnings` |
| License | `cargo deny check` |
| Docs | `cargo doc --no-default-features --document-private-items` |
| Claims | `python3 scripts/check_claims.py` |
| No AI-attribution | `bash scripts/check_no_ai_attribution.sh` |
| JSON-not-evidence | `bash scripts/check_json_not_evidence.sh` |
| Gate wiring | `python3 scripts/check_gate_wiring.py` |
| Gate wiring fails closed | `python3 scripts/test_gate_wiring.py` |
| No credit in commit messages | `bash scripts/check_commit_messages.sh origin/main..HEAD` |

The last six run in the `Docs Claims` workflow on every pull request and on every push to `main`. The
first four of those inspect the whole tracked tree, not just your diff, so they
are deliberately unfiltered — see the header comment in `.github/workflows/docs-claims.yml`.
That workflow has a row in `.github/required-ci-jobs.tsv`, so a release is
verified against it having actually run green, not merely against it not being
red. `git config core.hooksPath .githooks` (see Setup) runs them locally at commit
time so a violation never reaches the public repo. The commit-message check runs
over the pushed range instead (it reads `git log`, not the tree) and is mirrored
locally by the `commit-msg` hook and by `scripts/preflight.sh`, which checks
`main..HEAD` before you push. All three read one pattern definition,
`scripts/ai_attribution_patterns.sh`, so the file gate and the message gate
cannot drift apart.

### Source only: compiled files and archives

The tree holds source. `scripts/check_no_binaries.py` refuses a compiled file or
an archive, judged by name and by first bytes, unless
`scripts/native_allowed.tsv` names it. To add a needed image, add one row in the
same change: the exact path, the SHA-256 of the whole file (`sha256sum <file>`)
and a reason in ASCII words that a reader understands, separated by tabs. A
changed image needs its new hash and a removed one loses its row. The row is
part of the review.

### Running Tests

```bash
# All tests (no features)
cargo test --no-default-features

# With specific features
cargo test --features autodiff
cargo test --features cpu-exec

# Single test
cargo test test_name
```

## Making Contributions

We take **problems and specifications, not code**. The maintainers write every
fix and feature themselves, test first, under the repository's own gates and
commit identity. Outside pull requests are closed with a pointer to the issue
forms, unless a maintainer has invited one on a specific issue.

There are no paid bounties (see [bounties.md](bounties.md)).

### Report a problem

Use the **Problem report** form. It asks for:

1. The version or exact commit you tested.
2. What is wrong: what you observed and what you expected.
3. A minimal reproducer: a `.mind` file and the exact command, as short as
   possible.
4. Why it matters: who or what it affects, and how badly.
5. How we would know it is fixed: checks a test could encode, including what
   must not change.

### Propose a change

Use the **Change proposal** form. Write a specification, not a patch, and
answer three questions in your own words:

1. Why is this change necessary?
2. Why this behavior and not another?
3. What else could it change or break?

Add acceptance checks: how we would know the change is done and correct.

### Code assistants

You may use a code assistant to investigate a problem or to draft a report.
The form asks you to say how one helped. That is not a reason to decline a
report; it helps us read it. You must be able to answer the three questions
yourself.

### What happens next, and how we thank you

Each accepted report becomes a tracked item and a test-first fix. There is no
payment. We thank reporters in three ways:

1. **Named credit.** The release notes and the CHANGELOG entry of the release
   that fixes your report name you, for example "Found by @handle (#419)".
2. **Acknowledgments.** [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) lists each
   reporter with what they found and the change that fixed it.
3. **Early access.** Reporters with repeated, high-quality finds get early
   access to release candidates and tool previews, and a direct line to the
   maintainers. For sustained, serious findings, STARGA writes a personal
   recommendation on request.

### Invited pull requests

When a maintainer invites a pull request on a specific issue:

1. **Fork and branch**: Create a feature branch from `main`
2. **Make changes**: Keep commits small and focused
3. **Test locally**: Ensure all CI checks pass
4. **Update docs**: Document user-visible changes
5. **Submit PR**: Use the PR template

### PR Guidelines

- **Small, focused commits**: One logical change per commit
- **Tests required**: Add tests for new behavior (prefer `tests/` integration tests)
- **Documentation**: Update README/docs for user-visible changes
- **No breaking changes**: Without prior discussion

### Commit Style

We use conventional commit format:

```
type: short description

Longer explanation if needed.

Fixes #123
```

Types:

| Type | Description |
|------|-------------|
| `feat` | New feature |
| `fix` | Bug fix |
| `docs` | Documentation only |
| `refactor` | Code refactoring |
| `test` | Adding/updating tests |
| `ci` | CI/CD changes |
| `chore` | Maintenance tasks |
| `perf` | Performance improvements |

Examples:

```
feat: add symbolic shape unification
fix: handle edge case in broadcast inference
docs: update autodiff examples
refactor: simplify IR canonicalization pass
```

## Developer Certificate of Origin (DCO)

By contributing, you certify that:

1. The contribution was created by you, or
2. You have the right to submit it under the project license, or
3. It was provided to you by someone with rights to submit

You can sign off commits with:

```bash
git commit -s -m "feat: your feature"
```

This adds a `Signed-off-by` line to your commit message.

## Code Review

### What We Look For

- Correctness and test coverage
- Code clarity and maintainability
- Documentation quality
- Performance considerations
- Security implications

### Review Timeline

- Initial review: within 3 business days
- Follow-up reviews: within 2 business days
- Merge after approval from at least one maintainer

### Responding to Feedback

- Address all comments before requesting re-review
- Use "Resolve conversation" when addressed
- Ask for clarification if feedback is unclear

## Architecture Guidelines

### Project Structure

```
src/
├── ast/          # Abstract syntax tree
├── lexer/        # Tokenization
├── parser/       # Parsing
├── types/        # Type system
├── shapes/       # Shape inference
├── ir/           # Intermediate representation
├── opt/          # Optimizations
├── autodiff/     # Automatic differentiation
├── mlir/         # MLIR lowering
├── eval/         # Evaluation/runtime
├── exec/         # Execution backends
└── ffi/          # Foreign function interface
```

### Code Style

- Follow existing patterns in the codebase
- Use descriptive names for functions and variables
- Add doc comments for public APIs
- Keep functions focused and small
- Avoid unnecessary complexity

## Getting Help

- **Questions**: Open a GitHub Discussion
- **Bugs**: File an issue with reproduction steps
- **Security**: See [SECURITY.md](SECURITY.md)
- **Chat**: Join discussions in issues/PRs

## Recognition

Contributors are recognized in:

- Release notes
- GitHub contributor graphs

Thank you for contributing to MIND!
