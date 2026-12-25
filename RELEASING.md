# Release checklist (as of v0.2.1)
- [x] CI green on all repos
- [x] Tags pushed for mind, the commercial MIND runtime, mind-spec
- [x] Docs published via GitHub Pages
- [x] License and advisory checks clean
- [x] Main branches protected and signed

# Releasing

1. Set each `pin` in `config/version_alignment.toml` to the commit of the other repository that this release goes
   with, and set each empty `url`, `path` and `regex`. Run `python3 scripts/run_gate.py scripts/check_version_alignment.py`.
   It must end green: `NOT_RUN` is not a pass. The tag workflow runs the same command: it reads each repository by
   its `url`, without credentials. A run with `--mirrors <folder>` (local bare mirrors) does not check a `url`.
2. Update `README.md` examples if needed.
3. Commit these changes and ensure `main` is green on CI for that commit. When the run on `main` skipped the long jobs, start one full run by hand (`gh workflow run ci.yml --ref main`) and wait for green: a tag needs it.
4. Push the release tag for the CI-green commit: `git tag -a vX.Y.Z <commit> && git push origin vX.Y.Z`
5. Draft GitHub release (Release Drafter will prefill if configured).
6. Note in the release notes which runtime features the release works with.
7. For every published native ELF, run the evidence anchor step and its tamper test in
   [`docs/release-evidence-anchor.md`](docs/release-evidence-anchor.md).
