# Release checklist (as of v0.2.1)
- [x] CI green on all repos
- [x] Tags pushed for mind, mind-runtime, mind-spec
- [x] Docs published via GitHub Pages
- [x] License and advisory checks clean
- [x] Main branches protected and signed

# Releasing

1. Ensure `main` is green on CI. When the run on `main` skipped the long jobs, start one full run by hand (`gh workflow run ci.yml --ref main`) and wait for green: a tag needs it.
2. Update `README.md` examples if needed.
3. Set the pins in `config/version_alignment.toml` to the commits of the other repositories that this release
   goes with, and run `python3 scripts/run_gate.py scripts/check_version_alignment.py` (with `--mirrors <folder>`
   for local bare mirrors). It must end green: `NOT_RUN` is not a pass. The tag workflow runs it again.
4. Push the release tag for the CI-green commit: `git tag -a vX.Y.Z <commit> && git push origin vX.Y.Z`
5. Draft GitHub release (Release Drafter will prefill if configured).
6. Note feature compatibility with `mind-runtime` in the release notes.
7. For every published native ELF, run the evidence anchor step and its tamper test in
   [`docs/release-evidence-anchor.md`](docs/release-evidence-anchor.md).
