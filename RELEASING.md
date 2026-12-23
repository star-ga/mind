# Release checklist (as of v0.2.1)
- [x] CI green on all repos
- [x] Tags pushed for mind, mind-runtime, mind-spec
- [x] Docs published via GitHub Pages
- [x] License and advisory checks clean
- [x] Main branches protected and signed

# Releasing

1. Ensure `main` is green on CI. When the run on `main` skipped the long jobs, start one full run by hand (`gh workflow run ci.yml --ref main`) and wait for green: a tag needs it.
2. Update `README.md` examples if needed.
3. Push the release tag for the CI-green commit: `git tag -a vX.Y.Z <commit> && git push origin vX.Y.Z`
4. Draft GitHub release (Release Drafter will prefill if configured).
5. Note feature compatibility with `mind-runtime` in the release notes.
6. For every published native ELF, run the evidence anchor step and its tamper test in
   [`docs/release-evidence-anchor.md`](docs/release-evidence-anchor.md).
