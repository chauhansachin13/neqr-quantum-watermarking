# Contributing Guide

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Verification Checklist (Before Opening a PR)

Run all SDLC quality gates locally:

```bash
ruff check qwm tests scripts
ruff check --select S qwm
pytest --cov=qwm --cov-fail-under=85 -q
python -m pip wheel . --no-deps -w /tmp/qwm-dist
QUICK=1 OFFLINE=1 bash scripts/reproduce_all.sh
```

A change to `qwm/web/`, `site/` or anything the app's main path imports also needs the live demo to pass:

```bash
python scripts/build_site.py _site
npm install --no-save pyodide@0.28.3      # the version named in _site/build.json
node scripts/browser_check.mjs _site --train
python -m http.server 8792 --directory _site   # then open http://127.0.0.1:8792/
```

## Conventions

- Target Python `>=3.10` (tested on `3.10`, `3.12`, and `3.13`).
- Keep changes backward-compatible across `v1` base paper circuits, `v2` Lean/keyed recovery, and `v3` Shallow CLA / NEQR superposition / OPAP / `descriptors_v2`.
- Add unit tests under [tests/](tests/) and update [CHANGELOG.md](CHANGELOG.md) for user-facing changes.
- Protecting and checking a photo must keep working with numpy and OpenCV alone (`tests/test_browser.py` blocks the other libraries). Import Qiskit, scikit-learn, scipy, scikit-image, matplotlib and pandas inside the functions that need them, not at the top of a module that the app's main path loads.
- A release is a tag: bump `qwm/version.py` and `pyproject.toml`, add the section to the changelog, then `git tag vX.Y.Z && git push --tags`; [release.yml](.github/workflows/release.yml) builds and publishes it.
