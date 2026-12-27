# Software Development Lifecycle (SDLC) Documentation

This document records how `neqr-quantum-watermarking` (`qwm`) implements every phase of the software development lifecycle.

## 1. Planning & Requirements Traceability

| ID | Requirement | Implementation Modules | Verification Tests |
| :--- | :--- | :--- | :--- |
| `FR-1` | Paper NEQR `v1` reversible logic (`RPA`, `RPS`, `D4`, `QE`) & unitary inverse `Eqs. 12-16` | [`qwm/gates/`](../qwm/gates/), [`qwm/circuits/`](../qwm/circuits/) | `tests/test_gates.py`, `tests/test_circuits.py`, `tests/test_neqr.py` |
| `FR-2` | Classical vectorized reference (`paper`, `lsb`, `opap`) + BER / NC / PSNR / SSIM metrics | [`qwm/watermark/`](../qwm/watermark/), [`qwm/metrics/`](../qwm/metrics/) | `tests/test_watermark.py`, `tests/test_metrics_attacks.py` |
| `FR-3` | Keyed blind authentication & self-recovery (`keyed`, `keyed-opt`, `recovery`, `recovery-dual`, RGB support) | [`qwm/secure/`](../qwm/secure/) | `tests/test_v2_studies.py`, `tests/test_enhancements_v3.py` |
| `FR-4` | Lean Cuccaro (`v2`) & Shallow Brent-Kung CLA (`v3`) circuits + NISQ T1/T2 thermal study | [`qwm/circuits/lean.py`](../qwm/circuits/lean.py), [`qwm/circuits/shallow.py`](../qwm/circuits/shallow.py), [`qwm/nisq.py`](../qwm/nisq.py) | `tests/test_lean_circuits.py`, `tests/test_shallow_circuits.py`, `tests/test_enhancements_v3.py` |
| `FR-5` | Coherent NEQR superposition PPB & Grover tamper search | [`qwm/circuits/superposition.py`](../qwm/circuits/superposition.py) | `tests/test_superposition.py` |
| `FR-6` | Forensic attack classifier (`137-d` & `162-d` descriptors) + calibrated open-set rejection | [`qwm/classifier/`](../qwm/classifier/) | `tests/test_classifier_resources.py`, `tests/test_v2_studies.py` |
| `FR-6b` | Cover-conditioned open-set detection: `232-d` descriptors, an explicit background class, and five folds of disjoint fit / calibrate / test cover groups | [`qwm/classifier/conditioned.py`](../qwm/classifier/conditioned.py), [`openset.py`](../qwm/classifier/openset.py), [`surrogates.py`](../qwm/classifier/surrogates.py), [`openset_eval.py`](../qwm/classifier/openset_eval.py) | `tests/test_openset.py` |
| `FR-7` | Simple CLI (`qwm run`, `qwm ui`), Paper Tables API (`/api/paper`), and the PhotoShield web app (protect, edit, check, repair; `/api/check`) | [`qwm/cli.py`](../qwm/cli.py), [`qwm/web/`](../qwm/web/) | `tests/test_cli.py`, `tests/test_web.py`, `tests/test_enhancements_v3.py` |
| `NFR-1` | Offline reproducibility & paper consistency verification (Table 9, PSNR bounds, Table 11/21) | [`qwm/paper_checks.py`](../qwm/paper_checks.py), [`qwm/resources.py`](../qwm/resources.py), [`scripts/reproduce_all.sh`](../scripts/reproduce_all.sh) | `tests/test_v2_studies.py` |
| `NFR-2` | Input validation, path traversal guard, bounded session LRU cache, health probe | [`qwm/web/server.py`](../qwm/web/server.py) | `tests/test_web.py` |

## 2. System & Architecture Design

```mermaid
flowchart LR
  User["User (CLI / Browser / Docker)"] --> CLI["qwm CLI (qwm/cli.py)"]
  User --> WebUI["PhotoShield Web App (qwm/web/static)"]
  WebUI -->|"JSON over HTTP"| API["ThreadingHTTPServer (qwm/web/server.py)"]
  WebUI -->|"live demo: same calls, no server"| Bridge["Pyodide bridge (site/worker.js, qwm/web/browser.py)"]
  Bridge --> API
  CLI --> Core["Watermark & Keyed/Recovery Core (qwm/watermark, qwm/secure)"]
  API --> Core
  CLI --> Circuits["NEQR Circuits: v1 / Lean v2 / Shallow v3 / Superposition (qwm/circuits, qwm/gates)"]
  API --> Circuits
  Circuits --> Sim["Qiskit Statevector / Aer / Thermal NISQ (qwm/simulation.py, qwm/nisq.py)"]
  CLI --> AI["Random Forest & OOD Detector (qwm/classifier)"]
  API --> AI
  CLI --> Paper["Resources & Consistency Checks (qwm/resources.py, qwm/paper_checks.py)"]
  API --> Paper
```

### API Surface ([`qwm/web/server.py`](../qwm/web/server.py))
- `GET /api/health` — liveness/readiness JSON (`status`, `version`, `uptime_s`, `active_sessions`, `classifier_ready`).
- `GET /api/meta`, `GET /api/resources`, `GET /api/paper` — datasets, circuit budgets, Table 9/11/21 summaries.
- `POST /api/embed`, `/api/attack`, `/api/verify`, `/api/classify`, `/api/block`, `/api/nisq_block` — bounded to `12 MiB` JSON objects and `40` LRU sessions.
- Every call goes through `handle_api(app, method, path, body)`. The HTTP handler calls it, and so does the server-free bridge of the live demo ([`qwm/web/browser.py`](../qwm/web/browser.py)), which runs the package in the browser with Pyodide. A library that is missing there is answered with `501` (research tools need Qiskit) or `503` (the AI part is still loading).

## 3. Implementation & Build Packaging

- Packaged via [`pyproject.toml`](../pyproject.toml) (`setuptools.build_meta`), exposing the `qwm` console script and bundling `qwm/web/static/*`.
- Single version source synced across [`qwm/version.py`](../qwm/version.py), [`pyproject.toml`](../pyproject.toml), and [`CHANGELOG.md`](../CHANGELOG.md).

## 4. Testing & Quality Assurance Strategy

- **Lint & Security**: `ruff check qwm tests scripts` + `ruff check --select S qwm` (Bandit security subset).
- **One command for everything CI checks**: [`scripts/check.sh`](../scripts/check.sh) runs the same commands in the same order as the `tests` job, except that the wheel check skips, with a message, where `setuptools` is absent (CI always runs it). The security lint (`ruff check --select S qwm`) is a *separate* command from the ordinary lint and runs before the tests, so running only the first one locally can leave a commit that fails every job on every platform without executing a single test.
- **Reported numbers match the results files**: `python scripts/check_reported_numbers.py` builds 38 quoted strings out of `results/classifier/openset/` and `results/classifier/benchmark/` and asserts each appears in README, CHANGELOG, `docs/IMPROVEMENTS.md` or `qwm/assistant.py`, plus 12 structural claims (fold counts, sign counts, which fold inverts the cover-disjoint comparison, which families clear zero on every cover) and 3 disclosures. Table rows are built whole, label and metrics together, so a metric cannot migrate between arms unnoticed; every structural claim is checked on both sides, that the data says it and that the document still does, with each pin carrying the claim's own direction so a sentence cannot be inverted around it; spreads are read from the command's own output rather than recomputed, after an earlier version recomputed them at `ddof=0` while every published `±` is `ddof=1`; and rounding goes through `Decimal` half-away-from-zero, because `:.2f` renders a stored `0.595` as `0.59` where the documents say `0.60` (0.595 is stored strictly below the midpoint, so plain nearest-rounding does it — not the half-to-even tiebreak an earlier note here blamed). Anything that can be signed is written with `dnum`, which emits the minus sign the documents use: a Spearman over eight families is one sign flip from negative, and on a six-cover run it already is, so a bare `q()` there would have built a hyphen against the documents' minus sign and reported that a number moved when it had not. The disclosures are document-only by design and labelled as such: they pin caveats no committed file can re-derive cheaply, so a known limitation cannot quietly stop being stated. Each is one contiguous span carrying the claim's subject **and** its direction, after a round in which pinning a lead-in plus a second fragment let the caveat be reversed outright with both fragments kept verbatim, or the paragraph deleted and the fragments re-housed in an unrelated section, with the check still passing; two numeric pins that carried no label at all could likewise be re-attributed to the wrong family. It fails both when a number drifts and when the sentence quoting it is deleted — the second being how a check quietly stops checking. Added after three rounds in which a document asserted a figure no committed results file held, then hardened twice more as later rounds found six holes in the check itself.
- **Automated Unit/Integration + Coverage**: `pytest --cov=qwm --cov-fail-under=85 -q` (`375` tests covering exact gate truth tables, unitary equivalence, blind recovery, open-set forensics, NISQ simulation, CLI, HTTP errors, the server-free bridge and the light import path).
- **Live demo check**: `python scripts/build_site.py _site` then `node scripts/browser_check.mjs _site --train` runs the built site under Node with the same Pyodide as the page: protect, edit, repair, check, then the classifier (trained there) and the assistant.
- **Browser & Responsive E2E**: Interactive desktop (`1440×900`) and mobile (`390×844`) Playwright verification of custom PNG upload, brush painting, blind recovery, NISQ charts, theme switching, and Paper Tables.
- **Notebook & Reproducibility**: All `13` cells in [`notebooks/walkthrough.ipynb`](../notebooks/walkthrough.ipynb) and `QUICK=1 OFFLINE=1 bash scripts/reproduce_all.sh`.

## 5. Deployment, Operations & CI/CD

- **CI Pipeline**: [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every push/PR: tests on Linux (Python `3.10`, `3.12`, `3.13`), Windows and macOS with lint, security lint, the pytest coverage gate (`>= 85%`), wheel build + static asset check and the CLI + health smoke run; the start files (`run_photoshield.bat`, `.command`) on the three systems; and the build + Node check of the live demo.
- **Live demo**: [`.github/workflows/pages.yml`](../.github/workflows/pages.yml) builds the server-free site on every push to `main` and publishes it with GitHub Pages.
- **Releases**: [`.github/workflows/release.yml`](../.github/workflows/release.yml) turns a tag `vX.Y.Z` into a GitHub release with the wheel, the source archive and the notes of that version.
- **Container Deployment**: [`Dockerfile`](../Dockerfile) runs `qwm ui` under non-root user `qwm` with a built-in `/api/health` container `HEALTHCHECK`.

```bash
docker build -t qwm:3.2.0 .
docker run --rm -p 8765:8765 qwm:3.2.0
```

## 6. Maintenance & Governance

- Security boundaries and disclosure steps: [`SECURITY.md`](../SECURITY.md)
- Contributor workflow and verification checklist: [`CONTRIBUTING.md`](../CONTRIBUTING.md)
- Release history: [`CHANGELOG.md`](../CHANGELOG.md)
