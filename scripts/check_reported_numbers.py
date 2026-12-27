#!/usr/bin/env python3
"""Check the numbers the write-ups quote against the results files they came from.

Three times in this project a document has asserted a figure that no committed
results file held: a bootstrap CI that could not exist, two regime numbers
carried over from a superseded run, and a whole set of open-set figures that no
command produced.  Each was caught by hand, which means the next edit can
reintroduce it.  This script is that hand-check, made to fail loudly instead.

Each check *builds* the string it expects out of the results file and asserts
that string is in the document.  Nothing is parsed out of the prose, so there is
no matcher to be clever and wrong about - if a number moves, the built string
stops appearing and the check fails; if the sentence quoting it is deleted, the
string also stops appearing and the check still fails.  The second half matters
more than the first, because dropping a claim is how a check quietly stops
checking anything.

Run:  python scripts/check_reported_numbers.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OS_DIR = ROOT / "results" / "classifier" / "openset"
BENCH = ROOT / "results" / "classifier" / "benchmark" / "benchmark_summary.json"


def main() -> int:
    if not (OS_DIR / "openset_summary.json").exists() or not BENCH.exists():
        print("results files missing - run `qwm openset-benchmark` and `qwm classifier-benchmark` first")
        return 0  # a fresh clone has no results yet; CI's smoke run writes elsewhere

    s = json.loads((OS_DIR / "openset_summary.json").read_text(encoding="utf-8"))
    b = json.loads(BENCH.read_text(encoding="utf-8"))
    m = {x["method"]: x for x in s["methods"]}
    c = {(x["a"], x["key"]): x for x in s["comparisons_vs_maxprob_v2"]}
    ff = pd.read_csv(OS_DIR / "openset_false_flags.csv")
    pf = pd.read_csv(OS_DIR / "openset_per_fold.csv")
    ov = {r["reserved"]: r for r in s["closest_surrogate_to_each_reserved_family"]}
    tw = s["twin_cover_rank_among_all_drops"]
    fo = b["open_set_cover_disjoint_all_folds"]

    def clean(method: str, cls: str = "no_attack") -> float:
        return float(ff[(ff.method == method) & (ff.known_class == cls)].flagged_unknown.mean())

    def fold(method: str, col: str, which: str) -> float:
        rows = pf[pf.method == method]
        return float(rows[rows.fold == 0][col].iloc[0] if which == "first" else rows[rows.fold > 0][col].mean())

    def dj(kind: str, key: str) -> np.ndarray:
        return np.array([r[key] for r in fo[kind]])

    # (document, the string built from the results that must appear in it)
    checks: list[tuple[str, str]] = [
        # headline arms
        ("README.md", f"{m['background_conditioned']['auroc_mean']:.3f} ± {m['background_conditioned']['auroc_std']:.3f}"),
        ("README.md", f"{m['background_conditioned']['tpr_at_fpr_mean']:.3f} ± {m['background_conditioned']['tpr_at_fpr_std']:.3f}"),
        ("README.md", f"{m['background_conditioned']['flagged_at_tau_mean']:.3f} @ {m['background_conditioned']['realised_fpr_at_tau_mean']:.3f}"),
        ("README.md", f"{m['maxprob_v2']['auroc_mean']:.3f} ± {m['maxprob_v2']['auroc_std']:.3f}"),
        ("README.md", f"{m['maxprob_v2']['tpr_at_fpr_mean']:.3f} ± {m['maxprob_v2']['tpr_at_fpr_std']:.3f}"),
        ("README.md", f"{m['background_v2']['auroc_mean']:.3f} ± {m['background_v2']['auroc_std']:.3f}"),
        # paired gains
        ("README.md", f"AUROC `+{c[('background_conditioned', 'auroc')]['mean_difference']:.3f}`"),
        ("README.md", f"point `+{c[('background_conditioned', 'tpr_at_fpr')]['mean_difference']:.3f}`"),
        ("README.md", f"threshold `+{c[('background_conditioned', 'flagged_at_tau')]['mean_difference']:.3f}`"),
        # the near-duplicate margins, whose metric had a floor the first time
        ("README.md", f"`box_blur` (`+{ov['gaussian_blur']['margin_db']:.2f} dB` on average, `+{ov['gaussian_blur']['margin_db_worst_cover']:.2f}`"),
        ("README.md", f"`box_blur` (`+{ov['rescale']['margin_db']:.2f}`, worst `+{ov['rescale']['margin_db_worst_cover']:.2f}`)"),
        ("README.md", f"`box_blur` (`+{ov['motion_blur']['margin_db']:.2f}`, worst `+{ov['motion_blur']['margin_db_worst_cover']:.2f}`)"),
        ("README.md", f"`contrast_stretch` `{ov['contrast_stretch']['margin_db']:.2f}`".replace("-", "−")),
        # the twin control, whose conclusion was reversed the first time
        ("README.md", f"shifts\n  by `{tw['auroc_gain']['twin_shift']:.4f}` against a median `{tw['auroc_gain']['median_other_shift']:.4f}`"),
        ("README.md", f"share by `{tw['tpr_at_fpr_gain']['twin_shift']:.4f}` against `{tw['tpr_at_fpr_gain']['median_other_shift']:.4f}`"),
        ("README.md", f"share by `{tw['flagged_at_tau_gain']['twin_shift']:.4f}` against `{tw['flagged_at_tau_gain']['median_other_shift']:.4f}`"),
        ("README.md", f"`{tw['auroc_gain']['max_other_shift']:.4f}`, `{tw['tpr_at_fpr_gain']['max_other_shift']:.4f}` and `{tw['flagged_at_tau_gain']['max_other_shift']:.4f}`"),
        # clean images, whose attribution was backwards the first time
        ("README.md", f"suspicious\n  (`{clean('maxprob_v2'):.3f} → {clean('background_v2'):.3f}`)"),
        ("README.md", f"take them to `{clean('maxprob_conditioned'):.3f}`"),
        ("README.md", f"(`{clean('maxprob_v2', 'no_attack'):.3f}"),
        # the deployed regimes, carried over from a stale run the first time
        ("README.md", f"`{fold('background_conditioned', 'flagged_at_tau', 'rest'):.3f} @ {fold('background_conditioned', 'realised_fpr_at_tau', 'rest'):.3f}`"),
        ("README.md", f"`{fold('background_conditioned', 'flagged_at_tau', 'first'):.3f} @ {fold('background_conditioned', 'realised_fpr_at_tau', 'first'):.3f}`"),
        ("README.md", f"realises a\n  `{fold('maxprob_v2', 'realised_fpr_at_tau', 'first'):.3f}` false-flag rate against the new arm's `{fold('background_conditioned', 'realised_fpr_at_tau', 'first'):.3f}`"),
        # item 5's arms, which no command produced until this item measured them
        ("README.md", f"| `{b['open_set_v2']['unseen_rejected'] * 100:.1f} %` |"),
        ("README.md", f"| `{dj('descriptors_v2', 'unseen_rejected').mean() * 100:.1f} % ± {dj('descriptors_v2', 'unseen_rejected').std() * 100:.1f}` |"),
        ("docs/IMPROVEMENTS.md", f"`{b['open_set_v2']['auroc']:.3f}` | `{b['open_set_v2']['unseen_rejected'] * 100:.1f} %`"),
        ("docs/IMPROVEMENTS.md", f"`{dj('descriptors_v2', 'auroc').mean():.3f} ± {dj('descriptors_v2', 'auroc').std():.3f}` | `{dj('descriptors_v2', 'unseen_rejected').mean() * 100:.1f} % ± {dj('descriptors_v2', 'unseen_rejected').std() * 100:.1f}`"),
        ("docs/IMPROVEMENTS.md", f"`{dj('descriptors', 'auroc').mean():.3f} ± {dj('descriptors', 'auroc').std():.3f}` | `{dj('descriptors', 'unseen_rejected').mean() * 100:.1f} % ± {dj('descriptors', 'unseen_rejected').std() * 100:.1f}`"),
        ("CHANGELOG.md", f"`{dj('descriptors_v2', 'auroc').mean():.3f} ± {dj('descriptors_v2', 'auroc').std():.3f}`"),
        # the open-set gate the assistant quotes to users
        ("qwm/assistant.py", f"`{b['open_set']['auroc']:.3f}` AUROC"),
        ("qwm/assistant.py", f"`{b['open_set']['unseen_rejected'] * 100:.1f}%` unknown rejection"),
        ("qwm/assistant.py", f"`{m['background_conditioned']['auroc_mean']:.3f}` and `{m['background_conditioned']['tpr_at_fpr_mean'] * 100:.1f}%`"),
    ]

    def read(doc: str) -> str:
        """The document, read the same way on every platform.

        ``encoding`` is not optional here: without it Python uses the locale
        encoding, which on Windows is cp1252, and these documents contain
        ``→``, ``−``, ``η``, ``α`` and ``ρ``, none of which cp1252 can decode -
        so the check would die on the Windows CI job rather than report
        anything. The CRLF normalisation is belt-and-braces only: text mode
        already translates ``\r\n`` to ``\n`` on read, which was verified against
        a CRLF copy of the tree rather than assumed, since ``.md`` is not pinned
        in ``.gitattributes`` and a Windows checkout really does have CRLF.
        """
        return (ROOT / doc).read_text(encoding="utf-8").replace("\r\n", "\n")

    body: dict[str, str] = {}
    failures = [
        f"{doc}: {text!r} is not in the document - the number moved, or the claim was edited away"
        for doc, text in checks
        if text not in body.setdefault(doc, read(doc))
    ]

    # structural claims the prose leans on, which no single number would catch
    v1, v2 = dj("descriptors", "unseen_rejected"), dj("descriptors_v2", "unseen_rejected")
    a1, a2 = dj("descriptors", "auroc"), dj("descriptors_v2", "auroc")
    if int((v2 > v1).sum()) != 4:
        failures.append(f"write-ups say 162-d flags more unknowns in 4 of 5 cover-disjoint folds; measured {(v2 > v1).sum()}")
    if int((a2 > a1).sum()) != 5:
        failures.append(f"write-ups say 162-d scores a higher AUROC in 5 of 5 folds; measured {(a2 > a1).sum()}")
    if v2[0] >= v1[0]:
        failures.append("write-ups say fold 0 is the one fold where 162-d flags fewer unknowns; it no longer is")
    for method in m:
        if len(pf[pf.method == method]) != 5:
            failures.append(f"{method}: {len(pf[pf.method == method])} folds, not 5 - the exact p of 0.0625 assumes five")
    for key in ("auroc", "tpr_at_fpr", "flagged_at_tau"):
        comp = c[("background_conditioned", key)]
        if comp["exact_two_sided_p"] != 0.0625 or comp["folds_favouring_a"] != 5:
            failures.append(f"{key}: write-ups say 5/5 folds at p = 0.0625; got {comp['folds_favouring_a']}/5 at {comp['exact_two_sided_p']}")
    above = s["surrogate_closeness_vs_detection"]["families_above_zero_on_every_cover"]
    if sorted(above) != sorted(["gaussian_blur", "rescale", "motion_blur"]):
        failures.append(f"write-ups name gaussian_blur, rescale and motion_blur as the three above zero on every cover; got {above}")

    if failures:
        print(f"{len(failures)} reported number(s) or claim(s) no longer match their source:\n")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"{len(checks)} quoted numbers and 11 structural claims match the committed results.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
