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
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OS_DIR = ROOT / "results" / "classifier" / "openset"
BENCH = ROOT / "results" / "classifier" / "benchmark" / "benchmark_summary.json"


def main() -> int:
    needed = [
        OS_DIR / "openset_summary.json",
        OS_DIR / "openset_false_flags.csv",
        OS_DIR / "openset_per_fold.csv",
        BENCH,
    ]
    missing = [f for f in needed if not f.exists()]
    if len(missing) == len(needed):
        print("results files missing - run `qwm openset-benchmark` and `qwm classifier-benchmark` first")
        return 0  # a fresh clone has no results yet; CI's smoke run writes elsewhere
    if missing:
        # Some but not all: that is a partial or interrupted run, not a fresh
        # clone, and skipping would report success having checked nothing.
        print("results are incomplete, which is not the same as absent:")
        for f in missing:
            print(f"  - missing {f.relative_to(ROOT)}")
        return 1

    s = json.loads((OS_DIR / "openset_summary.json").read_text(encoding="utf-8"))
    b = json.loads(BENCH.read_text(encoding="utf-8"))
    m = {x["method"]: x for x in s["methods"]}
    c = {(x["a"], x["key"]): x for x in s["comparisons_vs_maxprob_v2"]}
    ff = pd.read_csv(OS_DIR / "openset_false_flags.csv")
    pf = pd.read_csv(OS_DIR / "openset_per_fold.csv")
    ov = {r["reserved"]: r for r in s["closest_surrogate_to_each_reserved_family"]}
    tw = s["twin_cover_rank_among_all_drops"]
    fo = b["open_set_cover_disjoint_all_folds"]

    def clean(method: str, cls: str | None = "no_attack") -> float:
        """Mean flagged share for one known class, or over all nine when cls is None."""
        rows_ = ff[ff.method == method]
        if cls is not None:
            rows_ = rows_[rows_.known_class == cls]
        return float(rows_.flagged_unknown.mean())

    def fold(method: str, col: str, which: str) -> float:
        rows = pf[pf.method == method]
        return float(rows[rows.fold == 0][col].iloc[0] if which == "first" else rows[rows.fold > 0][col].mean())

    fs = b["open_set_cover_disjoint_fold_summary"]
    od = s["surrogate_closeness_vs_detection"]

    def q(x: float, nd: int = 2) -> str:
        """Round the way the documents do: on the decimal the number is written
        as, half away from zero.

        ``:.2f`` rounds the *binary* value to nearest, and a stored ``0.595`` is
        really 0.59499999999999997 - strictly below the midpoint - so it formats
        as ``0.59`` where the write-ups, reading the decimal, say ``0.60``;
        ``0.85`` is 0.84999999999999998 and formats as ``0.8`` at one place.
        (Neither is a true tie, so half-to-even is not what does it, as an
        earlier version of this docstring claimed.) That one-digit gap has
        produced a false failure in this script twice. Quantizing ``repr(x)``,
        the shortest decimal that round-trips, gets the documents' answer.

        Note the ASCII hyphen on a negative: for anything that can be signed,
        use :func:`dnum`, which writes the minus sign the documents use.
        """
        return str(Decimal(repr(float(x))).quantize(Decimal("1." + "0" * nd), rounding=ROUND_HALF_UP))

    def dnum(x: float, nd: int = 2) -> str:
        """As the documents write it: a true minus sign, not a hyphen."""
        return ("\u2212" if x < 0 else "") + q(abs(x), nd)

    cs = next(r for r in s["closest_surrogate_to_each_reserved_family"] if r["reserved"] == "contrast_stretch")

    def folds(kind: str, key: str) -> np.ndarray:
        """The per-fold values, for the claims that are about folds rather than means."""
        return np.array([r[key] for r in fo[kind]])

    def dj(kind: str, key: str, stat: str) -> float:
        """The mean or spread the command itself wrote.

        An earlier version recomputed these here with ``np.std``, whose default
        is ddof=0, while every other ``±`` in the same tables is the ddof=1 that
        ``studies.py`` publishes - so the script was checking the documents
        against a statistic nothing else in the project used, and would have
        passed a table mixing the two.
        """
        return float(fs[kind][f"{key}_{stat}"])

    # The README names each arm in prose; bind that label to the method key, or
    # the metrics are not tied to the arm they are attributed to.
    ROW_LABELS = {
        "maxprob_v2": "| max-probability, 162-d (the published gate, honestly calibrated) ",
        "maxprob_conditioned": "| max-probability, cover-conditioned ",
        "background_v2": "| background class, 162-d ",
        "background_conditioned": "| **background class, cover-conditioned** ",
        "background_conditioned_pruned": "| background class, cover-conditioned, pruned pool ",
    }

    def row(method: str, bold: bool = False) -> str:
        """A whole README table row for one arm: its label, then its four metrics.

        Built whole and label-first rather than cell by cell. Checking the cells
        separately binds no number to the arm it is attributed to, so swapping
        two arms' metrics between rows left every individual check passing while
        the table said the opposite of the data - verified by doing exactly that
        swap, which an earlier version of this function did not catch.
        """
        x = m[method]
        b_ = "**" if bold else ""
        return (
            f"{ROW_LABELS[method]}"
            f"| {b_}{x['auroc_mean']:.3f} ± {x['auroc_std']:.3f}{b_} "
            f"| {b_}{x['tpr_at_fpr_mean']:.3f} ± {x['tpr_at_fpr_std']:.3f}{b_} "
            f"| {b_}{x['flagged_at_tau_mean']:.3f} @ {x['realised_fpr_at_tau_mean']:.3f}{b_} "
            f"| {x['closed_set_accuracy_mean']:.3f} |"
        )

    # (document, the string built from the results that must appear in it)
    checks: list[tuple[str, str]] = [
        # headline arms - whole rows, so a metric cannot migrate between arms
        ("README.md", row("maxprob_v2")),
        ("README.md", row("maxprob_conditioned")),
        ("README.md", row("background_v2")),
        ("README.md", row("background_conditioned", bold=True)),
        ("README.md", row("background_conditioned_pruned")),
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

        ("README.md", f"the nine known classes is `{clean('background_conditioned', None):.3f}` against `{clean('maxprob_v2', None):.3f}`"),
        ("README.md", f"alone take them to `{clean('maxprob_conditioned'):.3f}`"),
        # the deployed regimes, carried over from a stale run the first time
        ("README.md", f"`{fold('background_conditioned', 'flagged_at_tau', 'rest'):.3f} @ {fold('background_conditioned', 'realised_fpr_at_tau', 'rest'):.3f}`"),
        ("README.md", f"`{fold('background_conditioned', 'flagged_at_tau', 'first'):.3f} @ {fold('background_conditioned', 'realised_fpr_at_tau', 'first'):.3f}`"),
        ("README.md", f"realises a `{fold('maxprob_v2', 'realised_fpr_at_tau', 'first'):.3f}` false-flag rate against the new arm's `{fold('background_conditioned', 'realised_fpr_at_tau', 'first'):.3f}`"),
        # item 5's arms, which no command produced until this item measured them
        ("README.md", f"| random split, all 20 covers in training | `{b['open_set_v2']['unseen_rejected'] * 100:.1f} %` |"),
        ("README.md", f"| held-out cover group, mean of all 5 folds | `{dj('descriptors_v2', 'unseen_rejected', 'mean') * 100:.1f} % ± {dj('descriptors_v2', 'unseen_rejected', 'std') * 100:.1f}` |"),
        ("README.md", f"(`maxprob_v2` below) | `{m['maxprob_v2']['tpr_at_fpr_mean'] * 100:.1f} % ± {m['maxprob_v2']['tpr_at_fpr_std'] * 100:.1f}` |"),
        # Label-bound, like row() above: a bare group of cells ties no metric to
        # the arm it is attributed to, so swapping two rows' metrics passed.
        ("docs/IMPROVEMENTS.md", f"| 162-d `descriptors_v2` | random | `{b['open_set_v2']['auroc']:.3f}` | `{b['open_set_v2']['unseen_rejected'] * 100:.1f} %`"),
        ("docs/IMPROVEMENTS.md", f"| 162-d `descriptors_v2` | cover-disjoint, mean of 5 folds | `{dj('descriptors_v2', 'auroc', 'mean'):.3f} ± {dj('descriptors_v2', 'auroc', 'std'):.3f}` | `{dj('descriptors_v2', 'unseen_rejected', 'mean') * 100:.1f} % ± {dj('descriptors_v2', 'unseen_rejected', 'std') * 100:.1f}`"),
        ("docs/IMPROVEMENTS.md", f"| 137-d `descriptors` | cover-disjoint, mean of 5 folds | `{dj('descriptors', 'auroc', 'mean'):.3f} ± {dj('descriptors', 'auroc', 'std'):.3f}` | `{dj('descriptors', 'unseen_rejected', 'mean') * 100:.1f} % ± {dj('descriptors', 'unseen_rejected', 'std') * 100:.1f}`"),
        ("CHANGELOG.md", f"`{dj('descriptors_v2', 'auroc', 'mean'):.3f} ± {dj('descriptors_v2', 'auroc', 'std'):.3f}`"),
        # the no-op fix: the one cover an attack leaves untouched, and what
        # dropping it did to that family's margin
        ("README.md", f"Its margin went `{dnum(-1.54)} \u2192 {dnum(cs['margin_db'])}` and its worst cover"),
        # bound to the family, as row() is: these two were bare numbers, and
        # re-attributing them to gaussian_blur left the check passing
        ("README.md", f"`contrast_stretch` is now scored on `{cs['n_covers']}`"),
        ("README.md", f"Its margin went `{dnum(-1.54)} \u2192 {dnum(cs['margin_db'])}` and its worst cover\n  `{dnum(-40.89)} \u2192 {dnum(cs['margin_db_worst_cover'])}`"),
        # the two rank correlations, which BOTH fell - pin them together so a
        # future edit cannot quote only the one that reads better
        # dnum, not q: a Spearman over eight families is one sign flip from
        # negative, and q writes an ASCII hyphen where the documents write a
        # minus sign - a false failure reading "the number moved" when it has not
        ("README.md", f"`{dnum(od['spearman_margin_vs_flagged'])}` on the mean margin and `{dnum(od['spearman_worst_cover_vs_flagged'])}` on the worst cover"),
        # the open-set gate the assistant quotes to users

        ("qwm/assistant.py", f"`{b['open_set']['unseen_rejected'] * 100:.1f}%` at `{b['open_set']['auroc']:.3f}` AUROC on a random split"),
        ("qwm/assistant.py", f"**`{m['background_conditioned']['tpr_at_fpr_mean'] * 100:.1f}%`** of unseen manipulations at **`{m['background_conditioned']['auroc_mean']:.3f}` AUROC**"),
        ("qwm/assistant.py", f"against `{m['maxprob_v2']['tpr_at_fpr_mean'] * 100:.1f}%` and `{m['maxprob_v2']['auroc_mean']:.3f}`"),
        # the oracle column never ships alone: pin the calibrated pair with it,
        # or the check enforces exactly the wording the repo's own rule forbids
        ("qwm/assistant.py", f"gives `{m['background_conditioned']['flagged_at_tau_mean'] * 100:.1f}%` at a realised `{m['background_conditioned']['realised_fpr_at_tau_mean'] * 100:.1f}%` false-flag rate for the background arm and `{m['maxprob_v2']['flagged_at_tau_mean'] * 100:.1f}%` at `{m['maxprob_v2']['realised_fpr_at_tau_mean'] * 100:.1f}%` for the shipped gate"),
        ("qwm/assistant.py", f"`{dj('descriptors_v2', 'unseen_rejected', 'mean') * 100:.1f}% ± {dj('descriptors_v2', 'unseen_rejected', 'std') * 100:.1f}` at `{dj('descriptors_v2', 'auroc', 'mean'):.3f}`"),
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

    # Structural claims the prose leans on, which no single number would catch.
    # Each is checked on BOTH sides: that the data says it, and that the document
    # still says it. An earlier version worded every message "write-ups say X;
    # measured Y" while reading only the results, so deleting the sentence left
    # the claim "verified" and the message a guess about what the documents held.
    v1, v2 = folds("descriptors", "unseen_rejected"), folds("descriptors_v2", "unseen_rejected")
    a1, a2 = folds("descriptors", "auroc"), folds("descriptors_v2", "auroc")
    inverting = sorted(int(i) for i in np.flatnonzero(v2 <= v1))

    structural: list[tuple[str, bool, str, str, str]] = [
        (
            "162-d flags more unknowns in 4 of 5 cover-disjoint folds",
            int((v2 > v1).sum()) == 4,
            f"measured {(v2 > v1).sum()} of 5",
            "README.md",
            "flags **more** in 4 of 5",
        ),
        (
            "162-d scores a higher AUROC in 5 of 5 cover-disjoint folds",
            int((a2 > a1).sum()) == 5,
            f"measured {(a2 > a1).sum()} of 5",
            "README.md",
            "a higher AUROC in 5 of 5",
        ),
        (
            "fold 0 is the single fold that inverts the flagged-share comparison",
            inverting == [0],
            f"inverting folds are {inverting}",
            "README.md",
            "the *only* one of the\nfive where the 162-d vector flags fewer unknowns",
        ),
        (
            "the three families clearing zero on every cover are gaussian_blur, rescale, motion_blur",
            sorted(s["surrogate_closeness_vs_detection"]["families_above_zero_on_every_cover"])
            == sorted(["gaussian_blur", "rescale", "motion_blur"]),
            f"measured {s['surrogate_closeness_vs_detection']['families_above_zero_on_every_cover']}",
            "README.md",
            "land closer to the attack than\n  doing nothing does, and they do it on **every one of the 27 covers**",
        ),
    ]
    # Disclosures: caveats measured once, off-line, that no committed results
    # file can re-derive cheaply - the draws=2 sweep costs a full re-run of the
    # 27-cover pool. These are DOCUMENT-ONLY pins, and that is the whole point:
    # they fail when the caveat is deleted, which is how a known limitation
    # quietly stops being disclosed. They are listed apart from `structural`
    # above so nobody mistakes them for two-sided checks.
    # Each pin is ONE CONTIGUOUS span carrying the claim's subject AND its
    # direction.  Pinning a lead-in plus a second fragment was not enough: the
    # caveat could be reversed outright ("the claim holds at every setting
    # tried... withdrawn") with both fragments kept verbatim, or the paragraph
    # deleted and the fragments re-housed in an unrelated section, and the check
    # still passed.  A span that states the claim cannot be satisfied by text
    # that denies it.
    disclosures = [
        (
            "README.md",
            "the claim is **not** draws-free: at `draws = 2`, `motion_blur`'s worst\n  cover is `\u22120.50` and only two families clear zero everywhere, against three at",
            "the worst-cover statistic's draws sensitivity, and that the every-cover claim flips at draws = 2",
        ),
        (
            "README.md",
            "`contrast_stretch` is the\n  identity on the `horse` cover",
            "the no-op attack that distorted contrast_stretch",
        ),
        (
            "README.md",
            "An attack that leaves a cover untouched has\n  reproduced nothing, so those draws are now dropped",
            "why the no-op draws are dropped rather than scored",
        ),
    ]
    for doc, text, what in disclosures:
        if text not in body.setdefault(doc, read(doc)):
            failures.append(f"disclosure: {doc} no longer discloses {what} - a known limitation stopped being stated")

    for claim, data_ok, measured, doc, text in structural:
        if not data_ok:
            failures.append(f"structural: {claim} - but {measured}")
        if text not in body.setdefault(doc, read(doc)):
            failures.append(f"structural: {doc} no longer states {claim!r} - the claim was edited away, so nothing checks it")

    n_structural = len(structural)
    for method in m:
        n_structural += 1
        if len(pf[pf.method == method]) != 5:
            failures.append(f"{method}: {len(pf[pf.method == method])} folds, not 5 - the exact p of 0.0625 assumes five")
    for key in ("auroc", "tpr_at_fpr", "flagged_at_tau"):
        n_structural += 1
        comp = c[("background_conditioned", key)]
        if comp["exact_two_sided_p"] != 0.0625 or comp["folds_favouring_a"] != 5:
            failures.append(f"{key}: 5/5 folds at p = 0.0625 expected; got {comp['folds_favouring_a']}/5 at {comp['exact_two_sided_p']}")

    if failures:
        print(f"{len(failures)} reported number(s) or claim(s) no longer match their source:\n")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"{len(checks)} quoted numbers, {n_structural} structural claims and {len(disclosures)} disclosures match the committed results.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
