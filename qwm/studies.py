"""
Runners for the studies added in v2 (the reproduction runners stay in
:mod:`qwm.experiments`):

* :func:`tamper_study`      - blind tamper localisation, forgery resistance and
  self-recovery of the keyed schemes against the base scheme;
* :func:`nisq_study`        - hardware mapping and noisy simulation of every
  block circuit;
* :func:`classifier_study`  - cover-disjoint testing, baselines with McNemar
  tests, open-set detection and feature importances;
* :func:`paper_check_study` - consistency checks of reported numbers.

Each returns plain Python / pandas objects and writes CSV / JSON / PNG files
when ``out_dir`` is given.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qwm.data import default_image_set, load_image
from qwm.metrics.image import psnr
from qwm.tamper import mark_blocks

SCHEME_LABELS = {
    "base": "Base scheme (needs reference bits)",
    "keyed": "Keyed 2x2 (blind)",
    "recovery": "Self-recovering 4x4 (blind)",
}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


# --------------------------------------------------------------------------- #
# Tamper localisation, forgery and self-recovery
# --------------------------------------------------------------------------- #
def tamper_study(
    images: list[str] | None = None,
    fraction: float = 0.2,
    repeats: int = 3,
    size: int = 256,
    seed: int = 0,
    key: str = "study-secret-key",
    out_dir: Path | None = None,
) -> dict:
    from qwm.secure import SecureWatermark, SelfRecoveringWatermark
    from qwm.tamper import MANIPULATIONS, apply_manipulation, block_truth, detection_scores
    from qwm.watermark.embedding import embed_image
    from qwm.watermark.extraction import extract_image, tamper_map

    images = images or default_image_set()
    covers = {n: load_image(n, size) for n in images}
    rows, forgery = [], []
    gallery = {}
    for ii, name in enumerate(images):
        cover = covers[name]
        donor = covers[images[(ii + 1) % len(images)]]
        base_wm, base_ref = embed_image(cover, mode="lsb")
        sw = SecureWatermark(key, nonce=name)
        srw = SelfRecoveringWatermark(key, nonce=name)
        wms = {"base": base_wm, "keyed": sw.embed(cover), "recovery": srw.embed(cover)}
        # keyless forgery: blocks that pass verification under a wrong key
        forgery.append(
            {
                "image": name,
                "keyed_pass_rate_wrong_key": 1.0 - SecureWatermark("wrong-" + key, nonce=name).verify(wms["keyed"]).tampered_fraction,
                "recovery_pass_rate_wrong_key": 1.0 - float(SelfRecoveringWatermark("wrong-" + key, nonce=name).verify(wms["recovery"]).mean()),
                "base_blind_false_alarm": float(np.any(extract_image(base_wm)[0] != embed_image(base_wm, mode="lsb")[1], axis=-1).mean()),
            }
        )
        for k, manip in enumerate(("none",) + MANIPULATIONS):
            for rep in range(1 if manip == "none" else repeats):
                for scheme, wm in wms.items():
                    rng = np.random.default_rng([seed, ii, k, rep])  # same edit for every scheme
                    if manip == "none":
                        attacked, changed = wm.copy(), np.zeros(wm.shape, dtype=bool)
                    else:
                        attacked, changed = apply_manipulation(manip, wm, rng, donor, fraction)
                    extra = {}
                    if scheme == "base":
                        pred, block = tamper_map(extract_image(attacked)[0], base_ref), 2
                    elif scheme == "keyed":
                        pred, block = sw.verify(attacked).tamper_map, 2
                    else:
                        res = srw.recover(attacked)
                        pred, block = res.tamper_map, 4
                        region = changed if changed.any() else np.ones_like(changed)
                        extra = {
                            "psnr_attacked_region": psnr(cover[region], attacked[region]),
                            "psnr_recovered_region": psnr(cover[region], res.recovered[region]),
                            "psnr_attacked": psnr(cover, attacked),
                            "psnr_recovered": psnr(cover, res.recovered),
                            "restored_fraction": res.restored_fraction,
                        }
                        if rep == 0 and name == images[0]:
                            gallery.setdefault(manip, {}).update({"recovered": res.recovered, "changed": changed})
                    scores = detection_scores(pred, block_truth(changed, block))
                    if rep == 0 and name == images[0]:
                        gallery.setdefault(manip, {})[f"pred_{scheme}"] = (pred, block)
                        gallery[manip].setdefault("attacked_" + scheme, attacked)
                    rows.append({"image": name, "manipulation": manip, "repeat": rep, "scheme": scheme, "block": block, **scores, **extra})
    df = pd.DataFrame(rows)
    fdf = pd.DataFrame(forgery)
    quality = scheme_quality(covers, key)
    agg = {"tpr": "mean", "fpr": "mean", "f1": "mean", "iou": "mean"}
    summary = df.groupby(["manipulation", "scheme"], sort=False).agg(agg).reset_index()
    rec = df[df.scheme == "recovery"].groupby("manipulation", sort=False)[["psnr_attacked_region", "psnr_recovered_region", "psnr_attacked", "psnr_recovered", "restored_fraction"]].mean().reset_index()
    out = {"rows": df, "summary": summary, "recovery": rec, "forgery": fdf, "quality": quality}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "tamper_detection.csv", index=False)
        summary.to_csv(out_dir / "tamper_detection_summary.csv", index=False)
        rec.to_csv(out_dir / "self_recovery_summary.csv", index=False)
        fdf.to_csv(out_dir / "forgery.csv", index=False)
        quality.to_csv(out_dir / "scheme_quality.csv", index=False)
        _plot_tamper_gallery(covers[images[0]], gallery, out_dir / "tamper_gallery.jpg")
    return out


def scheme_quality(covers: dict[str, np.ndarray], key: str = "study-secret-key") -> pd.DataFrame:
    """PSNR / SSIM / timing of every scheme on every cover (all at 2 bpp)."""
    from qwm.metrics.image import quality_report
    from qwm.secure import SecureWatermark, SelfRecoveringWatermark
    from qwm.watermark.embedding import embed_image

    rows = []
    for name, cover in covers.items():
        schemes = {
            "base (paper rule)": lambda c: embed_image(c, mode="paper")[0],
            "base (LSB)": lambda c: embed_image(c, mode="lsb")[0],
            "keyed 2x2": SecureWatermark(key, name).embed,
            "self-recovery 4x4": SelfRecoveringWatermark(key, name).embed,
        }
        for scheme, fn in schemes.items():
            t0 = time.perf_counter()
            wm = fn(cover)
            dt = time.perf_counter() - t0
            q = quality_report(cover, wm)
            rows.append({"image": name, "scheme": scheme, "psnr_db": q["psnr"], "ssim": q["ssim"], "mse": q["mse"], "embed_ms": 1000 * dt})
    return pd.DataFrame(rows)


_overlay = mark_blocks  # kept under its old name for the plots below


def _plot_tamper_gallery(cover: np.ndarray, gallery: dict, path: Path) -> None:
    plt = _plt()
    manips = [m for m in ("text_overlay", "copy_move", "splice", "lsb_preserving_splice", "blackout") if m in gallery]
    cols = ["tampered", "base scheme (reference)", "keyed 2x2 (blind)", "self-recovery 4x4: detected", "self-recovery 4x4: repaired"]
    fig, axes = plt.subplots(len(manips), len(cols), figsize=(3.0 * len(cols), 3.1 * len(manips)))
    axes = np.atleast_2d(axes)
    from qwm.tamper import PRETTY

    for r, m in enumerate(manips):
        g = gallery[m]
        panels = [
            (g["attacked_keyed"], None),
            (_overlay(g["attacked_base"], *g["pred_base"]), None),
            (_overlay(g["attacked_keyed"], *g["pred_keyed"]), None),
            (_overlay(g["attacked_recovery"], *g["pred_recovery"]), None),
            (g["recovered"], f"PSNR {psnr(cover, g['recovered']):.1f} dB"),
        ]
        for c, (im, note) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
            if c == 0:
                ax.set_ylabel(PRETTY[m], fontsize=9)
            if note:
                ax.set_xlabel(note, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=105, pil_kwargs={"quality": 86, "optimize": True})
    plt.close(fig)


# --------------------------------------------------------------------------- #
# NISQ feasibility
# --------------------------------------------------------------------------- #
DEFAULT_P2 = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)


def _nisq_job(args) -> dict:
    """One (circuit, topology) noise sweep; runs in a worker process."""
    if len(args) == 6:
        task_index, topology, p_values, shots, seed, stop_below = args
        include_shallow = False
    else:
        task_index, topology, p_values, shots, seed, stop_below, include_shallow = args
    from qwm.nisq import (
        block_tasks,
        compile_heavy_hex,
        compile_logical,
        estimated_success_probability,
        gate_counts,
        success_probability,
    )

    t = block_tasks(include_shallow=include_shallow)[task_index]
    t0 = time.perf_counter()
    qc = compile_logical(t) if topology == "all-to-all" else compile_heavy_hex(t)
    counts = gate_counts(qc)
    rows, stopped = [], False
    for p in sorted(p_values):
        n_shots = shots if p <= 1e-3 else max(250, shots // 4)
        t1 = time.perf_counter()
        if stopped:
            # success only falls as p grows; once it is ~0 the rest is ~0 too
            r, measured = {"success": 0.0, "stderr": 0.0, "bit_error_rate": float("nan")}, False
        else:
            r, measured = success_probability(qc, t.expected_key, p, shots=n_shots, seed=seed, threads=1), True
            stopped = r["success"] < stop_below
        rows.append(
            {
                "circuit": t.name,
                "family": t.family,
                "topology": topology,
                "p2": p,
                "p1": p / 10,
                "success": r["success"],
                "stderr": r["stderr"],
                "bit_error_rate": r["bit_error_rate"],
                "esp": estimated_success_probability(counts, p),
                "measured": measured,
                "shots": n_shots if measured else 0,
                "seconds": time.perf_counter() - t1,
            }
        )
    return {"name": t.name, "family": t.family, "stage": t.stage, "qubits": t.circuit.num_qubits, "topology": topology, "counts": counts, "rows": rows, "seconds": time.perf_counter() - t0}


def nisq_study(
    p_values=DEFAULT_P2,
    shots: int = 2000,
    seed: int = 7,
    out_dir: Path | None = None,
    verbose: bool = False,
    workers: int | None = None,
    stop_below: float = 0.002,
    include_shallow: bool = False,
) -> dict:
    """Compile every block circuit, then sweep the two-qubit error rate with Aer.

    The (circuit, topology) sweeps run in parallel worker processes.  Points
    above 1e-3 use a quarter of the shots, and once a curve has fallen below
    ``stop_below`` the higher error rates are recorded as 0 without simulating
    (``measured = False`` in the CSV).  For a ``k``-bit output the success
    decays towards the random-guess floor ``2**-k``, so the cut-off only ever
    triggers for multi-bit outputs; single-bit verdicts are always simulated.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from qiskit.transpiler import CouplingMap

    from qwm.nisq import block_tasks, heavy_hex_distance, threshold

    tasks = block_tasks(include_shallow=include_shallow)
    jobs = [(i, topo, tuple(p_values), shots, seed, stop_below, include_shallow) for i in range(len(tasks)) for topo in ("heavy-hex", "all-to-all")]
    jobs.sort(key=lambda j: -tasks[j[0]].circuit.num_qubits)  # widest first for load balancing
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 2) - 1))
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_nisq_job, j) for j in jobs]
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            if verbose:
                last = [r for r in res["rows"] if r["measured"]]
                print(f"  done {res['name']:26s} {res['topology']:10s} in {res['seconds']:6.1f}s; " + " ".join(f"{r['p2']:.0e}:{r['success']:.3f}" for r in last), flush=True)
            if out_path is not None:  # keep partial results in case the run is interrupted
                pd.DataFrame([r for x in results for r in x["rows"]]).to_csv(out_path / "nisq_noise_sweep.partial.csv", index=False)

    order = {t.name: i for i, t in enumerate(tasks)}
    results.sort(key=lambda r: (order[r["name"]], r["topology"]))
    res_rows = []
    for t in tasks:
        by_topo = {r["topology"]: r["counts"] for r in results if r["name"] == t.name}
        d = heavy_hex_distance(t.circuit.num_qubits)
        a, h = by_topo["all-to-all"], by_topo["heavy-hex"]
        res_rows.append(
            {
                "circuit": t.name,
                "family": t.family,
                "stage": t.stage,
                "qubits": t.circuit.num_qubits,
                "cx_all_to_all": a["two_qubit_gates"],
                "depth_all_to_all": a["depth"],
                "heavy_hex_distance": d,
                "heavy_hex_lattice_qubits": CouplingMap.from_heavy_hex(d).size(),
                "cx_heavy_hex": h["two_qubit_gates"],
                "depth_heavy_hex": h["depth"],
                "routing_cx_overhead": h["two_qubit_gates"] / max(1, a["two_qubit_gates"]),
            }
        )
    sweep = pd.DataFrame([r for x in results for r in x["rows"]])
    thr_rows = []
    for (name, topo), g in sweep.groupby(["circuit", "topology"], sort=False):
        g = g.sort_values("p2")
        thr_rows.append({"circuit": name, "topology": topo, "p2_for_99pct": threshold(g.p2, g.success, 0.99), "p2_for_50pct": threshold(g.p2, g.success, 0.5)})
    paper = [
        {"circuit": "reported: watermark generation", "family": "paper", "stage": "generation", "qubits": 354},
        {"circuit": "reported: embedding", "family": "paper", "stage": "embedding", "qubits": 400},
        {"circuit": "reported: extraction", "family": "paper", "stage": "extraction", "qubits": 400},
    ]
    resources = pd.DataFrame(paper + res_rows)
    thresholds = pd.DataFrame(thr_rows)
    if out_path is not None:
        resources.to_csv(out_path / "nisq_resources.csv", index=False)
        sweep.to_csv(out_path / "nisq_noise_sweep.csv", index=False)
        thresholds.to_csv(out_path / "nisq_thresholds.csv", index=False)
        (out_path / "nisq_noise_sweep.partial.csv").unlink(missing_ok=True)
        _plot_nisq(sweep, out_path / "nisq_success.png")
    return {"resources": resources, "sweep": sweep, "thresholds": thresholds}


def _plot_nisq(sweep: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    styles = {
        "base-v1 generation": ("#8c564b", "-", "o"),
        "lean generation": ("#1f77b4", "-", "s"),
        "keyed embedding": ("#2ca02c", "-", "^"),
        "keyed blind verification": ("#d62728", "-", "D"),
        "shallow generation": ("#9467bd", "-", "*"),
        "shallow keyed embedding": ("#e377c2", "-", "P"),
        "shallow blind verification": ("#17becf", "-", "X"),
        "base-v1 extraction": ("#8c564b", "--", "o"),
        "lean extraction": ("#1f77b4", "--", "s"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, topo in zip(axes, ("all-to-all", "heavy-hex"), strict=True):
        sub = sweep[sweep.topology == topo]
        for name, (color, ls, mk) in styles.items():
            s = sub[sub.circuit == name].sort_values("p2")
            if s.empty:
                continue
            ax.errorbar(s.p2, s.success, yerr=s.stderr, color=color, ls=ls, marker=mk, ms=4, capsize=2, label=name)
            if "measured" in s and (~s.measured.astype(bool)).any():
                u = s[~s.measured.astype(bool)]
                ax.plot(u.p2, u.success, ls="none", marker=mk, ms=5, mfc="white", mec=color)
        ax.set_xscale("log")
        ax.axhline(0.99, color="grey", lw=0.8, ls=":")
        ax.axvspan(1e-3, 1e-2, color="orange", alpha=0.08, label="two-qubit error of today's NISQ devices" if topo == "all-to-all" else None)
        ax.set_xlabel("two-qubit depolarising error p2 (single-qubit p1 = p2/10)")
        ax.set_title(f"one 2x2 block, {topo} connectivity")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("P[output exactly right]")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Attack-classifier benchmark
# --------------------------------------------------------------------------- #
def classifier_study(samples_per_class: int = 500, seed: int = 42, images: list[str] | None = None, unseen_per_attack: int = 100, pixel_sizes=(64, 256), out_dir: Path | None = None, verbose: bool = True) -> dict:
    from qwm.classifier.benchmark import (
        RF_NAME,
        benchmark_splits,
        build_benchmark_data,
        compare_models,
        cover_disjoint_folds,
        open_set_evaluation,
        top_features,
        unseen_attack_samples,
    )
    from qwm.classifier.train import make_classifier

    covers = [load_image(n, 256) for n in (images or default_image_set())]
    if verbose:
        print(f"building {samples_per_class * 9} attacked images from {len(covers)} covers ...")
    data = build_benchmark_data(covers, samples_per_class, 256, seed, pixel_sizes=pixel_sizes, include_v2_descriptors=True, verbose=verbose)
    splits = benchmark_splits(data.y, data.groups, seed)
    feature_sets = {"descriptors": None, "pixels64": [RF_NAME, "Logistic regression", "SVM (RBF)"], "pixels256": [RF_NAME]}
    from qwm.classifier.benchmark import candidate_models

    feature_sets["descriptors"] = list(candidate_models(seed))
    rows = compare_models(data, splits, {k: v for k, v in feature_sets.items() if k in data.features}, seed, verbose)
    tr, te = splits["random"]
    Xd = data.features["descriptors"]
    rf = make_classifier(seed).fit(Xd[tr], data.y[tr])
    Xu, nu = unseen_attack_samples(covers, unseen_per_attack, 256, seed + 1)
    open_set = open_set_evaluation(rf, Xd[te], data.y[te], Xu, nu)
    ctr, cte = splits["cover_disjoint"]
    rf_g = make_classifier(seed).fit(Xd[ctr], data.y[ctr])
    open_set_g = open_set_evaluation(rf_g, Xd[cte], data.y[cte], Xu, nu)
    # The same two gates on the 162-d descriptors_v2, because item 5 of
    # docs/IMPROVEMENTS.md claimed an open-set gain from those 25 extra
    # coordinates and no command in the repo produced it - the figures it quoted
    # reproduce under neither feature set nor either split.  Measured here so
    # the claim is backed by a committed artefact or corrected.
    # build_benchmark_data is called with include_v2_descriptors=True above, so
    # this matrix is always present; it is read through data.features rather than
    # recomputed so the two stay in step if that default ever changes.
    disjoint_folds: dict[str, list[dict]] = {}
    X2 = data.features["descriptors_v2"]
    Xu2, nu2 = unseen_attack_samples(covers, unseen_per_attack, 256, seed + 1, feature_kind="descriptors_v2")
    open_set_v2 = open_set_evaluation(make_classifier(seed).fit(X2[tr], data.y[tr]), X2[te], data.y[te], Xu2, nu2)
    open_set_g_v2 = open_set_evaluation(make_classifier(seed).fit(X2[ctr], data.y[ctr]), X2[cte], data.y[cte], Xu2, nu2)
    # ``benchmark_splits`` hands back ONE cover-disjoint fold, and that fold
    # is not representative: on the published corpus it is the only one of
    # the five where the 162-d vector flags *fewer* unknowns than the 137-d
    # one, so a conclusion drawn from it alone inverts the comparison.  All
    # five are measured and the mean is what the write-ups quote.
    for kind, Xk, Xuk, nuk in (("descriptors", Xd, Xu, nu), ("descriptors_v2", X2, Xu2, nu2)):
        for i, (ftr, fte) in enumerate(cover_disjoint_folds(data.y, data.groups, seed)):
            r = open_set_evaluation(make_classifier(seed).fit(Xk[ftr], data.y[ftr]), Xk[fte], data.y[fte], Xuk, nuk)
            disjoint_folds.setdefault(kind, []).append({"fold": i, "auroc": r["auroc"], "unseen_rejected": r["unseen_rejected"], "known_accuracy": r["known_accuracy"]})
    # One authoritative mean and spread, written out rather than left for each
    # reader to recompute.  ``ddof=1`` because every other ``±`` this project
    # publishes is the sample standard deviation, and mixing the two put a
    # population std next to sample stds in the same table.
    disjoint_summary = {
        kind: {
            f"{key}_{stat}": float(np.mean([r[key] for r in rs]) if stat == "mean" else np.std([r[key] for r in rs], ddof=1))
            for key in ("auroc", "unseen_rejected", "known_accuracy")
            for stat in ("mean", "std")
        }
        for kind, rs in disjoint_folds.items()
    }
    if verbose:
        print(f"  open-set 137-d: AUROC {open_set['auroc']:.4f} random / {open_set_g['auroc']:.4f} cover-disjoint (fold 0)")
        print(f"  open-set 162-d: AUROC {open_set_v2['auroc']:.4f} random / {open_set_g_v2['auroc']:.4f} cover-disjoint (fold 0)")
        print(f"    flagged unknown: {open_set['unseen_rejected']:.4f} -> {open_set_v2['unseen_rejected']:.4f} (random)")
        for kind in ("descriptors", "descriptors_v2"):
            d = disjoint_summary[kind]
            print(
                f"    all 5 cover-disjoint folds, {kind:14s}: "
                f"AUROC {d['auroc_mean']:.4f}+-{d['auroc_std']:.4f}  "
                f"flagged {d['unseen_rejected_mean']:.4f}+-{d['unseen_rejected_std']:.4f}"
            )
        v1 = disjoint_folds["descriptors"]
        v2 = disjoint_folds["descriptors_v2"]
        more = sum(b["unseen_rejected"] > a["unseen_rejected"] for a, b in zip(v1, v2, strict=True))
        inverted = sorted(i for i, (x, y) in enumerate(zip(v1, v2, strict=True)) if y["unseen_rejected"] <= x["unseen_rejected"])
        note = f"fold(s) {inverted} invert it" if inverted else "no fold inverts it"
        print(f"    162-d flags more unknowns in {more}/5 cover-disjoint folds ({note}; benchmark_splits returns fold 0)")
    importances = top_features(rf, k=15)
    out = {
        "models": pd.DataFrame(rows),
        "open_set": open_set,
        "open_set_cover_disjoint": open_set_g,
        "open_set_v2": open_set_v2,
        "open_set_cover_disjoint_v2": open_set_g_v2,
        "open_set_cover_disjoint_all_folds": disjoint_folds or None,
        "open_set_cover_disjoint_fold_summary": disjoint_summary or None,
        "top_features": importances,
        "n_samples": int(len(data.y)),
        "n_covers": data.n_covers,
        "test_covers_disjoint": sorted(int(c) for c in set(data.groups[cte])),
        "build_time_s": data.build_time_s,
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out["models"].to_csv(out_dir / "benchmark_models.csv", index=False)
        pd.DataFrame(open_set["per_attack"]).to_csv(out_dir / "open_set_per_attack.csv", index=False)
        summary = {k: v for k, v in out.items() if k not in ("models",)}
        (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        _plot_benchmark(out["models"], open_set, importances, out_dir / "benchmark.png")
    return out


def _plot_benchmark(models: pd.DataFrame, open_set: dict, importances, path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    d = models[models.features == "descriptors"]
    names = list(dict.fromkeys(d.model))
    x = np.arange(len(names))
    for off, (proto, color) in zip((-0.2, 0.2), (("random", "#4c72b0"), ("cover_disjoint", "#dd8452")), strict=True):
        vals = [float(d[(d.model == n) & (d.protocol == proto)].accuracy.iloc[0]) for n in names]
        axes[0].bar(x + off, vals, 0.4, color=color, label="random split" if proto == "random" else "unseen covers")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_ylabel("test accuracy")
    axes[0].set_title("attack classification, 137-d descriptors")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[0].grid(axis="y", alpha=0.3)
    pa = pd.DataFrame(open_set["per_attack"])
    axes[1].barh(pa.attack, pa.rejected_as_unknown, color="#55a868")
    axes[1].set_xlim(0, 1)
    axes[1].set_title(f"unseen attacks flagged 'unknown'\n(threshold keeps 95% of known; AUROC {open_set['auroc']:.2f})", fontsize=10)
    for i, (r, c) in enumerate(zip(pa.rejected_as_unknown, pa.most_often_called, strict=True)):
        axes[1].text(min(r + 0.02, 0.5), i, f"else -> {c}".replace("_", " "), va="center", fontsize=7)
    names_i = [n for n, _ in importances][::-1]
    vals_i = [v for _, v in importances][::-1]
    axes[2].barh(names_i, vals_i, color="#8172b2")
    axes[2].set_title("top-15 descriptor importances (Random Forest)", fontsize=10)
    axes[2].tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=115)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Consistency checks of reported numbers
# --------------------------------------------------------------------------- #
def paper_check_study(out_dir: Path | None = None) -> dict:
    from qwm.paper_checks import check_table9, psnr_bounds_2bpp

    table9 = check_table9()
    bounds = psnr_bounds_2bpp()
    out = {"table9": table9, "violations": sum(not r["consistent"] for r in table9), "psnr_bounds": bounds}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "paper_checks.json").write_text(json.dumps(out, indent=2))
        pd.DataFrame(table9).to_csv(out_dir / "table9_check.csv", index=False)
        pd.DataFrame(bounds).to_csv(out_dir / "psnr_bounds.csv", index=False)
    return out


def thermal_nisq_study(
    t1_values=(300e-6, 1000e-6),
    p2: float = 5e-4,
    shots: int = 500,
    seed: int = 7,
    out_dir: Path | None = None,
) -> pd.DataFrame:
    """Compare lean vs shallow CLA circuits under ALAP-scheduled T1/T2 + idle decoherence."""
    from qwm.nisq import block_tasks, compile_logical, gate_counts, thermal_success_probability

    tasks = [t for t in block_tasks(include_shallow=True) if t.family in ("lean", "keyed", "shallow")]
    rows = []
    for t in tasks:
        compiled = compile_logical(t)
        gc = gate_counts(compiled)
        for t1 in t1_values:
            t2 = 0.65 * t1
            res = thermal_success_probability(compiled, t.expected_key, t1=t1, t2=t2, p2=p2, shots=shots, seed=seed)
            rows.append(
                {
                    "circuit": t.name,
                    "family": t.family,
                    "stage": t.stage,
                    "qubits": t.circuit.num_qubits,
                    "two_qubit_gates": gc["two_qubit_gates"],
                    "depth": gc["depth"],
                    "t1_us": res["t1_us"],
                    "t2_us": res["t2_us"],
                    "p2": p2,
                    "duration_us": res["duration_us"],
                    "total_idle_us": res["total_idle_us"],
                    "success": res["success"],
                    "bit_error_rate": res["bit_error_rate"],
                }
            )
    df = pd.DataFrame(rows)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "nisq_thermal.csv", index=False)
    return df


# --------------------------------------------------------------------------- #
# Open-set attack detection (v3.7)
# --------------------------------------------------------------------------- #
def open_set_study(
    per_class: int = 12,
    per_surrogate: int = 6,
    per_unknown: int = 6,
    size: int = 256,
    covers: list[str] | None = None,
    n_covers: int | None = None,
    keep: float = 0.95,
    fpr: float = 0.05,
    seed: int = 42,
    n_jobs: int | None = -1,
    ablation: bool = True,
    coverage: bool = True,
    out_dir: Path | None = None,
    verbose: bool = True,
) -> dict:
    """Cover-honest open-set evaluation: three disjoint cover groups, five folds.

    Every number here is measured on covers the model never saw, with the
    threshold set on a *third* group of covers that neither trained it nor
    scored it.  The published arm (``maxprob_v2``) is re-run under the same
    protocol rather than quoted from the old one, so the comparison is paired.
    """
    from qwm.classifier.conditioned import CONTENT_COORDS, DISTORTION_COORDS, N_DISTORTION
    from qwm.classifier.openset_eval import (
        KNOWN,
        build_open_set_data,
        cluster_bootstrap,
        cover_similarity,
        coverage_matrix,
        default_cover_names,
        drop_cover_control,
        eta_squared_by_cover,
        eta_squared_chance_floor,
        fusion_ablation,
        run_open_set_study,
        spearman_rho,
        view_ablation,
    )
    from qwm.classifier.surrogates import surrogate_overlap

    names = covers if covers is not None else default_cover_names()
    if n_covers is not None:
        names = names[:n_covers]
    if verbose:
        print(f"building the open-set corpus from {len(names)} covers at {size} px ...")
    data = build_open_set_data(
        names,
        per_class=per_class,
        per_surrogate=per_surrogate,
        per_unknown=per_unknown,
        size=size,
        seed=seed,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    if verbose:
        print(f"  {data.counts['images']} images in {data.build_time_s:.1f} s")
    study = run_open_set_study(data, keep=keep, fpr=fpr, seed=seed, verbose=verbose)

    per_fold = pd.DataFrame(study["per_fold"])
    per_family = pd.DataFrame(study["per_family"])
    false_flags = pd.DataFrame(study["false_flags"])
    methods = study["methods"]
    comparisons = [
        cluster_bootstrap(study["per_fold"], a, "maxprob_v2", key=key)
        for a in methods
        if a != "maxprob_v2"
        # flagged_at_tau too: the oracle column must never be the only one compared
        for key in ("auroc", "tpr_at_fpr", "flagged_at_tau")
    ]

    known = data.mask(KNOWN)
    v2 = data.features["descriptors_v2"][known]
    cond = data.features["conditioned"][known]
    y, groups = data.y[known], data.groups[known]
    blocks = {
        "v2_content_110": v2[:, list(CONTENT_COORDS)],
        "v2_distortion_52": v2[:, list(DISTORTION_COORDS)],
        "v2_all_162": v2,
        "conditioned_keep_52": cond[:, :N_DISTORTION],
        "conditioned_ratio_52": cond[:, N_DISTORTION : 2 * N_DISTORTION],
        "conditioned_grids_128": cond[:, 2 * N_DISTORTION :],
        "conditioned_all_232": cond,
    }
    eta = {name: eta_squared_by_cover(block, y, groups) for name, block in blocks.items()}
    # The uncorrected eta^2 is biased upward, and at these counts the bias is not
    # small, so publish what the statistic returns when cover identity is noise.
    eta_floor = {name: eta_squared_chance_floor(block, y, groups, seed=seed) for name, block in blocks.items()}
    if verbose:
        print("cover identity (eta^2, share of within-class variance, against its chance floor):")
        for name, value in eta.items():
            print(f"  {name:24s} {value:.3f}   (chance floor {eta_floor[name]:.3f})")

    twins = cover_similarity(list(data.cover_names), size)
    if verbose and twins:
        print(f"\n  most correlated cover pair: {twins[0]['a']} / {twins[0]['b']}  r = {twins[0]['pearson_r']:+.3f}")
        print(f"  next                      : {twins[1]['a']} / {twins[1]['b']}  r = {twins[1]['pearson_r']:+.3f}")

    # "Dropping the twin moves the headline no more than dropping an ordinary
    # cover" needs a reference distribution, not one arbitrary control: earlier
    # this compared the twin against a single cover picked by a fixed index,
    # which happened to be among the most disruptive of the 26, and quoted only
    # two of the three headline metrics.  Every cover is dropped in turn now, and
    # the twin's rank in that distribution is reported on all three.
    control = []
    twin_rank: dict = {}
    if ablation and twins and len(data.cover_names) > 6:
        pair = {twins[0]["a"], twins[0]["b"]} & set(data.cover_names)
        if pair:
            twin = sorted(pair)[0]
            control = drop_cover_control(data, tuple(data.cover_names), keep=keep, fpr=fpr, seed=seed)
            full = next((r for r in control if r["dropped"] == "none"), None)
            dropped = [r for r in control if r["dropped"] != "none"]
            if full and dropped:
                for key in ("auroc_gain", "tpr_at_fpr_gain", "flagged_at_tau_gain"):
                    shifts = {r["dropped"]: abs(r[key] - full[key]) for r in dropped}
                    twin_shift = shifts.get(twin)
                    if twin_shift is None:
                        continue
                    # Both halves of the pair leave the "ordinary" set.  Keeping
                    # the other half in it would count a near-duplicate cover as
                    # evidence of what ordinary covers do, which is the one thing
                    # this control exists to measure.
                    others = sorted(v for k, v in shifts.items() if k not in pair)
                    twin_rank[key] = {
                        "twin": twin,
                        "twin_shift": round(twin_shift, 4),
                        "other_half": sorted(pair)[1],
                        "other_half_shift": round(shifts[sorted(pair)[1]], 4) if sorted(pair)[1] in shifts else None,
                        "median_other_shift": round(float(np.median(others)), 4),
                        "max_other_shift": round(float(max(others)), 4),
                        "ordinary_covers_moving_it_less": int(sum(1 for v in others if v < twin_shift)),
                        "n_ordinary_covers": len(others),
                    }
            if verbose and twin_rank:
                print(f"\n  dropping each cover in turn and re-running the headline comparison ({len(dropped)} covers):")
                for key, r in twin_rank.items():
                    print(
                        f"    {key.replace('_gain', ''):<14s} the pair ({r['twin']} {r['twin_shift']:.4f}, "
                        f"{r['other_half']} {r['other_half_shift']:.4f}); "
                        f"{r['ordinary_covers_moving_it_less']} of {r['n_ordinary_covers']} ordinary covers shift it less "
                        f"than {r['twin']} does (median {r['median_other_shift']:.4f}, worst {r['max_other_shift']:.4f})"
                    )

    # How close each surrogate gets to each reserved family *in effect*, not by
    # name.  This is the honest limit on "genuinely never-seen".
    overlap = surrogate_overlap(tuple(data.cover_names), size, draws=6, top=96, seed=seed)
    by_reserved: dict[str, dict] = {}
    for row in overlap:
        if row["margin_db"] > by_reserved.get(row["reserved"], {"margin_db": -1e9})["margin_db"]:
            by_reserved[row["reserved"]] = row
    closest = sorted(by_reserved.values(), key=lambda r: -r["margin_db"])
    if verbose and closest:
        print("\n  closest surrogate to each reserved family (per-cover PSNR margin over doing nothing):")
        for row in closest:
            print(
                f"    {row['reserved']:<18s} <- {row['surrogate']:<14s} "
                f"{row['mean_psnr_db']:6.2f} dB vs {row['clean_vs_reserved_db']:6.2f} clean "
                f"(margin {row['margin_db']:+6.2f} dB, worst cover {row['margin_db_worst_cover']:+6.2f})"
            )

    # Does being close to a surrogate predict being caught?  Computed here so the
    # write-up quotes a number the command prints, not one measured by hand once.
    overlap_vs_detection: dict = {}
    if closest and not per_family.empty:
        caught = per_family[per_family["method"] == "background_conditioned"].groupby("family")["tpr_at_fpr"].mean()
        pairs = [(r["reserved"], r["margin_db"], r["margin_db_worst_cover"]) for r in closest if r["reserved"] in caught.index]
        if len(pairs) >= 3:
            fams = [p[0] for p in pairs]
            overlap_vs_detection = {
                "n_families": len(pairs),
                # the range, not the first row's count: a family whose attack
                # was a no-op on some cover is scored on fewer, and publishing
                # the highest-margin row's figure as the study-wide one read as
                # 27 while contrast_stretch was scored on 26
                "n_covers_min": min(r["n_covers"] for r in closest),
                "n_covers_max": max(r["n_covers"] for r in closest),
                "spearman_margin_vs_flagged": round(float(spearman_rho([p[1] for p in pairs], [caught[f] for f in fams])), 3),
                "spearman_worst_cover_vs_flagged": round(float(spearman_rho([p[2] for p in pairs], [caught[f] for f in fams])), 3),
                "families_above_zero_margin": [p[0] for p in pairs if p[1] > 0.0],
                "families_above_zero_on_every_cover": [p[0] for p in pairs if p[2] > 0.0],
            }
            if verbose:
                od = overlap_vs_detection
                print(
                    f"    closeness vs detection: Spearman {od['spearman_margin_vs_flagged']:+.3f} on the mean margin, "
                    f"{od['spearman_worst_cover_vs_flagged']:+.3f} on the worst cover "
                    f"({od['n_families']} families over "
                    + (
                        f"{od['n_covers_max']} covers)"
                        if od["n_covers_min"] == od["n_covers_max"]
                        else f"{od['n_covers_min']}-{od['n_covers_max']} covers, a family whose attack was a no-op on some cover is scored on fewer)"
                    )
                )
                print(
                    f"    {len(od['families_above_zero_on_every_cover'])} of {od['n_families']} families are closer to a "
                    f"surrogate than to doing nothing on *every* cover: {', '.join(od['families_above_zero_on_every_cover']) or 'none'}"
                )

    views = pd.DataFrame(view_ablation(data, keep=keep, fpr=fpr, seed=seed)) if ablation else pd.DataFrame()
    fusions = pd.DataFrame(fusion_ablation(data, keep=keep, fpr=fpr, seed=seed)) if ablation else pd.DataFrame()
    cover_rows = pd.DataFrame(coverage_matrix(data, keep=keep, fpr=fpr, seed=seed, verbose=verbose)) if coverage else pd.DataFrame()

    summary = {
        "protocol": {
            "cover_groups": "fit / calibrate / test, disjoint covers; the threshold never sees a fit or test cover",
            "n_folds": study["n_folds"],
            "keep": keep,
            "fpr_target": fpr,
            "unit_of_independence": "cover fold; the eight reserved families inside a fold share a model, a threshold and a known test set",
            "smallest_reachable_two_sided_p": 2.0 ** (1 - study["n_folds"]),
            "size": size,
            "seed": seed,
        },
        "counts": data.counts,
        "cover_names": list(data.cover_names),
        "most_correlated_cover_pairs": twins,
        "drop_cover_control": control,
        "twin_cover_rank_among_all_drops": twin_rank,
        "closest_surrogate_to_each_reserved_family": closest,
        "surrogate_closeness_vs_detection": overlap_vs_detection,
        "splits": study["splits"],
        "methods": _open_set_method_summary(per_fold),
        "comparisons_vs_maxprob_v2": comparisons,
        "eta_squared_by_cover": eta,
        "eta_squared_chance_floor": eta_floor,
        "per_family_flagged_at_matched_fpr": _open_set_family_summary(per_family),
        "fusion_vs_its_terms": (
            [cluster_bootstrap(fusion_rows, a, "max", key=key) for a in ("background_only", "maxprob_only") for key in ("auroc", "tpr_at_fpr")]
            if (fusion_rows := fusions.to_dict("records"))
            else []
        ),
        "views_vs_the_shipped_one": (
            [cluster_bootstrap(view_rows, a, "conditioned", key=key) for a in ("keep", "keep_ratio", "keep_grid", "ratio_grid") for key in ("auroc", "tpr_at_fpr", "closed_set_accuracy")]
            if (view_rows := [{**r, "method": r["view"]} for r in views.to_dict("records")])
            else []
        ),
        "build_time_s": data.build_time_s,
        "study_time_s": study["study_time_s"],
    }
    out = {
        "per_fold": per_fold,
        "per_family": per_family,
        "false_flags": false_flags,
        "views": views,
        "fusions": fusions,
        "coverage": cover_rows,
        "summary": summary,
        "data": data,
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        per_fold.to_csv(out_dir / "openset_per_fold.csv", index=False)
        per_family.to_csv(out_dir / "openset_per_family.csv", index=False)
        false_flags.to_csv(out_dir / "openset_false_flags.csv", index=False)
        if not views.empty:
            views.to_csv(out_dir / "openset_view_ablation.csv", index=False)
        if not fusions.empty:
            fusions.to_csv(out_dir / "openset_fusion_ablation.csv", index=False)
        if not cover_rows.empty:
            cover_rows.to_csv(out_dir / "openset_coverage_matrix.csv", index=False)
        (out_dir / "openset_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        _plot_open_set(per_fold, per_family, cover_rows, out_dir / "openset.png")
    return out


def _open_set_method_summary(per_fold: pd.DataFrame) -> list[dict]:
    """Mean and spread over folds, with the number of folds stated."""
    rows = []
    for method, group in per_fold.groupby("method", sort=False):
        row = {"method": method, "n_folds": int(len(group))}
        for key in ("auroc", "tpr_at_fpr", "flagged_at_tau", "realised_fpr_at_tau", "closed_set_accuracy", "fpr_at_tpr95"):
            row[f"{key}_mean"] = float(group[key].mean())
            row[f"{key}_std"] = float(group[key].std(ddof=1))
            row[f"{key}_min"] = float(group[key].min())
            row[f"{key}_max"] = float(group[key].max())
        rows.append(row)
    return rows


def _open_set_family_summary(per_family: pd.DataFrame) -> list[dict]:
    rows = []
    if per_family.empty:
        return rows
    for (method, family), group in per_family.groupby(["method", "family"], sort=False):
        rows.append(
            {
                "method": method,
                "family": family,
                "n_folds": int(len(group)),
                "tpr_at_fpr_mean": float(group["tpr_at_fpr"].mean()),
                "tpr_at_fpr_min": float(group["tpr_at_fpr"].min()),
                "tpr_at_fpr_max": float(group["tpr_at_fpr"].max()),
                "auroc_mean": float(group["auroc"].mean()),
                "most_often_called": group["most_often_called"].mode().iloc[0],
            }
        )
    return rows


def _plot_open_set(per_fold: pd.DataFrame, per_family: pd.DataFrame, coverage: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    panels = 3 if not coverage.empty else 2
    fig, axes = plt.subplots(1, panels, figsize=(6.2 * panels, 5.4))
    methods = list(dict.fromkeys(per_fold.method))
    short = [m.replace("_", "\n") for m in methods]
    x = np.arange(len(methods))
    for off, key, color, label in (
        (-0.2, "auroc", "#4c72b0", "unknown-attack AUROC"),
        (0.2, "tpr_at_fpr", "#dd8452", "flagged at a matched 5 % false-flag rate"),
    ):
        mean = [per_fold[per_fold.method == m][key].mean() for m in methods]
        err = [per_fold[per_fold.method == m][key].std(ddof=1) for m in methods]
        axes[0].bar(x + off, mean, 0.4, yerr=err, capsize=3, color=color, label=label)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, fontsize=7)
    axes[0].set_ylim(0, 1)
    axes[0].axhline(0.5, color="grey", lw=0.8, ls=":")
    axes[0].set_title("open-set detection, mean over 5 cover folds\n(bars are the spread between folds, not a confidence interval)", fontsize=9)
    axes[0].legend(fontsize=7, loc="upper left")
    axes[0].grid(axis="y", alpha=0.3)

    if not per_family.empty:
        # Name both arms: picking by list position silently re-points the
        # published figure whenever METHOD_SPECS gains or reorders an entry,
        # and it last pointed at the pruned arm the text says was not kept.
        base, best = "maxprob_v2", "background_conditioned"
        if best not in methods:
            best = methods[-1]
        families = sorted(per_family.family.unique())
        y = np.arange(len(families))
        for off, method, color in ((-0.2, base, "#8172b2"), (0.2, best, "#55a868")):
            vals = [per_family[(per_family.method == method) & (per_family.family == f)].tpr_at_fpr.mean() for f in families]
            axes[1].barh(y + off, vals, 0.4, color=color, label=method)
        axes[1].set_yticks(y)
        axes[1].set_yticklabels([f.replace("_", " ") for f in families], fontsize=8)
        axes[1].set_xlim(0, 1)
        axes[1].set_title("share of each reserved attack flagged 'unknown'\nat a matched 5 % false-flag rate", fontsize=9)
        axes[1].legend(fontsize=7, loc="lower right")
        axes[1].grid(axis="x", alpha=0.3)

    if not coverage.empty:
        dropped = list(dict.fromkeys(coverage.dropped_direction))
        families = sorted(coverage.family.unique())
        grid = np.array([[coverage[(coverage.dropped_direction == d) & (coverage.family == f)].tpr_at_fpr.mean() for f in families] for d in dropped])
        im = axes[2].imshow(grid, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        axes[2].set_xticks(np.arange(len(families)))
        axes[2].set_xticklabels([f.replace("_", "\n") for f in families], fontsize=6)
        axes[2].set_yticks(np.arange(len(dropped)))
        axes[2].set_yticklabels([f"drop {d}" for d in dropped], fontsize=8)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                axes[2].text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if grid[i, j] < 0.6 else "black")
        axes[2].set_title("what the background pool is actually covering\n(flagged share with one surrogate direction removed)", fontsize=9)
        fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=115)
    plt.close(fig)
