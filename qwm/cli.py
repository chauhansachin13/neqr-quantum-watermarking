"""Command-line interface: ``qwm <command> [options]``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from qwm.version import __version__

DEFAULT_OUT = Path("results")


def _images_arg(value: str | None, offline: bool = False) -> list[str]:
    from qwm.data import default_image_set

    if value:
        return [v.strip() for v in value.split(",") if v.strip()]
    return default_image_set(offline)


# --------------------------------------------------------------------------- #
def cmd_demo(args) -> int:
    from qwm.circuits import (
        WatermarkEmbeddingCircuit,
        WatermarkExtractionCircuit,
        WatermarkGenerationCircuit,
    )
    from qwm.watermark import block_trace, embed_pixel_trace, extract_pixel_trace

    block = np.array(json.loads(args.block)).reshape(2, 2)
    print(f"cover block |C> =\n{block}\n")
    trace = block_trace(block)
    print("Step 1-3  watermark generation (classical reference)")
    print(f"  PPB per pixel      : {trace['ppb']}")
    print(f"  block sum / AA     : {trace['sum']} / {trace['aa']}  (AA bits s0..s7 = {trace['aa_bits']})")
    print(f"  watermark Wb0..Wb7 : {trace['watermark']}\n")

    gen = WatermarkGenerationCircuit(block)
    g = gen.run()
    print(f"Qiskit generation circuit ({gen.circuit.num_qubits} qubits): PPB={g['ppb']} AA={g['aa']} Wb={g['watermark']}")
    emb = WatermarkEmbeddingCircuit(block, g["watermark"])
    e = emb.run()
    print(f"Qiskit embedding circuit  ({emb.circuit.num_qubits} qubits): |W> = {e['watermarked_pixels']}")
    ext = WatermarkExtractionCircuit(e["watermarked_block"], g["watermark"])
    x = ext.run()
    print(f"Qiskit extraction circuit ({ext.circuit.num_qubits} qubits): raw LSBs={x['raw_bits']} extracted Wb={x['extracted_bits']}\n")

    print("Step-wise embedding of the first pixel (Table 3):")
    for step in embed_pixel_trace(int(block[0, 0]), g["watermark"][0], g["watermark"][1])["steps"]:
        print(f"  bit {step['bit']}: RPA{step['rpa_inputs']} -> {step['rpa_result']}, XOR -> {step['xor_result']}, QE equal={step['qe_equal']}, Pauli-X={step['pauli_x_applied']}, embedded bit={step['embedded_bit']}")
    print("Step-wise extraction of the first watermarked pixel (Table 4):")
    for step in extract_pixel_trace(e["watermarked_pixels"][0], g["watermark"][:2])["steps"]:
        print(f"  bit {step['bit']}: XOR -> {step['xor_result']}, RPS -> {step['rps_result']}, QE equal={step['qe_equal']}, Pauli-X={step['pauli_x_applied']}, extracted bit={step['extracted_bit']}")

    from qwm.circuits import ShallowGenerationCircuit, run_neqr_ppb_superposition
    from qwm.circuits.lean import LeanGenerationCircuit

    unit = emb.verify_unitary_inverse()
    lg = LeanGenerationCircuit(block)
    sg = ShallowGenerationCircuit(block)
    sup = run_neqr_ppb_superposition(block.astype(np.uint8))
    print(f"\nPaper Eq.(12)-(16) unitary inverse U^dagger|W>=|C>(x)|Wb>: exact={unit['exact_unitary_inverse']}")
    print(f"v2 Lean generation    ({lg.circuit.num_qubits} qubits): Wb={lg.run()['watermark']} clean={lg.run()['ancillas_clean']}")
    print(f"v3 Shallow CLA gen    ({sg.circuit.num_qubits} qubits): Wb={sg.run()['watermark']} clean={sg.run()['ancillas_clean']}")
    print(f"v3 NEQR superposition ({sup['qubits']} qubits): exact_ppb={sup['exact_match']} uniform={sup['uniform']} ancilla_clean={sup['ancilla_clean_prob']:.6f}")
    return 0


KEYED_MODES = ("keyed", "keyed-opt", "recovery", "recovery-dual", "semifragile")


#: block side of each keyed scheme, used for the tamper overlay
KEYED_BLOCK = {"keyed": 2, "keyed-opt": 2, "recovery": 4, "recovery-dual": 8, "semifragile": 8}


def _keyed_scheme(mode: str, key: str | None, nonce: str, args=None):
    from qwm.secure import (
        DualPartnerSelfRecoveringWatermark,
        SecureWatermark,
        SelfRecoveringWatermark,
    )

    if not key:
        raise SystemExit(f"--key is required for --mode {mode}")
    if mode == "keyed":
        return SecureWatermark(key, nonce)
    if mode == "keyed-opt":
        return SecureWatermark(key, nonce, optimize=True)
    if mode == "recovery":
        return SelfRecoveringWatermark(key, nonce)
    if mode == "semifragile":
        from qwm.robust import SemiFragileWatermark

        return SemiFragileWatermark(
            key,
            nonce,
            bits_per_block=getattr(args, "bits_per_block", 4) or 4,
            delta=getattr(args, "delta", None),
            design_quality=getattr(args, "design_quality", 90) or 90,
        )
    # recovery-dual only: an image protected before v3.5.0 keeps its backup copies in
    # different blocks, so repairing it needs --layout random
    return DualPartnerSelfRecoveringWatermark(key, nonce, layout=getattr(args, "layout", "spread") or "spread")


def cmd_embed(args) -> int:
    from qwm.data import load_image_preserve, save_image
    from qwm.metrics.image import quality_report
    from qwm.watermark import embed_image

    is_file = Path(args.image).exists()
    size = None if (args.size == 0 or (args.size is None and is_file)) else (args.size or 256)
    cover = load_image_preserve(args.image, size=size, allow_color=(args.mode in KEYED_MODES))
    if args.mode in KEYED_MODES:
        watermarked, wb = _keyed_scheme(args.mode, args.key, args.nonce, args).embed(cover), None
    else:
        watermarked, wb = embed_image(cover, mode=args.mode)
    out = save_image(watermarked, args.output)
    q = quality_report(cover, watermarked)
    print(f"watermarked image written to {out}  (shape={cover.shape}, PSNR {q['psnr']:.2f} dB, SSIM {q['ssim']:.4f}, mode={args.mode})")
    if args.save_watermark and wb is not None:
        np.save(args.save_watermark, wb)
        print(f"watermark bits saved to {args.save_watermark} shape={wb.shape}")
    elif args.mode not in KEYED_MODES and not args.save_watermark:
        print("tip: pass --save-watermark wb.npy to verify later, or use --mode keyed-opt / recovery-dual for blind verification")
    elif args.mode in KEYED_MODES:
        print("blind scheme: verification needs only the key and nonce (no reference bits)")
        if args.mode == "semifragile":
            print("semi-fragile: an innocent JPEG save above the design quality still verifies; a local edit does not")
    return 0


def cmd_verify(args) -> int:
    from qwm.data import load_image_preserve, save_image
    from qwm.tamper import mark_blocks as _overlay
    from qwm.watermark import extract_image, tamper_map

    is_keyed = args.mode in KEYED_MODES
    img = load_image_preserve(args.image, size=None, allow_color=is_keyed)
    if not is_keyed:
        if not args.reference:
            raise SystemExit(f"--reference <wb.npy> is required when verifying --mode {args.mode} (or use --mode keyed / recovery)")
        ref = np.load(args.reference)
        raw, _ = extract_image(img, ref)
        tamper = tamper_map(raw, ref)
        block = 2
        res = None
    else:
        scheme = _keyed_scheme(args.mode, args.key, args.nonce, args)
        if args.mode in ("keyed", "keyed-opt", "semifragile"):
            res = scheme.verify(img)
            tamper, block = res.tamper_map, KEYED_BLOCK[args.mode]
        elif args.mode == "recovery":
            res = scheme.recover(img)
            tamper, block = res.tamper_map, 4
        else:
            res = scheme.recover(img)
            tamper, block = res.tamper_map, 8
    n_bad, n = int(tamper.sum()), int(tamper.size)
    verdict = "AUTHENTIC" if n_bad == 0 else f"TAMPERED: {n_bad} of {n} blocks ({100 * n_bad / n:.2f} %) failed"
    print(f"{args.image}: {verdict}")
    if args.overlay:
        import cv2

        Path(args.overlay).parent.mkdir(parents=True, exist_ok=True)
        vis = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        cv2.imwrite(str(args.overlay), cv2.cvtColor(_overlay(vis, tamper, block), cv2.COLOR_RGB2BGR))
        print(f"tamper map written to {args.overlay}")
    if res is not None and args.mode in ("recovery", "recovery-dual") and n_bad and args.recovered:
        save_image(res.recovered, args.recovered)
        print(f"repaired image written to {args.recovered} ({100 * res.restored_fraction:.1f} % of failed blocks rebuilt from recovery codes)")
    return 0 if n_bad == 0 else 2


def cmd_extract(args) -> int:
    from qwm.data import load_image
    from qwm.watermark import (
        bit_error_rate,
        extract_image,
        normalized_correlation,
        tamper_map,
        watermark_to_image,
    )

    img = load_image(args.image, None)
    ref = np.load(args.reference) if args.reference else None
    raw, corrected = extract_image(img, ref)
    print(f"extracted {raw.shape[0]}x{raw.shape[1]} blocks x 8 bits")
    if ref is not None:
        print(f"BER (raw vs reference) = {bit_error_rate(raw, ref):.4f}, NC = {normalized_correlation(raw, ref):.4f}, tampered blocks = {int(tamper_map(raw, ref).sum())}")
    if args.output:
        from qwm.data import save_image

        save_image(watermark_to_image(raw), args.output)
        print(f"raw watermark bit-planes written to {args.output}")
    if args.save_bits:
        np.save(args.save_bits, raw)
    return 0


def cmd_evaluate(args) -> int:
    from qwm.experiments import imperceptibility

    df = imperceptibility(_images_arg(args.images, args.offline), size=args.size, out_dir=args.out)
    with_cols = ["image", "mode", "mse", "psnr_db", "ssim", "ssim_global", "ber_raw", "embed_time_s", "extract_time_s"]
    print(df[with_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


def cmd_attacks(args) -> int:
    from qwm.experiments import robustness

    df = robustness(_images_arg(args.images, args.offline), mode=args.mode, size=args.size, out_dir=args.out)
    summary = df.groupby(["attack", "params"], sort=False)[["psnr_db", "ssim", "ber", "nc"]].mean().reset_index()
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


def cmd_quantum(args) -> int:
    from qwm.experiments import quantum_noise

    df = quantum_noise(_images_arg(args.images, args.offline), mode=args.mode, size=args.size, max_blocks=args.max_blocks, out_dir=args.out)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


def cmd_classify(args) -> int:
    from qwm.experiments import attack_classification

    if args.quick:
        args.samples_per_class = min(args.samples_per_class, 40)
        args.feature_size = min(args.feature_size or args.size, 64)
    summary = attack_classification(
        samples_per_class=args.samples_per_class,
        size=args.size,
        feature_size=args.feature_size,
        mode=args.mode,
        seed=args.seed,
        folds=args.folds,
        images=_images_arg(args.images, args.offline) if args.images or args.offline else None,
        out_dir=args.out,
        features=args.features,
        params=args.params,
    )
    r = summary["result"]
    print(f"\ntest accuracy {100 * r['accuracy']:.2f}% ({r['correct']}/{r['total']}), precision {100 * r['precision']:.2f}%, recall {100 * r['recall']:.2f}%, F1 {100 * r['f1']:.2f}%")
    lo, hi = r["confidence_interval_wald"]
    print(f"95% CI (Wald) {100 * lo:.2f}% - {100 * hi:.2f}%; binomial test vs chance ({100 * r['chance_level']:.2f}%): p = {r['binomial_p_value']:.2e}")
    if r["cv_scores"]:
        print(f"{len(r['cv_scores'])}-fold CV accuracy: {100 * np.mean(r['cv_scores']):.2f}% +/- {100 * np.std(r['cv_scores']):.2f}%")
    return 0


def cmd_resources(args) -> int:
    from qwm.experiments import resource_analysis

    data = resource_analysis(args.n, out_dir=args.out)
    rep = data["reported"]
    print(f"Reported (n={args.n}): qubits per module {rep['module_qubits']}; gate complexity {rep['module_gate_complexity']}")
    print(f"  generation {rep['watermark_generation']}\n  embedding  {rep['embedding']}\n  extraction {rep['extraction']}")
    print("Measured (v1 module-faithful block circuits):")
    for name, m in data["measured_block_circuits"].items():
        print(f"  {name:22s} qubits={m['qubits']:4d} (data {m['data_qubits']}, ancilla {m['ancilla_qubits']}) gates={m['reversible_gates']} depth={m['reversible_depth']} CNOT-level: {m['cnot_count']} CNOT, depth {m['cnot_level_depth']}")
    print("Comparison across circuit generations (2x2 block):")
    for row in data["measured_all_families"]:
        print(f"  {row['circuit']:26s} [{row['family']:10s}] qubits={row['qubits']:3d}  CNOT={row['cnot_count']:4d}  depth={row['cnot_level_depth']:4d}")
    print("Preparation complexity:", data["preparation_complexity"])
    return 0


def cmd_run(args) -> int:
    """Single-command guided tour of the paper + v2/v3 extensions."""
    import pandas as pd

    from qwm.data import DATA_DIR, load_image
    from qwm.metrics.image import psnr, quality_report
    from qwm.paper_checks import check_table9
    from qwm.resources import measure_all_families
    from qwm.secure import (
        DualPartnerSelfRecoveringWatermark,
        SecureWatermark,
        SelfRecoveringWatermark,
    )
    from qwm.tamper import apply_manipulation
    from qwm.watermark import embed_image

    default_img = "airplane" if (DATA_DIR / "airplane.png").exists() else "rocket"
    image_name = (getattr(args, "image_opt", None) or getattr(args, "image", None) or default_img).strip() or default_img

    print("=== 1/4 Worked Block (Sec. 3 / Fig. 6, 12, 13, 14) ===")
    cmd_demo(argparse.Namespace(block="[[50,60],[48,32]]"))

    print(f"\n=== 2/4 Imperceptibility & Self-Recovery on {image_name!r} ({args.size}x{args.size}) ===")
    img = load_image(image_name, args.size)
    rows = []
    for name, wm_img in [
        ("paper (v1)", embed_image(img, mode="paper")[0]),
        ("lsb (v1)", embed_image(img, mode="lsb")[0]),
        ("opap (v3)", embed_image(img, mode="opap")[0]),
        ("keyed (v2)", SecureWatermark("demo", "run").embed(img)),
        ("keyed-opt (v3)", SecureWatermark("demo", "run", optimize=True).embed(img)),
        ("recovery-4x4 (v2)", SelfRecoveringWatermark("demo", "run").embed(img)),
        ("recovery-dual (v3)", DualPartnerSelfRecoveringWatermark("demo", "run").embed(img)),
    ]:
        q = quality_report(img, wm_img)
        rows.append({"scheme": name, "psnr_db": q["psnr"], "ssim": q["ssim"], "mse": q["mse"]})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    du = DualPartnerSelfRecoveringWatermark("demo", "run")
    wm_d = du.embed(img)
    attacked, changed = apply_manipulation("blackout", wm_d, np.random.default_rng(7), img, fraction=0.25)
    rec = du.recover(attacked)
    print(
        f"Dual-partner 8x8 recovery (25% blackout): edited region {psnr(img[changed], attacked[changed]):.2f} dB "
        f"-> {psnr(img[changed], rec.recovered[changed]):.2f} dB ({100 * rec.restored_fraction:.1f}% restored from codes)"
    )

    print("\n=== 3/4 Quantum Circuit Families & NEQR Superposition ===")
    print(pd.DataFrame(measure_all_families()).to_string(index=False))
    cmd_superposition(argparse.Namespace(image=image_name, key="run-key", shots=128))

    print("\n=== 4/4 Paper Table 9 Consistency ===")
    t9 = check_table9()
    print(f"Verified {len(t9)} rows: {sum(not r['consistent'] for r in t9)} violate Fuchs-van de Graaf bounds.")
    return 0


def cmd_draw(args) -> int:
    from qwm.experiments import draw_circuits

    for p in draw_circuits(args.out):
        print(f"wrote {p}")
    return 0


def cmd_tamper_study(args) -> int:
    from qwm.studies import tamper_study

    out = tamper_study(_images_arg(args.images, args.offline), fraction=args.fraction, repeats=args.repeats, out_dir=args.out)
    piv = out["summary"].pivot(index="manipulation", columns="scheme", values="tpr")
    print("block-level detection rate (TPR); false-positive rate is 0 for every scheme on untouched blocks:")
    print(piv.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nself-recovery (PSNR in the edited region, dB):")
    print(out["recovery"][["manipulation", "psnr_attacked_region", "psnr_recovered_region", "restored_fraction"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    return 0


def cmd_nisq(args) -> int:
    from qwm.studies import DEFAULT_P2, nisq_study, thermal_nisq_study

    p_values = [float(v) for v in args.p2.split(",")] if args.p2 else DEFAULT_P2
    out = nisq_study(
        p_values,
        shots=args.shots,
        out_dir=args.out,
        verbose=True,
        workers=args.workers,
        include_shallow=getattr(args, "shallow", False),
    )
    print(out["resources"].to_string(index=False))
    print(out["thresholds"].to_string(index=False))
    if getattr(args, "thermal", False):
        df_th = thermal_nisq_study(shots=min(args.shots, 500), out_dir=args.out)
        print("\nT1/T2 ALAP thermal relaxation comparison:")
        print(df_th.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


def cmd_superposition(args) -> int:
    from qwm.circuits.superposition import (
        block_neqr_blind_verify,
        run_block_neqr_superposition,
        run_grover_tamper_search,
        run_neqr_ppb_superposition,
    )
    from qwm.data import load_image
    from qwm.secure import SecureWatermark
    from qwm.watermark.generation import pixel_position_bits

    patch = load_image(args.image, 16)[:4, :4]
    ppb_res = run_neqr_ppb_superposition(patch)
    auth = (patch & 0xFC).copy()
    for r in range(4):
        for c in range(4):
            b0, b1 = pixel_position_bits(int(auth[r, c]))
            auth[r, c] |= b0 | (b1 << 1)
    tampered = auth.copy()
    tampered[2, 1] ^= 0b01
    gr_res = run_grover_tamper_search(tampered)
    blk_res = run_block_neqr_superposition(patch, shots=args.shots)

    sw = SecureWatermark(args.key, "cli-superposition")
    wm = sw.embed(patch)
    wm[2:4, 0:2] ^= 0b11
    bv_res = block_neqr_blind_verify(wm, args.key, "cli-superposition", shots=args.shots)

    print(f"NEQR pixel PPB superposition (4x4, {ppb_res['qubits']}q Statevector): exact={ppb_res['exact_match']}, uniform={ppb_res['uniform']}, ancilla_clean={ppb_res['ancilla_clean_prob']:.6f}")
    print(f"NEQR Grover tamper search ({gr_res['qubits']}q, {gr_res['iterations']} iters): flagged={gr_res['flagged_coords']}, prob_mass={gr_res['tampered_probability_mass']:.4f}, gain={gr_res['amplification_gain']:.2f}x")
    print(f"Block-NEQR generation MPS ({blk_res['qubits']}q, {blk_res['n_blocks']} blocks): accuracy={blk_res['accuracy']:.4f}, all_blocks_seen={blk_res['all_blocks_seen']}")
    print(f"Block-NEQR blind verify MPS ({bv_res['qubits']}q, {bv_res['n_blocks']} blocks): accuracy={bv_res['accuracy']:.4f}, matches_classical={bv_res['matches_classical']}")
    return 0


def cmd_classifier_benchmark(args) -> int:
    from qwm.studies import classifier_study

    sizes = (64,) if args.quick else (64, 256)
    out = classifier_study(samples_per_class=args.samples_per_class, seed=args.seed, unseen_per_attack=args.unseen_per_attack, pixel_sizes=sizes, out_dir=args.out)
    m = out["models"]
    print(m.pivot_table(index=["features", "model"], columns="protocol", values="accuracy").to_string(float_format=lambda v: f"{v:.4f}"))
    o = out["open_set"]
    print(f"open set: {100 * o['unseen_rejected']:.1f} % of unseen-attack images rejected at a threshold keeping {100 * o['known_accepted']:.1f} % of known ones (AUROC {o['auroc']:.3f})")
    return 0


def _unit_interval(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0.0 < value < 1.0:
        raise argparse.ArgumentTypeError(f"{text!r} must be strictly between 0 and 1")
    return value


def _nonzero_int(value: str) -> int:
    """joblib reads 0 as "no workers" and dies inside the pool, so refuse it here."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not an integer") from None
    if number == 0:
        raise argparse.ArgumentTypeError("--jobs cannot be 0; use 1 for one worker or -1 for every core")
    return number


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} must be at least 1")
    return value


def cmd_openset_benchmark(args) -> int:
    from qwm.studies import open_set_study

    out = open_set_study(
        per_class=args.per_class,
        per_surrogate=args.per_surrogate,
        per_unknown=args.per_unknown,
        size=args.size,
        covers=[s.strip() for s in args.images.split(",")] if args.images else None,
        n_covers=args.covers,
        keep=args.keep,
        fpr=args.fpr,
        seed=args.seed,
        n_jobs=args.jobs,
        ablation=not args.no_ablation,
        coverage=not args.no_coverage,
        out_dir=args.out,
        verbose=not args.quiet,
    )
    s = out["summary"]
    c, p = s["counts"], s["protocol"]
    print(
        f"\n{c['images']} images from {c['covers']} covers at {p['size']} px "
        f"({c['known']} known, {c['surrogate']} surrogate, {c['unknown']} reserved-unknown)"
    )
    print(
        f"{p['n_folds']} cover folds; fit / calibrate / test cover groups are disjoint, so the threshold is set on "
        f"covers that neither trained the model nor score it"
    )
    print(f"{'method':32s} {'AUROC':>14s} {'flagged@5%':>14s} {'deployed pair':>20s} {'accuracy':>9s}")
    for m in s["methods"]:
        pair = f"{m['flagged_at_tau_mean']:.3f} @ {m['realised_fpr_at_tau_mean']:.3f}"
        print(
            f"{m['method']:32s} {m['auroc_mean']:.3f}+-{m['auroc_std']:.3f} "
            f"{m['tpr_at_fpr_mean']:>8.3f}+-{m['tpr_at_fpr_std']:.3f} {pair:>20s} {m['closed_set_accuracy_mean']:>9.3f}"
        )
    print("\nagainst the published arm, paired at the cover fold (not at the family - the families share a model):")
    for comp in s["comparisons_vs_maxprob_v2"]:
        print(
            f"  {comp['a']:32s} {comp['key']:10s} {comp['mean_difference']:+.3f} "
            f"({comp['folds_favouring_a']}/{comp['n_folds']} folds favour it, "
            f"exact two-sided p = {comp['exact_two_sided_p']:.4f}) "
            f"folds {', '.join(f'{d:+.3f}' for d in comp['per_fold_difference'])}"
        )
    print(
        f"  with {p['n_folds']} paired folds the smallest two-sided signed-rank p is "
        f"{p['smallest_reachable_two_sided_p']:.4f}, so nothing here reaches 0.05 and nothing claims to."
    )
    if s["fusion_vs_its_terms"]:
        print("\nthe fused unknown score against each of its two terms alone, on the same folds:")
        for comp in s["fusion_vs_its_terms"]:
            print(
                f"  {comp['a']:16s} {comp['key']:10s} {comp['mean_difference']:+.3f} "
                f"({comp['folds_favouring_a']}/{comp['n_folds']} folds favour the term alone, exact two-sided p = {comp['exact_two_sided_p']:.4f})"
            )
    print("\ncover identity carried by the features (eta^2 of within-class variance, lower is better):")
    floors = s.get("eta_squared_chance_floor", {})
    for name, value in s["eta_squared_by_cover"].items():
        floor = floors.get(name)
        tail = f"   (chance floor {floor:.3f})" if floor is not None else ""
        print(f"  {name:24s} {value:.3f}{tail}")
    if not out["coverage"].empty:
        cov = out["coverage"]
        full = cov[cov.dropped_direction == "none"].tpr_at_fpr.mean()
        print(f"\ncoverage: with the whole surrogate pool {full:.3f} of unknowns are flagged at 5 % false flags; dropping one direction:")
        for d in [x for x in dict.fromkeys(cov.dropped_direction) if x != "none"]:
            sub = cov[cov.dropped_direction == d]
            worst = sub.groupby("family").tpr_at_fpr.mean().idxmin()
            print(f"  without {d:10s} -> {sub.tpr_at_fpr.mean():.3f} overall, worst family {worst} at {sub[sub.family == worst].tpr_at_fpr.mean():.3f}")
    if args.out:
        print(f"\nwritten to {args.out}")
    return 0


def cmd_paper_checks(args) -> int:
    from qwm.studies import paper_check_study

    out = paper_check_study(args.out)
    print(f"Table 9: {out['violations']} of {len(out['table9'])} rows violate the Fuchs-van de Graaf inequalities")
    for r in out["table9"]:
        if not r["consistent"]:
            print(f"  {r['image']:9s} F={r['fidelity']:<7g} T={r['trace_distance']:<7g} -> {r['reason']}")
    print("PSNR limits for 2 bits per pixel:")
    for b in out["psnr_bounds"]:
        print(f"  {b['method']:62s} MSE {b['mse']:7.4f}  PSNR {b['psnr_db']:6.2f} dB")
    return 0


def cmd_serve(args) -> int:
    from qwm.web.server import serve

    serve(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def cmd_download(args) -> int:
    from qwm.data import download_standard_images

    for p in download_standard_images():
        print(f"ok {p}")
    return 0


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qwm", description="NEQR-based quantum image watermarking with reversible quantum logic")
    p.add_argument("--version", action="version", version=f"qwm {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("run", help="one-command complete showcase of paper reproduction + v2/v3 enhancements")
    s.add_argument("image", nargs="?", default=None, help="test image (default: airplane when cached, else rocket)")
    s.add_argument("--image", dest="image_opt", default=None, help="test image name or path")
    s.add_argument("--size", type=int, default=128)
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("demo", help="run the worked 2x2 example through the reference code and the Qiskit circuits")
    s.add_argument("--block", default="[[50,60],[48,32]]", help="2x2 block as JSON")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("embed", help="watermark an image (supports color RGB images in keyed/recovery modes)")
    s.add_argument("image", help="image name (lena, baboon, camera, ...) or path")
    s.add_argument("-o", "--output", default="watermarked.png")
    s.add_argument("--mode", choices=("paper", "lsb", "opap") + KEYED_MODES, default="paper", help="paper/lsb/opap = base scheme; keyed*/recovery* = proposed blind schemes; semifragile = survives mild JPEG")
    s.add_argument("--key", help="secret key (keyed / recovery / semifragile modes)")
    s.add_argument("--nonce", default="", help="per-image nonce, e.g. an image ID (keyed / recovery / semifragile modes)")
    s.add_argument("--layout", choices=("spread", "random"), default="spread", help="recovery-dual: where backup copies sit; random reads images protected before v3.5.0")
    _semifragile_options(s)
    s.add_argument("--size", type=int, default=None, help="resize to NxN (default: 256 for named samples, native size for local files; 0=native)")
    s.add_argument("--save-watermark", help="save the generated watermark bits as .npy (base scheme)")
    s.set_defaults(func=cmd_embed)

    s = sub.add_parser("verify", help="verify (and repair) a watermarked image (blind for keyed*/recovery*, or --reference .npy for lsb/opap)")
    s.add_argument("image")
    s.add_argument("--mode", choices=("lsb", "opap") + KEYED_MODES, default="keyed")
    s.add_argument("--key", default=None)
    s.add_argument("--nonce", default="")
    s.add_argument("--layout", choices=("spread", "random"), default="spread", help="recovery-dual: where backup copies sit; random reads images protected before v3.5.0")
    s.add_argument("--reference", help=".npy file with reference watermark bits (for lsb/opap modes)")
    s.add_argument("--overlay", help="write the image with failed blocks highlighted")
    s.add_argument("--recovered", help="recovery mode: write the repaired image")
    _semifragile_options(s)
    s.set_defaults(func=cmd_verify)

    s = sub.add_parser("extract", help="extract the watermark bits from a watermarked image")
    s.add_argument("image")
    s.add_argument("--reference", help=".npy file with the reference watermark bits")
    s.add_argument("-o", "--output", help="write the raw watermark bit-planes as an image")
    s.add_argument("--save-bits", help="save the raw bits as .npy")
    s.set_defaults(func=cmd_extract)

    for name, func, helptext in (
        ("evaluate", cmd_evaluate, "PSNR / SSIM / timing of the watermarking (Tables 5, 12-14)"),
        ("attacks", cmd_attacks, "robustness against image processing attacks (Tables 7, 8, 15)"),
        ("quantum-metrics", cmd_quantum, "fidelity, trace distance and purity under noise channels (Table 9)"),
    ):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("--images", help="comma separated image names/paths")
        s.add_argument("--offline", action="store_true", help="only use images bundled with scikit-image")
        s.add_argument("--size", type=int, default=256)
        s.add_argument("--out", type=Path, default=DEFAULT_OUT)
        if name != "evaluate":
            s.add_argument("--mode", choices=("paper", "lsb"), default="lsb")
        if name == "quantum-metrics":
            s.add_argument("--max-blocks", type=int, default=8, help="blocks sampled per image for the density-matrix evaluation")
        s.set_defaults(func=func)

    s = sub.add_parser("classify", help="train and evaluate the Random Forest attack classifier (Sec. 4.8)")
    s.add_argument("--samples-per-class", type=int, default=500)
    s.add_argument("--size", type=int, default=256)
    s.add_argument("--feature-size", type=int, default=None, help="feature-vector resolution (default: --size)")
    s.add_argument("--mode", choices=("paper", "lsb"), default="lsb")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--folds", type=int, default=5)
    s.add_argument("--images", help="comma separated cover image names")
    s.add_argument("--offline", action="store_true")
    s.add_argument("--features", choices=("pixels", "descriptors", "descriptors_v2"), default="pixels", help="feature representation (pixels = Table 17)")
    s.add_argument("--params", choices=("random", "table7"), default="random", help="attack strengths: randomised or fixed to Table 7")
    s.add_argument("--quick", action="store_true", help="small dataset and 64x64 features for a fast smoke run")
    s.add_argument("--out", type=Path, default=DEFAULT_OUT / "classifier")
    s.set_defaults(func=cmd_classify)

    s = sub.add_parser("resources", help="quantum resource analysis (Sec. 4.9)")
    s.add_argument("--n", type=int, default=8)
    s.add_argument("--out", type=Path, default=DEFAULT_OUT)
    s.set_defaults(func=cmd_resources)

    s = sub.add_parser("draw", help="render the circuits to PNG files")
    s.add_argument("--out", type=Path, default=DEFAULT_OUT / "figures")
    s.set_defaults(func=cmd_draw)

    s = sub.add_parser("tamper-study", help="blind tamper localisation, forgery and self-recovery study (v2)")
    s.add_argument("--images", help="comma separated image names/paths")
    s.add_argument("--offline", action="store_true")
    s.add_argument("--fraction", type=float, default=0.2, help="side of the edited square relative to the image side")
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--out", type=Path, default=DEFAULT_OUT / "tamper")
    s.set_defaults(func=cmd_tamper_study)

    s = sub.add_parser("nisq", help="heavy-hex compilation and noisy Aer simulation of every block circuit (v2/v3)")
    s.add_argument("--p2", help="comma separated two-qubit error rates")
    s.add_argument("--shots", type=int, default=2000)
    s.add_argument("--workers", type=int, default=None, help="parallel worker processes (default: cores - 1)")
    s.add_argument("--shallow", action="store_true", help="include shallow Brent-Kung CLA circuits in the sweep")
    s.add_argument("--thermal", action="store_true", help="also evaluate T1/T2 ALAP-scheduled idle decoherence")
    s.add_argument("--out", type=Path, default=DEFAULT_OUT / "nisq")
    s.set_defaults(func=cmd_nisq)

    s = sub.add_parser("ft", help="surface-code resource estimate: T-counts, code distance, physical qubits and runtime (v3)")
    s.add_argument("--physical-errors", default="1e-3,1e-4,1e-5", type=_error_rate_list, help="comma separated physical error rates")
    s.add_argument("--images", default="256x256", type=_image_size_list, help="comma separated image sizes, e.g. 256x256,512x512")
    s.add_argument("--out", type=Path, default=DEFAULT_OUT / "ft")
    s.set_defaults(func=cmd_ft)

    s = sub.add_parser("superposition", help="run true NEQR superposition PPB, Grover tamper search, and multi-block MPS verification (v3)")
    s.add_argument("--image", default="camera")
    s.add_argument("--key", default="superposition-demo-key")
    s.add_argument("--shots", type=int, default=512)
    s.set_defaults(func=cmd_superposition)

    s = sub.add_parser("classifier-benchmark", help="cover-disjoint testing, baselines + McNemar, open-set detection (v2)")
    s.add_argument("--samples-per-class", type=int, default=500)
    s.add_argument("--unseen-per-attack", type=int, default=100)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--quick", action="store_true", help="skip the 65,536-d pixel features")
    s.add_argument("--out", type=Path, default=DEFAULT_OUT / "classifier" / "benchmark")
    s.set_defaults(func=cmd_classifier_benchmark)

    s = sub.add_parser("openset-benchmark", help="cover-honest open-set detection: fit/calibrate/test cover groups, 5 folds, background class, coverage matrix")
    s.add_argument("--per-class", type=_positive_int, default=12, help="samples per cover per known class")
    s.add_argument("--per-surrogate", type=_positive_int, default=6, help="samples per cover per surrogate family")
    s.add_argument("--per-unknown", type=_positive_int, default=6, help="samples per cover per reserved attack")
    s.add_argument("--size", type=_positive_int, default=256)
    s.add_argument("--images", default=None, help="comma-separated cover names (default: every offline cover)")
    s.add_argument("--covers", type=_positive_int, default=None, help="use only the first N covers")
    s.add_argument("--keep", type=_unit_interval, default=0.95, help="share of calibration samples kept accepted")
    s.add_argument("--fpr", type=_unit_interval, default=0.05, help="false-flag rate the matched threshold is held to")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--jobs", type=_nonzero_int, default=-1, help="parallel workers for image generation (1 to disable, -1 for every core)")
    s.add_argument("--no-ablation", action="store_true", help="skip the per-block feature ablation")
    s.add_argument("--no-coverage", action="store_true", help="skip the leave-one-surrogate-direction-out matrix")
    s.add_argument("--quiet", action="store_true")
    s.add_argument("--out", type=Path, default=DEFAULT_OUT / "classifier" / "openset")
    s.set_defaults(func=cmd_openset_benchmark)

    s = sub.add_parser("robust-study", help="semi-fragile study: innocent JPEG must pass, a local edit must not")
    s.add_argument("--images", default=None, help="comma-separated image names (default: the offline set)")
    s.add_argument("--count", type=int, default=6, help="how many default images to use")
    s.add_argument("--size", type=int, default=256)
    s.add_argument("--bits", default="2,4,8", help="comma-separated carrier bits per block; the cell tag is four times this")
    s.add_argument("--delta", type=float, default=None)
    s.add_argument("--design-quality", type=int, default=90)
    s.add_argument("--fraction", type=float, default=0.2, help="relative side length of the edited square")
    s.add_argument("--key", default="study-key")
    s.add_argument("--seed", type=int, default=3)
    s.add_argument("--out", default="results/robust")
    s.set_defaults(func=cmd_robust_study)

    s = sub.add_parser(
        "recovery-limit",
        help="how close self-recovery gets to a perfect payload, and where the remaining loss is",
    )
    s.add_argument("--images", default=None, help="comma-separated image names (default: the offline set)")
    s.add_argument("--count", type=int, default=6, help="how many default images to use")
    s.add_argument("--size", type=int, default=256)
    s.add_argument("--fractions", default="0.20,0.35,0.50", help="relative side lengths of the spliced square")
    s.add_argument("--donor", default="chelsea", help="image spliced in")
    s.add_argument("--key", default="study-key")
    s.add_argument("--seed", type=int, default=5)
    s.add_argument(
        "--layouts",
        default="spread,random",
        type=_layout_list,
        help="partner layouts to compare, comma separated: spread, random, or both",
    )
    s.add_argument("--out", default="results/recovery")
    s.set_defaults(func=cmd_recovery_limit)

    s = sub.add_parser("paper-checks", help="consistency checks of reported numbers (Table 9, PSNR bound)")
    s.add_argument("--out", type=Path, default=DEFAULT_OUT / "paper_checks")
    s.set_defaults(func=cmd_paper_checks)

    for alias in ("serve", "ui"):
        s = sub.add_parser(alias, help="interactive web dashboard on http://localhost:8765")
        s.add_argument("--host", default="127.0.0.1")
        s.add_argument("--port", type=int, default=8765)
        s.add_argument("--no-browser", action="store_true")
        s.set_defaults(func=cmd_serve)

    s = sub.add_parser("download-images", help="download the standard grayscale test images")
    s.set_defaults(func=cmd_download)
    return p


def _semifragile_options(parser) -> None:
    """Options of the semi-fragile mode (ignored by the other modes)."""
    parser.add_argument("--bits-per-block", type=int, default=4, help="semifragile: tag bits per 8x8 block; a changed block is caught with probability 1-2^-bits (default 4)")
    parser.add_argument("--delta", type=float, default=None, help="semifragile: carrier step; higher survives harder JPEG and costs picture quality (default: from --design-quality)")
    parser.add_argument("--design-quality", type=int, default=90, help="semifragile: the mildest JPEG quality the mark should survive (default 90)")


def _layout_list(value: str) -> list[str]:
    """Parse and check --layouts, so a typo is an argparse error and not a traceback."""
    from qwm.secure.recovery import DualPartnerSelfRecoveringWatermark

    allowed = DualPartnerSelfRecoveringWatermark.LAYOUTS
    names = [x.strip() for x in value.split(",") if x.strip()]
    if not names:
        raise argparse.ArgumentTypeError(f"name at least one layout: {', '.join(allowed)}")
    for name in names:
        if name not in allowed:
            raise argparse.ArgumentTypeError(f"invalid layout {name!r} (choose from {', '.join(allowed)})")
    return names


def cmd_recovery_limit(args) -> int:
    """Measure what a better recovery payload could still buy, and what it could not.

    The dual-partner scheme spends 112 of each block's 128 payload bits on two compressed
    copies of other blocks.  The obvious way to improve it is to code those copies better.
    This study says how much that could possibly be worth, by running the ordinary repair
    twice: once for real, and once with every tampered block repaired from the cover
    itself -- a payload of unlimited rate.  The gap between the two is the whole budget
    available to any better code, so a proposal promising more than the gap is wrong
    before it is written.
    """
    import json

    import cv2
    import numpy as np

    from qwm.data import default_image_set, load_image
    from qwm.metrics.image import psnr
    from qwm.secure.recovery import RBLOCK8, SUB, DualPartnerSelfRecoveringWatermark
    from qwm.tamper import apply_manipulation

    # default_image_set's parameter is an "offline" flag, not a count, so the old
    # default_image_set(args.count + 1) returned the same eight names whatever --count said
    # -- the offline ones, by accident, which is what keeps this study network-free.  That
    # is now deliberate, matching the semi-fragile study.  Dropping the donor leaves seven
    # covers, so --count above seven cannot add more.  A named --images list is taken whole.
    if args.images:
        names = [n.strip() for n in args.images.split(",") if n.strip()]
    else:
        # splicing the donor into itself changes nothing, which would score as a perfect repair
        names = [n for n in default_image_set(offline=True) if n != args.donor][: args.count]
    donor = load_image(args.donor, args.size)
    rows = []

    def one(layout: str, frac: float) -> dict | None:
        # pooled over every changed pixel of every cover: a per-image mean would be thrown
        # off by a flat region, where the downsample-and-upsample step happens to be exact
        truth, left, fixed, best_px, restored, inpainted = [], [], [], [], [], []
        for i, name in enumerate(names):
            cover = load_image(name, args.size)
            scheme = DualPartnerSelfRecoveringWatermark(args.key, name, layout=layout)
            marked = scheme.embed(cover)
            edited, mask = apply_manipulation(
                "splice", marked, np.random.default_rng(args.seed + i), donor, frac
            )
            result = scheme.recover(edited)
            h, w = scheme._cropped_shape(cover.shape[:2])
            m = mask[:h, :w]
            if not m.any() or np.array_equal(cover[:h, :w][m], edited[:h, :w][m]):
                continue  # nothing actually changed here, so there is nothing to repair
            truth.append(cover[:h, :w][m])
            left.append(edited[:h, :w][m])
            fixed.append(result.recovered[:h, :w][m])
            restored.append(float(result.restored_map.sum() / max(1, result.tamper_map.sum())))
            inpainted.append(float(result.inpainted_map.sum() / max(1, result.tamper_map.sum())))

            # the same repair, but from a payload of unlimited rate
            img = edited[:h, :w].astype(np.int64)
            valid, _pri, _sec = scheme._check(img, 0)
            tampered = ~valid
            blocks = scheme._to_blocks8(img).astype(np.float32).copy()
            blocks[tampered] = scheme._to_blocks8(cover[:h, :w]).astype(np.float32)[tampered]
            low = (
                scheme._from_blocks8(blocks, (h, w))
                .reshape(h // SUB, SUB, w // SUB, SUB)
                .mean(axis=(1, 3))
            )
            up = cv2.resize(
                np.clip(np.rint(low), 0, 255).astype(np.uint8).astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_CUBIC,
            )
            spread = np.kron(
                tampered.reshape(h // RBLOCK8, w // RBLOCK8), np.ones((RBLOCK8, RBLOCK8), bool)
            )
            best = img.astype(np.float32).copy()
            best[spread] = up[spread]
            best_px.append(np.clip(np.rint(best), 0, 255).astype(np.uint8)[m])
        if not truth:
            return None
        t = np.concatenate(truth)
        db_left = float(psnr(t, np.concatenate(left)))
        db_fixed = float(psnr(t, np.concatenate(fixed)))
        db_best = float(psnr(t, np.concatenate(best_px)))
        return (
            {
                "layout": layout,
                "fraction": frac,
                "pixels": int(t.size),
                "untouched_db": db_left,
                "repaired_db": db_fixed,
                "ceiling_db": db_best,
                "headroom_db": db_best - db_fixed,
                "restored_fraction": float(np.mean(restored)),
                "inpainted_fraction": float(np.mean(inpainted)),
            }
        )

    for layout in args.layouts:
        for frac in [float(x) for x in args.fractions.split(",")]:
            r = one(layout, frac)
            if r is None:
                continue
            rows.append(r)
            print(
                f"{layout:<7} splice {int(frac * 100):>3}%  repaired {r['repaired_db']:6.2f} dB  "
                f"perfect payload {r['ceiling_db']:6.2f} dB  "
                f"-> a better code could add at most {r['headroom_db']:5.2f} dB  "
                f"(a backup survived for {100 * r['restored_fraction']:5.1f}% of changed blocks, "
                f"{100 * r['inpainted_fraction']:4.1f}% had none)"
            )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "images": list(names),
        "donor": args.donor,
        "size": args.size,
        "rows": rows,
    }
    (out / "recovery_limit.json").write_text(json.dumps(payload, indent=2))
    print(f"written to {out / 'recovery_limit.json'}")
    return 0


def _error_rate_list(value: str) -> list[float]:
    """Parse and check --physical-errors, so a typo is an argparse error not a traceback."""
    out = []
    for raw in (x.strip() for x in value.split(",")):
        if not raw:
            continue
        try:
            v = float(raw)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{raw!r} is not a number") from None
        if not 0 < v < 1:
            raise argparse.ArgumentTypeError(f"a physical error rate must lie in (0, 1), got {raw}")
        out.append(v)
    if not out:
        raise argparse.ArgumentTypeError("name at least one physical error rate, e.g. 1e-3")
    return out


def _image_size_list(value: str) -> list[tuple[int, int]]:
    """Parse and check --images, e.g. '256x256,512x512'."""
    out = []
    for raw in (x.strip() for x in value.split(",")):
        if not raw:
            continue
        parts = raw.lower().split("x")
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(f"{raw!r} is not a size; write it as HEIGHTxWIDTH, e.g. 256x256")
        try:
            h, w = (int(v) for v in parts)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{raw!r} is not a size; both sides must be whole numbers") from None
        if h < 2 or w < 2:
            raise argparse.ArgumentTypeError(f"{raw!r} is smaller than one 2x2 block, so there is nothing to estimate")
        out.append((h, w))
    if not out:
        raise argparse.ArgumentTypeError("name at least one image size, e.g. 256x256")
    return out


def cmd_ft(args) -> int:
    """Surface-code resource estimate for every block circuit."""
    from qwm.ft import run_study

    study = run_study(physical_errors=tuple(args.physical_errors), image_sizes=tuple(args.images))

    print("multi-controlled X, expanded as a Toffoli ladder with clean ancillas")
    for r in study.mcx_comparison:
        print(f"  {r['controls']} controls -> {r['toffolis']:>2} Toffolis, {r['ladder_t']:>3} T, {r['ladder_ancillas']} ancillas")

    print("\none 2x2 block, data patches only (no magic state factories)")
    print("  'logical' = the circuit's own qubits plus the ancillas the MCX expansion needs,")
    print("  so it exceeds the qubit column in results/nisq/nisq_resources.csv by that many")
    for r in study.circuits:
        d = r["code_distance"]
        if not r["feasible"]:
            print(f"  {r['circuit']:<24} p={r['physical_error']:.0e}  {r.get('infeasible_because', 'no code distance found')}")
            continue
        print(
            f"  {r['circuit']:<24} p={r['physical_error']:.0e}  {r['logical_qubits']:>4} logical, "
            f"{r['t_count']:>5} T  ->  d={d:<3} {r['physical_qubits']:>9,} physical, {r['seconds']:.3g} s"
        )

    print("\nprotecting one whole photo with the keyed embedding circuit")
    for r in study.images:
        if not r["feasible"]:
            print(f"  {r['image']}  p={r['physical_error']:.0e}  not feasible")
            continue
        secs = r["seconds"]
        t = f"{secs:.3g} s" if secs < 3600 else f"{secs / 3600:.3g} h"
        print(
            f"  {r['image']}  p={r['physical_error']:.0e}  {r['blocks']:,} blocks, d={r['code_distance']:<3} "
            f"{r['physical_qubits']:>13,} physical, {t:>9}   ({r['layout']})"
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": study.model,
        "mcx_comparison": study.mcx_comparison,
        "circuits": study.circuits,
        "images": study.images,
    }
    (out / "ft_resources.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwritten to {out / 'ft_resources.json'}")
    return 0


def cmd_robust_study(args) -> int:
    """Measure the semi-fragile scheme: innocent JPEG must pass, a local edit must not."""
    import numpy as np

    from qwm.data import default_image_set, load_image
    from qwm.metrics.image import psnr, ssim
    from qwm.robust import BLOCK, CELL, SemiFragileWatermark
    from qwm.tamper import apply_manipulation, block_truth

    names = [n.strip() for n in args.images.split(",") if n.strip()] if args.images else default_image_set(offline=True)[: args.count]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    donor = load_image("baboon", args.size)
    rows = []
    for bits in [int(b) for b in str(args.bits).split(",")]:
        quality, sharp, innocent, caught, alarms = [], [], {}, {}, {}
        for name in names:
            cover = load_image(name, args.size)
            scheme = SemiFragileWatermark(args.key, name, bits_per_block=bits, delta=args.delta, design_quality=args.design_quality)
            wm = scheme.embed(cover)
            quality.append(psnr(cover, wm))
            sharp.append(ssim(cover, wm))
            for q in (95, 90, 85, 75):
                innocent.setdefault(q, []).append(scheme.verify(_jpeg(wm, q)).tampered_fraction)
            for kind in ("splice", "text_overlay", "blackout"):
                edited, mask = apply_manipulation(kind, wm, np.random.default_rng(args.seed), donor, args.fraction)
                res = scheme.verify(_jpeg(edited, 90))
                touched = block_truth(mask, BLOCK * CELL)
                caught.setdefault(kind, []).append(float(res.tamper_map[touched].mean()) if touched.any() else float("nan"))
                alarms.setdefault(kind, []).append(float(res.tamper_map[~touched].mean()))
        row = {
            "bits_per_block": bits,
            "tag_bits_per_cell": scheme.tag_bits,
            "forgery_probability": scheme.forgery_probability,
            "psnr_db": float(np.mean(quality)),
            "ssim": float(np.mean(sharp)),
            **{f"false_alarms_jpeg_q{q}": float(np.mean(v)) for q, v in innocent.items()},
            **{f"caught_{k}": float(np.nanmean(v)) for k, v in caught.items()},
            **{f"false_alarms_{k}": float(np.mean(v)) for k, v in alarms.items()},
        }
        rows.append(row)
        print(
            f"bits={bits} (tag 2^-{row['tag_bits_per_cell']})  {row['psnr_db']:.2f} dB  SSIM {row['ssim']:.4f}  |  innocent JPEG "
            + " ".join(f"Q{q} {100 * row[f'false_alarms_jpeg_q{q}']:.2f}%" for q in (95, 90, 85, 75))
            + "  |  edits caught "
            + " ".join(f"{k} {100 * row['caught_' + k]:.1f}%" for k in ("splice", "text_overlay", "blackout"))
        )
    path = out / "semifragile.json"
    path.write_text(json.dumps({"images": names, "size": args.size, "rows": rows}, indent=1) + "\n")
    print(f"written to {path}")
    return 0


def _jpeg(image, quality: int):
    import cv2

    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(buf, cv2.IMREAD_COLOR if image.ndim == 3 else cv2.IMREAD_GRAYSCALE)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
