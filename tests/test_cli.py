import json

import numpy as np
import pytest

from qwm.cli import main
from qwm.data import save_image


def test_demo(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "[1, 1, 0, 0, 1, 1, 0, 1]" in out and "[49, 63, 51, 35]" in out


def test_embed_extract_roundtrip(tmp_path, natural_image, capsys):
    cover = tmp_path / "cover.png"
    save_image(natural_image, cover)
    wm = tmp_path / "wm.png"
    bits = tmp_path / "bits.npy"
    assert main(["embed", str(cover), "-o", str(wm), "--mode", "lsb", "--size", "64", "--save-watermark", str(bits)]) == 0
    assert main(["extract", str(wm), "--reference", str(bits), "-o", str(tmp_path / "planes.png")]) == 0
    out = capsys.readouterr().out
    assert "BER (raw vs reference) = 0.0000" in out
    assert np.load(bits).shape == (32, 32, 8)


def test_resources_command(tmp_path, capsys):
    assert main(["resources", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "resources.json").exists()


def test_evaluate_offline(tmp_path, capsys):
    assert main(["evaluate", "--images", "camera,coins", "--size", "64", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "imperceptibility.csv").exists()


def test_attacks_offline(tmp_path):
    assert main(["attacks", "--images", "camera", "--size", "64", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "robustness_lsb_summary.csv").exists()


def test_quick_classifier(tmp_path):
    assert main(["classify", "--quick", "--images", "camera,coins", "--size", "64", "--samples-per-class", "5", "--folds", "2", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "confusion_matrix.png").exists()


def test_ft_command(tmp_path, capsys):
    """The surface-code estimate runs end to end and writes what it printed."""
    assert main(["ft", "--physical-errors", "1e-3", "--images", "64x64", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "physical" in out
    payload = json.loads((tmp_path / "ft_resources.json").read_text())
    assert payload["circuits"] and payload["images"]
    # the JSON must agree with the figures the command printed
    row = next(r for r in payload["images"] if r["layout"].startswith("one machine, blocks"))
    assert f"{row['physical_qubits']:,}" in out
    assert payload["model"]["threshold"] == 1e-2


def test_ft_rejects_nonsense_arguments():
    """A typo must be an argparse error, not a traceback out of the estimator."""
    for bad in (["--physical-errors", "abc"], ["--physical-errors", "5"], ["--images", "256"], ["--images", "1x1"]):
        with pytest.raises(SystemExit) as exc:
            main(["ft", *bad])
        assert exc.value.code == 2, bad
