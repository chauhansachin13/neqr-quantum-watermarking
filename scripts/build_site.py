#!/usr/bin/env python3
"""Build the in-browser PhotoShield: the live demo that GitHub Pages serves.

    python scripts/build_site.py [out_dir] [--train-covers DIR]

The page is the one the installed app serves (``qwm/web/static``).  Instead of a
local server, the Python package itself is shipped as ``app.zip`` and run inside
the page by Pyodide (``site/worker.js``).  Nothing is uploaded when somebody uses
the demo: the photo never leaves the browser.

Afterwards ``node scripts/browser_check.mjs <out_dir> --train`` runs the result
under Node with the same Pyodide and adds the ready-made attack classifier.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

#: the Pyodide release the page loads; scripts/browser_check.mjs must run the same one
PYODIDE_VERSION = "0.28.3"


def build(out: Path, train_covers: Path) -> dict:
    import cv2

    from qwm.data import _MIRROR, SKIMAGE_IMAGES, STANDARD_IMAGES, default_image_set, load_image
    from qwm.version import __version__
    from qwm.web.server import SAMPLE_PHOTOS

    static, site = ROOT / "qwm" / "web" / "static", ROOT / "site"
    shutil.rmtree(out, ignore_errors=True)
    (out / "samples").mkdir(parents=True)
    for f in sorted(static.iterdir()):
        if f.is_file():
            shutil.copy2(f, out / f.name)
    for name in ("backend.js", "worker.js"):
        shutil.copy2(site / name, out / name)
    html = (out / "index.html").read_text(encoding="utf-8")
    hook = '  <script src="inside.js"></script>'
    if html.count(hook) != 1:
        raise SystemExit("index.html: the place for backend.js was not found")
    (out / "index.html").write_text(html.replace(hook, '  <script src="backend.js"></script>\n' + hook), encoding="utf-8")

    # the Python package, and the documents the assistant answers from
    documents = ["README.md", "CHANGELOG.md"]
    documents += sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs").glob("*.md"))
    documents += sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").glob("test_*.py"))
    with zipfile.ZipFile(out / "app.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((ROOT / "qwm").rglob("*.py")):
            z.write(f, f.relative_to(ROOT).as_posix())
        for rel in documents:
            z.write(ROOT / rel, rel)

    # sample photos: the ones scikit-image ships are copied in (objects and scenery only, as on
    # the first page); the classic test photos are fetched by the page from their public source
    samples = []
    for name, label in SAMPLE_PHOTOS:
        if name in SKIMAGE_IMAGES:
            cv2.imwrite(str(out / "samples" / f"{name}.png"), load_image(name, 256))
            samples.append({"name": name, "label": label, "file": f"{name}.png"})
    remote = [{"name": name, "url": _MIRROR + STANDARD_IMAGES[name]} for name, _ in SAMPLE_PHOTOS if name in STANDARD_IMAGES]

    # covers for training the classifier at build time; they are not part of the site
    shutil.rmtree(train_covers, ignore_errors=True)
    train_covers.mkdir(parents=True)
    for name in default_image_set(offline=True):
        cv2.imwrite(str(train_covers / f"{name}.png"), load_image(name, 256))

    info = {"version": __version__, "pyodide": PYODIDE_VERSION, "samples": samples, "remote_samples": remote, "classifier": None}
    (out / "build.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", nargs="?", default="_site", help="output folder (default: _site)")
    ap.add_argument("--train-covers", default=None, help="folder for the classifier's training photos (default: <out>.train)")
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    covers = Path(args.train_covers).resolve() if args.train_covers else out.with_name(out.name + ".train")
    info = build(out, covers)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"PhotoShield {info['version']} for Pyodide {info['pyodide']} -> {out}")
    print(f"  {len(info['samples'])} bundled sample photos, {len(info['remote_samples'])} fetched by the page, {size / 1e6:.1f} MB in all")
    print(f"  training covers -> {covers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
