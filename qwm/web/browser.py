"""
PhotoShield without a server.

The in-browser build of the app (GitHub Pages) runs this package inside the
page with Pyodide.  There is no HTTP server there: the page calls
:func:`call` for everything the installed app sends to ``/api/...``.  The same
:class:`~qwm.web.server.DemoApp` answers in both builds through
:func:`~qwm.web.server.handle_api`, so they cannot drift apart.

What each part needs:

* protect, edit, check, repair: numpy and OpenCV only;
* the AI guess and "Ask a question": scikit-learn, which the page loads a
  little later (:func:`load_classifier` installs the ready-made model);
* the research tools run Qiskit circuits and stay in the installed app.

The module is plain Python and is tested like any other (``tests/test_browser.py``).
"""

from __future__ import annotations

import base64
import io
import json

_APP = None


def _as_bytes(raw) -> bytes:
    if hasattr(raw, "to_py"):  # a JavaScript typed array handed over by Pyodide
        raw = raw.to_py()
    return bytes(raw)


def boot() -> str:
    """Create the app (no background thread) and return the package version."""
    global _APP
    from qwm.version import __version__
    from qwm.web.server import DemoApp

    _APP = DemoApp(prepare_classifier=False)
    _APP.classifier_info = "the AI is still loading"
    return __version__


def app():
    if _APP is None:
        raise RuntimeError("call boot() first")
    return _APP


def call(method: str, path: str, body_json: str | None = None) -> str:
    """One API call.  Returns JSON text: ``{"status", "type", "json" | "base64"}``."""
    from qwm.web.server import handle_api

    try:
        body = json.loads(body_json) if body_json else None
    except ValueError as exc:
        return json.dumps({"status": 400, "type": "application/json", "json": {"error": str(exc)}})
    status, payload, ctype = handle_api(app(), method, path, body)
    if isinstance(payload, bytes):
        return json.dumps({"status": status, "type": ctype, "base64": base64.b64encode(payload).decode("ascii")})
    return json.dumps({"status": status, "type": ctype, "json": payload}, default=float)


def add_image(name: str, raw) -> str:
    """Add a sample photo that the page fetched (file bytes); returns the stored name."""
    from qwm.data import install_image

    return install_image(name, _as_bytes(raw)).stem


def load_classifier(raw, features: str, threshold: float, info: str) -> None:
    """Install the attack classifier that was trained when the site was built."""
    import joblib

    app().use_classifier(joblib.load(io.BytesIO(_as_bytes(raw))), features, threshold, info)


def sample_sources() -> list[dict]:
    """Sample photos that are not available yet, with the public address each one can be fetched from."""
    from qwm.data import _MIRROR, STANDARD_IMAGES, available_offline
    from qwm.web.server import SAMPLE_PHOTOS

    return [
        {"name": name, "url": _MIRROR + STANDARD_IMAGES[name]}
        for name, _ in SAMPLE_PHOTOS
        if name in STANDARD_IMAGES and not available_offline(name)
    ]


def train_and_use_classifier(samples_per_class: int = 24) -> str:
    """Train a small classifier right here and use it (a build that ships no ready-made model)."""
    built = train_classifier(samples_per_class)
    load_classifier(built["model"], built["features"], built["threshold"], built["info"])
    return built["info"]


def train_classifier(samples_per_class: int = 60, seed: int = 1) -> dict:
    """Train the quick attack classifier from the images that are available offline.

    Used once, when the site is built (inside the same Pyodide version the page
    uses, so the saved model always loads there).  Returns the model as joblib
    bytes together with what :func:`load_classifier` needs.
    """
    import joblib
    import numpy as np
    from sklearn.model_selection import train_test_split

    from qwm.classifier.benchmark import CalibratedOpenSetDetector
    from qwm.classifier.dataset import build_dataset
    from qwm.classifier.train import make_classifier
    from qwm.data import available_offline, default_image_set, load_image

    names = [n for n in default_image_set(offline=True) if available_offline(n)]
    if len(names) < 4:
        raise RuntimeError("at least four training photos are needed")
    covers = [load_image(n, 256) for n in names]
    ds = build_dataset(covers, samples_per_class=samples_per_class, size=256, features="descriptors_v2", seed=seed)
    tr, va = train_test_split(np.arange(len(ds.y)), test_size=0.2, stratify=ds.y, random_state=seed)
    held_out = make_classifier().fit(ds.X[tr], ds.y[tr])
    threshold = float(CalibratedOpenSetDetector(held_out, keep=0.95).calibrate(ds.X[va]).threshold)
    accuracy = float((held_out.predict(ds.X[va]) == ds.y[va]).mean())
    model = make_classifier().fit(ds.X, ds.y)
    buf = io.BytesIO()
    joblib.dump(model, buf, compress=3)
    info = f"Random Forest on 162 forensic descriptors, trained on {len(ds.y)} edited copies of {len(names)} photos"
    return {
        "model": buf.getvalue(),
        "features": "descriptors_v2",
        "threshold": threshold,
        "info": info,
        "samples": int(len(ds.y)),
        "holdout_accuracy": accuracy,
    }
