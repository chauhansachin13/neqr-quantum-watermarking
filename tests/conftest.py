import numpy as np
import pytest


@pytest.fixture
def example_block():
    """The worked example of the reference design."""
    return np.array([[50, 60], [48, 32]], dtype=np.uint8)


@pytest.fixture
def random_image():
    rng = np.random.default_rng(2024)
    return rng.integers(0, 256, (32, 32)).astype(np.uint8)


@pytest.fixture
def natural_image():
    from qwm.data import load_image

    return load_image("camera", 64)


def standard_image(name: str, size: int = 256):
    """Load one of the classic test images, skipping the test if it cannot be fetched.

    These images are downloaded from a public mirror on first use.  The mirror is not part
    of this project and is occasionally busy (it answers ``503 Backend.max_conn reached``),
    so a test that only needs a picture must not turn a red build into the project's fault.
    Anything genuinely about the download itself should assert, not call this.
    """
    import urllib.error

    from qwm.data import load_image

    try:
        return load_image(name, size)
    except (urllib.error.URLError, urllib.error.HTTPError, OSError) as exc:  # pragma: no cover - network
        pytest.skip(f"the public image mirror is unavailable ({name}: {exc})")
