import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("OMP_NUM_THREADS", "1")  # several stages share this CPU

RESULTS = Path(__file__).parent / "results"
METRICS: dict = {}


@pytest.fixture
def metrics():
    return METRICS


def pytest_sessionfinish(session, exitstatus):
    if not METRICS:
        return
    RESULTS.mkdir(exist_ok=True)
    import platform

    env = {"python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}"}
    for mod in ("torch", "numpy", "transformers"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    try:
        import mlx.core as mx

        env["mlx"] = mx.__version__
        env["mlx_device"] = str(mx.default_device())
    except Exception:
        env["mlx"] = None
    path = RESULTS / "test_metrics.json"
    out = dict(sorted(METRICS.items()))
    out["env"] = env
    path.write_text(json.dumps(out, indent=1, default=float))
