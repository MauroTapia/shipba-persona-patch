import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("OMP_NUM_THREADS", "1")  # several stages share this CPU
os.environ.setdefault("AYNI_REGISTRY", "off")  # tests never talk to the real group registry (test_registry.py runs a fake one)

# Parity tolerances assume MLX on CPU; Metal fp32 drifts ~2% relative (RFC-03). SPLIT_LORA_TEST_MLX=metal to opt out.
if os.environ.get("SPLIT_LORA_TEST_MLX", "cpu") == "cpu":
    try:
        import mlx.core as _mx

        _mx.set_default_device(_mx.cpu)
    except ImportError:
        pass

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
