"""Where does a training step of the CUDA stage spend its time?

Run it in the notebook with the GPU free (stop the agent cell first), after a pull has mounted the slice once:

    !python diagnose_speed.py                      # Qwen3.5-4B, layers 11:32, from the agent's cache in /tmp/split-lora
    !python diagnose_speed.py <model_dir> <a> <b>  # any other slice (it must be the last stage: b = number of layers)

It prints which optional fast kernels are installed, where the layers were placed, the time of one
forward + loss + backward split by layer type, and the top operations of a profiled step.
"""
import importlib.util, os, sys, time
os.environ.setdefault("SPLIT_LORA_HOME", "/tmp/split-lora")
import numpy as np, torch, transformers
from split_lora import fetch
from split_lora.stages import build_segment

a, b = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (11, 32)
model = sys.argv[1] if len(sys.argv) > 1 else str(fetch.default_dir("Qwen/Qwen3.5-4B", a, b))
cuda = torch.cuda.is_available()
sync = torch.cuda.synchronize if cuda else (lambda: None)
print(f"transformers {transformers.__version__} | torch {torch.__version__} | cuda {cuda}" + (f" | {torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}" if cuda else ""))
for pkg in ("fla", "kernels", "causal_conv1d", "bitsandbytes"):
    print(f"  {pkg:14s}", "installed" if importlib.util.find_spec(pkg) else "NOT installed")
t = time.perf_counter(); seg = build_segment("torch", (a, b), model=model); print(f"load: {time.perf_counter() - t:.1f}s")
inner = seg.inner
types = list(getattr(inner.config, "layer_types", None) or ["layer"] * len(inner.layers))
print("device map:", getattr(inner, "hf_device_map", "one device"), "| dtype:", next(inner.parameters()).dtype)
print("layers:", {k: types.count(k) for k in sorted(set(types))})

acc, t0 = {}, {}
for i, layer in enumerate(inner.layers):
    layer.register_forward_pre_hook(lambda m, inp, i=i: (sync(), t0.__setitem__(i, time.perf_counter())) and None)
    layer.register_forward_hook(lambda m, inp, out, i=i: (sync(), acc.__setitem__(types[i], acc.get(types[i], 0.0) + time.perf_counter() - t0[i])) and None)

rng = np.random.default_rng(0)
d = inner.config.hidden_size
def step(T):
    x = (rng.standard_normal((1, T, d)) * 0.5).astype(np.float32)
    labels = rng.integers(0, 50, (1, T))
    acc.clear(); sync(); t = time.perf_counter()
    seg.loss_backward(x, labels, 1.0); sync()
    total = time.perf_counter() - t
    seg.zero_grad()
    return total, dict(acc)

for T in (64, 256):
    step(T)  # warm-up
    total, fw = step(T)
    per = "  ".join(f"{k}: {v:.2f}s ({v / types.count(k) * 1e3:.0f} ms/layer)" for k, v in sorted(fw.items()))
    print(f"\nT={T}: total {total:.2f}s | forward inside layers (incl. checkpoint re-runs): {per} | backward + head + rest: {total - sum(fw.values()):.2f}s")

from torch.profiler import ProfilerActivity, profile
with profile(activities=[ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])) as prof:
    step(256)
print(prof.key_averages().table(sort_by="self_cuda_time_total" if cuda else "self_cpu_time_total", row_limit=12, max_name_column_width=44))
