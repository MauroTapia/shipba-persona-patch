"""Resource agent: a standby daemon on each peer that donates memory to a Split-LoRA job.

Lifecycle (one lease at a time)::

    idle --POST /lease/request--> pending_approval --/local/approve--> approved
         --POST /lease/commit--> fetching --(slice loaded)--> ready <-> training
         --/local/revoke or /lease/release--> idle          (/local/reject -> idle)

No model is loaded until a lease is committed. On commit the agent builds the
assigned slice (toy: instantly; real: ``--model-cache`` if the slice is already
there, else ``split_lora.fetch`` downloads only those layers with HTTP Range)
and mounts the regular stage endpoints (``/health``, ``/step``, ``/forward``,
``/admin``, same code as ``split-lora serve``) on the same port.

Auth:
* Remote endpoints (``/agent/info``, ``/lease/*`` and the stage endpoints) require
  ``Authorization: Bearer <SPLIT_LORA_TOKEN>``, like every stage.
* ``/ui`` (the Gadget) and ``/local/*`` need no token but only answer to loopback
  clients whose Host header is loopback and that carry no proxy headers (so a
  cloudflared tunnel, which connects from 127.0.0.1, cannot reach them). Mutating
  ``/local/*`` calls must be JSON (forces a CORS preflight from other origins).
"""

from __future__ import annotations

import gc
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from . import __version__
from .transport import STAGE_POST_PATHS, JSONHandler, ThreadingHTTPServer, stage_get, stage_post

STATES = ("idle", "pending_approval", "approved", "fetching", "ready", "training", "error")
ACTIVE = ("pending", "approved", "fetching", "ready")
MIN_GRANT_GB = 1.0
TRAINING_WINDOW_S = 3.0  # "training" while stage requests arrived within this window
DEFAULT_LEASE_TTL_S = 600.0  # an active lease nobody touches (status poll, commit, stage request) for this long expires
LOOPBACK = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
PROXY_HEADERS = ("X-Forwarded-For", "X-Forwarded-Host", "X-Real-IP", "Forwarded", "Cf-Connecting-Ip", "Cf-Ray")


class LeaseError(RuntimeError):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status = status


# --------------------------------------------------------------------------- hardware
def detect_hw_mem_gb(backend: str = "mlx") -> float | None:
    """Best effort, no heavy imports: VRAM for cuda (nvidia-smi, else torch if already importable), RAM otherwise. GiB."""
    try:
        if backend in ("cuda", "torch", "gpu") and shutil.which("nvidia-smi"):
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
            mib = sum(float(x) for x in out.split() if x.strip())
            if mib > 0:
                return round(mib / 1024, 1)
        if backend in ("cuda", "torch", "gpu") and "torch" in sys.modules:
            import torch

            if torch.cuda.is_available():
                return round(sum(torch.cuda.mem_get_info(i)[1] for i in range(torch.cuda.device_count())) / 2**30, 1)
        if platform.system() == "Darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout
            return round(int(out.strip()) / 2**30, 1)
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            m = re.search(r"MemTotal:\s+(\d+) kB", meminfo.read_text())
            if m:
                return round(int(m.group(1)) / 2**20, 1)
    except Exception:
        pass
    return None


def notify(title: str, message: str) -> None:
    """macOS notification; fire-and-forget, never raises, never runs off darwin."""
    if platform.system() != "Darwin" or os.environ.get("SPLIT_LORA_NO_NOTIFY"):
        return
    try:
        esc = lambda s: str(s).replace("\\", "\\\\").replace('"', '\\"')  # noqa: E731
        subprocess.Popen(["osascript", "-e", f'display notification "{esc(message)}" with title "{esc(title)}" sound name "Glass"'],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def memory_line() -> str | None:
    """Host RAM (Linux) and per-GPU usage, for the load log: after a silent death this tells an out-of-memory kill from a dropped tunnel."""
    parts = []
    try:
        txt = Path("/proc/meminfo").read_text()
        total = int(re.search(r"MemTotal:\s+(\d+)", txt).group(1)) / 2**20
        avail = int(re.search(r"MemAvailable:\s+(\d+)", txt).group(1)) / 2**20
        parts.append(f"RAM libre {avail:.1f} de {total:.1f} GiB")
    except Exception:
        pass
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(i)
                parts.append(f"GPU{i} usada {(total - free) / 2**30:.1f} de {total / 2**30:.1f} GiB")
    except Exception:
        pass
    return " · ".join(parts) or None


def free_accelerator_memory() -> None:
    """gc + MLX/CUDA cache release, only for frameworks this process already imported."""
    gc.collect()
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        try:
            mx.clear_cache()
        except Exception:
            try:
                mx.metal.clear_cache()
            except Exception:
                pass
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _looks_like_path(model: str) -> bool:
    """A model name from the network that would make the agent read a local directory."""
    return model.startswith(("/", "~", ".", "\\")) or "\\" in model or ".." in model.split("/") or os.path.isdir(os.path.expanduser(model))


def _parse_layers(v: Any) -> tuple[int, int]:
    if isinstance(v, str):
        a, b = (int(x) for x in v.split(":"))
    else:
        a, b = (int(x) for x in v)
    if not 0 <= a < b:
        raise ValueError(f"bad layers {v!r}")
    return a, b


# --------------------------------------------------------------------------- agent
class ResourceAgent:
    """State machine + HTTP server. ``start()`` serves in a background thread (tests); the CLI blocks on it."""

    def __init__(
        self,
        name: str,
        max_mem_gb: float,
        backend: str = "mlx",
        token: str = "",
        host: str = "127.0.0.1",
        port: int = 0,
        model_cache: str | None = None,
        auto_approve: bool = False,
        save_dir: str | None = None,
        hw_mem_gb: float | None = None,
        notify_fn=notify,
        timeout: float = 900.0,
        retries: int = 4,
        lease_ttl_s: float = DEFAULT_LEASE_TTL_S,
    ):
        if not token:
            raise ValueError("a non-empty --token (or SPLIT_LORA_TOKEN) is required")
        self.name = name
        self.max_mem_gb = float(max_mem_gb)
        self.backend = backend
        self.token = token
        self.model_cache = Path(model_cache).expanduser() if model_cache else None
        self.auto_approve = auto_approve
        self.save_dir = save_dir
        self.hw_mem_gb = hw_mem_gb if hw_mem_gb is not None else detect_hw_mem_gb(backend)
        self.notify_fn = notify_fn
        self.timeout, self.retries = timeout, retries
        self.lease_ttl_s = float(lease_ttl_s)
        self.lease_seen = 0.0  # last time the requester touched the lease
        self.lock = threading.RLock()
        self.state = "idle"
        self.lease: dict | None = None
        self.node = None  # StageNode once mounted
        self.steps_served = 0
        self.last_stage_t = 0.0
        self.t0 = time.time()
        self.events: list[dict] = []
        self.httpd = ThreadingHTTPServer((host, port), self._handler_cls())
        self.httpd.daemon_threads = True
        self.thread: threading.Thread | None = None

    # ---- server --------------------------------------------------------
    @property
    def port(self) -> int:
        return int(self.httpd.server_address[1])

    def url(self, host: str = "127.0.0.1") -> str:
        return f"http://{host}:{self.port}"

    def start(self) -> "ResourceAgent":
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self._reaper_stop = threading.Event()
        threading.Thread(target=self._reaper, daemon=True, name="split-lora-lease-reaper").start()
        return self

    def _reaper(self) -> None:
        while not self._reaper_stop.wait(min(5.0, max(0.05, self.lease_ttl_s / 4))):
            self.expire_stale()

    def expire_stale(self, now: float | None = None) -> bool:
        """Release an active lease the requester stopped touching (coordinator crashed, Ctrl-C, forgot to release)."""
        with self.lock:
            if not self._active() or self.lease_ttl_s <= 0:
                return False
            if (now or time.time()) - self.lease_seen <= self.lease_ttl_s:
                return False
            self.lease.update(status="expired", reason=f"no activity from {self.lease.get('requester')} for {self.lease_ttl_s:.0f}s")
            self._event("expired", reason=self.lease["reason"])
            self._unmount()
            self.state = "idle"
            return True

    def _touch(self) -> None:
        self.lease_seen = time.time()

    def stop(self) -> None:
        if getattr(self, "_reaper_stop", None) is not None:
            self._reaper_stop.set()
        self._unmount()
        self.httpd.shutdown()
        self.httpd.server_close()

    def _event(self, msg: str, **kw: Any) -> None:
        self.events.append({"t": round(time.time(), 2), "msg": msg, **kw})
        del self.events[:-30]

    # ---- views ---------------------------------------------------------
    def current_state(self) -> str:
        with self.lock:
            if self.state == "ready" and time.time() - self.last_stage_t < TRAINING_WINDOW_S:
                return "training"
            return self.state

    def info(self, redact: bool = True) -> dict:
        """``redact``: hide the lease id. It is the requester's capability to commit/release, so
        remote callers (``/agent/info``) never see it; the local Gadget does."""
        with self.lock:
            lease = dict(self.lease) if self.lease else None
            if lease and redact:
                lease.pop("lease_id", None)
            return {
                "name": self.name,
                "backend": self.backend,
                "hw_mem_gb": self.hw_mem_gb,
                "max_mem_gb": self.max_mem_gb,
                "state": self.current_state(),
                "lease": lease,
                "steps_served": self.steps_served,
                "version": __version__,
                "auto_approve": self.auto_approve,
                "lease_ttl_s": self.lease_ttl_s,
                "uptime_s": round(time.time() - self.t0, 1),
            }

    def lease_status(self, lease_id: str | None = None) -> dict:
        with self.lock:
            ls = self.lease
            if ls is None:
                if lease_id:
                    raise LeaseError(404, f"unknown lease {lease_id!r}")
                return {"lease_id": None, "status": "none", "granted_mem_gb": None, "assigned_layers": None, "stage": None, "fetch_progress": 0.0, "ready": False, "error": None}
            if lease_id and lease_id != ls["lease_id"]:
                raise LeaseError(404, f"unknown lease {lease_id!r}")
            if lease_id:
                self._touch()  # the requester polling its own lease keeps it alive
            return {
                "lease_id": ls["lease_id"],
                "status": ls["status"],
                "granted_mem_gb": ls.get("granted_mem_gb"),
                "assigned_layers": ls.get("assigned_layers"),
                "stage": ls.get("stage"),
                "fetch_progress": ls.get("fetch_progress", 0.0),
                "ready": ls["status"] == "ready",
                "error": ls.get("error"),
                "reason": ls.get("reason"),
                "state": self.current_state(),
                "steps_served": self.steps_served,
            }

    def local_state(self) -> dict:
        info = self.info(redact=False)
        return {"info": info, "lease": self.lease_status(), "events": self.events[-8:], "min_grant_gb": min(MIN_GRANT_GB, self.max_mem_gb)}

    # ---- lease transitions ---------------------------------------------
    def _active(self) -> bool:
        return self.lease is not None and self.lease["status"] in ACTIVE

    def request(self, obj: dict) -> dict:
        lease_id = str(obj.get("lease_id") or "").strip()
        if not lease_id:
            raise LeaseError(400, "lease_id is required")
        with self.lock:
            if self._active():
                if self.lease["lease_id"] == lease_id:
                    return self.lease_status(lease_id)  # idempotent retry
                raise LeaseError(409, f"busy: lease {self.lease['lease_id']} from {self.lease.get('requester')} is {self.lease['status']}")
            requested = float(obj.get("requested_mem_gb") or self.max_mem_gb)
            toy_mode = bool(obj.get("toy", False))
            model = str(obj.get("model") or ("toy" if toy_mode else "")).strip()
            if not model:
                raise LeaseError(400, "model is required (a preset like qwen3.8-27b or a Hugging Face repo)")
            if _looks_like_path(model):
                raise LeaseError(400, f"model {model!r} looks like a local path; peers only load presets or Hugging Face repos (local slices come from their own --model-cache)")

            def num(k: str) -> float | None:
                v = obj.get(k)
                return None if v is None else float(v)

            self.lease = {
                "lease_id": lease_id,
                "requester": str(obj.get("requester") or "?"),
                "model": model,
                "requested_mem_gb": requested,
                "proposed_layers": obj.get("proposed_layers"),
                "est_download_gb": num("est_download_gb"),
                "est_peak_gb": num("est_peak_gb"),
                "job_type": str(obj.get("job_type") or "train+infer"),
                "toy": toy_mode,
                "status": "pending",
                "granted_mem_gb": None,
                "assigned_layers": None,
                "stage": None,
                "fetch_progress": 0.0,
                "error": None,
                "t_request": time.time(),
            }
            self._touch()
            self.state = "pending_approval"
            requester, model = self.lease["requester"], self.lease["model"]
            self._event("pull request", requester=requester, requested_mem_gb=requested)
            if self.auto_approve:
                self._approve_locked(lease_id, min(requested, self.max_mem_gb), by="auto")
        if not self.auto_approve:
            self.notify_fn("Split-LoRA · pedido de memoria", f"{requester} pide {requested:g} GB para {model}. Aceptalo desde el ícono de la barra de menú, la terminal de split-lora share o el Gadget.")
        return self.lease_status(lease_id)

    def _approve_locked(self, lease_id: str, granted: float, by: str) -> None:
        if self.lease is None or self.lease["lease_id"] != lease_id:
            raise LeaseError(404, f"unknown lease {lease_id!r}")
        if self.lease["status"] != "pending":
            raise LeaseError(409, f"lease is {self.lease['status']}, not pending")
        lo = min(MIN_GRANT_GB, self.max_mem_gb)
        g = round(max(lo, min(float(granted), self.max_mem_gb)), 2)
        self.lease.update(status="approved", granted_mem_gb=g, approved_by=by)
        self.state = "approved"
        self._event("approved", granted_mem_gb=g, by=by)

    def approve(self, lease_id: str, granted_mem_gb: float | None = None) -> dict:
        with self.lock:
            if self.lease is None:
                raise LeaseError(404, "no pending lease")
            lease_id = lease_id or self.lease["lease_id"]
            g = granted_mem_gb if granted_mem_gb is not None else min(self.lease["requested_mem_gb"], self.max_mem_gb)
            self._approve_locked(lease_id, g, by="user")
            return self.lease_status(lease_id)

    def reject(self, lease_id: str, reason: str = "") -> dict:
        with self.lock:
            if self.lease is None or (lease_id and self.lease["lease_id"] != lease_id):
                raise LeaseError(404, f"unknown lease {lease_id!r}")
            if self.lease["status"] != "pending":
                raise LeaseError(409, f"lease is {self.lease['status']}; use revoke")
            self.lease.update(status="rejected", reason=reason or "rejected by the user")
            self.state = "idle"
            self._event("rejected", reason=self.lease["reason"])
            return self.lease_status()

    def commit(self, obj: dict) -> dict:
        lease_id = str(obj.get("lease_id") or "")
        with self.lock:
            if self.lease is None or self.lease["lease_id"] != lease_id:
                raise LeaseError(404, f"unknown lease {lease_id!r}")
            if self.lease["status"] in ("fetching", "ready"):
                return self.lease_status(lease_id)  # idempotent retry
            if self.lease["status"] != "approved":
                raise LeaseError(409, f"lease is {self.lease['status']}, not approved")
            a, b = _parse_layers(obj["layers"])
            stage = int(obj["stage"])
            if stage < 1:
                raise LeaseError(400, "peers serve stages >= 1; stage 0 is the coordinator")
            last = bool(obj.get("last", False))
            next_url = obj.get("next_url") or None
            if last == bool(next_url):
                raise LeaseError(400, "exactly one of last=true or next_url is required")
            # The human approved a model and a job, not a blank cheque: the commit cannot swap them.
            model = str(obj.get("model") or self.lease["model"])
            toy_mode = bool(obj.get("toy", self.lease["toy"]))
            if model != self.lease["model"] or toy_mode != self.lease["toy"]:
                raise LeaseError(409, f"commit asks for model {model!r} (toy={toy_mode}) but the approved lease is for {self.lease['model']!r} (toy={self.lease['toy']})")
            job = {
                "stage": stage, "layers": (a, b), "next_url": next_url, "last": last, "wire": obj.get("wire") or "fp32",
                "model": model, "toy": toy_mode,
                "toy_n_layers": int(obj.get("toy_n_layers") or 6), "toy_seed": int(obj.get("toy_seed") or 1234),
                "lr": obj.get("lr"), "lora_r": obj.get("lora_r"), "lora_alpha": obj.get("lora_alpha"),
            }
            self.lease.update(status="fetching", stage=stage, assigned_layers=[a, b], fetch_progress=0.0, est_peak_gb=obj.get("est_peak_gb"), next_url=next_url, last=last)
            self._touch()
            self.state = "fetching"
            self._event("commit", stage=stage, layers=f"{a}:{b}")
        threading.Thread(target=self._load, args=(lease_id, job), daemon=True, name="split-lora-load").start()
        return self.lease_status(lease_id)

    def _still(self, lease_id: str) -> bool:
        return self.lease is not None and self.lease["lease_id"] == lease_id and self.lease["status"] == "fetching"

    def _progress(self, lease_id: str, frac: float) -> None:
        with self.lock:
            if self._still(lease_id):
                self.lease["fetch_progress"] = round(max(0.0, min(1.0, frac)), 4)

    def _mem_heartbeat(self, stop: threading.Event, every: float = 15.0) -> None:
        while not stop.wait(every):
            line = memory_line()
            if line and not sys.stderr.isatty():  # notebooks and logs; a terminal has the live panel
                print(f"  {time.strftime('%H:%M:%S')}  [mem] {line}", file=sys.stderr, flush=True)

    def _load(self, lease_id: str, job: dict) -> None:
        stop = threading.Event()
        threading.Thread(target=self._mem_heartbeat, args=(stop,), daemon=True, name="split-lora-mem").start()
        try:
            self._load_segment(lease_id, job)
        finally:
            stop.set()

    def _load_segment(self, lease_id: str, job: dict) -> None:
        try:
            seg = self._build_segment(lease_id, job)
            from .node import StageNode

            node = StageNode(seg, job["stage"], next_url=job["next_url"], token=self.token, wire=job["wire"], save_dir=self.save_dir, timeout=self.timeout, retries=self.retries, name=self.name)
            with self.lock:
                if not self._still(lease_id):  # revoked while loading: drop it
                    node = seg = None
                    free_accelerator_memory()
                    return
                self.node = node
                self.lease.update(status="ready", fetch_progress=1.0, segment=seg.info())
                self.state = "ready"
                self._event("ready", stage=job["stage"], layers="%d:%d" % job["layers"])
        except Exception as exc:
            with self.lock:
                if self._still(lease_id):
                    self.lease.update(status="error", error=f"{type(exc).__name__}: {exc}")
                    self.state = "error"
                    self._event("error", error=str(exc))

    def _segment_backend(self, toy_mode: bool) -> str:
        if self.backend == "mlx":
            import importlib.util

            if importlib.util.find_spec("mlx") is not None:
                return "mlx"
            if toy_mode:
                return "torch"  # toy on a machine without MLX (CI, Linux): same weights, torch math
            raise RuntimeError("backend mlx requested but mlx is not installed (pip install 'split-lora[mlx]')")
        if self.backend == "cuda" and not toy_mode:
            import torch

            if not torch.cuda.is_available():  # a real slice on CPU is float32, unquantized: several times the planned memory and time
                raise RuntimeError(f"backend cuda, but torch {torch.__version__} sees no GPU on this machine (CPU-only build, or no accelerator enabled)")
        return "torch"

    def _build_segment(self, lease_id: str, job: dict):
        from . import toy
        from .stages import build_segment

        be = self._segment_backend(job["toy"])
        if job["toy"]:
            cfg = toy.ToyConfig(n_layers=job["toy_n_layers"], seed=job["toy_seed"])
            self._progress(lease_id, 1.0)
            return build_segment(be, job["layers"], toy_cfg=cfg, lora_r=job["lora_r"], lora_alpha=job["lora_alpha"], lr=job["lr"])
        path = self._resolve_slice(lease_id, job["model"], *job["layers"])
        return build_segment(be, job["layers"], model=str(path), lora_r=job["lora_r"], lora_alpha=job["lora_alpha"], lr=job["lr"])

    def _repo_for(self, model: str) -> str:
        from .planner import preset_for

        spec = preset_for(model)  # "qwen3.8-27b" or any of its repos -> the checkpoint for MY backend
        repo = spec.repo_for(self.backend) if spec is not None else None
        return repo or model

    def _resolve_slice(self, lease_id: str, model: str, a: int, b: int) -> Path:
        """A matching fetched slice in --model-cache; else fetch only layers a:b (HTTP Range).

        ``model`` comes from the network, so it is never treated as a local path (``request`` refuses those)."""
        repo = self._repo_for(model)
        if self.model_cache is not None and self.model_cache.is_dir():
            for cand in [self.model_cache, *sorted(x for x in self.model_cache.iterdir() if x.is_dir())]:
                marker = cand / "split_lora_fetch.json"
                if marker.is_file():
                    try:
                        m = json.loads(marker.read_text())
                    except Exception:
                        continue
                    if m.get("layers") == [a, b] and m.get("repo") == repo:
                        self._progress(lease_id, 1.0)
                        return cand
        from . import fetch

        out = (self.model_cache / repo.replace("/", "--") / f"layers_{a}_{b}") if self.model_cache else fetch.default_dir(repo, a, b)

        def on_progress(done: int, total: int) -> None:
            self._progress(lease_id, done / max(1, total))

        fetch.fetch(fetch.Source(repo), a, b, out, progress=False, on_progress=on_progress)
        return out

    def _unmount(self) -> None:
        node, self.node = self.node, None
        if node is not None:
            worker = getattr(node.seg, "_worker", None)
            node.seg = None
            node.down = None
            if worker is not None:
                try:
                    worker.shutdown(wait=False)
                except Exception:
                    pass
        del node
        free_accelerator_memory()

    def release(self, lease_id: str | None, how: str = "released", require_id: bool = False) -> dict:
        """``require_id``: remote callers must name the lease (only its requester knows the id);
        the local Gadget may revoke whatever is current."""
        with self.lock:
            if require_id and not lease_id:
                raise LeaseError(400, "lease_id is required")
            if self.lease is None or (lease_id and self.lease["lease_id"] != lease_id):
                raise LeaseError(404, f"unknown lease {lease_id!r}")
            if self.lease["status"] in ACTIVE or self.lease["status"] == "error":
                self.lease.update(status=how)
                self._event(how)
            self._unmount()
            self.state = "idle"
            return self.lease_status()

    # ---- stage plumbing --------------------------------------------------
    def stage_node(self):
        with self.lock:
            return self.node

    def count_stage(self, path: str) -> None:
        with self.lock:
            self.last_stage_t = time.time()
            self._touch()  # training traffic keeps the lease alive
            if path in ("/step", "/forward"):
                self.steps_served += 1

    # ---- HTTP ------------------------------------------------------------
    def _handler_cls(self):
        agent = self

        class H(JSONHandler):
            def _local_ok(self) -> bool:
                if self.client_address[0] not in LOOPBACK or any(self.headers.get(h) for h in PROXY_HEADERS):
                    return False
                host = (self.headers.get("Host") or "").strip()
                hostname = urlsplit("//" + host).hostname if host else ""
                if hostname not in LOOPBACK_HOSTS:
                    return False
                origin = self.headers.get("Origin")
                if origin and urlsplit(origin).hostname not in LOOPBACK_HOSTS:
                    return False
                return True

            def _forbid(self) -> None:
                self._drain()
                self._json(403, {"error": "forbidden", "detail": "/ui and /local/* only answer on 127.0.0.1"})

            def _body_json(self) -> dict | None:
                body = self._read_body(allow_empty=True)
                if body is None:
                    return None
                if not body:
                    return {}
                try:
                    obj = json.loads(body)
                    if not isinstance(obj, dict):
                        raise ValueError("expected a JSON object")
                    return obj
                except ValueError as exc:
                    self._json(400, {"error": "bad_json", "detail": str(exc)})
                    return None

            def _guard(self, fn, *args) -> None:
                try:
                    self._json(200, fn(*args))
                except LeaseError as exc:
                    self._json(exc.status, {"error": "lease", "detail": str(exc)})
                except (KeyError, ValueError, TypeError) as exc:
                    self._json(400, {"error": "bad_request", "detail": repr(exc)})

            def do_GET(self) -> None:
                u = urlsplit(self.path)
                path = u.path.rstrip("/") or "/"
                if path in ("/ui", "/") or path.startswith("/local/"):
                    if not self._local_ok():
                        return self._forbid()
                    if path in ("/ui", "/"):
                        from .gadget_ui import render

                        body = render(agent.port).encode()
                        return self._send(200, body, "text/html; charset=utf-8", {"Cache-Control": "no-store"})
                    if path in ("/local/state", "/local/info"):
                        return self._json(200, agent.local_state())
                    return self._json(404, {"error": "not_found"})
                if not self._authorized(agent.token):
                    return
                if path == "/agent/info":
                    return self._json(200, agent.info())
                if path == "/lease/status":
                    lid = (parse_qs(u.query).get("lease_id") or [None])[0]
                    return self._guard(agent.lease_status, lid)
                if path == "/health":
                    node = agent.stage_node()
                    if node is None:
                        return self._json(503, {"ok": False, "error": "no_stage", "detail": f"agent {agent.name} is {agent.current_state()}; no slice mounted", "agent": agent.name})
                    code, body, ctype = stage_get(node, path)
                    return self._send(code, body, ctype)
                self._json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                path = urlsplit(self.path).path.rstrip("/")
                if path.startswith("/local/"):
                    if not self._local_ok():
                        return self._forbid()
                    if "application/json" not in (self.headers.get("Content-Type") or ""):
                        self._drain()
                        return self._json(415, {"error": "json_required"})
                    obj = self._body_json()
                    if obj is None:
                        return
                    lid = obj.get("lease_id")
                    if path == "/local/approve":
                        g = obj.get("granted_mem_gb")
                        return self._guard(agent.approve, lid, None if g is None else float(g))
                    if path == "/local/reject":
                        return self._guard(agent.reject, lid, str(obj.get("reason") or ""))
                    if path == "/local/revoke":
                        return self._guard(agent.release, lid, "revoked")
                    return self._json(404, {"error": "not_found"})
                if not self._authorized(agent.token):
                    return
                if path in STAGE_POST_PATHS:
                    body = self._read_body()
                    if body is None:
                        return
                    node = agent.stage_node()
                    if node is None:
                        return self._json(503, {"error": "no_stage", "detail": f"agent {agent.name} is {agent.current_state()}; no slice mounted"})
                    agent.count_stage(path)
                    code, out, ctype = stage_post(node, path, body)
                    agent.count_stage("")  # refresh the activity clock after long steps
                    return self._send(code, out, ctype)
                obj = self._body_json()
                if obj is None:
                    return
                if path == "/lease/request":
                    return self._guard(agent.request, obj)
                if path == "/lease/commit":
                    return self._guard(agent.commit, obj)
                if path == "/lease/release":
                    return self._guard(agent.release, obj.get("lease_id"), "released", True)
                self._json(404, {"error": "not_found"})

        return H


def open_gadget(port: int) -> None:
    if platform.system() == "Darwin":
        try:
            subprocess.Popen(["open", f"http://127.0.0.1:{port}/ui"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
