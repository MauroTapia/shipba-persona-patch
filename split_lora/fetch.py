"""Download only the tensors a stage needs, with HTTP Range requests.

For a Hugging Face repo with ``model.safetensors.index.json``:

1. GET ``config.json`` and the index (small).
2. For every shard that holds a needed tensor, Range-read 8 bytes (header
   length N) and then N bytes (the JSON header) to learn each tensor's byte span.
3. Range-download only the needed spans (adjacent spans are merged) and
   stream them into a local, valid safetensors file with the same shard name
   and a rewritten header.
4. Write a filtered ``model.safetensors.index.json`` plus config/tokenizer files.

Needed = decoder layers ``[a, b)`` + ``embed_tokens`` if ``a == 0`` (or tied
head on the last stage) + final ``norm`` and ``lm_head`` if ``b == n_layers``.

Auth: ``HF_TOKEN`` (or ``HUGGING_FACE_HUB_TOKEN``, or the token file of
``huggingface-cli login``). Endpoint: ``HF_ENDPOINT`` or ``--endpoint``.
The Authorization header is dropped when a redirect leaves the origin host
(HF redirects file downloads to a CDN with signed URLs).
"""

from __future__ import annotations

import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, urlsplit

from . import hf_keys, safetensors_io

SMALL_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
    "chat_template.json",
    "added_tokens.json",
)
CHUNK = 1 << 20


class FetchError(RuntimeError):
    pass


def hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    p = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
    return p.read_text().strip() if p.exists() else None


class _Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urlsplit(newurl).netloc != urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_Redirect)


@dataclass
class Source:
    repo: str
    revision: str = "main"
    endpoint: str = ""
    token: str | None = None
    timeout: float = 60.0
    retries: int = 5

    def __post_init__(self) -> None:
        self.endpoint = (self.endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
        if self.token is None:
            self.token = hf_token()

    def url(self, filename: str) -> str:
        return f"{self.endpoint}/{self.repo}/resolve/{quote(self.revision, safe='')}/{quote(filename)}"

    def _open(self, filename: str, start: int | None = None, end: int | None = None):
        headers = {"User-Agent": "split-lora-fetch"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if start is not None:
            headers["Range"] = f"bytes={start}-{end - 1}"
        req = urllib.request.Request(self.url(filename), headers=headers)
        r = _OPENER.open(req, timeout=self.timeout)
        if start is not None and r.status != 206:
            r.close()
            raise FetchError(f"server ignored the Range header for {filename} (HTTP {r.status}); refusing to download the whole file")
        return r

    def get(self, filename: str, start: int | None = None, end: int | None = None) -> bytes:
        last = None
        for attempt in range(self.retries + 1):
            try:
                with self._open(filename, start, end) as r:
                    data = r.read()
                if start is not None and len(data) != end - start:
                    raise FetchError(f"short read for {filename} [{start},{end}): got {len(data)} bytes")
                return data
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    raise FetchError(f"{exc.code} for {self.url(filename)}: gated or private repo? set HF_TOKEN") from exc
                if exc.code == 404:
                    raise FileNotFoundError(self.url(filename)) from exc
                last = exc
            except (urllib.error.URLError, OSError, FetchError) as exc:
                if isinstance(exc, FetchError) and "Range" in str(exc):
                    raise
                last = exc
            time.sleep(min(30, 2**attempt))
        raise FetchError(f"giving up on {filename}: {last!r}")

    def stream_to(self, filename: str, start: int, end: int, out) -> int:
        """Copy bytes [start, end) of a remote file into ``out``; resumes within the span on errors."""
        pos, last = start, None
        for attempt in range(self.retries + 1):
            try:
                with self._open(filename, pos, end) as r:
                    while pos < end:
                        buf = r.read(min(CHUNK, end - pos))
                        if not buf:
                            raise FetchError("connection closed early")
                        out.write(buf)
                        pos += len(buf)
                return end - start
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403, 404):
                    raise FetchError(f"HTTP {exc.code} for {filename}") from exc
                last = exc
            except (urllib.error.URLError, OSError, FetchError) as exc:
                if isinstance(exc, FetchError) and "Range" in str(exc):
                    raise
                last = exc
            time.sleep(min(30, 2**attempt))
        raise FetchError(f"giving up on {filename} [{start},{end}): {last!r}")


@dataclass
class ShardPlan:
    name: str
    header_len: int
    data_start: int
    file_size: int
    metadata: dict
    tensors: dict  # name -> entry (all tensors of the shard)
    keep: list = field(default_factory=list)  # names, sorted by source offset
    spans: list = field(default_factory=list)  # absolute [start, end) byte ranges

    @property
    def needed_bytes(self) -> int:
        return sum(e - s for s, e in self.spans)


@dataclass
class Plan:
    repo: str
    revision: str
    layers: tuple[int, int]
    n_layers: int
    tied: bool
    shards: list[ShardPlan]
    total_tensor_bytes: int
    total_file_bytes: int | None
    config: dict

    @property
    def needed_bytes(self) -> int:
        return sum(s.needed_bytes for s in self.shards)

    @property
    def header_bytes(self) -> int:
        return sum(8 + s.header_len for s in self.shards)

    @property
    def n_tensors(self) -> int:
        return sum(len(s.keep) for s in self.shards)

    def summary(self) -> dict:
        return {
            "repo": self.repo,
            "revision": self.revision,
            "layers": list(self.layers),
            "n_layers": self.n_layers,
            "tied_embeddings": self.tied,
            "shards_touched": len(self.shards),
            "tensors": self.n_tensors,
            "bytes_needed": self.needed_bytes,
            "bytes_headers": self.header_bytes,
            "bytes_total_tensors": self.total_tensor_bytes,
            "fraction": round(self.needed_bytes / max(1, self.total_tensor_bytes), 4),
            "range_requests": sum(len(s.spans) for s in self.shards) + 2 * len(self.shards),
        }


def _merge(spans: list[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in sorted(spans):
        if out and s - out[-1][1] <= max_gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def _read_header(src: Source, shard: str) -> tuple[int, dict, dict]:
    (n,) = struct.unpack("<Q", src.get(shard, 0, 8))
    if n > 100 * (1 << 20):
        raise FetchError(f"{shard}: header length {n} looks wrong")
    tensors, meta = safetensors_io.parse_header(src.get(shard, 8, 8 + n))
    return n, tensors, meta


def plan(src: Source, a: int, b: int | None = None, max_gap: int = 0) -> Plan:
    cfg = json.loads(src.get("config.json"))
    n = hf_keys.num_layers(cfg)
    b = n if b is None else b
    if not 0 <= a < b <= n:
        raise FetchError(f"--layers {a}:{b} invalid: the model has {n} layers")
    tied = hf_keys.is_tied(cfg)
    try:
        index = json.loads(src.get("model.safetensors.index.json"))
        wmap = index["weight_map"]
        total = int(index.get("metadata", {}).get("total_size", 0)) or None
    except FileNotFoundError:
        wmap, total = None, None
    if wmap is None:
        shard_names = ["model.safetensors"]
    else:
        shard_names = sorted({f for k, f in wmap.items() if hf_keys.needed(k, a, b, n, tied)})
    shards = []
    total_from_headers = 0
    for name in shard_names:
        hlen, tensors, meta = _read_header(src, name)
        keep = sorted((k for k in tensors if hf_keys.needed(k, a, b, n, tied)), key=lambda k: tensors[k]["data_offsets"][0])
        start = 8 + hlen
        spans = _merge([(start + tensors[k]["data_offsets"][0], start + tensors[k]["data_offsets"][1]) for k in keep], max_gap)
        size = start + max((e["data_offsets"][1] for e in tensors.values()), default=0)
        total_from_headers += size - start
        if keep:
            shards.append(ShardPlan(name, hlen, start, size, meta, tensors, keep, spans))
    if not shards:
        raise FetchError("no tensors matched; is this a decoder-only text model?")
    return Plan(src.repo, src.revision, (a, b), n, tied, shards, total or total_from_headers, None, cfg)


def _write_shard(src: Source, sp: ShardPlan, out_dir: Path) -> int:
    dst = out_dir / sp.name
    entries, off = {}, 0
    for k in sp.keep:
        e = sp.tensors[k]
        nb = e["data_offsets"][1] - e["data_offsets"][0]
        entries[k] = {"dtype": e["dtype"], "shape": e["shape"], "data_offsets": [off, off + nb]}
        off += nb
    header = safetensors_io.build_header(entries, sp.metadata)
    if dst.exists() and dst.stat().st_size == len(header) + off:
        with open(dst, "rb") as f:
            if f.read(len(header)) == header:
                return 0  # already complete
    tmp = dst.with_suffix(dst.suffix + ".part")
    got = 0
    with open(tmp, "wb") as f:
        f.write(header)
        # spans are merged; walk tensors in offset order and copy span by span
        for s, e in sp.spans:
            got += src.stream_to(sp.name, s, e, f)
    if tmp.stat().st_size != len(header) + off:
        raise FetchError(f"{sp.name}: wrote {tmp.stat().st_size} bytes, expected {len(header) + off} (non-adjacent spans need max_gap=0)")
    os.replace(tmp, dst)
    return got


def fetch(src: Source, a: int, b: int | None, out_dir: str | Path, workers: int = 4, progress: bool = True, on_progress=None) -> dict:
    """Download layers ``[a, b)`` into ``out_dir``. ``on_progress(done_bytes, total_bytes)`` is called per shard."""
    # spans must be exact (max_gap=0) so the local file is the concatenation of the kept tensors
    p = plan(src, a, b, max_gap=0)
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for fn in SMALL_FILES:
        try:
            (out / fn).write_bytes(src.get(fn))
        except (FileNotFoundError, FetchError):
            pass
    done = [0]
    if on_progress is not None:
        on_progress(0, p.needed_bytes)

    def one(sp: ShardPlan) -> int:
        n = _write_shard(src, sp, out)
        done[0] += sp.needed_bytes
        if on_progress is not None:
            on_progress(done[0], p.needed_bytes)
        if progress:
            print(f"  {sp.name}: {len(sp.keep)} tensors, {sp.needed_bytes / 1e9:.2f} GB ({done[0] / max(1, p.needed_bytes):.0%} of slice)", file=sys.stderr, flush=True)
        return n

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        downloaded = sum(ex.map(one, p.shards))
    wmap = {k: sp.name for sp in p.shards for k in sp.keep}
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": p.needed_bytes, "split_lora": {"repo": p.repo, "revision": p.revision, "layers": list(p.layers)}}, "weight_map": wmap}, indent=1)
    )
    info = {**p.summary(), "out": str(out), "bytes_downloaded_now": downloaded, "seconds": round(time.time() - t0, 1)}
    (out / "split_lora_fetch.json").write_text(json.dumps(info, indent=1))
    return info


def default_dir(repo: str, a: int, b: int) -> Path:
    base = Path(os.environ.get("SPLIT_LORA_HOME", Path.home() / ".cache" / "split-lora"))
    return base / repo.replace("/", "--") / f"layers_{a}_{b}"
