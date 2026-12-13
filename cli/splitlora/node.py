"""Node agent: what `splitlora join` runs on every machine that lends its hardware.

It reports its hardware, waits for assignments and launches the engine's stage processes.
A node never starts work on its own: only the admin decides what runs.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import shutil
import socket
import sys

from rich.console import Console
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from . import engine

console = Console()
TUNNEL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def lan_ip() -> str:
    with contextlib.suppress(Exception), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    return "127.0.0.1"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def build_command(msg: dict, hw: dict, port: int) -> tuple[list[str], str | None]:
    """Return (argv, cwd) for this stage."""
    py = sys.executable
    stage = msg["stage"]
    steps = str(msg.get("steps") or 20)
    if msg.get("engine") == "sim":
        if stage == "tail":
            return [py, "-m", "splitlora.sim", "tail", "--port", str(port)], None
        return [py, "-m", "splitlora.sim", "head", "--url", msg["url"], "--steps", steps], None

    toy = msg["model"] == "toy"
    backend = "toy" if toy else "hf"
    lr = str(msg.get("lr") or (1e-2 if toy else 1e-4))
    common = ["--backend", backend, "--split-k", str(msg["split_k"]), "--lr", lr]
    if toy:
        common += ["--n-layers", str(msg["n_layers"]), "--lora-b-init-std", "0.02"]
    else:
        common += ["--model", msg["hf_repo"], "--device", hw["device"], "--dtype", hw["dtype"],
                   "--grad-ckpt", "--lora-r", "16", "--lora-alpha", "32"]
    if stage == "tail":
        argv = [py, str(engine.script("stage1_server.py")), *common, "--host", "0.0.0.0", "--port", str(port)]
    else:
        argv = [py, str(engine.script("stage0_client.py")), *common, "--url", msg["url"],
                "--wire", msg.get("wire") or "fp16", "--steps", steps,
                "--batch", str(msg.get("batch") or (4 if toy else 1)), "--seq", str(msg.get("seq") or (16 if toy else 256))]
        if msg.get("data") and not toy:
            argv += ["--text-file", msg["data"]]
    return argv, str(engine.engine_dir())


class Agent:
    def __init__(self, ws_url: str, code: str, hw: dict, roles: list[str], max_gib: float | None, public_url: str | None, tunnel: bool):
        self.ws_url, self.code, self.hw, self.roles, self.max_gib = ws_url, code, hw, roles, max_gib
        self.public_url, self.tunnel = public_url, tunnel
        self.ws = None
        self.procs: list[asyncio.subprocess.Process] = []
        self.task: asyncio.Task | None = None
        self.stopping = False

    async def send(self, msg: dict) -> None:
        with contextlib.suppress(ConnectionClosed):
            await self.ws.send(json.dumps(msg))

    async def run(self) -> None:
        async with connect(self.ws_url, max_size=2**22, ping_interval=20, open_timeout=20) as ws:
            self.ws = ws
            await self.send({"type": "hello_node", "code": self.code, "hw": self.hw, "roles": self.roles, "max_gib": self.max_gib})
            async for raw in ws:
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind == "error":
                    console.print(f"[red]✗ {msg.get('msg')}[/red]")
                    return
                if kind == "welcome":
                    console.print(f"[green]✓[/green] Conectado a [bold]{msg['cluster']}[/bold] como [bold]{msg['node_id']}[/bold]. Esperando trabajos… [dim](Ctrl+C para salir)[/dim]")
                elif kind == "assign":
                    self.task = asyncio.create_task(self.run_stage(msg))
                elif kind == "stop":
                    await self.stop_all()
                    console.print("[yellow]■ Trabajo detenido. Esperando trabajos…[/yellow]")
                elif kind == "kicked":
                    console.print("[yellow]El admin sacó esta máquina del cluster.[/yellow]")
                    return

    async def stop_all(self) -> None:
        self.stopping = True
        for p in self.procs:
            if p.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    p.terminate()
        for p in self.procs:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(p.wait(), timeout=5)
        self.procs.clear()

    async def start_tunnel(self, port: int) -> str:
        if not shutil.which("cloudflared"):
            raise RuntimeError("--tunnel necesita cloudflared instalado")
        p = await asyncio.create_subprocess_exec("cloudflared", "tunnel", "--url", f"http://localhost:{port}",
                                                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        self.procs.append(p)
        while True:
            line = (await asyncio.wait_for(p.stdout.readline(), timeout=60)).decode(errors="replace")
            if not line:
                raise RuntimeError("cloudflared terminó sin dar una URL")
            m = TUNNEL_RE.search(line)
            if m:
                return m.group(0)

    async def run_stage(self, msg: dict) -> None:
        stage, job = msg["stage"], msg["job_id"]
        self.stopping = False
        port = free_port()
        what = "capas {}–{} de {}".format(msg["start"], msg["end"] - 1, msg["model"])
        console.print(f"[cyan]▶ {job}:[/cyan] entrenando {what} [dim](stage {stage})[/dim]")
        try:
            argv, cwd = build_command(msg, self.hw, port)
        except Exception as exc:
            await self.send({"type": "stage_done", "job_id": job, "stage": stage, "rc": 1, "error": str(exc)})
            return
        proc = await asyncio.create_subprocess_exec(*argv, cwd=cwd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        self.procs.append(proc)
        tail_lines: list[str] = []
        ready_sent = False
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            text = raw.decode(errors="replace").rstrip()
            tail_lines = (tail_lines + [text])[-15:]
            try:
                line = json.loads(text)
            except json.JSONDecodeError:
                continue
            if not isinstance(line, dict):
                continue
            if stage == "tail" and not ready_sent and "listening" in line:
                try:
                    url = self.public_url or (await self.start_tunnel(port) if self.tunnel else f"http://{lan_ip()}:{port}")
                except Exception as exc:
                    await self.send({"type": "stage_done", "job_id": job, "stage": stage, "rc": 1, "error": str(exc)})
                    await self.stop_all()
                    return
                ready_sent = True
                await self.send({"type": "stage_ready", "job_id": job, "url": url})
                console.print(f"  [dim]stage listo en {url}[/dim]")
            if "step" in line:
                console.print(f"  paso {line['step']:>4}  loss {line.get('loss', float('nan')):.4f}")
            await self.send({"type": "log", "job_id": job, "stage": stage, "line": line})
        rc = await proc.wait()
        if self.stopping:
            return  # stopped by the coordinator: already reported
        err = None if rc == 0 else "\n".join(tail_lines[-5:])
        await self.send({"type": "stage_done", "job_id": job, "stage": stage, "rc": rc, "error": err})
        mark = "[green]✓[/green]" if rc == 0 else f"[red]✗ (rc={rc})[/red]"
        console.print(f"{mark} {job}: stage {stage} terminado. Esperando trabajos…")
        if rc != 0 and err:
            console.print(f"[dim]{err}[/dim]")
