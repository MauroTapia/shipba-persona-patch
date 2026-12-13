"""Control plane. One coordinator per cluster, started by the admin with `splitlora init`.

Only control messages go over this WebSocket (who is connected, what to run, logs).
Tensors travel directly between stages over the engine's own HTTP protocol.

Message types (JSON, field "type"):
  node  -> coord : hello_node {code, hw, roles, max_gib}, stage_ready {job_id, url},
                   log {job_id, stage, line}, stage_done {job_id, stage, rc}
  coord -> node  : welcome {node_id, cluster}, assign {...}, stop {job_id}, kicked
  admin -> coord : hello_admin {token}, status, plan {model, quant}, train {...}, kick {node_id}
  coord -> admin : welcome_admin, status {...}, plan {plan}, event {kind, ...}, error {msg}
A browser dashboard can be an admin: open a WebSocket and send hello_admin with the token.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import time
from dataclasses import dataclass, field

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from . import planner


@dataclass
class Node:
    id: str
    ws: ServerConnection
    hw: dict
    roles: list[str]
    max_gib: float | None
    joined: float = field(default_factory=time.time)
    busy: str | None = None  # job id

    @property
    def usable_gib(self) -> float:
        cap = self.hw.get("usable_gib", 0.0)
        return min(cap, self.max_gib) if self.max_gib else cap

    def public(self) -> dict:
        return {
            "id": self.id,
            "label": self.hw.get("label"),
            "backend": self.hw.get("backend"),
            "hostname": self.hw.get("hostname"),
            "usable_gib": self.usable_gib,
            "roles": self.roles,
            "busy": self.busy,
        }


@dataclass
class Job:
    id: str
    model: str
    plan: dict
    steps: int
    status: str = "starting"
    last: dict = field(default_factory=dict)
    started: float = field(default_factory=time.time)

    def public(self) -> dict:
        return {"id": self.id, "model": self.model, "status": self.status, "steps": self.steps, "last": self.last, "plan": self.plan}


class Coordinator:
    def __init__(self, cluster: str, code: str, admin_token: str):
        self.cluster, self.code, self.admin_token = cluster, code, admin_token
        self.nodes: dict[str, Node] = {}
        self.admins: set[ServerConnection] = set()
        self.job: Job | None = None
        self._ids = itertools.count(1)
        self._job_ids = itertools.count(1)
        self.on_event = None  # optional callback(msg) so the admin's terminal can show activity

    # ---------------------------------------------------------------- helpers
    async def send(self, ws, msg: dict) -> None:
        try:
            await ws.send(json.dumps(msg))
        except ConnectionClosed:
            pass

    async def broadcast(self, kind: str, **data) -> None:
        msg = {"type": "event", "kind": kind, "t": time.time(), **data}
        if self.on_event:
            self.on_event(msg)
        for ws in list(self.admins):
            await self.send(ws, msg)

    def status(self) -> dict:
        return {
            "type": "status",
            "cluster": self.cluster,
            "nodes": [n.public() for n in self.nodes.values()],
            "job": self.job.public() if self.job else None,
        }

    def _node_id(self, hw: dict) -> str:
        base = (hw.get("hostname") or "node").split(".")[0].lower()[:20]
        taken = set(self.nodes)
        return base if base not in taken else f"{base}-{next(self._ids)}"

    # ---------------------------------------------------------------- handler
    async def handler(self, ws: ServerConnection) -> None:
        try:
            first = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
        except Exception:
            return
        if first.get("type") == "hello_node":
            await self._node_session(ws, first)
        elif first.get("type") == "hello_admin":
            await self._admin_session(ws, first)
        else:
            await self.send(ws, {"type": "error", "msg": "primer mensaje inválido"})

    async def _node_session(self, ws: ServerConnection, hello: dict) -> None:
        if hello.get("code") != self.code:
            await self.send(ws, {"type": "error", "msg": "código de cluster incorrecto"})
            return
        node = Node(self._node_id(hello.get("hw", {})), ws, hello.get("hw", {}), hello.get("roles") or ["train", "infer"], hello.get("max_gib"))
        self.nodes[node.id] = node
        await self.send(ws, {"type": "welcome", "node_id": node.id, "cluster": self.cluster})
        await self.broadcast("node_joined", node=node.public())
        try:
            async for raw in ws:
                await self._on_node_msg(node, json.loads(raw))
        except ConnectionClosed:
            pass
        finally:
            self.nodes.pop(node.id, None)
            await self.broadcast("node_left", node_id=node.id)
            if self.job and node.busy == self.job.id and self.job.status in ("starting", "running"):
                await self._finish_job("failed", reason=f"{node.id} se desconectó")

    async def _on_node_msg(self, node: Node, msg: dict) -> None:
        kind = msg.get("type")
        job = self.job
        if not job or msg.get("job_id") != job.id:
            return
        if kind == "stage_ready":
            await self.broadcast("stage_ready", node_id=node.id, url=msg.get("url"))
            head = job.plan["stages"][0]
            await self._assign(job, head["node_id"], "head", head, url=msg["url"])
        elif kind == "log":
            line = msg.get("line") or {}
            if "step" in line:
                job.status = "running"
                job.last = line
            await self.broadcast("log", node_id=node.id, stage=msg.get("stage"), line=line)
        elif kind == "stage_done":
            await self.broadcast("stage_done", node_id=node.id, stage=msg.get("stage"), rc=msg.get("rc"))
            if msg.get("stage") == "head":
                await self._finish_job("done" if msg.get("rc") == 0 else "failed", reason=msg.get("error"))
            elif job.status in ("starting", "running"):
                await self._finish_job("failed", reason=f"el stage final terminó (rc={msg.get('rc')}): {msg.get('error') or ''}".strip())

    async def _admin_session(self, ws: ServerConnection, hello: dict) -> None:
        if hello.get("token") != self.admin_token:
            await self.send(ws, {"type": "error", "msg": "token de admin incorrecto"})
            return
        self.admins.add(ws)
        await self.send(ws, {"type": "welcome_admin", "cluster": self.cluster, "code": self.code})
        try:
            async for raw in ws:
                await self._on_admin_msg(ws, json.loads(raw))
        except ConnectionClosed:
            pass
        finally:
            self.admins.discard(ws)

    def _train_nodes(self) -> list[dict]:
        return [n.public() for n in self.nodes.values() if "train" in n.roles]

    async def _on_admin_msg(self, ws: ServerConnection, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "status":
            await self.send(ws, self.status())
        elif kind == "plan":
            try:
                p = planner.make_plan(msg["model"], self._train_nodes(), quant=msg.get("quant", "bf16"))
                await self.send(ws, {"type": "plan", "plan": p.to_dict()})
            except Exception as exc:
                await self.send(ws, {"type": "error", "msg": str(exc)})
        elif kind == "train":
            await self._start_job(ws, msg)
        elif kind == "kick":
            node = self.nodes.get(msg.get("node_id"))
            if node:
                await self.send(node.ws, {"type": "kicked"})
                await node.ws.close()
        elif kind == "stop":
            if self.job and self.job.status in ("starting", "running"):
                await self._finish_job("stopped", reason="detenido por el admin")

    # ---------------------------------------------------------------- jobs
    async def _start_job(self, ws: ServerConnection, msg: dict) -> None:
        if self.job and self.job.status in ("starting", "running"):
            await self.send(ws, {"type": "error", "msg": f"ya hay un trabajo corriendo ({self.job.id})"})
            return
        try:
            p = planner.make_plan(msg["model"], self._train_nodes(), quant=msg.get("quant", "bf16")).to_dict()
        except Exception as exc:
            await self.send(ws, {"type": "error", "msg": str(exc)})
            return
        if not p["ok"] or len(p["stages"]) < 2:
            reason = p["note"] if not p["ok"] else "entra en un nodo solo; el entrenamiento partido necesita dos (usá --force-split)"
            if not (p["ok"] and msg.get("force_split") and len(self._train_nodes()) >= 2):
                await self.send(ws, {"type": "error", "msg": reason})
                return
            nodes = self._train_nodes()[:2]
            k = p["n_layers"] // 2
            p["stages"] = [
                {"node_id": nodes[0]["id"], "start": 0, "end": k, "need_gib": None, "usable_gib": nodes[0]["usable_gib"]},
                {"node_id": nodes[1]["id"], "start": k, "end": p["n_layers"], "need_gib": None, "usable_gib": nodes[1]["usable_gib"]},
            ]
            p["note"] = "Partido a la fuerza en la mitad (demo)."
        job = Job(f"job-{next(self._job_ids)}", msg["model"], p, int(msg.get("steps", 20)))
        job.options = {k: msg.get(k) for k in ("steps", "data", "engine", "lr", "seq", "batch", "wire")}  # type: ignore[attr-defined]
        self.job = job
        await self.broadcast("job_started", job=job.public())
        tail = p["stages"][-1]
        await self._assign(job, tail["node_id"], "tail", tail)

    async def _assign(self, job: Job, node_id: str, stage: str, st: dict, url: str | None = None) -> None:
        node = self.nodes.get(node_id)
        if not node:
            await self._finish_job("failed", reason=f"{node_id} no está conectado")
            return
        node.busy = job.id
        msg = {
            "type": "assign",
            "job_id": job.id,
            "stage": stage,
            "model": job.plan["model"],
            "hf_repo": job.plan["hf_repo"],
            "n_layers": job.plan["n_layers"],
            "split_k": job.plan["stages"][0]["end"],
            "start": st["start"],
            "end": st["end"],
            "url": url,
            **{k: v for k, v in getattr(job, "options", {}).items() if v is not None},
        }
        await self.send(node.ws, msg)
        await self.broadcast("assigned", node_id=node_id, stage=stage, layers=[st["start"], st["end"]])

    async def _finish_job(self, status: str, reason: str | None = None) -> None:
        job = self.job
        if not job or job.status in ("done", "failed", "stopped"):
            return
        job.status = status
        for node in self.nodes.values():
            if node.busy == job.id:
                await self.send(node.ws, {"type": "stop", "job_id": job.id})
                node.busy = None
        await self.broadcast("job_finished", job=job.public(), reason=reason)


async def run(cluster: str, code: str, admin_token: str, host: str, port: int, on_ready=None, on_event=None) -> None:
    coord = Coordinator(cluster, code, admin_token)
    coord.on_event = on_event
    async with serve(coord.handler, host, port, max_size=2**22, ping_interval=20) as server:
        if on_ready:
            on_ready(server)
        await asyncio.get_running_loop().create_future()
