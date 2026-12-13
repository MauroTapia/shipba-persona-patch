"""splitlora CLI.

Admin (decides what runs):   init · status · plan · train · stop · kick
Provider (lends hardware):   join
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import typer
from rich.console import Console
from rich.prompt import Confirm, Prompt
from rich.table import Table
from websockets.asyncio.client import connect

from . import __version__, coordinator, hardware, invite, planner
from .node import Agent, lan_ip

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Juntá tus máquinas en un cluster y entrená modelos que no entran en ninguna sola.")
console = Console()


def home() -> Path:
    return Path(os.environ.get("SPLITLORA_HOME", Path.home() / ".splitlora"))


def admin_cfg() -> dict:
    path = home() / "admin.json"
    if not path.exists():
        console.print("[red]✗ Esta máquina no es admin de ningún cluster.[/red] Corré [bold]splitlora init[/bold] primero.")
        raise typer.Exit(1)
    return json.loads(path.read_text())


# ------------------------------------------------------------------ admin client
async def _admin(send: list[dict] | None = None, until=None, on_msg=None) -> None:
    cfg = admin_cfg()
    async with connect(cfg["local_ws"], max_size=2**22, open_timeout=10) as ws:
        await ws.send(json.dumps({"type": "hello_admin", "token": cfg["token"]}))
        first = json.loads(await ws.recv())
        if first.get("type") == "error":
            console.print(f"[red]✗ {first['msg']}[/red]")
            raise typer.Exit(1)
        for m in send or []:
            await ws.send(json.dumps(m))
        async for raw in ws:
            msg = json.loads(raw)
            if on_msg:
                on_msg(msg)
            if until and until(msg):
                return


def _request(msg: dict, reply_type: str) -> dict:
    out: dict = {}

    def until(m):
        if m.get("type") in (reply_type, "error"):
            out.update(m)
            return True
        return False

    try:
        asyncio.run(_admin([msg], until=until))
    except OSError:
        console.print("[red]✗ No hay coordinador corriendo.[/red] ¿Está abierta la terminal de [bold]splitlora init[/bold]?")
        raise typer.Exit(1)
    if out.get("type") == "error":
        console.print(f"[red]✗ {out['msg']}[/red]")
        raise typer.Exit(1)
    return out


def _nodes_table(nodes: list[dict]) -> Table:
    t = Table(box=None, header_style="bold dim", pad_edge=False)
    for col in ("NODO", "HARDWARE", "BACKEND", "MEMORIA USABLE", "PRESTA PARA", "ESTADO"):
        t.add_column(col)
    for n in nodes:
        t.add_row(n["id"], n.get("label") or "", n.get("backend") or "", f"{n['usable_gib']:.1f} GiB",
                  ", ".join("entrenar" if r == "train" else "inferencia" for r in n["roles"]),
                  f"[yellow]{n['busy']}[/yellow]" if n.get("busy") else "[green]listo[/green]")
    return t


def _print_plan(p: dict) -> None:
    console.print(f"\n[bold]{p['model']}[/bold] · {p['n_layers']} capas · base {p['quant']}")
    if p.get("single_node"):
        need = next(iter(p["single_node"].values()))
        if p["model"] != "toy":
            console.print(f"  En un solo nodo necesita [bold]{need:.1f} GiB[/bold].")
    if p["stages"]:
        t = Table(box=None, header_style="bold dim", pad_edge=False)
        for col in ("NODO", "CAPAS", "NECESITA", "TIENE", ""):
            t.add_column(col)
        for s in p["stages"]:
            need = f"{s['need_gib']:.1f} GiB" if s.get("need_gib") is not None else "—"
            ok = s.get("need_gib") is None or s["need_gib"] <= s["usable_gib"]
            t.add_row(s["node_id"], f"{s['start']}–{s['end'] - 1}", need, f"{s['usable_gib']:.1f} GiB", "[green]entra[/green]" if ok else "[red]no entra[/red]")
        console.print(t)
    color = "green" if p["ok"] else "red"
    console.print(f"[{color}]{p['note']}[/{color}]\n")


# ------------------------------------------------------------------ commands
@app.command()
def init(
    name: str = typer.Option(None, "--name", help="Nombre del cluster"),
    port: int = typer.Option(8787, "--port"),
    tunnel: bool = typer.Option(False, "--tunnel", help="Exponer el coordinador con cloudflared (nodos fuera de tu red, como Kaggle)"),
    public_url: str = typer.Option(None, "--public-url", help="URL pública del coordinador, si ya la tenés"),
):
    """[admin] Crea un cluster y deja corriendo el coordinador."""
    console.print(f"[bold]splitlora[/bold] {__version__}\n")
    name = name or Prompt.ask("Nombre del cluster", default="mi-cluster")
    code, token = invite.new_code(), invite.new_admin_token()
    tunnel_proc = None
    if public_url:
        url = public_url
    elif tunnel:
        if not shutil.which("cloudflared"):
            console.print("[red]✗ --tunnel necesita cloudflared.[/red] macOS: brew install cloudflared")
            raise typer.Exit(1)
        tunnel_proc = subprocess.Popen(["cloudflared", "tunnel", "--url", f"http://localhost:{port}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        url = None
        with console.status("Abriendo túnel…"):
            for line in tunnel_proc.stdout:
                m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
                if m:
                    url = m.group(0)
                    break
        if not url:
            console.print("[red]✗ cloudflared no devolvió una URL.[/red]")
            raise typer.Exit(1)
    else:
        url = f"http://{lan_ip()}:{port}"

    token_inv = invite.encode(invite.to_ws(url), code)
    home().mkdir(parents=True, exist_ok=True)
    (home() / "admin.json").write_text(json.dumps({"cluster": name, "code": code, "token": token, "local_ws": f"ws://127.0.0.1:{port}", "invite": token_inv}))

    console.print(f"[green]✓[/green] Cluster [bold]{name}[/bold] creado · código [bold]{code}[/bold]")
    console.print("\nEn cada máquina que preste hardware:")
    console.print(f"  [bold cyan]splitlora join {token_inv}[/bold cyan]\n")
    console.print("[dim]Dejá esta terminal abierta. En otra: splitlora status · splitlora plan · splitlora train[/dim]\n")

    def on_event(msg: dict) -> None:
        k = msg["kind"]
        if k == "node_joined":
            n = msg["node"]
            console.print(f"[green]+[/green] {n['id']} se sumó · {n['label']} · {n['usable_gib']:.1f} GiB")
        elif k == "node_left":
            console.print(f"[yellow]-[/yellow] {msg['node_id']} salió")
        elif k == "job_started":
            console.print(f"[cyan]▶[/cyan] {msg['job']['id']}: entrenando {msg['job']['model']}")
        elif k == "job_finished":
            console.print(f"[cyan]■[/cyan] {msg['job']['id']}: {msg['job']['status']} {msg.get('reason') or ''}")

    try:
        asyncio.run(coordinator.run(name, code, token, "0.0.0.0", port, on_event=on_event))
    except KeyboardInterrupt:
        console.print("\nCluster cerrado.")
    finally:
        if tunnel_proc:
            tunnel_proc.terminate()


@app.command()
def join(
    token: str = typer.Argument(..., help="Token de invitación (sl_…) que te pasó el admin"),
    roles: str = typer.Option(None, "--for", help="train, infer o train,infer"),
    max_gib: float = typer.Option(None, "--max-mem", help="Memoria máxima a prestar, en GiB"),
    tunnel: bool = typer.Option(False, "--tunnel", help="Exponer los stages con cloudflared (Kaggle y otras redes cerradas)"),
    public_url: str = typer.Option(None, "--public-url", help="URL pública para los stages de esta máquina"),
    yes: bool = typer.Option(False, "--yes", "-y", help="No preguntar"),
):
    """[prestador] Suma esta máquina a un cluster."""
    try:
        url, code = invite.decode(token)
    except ValueError as exc:
        console.print(f"[red]✗ {exc}[/red]")
        raise typer.Exit(1)
    hw = hardware.detect()
    console.print(f"Detectado: [bold]{hw['label']}[/bold] · {hw['backend']} · {hw['usable_gib']:.1f} GiB usables")
    if roles is None:
        roles = "train,infer" if yes else {"1": "train,infer", "2": "train", "3": "infer"}[
            Prompt.ask("¿Para qué prestás esta máquina? [1] entrenar e inferencia [2] solo entrenar [3] solo inferencia", choices=["1", "2", "3"], default="1")]
    if max_gib is None and not yes:
        max_gib = float(Prompt.ask("Memoria máxima a prestar (GiB)", default=f"{hw['usable_gib']:.0f}"))
    role_list = [r.strip() for r in roles.split(",") if r.strip()]
    agent = Agent(url, code, hw, role_list, max_gib, public_url, tunnel)
    try:
        asyncio.run(agent.run())
    except KeyboardInterrupt:
        console.print("\nSaliste del cluster.")
    except Exception as exc:  # OSError, InvalidStatus, timeouts…
        console.print(f"[red]✗ No me pude conectar al coordinador en {url} ({exc}).[/red]")
        console.print("[dim]¿Está corriendo `splitlora init`? Si el nodo está en otra red, el admin tiene que usar --tunnel.[/dim]")
        raise typer.Exit(1)
    finally:
        with contextlib.suppress(Exception):
            asyncio.run(agent.stop_all())


@app.command()
def status():
    """[admin] Nodos conectados y trabajo actual."""
    s = _request({"type": "status"}, "status")
    console.print(f"\nCluster [bold]{s['cluster']}[/bold] · {len(s['nodes'])} nodo(s)\n")
    if s["nodes"]:
        console.print(_nodes_table(s["nodes"]))
    else:
        console.print("[dim]Todavía no hay nodos. Pasales el comando de join.[/dim]")
    if s["job"]:
        j = s["job"]
        last = j["last"]
        extra = f" · paso {last['step']}/{j['steps']} · loss {last['loss']:.4f}" if last.get("step") else ""
        console.print(f"\nTrabajo [bold]{j['id']}[/bold]: {j['model']} · {j['status']}{extra}")
    console.print()


@app.command()
def plan(model: str = typer.Argument(None), quant: str = typer.Option("bf16", "--quant", help="bf16 o q4")):
    """[admin] ¿Entra? ¿Cómo lo parto?"""
    model = model or Prompt.ask("Modelo", choices=planner.available_models(), default="qwen2.5-7b")
    p = _request({"type": "plan", "model": model, "quant": quant}, "plan")["plan"]
    _print_plan(p)


@app.command()
def train(
    model: str = typer.Argument(None),
    data: str = typer.Option(None, "--data", help="Archivo de texto, en la máquina que tiene el primer tramo"),
    steps: int = typer.Option(None, "--steps"),
    quant: str = typer.Option("bf16", "--quant"),
    engine_name: str = typer.Option("real", "--engine", help="real o sim (simulado, sin GPU)"),
    force_split: bool = typer.Option(False, "--force-split", help="Partir aunque entre en un nodo (demo)"),
    yes: bool = typer.Option(False, "--yes", "-y"),
):
    """[admin] Entrena un LoRA partido entre los nodos del cluster."""
    if not yes and Prompt.ask("¿Qué querés hacer? [1] entrenar [2] inferencia", choices=["1", "2"], default="1") == "2":
        console.print("[yellow]Inferencia: próximamente. La idea es entrenar partido y servir el adapter en una sola máquina.[/yellow]")
        raise typer.Exit(0)
    model = model or Prompt.ask("Modelo", choices=planner.available_models(), default="qwen2.5-7b")
    if model != "toy" and data is None and not yes:
        data = Prompt.ask("Datos (ruta a un .txt en la máquina del primer tramo; vacío = texto de ejemplo)", default="") or None
    steps = steps or (20 if yes else int(Prompt.ask("Pasos", default="20")))
    p = _request({"type": "plan", "model": model, "quant": quant}, "plan")["plan"]
    _print_plan(p)
    if not yes and not Confirm.ask("¿Arrancar?", default=True):
        raise typer.Exit(0)

    msg = {"type": "train", "model": model, "quant": quant, "steps": steps, "data": data, "engine": engine_name, "force_split": force_split}
    result: dict = {}

    def on_msg(m: dict) -> None:
        if m.get("type") == "error":
            console.print(f"[red]✗ {m['msg']}[/red]")
            result["status"] = "error"
            return
        if m.get("type") != "event":
            return
        k = m["kind"]
        if k == "assigned":
            console.print(f"  {m['node_id']}: capas {m['layers'][0]}–{m['layers'][1] - 1} ({m['stage']})")
        elif k == "stage_ready":
            console.print(f"  [dim]tramo final listo en {m['url']}[/dim]")
        elif k == "log" and "step" in m["line"]:
            ln = m["line"]
            console.print(f"  paso {ln['step']:>4}/{steps}  loss [bold]{ln.get('loss', float('nan')):.4f}[/bold]  "
                          f"[dim]ida y vuelta {ln.get('rtt_ms', 0):.0f} ms[/dim]")
        elif k == "job_finished":
            j = m["job"]
            result["status"] = j["status"]
            color = "green" if j["status"] == "done" else "red"
            console.print(f"[{color}]■ {j['id']}: {j['status']}[/{color}] {m.get('reason') or ''}")

    def until(m: dict) -> bool:
        return m.get("type") == "error" or (m.get("type") == "event" and m["kind"] == "job_finished")

    try:
        asyncio.run(_admin([msg], until=until, on_msg=on_msg))
    except KeyboardInterrupt:
        _request({"type": "status"}, "status")
        asyncio.run(_admin([{"type": "stop"}], until=lambda m: m.get("type") == "event" and m["kind"] == "job_finished"))
    if result.get("status") != "done":
        raise typer.Exit(1)


@app.command()
def stop():
    """[admin] Detiene el trabajo en curso."""
    asyncio.run(_admin([{"type": "stop"}], until=lambda m: m.get("type") == "event" and m["kind"] == "job_finished"))


@app.command()
def kick(node_id: str):
    """[admin] Saca un nodo del cluster."""
    asyncio.run(_admin([{"type": "kick", "node_id": node_id}, {"type": "status"}], until=lambda m: m.get("type") == "status"))
    console.print(f"{node_id} afuera.")


if __name__ == "__main__":
    app()
