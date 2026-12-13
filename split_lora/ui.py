"""Terminal output: rich when installed (imported lazily), plain text otherwise.

The stage commands (``serve``, ``train``, ``generate``, ``status``) also have a
``mode``: ``json`` (one object per line; the default when stdout is not a TTY, so
scripts and tests keep parsing it) or ``pretty`` (what the audience reads: the
chain, one line per optimizer step, a before/after, a summary). Pick it with
``--log`` or ``SPLIT_LORA_LOG``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

SPARK = "▁▂▃▄▅▆▇█"


def resolve_mode(mode: str | None) -> str:
    mode = mode or os.environ.get("SPLIT_LORA_LOG") or "auto"
    if mode == "auto":
        return "pretty" if sys.stdout.isatty() else "json"
    return mode


def fmt_ms(ms: float | None) -> str:
    if ms is None:
        return "?"
    return f"{ms:.0f}ms" if ms < 1000 else f"{ms / 1e3:.2f}s"


def fmt_bytes(n: float) -> str:
    for unit, k in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= k:
            return f"{n / k:.2f}{unit}"
    return f"{int(n)}B"


def fmt_dur(s: float) -> str:
    if s < 10:
        return f"{s:.1f}s"
    s = round(s)
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def sparkline(xs: list[float]) -> str:
    if not xs:
        return ""
    lo, hi = min(xs), max(xs)
    span = (hi - lo) or 1.0
    return "".join(SPARK[min(len(SPARK) - 1, int((x - lo) / span * (len(SPARK) - 1) + 0.5))] for x in xs)


def stage_label(h: dict) -> str:
    return h.get("name") or f"stage{h.get('stage')}"


def where(h: dict) -> str:
    be = h.get("backend") or "?"
    if h.get("gpus"):
        gpus = h["gpus"]
        kind = gpus[0].replace("NVIDIA ", "").replace("Tesla ", "")
        return f"{be} · {kind}" + (f" x{len(gpus)}" if len(gpus) > 1 else "")
    if h.get("device"):
        return f"{be} · {h['device']}"
    return be


def flatten_chain(h: dict | None) -> list[dict]:
    out = []
    while h:
        out.append(h)
        h = h.get("next")
    return out


def _rich():
    try:
        import rich  # noqa: F401

        return True
    except Exception:
        return False


class UI:
    """Tiny facade: ``table()``, ``line()``, ``live()``. ``plain=True`` (or no rich) prints text.

    ``mode`` (``--log``) only matters to the stage commands: ``json()`` prints in json mode,
    ``say()`` and the chain / step / summary views print in pretty mode.
    """

    def __init__(self, plain: bool = False, file=None, mode: str | None = None):
        self.file = file or sys.stdout
        self.mode = resolve_mode(mode)
        self.pretty = self.mode == "pretty"
        self.rich = (not plain) and _rich()
        if self.rich:
            from rich.console import Console

            self.console = Console(file=self.file, highlight=False)
            if not self.console.is_terminal or self.console.is_dumb_terminal:  # pipes, CI, TERM=dumb: don't squash tables to 80 cols
                self.console = Console(file=self.file, highlight=False, width=140, height=50)

    def line(self, msg: str, style: str | None = None) -> None:
        if self.rich:
            self.console.print(msg, style=style, soft_wrap=True)  # never break a line: commands get copy-pasted
        else:
            print(_strip_markup(msg), file=self.file, flush=True)

    def make_table(self, title: str | None, columns: list[str], rows: list[list[Any]], styles: dict | None = None, caption: str | None = None, show_header: bool = True):
        if not self.rich:
            return _plain_table(title, columns if show_header else None, rows, caption)
        from rich import box
        from rich.table import Table

        t = Table(title=title, box=box.SIMPLE_HEAD, title_justify="left", title_style="bold", header_style="dim", caption=caption, caption_justify="left", show_header=show_header)
        for c in columns:
            t.add_column(c, justify="right" if (styles or {}).get(c) == "right" else "left", overflow="fold")  # narrow terminal: wrap a cell, never cut it
        for r in rows:
            t.add_row(*[str(x) for x in r])
        return t

    def table(self, title: str | None, columns: list[str], rows: list[list[Any]], styles: dict | None = None, caption: str | None = None, show_header: bool = True) -> None:
        t = self.make_table(title, columns, rows, styles, caption, show_header)
        if self.rich:
            self.console.print(t)
        else:
            print(t, file=self.file, flush=True)

    def live(self):
        return _Live(self)

    # ---- stage commands: json lines or pretty text, by mode -------------------
    def esc(self, text: Any) -> str:
        """Escape text we did not write (names, URLs, errors, model output) so rich does not read it as markup."""
        if not self.rich:
            return str(text)
        from rich.markup import escape

        return escape(str(text))

    def json(self, obj: dict) -> None:
        if not self.pretty:
            print(json.dumps(obj, default=str), file=self.file, flush=True)

    def say(self, text: str = "") -> None:
        if self.pretty:
            self.line(text)

    def warn(self, text: str) -> None:
        print(f"warning: {text}" if self.pretty else f"WARNING: {text}", file=sys.stderr, flush=True)

    def rule(self, title: str = "") -> None:
        if title:
            self.say(f"[dim]──[/dim] [bold]{self.esc(title)}[/bold] [dim]{'─' * max(4, 72 - len(title) - 3)}[/dim]")
        else:
            self.say(f"[dim]{'─' * 74}[/dim]")

    def chain(self, local: dict, remote: dict | None, local_where: str = "this machine", next_url: str | None = None) -> None:
        """Topology: stage 0 (local) and every downstream stage from /health, with the URL of each hop."""
        if not self.pretty:
            return
        rows = [dict(local, url=local_where)]
        prev_next = next_url
        for h in flatten_chain(remote):
            rows.append(dict(h, url=h.get("url") or prev_next))
            prev_next = h.get("next_url")
        n = rows[0].get("n_layers")
        model = rows[0].get("model") or "toy"
        self.rule(f"Split-LoRA chain · {len(rows)} machines · {model}" + (f" · {n} layers" if n else ""))
        for i, r in enumerate(rows):
            lay = r.get("layers") or ["?", "?"]
            ok = r.get("ok", True)
            mem = r.get("mlx_peak_GiB") or r.get("cuda_peak_GiB")
            extra = f"  [dim]peak {mem:.1f} GiB[/dim]" if mem else ""
            err = "" if ok else f"  [red]{self.esc(r.get('error'))}[/red]"
            idx = self.esc(f"[{r.get('stage', i)}]")
            dot = "[green]●[/green]" if ok else "[red]●[/red]"
            self.say(
                f"  {dot} [bold]{idx}[/bold] {self.esc(f'{stage_label(r):<14}')} "
                f"{self.esc(f'{where(r):<22}')} layers {lay[0]:>3}:{lay[1]:<3}  lora r={r.get('lora_r', '?')}{extra}{err}"
            )
            if i < len(rows) - 1:
                self.say(f"  [dim]  │  H ↓ / dL/dH ↑   {self.esc(rows[i + 1].get('url') or '')}[/dim]")
        self.say()

    def step_line(self, s: int, total: int, micros: list[dict], lr: float, names: dict[int, str], prev_loss: float | None) -> float:
        """One line per optimizer step, aggregating its micro-batches. Returns the mean loss."""
        loss = sum(m["loss"] for m in micros) / len(micros)
        if not self.pretty:
            return loss
        local = sum(m["fwd_ms"] + m["bwd_ms"] for m in micros)
        rtt = sum(m["rtt_ms"] for m in micros)
        selfs: dict[int, float] = {}
        complete = True  # False when a hop runs a version that does not report its own compute time
        for m in micros:
            for h in m.get("hops", []):
                if h.get("self_ms") is None:
                    complete = False
                    continue
                selfs[h["stage"]] = selfs.get(h["stage"], 0.0) + h["self_ms"]
        parts = [f"{names.get(0, 'stage0')} {fmt_ms(local)}"]
        parts += [f"{names.get(k, f'stage{k}')} {fmt_ms(v)}" for k, v in sorted(selfs.items())]
        parts.append(f"net {fmt_ms(max(0.0, rtt - sum(selfs.values())))}" if complete else f"chain {fmt_ms(rtt)}")
        up = sum(m["bytes_up"] for m in micros)
        down = sum(m["bytes_down"] for m in micros)
        stepped = micros[-1].get("stepped")
        ok = "[green]✓[/green]" if stepped else ("[yellow]skipped (fp16 overflow)[/yellow]" if stepped is False else "")
        arrow = " " if prev_loss is None else ("[green]▼[/green]" if loss < prev_loss else "[dim]▲[/dim]")
        self.say(
            f"  step [bold]{s + 1:>3}/{total}[/bold]  loss [bold]{loss:7.4f}[/bold] {arrow}  lr {lr:.1e}   "
            f"[cyan]{self.esc(' · '.join(parts))}[/cyan]   [dim]↑{fmt_bytes(up)} ↓{fmt_bytes(down)}[/dim]  {ok}"
        )
        return loss

    def eval_line(self, when: Any, loss: float) -> None:
        self.json({"eval": when, "loss": loss})
        self.say(f"  [dim]held-out loss ({when}):[/dim] [bold]{loss:.4f}[/bold]")

    def summary(self, rows: list[tuple[str, str]]) -> None:
        self.rule("summary")
        w = max(len(k) for k, _ in rows)
        for k, v in rows:
            self.say(f"  [dim]{k:<{w}}[/dim]  {self.esc(v)}")
        self.say()

    def before_after(self, items: list[dict]) -> None:
        """items: {prompt, before, after, expected?}."""
        if not self.pretty:
            for it in items:
                self.json({"demo": it})
            return
        self.rule("before / after training")
        for it in items:
            p = it["prompt"].strip().replace("\n", " ⏎ ")
            self.say(f"  [dim]prompt:[/dim]   {self.esc(p[:160])}")
            if "before" in it:
                self.say(f"  [dim]before:[/dim]   {self.esc(it['before'].strip())}")
            if "after" in it:
                mark = ""
                if it.get("expected") is not None:
                    hit = it["hit"] if "hit" in it else it["after"].strip() == it["expected"].strip()
                    mark = "  [green]✓ exact[/green]" if hit else "  [yellow]≠ expected[/yellow]"
                self.say(f"  [bold]after:[/bold]    [green]{self.esc(it['after'].strip())}[/green]{mark}")
            if it.get("expected") is not None:
                self.say(f"  [dim]expected: {self.esc(it['expected'].strip())}[/dim]")
            self.say()

    def server_event(self, ev: dict) -> None:
        """One line per request a stage serves (``StageNode.on_event``)."""
        if not self.pretty:
            self.json({"t": round(time.time(), 3), **ev})
            return
        ts = time.strftime("%H:%M:%S")
        if ev.get("event") == "eval":
            self.say(f"  [dim]{ts}[/dim]  eval   loss {ev['loss']:.4f}  {fmt_ms(ev.get('server_ms'))}")
            return
        shape = "×".join(str(x) for x in ev.get("shape", []))
        down = ev["server_ms"] - ev["self_ms"]
        rel = f"  [dim](+{fmt_ms(down)} downstream)[/dim]" if down > 0.5 else ""
        st = ev.get("stepped")
        opt = f"[green]AdamW #{ev['opt_steps']}[/green]" if st else ("[yellow]skipped[/yellow]" if st is False else "[dim]accumulating[/dim]")
        self.say(f"  [dim]{ts}[/dim]  ← H{self.esc(f'[{shape}]')} {fmt_bytes(ev.get('bytes_in', 0))}   compute [bold]{fmt_ms(ev['self_ms'])}[/bold]{rel}   loss {ev['loss']:.4f}   {opt}")

    def status_table(self, chain: list[dict], url: str, rtt_ms: float | None) -> None:
        if not self.pretty:
            self.json({"url": url, "rtt_ms": rtt_ms, "chain": chain})
            return
        cols = ["", "Stage", "Machine", "Backend", "Layers", "Opt steps", "Skipped", "Reqs", "Last", "Peak", "Up"]
        rows = []
        for h in chain:
            if not h.get("ok"):
                rows.append(["[red]●[/red]", "?", self.esc(h.get("url", "")), f"[red]{self.esc(h.get('error', 'unreachable'))}[/red]", *[""] * 7])
                continue
            lay = h.get("layers") or ["?", "?"]
            mem = h.get("mlx_peak_GiB") or h.get("cuda_peak_GiB")
            rows.append([
                "[green]●[/green]", h.get("stage", "?"), self.esc(stage_label(h)), self.esc(where(h)), f"{lay[0]}:{lay[1]}", h.get("opt_steps", 0), h.get("skipped_steps", 0),
                h.get("requests", 0), fmt_ms(h.get("last_server_ms")), f"{mem:.1f} GiB" if mem else "-", fmt_dur(h.get("uptime_s", 0)),
            ])
        title = f"chain status · {url}" + (f" · {fmt_ms(rtt_ms)} to first hop" if rtt_ms is not None else "")
        self.table(self.esc(title), cols, rows, styles={c: "right" for c in cols[5:]})


class _Live:
    """``with ui.live() as lv: lv.update(renderable_or_text)``; plain mode prints only when the text changes."""

    def __init__(self, ui: UI):
        self.ui = ui
        self._live = None
        self._last = None

    def __enter__(self) -> "_Live":
        if self.ui.rich and self.ui.console.is_terminal:
            from rich.live import Live

            self._live = Live(console=self.ui.console, refresh_per_second=8, transient=False)
            self._live.__enter__()
        return self

    def update(self, renderable: Any) -> None:
        if self._live is not None:
            self._live.update(renderable)
            return
        key = renderable if isinstance(renderable, str) else _render_text(self.ui, renderable)
        if key != self._last:
            self._last = key
            if isinstance(renderable, str):
                self.ui.line(renderable)
            else:
                print(key, file=self.ui.file, flush=True)

    def __exit__(self, *exc: Any) -> None:
        if self._live is not None:
            self._live.__exit__(*exc)


def _render_text(ui: UI, renderable: Any) -> str:
    if isinstance(renderable, str):
        return renderable
    if ui.rich:
        from io import StringIO

        from rich.console import Console

        buf = StringIO()
        Console(file=buf, width=140, highlight=False, color_system=None).print(renderable)
        return buf.getvalue().rstrip()
    return str(renderable)


def _strip_markup(s: str) -> str:
    import re

    return re.sub(r"\[/?[a-z ]+(?: [a-z]+)*\]", "", s)


def _plain_table(title: str | None, columns: list[str] | None, rows: list[list[Any]], caption: str | None = None) -> str:
    body = [[_strip_markup(str(x)) for x in r] for r in rows]
    cells = ([[str(c) for c in columns]] if columns else []) + body
    ncol = max((len(r) for r in cells), default=0)
    w = [max(len(r[i]) for r in cells if i < len(r)) for i in range(ncol)]
    out = [title] if title else []
    if columns:
        out.append("  ".join(c.ljust(w[i]) for i, c in enumerate(cells[0])))
        out.append("  ".join("-" * w[i] for i in range(ncol)))
    out += ["  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in body]
    if caption:
        out.append(caption)
    return "\n".join(out)
