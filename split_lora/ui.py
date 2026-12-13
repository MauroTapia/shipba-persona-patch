"""Terminal output: rich when installed (imported lazily), plain text otherwise."""

from __future__ import annotations

import sys
from typing import Any


def _rich():
    try:
        import rich  # noqa: F401

        return True
    except Exception:
        return False


class UI:
    """Tiny facade: ``table()``, ``line()``, ``live()``. ``plain=True`` (or no rich) prints text."""

    def __init__(self, plain: bool = False, file=None):
        self.file = file or sys.stdout
        self.rich = (not plain) and _rich()
        if self.rich:
            from rich.console import Console

            self.console = Console(file=self.file, highlight=False)
            if not self.console.is_terminal or self.console.is_dumb_terminal:  # pipes, CI, TERM=dumb: don't squash tables to 80 cols
                self.console = Console(file=self.file, highlight=False, width=140, height=50)

    def line(self, msg: str, style: str | None = None) -> None:
        if self.rich:
            self.console.print(msg, style=style)
        else:
            print(_strip_markup(msg), file=self.file, flush=True)

    def make_table(self, title: str | None, columns: list[str], rows: list[list[Any]], styles: dict | None = None, caption: str | None = None, show_header: bool = True):
        if not self.rich:
            return _plain_table(title, columns if show_header else None, rows, caption)
        from rich import box
        from rich.table import Table

        t = Table(title=title, box=box.SIMPLE_HEAD, title_justify="left", title_style="bold", header_style="dim", caption=caption, caption_justify="left", show_header=show_header)
        for c in columns:
            t.add_column(c, justify="right" if (styles or {}).get(c) == "right" else "left", no_wrap=True)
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
