"""Live residual-stream meter and breakpoint.

Attach :class:`ResidualBreakpointHook` to a transformer block (the module
whose forward output is the residual stream). On every token it records

    proj = (h @ v).item()

and fires :class:`BreakpointHit` when the statistic stays at or above
``threshold`` for ``k`` consecutive tokens. With ``window > 1`` the
statistic is the moving average of ``proj`` over that many tokens, and the
same ``k`` applies to the average.

The hook does not edit activations. Pausing is the exception (or the
callback). Baking the rank-1 patch is a separate write to ``down_proj``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

BreakpointCallback = Callable[["BreakpointHit"], None]


class BreakpointHit(Exception):
    """Raised when the residual projection has sat on the loop direction.

    Catch it in the generate loop, paint the pause, and bake or continue.
    ``step`` is the 0-based index of the token that completed the streak.
    """

    def __init__(
        self,
        *,
        layer: str,
        step: int,
        projection: float,
        history: list[float],
        threshold: float,
        k: int,
    ) -> None:
        self.layer = layer
        self.step = step
        self.projection = projection
        self.history = list(history)
        self.threshold = threshold
        self.k = k
        super().__init__(
            f"breakpoint at token {step} on {layer or 'layer'}: "
            f"h·v={projection:.4f} >= {threshold:.4f} for {k} token(s)"
        )


class ResidualBreakpointHook:
    """Forward hook that meters ``h · v`` and fires once per :meth:`reset`."""

    def __init__(
        self,
        direction: torch.Tensor,
        threshold: float,
        k: int = 1,
        callback: BreakpointCallback | None = None,
        raise_on_hit: bool = True,
        window: int = 1,
        layer_name: str = "",
    ) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        if window < 1:
            raise ValueError("window must be >= 1")
        self.direction = direction.detach().reshape(-1).float().cpu()
        self.threshold = float(threshold)
        self.k = int(k)
        self.callback = callback
        self.raise_on_hit = raise_on_hit
        self.window = int(window)
        self.layer = layer_name
        self.history: list[float] = []
        self._consecutive = 0
        self.fired = False
        self.hit: BreakpointHit | None = None
        self._handle: torch.utils.hooks.RemovableHandle | None = None

    def reset(self) -> None:
        """Clear the meter so a new generation can breakpoint again."""
        self.history.clear()
        self._consecutive = 0
        self.fired = False
        self.hit = None

    def observe(self, hidden: torch.Tensor) -> float:
        """Record one forward's last-token projection. May raise :class:`BreakpointHit`."""
        token = _last_token(hidden, self.direction.numel())
        projection = float((token @ self.direction.to(token.device)).item())
        self.history.append(projection)
        if self.fired:
            return projection

        ready = len(self.history) >= self.window
        statistic = _statistic(self.history, self.window)
        if ready and statistic >= self.threshold:
            self._consecutive += 1
        else:
            self._consecutive = 0

        step = len(self.history) - 1
        if self._consecutive >= self.k:
            hit = BreakpointHit(
                layer=self.layer,
                step=step,
                projection=projection,
                history=self.history,
                threshold=self.threshold,
                k=self.k,
            )
            self.hit = hit
            self.fired = True
            if self.callback is not None:
                self.callback(hit)
            if self.raise_on_hit:
                raise hit
        return projection

    def register(self, module: torch.nn.Module) -> torch.utils.hooks.RemovableHandle:
        """Attach to ``module``. The output's last token is the residual we meter."""
        self.close()
        if not self.layer:
            self.layer = module.__class__.__name__
        self._handle = module.register_forward_hook(self._forward_hook)
        return self._handle

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _forward_hook(self, module, inputs, output):
        del module, inputs
        self.observe(_unwrap_hidden(output))


def format_meter_line(
    step: int,
    projection: float,
    threshold: float,
    width: int = 32,
    paused: bool = False,
) -> str:
    """One terminal row: token index, ``h·v``, and a bar centered at 0."""
    limit = max(abs(threshold) * 1.5, abs(projection), 1e-9)
    center = width // 2
    cells = ["-"] * width
    raw = round((projection / limit) * center + center)
    pos = max(0, min(width - 1, raw))
    start, end = sorted((center, pos))
    for index in range(start, end + 1):
        cells[index] = "#"
    cells[center] = "+"
    flag = "  PAUSE" if paused else ""
    return (
        f"t={step:04d}  h·v={projection:+.4f}  [{''.join(cells)}]  "
        f"thr={threshold:.4f}{flag}"
    )


def format_pause(hit: BreakpointHit) -> str:
    """The gdb-style pause banner, including the keystroke legend."""
    return (
        f"BREAKPOINT {hit.layer or 'layer'}  token={hit.step}  "
        f"h·v={hit.projection:+.4f} >= {hit.threshold:.4f} for {hit.k} token(s)\n"
        "paused.  [p] bake rank-1 patch    [c] continue    [q] quit"
    )


def read_command() -> str:
    """Read one key: ``p`` patch, ``c`` continue, anything else quits.

    Falls back to a line of stdin when the terminal is not a tty (pipes,
    notebooks that already ate cbreak).
    """
    import sys

    key = _read_raw_key(sys.stdin)
    if key == "p":
        return "patch"
    if key == "c":
        return "continue"
    return "quit"


def _read_raw_key(stream) -> str:
    try:
        import termios
        import tty
    except ImportError:
        line = stream.readline()
        return (line[:1] or "q").lower()
    try:
        fd = stream.fileno()
        old = termios.tcgetattr(fd)
    except (OSError, AttributeError, termios.error):
        line = stream.readline()
        return (line[:1] or "q").lower()
    try:
        tty.setcbreak(fd)
        key = stream.read(1).lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return key or "q"


def _statistic(history: list[float], window: int) -> float:
    tail = history[-window:]
    return sum(tail) / len(tail)


def _unwrap_hidden(output):
    if isinstance(output, tuple):
        if not output:
            raise ValueError("layer returned an empty tuple")
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    return output


def _last_token(hidden: torch.Tensor, hidden_size: int) -> torch.Tensor:
    """Pick the current token's residual.

    * ``(hidden,)`` — one vector
    * ``(tokens, hidden)`` — last row. Batch size > 1 must use 3D.
    * ``(batch, tokens, hidden)`` — last token of batch 0 (the demo stream)
    """
    tensor = hidden.detach()
    if tensor.ndim == 1:
        token = tensor
    elif tensor.ndim == 2:
        if tensor.shape[-1] != hidden_size:
            raise ValueError(
                f"expected hidden {hidden_size} in the last dim, got shape {tuple(tensor.shape)}"
            )
        token = tensor[-1]
    elif tensor.ndim == 3:
        if tensor.shape[-1] != hidden_size:
            raise ValueError(
                f"expected hidden {hidden_size} in the last dim, got shape {tuple(tensor.shape)}"
            )
        token = tensor[0, -1]
    else:
        raise ValueError(f"residual must be 1D, 2D or 3D, got shape {tuple(tensor.shape)}")
    if token.numel() != hidden_size:
        raise ValueError(f"token width {token.numel()} != direction {hidden_size}")
    return token.reshape(-1).float()
