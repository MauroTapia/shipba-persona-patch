"""Invite tokens. A token carries the coordinator URL and the cluster code, so `join` needs nothing else."""

from __future__ import annotations

import base64
import json
import secrets
import string

PREFIX = "sl_"


def new_code() -> str:
    alphabet = string.ascii_uppercase.replace("O", "").replace("I", "") + "23456789"
    raw = "".join(secrets.choice(alphabet) for _ in range(6))
    return f"{raw[:3]}-{raw[3:]}"


def new_admin_token() -> str:
    return secrets.token_urlsafe(24)


def encode(url: str, code: str) -> str:
    payload = json.dumps({"u": url, "c": code}, separators=(",", ":")).encode()
    return PREFIX + base64.urlsafe_b64encode(payload).decode().rstrip("=")


def decode(token: str) -> tuple[str, str]:
    """Return (coordinator_url, code). Raises ValueError on a malformed token."""
    if not token.startswith(PREFIX):
        raise ValueError("an invite token starts with 'sl_' (copy it from `splitlora init`)")
    body = token[len(PREFIX):]
    body += "=" * (-len(body) % 4)
    try:
        data = json.loads(base64.urlsafe_b64decode(body))
        return data["u"], data["c"]
    except Exception as exc:
        raise ValueError("invalid invite token") from exc


def to_ws(url: str) -> str:
    if url.startswith("https://"):
        return "wss://" + url[len("https://"):]
    if url.startswith("http://"):
        return "ws://" + url[len("http://"):]
    return url
