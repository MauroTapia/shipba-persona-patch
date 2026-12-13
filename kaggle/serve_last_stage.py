"""Kaggle notebook launcher for the LAST stage (Stage 2 of 3, or Stage 1 of 2) on T4x2.

Paste into one Kaggle cell (GPU T4 x2, Internet ON), or run:

    !python serve_last_stage.py --layers 42:64 --stage 2
    !python serve_last_stage.py --agent          # resource-pull mode: the coordinator decides the slice

What it does:
1. pip installs split-lora[cuda] from GitHub main (override with SPLIT_LORA_PIP).
2. downloads the cloudflared binary if missing.
3. runs `split-lora serve --stage N --layers A:64 --last --tunnel` on Qwen/Qwen3.8-27B:
   fetches ONLY its layer slice with HTTP Range into /tmp (Kaggle's /kaggle/working is 20 GB),
   loads it NF4 across both T4s, opens a quick tunnel and prints the public URL.

Agent mode (resource pull): ``--agent`` runs ``split-lora agent --backend cuda --auto-approve --tunnel``
instead of a fixed stage. Nothing is loaded until a coordinator (``split-lora pull --peers ...,<URL>``)
commits a slice; then only that slice is fetched and served. The tunnel URL is printed.

Token: set the Kaggle secret / env SPLIT_LORA_TOKEN, or pass --token. Same token on every node.
HF token (gated repos only): env HF_TOKEN.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

DEFAULT_PIP = "split-lora[cuda] @ git+https://github.com/MauroTapia/shipba-persona-patch@main"
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"


def sh(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, default=2, help="2 for the 3-node chain, 1 for the 2-node fallback")
    p.add_argument("--layers", default="42:64", help="42:64 (3 nodes) or 32:64 (2 nodes)")
    p.add_argument("--model", default="Qwen/Qwen3.8-27B")
    p.add_argument("--token", default=os.environ.get("SPLIT_LORA_TOKEN"))
    p.add_argument("--port", type=int, default=8788)
    p.add_argument("--lr", default=None)
    p.add_argument("--toy", action="store_true", help="toy model (6 layers, no download): smoke-test the chain")
    p.add_argument("--skip-install", action="store_true")
    p.add_argument("--agent", action="store_true", help="resource agent (auto-approve + tunnel) instead of a fixed --stage/--layers")
    p.add_argument("--name", default="kaggle-t4x2", help="label of this node in every output (stage or agent)")
    p.add_argument("--max-mem", default="24", help="GiB of VRAM the agent donates (--agent; T4x2 = 2 x 15 GiB usable)")
    a = p.parse_args()
    if not a.token:
        try:  # Kaggle secret named SPLIT_LORA_TOKEN
            from kaggle_secrets import UserSecretsClient

            a.token = UserSecretsClient().get_secret("SPLIT_LORA_TOKEN")
        except Exception:
            sys.exit('no token: pass --token or set SPLIT_LORA_TOKEN (python -c "import secrets;print(secrets.token_urlsafe(16))")')
    if shutil.which("nvidia-smi") is None and not a.toy:
        sys.exit("no GPU in this session (nvidia-smi not found). Settings -> Accelerator -> GPU T4 x2, restart, check with !nvidia-smi.")
    if not a.skip_install:
        sh([sys.executable, "-m", "pip", "install", "-q", os.environ.get("SPLIT_LORA_PIP", DEFAULT_PIP)])
    if shutil.which("cloudflared") is None:
        dst = "/usr/local/bin/cloudflared" if os.access("/usr/local/bin", os.W_OK) else os.path.expanduser("~/cloudflared")
        sh(["wget", "-q", CLOUDFLARED_URL, "-O", dst])
        os.chmod(dst, 0o755)
        os.environ["PATH"] = os.path.dirname(dst) + os.pathsep + os.environ["PATH"]
    env = dict(os.environ)
    env.setdefault("SPLIT_LORA_HOME", "/tmp/split-lora")  # big local disk, not /kaggle/working
    env.setdefault("SPLIT_LORA_DELETE_FETCHED", "1")  # keep peak disk ~ slice + one shard
    env["SPLIT_LORA_TOKEN"] = a.token
    if a.agent:
        cmd = ["split-lora", "agent", "--name", a.name, "--backend", "cuda", "--max-mem", str(a.max_mem), "--auto-approve",
               "--port", str(a.port), "--tunnel", "--save-dir", "/kaggle/working/adapters", "--plain"]
        print("+", " ".join(cmd), flush=True)
        os.execvpe("split-lora", cmd, env)
    src = ["--toy"] if a.toy else ["--model", a.model]
    cmd = ["split-lora", "serve", "--stage", str(a.stage), "--layers", a.layers, "--last", *src, "--name", a.name,
           "--backend", "torch", "--port", str(a.port), "--tunnel", "--save-dir", "/kaggle/working/adapters", "--log", "pretty"]
    if a.lr:
        cmd += ["--lr", a.lr]
    print("+", " ".join(cmd), flush=True)
    os.execvpe("split-lora", cmd, env)


if __name__ == "__main__":
    main()
