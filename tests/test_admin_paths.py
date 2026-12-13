"""A remote /admin save or load must stay inside the stage's own --save-dir."""
import threading
from types import SimpleNamespace

from split_lora import adapters, node


def _stage(save_dir):
    return SimpleNamespace(lock=threading.Lock(), save_dir=save_dir, seg=object(), stage=1, is_last=True, down=None)


def test_remote_dirs_are_ignored(monkeypatch):
    seen = []
    monkeypatch.setattr(adapters, "save_stage", lambda seg, d, st: seen.append(("save", d)) or {"ok": True})
    monkeypatch.setattr(adapters, "load_stage", lambda seg, d, st: seen.append(("load", d)) or {"ok": True})
    me = _stage("/home/lender/adapters")
    node.StageNode.handle_admin(me, {"op": "save", "dir": "/etc"})
    node.StageNode.handle_admin(me, {"op": "load", "dir": "/etc", "dirs": {"1": "/Users/lender/Documents"}})
    assert seen == [("save", "/home/lender/adapters"), ("load", "/home/lender/adapters")]


def test_default_dir_when_none(monkeypatch):
    seen = []
    monkeypatch.setattr(adapters, "load_stage", lambda seg, d, st: seen.append(d) or {"ok": True})
    node.StageNode.handle_admin(_stage(None), {"op": "load", "dir": "../../elsewhere"})
    assert seen == ["adapters"]
