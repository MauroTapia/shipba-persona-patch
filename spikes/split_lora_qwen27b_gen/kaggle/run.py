# Split-LoRA generalisation experiment: Qwen/Qwen3.8-27B split at K across two T4 processes over HTTP (SBC1 frames).
# Roles: (none) = main orchestrator, "stage1" = server (layers K..63 + norm + lm_head), "stage0" = driver (embed + layers 0..K-1).
# TEST_MODE=1 runs the same code paths on CPU with a tiny random qwen3_5 model and a byte tokenizer.
import datetime
import hashlib
import json
import math
import os
import random
import re
import secrets
import shutil
import statistics
import struct
import subprocess
import sys
import threading
import time
import traceback
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

T0 = float(os.environ.get("RUN_T0", time.time()))
TEST = os.environ.get("TEST_MODE", "0") == "1"
REPO = "Qwen/Qwen3.8-27B"
K = int(os.environ.get("SPLIT_K", "4" if TEST else "32"))
PORT = int(os.environ.get("PORT", "8100"))
TOKEN = os.environ.get("RUN_TOKEN", "")
OUT = os.environ.get("OUT_DIR") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("./out"))
WORK = os.environ.get("WORK_DIR") or ("/tmp/sgtest" if TEST else "/tmp")
BUDGET_S = float(os.environ.get("BUDGET_S", "4440"))  # 74 min: main kills children here
DEADLINE = T0 + BUDGET_S - 120  # stage processes aim to be done by here
TMAX = int(os.environ.get("TMAX", "100000" if TEST else "160"))
LORA_R = int(os.environ.get("LORA_R", "16"))
LR = float(os.environ.get("LR", "1e-2" if TEST else "2e-4"))
ACCUM = int(os.environ.get("ACCUM", "4"))
EPOCHS = int(os.environ.get("EPOCHS", "2"))
N_TRAIN = int(os.environ.get("N_TRAIN", "8" if TEST else "80"))
N_HELD = int(os.environ.get("N_HELD", "4" if TEST else "20"))
N_FIXED = min(5, N_HELD)
MAX_NEW = int(os.environ.get("MAX_NEW", "12" if TEST else "64"))
LOSS_SCALE = float(os.environ.get("LOSS_SCALE", "1024"))
WARMUP = 3
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj"]
H_WIRE = os.environ.get("H_WIRE", "fp16")
STATUS = lambda s: os.path.join(WORK, f"sg_status_{s}.json")
ROLE = sys.argv[1] if len(sys.argv) > 1 else "main"


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------- SBC1 frame codec (same bytes as stage1_run.py / protocol.py) ----------------
import numpy as np

MAGIC = b"SBC1"
_ALLOWED = {"float32": np.dtype("<f4"), "float16": np.dtype("<f2"), "int64": np.dtype("<i8"), "int32": np.dtype("<i4")}
WIRE = {"fp32": np.dtype("<f4"), "fp16": np.dtype("<f2")}


def encode(tensors, meta, wire="fp32"):
    entries, chunks, off = [], [], 0
    for name, arr in tensors.items():
        arr = np.asarray(arr)
        tgt = WIRE[wire] if np.issubdtype(arr.dtype, np.floating) else (np.dtype("<i8") if arr.dtype.itemsize > 4 else np.dtype("<i4"))
        raw = np.ascontiguousarray(arr, dtype=tgt).tobytes()
        entries.append({"name": name, "dtype": tgt.name, "shape": [int(s) for s in arr.shape], "offset": off, "nbytes": len(raw)})
        chunks.append(raw)
        off += len(raw)
    hdr = json.dumps({"v": 1, "meta": dict(meta), "tensors": entries}, separators=(",", ":"), sort_keys=True).encode()
    return b"".join([MAGIC, struct.pack("<I", len(hdr)), hdr, *chunks])


def decode(frame):
    if frame[:4] != MAGIC:
        raise ValueError("bad magic")
    (hl,) = struct.unpack("<I", frame[4:8])
    if hl > (1 << 20) or 8 + hl > len(frame):
        raise ValueError("bad header length")
    hdr = json.loads(frame[8 : 8 + hl])
    if hdr.get("v") != 1:
        raise ValueError("bad version")
    body = memoryview(frame)[8 + hl :]
    out = {}
    for e in hdr["tensors"]:
        dt = _ALLOWED[e["dtype"]]
        shape = tuple(int(s) for s in e["shape"])
        n = int(np.prod(shape)) if shape else 1
        if e["nbytes"] != n * dt.itemsize or e["offset"] + e["nbytes"] > len(body):
            raise ValueError("size mismatch")
        out[e["name"]] = np.frombuffer(body[e["offset"] : e["offset"] + e["nbytes"]], dtype=dt).reshape(shape).copy()
    return out, hdr.get("meta", {})


# ---------------- synthetic Rioplatense message -> JSON task ----------------
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
INTENTS = ["reunion", "recordatorio", "compra", "viaje", "pago"]

TEMPLATES = {
    "train": {
        "reunion": [
            "{saludo}nos juntamos con {persona} {fecha} {hora} en {lugar}?",
            "{saludo}{fecha} tengo reunión con {persona} en {lugar}, {hora}",
            "quedé con {persona} para vernos {fecha} {hora}",
            "{saludo}me confirmó {persona}: reunión {fecha} en {lugar}",
            "agendá la reu con {persona} {fecha} {hora}, es en {lugar}",
            "{fecha} {hora} meet con {persona}, no te olvides",
            "{saludo}{persona} quiere juntarse {fecha} en {lugar} {hora}",
        ],
        "recordatorio": [
            "{saludo}recordame llamar a {persona} {fecha} {hora}",
            "acordate que {fecha} tengo que mandarle el informe a {persona}",
            "{saludo}avisame {fecha} {hora} que saque el turno del médico",
            "no me dejes olvidar: {fecha} {hora} pasar por {lugar}",
            "recordatorio: {fecha} cumple {persona}, comprarle algo",
            "{saludo}poneme una alarma para {fecha} {hora}, tengo que regar las plantas",
        ],
        "compra": [
            "{saludo}tengo que comprar {cosa} en {lugar} {fecha}, sale {monto}",
            "{fecha} paso por {lugar} a comprar {cosa}, calculo {monto}",
            "compré {cosa} por {monto}, lo retiro {fecha} {hora} en {lugar}",
            "{saludo}{persona} me encargó {cosa}, sale {monto}, lo compro {fecha}",
            "anotá: comprar {cosa} {fecha}, presupuesto {monto}",
            "{saludo}vi {cosa} a {monto} en {lugar}, lo voy a buscar {fecha} {hora}",
        ],
        "viaje": [
            "{saludo}{fecha} me voy a {lugar}, el micro sale {hora}",
            "sacamos pasajes a {lugar} para {fecha}, salieron {monto}",
            "{saludo}viajo con {persona} a {lugar} {fecha} {hora}",
            "{fecha} me tomo el vuelo a {lugar} {hora}, el pasaje costó {monto}",
            "nos escapamos a {lugar} {fecha} con {persona}",
            "{saludo}salgo para {lugar} {fecha} temprano, {hora}",
        ],
        "pago": [
            "{saludo}pagale a {persona} los {monto} del alquiler {fecha}",
            "{fecha} vence la tarjeta, son {monto}",
            "tengo que transferirle {monto} a {persona} {fecha}",
            "{saludo}{fecha} {hora} pago la cuota del gimnasio, {monto}",
            "le debo {monto} a {persona}, se los paso {fecha}",
            "{saludo}acordate de pagar la luz {fecha}, vino {monto}",
        ],
    },
    "held": {
        "reunion": [
            "{saludo}armamos una juntada con {persona} {fecha}, {hora}, el punto de encuentro es {lugar}",
            "ojo que {fecha} {hora} me veo con {persona} en {lugar} por lo del laburo",
            "{persona} me pidió una reunión para {fecha} {hora}",
        ],
        "recordatorio": [
            "{saludo}haceme acordar {fecha} {hora} de devolverle el taladro a {persona}",
            "anotá que {fecha} hay que renovar el registro en {lugar}",
            "{fecha} {hora} tengo que escribirle a {persona} sí o sí, recordámelo",
        ],
        "compra": [
            "{saludo}me quiero llevar {cosa} que está {monto} en {lugar}, voy {fecha} {hora}",
            "{fecha} hay que conseguir {cosa} para {persona}, no más de {monto}",
            "encargué {cosa} online, son {monto} y llega {fecha}",
        ],
        "viaje": [
            "{saludo}{persona} y yo arrancamos la ruta hacia {lugar} {fecha} {hora}",
            "el finde largo nos vamos a {lugar}, salimos {fecha}, la nafta y peajes unos {monto}",
            "confirmado el viaje a {lugar}: {fecha} {hora}",
        ],
        "pago": [
            "{saludo}{fecha} le giro {monto} a {persona} por lo de las entradas",
            "hay que abonar las expensas {fecha}, salen {monto}, se paga en {lugar}",
            "{persona} me cobra {monto} por el arreglo, quedamos en pagar {fecha} {hora}",
        ],
    },
}
POOLS = {
    "train": {
        "persona": ["Martín", "Sofi", "Juan", "Caro", "Nico", "Agus", "Flor", "Diego", "Vale", "Tomi", "Pato", "Meli"],
        "venue": ["Palermo", "Caballito", "Almagro", "la oficina", "el club", "la facultad", "Villa Urquiza", "el bar de Corrientes", "la casa de mi vieja", "el centro"],
        "city": ["Córdoba", "Rosario", "Mar del Plata", "Mendoza", "La Plata", "Tandil", "Salta"],
        "monto": [15000, 8000, 32000, 120000, 4500, 2500, 60000, 18000, 75000, 9000, 250000, 1500],
        "cosa": ["unas zapatillas", "la yerba", "un regalo", "los repuestos", "un monitor", "pañales"],
        "saludo": ["", "che, ", "ey ", "che ", "holaa, "],
    },
    "held": {
        "persona": ["Facu", "Lucía", "Gonza", "Cami", "Rodrigo", "Belén", "Santi", "Mica", "Joaco", "Ani"],
        "venue": ["San Telmo", "Boedo", "Núñez", "el coworking", "la plaza Serrano", "Flores", "el gimnasio de la esquina", "Chacarita"],
        "city": ["Bariloche", "Neuquén", "Tucumán", "Posadas", "Villa Gesell", "Ushuaia"],
        "monto": [27000, 4200, 51000, 13500, 90000, 3700, 210000, 6000],
        "cosa": ["una campera", "el cargador", "pintura", "una bici", "un colchón"],
        "saludo": ["", "buenas, ", "eu, "],
    },
}


def _date_expr(rng, ref):
    k = rng.randrange(8)
    if k == 0:
        return "hoy", ref
    if k == 1:
        return "mañana", ref + datetime.timedelta(days=1)
    if k == 2:
        return "pasado mañana", ref + datetime.timedelta(days=2)
    if k in (3, 4):
        wd = rng.randrange(7)
        d = (wd - ref.weekday()) % 7 or 7
        return ("el " if k == 3 else "este ") + DIAS[wd], ref + datetime.timedelta(days=d)
    if k == 5:
        n = rng.randint(3, 10)
        return f"en {n} días", ref + datetime.timedelta(days=n)
    t = ref + datetime.timedelta(days=rng.randint(3, 40))
    if k == 6:
        return f"el {t.day} de {MESES[t.month-1]}", t
    return f"el {t.day}/{t.month}", t


def _hora_expr(rng):
    k = rng.randrange(10)
    if k == 0:
        h = rng.randint(7, 11); return f"a las {h} de la mañana", f"{h:02d}:00"
    if k == 1:
        h = rng.randint(2, 7); return f"a las {h} de la tarde", f"{h+12:02d}:00"
    if k == 2:
        h = rng.randint(8, 11); return f"a las {h} de la noche", f"{h+12:02d}:00"
    if k == 3:
        h = rng.randint(13, 22); return f"a las {h}", f"{h:02d}:00"
    if k == 4:
        h, m = rng.randint(8, 22), rng.choice([15, 30, 45]); return f"a las {h}:{m:02d}", f"{h:02d}:{m:02d}"
    if k == 5:
        h, part = rng.choice([(9, "de la mañana"), (10, "de la mañana"), (5, "de la tarde"), (6, "de la tarde"), (9, "de la noche")])
        hh = h + (12 if part != "de la mañana" else 0)
        return f"tipo {h} y media {part}", f"{hh:02d}:30"
    if k == 6:
        h = rng.randint(8, 11); return f"a las {h} y cuarto de la mañana", f"{h:02d}:15"
    if k == 7:
        return "al mediodía", "12:00"
    if k == 8:
        h = rng.randint(3, 8); return f"a las {h} menos cuarto de la tarde", f"{h+11:02d}:45"
    h = rng.randint(14, 21); return f"a eso de las {h}hs", f"{h:02d}:00"


def _monto_expr(rng, v):
    opts = [f"${v:,}".replace(",", "."), f"{v} pesos", f"$ {v:,}".replace(",", ".")]
    if v % 1000 == 0:
        opts += [f"{v//1000} lucas", f"{v//1000}k", f"{v//1000} lucas"]
    return rng.choice(opts)


def make_example(rng, split, intent, ti):
    P = POOLS[split]
    tpl = TEMPLATES[split][intent][ti]
    ref = datetime.date(2026, 1, 1) + datetime.timedelta(days=rng.randrange(730))
    ftxt, fdate = _date_expr(rng, ref)
    gold = {"intencion": intent, "persona": None, "fecha": fdate.isoformat(), "hora": None, "lugar": None, "monto_ars": None}
    slots = {"saludo": rng.choice(P["saludo"]), "fecha": ftxt, "cosa": rng.choice(P["cosa"])}
    if "{persona}" in tpl:
        slots["persona"] = gold["persona"] = rng.choice(P["persona"])
    if "{lugar}" in tpl:
        slots["lugar"] = gold["lugar"] = rng.choice(P["city"] if intent == "viaje" else P["venue"])
    if "{hora}" in tpl:
        slots["hora"], gold["hora"] = _hora_expr(rng)
    if "{monto}" in tpl:
        v = rng.choice(P["monto"])
        gold["monto_ars"] = v
        slots["monto"] = _monto_expr(rng, v)
    msg = tpl.format(**slots)
    prompt = f"Hoy es {ref.isoformat()} ({DIAS[ref.weekday()]}).\nMensaje: {msg}\nJSON:"
    target = " " + json.dumps(gold, ensure_ascii=False) + "\n"
    return {"split": split, "template": f"{split}/{intent}/{ti}", "prompt": prompt, "target": target, "gold": gold}


def make_dataset(split, n, seed):
    rng = random.Random(seed)
    out = []
    i = 0
    while len(out) < n * 3 and i < n * 10:
        intent = INTENTS[i % len(INTENTS)]
        ti = rng.randrange(len(TEMPLATES[split][intent]))
        out.append(make_example(rng, split, intent, ti))
        i += 1
    return out


def check_schema(d):
    if not isinstance(d, dict) or list(d.keys()) != ["intencion", "persona", "fecha", "hora", "lugar", "monto_ars"]:
        return False
    ok = d["intencion"] in INTENTS
    ok &= d["persona"] is None or isinstance(d["persona"], str)
    ok &= isinstance(d["fecha"], str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d["fecha"]) is not None
    ok &= d["hora"] is None or (isinstance(d["hora"], str) and re.fullmatch(r"\d{2}:\d{2}", d["hora"]) is not None)
    ok &= d["lugar"] is None or isinstance(d["lugar"], str)
    ok &= d["monto_ars"] is None or (isinstance(d["monto_ars"], int) and not isinstance(d["monto_ars"], bool))
    return bool(ok)


def score_generations(gens, golds):
    fields = list(golds[0].keys())
    n = len(gens)
    valid = schema = exact = 0
    per = {f: 0 for f in fields}
    for g, gold in zip(gens, golds):
        line = g.split("\n")[0].strip()
        try:
            d = json.loads(line)
        except Exception:
            continue
        valid += 1
        schema += check_schema(d)
        exact += isinstance(d, dict) and d == gold and list(d.keys()) == fields
        if isinstance(d, dict):
            for f in fields:
                per[f] += (f in d and d[f] == gold[f] and type(d[f]) is type(gold[f]))
    return {"n": n, "valid_json_rate": valid / n, "exact_schema_rate": schema / n, "exact_match_rate": exact / n,
            "field_accuracy": {f: per[f] / n for f in fields}}


# ---------------- tokenizer ----------------
class ByteTok:
    """TEST_MODE tokenizer stub: utf-8 bytes offset by 4; id 2 = EOS."""
    eos_token_id = 2
    vocab = 260

    def encode(self, s):
        return [b + 4 for b in s.encode("utf-8")]

    def decode(self, ids):
        return bytes(i - 4 for i in ids if 4 <= i < 260).decode("utf-8", errors="replace")


class HFTok:
    def __init__(self, repo_or_dir):
        from transformers import AutoTokenizer
        self.t = AutoTokenizer.from_pretrained(repo_or_dir)
        e = self.t.eos_token_id
        if e is None:
            e = self.t.convert_tokens_to_ids("<|endoftext|>")
        self.eos_token_id = int(e)

    def encode(self, s):
        return list(self.t.encode(s, add_special_tokens=False))

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=True)


def tokenize_example(tok, ex):
    p = tok.encode(ex["prompt"])
    t = tok.encode(ex["target"]) + [tok.eos_token_id]
    return {"ids": p + t, "labels": [-100] * len(p) + t, "prompt_ids": p, "T": len(p) + len(t), "n_target": len(t)}


# ---------------- fake repo (TEST_MODE) + fetch ----------------
FAKE = os.path.join(WORK, "fake_repo")


def tiny_text_config():
    from transformers import Qwen3_5TextConfig
    return Qwen3_5TextConfig(vocab_size=260, hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=32, linear_conv_kernel_dim=4, linear_key_head_dim=16,
                             linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, max_position_embeddings=4096,
                             rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1]},
                             eos_token_id=2, tie_word_embeddings=False)


def make_fake_repo():
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen3_5ForCausalLM
    if os.path.exists(os.path.join(FAKE, "config.json")):
        return
    os.makedirs(FAKE, exist_ok=True)
    torch.manual_seed(1234)
    cfg = tiny_text_config()
    m = Qwen3_5ForCausalLM(cfg).float()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n and p.dim() == 1:
                p.add_(torch.randn_like(p) * 0.1)
    sd = {}
    for k, v in m.state_dict().items():
        nk = k.replace("model.", "model.language_model.", 1) if k.startswith("model.") else k
        sd[nk] = v.contiguous().clone()
    sd["model.visual.dummy.weight"] = torch.zeros(3)
    sd["mtp.dummy.weight"] = torch.zeros(3)
    keys = sorted(sd)
    wm = {}
    for i in range(3):
        part = {k: sd[k] for k in keys[i::3]}
        fn = f"model-{i+1:05d}-of-00003.safetensors"
        save_file(part, os.path.join(FAKE, fn), metadata={"format": "pt"})
        wm.update({k: fn for k in part})
    json.dump({"metadata": {}, "weight_map": wm}, open(os.path.join(FAKE, "model.safetensors.index.json"), "w"))
    tc = cfg.to_dict()
    tc["model_type"] = "qwen3_5_text"
    json.dump({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": tc, "tie_word_embeddings": False},
              open(os.path.join(FAKE, "config.json"), "w"), indent=1)


def fetch(fname, local_dir=None):
    if TEST:
        src = os.path.join(FAKE, fname)
        if local_dir is None:
            return src
        os.makedirs(local_dir, exist_ok=True)
        dst = os.path.join(local_dir, fname)
        shutil.copy(src, dst)
        return dst
    from huggingface_hub import hf_hub_download
    if local_dir is None:
        return hf_hub_download(REPO, fname)
    return hf_hub_download(REPO, fname, local_dir=local_dir)


def shard_sizes(shards):
    if TEST:
        return {s: os.path.getsize(os.path.join(FAKE, s)) for s in shards}
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(REPO, files_metadata=True)
        sz = {s.rfilename: int(s.size or 0) for s in info.siblings}
        return {s: sz.get(s) or 5_500_000_000 for s in shards}
    except Exception as e:
        log("shard_sizes fallback", repr(e)[:200])
        return {s: 5_500_000_000 for s in shards}


def write_status(stage, **kw):
    try:
        jdump({"t": time.time(), **kw}, STATUS(stage))
    except Exception:
        pass


def read_status(stage):
    try:
        return json.load(open(STATUS(stage)))
    except Exception:
        return None


# ---------------- slice builder ----------------
def build_slice(stage, out_dir, dl_dir):
    from safetensors import safe_open
    from safetensors.torch import save_file
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    cfg = json.load(open(fetch("config.json")))
    wm = json.load(open(fetch("model.safetensors.index.json")))["weight_map"]
    tc = dict(cfg["text_config"])
    N = tc["num_hidden_layers"]
    layer_ids = list(range(0, K)) if stage == 0 else list(range(K, N))
    pos = {L: i for i, L in enumerate(layer_ids)}
    sel = {}  # src key -> (dest file kind, dest key, shard)
    for k, f in wm.items():
        m = re.match(r"model\.language_model\.layers\.(\d+)\.(.*)$", k)
        if m and int(m.group(1)) in pos:
            sel[k] = ("body", f"layers.{pos[int(m.group(1))]}.{m.group(2)}", f)
        elif stage == 1 and re.match(r"model\.language_model\.norm\.", k):
            sel[k] = ("body", k.replace("model.language_model.", ""), f)
        elif stage == 1 and k == "lm_head.weight":
            sel[k] = ("lm_head", "weight", f)
        elif stage == 0 and k == "model.language_model.embed_tokens.weight":
            sel[k] = ("embed", "weight", f)
    shards = sorted({f for _, _, f in sel.values()})
    sizes = shard_sizes(shards)
    log(f"build_slice stage{stage}: layers {layer_ids[0]}..{layer_ids[-1]} tensors={len(sel)} shards={len(shards)} ({sum(sizes.values())/1e9:.2f} GB)")
    new_wm, dl_bytes, t_dl, waited = {}, 0, 0.0, 0.0
    extra = {}
    t_build = time.time()
    for n, sh in enumerate(shards):
        remaining = [sizes[s] for s in shards[n:]]
        if stage == 1:
            write_status(1, phase="building", remaining_need=sum(remaining) + max(remaining))
        else:
            # Stage 0 yields disk to stage 1 (priority) so the two parallel builds never overflow the disk.
            need = 2 * sizes[sh] + int(1.5e9)
            tw = time.time()
            while True:
                free = shutil.disk_usage(WORK).free
                st = read_status(1)
                if st is None:
                    b_need = 30e9 if time.time() - T0 < 180 else 0
                elif st.get("phase") == "building":
                    b_need = st.get("remaining_need", 0)
                else:
                    b_need = 0
                if free - b_need >= need or time.time() - tw > 1200:
                    break
                if int(time.time() - tw) % 60 < 5:
                    log(f"  disk wait: free={free/1e9:.1f} GB, stage1 needs {b_need/1e9:.1f} GB, next shard needs {need/1e9:.1f} GB")
                time.sleep(5)
            waited += time.time() - tw
        t = time.time()
        p = fetch(sh, dl_dir)
        dt = time.time() - t
        t_dl += dt
        sz = os.path.getsize(p)
        dl_bytes += sz
        log(f"  stage{stage} downloaded {sh} {sz/1e9:.2f} GB in {dt:.0f}s ({sz/1e6/max(dt,1e-3):.0f} MB/s)")
        body = {}
        with safe_open(p, framework="pt") as fh:
            for k in fh.keys():
                if k in sel and sel[k][2] == sh:
                    kind, nk, _ = sel[k]
                    if kind == "body":
                        body[nk] = fh.get_tensor(k)
                    else:
                        extra[kind] = fh.get_tensor(k)
        if body:
            part = f"part-{n:05d}.safetensors"
            save_file(body, os.path.join(out_dir, part), metadata={"format": "pt"})
            new_wm.update({nk: part for nk in body})
        for kind in list(extra):
            save_file({"weight": extra.pop(kind).contiguous()}, os.path.join(out_dir, f"{kind}.safetensors"), metadata={"format": "pt"})
        del body
        os.remove(p)
    json.dump({"metadata": {}, "weight_map": new_wm}, open(os.path.join(out_dir, "model.safetensors.index.json"), "w"))
    tc["num_hidden_layers"] = len(layer_ids)
    tc["layer_types"] = [tc["layer_types"][L] for L in layer_ids]
    tc["architectures"] = ["Qwen3_5TextModel"]
    tc["model_type"] = "qwen3_5_text"
    tc["vocab_size"] = 8  # embed_tokens inside the GPU model is unused (stage 0 embeds on CPU; stage 1 gets inputs_embeds)
    tc["pad_token_id"] = None
    tc["tie_word_embeddings"] = False
    tc.pop("mtp_num_hidden_layers", None)
    json.dump(tc, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    return {"stage": stage, "layers": [layer_ids[0], layer_ids[-1]], "download_GB": round(dl_bytes / 1e9, 3), "download_s": round(t_dl, 1),
            "disk_wait_s": round(waited, 1), "build_s": round(time.time() - t_build, 1), "shards": len(shards)}


# ---------------- model utils ----------------
def dev_dtype():
    import torch
    return ("cpu", torch.float32) if TEST else ("cuda:0", torch.float16)


def load_text_model(path, stage):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3_5TextModel
    dev, dt = dev_dtype()
    torch.manual_seed(0)
    t = time.time()
    if TEST:
        model = Qwen3_5TextModel.from_pretrained(path, dtype=dt)
    else:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        model = Qwen3_5TextModel.from_pretrained(path, dtype=dt, quantization_config=q, device_map={"": 0})
    info = {"load_s": round(time.time() - t, 1)}
    if stage == 0:
        model.norm = torch.nn.Identity()  # stage 0 emits the raw residual stream H_K
    info["linear4bit"] = sum(1 for m in model.modules() if m.__class__.__name__ == "Linear4bit")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    tm = [x for x in TARGETS if x in names]
    model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.0, target_modules=tm))
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
    info["lora_targets"] = tm
    info["lora_params_M"] = round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 3)
    info["lora_tensors"] = sum(1 for p in model.parameters() if p.requires_grad)
    if not TEST:
        info["weights_GiB"] = round(torch.cuda.memory_allocated() / 2**30, 3)
    return model, info


def lora_params(model):
    return {n: p for n, p in model.named_parameters() if "lora_" in n}


def canon(name, offset):
    m = re.search(r"layers\.(\d+)\.(.*)$", name)
    return f"L{int(m.group(1)) + offset}.{m.group(2)}"


def reset_lora(model, mode, offset):
    """Deterministic (name-seeded) LoRA init. mode='fresh': A random, B zero (adapter == identity); 'random': both random."""
    import torch
    with torch.no_grad():
        for n, p in lora_params(model).items():
            c = canon(n, offset)
            g = torch.Generator().manual_seed(zlib.crc32(c.encode()) + (0 if mode == "random" else 7))
            if mode == "random":
                v = torch.randn(p.shape, generator=g) * 0.05
            elif "lora_A" in c:
                v = (torch.rand(p.shape, generator=g) * 2 - 1) / math.sqrt(p.shape[1])
            else:
                v = torch.zeros(p.shape)
            p.data.copy_(v.to(p.device, p.dtype))
            p.grad = None


def save_lora(model, path, stage):
    from safetensors.torch import save_file
    sd = {n: p.detach().float().cpu().contiguous() for n, p in lora_params(model).items()}
    save_file(sd, path, metadata={"stage": str(stage), "split_k": str(K), "r": str(LORA_R), "alpha": str(2 * LORA_R), "repo": REPO})
    return {"path": path, "bytes": os.path.getsize(path), "sha256": sha256_file(path), "tensors": len(sd)}


def load_lora(model, path):
    import torch
    from safetensors.torch import load_file
    sd = load_file(path)
    lp = lora_params(model)
    if set(sd) != set(lp):
        raise ValueError(f"adapter key mismatch: {len(set(sd) ^ set(lp))} keys differ")
    with torch.no_grad():
        for n, p in lp.items():
            p.data.copy_(sd[n].to(p.device, p.dtype))
    return {"loaded_tensors": len(sd), "sha256": sha256_file(path)}


def lr_at(i, total):
    if i < WARMUP:
        return LR * (i + 1) / WARMUP
    prog = (i - WARMUP) / max(1, total - WARMUP)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))


def cuda_sync():
    if not TEST:
        import torch
        torch.cuda.synchronize()


def peak_gib():
    if TEST:
        return None
    import torch
    return round(torch.cuda.max_memory_allocated() / 2**30, 3)


def is_oom(e):
    return "out of memory" in str(e).lower() or e.__class__.__name__ == "OutOfMemoryError"


def nvsmi():
    if TEST:
        return "n/a (TEST_MODE)"
    try:
        return subprocess.run("nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader", shell=True,
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return repr(e)


def env_versions():
    import torch
    import transformers
    import peft
    v = {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
    try:
        import bitsandbytes
        v["bitsandbytes"] = bitsandbytes.__version__
    except Exception:
        v["bitsandbytes"] = None
    if not TEST and torch.cuda.is_available():
        v["gpu"] = torch.cuda.get_device_name(0)
    return v


def supervised_ce(hs, labels, lm_head):
    """Logits only at supervised positions (shifted labels != -100); fp32 CE. Returns (sum, count)."""
    import torch.nn.functional as F
    lab = labels[:, 1:]
    sel = lab != -100
    x = hs[:, :-1][sel]
    logits = lm_head(x).float()
    return F.cross_entropy(logits, lab[sel], reduction="sum"), int(sel.sum())


# ============================== STAGE 1 (server) ==============================
M1 = {"stage": 1, "split_k": K, "events": [], "test_mode": TEST}


def ev1(name, **kw):
    M1["events"].append({"t": round(time.time() - T0, 1), "event": name, **kw})
    log(name, json.dumps(kw, default=str)[:600] if kw else "")
    try:
        jdump(M1, os.path.join(OUT, "stage1_metrics.json"))
    except Exception:
        pass


class Stage1:
    def __init__(self, model, lm_w_cpu, info):
        import torch
        self.torch = torch
        self.model = model
        self.inner = model.base_model.model
        self.info = info
        self.dev, self.dt = dev_dtype()
        self.lm_w_cpu = lm_w_cpu
        self.lm_head = None
        self.lm_head_nf4 = os.environ.get("FORCE_LM_NF4", "0") == "1" and not TEST
        self.params = list(lora_params(model).values())
        self.opt = torch.optim.AdamW(self.params, lr=LR, weight_decay=0.0)
        self.scale = LOSS_SCALE
        self.lock = threading.Lock()
        self.accum_bad = False
        self.records, self.skipped, self.opt_steps = [], 0, 0
        self.sessions = {}
        self.last = time.time()
        self.stop = threading.Event()

    def build_lm_head(self):
        torch = self.torch
        w = self.lm_w_cpu
        if self.lm_head is not None:
            self.lm_head = None
            if not TEST:
                torch.cuda.empty_cache()
        if self.lm_head_nf4:
            import bitsandbytes as bnb
            lin = bnb.nn.Linear4bit(w.shape[1], w.shape[0], bias=False, compute_dtype=torch.float16, compress_statistics=True, quant_type="nf4")
            lin.weight = bnb.nn.Params4bit(w.to(torch.float16), requires_grad=False, compress_statistics=True, quant_type="nf4")
            self.lm_head = lin.to(self.dev)
        else:
            lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, device="meta")
            lin.weight = torch.nn.Parameter(w.to(self.dev, self.dt), requires_grad=False)
            self.lm_head = lin
        self.lm_head.requires_grad_(False)

    def setup(self):
        """Load lm_head (fp16, fallback NF4 on OOM), dry-run fwd+bwd at TMAX, zero grads, reset peak stats."""
        torch = self.torch
        for attempt in range(2):
            try:
                self.build_lm_head()
                T = min(TMAX, 160) if not TEST else 64
                h = (torch.randn(1, T, self.inner.config.hidden_size) * 1.0).to(self.dev, self.dt).requires_grad_(True)
                labels = torch.full((1, T), -100, dtype=torch.long)
                labels[0, max(1, T - 100):] = torch.randint(0, self.lm_w_cpu.shape[0], (T - max(1, T - 100),))
                labels = labels.to(self.dev)
                self.model.train()
                t = time.time()
                s, n = self.loss_sum(h, labels)
                ((s / n) * self.scale).backward()
                cuda_sync()
                fin = bool(torch.isfinite(h.grad).all())
                self.info.update(dryrun_T=T, dryrun_s=round(time.time() - t, 2), dryrun_finite=fin, dryrun_peak_GiB=peak_gib())
                break
            except Exception as e:
                if is_oom(e) and not self.lm_head_nf4 and attempt == 0:
                    log("stage1 OOM with fp16 lm_head -> falling back to NF4 lm_head:", repr(e)[:300])
                    self.info["lm_head_fp16_oom"] = repr(e)[:300]
                    self.lm_head_nf4 = True
                    self.opt.zero_grad(set_to_none=True)
                    h = labels = None
                    if not TEST:
                        torch.cuda.empty_cache()
                    continue
                raise
        self.opt.zero_grad(set_to_none=True)
        self.info["lm_head_nf4"] = self.lm_head_nf4
        self.info["vocab"] = int(self.lm_w_cpu.shape[0])
        self.lm_w_cpu = None
        if not TEST:
            torch.cuda.empty_cache()
            self.info["after_setup_alloc_GiB"] = round(torch.cuda.memory_allocated() / 2**30, 3)
            torch.cuda.reset_peak_memory_stats()

    def loss_sum(self, h, labels):
        T = h.shape[1]
        pos = self.torch.arange(T, device=h.device)[None]
        hs = self.inner(inputs_embeds=h, position_ids=pos, use_cache=False).last_hidden_state
        return supervised_ce(hs, labels, self.lm_head)

    def health(self):
        return {"ok": True, "ready": True, "split_k": K, "requests": len(self.records), "opt_steps": self.opt_steps,
                "skipped": self.skipped, "peak_GiB": peak_gib(), **self.info}

    def _h(self, tens):
        torch = self.torch
        return torch.from_numpy(tens["h"]).to(self.dev, self.dt)

    def step(self, frame):
        torch = self.torch
        tens, meta = decode(frame)
        with self.lock:
            self.last = time.time()
            cuda_sync()
            t0 = time.perf_counter()
            h = self._h(tens)
            labels = torch.from_numpy(tens["labels"].astype(np.int64)).to(self.dev)
            rec = {"T": int(h.shape[1]), "req_bytes": len(frame)}
            if meta.get("eval"):
                self.model.eval()
                with torch.no_grad():
                    s, n = self.loss_sum(h, labels)
                cuda_sync()
                rec.update(eval=True, loss=float(s) / n, server_ms=round((time.perf_counter() - t0) * 1000, 1))
                self.records.append(rec)
                return encode({}, {"loss": rec["loss"], "loss_sum": float(s), "n": n, "server_ms": rec["server_ms"]})
            self.model.train()
            accum = int(meta.get("accum", 1))
            last = bool(meta.get("step", True))
            h.requires_grad_(True)
            s, n = self.loss_sum(h, labels)
            loss = s / n
            (loss / accum * self.scale).backward()
            g = h.grad.detach().float() / self.scale
            finite = bool(torch.isfinite(g).all()) and bool(torch.isfinite(loss))
            if not finite:
                self.accum_bad = True
                g = torch.zeros_like(g)
            stepped = False
            out_meta = {}
            if last:
                ok = not self.accum_bad
                for p in self.params:
                    if p.grad is not None:
                        p.grad.div_(self.scale)
                        ok = ok and bool(torch.isfinite(p.grad).all())
                if ok:
                    lr = lr_at(int(meta.get("opt_idx", self.opt_steps)), int(meta.get("total_opt", 1)))
                    for gr in self.opt.param_groups:
                        gr["lr"] = lr
                    self.opt.step()
                    self.opt_steps += 1
                    stepped = True
                    out_meta["lr"] = lr
                else:
                    self.skipped += 1
                    self.scale = max(1.0, self.scale / 2)
                self.opt.zero_grad(set_to_none=True)
                self.accum_bad = False
                finite = ok
            elif meta.get("keep_grads"):
                pass
            cuda_sync()
            rec.update(loss=float(loss), finite=finite, last=last, stepped=stepped, scale=self.scale,
                       server_ms=round((time.perf_counter() - t0) * 1000, 1))
            self.records.append(rec)
            out_meta.update({"loss": rec["loss"], "finite": finite, "stepped": stepped, "server_ms": rec["server_ms"],
                             "opt_steps": self.opt_steps, "scale": self.scale})
            return encode({"grad_h": g.cpu().numpy()}, out_meta, wire="fp32")

    def gen(self, frame):
        torch = self.torch
        from transformers import DynamicCache
        tens, meta = decode(frame)
        op, sid = meta.get("op"), meta.get("sid")
        with self.lock:
            self.last = time.time()
            if op == "end":
                self.sessions.pop(sid, None)
                return encode({}, {"ok": True})
            t0 = time.perf_counter()
            self.model.eval()
            h = self._h(tens)
            T = h.shape[1]
            with torch.no_grad():
                if op == "full":
                    pos = torch.arange(T, device=self.dev)[None]
                    hs = self.inner(inputs_embeds=h, position_ids=pos, use_cache=False).last_hidden_state
                else:
                    if op == "start":
                        self.sessions[sid] = {"cache": DynamicCache(config=self.inner.config), "past": 0}
                    sess = self.sessions[sid]
                    pos = torch.arange(sess["past"], sess["past"] + T, device=self.dev)[None]
                    hs = self.inner(inputs_embeds=h, position_ids=pos, past_key_values=sess["cache"], use_cache=True).last_hidden_state
                    sess["past"] += T
                tok = int(self.lm_head(hs[:, -1]).float().argmax(-1)[0])
            cuda_sync()
            return encode({}, {"token": tok, "server_ms": round((time.perf_counter() - t0) * 1000, 1)})

    def admin(self, path, body):
        torch = self.torch
        meta = json.loads(body or b"{}")
        with self.lock:
            self.last = time.time()
            if path == "/save":
                return save_lora(self.model, meta["path"], 1)
            if path == "/load":
                return load_lora(self.model, meta["path"])
            if path == "/lora_init":
                reset_lora(self.model, meta["mode"], K)
                self.opt = torch.optim.AdamW(self.params, lr=LR, weight_decay=0.0)
                return {"ok": True}
            if path == "/zero_grad":
                self.opt.zero_grad(set_to_none=True)
                self.accum_bad = False
                return {"ok": True}
            if path == "/metrics":
                return self.summary()
        raise KeyError(path)

    def grads_frame(self):
        with self.lock:
            g = {canon(n, K): (p.grad.float() / self.scale).cpu().numpy() for n, p in lora_params(self.model).items() if p.grad is not None}
            return encode(g, {"scale": self.scale}, wire="fp32")

    def summary(self):
        tr = [r for r in self.records if not r.get("eval")]
        s = {"requests": len(self.records), "train_requests": len(tr), "opt_steps": self.opt_steps, "skipped_opt_steps": self.skipped,
             "final_loss_scale": self.scale, "peak_GiB": peak_gib(), "nvidia_smi": nvsmi()}
        if len(tr) > 1:
            ms = sorted(r["server_ms"] for r in tr[1:])
            s["train_server_ms_median"] = statistics.median(ms)
            s["train_server_ms_p90"] = ms[int(0.9 * (len(ms) - 1))]
        return s


def make_handler(svc):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _auth(self):
            if not TOKEN or self.headers.get("Authorization", "") != f"Bearer {TOKEN}":
                self._send(401, b'{"error":"unauthorized"}')
                return False
            return True

        def do_GET(self):
            if not self._auth():
                return
            self._send(200, json.dumps(svc.health(), default=str).encode())

        def do_POST(self):
            if not self._auth():
                return
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n) if n > 0 else b""
            try:
                if self.path == "/step":
                    return self._send(200, svc.step(body), "application/x-shipba-tensors")
                if self.path == "/gen":
                    return self._send(200, svc.gen(body), "application/x-shipba-tensors")
                if self.path == "/grads" and TEST:
                    return self._send(200, svc.grads_frame(), "application/x-shipba-tensors")
                if self.path == "/shutdown":
                    self._send(200, b'{"ok":true}')
                    svc.stop.set()
                    return
                if self.path in ("/save", "/load", "/lora_init", "/zero_grad", "/metrics"):
                    return self._send(200, json.dumps(svc.admin(self.path, body), default=str).encode())
                self._send(404, b'{"error":"not_found"}')
            except Exception as e:
                traceback.print_exc()
                self._send(500, json.dumps({"error": repr(e)[:800]}).encode())

    return H


def stage1_main():
    write_status(1, phase="starting")
    try:
        import torch
        M1["env"] = env_versions()
        ev1("env", **M1["env"])
        if TEST:
            make_fake_repo()
        sdir = os.path.join(WORK, "slice1")
        M1["build"] = build_slice(1, sdir, os.path.join(WORK, "dl1"))
        ev1("slice_built", **M1["build"])
        from safetensors.torch import load_file
        lm_w = load_file(os.path.join(sdir, "lm_head.safetensors"))["weight"]
        lm_w = lm_w.to(torch.float16) if not TEST else lm_w.float()
        model, info = load_text_model(sdir, 1)
        shutil.rmtree(sdir, ignore_errors=True)
        write_status(1, phase="loaded")
        svc = Stage1(model, lm_w, info)
        del lm_w
        svc.setup()
        M1["load"] = svc.info
        ev1("model_ready", **svc.info)
    except Exception as e:
        traceback.print_exc()
        M1["status"] = "FAIL " + repr(e)[:800]
        write_status(1, phase="failed", error=repr(e)[:500])
        ev1("failed", error=repr(e)[:800])
        return
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), make_handler(svc))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    write_status(1, phase="serving")
    ev1("serving", port=PORT)
    svc.last = time.time()
    while not svc.stop.is_set():
        if time.time() > T0 + BUDGET_S - 60:
            ev1("deadline")
            break
        st0 = read_status(0)
        if st0 and st0.get("phase") == "done" and time.time() - svc.last > 20:
            ev1("stage0_done")
            break
        if svc.records and time.time() - svc.last > 1500:
            ev1("idle_timeout")
            break
        time.sleep(1)
    time.sleep(0.5)
    srv.shutdown()
    M1["summary"] = svc.summary()
    M1["records"] = svc.records
    M1["status"] = "ok" if svc.stop.is_set() else "timeout"
    write_status(1, phase="done")
    ev1("done", status=M1["status"])


# ============================== STAGE 0 (driver) ==============================
R = {"config": {}, "phases": {}, "test_mode": TEST}


def save_results():
    try:
        jdump(R, os.path.join(OUT, "results.json"))
    except Exception as e:
        log("save_results failed", repr(e))


class Client:
    def __init__(self):
        import http.client
        self.http = http.client
        self.conn = None

    def _c(self):
        if self.conn is None:
            self.conn = self.http.HTTPConnection("127.0.0.1", PORT, timeout=900)
        return self.conn

    def req(self, method, path, body=b""):
        try:
            c = self._c()
            c.request(method, path, body=body, headers={"Authorization": f"Bearer {TOKEN}", "Content-Length": str(len(body))})
            r = c.getresponse()
            data = r.read()
        except Exception:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None
            raise
        if r.status != 200:
            raise RuntimeError(f"{path} -> HTTP {r.status}: {data[:500]!r}")
        return data

    def post_frame(self, path, frame):
        t = time.perf_counter()
        data = self.req("POST", path, frame)
        rtt = (time.perf_counter() - t) * 1000
        tens, meta = decode(data)
        return tens, meta, rtt, len(data)

    def post_json(self, path, obj):
        return json.loads(self.req("POST", path, json.dumps(obj).encode()))

    def health(self):
        return json.loads(self.req("GET", "/health"))


class Stage0:
    def __init__(self, model, embed_w, tok, client):
        import torch
        self.torch = torch
        self.model = model
        self.inner = model.base_model.model
        self.embed_w = embed_w  # CPU
        self.tok = tok
        self.c = client
        self.dev, self.dt = dev_dtype()
        self.params = list(lora_params(model).values())
        self.opt = torch.optim.AdamW(self.params, lr=LR, weight_decay=0.0)
        self.scale = LOSS_SCALE
        self.skipped_self, self.skipped_peer = 0, 0
        self.gen_mode = "cache"

    def embed(self, ids):
        torch = self.torch
        e = self.embed_w.index_select(0, torch.tensor(ids, dtype=torch.long))
        return e.to(self.dev, self.dt)[None]

    def forward(self, ids, cache=None, past=0):
        torch = self.torch
        x = self.embed(ids)
        pos = torch.arange(past, past + len(ids), device=self.dev)[None]
        return self.inner(inputs_embeds=x, position_ids=pos, past_key_values=cache, use_cache=cache is not None).last_hidden_state

    def micro(self, ex, last, opt_idx, total_opt, accum=ACCUM, wire=None, keep_grads=False):
        torch = self.torch
        self.model.train()
        cuda_sync()
        t0 = time.perf_counter()
        H = self.forward(ex["ids"])
        cuda_sync()
        t1 = time.perf_counter()
        labels = np.array([ex["labels"]], dtype=np.int64)
        frame = encode({"h": H.detach().float().cpu().numpy(), "labels": labels},
                       {"step": last, "accum": accum, "opt_idx": opt_idx, "total_opt": total_opt, "keep_grads": keep_grads}, wire=wire or H_WIRE)
        tens, meta, rtt, resp_bytes = self.c.post_frame("/step", frame)
        t2 = time.perf_counter()
        g = torch.from_numpy(tens["grad_h"]).to(self.dev)
        torch.autograd.backward(H, (g * self.scale).to(H.dtype))
        cuda_sync()
        t3 = time.perf_counter()
        rec = {"loss": meta["loss"], "finite_s1": meta["finite"], "T": ex["T"], "req_bytes": len(frame), "resp_bytes": resp_bytes,
               "rtt_ms": round(rtt, 1), "server_ms": meta["server_ms"], "s0_fwd_ms": round((t1 - t0) * 1000, 1),
               "s0_bwd_ms": round((t3 - t2) * 1000, 1), "h_absmax": float(H.detach().abs().max()), "last": last, "opt_idx": opt_idx}
        if last:
            ok = True
            for p in self.params:
                if p.grad is not None:
                    p.grad.div_(self.scale)
                    ok = ok and bool(torch.isfinite(p.grad).all())
            if meta["stepped"] and ok:
                lr = lr_at(opt_idx, total_opt)
                for gr in self.opt.param_groups:
                    gr["lr"] = lr
                self.opt.step()
                rec["stepped"] = True
                rec["lr"] = lr
            else:
                rec["stepped"] = False
                if not meta["stepped"]:
                    self.skipped_peer += 1
                if not ok:
                    self.skipped_self += 1
                    self.scale = max(1.0, self.scale / 2)
            self.opt.zero_grad(set_to_none=True)
            cuda_sync()
        rec["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return rec

    def eval_loss(self, data):
        torch = self.torch
        self.model.eval()
        tot, n, per = 0.0, 0, []
        t = time.time()
        for ex in data:
            with torch.no_grad():
                H = self.forward(ex["ids"])
            frame = encode({"h": H.float().cpu().numpy(), "labels": np.array([ex["labels"]], dtype=np.int64)}, {"eval": True}, wire=H_WIRE)
            _, meta, _, _ = self.c.post_frame("/step", frame)
            tot += meta["loss_sum"]
            n += meta["n"]
            per.append(meta["loss"])
        return {"loss_token_mean": tot / n, "loss_example_mean": sum(per) / len(per), "per_example": [round(x, 5) for x in per],
                "tokens": n, "seconds": round(time.time() - t, 1)}

    def generate(self, prompt_ids, max_new=MAX_NEW, mode=None):
        torch = self.torch
        from transformers import DynamicCache
        mode = mode or self.gen_mode
        self.model.eval()
        out, ms = [], []
        sid = uuid.uuid4().hex
        try:
            with torch.no_grad():
                if mode == "cache":
                    cache = DynamicCache(config=self.inner.config)
                    H = self.forward(prompt_ids, cache, 0)
                    past = len(prompt_ids)
                    op = "start"
                    while True:
                        t = time.perf_counter()
                        _, meta, _, _ = self.c.post_frame("/gen", encode({"h": H.float().cpu().numpy()}, {"op": op, "sid": sid}, wire=H_WIRE))
                        tok = meta["token"]
                        out.append(tok)
                        ms.append((time.perf_counter() - t) * 1000)
                        if tok == self.tok.eos_token_id or len(out) >= max_new or "\n" in self.tok.decode(out):
                            break
                        H = self.forward([tok], cache, past)
                        past += 1
                        op = "next"
                else:
                    while True:
                        t = time.perf_counter()
                        H = self.forward(prompt_ids + out)
                        _, meta, _, _ = self.c.post_frame("/gen", encode({"h": H.float().cpu().numpy()}, {"op": "full", "sid": sid}, wire=H_WIRE))
                        tok = meta["token"]
                        out.append(tok)
                        ms.append((time.perf_counter() - t) * 1000)
                        if tok == self.tok.eos_token_id or len(out) >= max_new or "\n" in self.tok.decode(out):
                            break
        finally:
            if mode == "cache":
                try:
                    self.c.post_frame("/gen", encode({}, {"op": "end", "sid": sid}))
                except Exception:
                    pass
        ids = [t for t in out if t != self.tok.eos_token_id]
        return {"ids": out, "text": self.tok.decode(ids), "ms_per_token": round(sum(ms) / max(1, len(ms)), 1)}

    def eval_gen(self, exs, data):
        t = time.time()
        gens = [self.generate(d["prompt_ids"]) for d in data]
        sc = score_generations([g["text"] for g in gens], [e["gold"] for e in exs])
        sc.update(mode=self.gen_mode, seconds=round(time.time() - t, 1), ms_per_token_mean=round(statistics.mean(g["ms_per_token"] for g in gens), 1),
                  texts=[g["text"] for g in gens])
        return sc


def verify_split(s0, train_tok):
    """TEST_MODE only: composed Stage0->HTTP->Stage1 loss/grads vs the unsplit tiny model."""
    import torch
    from safetensors.torch import load_file
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3_5ForCausalLM
    res = {}
    s0.c.post_json("/lora_init", {"mode": "random"})
    reset_lora(s0.model, "random", 0)
    ex = train_tok[0]
    rec = s0.micro(ex, last=False, opt_idx=0, total_opt=1, accum=1, wire="fp32", keep_grads=True)
    g0 = {canon(n, 0): (p.grad.float() / s0.scale) for n, p in lora_params(s0.model).items() if p.grad is not None}
    tens, _, _, _ = s0.c.post_frame("/grads", encode({}, {}))
    split_g = dict(g0)
    split_g.update({k: torch.from_numpy(v) for k, v in tens.items()})
    # unsplit reference
    cfg = json.load(open(os.path.join(FAKE, "config.json")))
    from transformers import Qwen3_5TextConfig
    tc = Qwen3_5TextConfig(**{k: v for k, v in cfg["text_config"].items() if k not in ("model_type", "architectures", "transformers_version")})
    ref = Qwen3_5ForCausalLM(tc).float()
    sd = {}
    for f in sorted(set(json.load(open(os.path.join(FAKE, "model.safetensors.index.json")))["weight_map"].values())):
        for k, v in load_file(os.path.join(FAKE, f)).items():
            if k.startswith("model.language_model."):
                sd[k.replace("model.language_model.", "model.")] = v
            elif k == "lm_head.weight":
                sd[k] = v
    missing, unexpected = ref.load_state_dict(sd, strict=False)
    res["ref_missing"], res["ref_unexpected"] = list(missing), list(unexpected)
    ref = get_peft_model(ref, LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.0, target_modules=s0.model.peft_config["default"].target_modules))
    reset_lora(ref, "random", 0)
    ref.train()
    ids = torch.tensor([ex["ids"]])
    labels = torch.tensor([ex["labels"]])
    out = ref(input_ids=ids, labels=labels, use_cache=False)
    out.loss.backward()
    ref_g = {canon(n, 0): p.grad.float() for n, p in lora_params(ref).items() if p.grad is not None}
    res["split_loss"] = rec["loss"]
    res["unsplit_loss"] = float(out.loss)
    res["loss_abs_diff"] = abs(rec["loss"] - float(out.loss))
    res["n_grad_tensors_split"] = len(split_g)
    res["n_grad_tensors_unsplit"] = len(ref_g)
    common = set(split_g) & set(ref_g)
    res["grad_keys_equal"] = set(split_g) == set(ref_g)
    diffs = [float((split_g[k] - ref_g[k]).abs().max()) for k in common]
    res["grad_max_abs_diff"] = max(diffs) if diffs else None
    res["grad_max_abs"] = max(float(ref_g[k].abs().max()) for k in common) if common else None
    res["loss_ok"] = res["loss_abs_diff"] < 1e-4
    res["grad_ok"] = bool(res["grad_keys_equal"] and diffs and res["grad_max_abs_diff"] < 1e-4)
    res["pass"] = res["loss_ok"] and res["grad_ok"]
    # restore: zero grads, fresh identical adapters on both sides
    s0.opt.zero_grad(set_to_none=True)
    s0.c.post_json("/zero_grad", {})
    s0.c.post_json("/lora_init", {"mode": "fresh"})
    reset_lora(s0.model, "fresh", 0)
    s0.opt = torch.optim.AdamW(s0.params, lr=LR, weight_decay=0.0)
    return res


def stage0_main():
    import torch
    R["config"] = {"repo": REPO, "split_k": K, "lora_r": LORA_R, "lora_alpha": 2 * LORA_R, "lr": LR, "warmup_opt_steps": WARMUP,
                   "schedule": "linear warmup 3 then cosine to 0.1*lr", "grad_accum": ACCUM, "micro_batch": 1, "epochs": EPOCHS,
                   "n_train": N_TRAIN, "n_heldout": N_HELD, "max_new_tokens": MAX_NEW, "loss_scale_init": LOSS_SCALE,
                   "h_wire": H_WIRE, "grad_wire": "fp32", "tmax": TMAX, "test_mode": TEST}
    R["status"] = "running"
    save_results()
    try:
        R["env"] = env_versions()
        log("env", R["env"])
        if TEST:
            make_fake_repo()
        # ---- data ----
        tok = ByteTok() if TEST else HFTok(REPO)
        def build(split, n, seed):
            out = []
            for ex in make_dataset(split, n, seed):
                tk = tokenize_example(tok, ex)
                if tk["T"] <= TMAX:
                    out.append((ex, tk))
                if len(out) == n:
                    break
            return out
        tr = build("train", N_TRAIN, 1234)
        he = build("held", N_HELD, 999)
        train_ex, train_tok = [a for a, _ in tr], [b for _, b in tr]
        held_ex, held_tok = [a for a, _ in he], [b for _, b in he]
        R["data"] = {"n_train": len(train_ex), "n_held": len(held_ex),
                     "train_templates": len({e["template"] for e in train_ex}), "held_templates": len({e["template"] for e in held_ex}),
                     "T_max": max(t["T"] for t in train_tok + held_tok), "T_mean": round(statistics.mean(t["T"] for t in train_tok + held_tok), 1),
                     "target_tokens_mean": round(statistics.mean(t["n_target"] for t in train_tok + held_tok), 1),
                     "intent_counts_train": {i: sum(e["gold"]["intencion"] == i for e in train_ex) for i in INTENTS},
                     "intent_counts_held": {i: sum(e["gold"]["intencion"] == i for e in held_ex) for i in INTENTS},
                     "examples_train": [{"prompt": e["prompt"], "target": e["target"]} for e in train_ex[:3]],
                     "examples_held": [{"prompt": e["prompt"], "target": e["target"]} for e in held_ex[:3]]}
        for name, xs in (("TRAIN", train_ex[:3]), ("HELD-OUT", held_ex[:3])):
            for e in xs:
                log(f"{name} EXAMPLE ({e['template']}):\n{e['prompt']}{e['target']}")
        log("data", {k: v for k, v in R["data"].items() if not k.startswith("examples")})
        save_results()
        # ---- slice + model ----
        sdir = os.path.join(WORK, "slice0")
        R["build_stage0"] = build_slice(0, sdir, os.path.join(WORK, "dl0"))
        log("slice built", R["build_stage0"])
        from safetensors.torch import load_file
        emb = load_file(os.path.join(sdir, "embed.safetensors"))["weight"]
        emb = emb.to(torch.float16) if not TEST else emb.float()
        model, info = load_text_model(sdir, 0)
        shutil.rmtree(sdir, ignore_errors=True)
        info["embed_on"] = "cpu"
        info["embed_shape"] = list(emb.shape)
        R["load_stage0"] = info
        log("stage0 loaded", info)
        client = Client()
        s0 = Stage0(model, emb, tok, client)
        # dry-run fwd+bwd at max T (memory check), then reset peak
        T = R["data"]["T_max"]
        s0.model.train()
        H = s0.forward([4 + (i % 200) for i in range(T)])
        H.float().pow(2).mean().mul(s0.scale).backward()
        cuda_sync()
        s0.opt.zero_grad(set_to_none=True)
        R["load_stage0"]["dryrun_T"] = T
        R["load_stage0"]["dryrun_peak_GiB"] = peak_gib()
        del H
        if not TEST:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        R["phases"]["stage0_ready_s"] = round(time.time() - T0, 1)
        save_results()
        # ---- wait for stage 1 ----
        tw = time.time()
        while True:
            try:
                hl = client.health()
                if hl.get("ready"):
                    break
            except Exception:
                pass
            st = read_status(1)
            if st and st.get("phase") == "failed":
                raise RuntimeError(f"stage1 failed: {st.get('error')}")
            if time.time() - tw > 1500 or time.time() > DEADLINE:
                raise RuntimeError("stage1 not ready after 25 min")
            time.sleep(3)
        R["stage1_health_at_start"] = hl
        R["phases"]["stage1_wait_s"] = round(time.time() - tw, 1)
        R["phases"]["both_ready_s"] = round(time.time() - T0, 1)
        log("stage1 ready", hl)
        save_results()
        # ---- TEST: split correctness ----
        if TEST:
            R["split_check"] = verify_split(s0, train_tok)
            log("split_check", R["split_check"])
            save_results()
        # ---- cache vs no-cache check + mode selection ----
        chk = {}
        try:
            a = s0.generate(held_tok[0]["prompt_ids"], max_new=8, mode="cache")["ids"]
            chk["cache_first8"] = a
        except Exception as e:
            traceback.print_exc()
            chk["cache_error"] = repr(e)[:500]
            a = None
        b = s0.generate(held_tok[0]["prompt_ids"], max_new=8, mode="nocache")["ids"]
        chk["nocache_first8"] = b
        chk["match"] = a is not None and a[:8] == b[:8]
        s0.gen_mode = "cache" if chk["match"] else "nocache"
        chk["mode_used"] = s0.gen_mode
        R["cache_check"] = chk
        log("cache_check", chk)
        save_results()
        # ---- BEFORE ----
        R["before"] = {"heldout_loss": s0.eval_loss(held_tok)}
        log("before heldout loss", R["before"]["heldout_loss"]["loss_token_mean"])
        save_results()
        R["before"]["gen"] = s0.eval_gen(held_ex, held_tok)
        log("before gen", {k: v for k, v in R["before"]["gen"].items() if k != "texts"})
        save_results()
        gen_time = R["before"]["gen"]["seconds"]
        loss_time = R["before"]["heldout_loss"]["seconds"]
        # ---- TRAIN ----
        rng = random.Random(4321)
        order = []
        for ep in range(EPOCHS):
            idx = list(range(len(train_tok)))
            rng.shuffle(idx)
            order.append(idx)
        n_micro = sum(len(o) // ACCUM * ACCUM for o in order)
        total_opt = n_micro // ACCUM
        R["train"] = {"micro": [], "opt": [], "total_opt_planned": total_opt, "truncated": False}
        reserve = 1.4 * gen_time + 3 * loss_time + 240
        t_train = time.time()
        g_micro, stop = 0, False
        for ep, idx in enumerate(order):
            idx = idx[: len(idx) // ACCUM * ACCUM]
            for j, ii in enumerate(idx):
                last = (j % ACCUM) == ACCUM - 1
                if j % ACCUM == 0 and time.time() > DEADLINE - reserve:
                    stop = True
                    break
                rec = s0.micro(train_tok[ii], last, g_micro // ACCUM, total_opt)
                rec.update(epoch=ep + 1, micro=g_micro, example=ii)
                R["train"]["micro"].append(rec)
                g_micro += 1
                if last:
                    grp = R["train"]["micro"][-ACCUM:]
                    o = {"opt_idx": rec["opt_idx"], "epoch": ep + 1, "mean_loss": statistics.mean(r["loss"] for r in grp),
                         "stepped": rec["stepped"], "lr": rec.get("lr"), "ms": round(sum(r["total_ms"] for r in grp), 1)}
                    R["train"]["opt"].append(o)
                    log(f"opt {o['opt_idx']+1}/{total_opt} ep{ep+1} loss={o['mean_loss']:.4f} stepped={o['stepped']} lr={o['lr']} "
                        f"step_ms={o['ms']} rtt={rec['rtt_ms']} s1={rec['server_ms']} fwd={rec['s0_fwd_ms']} bwd={rec['s0_bwd_ms']}")
                    if rec["opt_idx"] % 5 == 0:
                        save_results()
            if stop:
                R["train"]["truncated"] = True
                log("training truncated by deadline")
                break
            if ep == 0 and EPOCHS > 1:
                R["train"]["heldout_loss_epoch1"] = s0.eval_loss(held_tok)
                log("heldout loss after epoch 1", R["train"]["heldout_loss_epoch1"]["loss_token_mean"])
                save_results()
        mic = R["train"]["micro"]
        R["train"]["seconds"] = round(time.time() - t_train, 1)
        R["train"]["skipped_stage0_self"] = s0.skipped_self
        R["train"]["skipped_by_stage1"] = s0.skipped_peer
        R["train"]["opt_steps_applied"] = sum(1 for o in R["train"]["opt"] if o["stepped"])
        if mic:
            def q(key):
                xs = sorted(r[key] for r in mic[1:] or mic)
                return {"median": statistics.median(xs), "p90": xs[int(0.9 * (len(xs) - 1))]}
            R["train"]["timing_ms"] = {k: q(k) for k in ("total_ms", "rtt_ms", "server_ms", "s0_fwd_ms", "s0_bwd_ms")}
            R["train"]["wire_bytes"] = {"req_median": statistics.median(r["req_bytes"] for r in mic), "resp_median": statistics.median(r["resp_bytes"] for r in mic),
                                        "req_total": sum(r["req_bytes"] for r in mic), "resp_total": sum(r["resp_bytes"] for r in mic)}
            R["train"]["h_absmax_max"] = max(r["h_absmax"] for r in mic)
            n1 = [r["loss"] for r in mic if r["epoch"] == 1]
            n2 = [r["loss"] for r in mic if r["epoch"] == 2]
            R["train"]["mean_loss_epoch1"] = statistics.mean(n1) if n1 else None
            R["train"]["mean_loss_epoch2"] = statistics.mean(n2) if n2 else None
            with open(os.path.join(OUT, "train_curve.csv"), "w") as f:
                cols = ["epoch", "micro", "opt_idx", "example", "T", "loss", "finite_s1", "last", "stepped", "lr", "rtt_ms", "server_ms",
                        "s0_fwd_ms", "s0_bwd_ms", "total_ms", "req_bytes", "resp_bytes", "h_absmax"]
                f.write(",".join(cols) + "\n")
                for r in mic:
                    f.write(",".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n")
        R["peak_GiB_stage0_train"] = peak_gib()
        R["nvidia_smi_after_train"] = nvsmi()
        save_results()
        # ---- AFTER ----
        R["after"] = {"heldout_loss": s0.eval_loss(held_tok)}
        log("after heldout loss", R["after"]["heldout_loss"]["loss_token_mean"])
        save_results()
        R["after"]["gen"] = s0.eval_gen(held_ex, held_tok)
        log("after gen", {k: v for k, v in R["after"]["gen"].items() if k != "texts"})
        save_results()
        fixed = []
        for i in range(N_FIXED):
            fixed.append({"prompt": held_ex[i]["prompt"], "gold": held_ex[i]["target"].strip(), "before": R["before"]["gen"]["texts"][i],
                          "after": R["after"]["gen"]["texts"][i]})
        R["fixed_examples"] = fixed
        with open(os.path.join(OUT, "gen_examples.md"), "w") as f:
            f.write(f"# Held-out generations BEFORE vs AFTER Split-LoRA training ({'TEST_MODE tiny model' if TEST else REPO}, K={K})\n\n")
            f.write(f"Decoding: greedy, max {MAX_NEW} new tokens, stop at newline/EOS, mode={s0.gen_mode}.\n\n")
            for i, x in enumerate(fixed):
                f.write(f"## Example {i+1}\n\n**Prompt**\n```\n{x['prompt']}\n```\n**Gold**\n```\n{x['gold']}\n```\n"
                        f"**Before**\n```\n{x['before']}\n```\n**After**\n```\n{x['after']}\n```\n\n")
        # ---- SAVE ----
        p0 = os.path.join(OUT, "stage0_lora.safetensors")
        p1 = os.path.join(OUT, "stage1_lora.safetensors")
        R["adapters"] = {"stage0": save_lora(s0.model, p0, 0), "stage1": client.post_json("/save", {"path": p1})}
        log("adapters", R["adapters"])
        save_results()
        # ---- RELOAD ----
        client.post_json("/lora_init", {"mode": "fresh"})
        reset_lora(s0.model, "fresh", 0)
        zero_loss = s0.eval_loss(held_tok[:2])["loss_token_mean"]
        r1 = client.post_json("/load", {"path": p1})
        r0 = load_lora(s0.model, p0)
        rl = s0.eval_loss(held_tok)
        rg = [s0.generate(held_tok[i]["prompt_ids"])["text"] for i in range(N_FIXED)]
        post = R["after"]["heldout_loss"]["loss_token_mean"]
        rel = abs(rl["loss_token_mean"] - post) / max(1e-12, abs(post))
        same = rg == [x["after"] for x in fixed]
        R["reload_check"] = {"loss_after_fresh_reinit_first2": zero_loss, "reloaded_heldout_loss": rl["loss_token_mean"], "post_train_heldout_loss": post,
                             "rel_diff": rel, "loss_ok": rel < 1e-3, "generations_identical": same, "reloaded_generations": rg,
                             "load_stage0": r0, "load_stage1": r1, "pass": bool(rel < 1e-3 and same)}
        log("reload_check", {k: v for k, v in R["reload_check"].items() if k != "reloaded_generations"})
        R["status"] = "ok"
    except Exception as e:
        traceback.print_exc()
        R["status"] = "FAIL " + repr(e)[:800]
        R["traceback"] = traceback.format_exc()[-4000:]
    try:
        R["stage1_metrics"] = Client().post_json("/metrics", {})
    except Exception as e:
        R["stage1_metrics_error"] = repr(e)[:300]
    R["peak_GiB_stage0"] = peak_gib()
    R["wall_s_stage0_end"] = round(time.time() - T0, 1)
    R["summary"] = make_summary(R)
    save_results()
    try:
        Client().req("POST", "/shutdown", b"{}")
    except Exception:
        pass
    write_status(0, phase="done")
    print("FINAL_SUMMARY " + json.dumps(R["summary"], default=str), flush=True)


def make_summary(r):
    g = lambda *ks: _get(r, ks)
    s = {"status": g("status"), "test_mode": TEST, "split_k": K,
         "heldout_loss_before": g("before", "heldout_loss", "loss_token_mean"), "heldout_loss_epoch1": g("train", "heldout_loss_epoch1", "loss_token_mean"),
         "heldout_loss_after": g("after", "heldout_loss", "loss_token_mean")}
    for ph in ("before", "after"):
        for k in ("valid_json_rate", "exact_schema_rate", "exact_match_rate"):
            s[f"{ph}_{k}"] = g(ph, "gen", k)
    s.update({"train_loss_ep1": g("train", "mean_loss_epoch1"), "train_loss_ep2": g("train", "mean_loss_epoch2"),
              "opt_steps_applied": g("train", "opt_steps_applied"), "opt_steps_planned": g("train", "total_opt_planned"),
              "skipped_by_stage1": g("train", "skipped_by_stage1"), "skipped_stage0_self": g("train", "skipped_stage0_self"),
              "step_ms_median": g("train", "timing_ms", "total_ms", "median"), "rtt_ms_median": g("train", "timing_ms", "rtt_ms", "median"),
              "req_bytes": g("train", "wire_bytes", "req_median"), "resp_bytes": g("train", "wire_bytes", "resp_median"),
              "gen_mode": g("cache_check", "mode_used"), "cache_match": g("cache_check", "match"), "reload_pass": g("reload_check", "pass"),
              "split_check_pass": g("split_check", "pass"), "peak_GiB_stage0": g("peak_GiB_stage0"), "peak_GiB_stage1": g("stage1_metrics", "peak_GiB"),
              "lm_head_nf4": g("stage1_health_at_start", "lm_head_nf4"), "wall_s": round(time.time() - T0, 1)})
    return s


def _get(d, ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


# ============================== MAIN ==============================
def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    for s in (0, 1):
        try:
            os.remove(STATUS(s))
        except FileNotFoundError:
            pass
    log(f"main: TEST_MODE={TEST} OUT={OUT} WORK={WORK} K={K}")
    if not TEST:
        log(subprocess.run("nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader; df -h /tmp | tail -1; free -g | sed -n 2p",
                           shell=True, capture_output=True, text=True).stdout)
        log(subprocess.run("pip install -q -U 'bitsandbytes>=0.46.1' 2>&1 | tail -2", shell=True, capture_output=True, text=True).stdout)
    if TEST:
        # build the fake repo once before spawning so the two stages do not race on it
        make_fake_repo()
    token = secrets.token_urlsafe(32)
    procs = {}
    files = {}
    threads = []
    for role, gpu in (("stage1", "1"), ("stage0", "0")):
        env = dict(os.environ, RUN_TOKEN=token, RUN_T0=str(T0), CUDA_VISIBLE_DEVICES=gpu, OUT_DIR=OUT, WORK_DIR=WORK, PYTHONUNBUFFERED="1")
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), role], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
        procs[role] = p
        files[role] = open(os.path.join(OUT, f"{role}.log"), "w")

        def pump(role=role, p=p):
            pre = "S1| " if role == "stage1" else "S0| "
            for line in p.stdout:
                line = line.rstrip("\n")
                files[role].write(line + "\n")
                files[role].flush()
                if "Loading weights" in line or "it/s]" in line or "s/it]" in line:
                    continue
                print(pre + line[:2000], flush=True)

        th = threading.Thread(target=pump, daemon=True)
        th.start()
        threads.append(th)
    hard = T0 + BUDGET_S
    while time.time() < hard and procs["stage0"].poll() is None:
        time.sleep(2)
    if procs["stage0"].poll() is None:
        log("main: hard budget reached, killing stage0")
        procs["stage0"].kill()
    t = time.time()
    while procs["stage1"].poll() is None and time.time() - t < 90:
        time.sleep(1)
    for role, p in procs.items():
        if p.poll() is None:
            log(f"main: killing {role}")
            p.kill()
        p.wait()
    for th in threads:
        th.join(timeout=5)
    for f in files.values():
        f.close()
    # merge stage1's own metrics file into results.json
    try:
        rp = os.path.join(OUT, "results.json")
        res = json.load(open(rp)) if os.path.exists(rp) else {"status": "stage0 wrote nothing"}
        sp = os.path.join(OUT, "stage1_metrics.json")
        if os.path.exists(sp):
            res["stage1"] = json.load(open(sp))
        res["return_codes"] = {r: p.returncode for r, p in procs.items()}
        res["total_wall_s"] = round(time.time() - T0, 1)
        res.setdefault("summary", {})
        res["summary"]["total_wall_s"] = res["total_wall_s"]
        if res.get("stage1", {}).get("status"):
            res["summary"]["stage1_status"] = res["stage1"]["status"]
        jdump(res, rp)
        print("FINAL_SUMMARY " + json.dumps(res["summary"], default=str), flush=True)
    except Exception:
        traceback.print_exc()
    log("main: done")


if __name__ == "__main__":
    try:
        if ROLE == "stage1":
            stage1_main()
        elif ROLE == "stage0":
            stage0_main()
        else:
            main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
    sys.exit(0)
