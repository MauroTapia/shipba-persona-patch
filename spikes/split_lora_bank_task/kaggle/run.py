# Split-LoRA bank-statement task: Qwen/Qwen3.8-27B split at K across two T4 processes over HTTP (SBC1 frames).
# Copy of spikes/split_lora_qwen27b_gen/kaggle/run.py (same split, NF4, LoRA, optimizer, wire); only the task, the
# 3-variant test evaluation (base cold / base + few-shot / Split-LoRA) and the reload logits check changed.
# Roles: (none) = main orchestrator, "stage1" = server (layers K..63 + norm + lm_head), "stage0" = driver (embed + layers 0..K-1).
# TEST_MODE=1    CPU dry run, no torch, no model, no internet: dataset build + hash check, prompts, scorer self-test, result writers.
# TEST_MODE=tiny same 2-process code paths as the GPU run, on CPU with a tiny random qwen3_5 model and a byte tokenizer.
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
import tempfile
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
DRY = os.environ.get("TEST_MODE", "0") == "1"  # torch-free dry run
TEST = os.environ.get("TEST_MODE", "0") == "tiny"  # tiny-model CPU run of the real code paths
REPO = "Qwen/Qwen3.8-27B"
K = int(os.environ.get("SPLIT_K", "4" if TEST else "32"))
PORT = int(os.environ.get("PORT", "8100"))
TOKEN = os.environ.get("RUN_TOKEN", "")
OUT = os.environ.get("OUT_DIR") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else None if DRY else os.path.abspath("./out"))
WORK = os.environ.get("WORK_DIR") or ("/tmp/sgtest" if TEST else "/tmp")
BUDGET_S = float(os.environ.get("BUDGET_S", "4440"))  # 74 min: main kills children here
DEADLINE = T0 + BUDGET_S - 120  # stage processes aim to be done by here
TMAX = int(os.environ.get("TMAX", "100000" if TEST else "192"))
LORA_R = int(os.environ.get("LORA_R", "16"))
LR = float(os.environ.get("LR", "1e-2" if TEST else "2e-4"))
ACCUM = int(os.environ.get("ACCUM", "4"))
EPOCHS = int(os.environ.get("EPOCHS", "2"))
N_TRAIN = int(os.environ.get("N_TRAIN", "8" if TEST else "120"))  # 2 epochs x 120 = 240 micro-steps = 60 optimizer steps
N_VAL = int(os.environ.get("N_VAL", "4" if TEST else "20"))  # val loss only, never reported as a result
N_TEST = int(os.environ.get("N_TEST", "3" if TEST else "40"))
N_FIXED = min(5, N_TEST, N_VAL)  # reload check: generations on the first N_FIXED test rows, logits on the first N_FIXED val rows
MAX_NEW = int(os.environ.get("MAX_NEW", "12" if TEST else "128"))
FEWSHOT_RESERVE_S = float(os.environ.get("FEWSHOT_RESERVE_S", "1800"))  # few-shot pass stops this long before DEADLINE (train + LoRA pass + reload ~1700 s)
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


# ---------------- bank statement line -> JSON task ----------------
# The block between the BEGIN/END markers is a verbatim copy of examples/make_bank_task.py (the Kaggle kernel cannot
# import repo files). Keep it in sync with: python spikes/split_lora_bank_task/check_embed.py --write
# >>> BEGIN bank_task generator >>>
import datetime as _bt_dt
import hashlib as _bt_hashlib
import json as _bt_json
import random as _bt_random
import re as _bt_re

RUBROS = ["supermercado", "delivery", "combustible", "farmacia", "transporte", "servicios", "telefonia", "viajes", "transferencias", "otros"]
FLAGS = ["debito_automatico", "devolucion", "moneda_extranjera", "posible_duplicado"]
FIELDS = ["comercio", "rubro", "fecha", "moneda", "monto_centavos", "sentido", "cuota", "cuotas_total", "flags"]
SEEDS = {"train": 1234, "val": 777, "test": 999}
SIZES = {"train": 120, "val": 20, "test": 40}
N_VAL_SMALL = 4
PHENOMENA = ["simple", "cuotas", "devolucion", "usd", "debito_automatico", "transferencia", "duplicado", "casi_duplicado"]
_MES = ["ENE", "FEB", "MAR", "ABR", "MAY", "JUN", "JUL", "AGO", "SEP", "OCT", "NOV", "DIC"]
_PROCS = ["PAYU*AR*", "DLO*", "GETNET*"]
_KIND_TAG = {"plain": "simple", "cuotas": "cuotas", "devolucion": "devolucion", "usd": "usd", "debaut": "debito_automatico", "transfer": "transferencia"}
_CAP = {"P": "plain", "C": "cuotas", "D": "devolucion", "U": "usd", "A": "debaut", "T": "transfer"}

# Merchant catalog: (id, pool, canonical name, rubro, raw descriptors, capabilities, (min, max) amount in currency units, brand).
# Capabilities: P plain, C cuotas, D devolucion, U usd (USD-only merchant), A debito automatico, T transferencia.
# `brand` is the distinctive core string used by the leakage asserts (together with name and descriptors).
_MERCHANTS = [
    # ---- train pool (train + val) ----
    ("coto", "train", "Coto", "supermercado", ["COTO", "COTO CICSA"], "PCD", (4000, 180000), "COTO"),
    ("jumbo", "train", "Jumbo", "supermercado", ["JUMBO", "JUMBO RETAIL"], "PCD", (5000, 200000), "JUMBO"),
    ("la_esquina", "train", "Almacen La Esquina", "supermercado", ["ALMACEN LA ESQUINA"], "PD", (1500, 40000), "LA ESQUINA"),
    ("don_tito", "train", "Autoservicio Don Tito", "supermercado", ["AUTOSERV DON TITO", "AUTOSERVICIO DON TITO"], "P", (2000, 60000), "DON TITO"),
    ("la_economia", "train", "Supermercado La Economia", "supermercado", ["SUPERM LA ECONOMIA", "SUPERMERCADO LA ECONOMIA"], "PD", (3000, 90000), "LA ECONOMIA"),
    ("pedidosya", "train", "PedidosYa", "delivery", ["PEDIDOSYA*PEDIDO", "PEDIDOS YA"], "PD", (6000, 45000), "PEDIDOS"),
    ("lo_de_ruben", "train", "Empanadas Lo de Ruben", "delivery", ["EMPANADAS LO DE RUBEN"], "P", (8000, 30000), "RUBEN"),
    ("ypf", "train", "YPF", "combustible", ["YPF SERVICLUB", "YPF FULL"], "P", (15000, 95000), "YPF"),
    ("shell", "train", "Shell", "combustible", ["SHELL", "SHELL SELECT"], "P", (15000, 90000), "SHELL"),
    ("fcia_pueblo", "train", "Farmacia del Pueblo", "farmacia", ["FARMACIA DEL PUEBLO", "FCIA DEL PUEBLO"], "PD", (2500, 70000), "DEL PUEBLO"),
    ("dr_ahorro", "train", "Dr Ahorro", "farmacia", ["DR AHORRO", "FCIAS DR AHORRO"], "PD", (2000, 50000), "AHORRO"),
    ("sube", "train", "SUBE", "transporte", ["SUBE RECARGA", "CARGA SUBE"], "P", (2000, 20000), "SUBE"),
    ("cabify", "train", "Cabify", "transporte", ["CABIFY", "PAYU*AR*CABIFY"], "PD", (3500, 28000), "CABIFY"),
    ("edenor", "train", "Edenor", "servicios", ["EDENOR"], "PA", (9000, 85000), "EDENOR"),
    ("metrogas", "train", "Metrogas", "servicios", ["METROGAS"], "PA", (6000, 60000), "METROGAS"),
    ("aysa", "train", "AySA", "servicios", ["AYSA"], "A", (5000, 40000), "AYSA"),
    ("movistar", "train", "Movistar", "telefonia", ["MOVISTAR", "TELEFONICA MOVISTAR"], "PA", (12000, 45000), "MOVISTAR"),
    ("personal", "train", "Personal", "telefonia", ["PERSONAL", "TELECOM PERSONAL"], "PA", (11000, 42000), "PERSONAL"),
    ("aerolineas", "train", "Aerolineas Argentinas", "viajes", ["AEROLINEAS ARG", "AEROLINEAS ARGENTINAS"], "PCD", (90000, 1500000), "AEROLINEAS"),
    ("turismo_sur", "train", "Turismo del Sur", "viajes", ["TURISMO DEL SUR EVT"], "PC", (150000, 2000000), "TURISMO DEL SUR"),
    ("airbnb", "train", "Airbnb", "viajes", ["AIRBNB * HMQ4", "AIRBNB"], "U", (40, 900), "AIRBNB"),
    ("brubank", "train", "Brubank", "transferencias", ["BRUBANK"], "T", (5000, 600000), "BRUBANK"),
    ("bco_nacion", "train", "Banco Nacion", "transferencias", ["BCO NACION", "BANCO NACION"], "T", (5000, 800000), "NACION"),
    ("netflix", "train", "Netflix", "otros", ["NETFLIX.COM", "DLO*NETFLIX"], "U", (7, 20), "NETFLIX"),
    ("spotify", "train", "Spotify", "otros", ["DLO*SPOTIFY", "SPOTIFY P1A2B3"], "U", (3, 12), "SPOTIFY"),
    ("tornillo", "train", "Ferreteria El Tornillo", "otros", ["FERRETERIA EL TORNILLO", "FERRET EL TORNILLO"], "PCD", (3000, 250000), "TORNILLO"),
    ("fravega", "train", "Fravega", "otros", ["FRAVEGA", "FRAVEGA SACI"], "PCD", (60000, 1800000), "FRAVEGA"),
    ("sportclub", "train", "SportClub", "otros", ["SPORTCLUB"], "A", (25000, 60000), "SPORTCLUB"),
    # ---- test pool (never in train/val, not even in 'Anterior:') ----
    ("carrefour", "test", "Carrefour", "supermercado", ["CARREFOUR HIPER", "CARREFOUR MARKET", "CARREFOUR EXPRESS"], "PCD", (4000, 200000), "CARREFOUR"),
    ("el_trebol", "test", "Supermercado El Trebol", "supermercado", ["SUPERM EL TREBOL", "SUPERMERCADO EL TREBOL"], "PD", (2500, 80000), "TREBOL"),
    ("rappi", "test", "Rappi", "delivery", ["RAPPI*RAPPIPRIME", "RAPPI*RESTAURANTES"], "PD", (3000, 45000), "RAPPI"),
    ("los_hermanos", "test", "Rotiseria Los Hermanos", "delivery", ["ROTISERIA LOS HERMANOS"], "P", (7000, 35000), "LOS HERMANOS"),
    ("axion", "test", "Axion", "combustible", ["AXION ENERGY", "AXION"], "P", (15000, 95000), "AXION"),
    ("puma", "test", "Puma", "combustible", ["PUMA ENERGY"], "P", (15000, 90000), "PUMA"),
    ("farmacity", "test", "Farmacity", "farmacia", ["FARMACITY"], "PD", (2000, 70000), "FARMACITY"),
    ("santa_lucia", "test", "Farmacia Santa Lucia", "farmacia", ["FCIA SANTA LUCIA", "FARMACIA SANTA LUCIA"], "PD", (2000, 50000), "SANTA LUCIA"),
    ("uber", "test", "Uber", "transporte", ["UBER *TRIP", "UBER"], "PD", (3000, 30000), "UBER"),
    ("trenes", "test", "Trenes Argentinos", "transporte", ["TRENES ARGENTINOS", "TRENES ARG"], "P", (1500, 25000), "TRENES"),
    ("edesur", "test", "Edesur", "servicios", ["EDESUR"], "PA", (9000, 85000), "EDESUR"),
    ("naturgy", "test", "Naturgy", "servicios", ["NATURGY BAN", "NATURGY"], "PA", (6000, 60000), "NATURGY"),
    ("claro", "test", "Claro", "telefonia", ["CLARO", "CLARO ARGENTINA"], "PA", (11000, 45000), "CLARO"),
    ("telecentro", "test", "Telecentro", "telefonia", ["TELECENTRO"], "PA", (15000, 40000), "TELECENTRO"),
    ("despegar", "test", "Despegar", "viajes", ["DESPEGAR.COM", "DESPEGAR"], "PCD", (90000, 2000000), "DESPEGAR"),
    ("flybondi", "test", "Flybondi", "viajes", ["FLYBONDI"], "PC", (60000, 600000), "FLYBONDI"),
    ("booking", "test", "Booking", "viajes", ["BOOKING.COM", "BOOKING.COM HOTEL"], "U", (60, 1200), "BOOKING"),
    ("uala", "test", "Uala", "transferencias", ["UALA"], "T", (5000, 500000), "UALA"),
    ("naranja_x", "test", "Naranja X", "transferencias", ["NARANJA X"], "T", (5000, 500000), "NARANJA"),
    ("amazon", "test", "Amazon", "otros", ["AMAZON MKTPLACE", "AMAZON.COM"], "U", (15, 700), "AMAZON"),
    ("apple", "test", "Apple", "otros", ["APPLE.COM/BILL"], "U", (1, 30), "APPLE"),
    ("megatlon", "test", "Megatlon", "otros", ["MEGATLON"], "A", (30000, 70000), "MEGATLON"),
    ("don_quijote", "test", "Libreria Don Quijote", "otros", ["LIBRERIA DON QUIJOTE"], "PCD", (4000, 120000), "QUIJOTE"),
    ("musimundo", "test", "Musimundo", "otros", ["MUSIMUNDO"], "PC", (50000, 1500000), "MUSIMUNDO"),
]
MERCHANTS = [{"id": a, "pool": b, "name": c, "rubro": d, "aliases": e, "kinds": {_CAP[x] for x in f}, "range": g, "brand": h}
             for a, b, c, d, e, f, g, h in _MERCHANTS]
_MERCHANT_BY_ID = {m["id"]: m for m in MERCHANTS}

# Line formats ("templates"). Keys are movement kinds; transfers use transfer_in / transfer_out.
# Slots: dd mm yy yyyy MES alias star ar plain op4 op6 op8 suc3 suc4 cta7 i n i2 n2.
_TEMPLATES = [
    # ---- train formats (train + val) ----
    ("tr01_comprobante", "train", {"plain": "{dd}/{mm} {alias} {op6} {ar}", "cuotas": "{dd}/{mm} {alias} {op6} CUOTA {i2}/{n2} {ar}"}),
    ("tr02_procesador", "train", {"plain": "{dd}/{mm} {star} {op4} {ar}", "devolucion": "{dd}/{mm} {star} {op4} -{ar}",
                                  "usd": "{dd}/{mm} {star} {op4} USD {ar}"}),
    ("tr03_csv_cuenta", "train", {"plain": "{dd}-{mm}-{yyyy};COMPRA CON DEBITO {alias};-{plain}", "debaut": "{dd}-{mm}-{yyyy};DEBITO AUTOMATICO {alias};-{plain}",
                                  "transfer_in": "{dd}-{mm}-{yyyy};TRANSFERENCIA RECIBIDA {alias};{plain}",
                                  "transfer_out": "{dd}-{mm}-{yyyy};TRANSFERENCIA ENVIADA {alias};-{plain}"}),
    ("tr04_cuota_de", "train", {"plain": "{dd}/{mm} {alias} {ar}", "cuotas": "{dd}/{mm} {alias} CUOTA {i} DE {n} {ar}"}),
    ("tr05_debito_automatico", "train", {"debaut": "{dd}/{mm} DEBITO AUTOMATICO {alias} REF {op8} {ar}"}),
    ("tr06_sufijo_moneda", "train", {"plain": "{dd}/{mm} {alias} {ar} ARS", "usd": "{dd}/{mm} {alias} {ar} USD"}),
    ("tr07_dd_mes", "train", {"plain": "{dd} {MES} {alias} {ar}", "cuotas": "{dd} {MES} {alias} CUOTA {i2}/{n2} {ar}",
                              "devolucion": "{dd} {MES} DEV. {alias} {ar}-"}),
    ("tr08_pipes", "train", {"plain": "{dd}/{mm}/{yy} | {alias} | {ar} | ARS", "usd": "{dd}/{mm}/{yy} | {alias} | {ar} | USD",
                             "devolucion": "{dd}/{mm}/{yy} | DEV {alias} | -{ar} | ARS"}),
    ("tr09_anulacion_cr", "train", {"plain": "{dd}/{mm} COMPRA {alias} {ar}", "devolucion": "{dd}/{mm} ANULACION {alias} {ar} CR"}),
    ("tr10_debin", "train", {"transfer_in": "{dd}/{mm} DEBIN RECIBIDO {alias} ID {op8} {ar}", "transfer_out": "{dd}/{mm} DEBIN ENVIADO {alias} ID {op8} {ar}"}),
    ("tr11_pos_debito", "train", {"plain": "{dd}/{mm} COMPRA DEBITO {alias} TERM {op4} $ {ar}", "debaut": "{dd}/{mm} DEB AUTOMATICO {alias} $ {ar}"}),
    ("tr12_iso", "train", {"plain": "{yyyy}-{mm}-{dd}  {alias}  $ {ar}", "cuotas": "{yyyy}-{mm}-{dd}  {alias}  Cuota {i}/{n}  $ {ar}",
                           "usd": "{yyyy}-{mm}-{dd}  {alias}  US$ {ar}"}),
    # ---- test-only formats ----
    ("te01_c_punto", "test", {"plain": "{dd}/{mm} {alias} {suc4} {ar}", "cuotas": "{dd}/{mm} {alias} {suc4} C.{i2}/{n2} {ar}"}),
    ("te02_ddmes_suc", "test", {"plain": "{dd}{MES} {alias} SUC {suc3} {ar}", "devolucion": "{dd}{MES} DEVOLUCION {alias} SUC {suc3} {ar}-"}),
    ("te03_debaut_cta", "test", {"debaut": "{dd}/{mm} DEB.AUT. {alias} CTA {cta7} {ar}"}),
    ("te04_usd_punto", "test", {"plain": "{dd}.{mm} {alias} $ {ar}", "usd": "{dd}.{mm} {alias} U$S {ar}"}),
    ("te05_cuenta_nro_op", "test", {"plain": "{dd}/{mm}/{yyyy} DEB. COMPRA {alias} NRO.OP {op6} -{ar}",
                                    "debaut": "{dd}/{mm}/{yyyy} DEB. AUTOM. {alias} NRO.OP {op6} -{ar}",
                                    "transfer_in": "{dd}/{mm}/{yyyy} CRED. TRF {alias} NRO.OP {op6} {ar}",
                                    "transfer_out": "{dd}/{mm}/{yyyy} DEB. TRF {alias} NRO.OP {op6} -{ar}"}),
    ("te06_parentesis", "test", {"plain": "{dd}-{MES} {alias} $ {ar}", "cuotas": "{dd}-{MES} {alias} (CUOTA {i} DE {n}) $ {ar}",
                                 "devolucion": "{dd}-{MES} DEVOL. {alias} $ -{ar}"}),
]
TEMPLATES = [{"id": a, "pool": b, "fmt": c, "kinds": {("transfer" if k.startswith("transfer") else k) for k in c}} for a, b, c in _TEMPLATES]

# One block of 20 (kind, overlay) slots, shuffled per block: every split gets the same phenomenon proportions.
# overlay: dup = 'Anterior:' is the same movement (posible_duplicado); near = same merchant, other amount or date;
# orig = the original purchase of a refund (same merchant and amount, earlier date); None = another merchant.
_PATTERN = ([("plain", "dup"), ("plain", "near")] + [("plain", None)] * 4
            + [("cuotas", "dup"), ("cuotas", "near"), ("cuotas", None)]
            + [("devolucion", "orig"), ("devolucion", "orig"), ("devolucion", None)]
            + [("usd", "dup"), ("usd", None), ("usd", None)]
            + [("debaut", "dup"), ("debaut", "near"), ("debaut", None)]
            + [("transfer", None), ("transfer", None)])

SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "bank_task_movimiento",
    "description": "Un movimiento de resumen de tarjeta o cuenta bancaria argentina. Orden de claves fijo (x-key-order); el exact match lo exige.",
    "type": "object",
    "x-key-order": FIELDS,
    "required": FIELDS,
    "additionalProperties": False,
    "properties": {
        "comercio": {"type": "string", "minLength": 1, "description": "Nombre canónico: sin sucursal, sin ids, sin prefijos de procesador. Ej: \"Carrefour\""},
        "rubro": {"enum": RUBROS},
        "fecha": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$", "description": "YYYY-MM-DD; el año sale de la línea 'Período:'"},
        "moneda": {"enum": ["ARS", "USD"]},
        "monto_centavos": {"type": "integer", "exclusiveMinimum": 0, "description": "El signo va en 'sentido'"},
        "sentido": {"enum": ["egreso", "ingreso"]},
        "cuota": {"type": ["integer", "null"], "minimum": 1},
        "cuotas_total": {"type": ["integer", "null"], "minimum": 1, "description": "cuota y cuotas_total: los dos null o los dos int"},
        "flags": {"type": "array", "uniqueItems": True, "items": {"enum": FLAGS}, "description": "Orden alfabético; [] si no hay"},
    },
}

INSTRUCTIONS = """Extraé el movimiento de una línea de resumen de tarjeta o de cuenta bancaria argentina.
Respondé con UNA sola línea de JSON, con estas 9 claves y en este orden exacto:
{"comercio": string, "rubro": string, "fecha": "YYYY-MM-DD", "moneda": "ARS"|"USD", "monto_centavos": int, "sentido": "egreso"|"ingreso", "cuota": int|null, "cuotas_total": int|null, "flags": [string]}

Reglas:
- comercio: nombre canónico del comercio, sin sucursal, sin números de comprobante o cuenta y sin prefijos de procesador (PAYU*AR*, DLO*, GETNET*). Abreviaturas expandidas (FCIA -> Farmacia).
- rubro: uno de supermercado, delivery, combustible, farmacia, transporte, servicios, telefonia, viajes, transferencias, otros.
- fecha: YYYY-MM-DD; el año sale de la línea "Período:".
- moneda: "ARS" o "USD".
- monto_centavos: entero mayor que 0, en centavos (12.450,00 -> 1245000). El signo no va acá, va en "sentido".
- sentido: "egreso" o "ingreso". Las devoluciones y las transferencias recibidas son "ingreso".
- cuota y cuotas_total: en una compra en cuotas, el número de cuota y el total (cuota 2 de 6 -> 2 y 6). Si no es en cuotas, los dos null.
- flags: lista en orden alfabético, [] si no hay ninguno. Valores: debito_automatico, devolucion, moneda_extranjera (la moneda es USD), posible_duplicado (la línea "Anterior:" tiene el mismo comercio, el mismo monto y la misma fecha).

Ejemplos:
"""


def _ar(cents):
    return f"{cents // 100:,}".replace(",", ".") + f",{cents % 100:02d}"


def _amount(rng, m, kind):
    lo, hi = m["range"]
    if kind == "usd":
        return rng.randint(lo * 100, hi * 100)
    r = rng.random()
    if r < 0.55:
        return max(10, (rng.randint(lo, hi) // 10) * 10) * 100
    if r < 0.8:
        return rng.randint(lo, hi) * 100
    return rng.randint(lo * 100, hi * 100)


def _merchants(pool, kind, exclude=None):
    return [m for m in MERCHANTS if m["pool"] == pool and kind in m["kinds"] and m["id"] != exclude]


def _pick_merchant(rng, pool, kind, exclude=None, counts=None):
    """Rubro first, then merchant. With `counts` (rubro -> rows so far) the least used rubro wins: balanced rubros per split."""
    ms = _merchants(pool, kind, exclude)
    rubros = sorted({m["rubro"] for m in ms}, key=RUBROS.index)
    if counts is not None:
        low = min(counts.get(r, 0) for r in rubros)
        rubros = [r for r in rubros if counts.get(r, 0) == low]
    rubro = rng.choice(rubros)
    return rng.choice([m for m in ms if m["rubro"] == rubro])


def _movement(rng, m, kind, date):
    mv = {"merchant": m["id"], "kind": kind, "date": date, "alias": rng.choice(m["aliases"]), "cur": "USD" if kind == "usd" else "ARS",
          "cents": _amount(rng, m, kind), "cuota": None, "incoming": False, "op": rng.randrange(10 ** 8), "suc": rng.randint(1, 999),
          "cta": rng.randrange(10 ** 7)}
    if kind == "cuotas":
        n = rng.choice([3, 6, 6, 9, 12, 12, 18])
        mv["cuota"] = (rng.randint(1, n), n)
        mv["cents"] = max(100, mv["cents"] // n)
    if kind == "transfer":
        mv["incoming"] = rng.random() < 0.5
    return mv


def render_line(tpl, mv):
    key = mv["kind"] if mv["kind"] != "transfer" else ("transfer_in" if mv["incoming"] else "transfer_out")
    d, a = mv["date"], mv["alias"]
    i, n = mv["cuota"] or (0, 0)
    ctx = {"dd": f"{d.day:02d}", "mm": f"{d.month:02d}", "yy": f"{d.year % 100:02d}", "yyyy": f"{d.year}", "MES": _MES[d.month - 1],
           "alias": a, "star": a if "*" in a else _PROCS[mv["op"] % 3] + a, "ar": _ar(mv["cents"]),
           "plain": f"{mv['cents'] // 100},{mv['cents'] % 100:02d}", "op4": f"{mv['op'] % 10 ** 4:04d}", "op6": f"{mv['op'] % 10 ** 6:06d}",
           "op8": f"{mv['op']:08d}", "suc3": str(mv["suc"]), "suc4": f"{mv['suc']:04d}", "cta7": f"{mv['cta']:07d}",
           "i": str(i), "n": str(n), "i2": f"{i:02d}", "n2": f"{n:02d}"}
    return tpl["fmt"][key].format(**ctx)


def _same_movement(a, b):
    return a["merchant"] == b["merchant"] and a["cents"] == b["cents"] and a["date"] == b["date"] and a["cur"] == b["cur"]


def gold_for(mv, anterior):
    m = _MERCHANT_BY_ID[mv["merchant"]]
    flags = []
    if mv["kind"] == "debaut":
        flags.append("debito_automatico")
    if mv["kind"] == "devolucion":
        flags.append("devolucion")
    if mv["cur"] == "USD":
        flags.append("moneda_extranjera")
    if _same_movement(mv, anterior):
        flags.append("posible_duplicado")
    ingreso = mv["kind"] == "devolucion" or (mv["kind"] == "transfer" and mv["incoming"])
    return {"comercio": m["name"], "rubro": m["rubro"], "fecha": mv["date"].isoformat(), "moneda": mv["cur"], "monto_centavos": mv["cents"],
            "sentido": "ingreso" if ingreso else "egreso", "cuota": mv["cuota"][0] if mv["cuota"] else None,
            "cuotas_total": mv["cuota"][1] if mv["cuota"] else None, "flags": sorted(flags)}


def make_example(rng, split, kind, overlay, counts=None):
    pool = "test" if split == "test" else "train"
    tpl = rng.choice([t for t in TEMPLATES if t["pool"] == pool and kind in t["kinds"]])
    m = _pick_merchant(rng, pool, kind, counts=counts)
    year, month = rng.choice([2025, 2026, 2027]), rng.randint(1, 12)
    day = rng.randint(2 if overlay in ("orig", "near") else 1, 28)
    mv = _movement(rng, m, kind, _bt_dt.date(year, month, day))
    if overlay == "dup":
        ant = dict(mv)
        if len(m["aliases"]) > 1 and rng.random() < 0.4:
            ant["alias"] = rng.choice([a for a in m["aliases"] if a != mv["alias"]])
        if rng.random() < 0.5:
            ant["op"] = rng.randrange(10 ** 8)
    elif overlay == "near":
        ant = dict(mv, op=rng.randrange(10 ** 8))
        if rng.random() < 0.5:
            while ant["cents"] == mv["cents"]:
                ant["cents"] = _movement(rng, m, kind, mv["date"])["cents"]
        else:
            ant["date"] = mv["date"].replace(day=rng.randint(1, day - 1))
    elif overlay == "orig":
        ant = dict(mv, kind="plain", op=rng.randrange(10 ** 8), date=mv["date"].replace(day=rng.randint(max(1, day - 6), day - 1)))
    else:
        akind = rng.choice(sorted(k for k in tpl["kinds"] if _merchants(pool, k, exclude=m["id"])))
        am = _pick_merchant(rng, pool, akind, exclude=m["id"])
        ant = _movement(rng, am, akind, mv["date"].replace(day=rng.randint(1, day)))
    gold = gold_for(mv, ant)
    assert ("posible_duplicado" in gold["flags"]) == (overlay == "dup")
    prompt = f"Período: {year}-{month:02d}\nAnterior: {render_line(tpl, ant)}\nMovimiento: {render_line(tpl, mv)}\nJSON:"
    phen = [_KIND_TAG[kind]] + (["duplicado"] if overlay == "dup" else ["casi_duplicado"] if overlay in ("near", "orig") else [])
    return {"prompt": prompt, "completion": " " + _bt_json.dumps(gold, ensure_ascii=False) + "\n", "gold": gold, "merchant_id": m["id"],
            "template_id": tpl["id"], "phenomena": phen, "split": split}


def make_dataset(split, n, seed):
    """Deterministic list of n rows for split in {"train", "val", "test"} (val = train pools, other seed)."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split {split!r}")
    rng = _bt_random.Random(seed)
    slots = []
    while len(slots) < n:
        blk = list(_PATTERN)
        rng.shuffle(blk)
        slots += blk
    out, seen, counts = [], set(), {}
    for kind, overlay in slots[:n]:
        for _ in range(100):
            ex = make_example(rng, split, kind, overlay, counts)
            if ex["prompt"] not in seen:
                break
        seen.add(ex["prompt"])
        counts[ex["gold"]["rubro"]] = counts.get(ex["gold"]["rubro"], 0) + 1
        out.append(ex)
    return out


def check_schema(d):
    """Exact keys in order, types and enums of the 9-field schema."""
    if not isinstance(d, dict) or list(d.keys()) != FIELDS:
        return False
    isint = lambda x: isinstance(x, int) and not isinstance(x, bool)  # noqa: E731
    ok = isinstance(d["comercio"], str) and d["comercio"].strip() != ""
    ok = ok and d["rubro"] in RUBROS if isinstance(d["rubro"], str) else False
    ok = ok and isinstance(d["fecha"], str) and _bt_re.fullmatch(r"\d{4}-\d{2}-\d{2}", d["fecha"]) is not None
    if ok:
        try:
            _bt_dt.date.fromisoformat(d["fecha"])
        except ValueError:
            ok = False
    ok = ok and d["moneda"] in ("ARS", "USD") if isinstance(d["moneda"], str) else False
    ok = ok and isint(d["monto_centavos"]) and d["monto_centavos"] > 0
    ok = ok and d["sentido"] in ("egreso", "ingreso") if isinstance(d["sentido"], str) else False
    c, ct = d["cuota"], d["cuotas_total"]
    ok = ok and ((c is None and ct is None) or (isint(c) and isint(ct) and 1 <= c <= ct))
    f = d["flags"]
    ok = ok and isinstance(f, list) and all(isinstance(x, str) and x in FLAGS for x in f) and f == sorted(set(f))
    return bool(ok)


def judge(gen, gold):
    """Per-example verdict on the first line of a generation."""
    line = gen.split("\n")[0].strip()
    try:
        d = _bt_json.loads(line)
    except Exception:
        return {"valid_json": False, "exact_schema": False, "exact_match": False, "fields": {f: False for f in gold}}
    sch = check_schema(d)
    fields = {f: isinstance(d, dict) and f in d and d[f] == gold[f] and type(d[f]) is type(gold[f]) for f in gold}
    return {"valid_json": True, "exact_schema": sch, "exact_match": bool(sch and d == gold and list(d.keys()) == list(gold.keys())), "fields": fields}


def score(gens, golds, phenomena=None):
    """Same keys as run.py score_generations (n, valid_json_rate, exact_schema_rate, exact_match_rate, field_accuracy) + by_phenomenon."""
    n = len(gens)
    fields = list(golds[0].keys())
    js = [judge(g, gold) for g, gold in zip(gens, golds)]
    out = {"n": n, "valid_json_rate": sum(j["valid_json"] for j in js) / n, "exact_schema_rate": sum(j["exact_schema"] for j in js) / n,
           "exact_match_rate": sum(j["exact_match"] for j in js) / n, "field_accuracy": {f: sum(j["fields"][f] for j in js) / n for f in fields},
           "by_phenomenon": {}}
    if phenomena is not None:
        for ph in PHENOMENA:
            idx = [i for i, p in enumerate(phenomena) if ph in p]
            if idx:
                out["by_phenomenon"][ph] = {"n": len(idx), "exact_match_rate": sum(js[i]["exact_match"] for i in idx) / len(idx),
                                            "valid_json_rate": sum(js[i]["valid_json"] for i in idx) / len(idx),
                                            "exact_schema_rate": sum(js[i]["exact_schema"] for i in idx) / len(idx)}
    return out


def fewshot_examples(train_rows):
    """3 train rows for the fair baseline: one cuotas, one devolucion, one duplicado (first match of each)."""
    pick = [next(r for r in train_rows if "cuotas" in r["phenomena"] and "duplicado" not in r["phenomena"]),
            next(r for r in train_rows if "devolucion" in r["phenomena"] and "casi_duplicado" in r["phenomena"]),
            next(r for r in train_rows if "duplicado" in r["phenomena"] and "cuotas" not in r["phenomena"])]
    return pick


def fewshot_prefix(train_rows):
    return INSTRUCTIONS + "\n" + "".join(r["prompt"] + r["completion"] + "\n" for r in fewshot_examples(train_rows))


def to_jsonl(rows):
    return "".join(_bt_json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def sha256_text(s):
    return _bt_hashlib.sha256(s.encode("utf-8")).hexdigest()


def prompts_sha256(rows):
    return sha256_text("\n".join(r["prompt"] for r in rows))


def leak_keys(m):
    return sorted({m["name"].upper(), m["brand"].upper(), *[a.upper() for a in m["aliases"]]})


FEWSHOT_PREFIX = fewshot_prefix(make_dataset("train", SIZES["train"], SEEDS["train"]))
# <<< END bank_task generator <<<

# sha256 of the files written by `python examples/make_bank_task.py --out examples` (default sizes and seeds).
# The run logs the same hashes in results.json -> data_hash; check_embed.py refreshes these values.
EXPECTED_SHA256 = {
    "train_jsonl": "07bff33045c6b24f4515b6fad966308643639258b42926aba7efb099aa432f45",
    "val_jsonl": "2c3c74e465d1cc77c387c45686a6ee12cab13e8d9eb42ab6f452cbc26a723e85",
    "val_small_jsonl": "826034b738ce7c0c57bc2db5902c26e32476e84aee659014231d2dd021bd9414",
    "test_jsonl": "bfd0ba535e4b97d85c90becff22d8ddab29404bb125dbf18e9b379f3a3fd6b3e",
    "fewshot_prefix": "d334d41099461a346303d7c755926db739d97573daed793a707cc819f1972f90",
    "test_prompts": "8a5ebf73a3d796cbbabae1d45a2da97887377255812791fe3ee8df774bfb7c5a",
}
REPO_EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "examples")


def build_bank_data():
    """Full default splits (train 120 / val 20 / val_small 4 / test 40), their hashes and the hash check."""
    rows = {"train": make_dataset("train", SIZES["train"], SEEDS["train"]), "val": make_dataset("val", SIZES["val"], SEEDS["val"]),
            "test": make_dataset("test", SIZES["test"], SEEDS["test"])}
    rows["val_small"] = rows["val"][:N_VAL_SMALL]
    h = {f"{k}_jsonl": sha256_text(to_jsonl(v)) for k, v in rows.items()}
    h["test_prompts"] = prompts_sha256(rows["test"])
    h["fewshot_prefix"] = sha256_text(FEWSHOT_PREFIX)
    files = {}
    for k in rows:
        fp = os.path.join(REPO_EXAMPLES, f"bank_task_{k}.jsonl")
        if os.path.exists(fp):
            files[f"{k}_jsonl"] = sha256_file(fp) == h[f"{k}_jsonl"]
    fp = os.path.join(REPO_EXAMPLES, "bank_task_fewshot_prefix.txt")
    if os.path.exists(fp):
        files["fewshot_prefix"] = sha256_file(fp) == h["fewshot_prefix"]
    chk = {"hashes": h, "expected": EXPECTED_SHA256, "match_expected": bool(EXPECTED_SHA256) and all(h.get(k) == v for k, v in EXPECTED_SHA256.items()),
           "repo_files_match": files or None}
    return rows, chk


VARIANTS = [("base_cold", "Base en frío"), ("base_fewshot", "Base + schema + few-shot"), ("split_lora", "Split-LoRA")]
VARIANT_PROMPT = {"base_cold": "cold prompt (§2.5), no adapter", "base_fewshot": "FEWSHOT_PREFIX + cold prompt, no adapter",
                  "split_lora": "cold prompt (§2.5), trained adapter"}


def variant_record(name, rows, texts, prompt_lens):
    """Score one variant on the test rows. Rows without a generation (deadline) count as empty output (wrong)."""
    full = list(texts) + [""] * (len(rows) - len(texts))
    sc = score(full, [r["gold"] for r in rows], [r["phenomena"] for r in rows])
    return {"variant": name, "label": dict(VARIANTS)[name], "prompt": VARIANT_PROMPT[name], **sc, "n_generated": len(texts),
            "truncated": len(texts) < len(rows), "prompt_tokens_median": statistics.median(prompt_lens),
            "prompt_tokens_mean": round(statistics.mean(prompt_lens), 1), "prompt_tokens_max": max(prompt_lens),
            "predictions": full, "verdicts": [judge(g, r["gold"]) for g, r in zip(full, rows)]}


def brief(v):
    return {k: v.get(k) for k in ("valid_json_rate", "exact_schema_rate", "exact_match_rate", "prompt_tokens_median", "n_generated", "seconds")}


def describe_data(train_rows, val_rows, test_rows, train_tok, val_tok, prompts, tok_name, dropped):
    tt = train_tok + val_tok
    return {"n_train": len(train_tok), "n_val": len(val_tok), "n_test": len(test_rows), "dropped_by_tmax": dropped, "tokenizer": tok_name,
            "train_templates": sorted({r["template_id"] for r in train_rows}), "test_templates": sorted({r["template_id"] for r in test_rows}),
            "train_merchants": len({r["merchant_id"] for r in train_rows}), "test_merchants": len({r["merchant_id"] for r in test_rows}),
            "T_max": max(t["T"] for t in tt), "T_mean": round(statistics.mean(t["T"] for t in tt), 1),
            "target_tokens_mean": round(statistics.mean(t["n_target"] for t in tt), 1),
            "prompt_tokens_median": {k: statistics.median(len(x) for x in v) for k, v in prompts.items()},
            "fewshot_prefix_chars": len(FEWSHOT_PREFIX),
            "rubro_counts": {"train": _counts(train_rows, lambda r: [r["gold"]["rubro"]]), "test": _counts(test_rows, lambda r: [r["gold"]["rubro"]])},
            "phenomenon_counts": {"train": _counts(train_rows, lambda r: r["phenomena"]), "test": _counts(test_rows, lambda r: r["phenomena"])},
            "examples_train": [{"prompt": r["prompt"], "completion": r["completion"]} for r in train_rows[:3]],
            "examples_test": [{"prompt": r["prompt"], "completion": r["completion"]} for r in test_rows[:3]]}


def _counts(rows, keys):
    c = {}
    for r in rows:
        for k in keys(r):
            c[k] = c.get(k, 0) + 1
    return dict(sorted(c.items()))


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def results_table_md(r):
    vs = r.get("variants", {})
    cols = [(k, lab) for k, lab in VARIANTS]
    cell = lambda k, *ks: _pct(_get(vs.get(k, {}), ks)) if k in vs else "n/a"
    n = _get(r, ("data", "n_test"))
    lines = [f"| métrica (test, n={n}; 1 ejemplo = {100 / n:.1f} pts) | " + " | ".join(lab for _, lab in cols) + " |" if n else
             "| métrica | " + " | ".join(lab for _, lab in cols) + " |", "|---|" + "---|" * len(cols)]
    lines.append("| **exact match (registro)** | " + " | ".join(f"**{cell(k, 'exact_match_rate')}**" for k, _ in cols) + " |")
    lines.append("| schema exacto | " + " | ".join(cell(k, "exact_schema_rate") for k, _ in cols) + " |")
    lines.append("| JSON válido | " + " | ".join(cell(k, "valid_json_rate") for k, _ in cols) + " |")
    for f in FIELDS:
        lines.append(f"| campo `{f}` | " + " | ".join(cell(k, "field_accuracy", f) for k, _ in cols) + " |")
    for ph in PHENOMENA:
        nn = next((_get(vs[k], ("by_phenomenon", ph, "n")) for k, _ in cols if k in vs and _get(vs[k], ("by_phenomenon", ph, "n"))), None)
        if nn:
            lines.append(f"| EM {ph} (n={nn}) | " + " | ".join(cell(k, "by_phenomenon", ph, "exact_match_rate") for k, _ in cols) + " |")
    lines.append("| tokens de prompt (mediana) | " + " | ".join(str(_get(vs.get(k, {}), ("prompt_tokens_median",))) if k in vs else "n/a" for k, _ in cols) + " |")
    lines.append("| generaciones hechas | " + " | ".join(str(_get(vs.get(k, {}), ("n_generated",))) if k in vs else "n/a" for k, _ in cols) + " |")
    return "\n".join(lines) + "\n"


def write_test_outputs(r, rows):
    """results_table.md, gen_examples.md (all test rows x 3 variants, for replay) and test_predictions.jsonl."""
    vs = r.get("variants", {})
    table = results_table_md(r)
    with open(os.path.join(OUT, "results_table.md"), "w", encoding="utf-8") as f:
        f.write(table)
    with open(os.path.join(OUT, "test_predictions.jsonl"), "w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            d = {"idx": i, "template_id": row["template_id"], "merchant_id": row["merchant_id"], "phenomena": row["phenomena"],
                 "prompt": row["prompt"], "gold": row["gold"]}
            for k, _ in VARIANTS:
                if k in vs:
                    d[k] = vs[k]["predictions"][i]
                    d[k + "_exact"] = vs[k]["verdicts"][i]["exact_match"]
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "gen_examples.md"), "w", encoding="utf-8") as f:
        f.write(f"# Bank task: test generations, 3 variants ({'TEST_MODE ' + ('dry run' if DRY else 'tiny model') if (DRY or TEST) else REPO}, K={K})\n\n")
        f.write(f"Decoding: greedy, max {MAX_NEW} new tokens, stop at newline/EOS. Test = only unseen merchants x only unseen line formats.\n\n")
        f.write(table + "\n")
        for i, row in enumerate(rows):
            f.write(f"## {i + 1}. `{row['template_id']}` / `{row['merchant_id']}` / {', '.join(row['phenomena'])}\n\n```\n{row['prompt']}\n```\n"
                    f"**Gold**\n```\n{json.dumps(row['gold'], ensure_ascii=False)}\n```\n")
            for k, lab in VARIANTS:
                if k in vs:
                    ok = "OK" if vs[k]["verdicts"][i]["exact_match"] else "X"
                    f.write(f"**{lab}** [{ok}]\n```\n{vs[k]['predictions'][i].rstrip()}\n```\n")
            f.write("\n")
    return table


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
    t = tok.encode(ex["completion"]) + [tok.eos_token_id]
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


def supervised_ce(hs, labels, lm_head, return_logits=False):
    """Logits only at supervised positions (shifted labels != -100); fp32 CE. Returns (sum, count[, logits])."""
    import torch.nn.functional as F
    lab = labels[:, 1:]
    sel = lab != -100
    x = hs[:, :-1][sel]
    logits = lm_head(x).float()
    ce = F.cross_entropy(logits, lab[sel], reduction="sum")
    return (ce, int(sel.sum()), logits) if return_logits else (ce, int(sel.sum()))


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
        self.ref_logits = {}  # (tag, key) -> CPU fp32 logits at supervised positions (save/reload check)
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
                T = TMAX if not TEST else 64  # probe at the real TMAX (192): memory check before any real request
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

    def loss_sum(self, h, labels, return_logits=False):
        T = h.shape[1]
        pos = self.torch.arange(T, device=h.device)[None]
        hs = self.inner(inputs_embeds=h, position_ids=pos, use_cache=False).last_hidden_state
        return supervised_ce(hs, labels, self.lm_head, return_logits)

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
                tag = meta.get("logits_tag")
                with torch.no_grad():
                    if tag:
                        s, n, logits = self.loss_sum(h, labels, return_logits=True)
                    else:
                        s, n = self.loss_sum(h, labels)
                cuda_sync()
                rec.update(eval=True, loss=float(s) / n, server_ms=round((time.perf_counter() - t0) * 1000, 1))
                self.records.append(rec)
                out = {"loss": rec["loss"], "loss_sum": float(s), "n": n, "server_ms": rec["server_ms"]}
                if tag:
                    cur = logits.detach().float().cpu()
                    key = str(meta.get("key"))
                    if meta.get("compare_to"):
                        ref = self.ref_logits.pop((meta["compare_to"], key), None)
                        out["logits_max_abs_diff"] = float((cur - ref).abs().max()) if ref is not None and ref.shape == cur.shape else -1.0
                    else:
                        self.ref_logits[(tag, key)] = cur
                return encode({}, out)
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

    def eval_loss(self, data, logits_tag=None, compare_to=None):
        """Token-mean loss via stage 1. logits_tag: stage 1 keeps the supervised logits (tag, i); with compare_to it
        instead returns the max abs diff against the kept (compare_to, i) logits."""
        torch = self.torch
        self.model.eval()
        tot, n, per, diffs = 0.0, 0, [], []
        t = time.time()
        for i, ex in enumerate(data):
            with torch.no_grad():
                H = self.forward(ex["ids"])
            m = {"eval": True}
            if logits_tag:
                m.update(logits_tag=logits_tag, key=i, compare_to=compare_to)
            frame = encode({"h": H.float().cpu().numpy(), "labels": np.array([ex["labels"]], dtype=np.int64)}, m, wire=H_WIRE)
            _, meta, _, _ = self.c.post_frame("/step", frame)
            tot += meta["loss_sum"]
            n += meta["n"]
            per.append(meta["loss"])
            if "logits_max_abs_diff" in meta:
                diffs.append(meta["logits_max_abs_diff"])
        r = {"loss_token_mean": tot / n, "loss_example_mean": sum(per) / len(per), "per_example": [round(x, 5) for x in per],
             "tokens": n, "seconds": round(time.time() - t, 1)}
        if diffs:
            r["logits_max_abs_diff"] = max(diffs) if min(diffs) >= 0 else -1.0
        return r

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

    def eval_gen(self, name, rows, prompt_ids, deadline=None):
        """Greedy generation (stop at newline/EOS, MAX_NEW) on every test row; rows not reached before `deadline` score as empty."""
        t = time.time()
        gens = []
        for ids in prompt_ids:
            if deadline is not None and time.time() > deadline:
                log(f"{name}: deadline reached after {len(gens)}/{len(prompt_ids)} generations")
                break
            gens.append(self.generate(ids))
        rec = variant_record(name, rows, [g["text"] for g in gens], [len(x) for x in prompt_ids])
        rec.update(mode=self.gen_mode, seconds=round(time.time() - t, 1),
                   ms_per_token_mean=round(statistics.mean(g["ms_per_token"] for g in gens), 1) if gens else None,
                   gen_tokens_mean=round(statistics.mean(len(g["ids"]) for g in gens), 1) if gens else None)
        return rec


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
                   "n_train": N_TRAIN, "n_val": N_VAL, "n_test": N_TEST, "max_new_tokens": MAX_NEW, "loss_scale_init": LOSS_SCALE,
                   "h_wire": H_WIRE, "grad_wire": "fp32", "tmax": TMAX, "test_mode": TEST, "task": "bank", "seeds": SEEDS,
                   "variants": VARIANT_PROMPT, "decoding": "greedy, stop at newline/EOS", "fewshot_reserve_s": FEWSHOT_RESERVE_S,
                   "budget_s": BUDGET_S}
    R["status"] = "running"
    save_results()
    try:
        R["env"] = env_versions()
        log("env", R["env"])
        if TEST:
            make_fake_repo()
        # ---- data (generator embedded above; byte-identical to examples/bank_task_*.jsonl, see data_hash) ----
        tok = ByteTok() if TEST else HFTok(REPO)
        rows, hchk = build_bank_data()
        R["data_hash"] = hchk
        log("data_hash", json.dumps(hchk["hashes"]), "match_expected:", hchk["match_expected"], "repo_files_match:", hchk["repo_files_match"])
        if not hchk["match_expected"]:
            log("WARNING: generated data does NOT match EXPECTED_SHA256 (examples/bank_task_*.jsonl)")
        train_rows, val_rows, test_rows = rows["train"][:N_TRAIN], rows["val"][:N_VAL], rows["test"][:N_TEST]
        train_tok = [tokenize_example(tok, r) for r in train_rows]
        val_tok = [tokenize_example(tok, r) for r in val_rows]
        dropped = {"train": [i for i, t in enumerate(train_tok) if t["T"] > TMAX], "val": [i for i, t in enumerate(val_tok) if t["T"] > TMAX]}
        train_tok = [t for t in train_tok if t["T"] <= TMAX]
        val_tok = [t for t in val_tok if t["T"] <= TMAX]
        # test prompts are never filtered by TMAX (generation only)
        prompts = {"base_cold": [tok.encode(r["prompt"]) for r in test_rows],
                   "base_fewshot": [tok.encode(FEWSHOT_PREFIX + r["prompt"]) for r in test_rows]}
        prompts["split_lora"] = prompts["base_cold"]
        R["data"] = describe_data(train_rows, val_rows, test_rows, train_tok, val_tok, prompts, "bytes (TEST_MODE stub)" if TEST else REPO, dropped)
        R["test_rows"] = [{"idx": i, "prompt": r["prompt"], "gold": r["gold"], "phenomena": r["phenomena"], "merchant_id": r["merchant_id"],
                           "template_id": r["template_id"]} for i, r in enumerate(test_rows)]
        for name, xs in (("TRAIN", train_rows[:2]), ("TEST", test_rows[:2])):
            for e in xs:
                log(f"{name} EXAMPLE ({e['template_id']}):\n{e['prompt']}{e['completion']}")
        log("data", {k: v for k, v in R["data"].items() if not k.startswith("examples")})
        if dropped["train"] or dropped["val"]:
            log(f"WARNING: TMAX={TMAX} dropped train {dropped['train']} val {dropped['val']}")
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
            a = s0.generate(prompts["base_cold"][0], max_new=8, mode="cache")["ids"]
            chk["cache_first8"] = a
        except Exception as e:
            traceback.print_exc()
            chk["cache_error"] = repr(e)[:500]
            a = None
        b = s0.generate(prompts["base_cold"][0], max_new=8, mode="nocache")["ids"]
        chk["nocache_first8"] = b
        chk["match"] = a is not None and a[:8] == b[:8]
        s0.gen_mode = "cache" if chk["match"] else "nocache"
        chk["mode_used"] = s0.gen_mode
        R["cache_check"] = chk
        log("cache_check", chk)
        save_results()
        # ---- BEFORE: val loss + two base variants on test (fresh LoRA has B=0, i.e. exactly the base model) ----
        R["before"] = {"val_loss": s0.eval_loss(val_tok)}
        log("before val loss", R["before"]["val_loss"]["loss_token_mean"])
        save_results()
        R["variants"] = {}
        R["variants"]["base_cold"] = s0.eval_gen("base_cold", test_rows, prompts["base_cold"])
        log("base_cold", brief(R["variants"]["base_cold"]))
        write_test_outputs(R, test_rows)
        save_results()
        R["variants"]["base_fewshot"] = s0.eval_gen("base_fewshot", test_rows, prompts["base_fewshot"], deadline=DEADLINE - FEWSHOT_RESERVE_S)
        log("base_fewshot", brief(R["variants"]["base_fewshot"]))
        write_test_outputs(R, test_rows)
        save_results()
        gen_time = R["variants"]["base_cold"]["seconds"]
        loss_time = R["before"]["val_loss"]["seconds"]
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
        reserve = 1.6 * gen_time + 3 * loss_time + 240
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
                R["train"]["val_loss_epoch1"] = s0.eval_loss(val_tok)
                log("val loss after epoch 1", R["train"]["val_loss_epoch1"]["loss_token_mean"])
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
        R["after"] = {"val_loss": s0.eval_loss(val_tok)}
        log("after val loss", R["after"]["val_loss"]["loss_token_mean"])
        R["loss_curve"] = {"val_before": R["before"]["val_loss"]["loss_token_mean"], "val_epoch1": _get(R, ("train", "val_loss_epoch1", "loss_token_mean")),
                           "val_after": R["after"]["val_loss"]["loss_token_mean"],
                           "train_opt_mean_loss": [round(o["mean_loss"], 5) for o in R["train"]["opt"]]}
        save_results()
        # ---- SAVE (before the LoRA generations: a late kill still leaves the adapters) ----
        p0 = os.path.join(OUT, "stage0_lora.safetensors")
        p1 = os.path.join(OUT, "stage1_lora.safetensors")
        R["adapters"] = {"stage0": save_lora(s0.model, p0, 0), "stage1": client.post_json("/save", {"path": p1})}
        log("adapters", R["adapters"])
        save_results()
        # ---- Split-LoRA variant on test ----
        R["variants"]["split_lora"] = s0.eval_gen("split_lora", test_rows, prompts["split_lora"], deadline=DEADLINE)
        log("split_lora", brief(R["variants"]["split_lora"]))
        log("RESULTS TABLE\n" + write_test_outputs(R, test_rows))
        save_results()
        # ---- RELOAD: fresh re-init, load both files, compare val loss, logits and generations ----
        if time.time() < DEADLINE - 30:
            post_lg = s0.eval_loss(val_tok[:N_FIXED], logits_tag="post")
            client.post_json("/lora_init", {"mode": "fresh"})
            reset_lora(s0.model, "fresh", 0)
            zero_loss = s0.eval_loss(val_tok[:2])["loss_token_mean"]
            r1 = client.post_json("/load", {"path": p1})
            r0 = load_lora(s0.model, p0)
            rl = s0.eval_loss(val_tok)
            rlg = s0.eval_loss(val_tok[:N_FIXED], logits_tag="reload", compare_to="post")
            lora = R["variants"]["split_lora"]
            nf = min(N_FIXED, lora["n_generated"])
            rg = [s0.generate(prompts["split_lora"][i])["text"] for i in range(nf)]
            post = R["after"]["val_loss"]["loss_token_mean"]
            rel = abs(rl["loss_token_mean"] - post) / max(1e-12, abs(post))
            same = rg == lora["predictions"][:nf]
            diff = rlg.get("logits_max_abs_diff")
            logits_ok = diff is not None and 0 <= diff <= 1e-2
            R["reload_check"] = {"loss_after_fresh_reinit_first2": zero_loss, "reloaded_val_loss": rl["loss_token_mean"], "post_train_val_loss": post,
                                 "rel_diff": rel, "loss_ok": rel < 1e-3, "logits_examples": N_FIXED, "logits_positions": rlg["tokens"],
                                 "logits_max_abs_diff": diff, "logits_ok": logits_ok, "logits_loss_post": post_lg["loss_token_mean"],
                                 "logits_loss_reloaded": rlg["loss_token_mean"], "generations_compared": nf, "generations_identical": same,
                                 "reloaded_generations": rg, "load_stage0": r0, "load_stage1": r1, "pass": bool(rel < 1e-3 and same and logits_ok)}
            log("reload_check", {k: v for k, v in R["reload_check"].items() if k != "reloaded_generations"})
        else:
            R["reload_check"] = {"skipped": "deadline", "pass": None}
            log("reload_check skipped: deadline")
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
    s = {"status": g("status"), "test_mode": TEST, "dry_run": DRY, "split_k": K,
         "data_hash_match": g("data_hash", "match_expected"), "test_prompts_sha256": g("data_hash", "hashes", "test_prompts"),
         "val_loss_before": g("before", "val_loss", "loss_token_mean"), "val_loss_epoch1": g("train", "val_loss_epoch1", "loss_token_mean"),
         "val_loss_after": g("after", "val_loss", "loss_token_mean")}
    for v, _ in VARIANTS:
        for k in ("exact_match_rate", "exact_schema_rate", "valid_json_rate", "prompt_tokens_median", "n_generated"):
            s[f"{v}_{k}"] = g("variants", v, k)
    s.update({"train_loss_ep1": g("train", "mean_loss_epoch1"), "train_loss_ep2": g("train", "mean_loss_epoch2"),
              "opt_steps_applied": g("train", "opt_steps_applied"), "opt_steps_planned": g("train", "total_opt_planned"),
              "train_truncated": g("train", "truncated"),
              "skipped_by_stage1": g("train", "skipped_by_stage1"), "skipped_stage0_self": g("train", "skipped_stage0_self"),
              "step_ms_median": g("train", "timing_ms", "total_ms", "median"), "rtt_ms_median": g("train", "timing_ms", "rtt_ms", "median"),
              "req_bytes": g("train", "wire_bytes", "req_median"), "resp_bytes": g("train", "wire_bytes", "resp_median"),
              "gen_mode": g("cache_check", "mode_used"), "cache_match": g("cache_check", "match"), "reload_pass": g("reload_check", "pass"),
              "reload_logits_max_abs_diff": g("reload_check", "logits_max_abs_diff"),
              "split_check_pass": g("split_check", "pass"), "peak_GiB_stage0": g("peak_GiB_stage0"), "peak_GiB_stage1": g("stage1_metrics", "peak_GiB"),
              "lm_head_nf4": g("stage1_health_at_start", "lm_head_nf4"), "wall_s": round(time.time() - T0, 1)})
    return s


def _get(d, ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


# ============================== TEST_MODE=1: dry run (no torch, no model, no internet) ==============================
def _corruptions():
    """(name, fn(gold) -> generation text, expected (valid_json, exact_schema, exact_match)). Exercises the scorer."""
    dump = lambda d: " " + json.dumps(d, ensure_ascii=False) + "\n"

    def upd(g, **kw):
        d = dict(g)
        d.update(kw)
        return d

    def swap_first(g):
        ks = list(g)
        return {ks[1]: g[ks[1]], ks[0]: g[ks[0]], **{k: g[k] for k in ks[2:]}}

    return [
        ("truncated_json", lambda g: dump(g)[: len(dump(g)) // 2], (False, False, False)),
        ("prose", lambda g: " El comercio es " + g["comercio"] + ".\n", (False, False, False)),
        ("monto_float", lambda g: dump(upd(g, monto_centavos=g["monto_centavos"] / 100)), (True, False, False)),
        ("monto_string_ar", lambda g: dump(upd(g, monto_centavos=f"{g['monto_centavos'] // 100:,}".replace(",", ".") + ",00")), (True, False, False)),
        ("key_order", lambda g: dump(swap_first(g)), (True, False, False)),
        ("extra_key", lambda g: dump({**g, "categoria": g["rubro"]}), (True, False, False)),
        ("flags_unsorted", lambda g: dump(upd(g, flags=["posible_duplicado", "debito_automatico"])), (True, False, False)),
        ("cuota_string", lambda g: dump(upd(g, cuota="2/6", cuotas_total=None)), (True, False, False)),
        ("rubro_out_of_enum", lambda g: dump(upd(g, rubro="gastronomia")), (True, False, False)),
        ("wrong_year", lambda g: dump(upd(g, fecha=str(int(g["fecha"][:4]) + 1) + g["fecha"][4:])), (True, True, False)),
        ("branch_in_name", lambda g: dump(upd(g, comercio=g["comercio"].upper() + " SUC 211")), (True, True, False)),
        ("sentido_flipped", lambda g: dump(upd(g, sentido="egreso" if g["sentido"] == "ingreso" else "ingreso")), (True, True, False)),
        ("gold_then_junk", lambda g: dump(g) + "Período: 2026-12\n", (True, True, True)),
    ]


def dry_main():
    """CPU-only, torch-free: dataset build + hash check, prompt construction, scorer self-test and the result writers."""
    global OUT
    OUT = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="bank_task_dry_")
    os.makedirs(OUT, exist_ok=True)
    fails = []

    def need(cond, msg):
        log(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    log(f"dry run: TEST_MODE=1 OUT={OUT} (no torch, no model)")
    R.clear()
    R.update({"config": {"repo": REPO, "split_k": int(os.environ.get("SPLIT_K", "32")), "tmax": int(os.environ.get("TMAX", "192")),
                         "max_new_tokens": int(os.environ.get("MAX_NEW", "128")), "n_train": int(os.environ.get("N_TRAIN", "120")),
                         "n_val": int(os.environ.get("N_VAL", "20")), "n_test": int(os.environ.get("N_TEST", "40")), "lr": LR, "lora_r": LORA_R,
                         "grad_accum": ACCUM, "epochs": EPOCHS, "variants": VARIANT_PROMPT, "seeds": SEEDS, "task": "bank", "dry_run": True},
              "phases": {}, "test_mode": False, "dry_run": True, "status": "running"})
    cfg = R["config"]
    # ---- data + hashes ----
    rows, hchk = build_bank_data()
    R["data_hash"] = hchk
    log("data_hash", json.dumps(hchk["hashes"]))
    need(hchk["match_expected"], "generated data matches EXPECTED_SHA256 (examples/bank_task_*.jsonl)")
    if hchk["repo_files_match"] is not None:
        need(all(hchk["repo_files_match"].values()), f"byte-identical to the repo files: {hchk['repo_files_match']}")
    train_rows, val_rows, test_rows = rows["train"][: cfg["n_train"]], rows["val"][: cfg["n_val"]], rows["test"][: cfg["n_test"]]
    need((len(train_rows), len(val_rows), len(rows["val_small"]), len(test_rows)) == (120, 20, 4, 40), "split sizes 120 / 20 / 4 / 40")
    n_opt = EPOCHS * (len(train_rows) // ACCUM)
    need((EPOCHS * len(train_rows), n_opt) == (240, 60), f"schedule: {EPOCHS * len(train_rows)} micro-steps, {n_opt} optimizer steps (accum {ACCUM})")
    need(not ({r["template_id"] for r in test_rows} & {r["template_id"] for r in train_rows + val_rows}), "no test template in train/val")
    need(not ({r["merchant_id"] for r in test_rows} & {r["merchant_id"] for r in train_rows + val_rows}), "no test merchant in train/val")
    # ---- prompts (byte tokenizer stub stands in for the Qwen tokenizer) ----
    tok = ByteTok()
    train_tok = [tokenize_example(tok, r) for r in train_rows]
    val_tok = [tokenize_example(tok, r) for r in val_rows]
    prompts = {"base_cold": [tok.encode(r["prompt"]) for r in test_rows], "base_fewshot": [tok.encode(FEWSHOT_PREFIX + r["prompt"]) for r in test_rows]}
    prompts["split_lora"] = prompts["base_cold"]
    need(all(tok.decode(p) == r["prompt"] for p, r in zip(prompts["base_cold"], test_rows)), "cold prompt = §2.5 prompt, round-trips through the tokenizer")
    need(all(tok.decode(p) == FEWSHOT_PREFIX + r["prompt"] for p, r in zip(prompts["base_fewshot"], test_rows)), "few-shot prompt = FEWSHOT_PREFIX + cold prompt")
    need(all(r["prompt"].startswith("Período: ") and "\nAnterior: " in r["prompt"] and "\nMovimiento: " in r["prompt"] and r["prompt"].endswith("\nJSON:")
             for r in test_rows), "prompt format Período / Anterior / Movimiento / JSON:")
    need(all(t["labels"].count(-100) == len(tok.encode(r["prompt"])) for t, r in zip(train_tok, train_rows)), "labels mask exactly the prompt tokens")
    R["data"] = describe_data(train_rows, val_rows, test_rows, train_tok, val_tok, prompts, "bytes (TEST_MODE stub)", {"train": [], "val": []})
    R["test_rows"] = [{"idx": i, "prompt": r["prompt"], "gold": r["gold"], "phenomena": r["phenomena"], "merchant_id": r["merchant_id"],
                       "template_id": r["template_id"]} for i, r in enumerate(test_rows)]
    log("data", {k: v for k, v in R["data"].items() if not k.startswith("examples")})
    # ---- scorer self-test ----
    golds = [r["gold"] for r in test_rows]
    ph = [r["phenomena"] for r in test_rows]
    perfect = score([r["completion"] for r in test_rows], golds, ph)
    need(perfect["exact_match_rate"] == perfect["exact_schema_rate"] == perfect["valid_json_rate"] == 1.0, "gold-as-prediction: 100% valid / schema / EM")
    need(all(v == 1.0 for v in perfect["field_accuracy"].values()) and all(v["exact_match_rate"] == 1.0 for v in perfect["by_phenomenon"].values()),
         "gold-as-prediction: every field and every phenomenon at 100%")
    need(set(perfect) == {"n", "valid_json_rate", "exact_schema_rate", "exact_match_rate", "field_accuracy", "by_phenomenon"}, "score() keys")
    corr = _corruptions()
    st = {}
    for name, fn, exp in corr:
        got = [judge(fn(g), g) for g in golds]
        ok = all((j["valid_json"], j["exact_schema"], j["exact_match"]) == exp for j in got)
        st[name] = {"expected_valid_schema_exact": exp, "ok": ok}
        need(ok, f"corrupted prediction '{name}' -> valid/schema/exact = {exp}")
    one = judge(dict((c[0], c[1]) for c in corr)["wrong_year"](golds[0]), golds[0])
    need(not one["fields"]["fecha"] and all(v for f, v in one["fields"].items() if f != "fecha"), "wrong_year breaks only the fecha field")
    R["scorer_selftest"] = {"gold_as_prediction": {k: perfect[k] for k in ("valid_json_rate", "exact_schema_rate", "exact_match_rate")}, "corruptions": st}
    # ---- fake predictions through the real result writers ----
    fake = {"base_cold": [corr[i % len(corr)][1](g) for i, g in enumerate(golds)],
            "base_fewshot": [r["completion"] if i % 2 == 0 else corr[i % (len(corr) - 1)][1](r["gold"]) for i, r in enumerate(test_rows)],
            "split_lora": [dict((c[0], c[1]) for c in corr)["wrong_year"](test_rows[0]["gold"])] + [r["completion"] for r in test_rows[1:]]}
    R["variants"] = {}
    for k, _ in VARIANTS:
        n_done = len(test_rows) - (3 if k == "base_fewshot" else 0)  # also exercise the deadline path (missing rows score as empty)
        R["variants"][k] = variant_record(k, test_rows, fake[k][:n_done], [len(x) for x in prompts[k]])
        R["variants"][k].update(mode="dry", seconds=0.0, ms_per_token_mean=None, gen_tokens_mean=None)
        log(k, brief(R["variants"][k]))
    need(R["variants"]["split_lora"]["exact_match_rate"] == 39 / 40, "fake Split-LoRA predictions: 39/40 EM (one wrong year)")
    need(R["variants"]["base_fewshot"]["truncated"] and R["variants"]["base_fewshot"]["n_generated"] == 37, "deadline path: missing rows count as wrong")
    need(R["variants"]["base_fewshot"]["prompt_tokens_median"] > R["variants"]["base_cold"]["prompt_tokens_median"], "few-shot prompt is longer than cold")
    R["reload_check"] = {"skipped": "dry run", "pass": None}
    R["status"] = "ok" if not fails else "FAIL " + "; ".join(fails)[:800]
    R["summary"] = make_summary(R)
    table = write_test_outputs(R, test_rows)
    save_results()
    # ---- read back what was written ----
    res = json.load(open(os.path.join(OUT, "results.json"), encoding="utf-8"))
    need(all(len(res["variants"][k]["predictions"]) == len(test_rows) for k, _ in VARIANTS), "results.json: 3 variants x all test predictions")
    preds = [json.loads(x) for x in open(os.path.join(OUT, "test_predictions.jsonl"), encoding="utf-8")]
    need(len(preds) == len(test_rows) and all(k in preds[0] for k, _ in VARIANTS), "test_predictions.jsonl: one line per test row with 3 variants")
    md = open(os.path.join(OUT, "gen_examples.md"), encoding="utf-8").read()
    need(md.count("**Gold**") == len(test_rows), "gen_examples.md: every test row")
    log("RESULTS TABLE (fake predictions)\n" + table)
    log("wrote", sorted(os.listdir(OUT)))
    if fails:
        R["status"] = "FAIL " + "; ".join(fails)[:800]
        R["summary"] = make_summary(R)
        save_results()
    print("FINAL_SUMMARY " + json.dumps(R["summary"], default=str), flush=True)
    log(f"dry run {'PASSED' if not fails else 'FAILED: ' + str(len(fails))} in {time.time() - T0:.1f}s")
    return 0 if not fails else 1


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
    if DRY and ROLE == "main":
        sys.exit(dry_main())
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
