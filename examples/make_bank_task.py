"""Argentine bank / credit-card statement line -> strict 9-field JSON task (demo-first-proof-design.md §2.4-2.11).

Synthetic, deterministic, stdlib only. Train/val use train merchants x train line formats; test uses ONLY
test merchants x ONLY test line formats (also in the 'Anterior:' line). `--check` asserts that.

    python examples/make_bank_task.py --out examples --check
    # -> examples/bank_task_{train,val,val_small,test}.jsonl, bank_task_fewshot_prefix.txt, bank_task_schema.json

Importable API (also embedded verbatim in spikes/split_lora_bank_task/kaggle/run.py, between the BEGIN/END
markers below; spikes/split_lora_bank_task/check_embed.py keeps both copies identical):
    make_dataset(split, n, seed) -> list[dict]     split in {"train", "val", "test"}
    check_schema(d) -> bool
    score(gens, golds, phenomena=None) -> dict      same keys as run.py score_generations + by_phenomenon
    FEWSHOT_PREFIX: str                            instruction + schema + 3 train examples (cuotas, devolucion, duplicado)
"""

import argparse
import json
import os
import statistics
import sys
import unicodedata
from pathlib import Path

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


# ============================== CLI (not embedded) ==============================
def _fold(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).upper()


def _token_counter():
    """(name, fn) using the Qwen tokenizer if it is already cached locally; never downloads."""
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415

        t = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B", local_files_only=True)
        return "Qwen/Qwen3.8-27B tokens", lambda s: len(t.encode(s, add_special_tokens=False))
    except Exception:
        return None, None


def _stats(xs):
    return f"mean {statistics.mean(xs):6.1f}  median {statistics.median(xs):6.1f}  max {max(xs):5d}"


def build_all(n_train, n_val, n_test, seed_train, seed_val, seed_test):
    tr = make_dataset("train", n_train, seed_train)
    va = make_dataset("val", n_val, seed_val)
    te = make_dataset("test", n_test, seed_test)
    return {"train": tr, "val": va, "val_small": va[:N_VAL_SMALL], "test": te}


def write_all(out, splits, prefix):
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, rows in splits.items():
        p = out / f"bank_task_{name}.jsonl"
        p.write_text(to_jsonl(rows), encoding="utf-8", newline="\n")
        paths[name] = p
    (out / "bank_task_fewshot_prefix.txt").write_text(prefix, encoding="utf-8", newline="\n")
    (out / "bank_task_schema.json").write_text(json.dumps(SCHEMA, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return paths


def run_check(out, splits, prefix, paths):
    fails = []

    def need(cond, msg):
        print(("  ok    " if cond else "  FAIL  ") + msg)
        if not cond:
            fails.append(msg)

    tr, va, vs, te = splits["train"], splits["val"], splits["val_small"], splits["test"]
    trva = tr + va
    print("\n== files ==")
    for name, p in paths.items():
        disk = p.read_text(encoding="utf-8")
        need(disk == to_jsonl(splits[name]), f"{p.name}: {len(splits[name])} rows, byte-identical to generator, sha256 {sha256_text(disk)}")
    print(f"  test prompts sha256 (run.py logs this): {prompts_sha256(te)}")

    print("\n== counts ==")
    for name, n in (("train", ARGS.n_train), ("val", ARGS.n_val), ("val_small", min(N_VAL_SMALL, ARGS.n_val)), ("test", ARGS.n_test)):
        need(len(splits[name]) == n, f"{name}: {len(splits[name])} rows (expected {n})")
    need(vs == va[: len(vs)], "val_small is the first rows of val")

    print("\n== schema / gold consistency ==")
    bad = []
    for name in ("train", "val", "test"):
        for i, r in enumerate(splits[name]):
            g = r["gold"]
            per = r["prompt"].split("\n")[0]
            ok = check_schema(g) and r["completion"] == " " + json.dumps(g, ensure_ascii=False) + "\n"
            ok = ok and list(r.keys()) == ["prompt", "completion", "gold", "merchant_id", "template_id", "phenomena", "split"]
            ok = ok and per == "Período: " + g["fecha"][:7] and r["prompt"].endswith("\nJSON:") and r["prompt"].count("\n") == 3
            ok = ok and ("moneda_extranjera" in g["flags"]) == (g["moneda"] == "USD")
            ok = ok and ("devolucion" not in g["flags"] or g["sentido"] == "ingreso")
            ok = ok and ("posible_duplicado" in g["flags"]) == ("duplicado" in r["phenomena"])
            ok = ok and ((g["cuota"] is not None) == ("cuotas" in r["phenomena"]))
            ok = ok and judge(r["completion"], g)["exact_match"]
            if not ok:
                bad.append(f"{name}[{i}]")
    need(not bad, f"every gold passes check_schema + consistency (bad: {bad[:5]})")

    print("\n== overlap / leakage ==")
    test_m = [m for m in MERCHANTS if m["pool"] == "test"]
    train_m = [m for m in MERCHANTS if m["pool"] == "train"]
    trva_text = [_fold(r["prompt"] + r["completion"]) for r in trva]
    hits = sorted({k for m in test_m for k in leak_keys(m) if any(_fold(k) in t for t in trva_text)})
    need(not hits, f"test merchant names/descriptors/brands in train+val prompts or completions (incl. 'Anterior:'): {len(hits)} {hits[:8]}")
    te_text = [_fold(r["prompt"]) for r in te]
    rhits = sorted({k for m in train_m for k in [m["brand"], *m["aliases"]] if any(_fold(k) in t for t in te_text)})
    need(not rhits, f"train merchant descriptors/brands in test prompts: {len(rhits)} {rhits[:8]}")
    need(not ({r["merchant_id"] for r in te} & {r["merchant_id"] for r in trva}), "no test merchant_id in train/val")
    need(not ({r["template_id"] for r in te} & {r["template_id"] for r in trva}), "no test template_id in train/val")
    need(all(r["template_id"].startswith("te") for r in te) and all(r["template_id"].startswith("tr") for r in trva), "template pools match splits")
    sets = {"train": [r["prompt"] for r in tr], "val": [r["prompt"] for r in va], "test": [r["prompt"] for r in te]}
    for a in sets:
        need(len(set(sets[a])) == len(sets[a]), f"no duplicate prompts inside {a}")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        need(not (set(sets[a]) & set(sets[b])), f"no duplicate prompts {a} x {b}")
    fx = fewshot_examples(tr)
    need(all(x in tr for x in fx), "few-shot examples come from train")
    need(not [k for m in test_m for k in leak_keys(m) if _fold(k) in _fold(prefix)], "few-shot prefix has no test merchant")
    need(prefix == FEWSHOT_PREFIX or (ARGS.n_train, ARGS.seed_train) != (SIZES["train"], SEEDS["train"]), "FEWSHOT_PREFIX constant == written prefix")
    need(all({m["rubro"] for m in train_m} >= {m["rubro"]} for m in test_m), "every test rubro has >= 1 train merchant")
    print(f"  train/val: {len({r['merchant_id'] for r in trva})} merchants, {len({r['template_id'] for r in trva})} templates | "
          f"test: {len({r['merchant_id'] for r in te})} merchants, {len({r['template_id'] for r in te})} templates")

    print("\n== rubro counts ==")
    print(f"  {'rubro':16s}" + "".join(f"{s:>8s}" for s in ("train", "val", "test")))
    for rb in RUBROS:
        print(f"  {rb:16s}" + "".join(f"{sum(r['gold']['rubro'] == rb for r in splits[s]):8d}" for s in ("train", "val", "test")))

    print("\n== phenomenon counts (fraction) ==")
    print(f"  {'phenomenon':18s}" + "".join(f"{s:>14s}" for s in ("train", "val", "test")))
    for ph in PHENOMENA:
        c = {s: sum(ph in r["phenomena"] for r in splits[s]) for s in ("train", "val", "test")}
        print(f"  {ph:18s}" + "".join(f"{c[s]:6d} ({c[s] / len(splits[s]):.2f})" for s in ("train", "val", "test")))
        if len(tr) % 20 == 0 and len(te) % 20 == 0:
            need(abs(c["train"] / len(tr) - c["test"] / len(te)) < 0.051, f"{ph}: train vs test proportion within 5 points")
    print("  test templates: " + ", ".join(f"{t}={sum(r['template_id'] == t for r in te)}" for t in sorted({r['template_id'] for r in te})))
    print("  train templates: " + ", ".join(f"{t}={sum(r['template_id'] == t for r in tr)}" for t in sorted({r['template_id'] for r in tr})))

    print("\n== lengths ==")
    unit, cnt = _token_counter()
    if cnt is None:
        unit, cnt = "chars", len
        print("  (Qwen tokenizer not cached locally: reporting chars and words; ~3.0 chars/token is a rough guide)")
    for name in ("train", "test"):
        rows = splits[name]
        print(f"  {name:5s} prompt {unit}: {_stats([cnt(r['prompt']) for r in rows])} | target: {_stats([cnt(r['completion']) for r in rows])} | "
              f"prompt+target: {_stats([cnt(r['prompt'] + r['completion']) for r in rows])}")
        if unit == "chars":
            print(f"  {name:5s} prompt words: {_stats([len(r['prompt'].split()) for r in rows])} | target words: {_stats([len(r['completion'].split()) for r in rows])}")
    print(f"  few-shot prefix: {cnt(prefix)} {unit}" + ("" if unit != "chars" else f", {len(prefix.split())} words"))

    print("\n== 2 sample test rows ==")
    for r in te[:2]:
        print(f"--- {r['template_id']} / {r['merchant_id']} / {r['phenomena']}\n{r['prompt']}{r['completion']}", end="")
    print()
    if fails:
        print(f"CHECK FAILED: {len(fails)} problem(s)")
        for f in fails:
            print("  - " + f)
    else:
        print("CHECK PASSED")
    return not fails


def main(argv=None):
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--n-train", type=int, default=SIZES["train"])
    ap.add_argument("--n-val", type=int, default=SIZES["val"])
    ap.add_argument("--n-test", type=int, default=SIZES["test"])
    ap.add_argument("--seed-train", type=int, default=SEEDS["train"])
    ap.add_argument("--seed-val", type=int, default=SEEDS["val"])
    ap.add_argument("--seed-test", type=int, default=SEEDS["test"])
    ap.add_argument("--check", action="store_true", help="run the leakage/schema asserts and print the report; exit 1 on failure")
    ARGS = ap.parse_args(argv)
    splits = build_all(ARGS.n_train, ARGS.n_val, ARGS.n_test, ARGS.seed_train, ARGS.seed_val, ARGS.seed_test)
    prefix = fewshot_prefix(splits["train"])
    paths = write_all(Path(ARGS.out), splits, prefix)
    print(f"wrote {', '.join(f'{k}={len(v)}' for k, v in splits.items())} + bank_task_fewshot_prefix.txt + bank_task_schema.json -> {ARGS.out}")
    if ARGS.check:
        return 0 if run_check(Path(ARGS.out), splits, prefix, paths) else 1
    return 0


ARGS = None

if __name__ == "__main__":
    sys.exit(main())
