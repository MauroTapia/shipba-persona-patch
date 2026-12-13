# Split-LoRA · ShipBA

Un LoRA entrenado entre varias máquinas que **cada una tiene solo un tramo de capas** del modelo. Por el cable viaja la activación `H_K` hacia adelante y `dL/dH_K` hacia atrás. Cada máquina tiene su LoRA y su AdamW; nadie manda pesos.

El claim es de capacidad, no de velocidad: un modelo que no entra en una Mac de 16 GB ni en una T4 entra partido en dos o tres. Diseño y memoria: [`docs/rfc-03-split-layer-lora-sharding.md`](docs/rfc-03-split-layer-lora-sharding.md). Términos ([LoRA](brain/04-conceptos/glosario.md), etc.): glosario.

Este repo es también el second brain del proyecto (ver [Second brain](#second-brain) al final y `AGENTS.md`).

## Arquitectura

```
 Stage 0 · Mac de Smoke (MLX)        Stage 1 · Mac de Mauro (MLX)         Stage 2 · Kaggle T4x2 (PyTorch, NF4)
 embed + capas 0..20 + LoRA          capas 21..41 + LoRA                  capas 42..63 + norm + lm_head + LoRA
 datos, tokenizer, schedule de lr    relay del medio                       loss
        │                                   │                                     │
        │ POST /step  H_21 (fp16), labels   │ POST /step  H_42 (fp16), labels     │
        ├──────────── LAN (.local) ────────►├──────── cloudflared tunnel ────────►│ forward + loss + backward
        │                                   │                                     │
        │◄──────── dL/dH_21 (fp32), loss ───┤◄──────── dL/dH_42 (fp32), loss ─────┤
   mx.vjp(g_21) → grads LoRA 0..20     mx.vjp(g_42) → grads LoRA 21..41       autograd → grads LoRA 42..63
   AdamW si meta.step                  + g_21 para Stage 0; AdamW si step     AdamW si meta.step
```

- **Protocolo SBC1:** `b"SBC1"` + largo + header JSON + bytes crudos. Sin pickle. Byte a byte igual al del spike y al de los kernels de Kaggle (`split_lora/protocol.py`; hay test).
- **Transporte:** HTTP con `Authorization: Bearer <token>` (401 si no coincide), keep-alive, reintentos con `req_id` (un reintento devuelve la respuesta cacheada, nunca aplica dos veces el paso).
- **Guardas de la cadena:** cada request lleva `at_layer` y un fingerprint del modelo; si las `--layers` no encajan o el modelo es otro, el stage responde 409 con el motivo.
- **Grad accumulation:** `meta.step` marca el último micro-batch; `loss_scale = 1/grad_accum`. Stage 0 manda el `lr` del paso a toda la cadena.
- **fp16 en la T4:** loss scaling estático dentro del stage; por el cable el gradiente va siempre desescalado en fp32. Un micro-paso no finito salta el `step` en **todos** los stages.
- **MLX:** `mx.vjp` con el cotangente recibido y `mx.checkpoint` por capa (solo quedan vivas las entradas de cada capa). Todas las operaciones MLX corren en un único thread (los streams de MLX son por thread).

## Estado: qué está probado y qué no

| Qué | Estado |
| --- | --- |
| Cadena de **3 nodos** (Mac → Mac → Kaggle) | **Probada en CPU con modelo toy y con un Qwen3.5 chiquito aleatorio; todavía no corrida en vivo en hardware.** |
| 2 nodos Mac M5 (MLX) ↔ Kaggle T4x2, Qwen3.8-27B, 20 pasos | Corrido en vivo (scripts del spike, no este paquete). Números abajo. |
| 2 procesos en Kaggle T4x2, Qwen3.8-27B, 64 capas, corte K=32, tarea held-out | Corrido en vivo (spike `split_lora_qwen27b_gen`). Números abajo. |
| Este paquete en CUDA + bitsandbytes NF4 | **Sin correr.** El camino (`HFTorchSegment`) se probó en CPU fp32; el cargado NF4 + `device_map` sale del kernel que sí corrió. |
| Este paquete con `mlx-community/Qwen3.8-27B-4bit` real | **Sin correr.** Probado con una conversión 4-bit de `mlx_lm` de un Qwen3.5 chiquito (mismo código de arquitectura). |
| `ayni fetch --dry-run` contra Hugging Face real | Corrido (solo headers). Ver números. |
| Resource pull (`agent` + `plan` + `pull` + Gadget) | **Probado en CPU con toy** (3 nodos, HTTP real). Sin correr con el 27B ni en una Mac real. |

## Ayni en cuatro comandos

La herramienta se llama **ayni** (el comando `split-lora` sigue funcionando como alias). `ayni --help` muestra esta misma guía.

```bash
ayni setup                 # una vez por máquina: guarda el token y te da el comando para las otras
ayni share                 # dar memoria: queda esperando pedidos, se aceptan con la tecla a (Enter no acepta)
ayni nodes                 # pedir: ver el grupo; cada máquina con `ayni share` aparece sola (o nombrarlas: ayni nodes <máquina>)
ayni run 4b                # entrenar Qwen3.5-4B entre todas las máquinas del pool (toy · 2b · 4b · 27b)
```

`ayni run` completa solo el pool guardado, la memoria de esta máquina, los datos de ejemplo y el corte de capas (reusa un tramo ya bajado si entra). Con un modelo real entrena la **tarea bancaria** (`examples/bank_task_*.jsonl`: una línea de resumen de tarjeta o cuenta argentina → JSON estricto de 9 campos; el test usa comercios y formatos que no están en el entrenamiento) y responde un caso del test antes y después de entrenar, al lado de la respuesta esperada. `--task json` usa la tarea anterior; `--show 0` saltea los ejemplos. `ayni run` a secas corre el modelo de juguete en segundos. El control fino sigue en `ayni pull`, `ayni plan`, etc.

## Probalo en 10 minutos (jueces)

Hacen falta **dos Macs con Apple Silicon** con internet (misma red o no). Una **presta memoria** (la llamamos *Mac que presta*) y la otra **pide y entrena** (*Mac que coordina*). En el venue: la de Mauro presta, la de Smoke coordina.

**1 · En las dos Macs: instalar** (unos 2 minutos)

```bash
brew install uv
uv tool install --python 3.12 "split-lora[mlx] @ git+https://github.com/MauroTapia/shipba-persona-patch@main"
ayni --help        # si no lo encuentra: uv tool update-shell y abrir una terminal nueva
```

**2 · Compartir el token** (una sola vez)

```bash
# Mac que coordina: genera el token e imprime el comando para la otra
ayni setup
# Mac que presta: pegar el comando que imprimió la otra
ayni setup --token <TOKEN>
```

El token es la llave del grupo: quien lo tiene puede pedirles memoria a estas máquinas. Pásenlo por un canal privado.

**3 · Mac que presta: ofrecer memoria**

```bash
caffeinate -dims ~/.local/bin/ayni share
```

Aparece un panel con `◌ libre · esperando pedidos`, y la Mac **se anuncia sola en el grupo** ("Anunciada en el registro del grupo"): nadie tiene que copiar direcciones. Si las dos Macs están en redes distintas, o en un Wi-Fi que no deja que los equipos se vean (común en eventos), usar `ayni share --tunnel` (necesita `brew install cloudflared`): se anuncia con una dirección pública. Arriba a la derecha, en la barra de menú, aparece el ícono `SL ◌`. `caffeinate` evita que la Mac se duerma. Si macOS pregunta si Python puede aceptar conexiones entrantes: **Permitir**.

**4 · Mac que coordina: ver el grupo**

```bash
ayni nodes
```

La Mac que presta aparece sola, con estado `idle` y la memoria que ofrece. Si figura como *anunciada, pero no responde desde acá*, están en redes que no se ven: en la Mac que presta, cortar `share` y volver a levantarlo con `--tunnel`. También se puede nombrar una máquina a mano: `ayni nodes <nombre>.local`.

**5 · Mac que coordina: entrenar (prueba de segundos)**

```bash
ayni run
```

En la Mac que presta, el panel muestra **`⚠ <quien> te pide N GiB`** y el ícono pasa a `SL ⚠ NG` (también llega una notificación). Apretar **`a`** para aceptar (`+`/`-` cambian cuántos GiB se dan, `n` rechaza). También se puede aceptar desde el ícono de la barra. Enter no acepta nunca.

Lo que se ve:

- **Mac que coordina:** el corte de capas (qué capas va a correr cada máquina) y una tabla con la loss y el tiempo de cada paso.
- **Mac que presta:** `● prestando N GiB a <quien>`, con el modelo, sus capas y los pasos que sirve (ícono `SL ● NG`). Al terminar, la memoria vuelve sola y el panel vuelve a `◌ libre`.

`ayni run` usa un modelo de juguete: no baja nada y muestra la mecánica completa (activaciones de ida, gradientes de vuelta, cada máquina con su LoRA).

**6 · Con un modelo real** (opcional; baja varios GB, cada máquina solo su tramo)

```bash
# Mac que coordina, desde una copia del repo (trae los datos de ejemplo en examples/)
git clone https://github.com/MauroTapia/shipba-persona-patch && cd shipba-persona-patch
ayni run 4b          # Qwen3.5-4B partido entre las dos Macs; también: 2b, 27b
```

Fuera del repo: `ayni run 4b --data tus_datos.jsonl` (una línea por ejemplo: `{"prompt": "...", "completion": "..."}`).

**Si algo falla**

| Qué pasa | Qué hacer |
| --- | --- |
| `ayni nodes` no muestra la otra Mac | Las dos tienen que tener el mismo token (`ayni setup --token`) y la otra tiene que estar con `ayni share` abierto. Si sale *anunciada, pero no responde desde acá*: `ayni share --tunnel` en la que presta. |
| `401` / `unauthorized` | Tokens distintos: repetir `ayni setup --token <TOKEN>` en la Mac que presta y volver a levantar `ayni share`. |
| `busy` | La Mac que presta tiene un préstamo anterior: `r` en su panel (devolver la memoria), o esperar 10 minutos. |
| No hay ningún pedido en el panel | Revisar que diga `libre` y que `ayni nodes` de la Mac que coordina la liste. Firewall de macOS: permitir conexiones entrantes a Python. |
| `Registro del grupo no disponible` | Todo sigue andando nombrando máquinas a mano: `ayni nodes <nombre>.local` (o la URL del túnel). |
| Una sola Mac | `ayni rehearse` corre toda la cadena en una máquina (instalar con `split-lora[mlx,dev]`). |

### El grupo y el registro

`ayni share` publica cada 30 s una ficha de la máquina (nombre, direcciones, memoria que ofrece, estado) en el registro del grupo, una función de la web en Vercel con una tabla en Neon (`web/api/pool.js`). El grupo es la clave de `ayni setup`: al registro solo llegan dos hashes de ella, uno para leer y otro para escribir. Cada dirección publicada sigue pidiendo la clave para todo. La ficha se borra al cerrar `share` y vence sola a los 90 s. `ayni nodes`, `ayni run` y `ayni pull` suman esas máquinas a las que se nombran a mano. `share --no-registry` no se anuncia; `AYNI_REGISTRY=off` apaga el registro; si el registro no responde, todo sigue funcionando con direcciones a mano. Diseño, y la sección pública que viene después: [ADR-006](brain/02-producto/decisiones/ADR-006-registro-de-nodos-privado-y-publico.md).

## Instalar

```bash
# Mac (Apple Silicon). El Python de macOS es 3.9 y el paquete pide >= 3.10: usar uv, que trae su propio Python
brew install uv
uv tool install --python 3.12 "split-lora[mlx] @ git+https://github.com/MauroTapia/shipba-persona-patch@main"
uv tool update-shell       # si `split-lora` no aparece en una terminal nueva
# actualizar a lo último de main (reinstala siempre; `uv tool upgrade` puede decir "Nothing to upgrade" y quedarse en el commit viejo):
uv tool install --force --reinstall --python 3.12 "split-lora[mlx] @ git+https://github.com/MauroTapia/shipba-persona-patch@main"
ayni nodes --help    # si este comando existe, quedó la versión nueva
# Linux / Kaggle con GPU
pip install "split-lora[cuda] @ git+https://github.com/MauroTapia/shipba-persona-patch@main"
# desarrollo (CPU)
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e ".[dev]" && pip install "mlx[cpu]" mlx-lm
ayni doctor          # mlx / torch / cuda / cloudflared, y ping a --next-url
```

Instala desde `main`. Después de actualizar, cortar y volver a levantar `ayni share`: un proceso que ya corre sigue con el código viejo. `ayni rehearse` simula el stage de GPU con PyTorch: para usarlo en una Mac, instalar con `split-lora[mlx,dev]`. `caffeinate` no busca en el PATH: usar `caffeinate -dims ~/.local/bin/ayni share` (o `caffeinate -dims &` aparte). Para el túnel: `brew install cloudflared` (Mac) o el binario de GitHub en Linux (el launcher de Kaggle lo baja solo).

## CLI

| Comando | Qué hace |
| --- | --- |
| `ayni serve --stage N --layers A:B --token T [--next-url URL] [--tunnel] [--model DIR_O_REPO \| --toy] [--backend mlx\|torch] [--last] [--port 8788] [--wire fp16]` | Stage ≥ 1. Con `--next-url` es relay del medio; sin él es el último (loss + backward). `--tunnel` abre un quick tunnel de cloudflared e imprime la URL. |
| `ayni train --stage 0 --layers 0:K --next-url URL --token T --data train.jsonl [--eval-data held.jsonl] [--steps] [--grad-accum] [--lr] [--schedule cosine --warmup 3] [--save-adapters DIR]` | Stage 0: datos, embedding, capas `0:K`, maneja la cadena. Al final cada stage guarda su tramo en su propia máquina. |
| `ayni fetch --repo R --layers A:B [--out DIR] [--dry-run]` | Baja con HTTP Range **solo** los tensores del tramo (+ embed si `A=0`, + norm/lm_head si `B` es la última). `HF_TOKEN` si el repo es gated. |
| `ayni generate --layers 0:K --next-url URL --token T --prompt "..." [--load-adapters DIR] [--no-cache]` | Greedy partido en la cadena, con KV cache por stage (`--no-cache` recalcula todo; mismo resultado, más lento). |
| `ayni doctor [--next-url URL --token T]` | Backends disponibles y `/health` de toda la cadena hacia adelante. |
| `ayni setup [--token T] [--name N] [--mem 8]` | Una vez por máquina: guarda el token compartido (y el nombre) en `~/.config/split-lora/config.json`, fuera del repo. La primera máquina lo genera; las demás corren `setup --token <ese>`. Después ningún comando necesita `--token`. |
| `ayni nodes [máquina …] [--watch 2]` | Todos los nodos del pool: quién está conectado, qué ofrece, para quién trabaja y el ping. Las máquinas que le pasás quedan guardadas en orden de cadena, y `pull` sin máquinas les pide a esas. |
| `ayni share [--mem 8] [--model-cache DIR] [--auto-approve] [--tunnel]` | **Dar:** queda esperando pedidos y pregunta en la misma terminal En la terminal muestra un panel en vivo (estado, memoria donada, tramo, pasos): sin pedido, `+`/`-` cambian cuánto ofrecés; con un pedido, `+`/`-` cambian cuánto le das, `a` acepta y `n` rechaza; `r` revoca, `q` sale; Enter no hace nada. El panel muestra la última tecla recibida. Para fijar la oferta al arrancar: `share --mem 12` (o `setup --mem 12`, que queda guardado). En Mac suma un ícono en la barra de menú (`SL ◌` / `SL ⚠ 8G` / `SL ● 8G`) desde el que también se acepta, rechaza o revoca, y una notificación cuando llega un pedido. `--popup` agrega un diálogo nativo; `--no-tui`, `--no-menubar` los apagan. Es `agent` con defaults; el Gadget sigue disponible para revocar. |
| `ayni pull mauro-mac.local https://x.trycloudflare.com [--toy \| --train-data F] [--prompt "..."]` | **Pedir:** las máquinas van en orden de cadena, como argumentos. Avisa a quién le falta aceptar. |
| `ayni agent --name N --max-mem 8 --backend mlx\|cuda [--auto-approve] [--model-cache DIR] [--open-gadget] [--tunnel]` | Peer en standby que dona memoria. Gadget en `http://127.0.0.1:PORT/ui`. Al aceptar un pedido monta el tramo asignado en el mismo puerto. |
| `ayni plan --model qwen3.8-27b --nodes "smoke:8G:mlx,mauro:8G:mlx,kaggle:24G:cuda" [--peers URLs --my-mem 8] [--cuts 21,42] [--json]` | Auto-slicer por memoria: capas por nodo, descarga y pico estimados. Sale con código 1 si no entra (dice qué nodo y cuántos GiB faltan). |
| `ayni pull --peers URL1,URL2 --my-mem 8 [--toy \| --model M --train-data F] [--prompt "..."] [--keep-leases]` | Coordinador: pide memoria, espera el OK en cada Gadget, re-planifica con lo concedido, monta la cadena, entrena y genera en el mismo corte. Al terminar (o con Ctrl-C) libera los tramos; `--keep-leases` los deja montados hasta el `--lease-ttl` de cada peer. |
| `ayni runbook [--flow manual\|pull] [--preset qwen27b-3node\|qwen27b-2node\|toy-3node\|toy-2node] [--relay-host H] [--gpu-url URL] [--cut ...] [--names ...]` | Imprime el comando de cada máquina, en el orden en que tienen que arrancar: `manual` = `serve`/`train` con capas fijas, `pull` = agents + coordinador. Valida que el corte encadene. |
| `ayni status [--next-url URL] [--watch 2]` | Tabla de la cadena: máquina, backend, capas, pasos aplicados, salteados, memoria. `--watch` para la pantalla de costado. |
| `ayni rehearse [--steps 30]` | La cadena de 3 stages entera en esta máquina con el modelo toy (último en torch, medio en MLX). Ensayo y fallback offline. |

Para la demo: `--name` en `serve`/`train`/`agent` pone la etiqueta de cada máquina en todas las salidas; `--log pretty` (default en una terminal) muestra una línea por paso con el cómputo de cada máquina y la red por separado, y `--log json` (default en pipes) deja la salida de siempre. `train --demo-eval 1` (o `--demo-prompt "..."`) genera antes y después de entrenar por la cadena; Ctrl-C una vez termina el paso en curso en todos los stages y después evalúa y guarda. `SPLIT_LORA_NEXT_URL` evita repetir `--next-url`. Guion: [`docs/quickstart-3node-venue.md`](docs/quickstart-3node-venue.md#demo-en-vivo).

`--model` acepta un directorio (salida de `fetch`) o un repo de HF (lo baja solo, solo el tramo, a `~/.cache/split-lora`). Datos: JSONL con `{"prompt","completion"}` (loss solo en la completion) o `{"text"}`. La tarea de la corrida de generalización está en `examples/json_task_{train,heldout}.jsonl` (`python examples/make_json_task.py` la regenera).

Adapters: cada stage escribe `stageN_lora.safetensors` + `stageN_manifest.json` (stage, capas, rank, alpha, modelo, fingerprint, sha256). Al recargar se valida todo; si no encaja, error claro.

## Resource pull + Gadget (30 s demo)

Nadie escribe `--layers`. Cada peer deja corriendo un **agent** en standby (sin modelo cargado). El coordinador (Stage 0) hace un **pedido de memoria**; en cada Mac aparece el **Gadget** (`http://127.0.0.1:8788/ui`): quién pide, para qué modelo, cuánta memoria, un slider para donar menos, **Aceptar / Rechazar** y después **Soltar memoria (Revocar)**. Con la memoria concedida, el planner corta el modelo, cada peer baja **solo su tramo**, se entrena y se genera **en el mismo corte**. Por qué y roadmap: [`docs/mentor-feedback-mati.md`](docs/mentor-feedback-mati.md).

Mismo token en todas las máquinas: `export SPLIT_LORA_TOKEN=<TOKEN>`.

Qué acceso das al prestar, qué no y qué riesgos quedan: [`docs/seguridad-prestar-computo.md`](docs/seguridad-prestar-computo.md).

**Toy primero (segundos, no baja nada):**
```bash
# Mac de Mauro (peer): agent + Gadget
ayni agent --name mauro-mac --port 8788 --max-mem 8 --backend mlx --open-gadget

# Mac de Smoke (coordinador, Stage 0)
ayni plan --toy --nodes "smoke:8G:mlx,mauro:8G:mlx"
ayni pull --peers http://mauro-mac.local:8788 --my-mem 8 --my-name smoke --toy --steps 10 --prompt hola --release-after
#   -> en el Gadget de Mauro: INCOMING PULL REQUEST · mover el slider · Aceptar
```

**Qwen3.8-27B en dos Macs de 16 GB** (planner: 0:33 | 33:64, pico estimado ~9.5 GiB por Mac):
```bash
# Mauro (reusa slices de ~/models si coinciden las capas; si no, baja solo su tramo)
sudo sysctl iogpu.wired_limit_mb=12288      # techo de Metal en 16 GB
ayni agent --name mauro-mac --max-mem 11 --backend mlx --model-cache ~/models --open-gadget

# Smoke
ayni plan --model qwen3.8-27b --nodes "smoke:11G:mlx,mauro:11G:mlx"
ayni pull --peers http://mauro-mac.local:8788 --my-mem 11 --my-name smoke --model qwen3.8-27b --wire fp16 \
  --train-data examples/json_task_train.jsonl --eval-data examples/json_task_heldout.jsonl \
  --steps 20 --grad-accum 4 --lr 2e-4 --schedule cosine --warmup 3 --save-adapters ~/adapters \
  --prompt $'Hoy es 2026-12-13 (domingo).\nMensaje: recordame pagarle a Juli $12.000 el viernes a las 18\nJSON:' --max-new-tokens 64
```

Tercer nodo en Kaggle: `python serve_last_stage.py --agent` (agent con auto-approve + túnel; imprime la URL) y se agrega al final de `--peers`. Para reusar tramos ya bajados: `--cuts 21,42`.

> Estado: el flujo agent → pull → train → generate está **probado en CPU con el toy** (`tests/test_planner_and_agent.py`, HTTP real). **El 27B con este flujo todavía no corrió en hardware**; el Gadget no se probó todavía en Safari en una Mac real.

## 5-Minute Venue Quickstart

Corte para Qwen3.8-27B (64 capas): **0:21 | 21:42 | 42:64**. Detalle y troubleshooting: [`docs/quickstart-3node-venue.md`](docs/quickstart-3node-venue.md).

**0 · Token (una vez, se comparte por chat privado):**
```bash
python -c "import secrets;print(secrets.token_urlsafe(16))"
```

**1 · Kaggle (GPU T4 x2, Internet ON), primero.** En una celda:
```bash
!wget -q https://raw.githubusercontent.com/MauroTapia/shipba-persona-patch/main/kaggle/serve_last_stage.py
!SPLIT_LORA_TOKEN=<TOKEN> python serve_last_stage.py --stage 2 --layers 42:64
# imprime:  Stage 2 public URL:  https://<algo>.trycloudflare.com
```

**2 · Mac de Mauro (Stage 1, relay):**
```bash
export SPLIT_LORA_TOKEN=<TOKEN>
ayni fetch --repo mlx-community/Qwen3.8-27B-4bit --layers 21:42 --out ~/models/q38-21-42
ayni serve --stage 1 --layers 21:42 --model ~/models/q38-21-42 --backend mlx \
  --next-url https://<kaggle>.trycloudflare.com --port 8788 --wire fp16
```

**3 · Mac de Smoke (Stage 0, entrena):**
```bash
export SPLIT_LORA_TOKEN=<TOKEN>
ayni fetch --repo mlx-community/Qwen3.8-27B-4bit --layers 0:21 --out ~/models/q38-0-21
ayni doctor --next-url http://<mauro>.local:8788
ayni train --stage 0 --layers 0:21 --model ~/models/q38-0-21 --backend mlx \
  --next-url http://<mauro>.local:8788 --wire fp16 \
  --data examples/json_task_train.jsonl --eval-data examples/json_task_heldout.jsonl \
  --steps 20 --grad-accum 4 --lr 2e-4 --schedule cosine --warmup 3 --save-adapters ~/adapters
```

**Fallback 2 nodos** (Mac → Kaggle): Kaggle `python serve_last_stage.py --stage 1 --layers 32:64`; Mac `ayni train --layers 0:32 --model <fetch 0:32> --next-url https://<kaggle>.trycloudflare.com ...`.

## Números medidos

Todo sale de archivos del repo o de los tests de esta rama. Nada estimado.

**Tests de este paquete** (Linux CPU, torch 2.15.0+cpu, mlx 0.32.5 CPU, mlx-lm 0.32.2, transformers 5.27.1; `tests/results/test_metrics.json`, resumen en `tests/results/pytest_summary.txt`):

| Prueba (HTTP real en 127.0.0.1, contra el modelo sin partir) | Máx. \|diff\| de grad LoRA |
| --- | --- |
| Toy, 3 stages torch, fp32 (84 tensores LoRA) | **0.0** (loss también 0.0) |
| Toy, 2 stages torch, fp32 | 0.0 |
| Toy, 3 stages, grad accum (3 micro-batches + paso) | 0.0 en grads y pesos |
| Toy, 3 stages, 6 pasos AdamW con lr variable | 0.0 en loss y pesos |
| Toy, 3 stages, cable fp16 | 5.05e-5 (2.3e-4 relativo al grad máximo) |
| Toy, torch → **MLX (relay del medio)** → torch | 7.08e-8 |
| Toy, MLX → MLX → torch / MLX × 3 | 1.64e-7 / 1.45e-7 |
| Qwen3.5 chiquito aleatorio (híbrido lineal/full attention), 0:3 \| 3:5 \| 5:8: torch × 3 / MLX → MLX → torch | 0.0 / 4.47e-8; generación greedy idéntica |
| El mismo, convertido a 4-bit con `mlx_lm`, slices bajados con `fetch`, MLX × 3 | 0.0; generación idéntica |
| Segment de 8 capas vs `Qwen3_5ForCausalLM` de transformers (LoRA en cero) | loss idéntica (diff 0.0) |

Además: guardar/recargar adapters da loss idéntica (diff 0.0) y misma generación; token incorrecto → 401; capas que no encajan → 409; `generate` partido (con y sin KV cache) = `generate` sin partir.

**`ayni fetch --dry-run` contra Hugging Face** (13/12/2026, solo headers; `tests/results/fetch_dryrun_qwen38_27b.json`):

| Repo | Capas | Tensores | GB a bajar | GB del checkpoint |
| --- | --- | --- | --- | --- |
| `mlx-community/Qwen3.8-27B-4bit` | 0:21 | 608 | 5.213 | 16.054 |
| `mlx-community/Qwen3.8-27B-4bit` | 21:42 | 605 | 4.498 | 16.054 |
| `mlx-community/Qwen3.8-27B-4bit` | 0:32 | 923 | 7.566 | 16.054 |
| `Qwen/Qwen3.8-27B` (bf16) | 42:64 | 292 | 19.275 | 55.563 |
| `Qwen/Qwen3.8-27B` (bf16) | 32:64 | 426 | 26.896 | 55.563 |

La fila 0:32 coincide con lo que bajó la Mac en la corrida en vivo: 7.57 GB, 923 tensores.

**Corrida en vivo, 2 nodos: MacBook Air M5 16 GB (MLX, 4-bit) ↔ Kaggle T4x2 (NF4), Qwen3.8-27B, K=32** (`spikes/option-c-split-lora/results/qwen27b_e2e_summary.md`):

- 20 pasos, B=1, T=128, texto real. Loss media en las mismas 8 ventanas: 0.812 (pasada 1) → 0.603 (pasada 2), −26%. Held-out 1.371 → 1.503: **sin mejora en held-out** (20 pasos sobre 8 ventanas sobreajusta). Muestra que el split entrena punta a punta, no que generalice.
- Grads de Stage 0 finitos 20/20; Stage 1 aplicó 19/20 pasos (el guard de overflow fp16 saltó uno).
- Cable por paso: 1.31 MB de subida (`H_32` fp16) + 2.62 MB de bajada (`dL/dH_32` fp32). Round trip de red mediano 1.91 s.
- Paso mediano punta a punta 62.8 s, dominado por la Mac con presión de memoria; Stage 1 + red ≈ 3.2 s. Stage 1: 1,310 ms por paso.
- Pico de memoria: Mac 9.10 GiB unificada (con `mx.checkpoint`); T4s 6.26 / 7.44 GiB.
- La Mac bajó 7.57 GB (923 tensores) con HTTP Range en vez de los 16.05 GB del checkpoint.

**Corrida de generalización, 2 procesos en Kaggle T4x2, Qwen3.8-27B, 64 capas, K=32** (`spikes/split_lora_qwen27b_gen/results/results.json`). Tarea: mensaje en castellano → JSON fijo; 80 ejemplos de train (29 templates), 20 held-out de 10 templates **distintos**. NF4, LoRA r=16, 2 épocas, 39/40 pasos aplicados.

| Métrica (held-out, n=20) | Antes | Después |
| --- | --- | --- |
| Loss held-out (media por token) | 0.9350 | 0.004017 |
| Exact match (6 campos) | 0% | 90% (18/20) |
| JSON válido | 85% | 100% |
| Schema exacto | 0% | 100% |

- Save/reload de los dos adapters: diferencia relativa de loss 0.0, generaciones idénticas.
- Pico de VRAM: 6.394 GiB (Stage 0, GPU 0) y 8.766 GiB (Stage 1, GPU 1). Micro-paso mediano 2,677 ms.

## Tests

```bash
pytest -q          # CPU; los tests de MLX corren si está mlx (Linux: pip install "mlx[cpu]" mlx-lm)
```

## Layout

| Ruta | Qué hay |
| --- | --- |
| `split_lora/` | El paquete: `protocol.py` (SBC1), `transport.py` (HTTP + auth + reintentos), `node.py` (relay/último stage y driver del Stage 0), `stages/` (torch: toy y HF/NF4; mlx: toy y `mlx_lm`), `fetch.py`, `adapters.py`, `tunnel.py`, `data.py`, `cli.py`; resource pull: `planner.py` (auto-slicer), `agent.py` + `gadget_ui.py` (peer + Gadget), `pull.py` (coordinador), `runner.py` (loops de Stage 0), `ui.py` (salida con `rich`) |
| `kaggle/serve_last_stage.py` | Launcher del último stage para un notebook de Kaggle |
| `tests/` | Suite de pytest; `tests/results/` tiene las métricas medidas |
| `examples/` | Datos JSONL de la tarea de generalización |
| `spikes/option-c-split-lora/`, `spikes/split_lora_qwen27b_gen/` | Los spikes originales y sus resultados (sin tocar) |
| `docs/` | RFCs, pitch y el quickstart del venue |

## Second brain

Hackatón **ShipBA** (domingo 13/12/2026, Buenos Aires). Reglas: inbox primero (`brain/00-inbox/`), una decisión = un ADR (`brain/02-producto/decisiones/`), bitácora diaria (`brain/08-bitacora/`), links en vez de copias (`brain/04-conceptos/glosario.md`). Para agentes de IA: `AGENTS.md`.

| Carpeta | Qué hay |
| --- | --- |
| `brain/01-proyecto/` | Visión, RFC, roadmap y riesgos |
| `brain/02-producto/` | Brainstorm de productos y ADRs |
| `brain/03-investigacion/` | Papers y resultados |
| `brain/04-conceptos/` | Glosario |
| `brain/05-infra/` · `06-pitch/` · `07-diseno/` · `08-bitacora/` | Infra, pitch, diseño, bitácora |
| `docs/` | RFC-01 (Option A), RFC-02 (Option B), RFC-03 (Option C, este split) |

Equipo: **Mauro Tapia** (infraestructura, evaluaciones, CLI, web y demo) y **Christian Rojas** (núcleo de ML y experimentos).
