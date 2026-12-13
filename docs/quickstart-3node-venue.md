# Quickstart · Split-LoRA en 3 nodos en el venue

Cadena: **Stage 0 = Mac de Smoke (MLX)** → **Stage 1 = Mac de Mauro (MLX)** → **Stage 2 = Kaggle T4x2 (CUDA, PyTorch)**. Fallback: Mac → Kaggle.

> Estado honesto: la cadena de 3 nodos está **probada en CPU** (toy y un Qwen3.5 chiquito, servidores HTTP reales, paridad contra el modelo sin partir: `tests/`). **Todavía no corrió en vivo en hardware.** Lo que sí corrió en vivo es el split de 2 nodos Mac M5 ↔ Kaggle con los scripts del spike (`spikes/option-c-split-lora/results/qwen27b_e2e_summary.md`).

## Demo en vivo

Lo mínimo para correrla, con la CLI de `main`:

1. **Ensayo sin red** (en cualquier Mac, segundos): `split-lora rehearse`. Levanta los 3 stages en la misma máquina con el modelo toy (el "GPU" en torch, el del medio en MLX) y muestra exactamente la misma salida que en el venue. Si el Wi-Fi muere durante la demo, este es el fallback para mostrar la mecánica.
2. **Los comandos de cada máquina:** `split-lora runbook --relay-host mauro-mac.local` para el flujo manual (o `--preset qwen27b-2node` para el fallback), y `split-lora runbook --flow pull --relay-host mauro-mac.local` para el flujo agent + pull. Cuando Kaggle imprime su URL, agregan `--gpu-url https://<algo>.trycloudflare.com` y copian cada bloque en su máquina.
3. **Pantalla de costado:** `split-lora status --watch 2` desde cualquier Mac con el token: tabla con las 3 máquinas, pasos aplicados y memoria. Sirve igual en el flujo agent + pull, una vez que los tramos están montados.
4. **Pantalla principal (Smoke):** el `train` que imprime `runbook`. Lo que ve el público:
   - la cadena (máquina, backend, capas de cada una),
   - una línea por paso: `loss`, cuánto tardó **cada máquina** en su tramo y cuánto la **red**, bytes que viajaron (activaciones para arriba, gradientes para abajo; nunca pesos),
   - antes/después de una respuesta del held-out (`--demo-eval 1`) y la loss held-out antes/después,
   - un resumen con dónde quedó guardado cada adapter.
5. **Cortar a tiempo:** Ctrl-C una vez. Termina el paso en curso en todos los stages, evalúa, genera el "después" y guarda. Ctrl-C de nuevo aborta.

Las Macs y Kaggle muestran en vivo cada request que les llega (`← H[1×T×5120] … compute 1.31s … AdamW #3`): conviene tener las tres pantallas a la vista.

Costo de `--demo-eval`: cada token generado es una vuelta entera de la cadena. Las respuestas de la tarea son ~60 tokens, y se generan antes **y** después de entrenar. Midan el ms/token con `split-lora generate` en el setup; si es lento, `--demo-max-new-tokens 48` o sacar el antes/después y mostrar solo la loss.

Requisito: Kaggle instala `main` (el launcher acepta `--name`). Con una versión vieja en algún nodo la cadena funciona igual; solo se pierde el desglose de tiempo por máquina (se ve "chain" en vez de "net").

## El corte

Qwen3.8-27B tiene **64 capas** (`num_hidden_layers` en `config.json`; la corrida de generalización usó K=32). Para 3 nodos:

| Stage | Máquina | `--layers` | Repo | Bajada (dry-run real, solo ese tramo) |
| --- | --- | --- | --- | --- |
| 0 | Mac de Smoke | `0:21` (embed + capas 0..20) | `mlx-community/Qwen3.8-27B-4bit` | 5.213 GB, 608 tensores |
| 1 | Mac de Mauro | `21:42` | `mlx-community/Qwen3.8-27B-4bit` | 4.498 GB, 605 tensores |
| 2 | Kaggle T4x2 | `42:64` (+ norm + lm_head) | `Qwen/Qwen3.8-27B` (bf16 → NF4 al cargar) | 19.275 GB, 292 tensores |

Las `--layers` tienen que encadenar: donde termina uno empieza el siguiente. Si no, el stage de abajo responde **409** y dice qué capa esperaba. Si cambian el corte (por memoria), cámbienlo en los tres comandos.

Los dos lados usan checkpoints distintos (MLX 4-bit en las Macs, NF4 en Kaggle). Eso ya funcionó en la corrida en vivo de 2 nodos: posiciones `arange(T)` en los dos lados, el patrón de capas lineales/full attention sigue el índice global, `H` es el residual crudo y el último stage aplica la norm final.

## Lo más corto: pedir, habilitar, dar

```bash
# Una vez por máquina. La primera genera el token y lo imprime:
split-lora setup
# Las demás lo copian (por un canal privado):
split-lora setup --token <TOKEN>

# DAR (Mauro): queda esperando y dice cómo pedirle
split-lora share

# PEDIR (Smoke): máquinas en orden de cadena
split-lora pull mauro-mac.local --toy --steps 10 --prompt hola
```

**Con el 27B real, también una línea.** `pull` calcula el corte según la memoria concedida y baja tu tramo solo, en paralelo con los peers (hace falta `--model` y datos; todo lo demás tiene default, con fp16 entre máquinas):

```bash
split-lora pull https://<kaggle>.trycloudflare.com --model qwen3.8-27b --my-mem 11 --train-data examples/json_task_train.jsonl --eval-data examples/json_task_heldout.jsonl --steps 20 --grad-accum 4
```

**Un modelo más chico para probar la mecánica** (minutos en vez de decenas de GB): `--model qwen3.5-4b` (32 capas, unos 6 GB para la GPU y 1 GB para la Mac) o `--model qwen3.5-2b`. Misma familia que el 27B; cada backend baja su checkpoint (MLX 4-bit en la Mac, bf16 → NF4 en CUDA). Un modelo que no esté en la lista da error en vez de planificar con los números del 27B. Los agentes tienen que correr una versión que conozca el preset: reinstalar en Kaggle antes de probar.

Bajar el tramo antes con `split-lora fetch` ya no es necesario; solo ahorra esperar en vivo. Sin `--my-mem`, tu Mac ofrece la mitad de su memoria.

**Habilitar:** en la terminal de `share` aparece `Smoke pide 8 GiB … ¿Aceptar?` (y la notificación de macOS). En el panel de `share`: `a` acepta, `+`/`-` cambian los GiB, `n` rechaza (con `--no-tui`: `s`, un número o `n`). Enter no acepta nunca, y lo que se tipeó antes del pedido se descarta. En Mac también se responde desde el ícono **SL** de la barra de menú (`SL ⚠ 8G` cuando hay un pedido), que llega con `split-lora[mlx]`. La pregunta muestra modelo, capas, cuánto baja a disco y el pico estimado. `pull` avisa a quién está esperando. Por default cada máquina ofrece la mitad de su memoria (`--mem` o `setup --mem` lo cambian). Probado con el toy en una sola Mac; entre dos Macs y con el 27B todavía no.

## Flujo nuevo: agent + pull (recomendado)

Nadie tipea `--layers`: cada peer corre un **agent** y acepta el pedido desde el **Gadget**; el coordinador corta según la memoria concedida. Por qué: [`mentor-feedback-mati.md`](mentor-feedback-mati.md). **Estado:** probado en CPU con el toy; con el 27B todavía no corrió en hardware. Si algo falla, los pasos 1–4 de abajo (flujo manual) siguen andando igual.

```bash
# Kaggle (Stage 2, GPU T4 x2, Internet ON): agent con auto-approve + túnel; imprime la URL
!SPLIT_LORA_TOKEN=<TOKEN> python serve_last_stage.py --agent

# Mac de Mauro (peer): agent en standby + Gadget (http://127.0.0.1:8788/ui)
export SPLIT_LORA_TOKEN=<TOKEN>
caffeinate -dims &
split-lora agent --name mauro-mac --port 8788 --max-mem 11 --backend mlx --model-cache ~/models --open-gadget

# Mac de Smoke (coordinador, Stage 0)
export SPLIT_LORA_TOKEN=<TOKEN>
split-lora plan --peers http://mauro-mac.local:8788,https://<kaggle>.trycloudflare.com --my-mem 11 --my-backend mlx
split-lora pull --peers http://mauro-mac.local:8788,https://<kaggle>.trycloudflare.com --my-mem 11 --my-name smoke \
  --model qwen3.8-27b --wire fp16 --cuts 21,42 \
  --train-data examples/json_task_train.jsonl --eval-data examples/json_task_heldout.jsonl \
  --steps 20 --grad-accum 4 --lr 2e-4 --schedule cosine --warmup 3 --save-adapters ~/adapters \
  --prompt $'Hoy es 2026-12-13 (domingo).\nMensaje: recordame pagarle a Juli $12.000 el viernes a las 18\nJSON:'
```

Qué pasa:

1. `pull` lee `/agent/info` de cada peer y muestra el plan propuesto.
2. Manda el pedido; en la Mac de Mauro salta la notificación y el Gadget muestra **INCOMING PULL REQUEST**. Mauro mueve el slider (memoria a donar) y toca **Aceptar** (o **Rechazar**). Kaggle acepta solo.
3. `pull` re-planifica con la memoria **concedida**, le asigna el tramo a cada peer (el último primero), y cada uno usa su slice de `--model-cache` si coinciden las capas o baja **solo** ese tramo. El Gadget muestra **FETCHING SLICE** con barra de progreso y después **SERVING STAGE n** / **TRAINING**.
4. Entrena desde Stage 0 con tabla en vivo (loss, fwd/red/bwd ms) y genera con el prompt **sobre el mismo corte**.
5. Mauro puede tocar **Soltar memoria (Revocar)** en cualquier momento: se desmonta el tramo y se libera la memoria. `pull` libera todo al final, y también si se corta con Ctrl-C o falla (`--keep-leases` deja los tramos montados). Un lease sin actividad del que lo pidió vence solo a los 10 minutos (`share --lease-ttl`).

`--cuts 21,42` fuerza el corte de la tabla de abajo para reusar los tramos ya bajados con `fetch` (en `~/models`). Sin `--cuts`, el planner elige el corte según la memoria; `split-lora plan` muestra cuánto baja y el pico estimado de cada nodo antes de pedir nada.

Smoke test del flujo con el toy (segundos): mismo agent en Mauro y `split-lora pull --peers http://mauro-mac.local:8788 --my-mem 8 --toy --steps 10 --prompt hola --release-after` en Smoke.

| Síntoma (flujo agent) | Qué hacer |
| --- | --- |
| `pull abortado: ... lease rejected` | Alguien tocó Rechazar. Los demás leases se liberan solos; volver a correr `pull`. |
| `busy peers: ... is ready` | Quedó un lease de una corrida anterior (`pull --keep-leases`, o un coordinador que se cayó): Revocar en el Gadget de esa máquina, o esperar a que venza (`share --lease-ttl`, 10 min sin actividad). Por la red solo lo puede liberar quien lo pidió. |
| `OOM: ... missing X GiB` | Donar más memoria (slider / `--max-mem`), sumar un nodo o usar `--cuts` distinto. |
| El Gadget responde 403 | Solo se abre desde la misma Mac (`127.0.0.1`), nunca por la red ni por el túnel. |

## Flujo manual (fallback)

## 0 · Antes (una vez por máquina)

```bash
# Macs (uv trae Python 3.12; el de macOS es 3.9 y no alcanza)
brew install uv
uv tool install --python 3.12 "split-lora[mlx] @ git+https://github.com/MauroTapia/shipba-persona-patch@main"
brew install cloudflared          # solo si Mauro va a necesitar túnel (ver troubleshooting)
split-lora doctor                 # tiene que decir mlx con metal: true
```

Token compartido (lo genera uno, lo pasa por chat privado; **no** lo pongan en el repo):

```bash
python -c "import secrets;print(secrets.token_urlsafe(16))"
export SPLIT_LORA_TOKEN=<TOKEN>   # en cada Mac; en Kaggle va en el comando o como secret SPLIT_LORA_TOKEN
```

Bajen los tramos **antes** de que el Wi-Fi del venue se llene (son ~5 GB por Mac):

```bash
# Smoke
split-lora fetch --repo mlx-community/Qwen3.8-27B-4bit --layers 0:21 --out ~/models/q38-0-21
# Mauro
split-lora fetch --repo mlx-community/Qwen3.8-27B-4bit --layers 21:42 --out ~/models/q38-21-42
```

`fetch` lee el header de cada shard con Range requests y baja solo los bytes de los tensores del tramo. Si se corta, se vuelve a correr y saltea los shards ya completos. `--dry-run` muestra cuánto baja sin bajar nada.

## 1 · Kaggle primero (Stage 2)

Notebook nuevo: Accelerator **GPU T4 x2**, **Internet ON**. Una celda:

```bash
!wget -q https://raw.githubusercontent.com/MauroTapia/shipba-persona-patch/main/kaggle/serve_last_stage.py
!SPLIT_LORA_TOKEN=<TOKEN> python serve_last_stage.py --stage 2 --layers 42:64 --name Kaggle
```

El launcher instala `split-lora[cuda]` desde la rama, baja `cloudflared`, baja solo las capas 42..63 + norm + `lm_head` a `/tmp` (no a `/kaggle/working`, que tiene 20 GB), las carga en NF4 repartidas en las dos T4, abre el túnel e imprime:

```
========================================================================
  Stage 2 public URL:  https://<algo>.trycloudflare.com
========================================================================
```

La celda queda corriendo: es el server. Referencia medida: en la corrida de 2 nodos, el Stage 1 de Kaggle (capas 32..63) estuvo listo 412 s después de arrancar.

## 2 · Mac de Mauro (Stage 1, relay del medio)

```bash
caffeinate -dims &                                  # que la Mac no se duerma
split-lora serve --stage 1 --layers 21:42 --model ~/models/q38-21-42 --backend mlx \
  --next-url https://<kaggle>.trycloudflare.com --port 8788 --wire fp16 --name Mauro
```

Al arrancar hace un `/health` contra Kaggle, avisa si las capas no encajan e imprime las URLs de LAN que tiene que usar Smoke (`upstream --next-url ...`). macOS va a preguntar si `python` acepta conexiones entrantes: **Permitir**. El nombre `.local` de la Mac: `scutil --get LocalHostName` (p. ej. `mauro-mac` → `mauro-mac.local`).

## 3 · Mac de Smoke (Stage 0, entrena)

```bash
caffeinate -dims &
export SPLIT_LORA_NEXT_URL=http://mauro-mac.local:8788
split-lora status                                              # la cadena entera en verde: stage 1 y stage 2
split-lora train --stage 0 --layers 0:21 --model ~/models/q38-0-21 --backend mlx --wire fp16 --name Smoke \
  --data examples/json_task_train.jsonl --eval-data examples/json_task_heldout.jsonl --demo-eval 1 \
  --steps 20 --grad-accum 4 --lr 2e-4 --schedule cosine --warmup 3 --save-adapters ~/adapters
```

En la terminal imprime una línea por paso (loss, tiempo de cada máquina, red, bytes). Con `--log json` (o en un pipe) imprime, como antes, una línea JSON por micro-paso con `loss`, `fwd_ms`, `rtt_ms`, `bwd_ms`, bytes y el tiempo de cada hop. Con `--eval-data` imprime la loss held-out antes y después. Al final, cada stage guarda **su** tramo en **su** disco: Smoke en `~/adapters`, Mauro y Kaggle en su `--save-dir` (default `./adapters`; Kaggle en `/kaggle/working/adapters`).

Los datos de ejemplo son la tarea de la corrida de generalización (80 train / 20 held-out). `examples/make_json_task.py` los regenera.

## 4 · Generar

Con los servers todavía arriba (tienen los adapters entrenados en memoria):

```bash
split-lora generate --layers 0:21 --model ~/models/q38-0-21 --backend mlx \
  --next-url http://mauro-mac.local:8788 --load-adapters ~/adapters --max-new-tokens 64 \
  --prompt $'Hoy es 2026-12-13 (domingo).\nMensaje: recordame pagarle a Juli $12.000 el viernes a las 18\nJSON:'
```

Si algún server se reinició: levantarlo con `--load-adapters <su save-dir>`, o correr `generate ... --load-remote`.

## Fallback de 2 nodos (Mac → Kaggle)

```bash
# Kaggle
!SPLIT_LORA_TOKEN=<TOKEN> python serve_last_stage.py --stage 1 --layers 32:64
# Mac (la que tenga más memoria libre)
split-lora fetch --repo mlx-community/Qwen3.8-27B-4bit --layers 0:32 --out ~/models/q38-0-32
split-lora train --stage 0 --layers 0:32 --model ~/models/q38-0-32 --backend mlx \
  --next-url https://<kaggle>.trycloudflare.com --wire fp16 \
  --data examples/json_task_train.jsonl --eval-data examples/json_task_heldout.jsonl \
  --steps 20 --grad-accum 4 --save-adapters ~/adapters
```

Es la topología que ya corrió en vivo (32 capas en la Mac: pico 9.10 GiB, paso mediano 62.8 s con la Mac bajo presión de memoria).

## Troubleshooting

| Síntoma | Qué hacer |
| --- | --- |
| `doctor` no resuelve `mauro-mac.local` | mDNS bloqueado en la red. Usar la IP: `ipconfig getifaddr en0` en la Mac de Mauro → `--next-url http://192.168.x.y:8788`. |
| Resuelve pero no conecta (timeout) | Wi-Fi con **client isolation** (típico en venues y hotspots): las Macs no se ven. Opciones: (1) hotspot de un teléfono sin aislamiento, (2) cable Thunderbolt entre las Macs (IP `169.254.x.x` en `bridge0`), (3) Mauro agrega `--tunnel` y Smoke usa esa URL `https://...trycloudflare.com`. |
| `Connection refused` | El firewall de macOS bloqueó a `python`: Ajustes → Red → Firewall → permitir; o el server no está arriba. |
| `401 unauthorized` | Token distinto en algún nodo. Mismo `SPLIT_LORA_TOKEN` en los tres. |
| `409 ... starts at layer X` | Las `--layers` no encadenan. Arreglar el corte. |
| `424 downstream_failed` | El stage del medio no llega al siguiente (p. ej. la URL de Kaggle cambió: cada reinicio de `cloudflared` da URL nueva → reiniciar Mauro con la URL nueva). |
| `cloudflared` no da URL | Red del venue bloqueando salida. El launcher corta a los 90 s con las últimas líneas del log. Probar desde el hotspot del teléfono. |
| HTTP 524 en el túnel | El edge de Cloudflare corta requests largos. El cliente reintenta con el mismo `req_id`: el server termina el paso original y devuelve la respuesta cacheada, no aplica dos pasos. Si se repite: bajar `--max-len`, o que el hop lento vaya por LAN. |
| OOM en una Mac | Activation checkpointing ya está prendido (no usar `--no-grad-ckpt`). Bajar `--max-len` (p. ej. 128), `--batch 1`, `--lora-r 8` en ese stage (cada stage tiene su propio rank; para recargar adapters hay que usar el mismo). Subir el techo de Metal: `sudo sysctl iogpu.wired_limit_mb=12288`. Cerrar Chrome. Mover el corte (p. ej. `0:18 \| 18:42`), cambiándolo en los dos comandos. |
| OOM en Kaggle | Ya es NF4 en las dos T4. Bajar `--max-len` en Stage 0. Verificar que el notebook tenga **T4 x2** y no una sola. |
| Disco lleno en Kaggle | El launcher usa `/tmp` y borra cada shard bajado apenas lo reescribe (`SPLIT_LORA_DELETE_FETCHED=1`). No apuntar `SPLIT_LORA_HOME` a `/kaggle/working`. |
| Repo gated / 401 en `fetch` | `export HF_TOKEN=...` (o secret de Kaggle). |
| Pasos salteados (`stepped: false`) | Overflow fp16 en algún stage: ese micro-paso no aplica AdamW en **ningún** stage (igual que el guard de la corrida en vivo). Si pasa seguido, bajar `--lr`. |

Antes de mover nada grande, el smoke test de la cadena con el modelo toy (segundos, sin bajar nada). `split-lora runbook --preset toy-3node` imprime estos mismos comandos; `split-lora rehearse` corre los tres en una sola máquina.

```bash
# Kaggle (después de correr el launcher una vez, o pip install):  !split-lora serve --stage 2 --layers 4:6 --last --toy --tunnel --token $T
# Mauro:   split-lora serve --stage 1 --layers 2:4 --toy --next-url https://<kaggle>.trycloudflare.com --token $T
# Smoke:   split-lora train --stage 0 --layers 0:2 --toy --next-url http://mauro-mac.local:8788 --token $T --steps 10
```

La loss del toy tiene que bajar y `doctor` tiene que listar los tres stages.
