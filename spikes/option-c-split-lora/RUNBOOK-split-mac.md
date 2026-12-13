# Runbook · Option C · Split-layer LoRA en dos Macs de 16 GB

El demo es binario: **una Mac sola no puede entrenar el LoRA de Qwen2.5-7B en bf16; dos Macs partidas en la capa 14, sí.** No es un speedup. Es "no entra" contra "entra y la loss baja".

Diseño y números: [`docs/rfc-03-split-layer-lora-sharding.md`](../../docs/rfc-03-split-layer-lora-sharding.md). Tabla de memoria: [`memory_budget.md`](memory_budget.md) (salida de `memory_calculator.py`, no se tipea a mano).

## Qué está probado y qué no (leer antes de prometer nada)

| Camino | Estado al sábado 12/12 |
| --- | --- |
| Toy split sobre HTTP real, fp32: grads y 5 pasos de AdamW contra un solo nodo | Probado en Linux CPU. Diferencia máxima `0.0` (bit a bit, misma CPU) |
| Toy split 3-way (relay en el medio) | Probado en Linux CPU, `0.0` |
| Splitter HF (`hf_split.py`) sobre Qwen2 y Llama chiquitos con init aleatorio | Probado en Linux CPU, `0.0`, incluso cargando cada stage desde safetensors sin leer la otra mitad |
| CLI HF (`stage1_server.py` + `stage0_client.py --backend hf`) contra `train_single.py` | Probado en Linux CPU, modelo chiquito, cable fp16: 8 pasos, diferencia de loss máx `7.6e-6` |
| `stage0_mlx.py` (Stage 0 del toy en MLX, `mx.vjp`) | **Sin correr.** En Linux el test se saltea. El primer `unittest` en una Mac es el que lo prueba |
| Qwen2.5-7B real en PyTorch **MPS** | **Sin correr.** Es lo primero del domingo |
| Kaggle T4 por `cloudflared` | **Sin correr** |
| Stage del medio (3-way) con modelo HF | **No existe.** El relay 3-way solo está para el toy |
| Base en 4 bits en el split | **No existe.** bitsandbytes es CUDA; MPS no lo tiene; MLX necesitaría un stage de `mlx_lm` |

## 0 · Una vez, en cada Mac (esta noche)

```bash
cd spikes/option-c-split-lora
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy transformers safetensors huggingface_hub mlx
OMP_NUM_THREADS=1 python -m unittest test_split_lora.py -v
```

Tiene que decir `OK`. En la Mac **no** se tiene que saltear `test_mlx_shapes_and_vjp_parity`: ese es el test que prueba `mx.vjp` contra autograd (`< 1e-4`). Si falla, el Stage 0 de MLX no va al demo y el demo usa PyTorch MPS en las dos Macs, que igual es el camino del modelo real.

`OMP_NUM_THREADS=1` es solo para el test, que levanta varias etapas en la misma máquina. Sin eso, en Linux con 8 cores, el round-trip del 3-way pasó de ~10 ms a 23–48 ms por pelea de threads.

Techo de memoria de Metal, anotarlo:

```bash
sysctl iogpu.wired_limit_mb                      # 0 = default de macOS
python -c "import mlx.core as mx; print(mx.metal.device_info())"
# para llevar el techo a 12 GiB (vuelve al default al reiniciar):
sudo sysctl iogpu.wired_limit_mb=12288
```

La calculadora asume 12 GiB. Si `max_recommended_working_set_size` dice otra cosa y no se cambia, se corre la calculadora con ese techo en la cabeza; no se cambia el número del RFC a mano.

Bajar el modelo **esta noche**, no en el WiFi del venue (son ~15 GB en bf16):

```bash
hf download Qwen/Qwen2.5-7B --local-dir ~/models/Qwen2.5-7B
hf download Qwen/Qwen2.5-0.5B --local-dir ~/models/Qwen2.5-0.5B
```

El directorio se tiene que llamar igual que el repo (`Qwen2.5-7B`): el fingerprint del contrato usa ese nombre y las dos puntas lo tienen que ver igual.

## 1 · Red entre las dos Macs

**Thunderbolt (preferido).** Cable Thunderbolt entre las dos. En Ajustes → Red aparece "Thunderbolt Bridge". IP autoasignada `169.254.x.x`:

```bash
ifconfig bridge0 | grep "inet "
```

**LAN/WiFi.** `ipconfig getifaddr en0`. El firewall de macOS puede pedir permiso para `python` la primera vez: aceptar en la Mac que hace de server.

Ping de control: `ping -c 5 <ip-de-la-otra>`. Anotar el RTT. Los tiempos de comunicación del RFC son estimaciones; este ping es el primer número real.

## 2 · Toy en dos Macs (5 minutos, tiene que andar sí o sí)

Mac B (server, Stage 1):

```bash
python stage1_server.py --host 0.0.0.0 --port 8100 --n-layers 6 --split-k 3 --lora-b-init-std 0.02
```

Mac A (cliente, Stage 0):

```bash
python stage0_client.py --host <ip-mac-B> --port 8100 --n-layers 6 --split-k 3 --lora-b-init-std 0.02 --steps 30 --wire fp16
# variante MLX del Stage 0:
python stage0_mlx.py --url http://<ip-mac-B>:8100 --n-layers 6 --split-k 3 --lora-b-init-std 0.02 --steps 30 --wire fp16
```

La loss tiene que bajar. En el test de CI (localhost, misma config) baja `4.637 → 3.291` en 30 pasos con `--grad-accum 2`. Si la config no coincide, el server responde `409 fingerprint_mismatch`: es el comportamiento correcto.

## 3 · El demo: 1 nodo contra 2 nodos, Qwen2.5-7B bf16

Números de la calculadora (`B=1`, `T=256`, LoRA `r=16` en las 7 proyecciones, gradient checkpointing ON): un nodo necesita **15.74 GiB** → OOM contra 12 GiB de Mac y 15 GiB de T4. Partido en `K=14`: **7.97 / 8.33 GiB** → entra en las dos.

### 3a · Una Mac sola (tiene que fallar)

```bash
python train_single.py --model ~/models/Qwen2.5-7B --device mps --dtype bfloat16 \
  --grad-ckpt --seq 256 --batch 1 --lora-r 16 --lora-alpha 32 --steps 3
```

Lo esperado es `{"result": "FAILED", "error": "MPS backend out of memory ..."}`. Puede pasar otra cosa: macOS puede tirar a swap y que el paso tarde minutos en vez de fallar. Lo que pase, se anota tal cual con `Activity Monitor` (Memory Pressure) en pantalla. **No** setear `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`: eso saca el límite y convierte el OOM en swap.

### 3b · Dos Macs (tiene que entrenar)

Mac B, Stage 1 (capas 14–27, norm, `lm_head`, loss):

```bash
python stage1_server.py --backend hf --model ~/models/Qwen2.5-7B --split-k 14 \
  --device mps --dtype bfloat16 --grad-ckpt --lora-r 16 --lora-alpha 32 --lr 1e-4 \
  --host 0.0.0.0 --port 8100
```

Mac A, Stage 0 (embedding, capas 0–13):

```bash
python stage0_client.py --backend hf --model ~/models/Qwen2.5-7B --split-k 14 \
  --device mps --dtype bfloat16 --grad-ckpt --lora-r 16 --lora-alpha 32 --lr 1e-4 \
  --url http://<ip-mac-B>:8100 --wire fp16 --steps 20 --batch 1 --seq 256 \
  --text-file datos.txt
```

Cada línea del cliente trae `loss`, `fwd_ms`, `rtt_ms` (incluye todo el cómputo de Stage 1), `server_ms`, `bwd_ms`, `bytes_up`, `bytes_down`. `rtt_ms - server_ms` es la red más el framing. Ese es el número real que reemplaza la estimación del RFC.

`K=14` sale de la calculadora: para 7B en bf16 el corte "balanced" coincide con el par (`[0, 14, 28]`). Para otros modelos, leer la columna "balanced" de `memory_budget.md`: el embedding y el `lm_head` pesan y corren el corte.

Antes del 7B, el mismo par de comandos con `~/models/Qwen2.5-0.5B --split-k 12` y `train_single.py` en una sola Mac: ese modelo entra entero, así que las dos curvas de loss se pueden comparar. Es la paridad del modelo real, en MPS, que hoy no está probada.

## 4 · Opcional: Kaggle T4 por cloudflared

Kaggle no acepta conexiones entrantes. La T4 es cliente (Stage 0) y la Mac es server (Stage 1) detrás del túnel.

Mac:

```bash
python stage1_server.py --backend hf --model ~/models/Qwen2.5-7B --split-k 14 --device mps --dtype bfloat16 \
  --grad-ckpt --lora-r 16 --lora-alpha 32 --lr 1e-4 --host 127.0.0.1 --port 8100
cloudflared tunnel --url http://localhost:8100
```

Kaggle (GPU T4, Internet on). La T4 no tiene bf16 nativo: `float16` de su lado. El contrato no incluye el dtype del modelo base; sí incluye el nombre del modelo, `K`, `r`, `alpha` y la semilla.

```bash
pip install -q transformers safetensors huggingface_hub
python stage0_client.py --backend hf --model Qwen/Qwen2.5-7B --split-k 14 --device cuda --dtype float16 \
  --grad-ckpt --lora-r 16 --lora-alpha 32 --lr 1e-4 --url https://XXXX.trycloudflare.com --wire fp16 --steps 10 --seq 256
```

Ese cliente baja solo los shards de las capas 0–13 y el embedding. Estimación (no medida): por `cloudflared`, ~1.5 s de comunicación por paso para 7B en fp16 (ver RFC). Qwen2.5 en fp16 puede desbordar activaciones; si aparece `nan` en la loss, es eso y no el protocolo.

La URL del túnel es una capability: quien la tiene manda pasos de entrenamiento al server. No va al slide.

## 5 · Qué se anota

En `brain/08-bitacora/2026-12-13.md`, tal cual salió:

- techo de Metal leído en cada Mac (`device_info`);
- RTT del `ping` entre Macs;
- 3a: error textual o tiempo de paso con swap;
- 3b: primeras y últimas 3 líneas JSON del cliente (loss, `rtt_ms`, `server_ms`);
- memoria de cada Mac durante 3b (Activity Monitor o `torch.mps.driver_allocated_memory()`).

Si 3b no entrena por algo que no es memoria (op de MPS no soportada, bf16), se anota el error y se pasa al plan B del RFC a las 13:00.
