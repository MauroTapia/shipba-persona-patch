# Spike · Option B · LoRA-DiLoCo heterogéneo

Puente `MLX ↔ PyTorch/CUDA` para un outer step de DiLoCo sobre **solo** las matrices LoRA. El coordinator es HTTP de la stdlib. Los workers hacen `AdamW` local y mandan el pseudo-gradiente `Δθ = θ_global - θ_local`.

La matemática y el kill-switch están en [`docs/rfc-02-heterogeneous-diloco-mlx-cuda.md`](../../docs/rfc-02-heterogeneous-diloco-mlx-cuda.md). Esto de acá es el reloj del sábado.

## Qué corre en dónde

| Máquina | Proceso | Backend que reporta |
| --- | --- | --- |
| Mac con el coordinator | `coordinator.py` | — |
| Mac (Metal) | `worker_mlx.py` | `mlx` / `metal` |
| Linux o CI, sin MLX | `worker_mlx.py` | `mlx` / `numpy-sim` (mismo layout `(in, r)`, `(r, out)`) |
| Kaggle T4 | `worker_pytorch.py --device cuda` | `cuda` |
| Cualquier CPU | `worker_pytorch.py --device cpu` | `cpu` |

`numpy-sim` ejecuta el layout de MLX en NumPy. No es Metal. El campo `runtime` lo dice. El test de CI usa ese camino y exige el mismo hash de pesos que el worker de PyTorch en cada outer step.

## Layout (no lo “arregles” el domingo)

PEFT guarda `lora_A.weight` en `(r, in)` y `lora_B.weight` en `(out, r)`. MLX (`mlx_lm.tuner.lora.LoRALinear`) guarda `lora_a` en `(in, r)` y `lora_b` en `(r, out)`. **Las dos se transponen.** El producto fusionado es el mismo: `scale * B @ A` del lado PyTorch y `(scale * lora_b.T) @ lora_a.T` del lado MLX. El test `test_forward_and_fuse_delta_match` traba eso en `< 1e-6`.

El cable manda el layout de PEFT, float32, en un `.npz`. El `scale` (`lora_alpha / r`) **no** viaja en el archivo: los dos workers lo tienen que usar igual, si no los deltas están en unidades distintas. Este spike usa `scale = 1`.

## Dependencias

```bash
pip install -r requirements.txt
```

En la Mac, además: `pip install mlx`. `transformers` y `peft` hacen falta solo para `worker_pytorch.py --mode hf`. El sábado no.

## Test (check 1, minutos 0–5)

Desde este directorio:

```bash
python3 -m unittest test_diloco_spike.py -v
```

Tiene que terminar `OK` y 0 failures. Adentro está el round-trip PEFT↔MLX (`max abs < 1e-6`), el gradiente del layout MLX contra PyTorch, el Nesterov a mano, el FedAvg con pesos 3:1, el async que no espera, y 3 outer steps (`H=5`) con un worker PyTorch y uno MLX-sim. En esa corrida la validation loss del caso FedAvg (`η=1`, `μ=0`) baja `1.394 → 0.764 → 0.299 → 0.246`. Con los defaults del paper (`η=0.7`, `μ=0.9`) también baja, más despacio: `1.394 → 1.359 → 0.893 → 0.352`. Eso es el juguete, no un speedup.

## Sábado, 60 minutos

Dos workers en el smoke, no tres. Con `--quorum 2` el tercero que llega tarde se descarta. El modo de tres máquinas es el async del domingo.

### 0–5 · El test

El comando de arriba. Si no da `OK`, no hay túnel que valga: el domingo es la [Opción A](../../docs/decision-matrix-option-a-vs-b.md).

### 5–15 · Coordinator + túnel

En la Mac que se queda prendida:

```bash
python3 coordinator.py --host 0.0.0.0 --port 8000 --mode sync --quorum 2 \
  --outer-lr 0.7 --outer-momentum 0.9 --init synthetic
```

`--init synthetic` carga el LoRA del juguete (semilla 1234). Sin eso los workers reciben 409.

Otra terminal:

```bash
cloudflared tunnel --url http://localhost:8000
```

Anotá la URL `https://….trycloudflare.com` en papel. Es la llave: quien la tiene puede postear deltas. No va al slide. Si el proceso se cae, la URL cambia.

`http://127.0.0.1:8000/` es el dashboard. `GET /status` es el JSON.

### 15–25 · Dos workers locales

Terminal 1, en la Mac del coordinator:

```bash
python3 worker_mlx.py \
  --coordinator http://127.0.0.1:8000 \
  --worker-id macbook-1 \
  --outer-rounds 3 --inner-steps 5 --lr 0.08
```

Terminal 2, en la otra Mac (IP de la red local) o en la misma, para no depender todavía de Cloudflare:

```bash
python3 worker_pytorch.py \
  --coordinator http://127.0.0.1:8000 \
  --worker-id macbook-2 \
  --device cpu \
  --outer-rounds 3 --inner-steps 5 --lr 0.08
```

`/status` tiene que mostrar `outer_step: 3` y los dos backends. Si la segunda máquina es una Mac con MLX, cambialo a `worker_mlx.py` y otro `--worker-id`. Misma semilla default (1234): los dos optimizan la misma regresión.

### 25–45 · Kaggle, de verdad

GPU T4, Internet on. No pegues un token en el notebook. Si el repo es privado, zipeá este directorio y subilo; el worker solo necesita estos `.py`.

```bash
python3 worker_pytorch.py \
  --coordinator https://XXXX.trycloudflare.com \
  --worker-id kaggle-t4 \
  --device cuda \
  --mode synthetic \
  --outer-rounds 3 --inner-steps 5 --lr 0.08
```

Para este intento el quorum sigue en 2: apagá los workers locales y dejá **un** worker en la Mac más el de Kaggle, o subí el quorum solo si vas a tener los dos procesos vivos. Un POST que no llega es NAT, no es el modelo.

Si a los 15 minutos Kaggle no tiene GPU, marcá el check de NAT en rojo y no lo dejes para el domingo a las 11.

### 45–55 · Async, para ver que el T4 no espera

Pará el coordinator y levantalo de nuevo:

```bash
python3 coordinator.py --host 0.0.0.0 --port 8000 --mode async --quorum 1 \
  --outer-lr 0.7 --outer-momentum 0.9 --init synthetic
```

Un solo worker, tres rondas. El outer step tiene que avanzar en cada POST, sin otro proceso. Eso es el modo del brazo heterogéneo del domingo: cada delta se aplica al llegar, y uno viejo se achica por `1 / (1 + λσ)`.

### 55–60 · Go / no-go

Tres casillas, escritas en la bitácora. Las tres verdes → el domingo a las 9:00 se arranca la Opción B. Una roja → Opción A.

- [ ] `unittest` en `OK` (round-trip `< 1e-6` incluido).
- [ ] Dos backends llegan a `outer_step == 3` contra el coordinator local.
- [ ] Un proceso **fuera de esa Mac** (Kaggle) completó un POST a través del túnel.

El speedup de wall-clock no entra en estos 60 minutos. Medirlo con el juguete y contarlo como resultado es el error que el jurado va a oler. El protocolo de los tres brazos está en el RFC y se corre el domingo, con kill-switch a las 15:30.

## Contrato HTTP

| Método | Ruta | Qué es |
| --- | --- | --- |
| `GET` | `/status` | outer step, workers, backend, tokens/s, loss, segundos |
| `GET` | `/weights` | LoRA global, JSON con npz en base64. `?format=npz` devuelve el binario y los headers `X-Outer-Step`, `X-Weights-Sha256` |
| `POST` | `/init` | `{"format":"npz-b64","weights_b64":"..."}` resetea el paso a 0 |
| `POST` | `/submit_delta` | delta + `worker_id`, `backend`, `base_step`, `local_steps`, `local_loss`, `throughput` |

El POST responde enseguida. El worker hace poll a `/status`. Un long-poll lo corta cloudflared.

Sync: aplica el Nesterov cuando hay `quorum` deltas del step actual, promedio pesado por throughput. Async: aplica en el momento; `staleness = step_actual - base_step`.

## Domingo, modelo real (no es el spike de 60 min)

`worker_pytorch.py --mode hf --model Qwen/Qwen2.5-0.5B --device cuda` es el andamio de PEFT (`q_proj`, `v_proj`). Hay que inicializar el coordinator con los pesos LoRA de ese modelo, no con `--init synthetic`. El worker de MLX de un modelo completo es `mlx-lm` el domingo; este archivo cubre el layout y el loop, y en Mac corre el backward del juguete en Metal.

Mismo `r`, mismo `scale = lora_alpha / r`, mismos módulos, en los dos frameworks. Si los nombres canónicos no coinciden (`base_model.model.…lora_A.default.weight` vs `….lora_a`), el coordinator responde 400 `key_mismatch` y está bien que lo haga.
