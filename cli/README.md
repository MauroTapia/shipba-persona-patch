# splitlora CLI

Juntá tus máquinas en un cluster y entrená un LoRA de un modelo que no entra en ninguna sola. El CLI no reimplementa el motor: envuelve `spikes/option-c-split-lora/` (planner con `memory_calculator.py`, stages con `stage1_server.py` y `stage0_client.py`).

Dos roles:

- **Admin** (decide qué corre): `init`, `status`, `plan`, `train`, `stop`, `kick`.
- **Prestador** (presta hardware, nunca lanza trabajos): `join`.

## Instalar

```bash
cd cli
pip install -e .          # o: uv tool install -e .
```

En cada nodo, el motor necesita sus dependencias (`spikes/option-c-split-lora/requirements.txt`, torch). El CLI lo encuentra solo si está dentro del repo; si no, `export SPLITLORA_ENGINE=/ruta/al/motor`.

## Uso

**Admin**, en la máquina que coordina (deja esta terminal abierta):

```bash
splitlora init                  # misma red
splitlora init --tunnel         # si hay nodos afuera (Kaggle): necesita cloudflared
```

Imprime el comando para los prestadores: `splitlora join sl_…`. El token trae la URL del coordinador y el código del cluster.

**Prestador**, en cada máquina:

```bash
splitlora join sl_…                      # pregunta para qué presta y cuánta memoria
splitlora join sl_… --tunnel             # Kaggle: no acepta conexiones entrantes
splitlora join sl_… --for train --max-mem 10 -y
```

Detecta solo el hardware: Mac (MLX/MPS, 75 % de la RAM usable), NVIDIA con `nvidia-smi` (94 % de la VRAM), o CPU.

**Admin**, en otra terminal:

```bash
splitlora status                 # nodos, hardware, memoria, trabajo actual
splitlora plan qwen2.5-7b        # ¿entra? ¿dónde corto?
splitlora train qwen2.5-7b --data textos.txt --steps 20
splitlora train                  # interactivo
splitlora stop
splitlora kick <nodo>
```

`plan` usa la calculadora del motor: si el modelo entra en un nodo, lo dice; si no, prueba cada par de nodos y cada corte y elige el que deja más margen. Modelos: `toy`, `qwen2.5-3b`, `qwen2.5-7b`, `llama-3.1-8b`, `qwen2.5-14b`, `qwen2.5-32b`. `--quant q4` para base en 4 bits (solo plan: el split con base 4 bits no está en el motor del repo).

`train`: el coordinador arranca el tramo final (`stage1_server.py`), espera su URL, y después el primer tramo (`stage0_client.py`), que trae los datos. `--data` es una ruta en la máquina del primer tramo.

## Probar sin GPU

```bash
export SPLITLORA_HOME=/tmp/sl-admin
splitlora init --name prueba &
SPLITLORA_FAKE_HW="mlx:12:MacBook Air M5" splitlora join sl_… -y --for train &
SPLITLORA_FAKE_HW="cuda:9:2x T4" splitlora join sl_… -y --for train &
splitlora plan qwen2.5-7b
splitlora train qwen2.5-7b --engine sim --steps 8 -y
```

`--engine sim` usa `splitlora/sim.py`: imprime las mismas líneas JSON que los stages reales, sin torch. `SPLITLORA_FAKE_HW=backend:GiB:etiqueta` simula el hardware.

Verificado así (Linux, sin GPU): dos nodos simulados (12 y 9 GiB), `plan qwen2.5-7b` da 15,7 GiB en un nodo (no entra) y corte 0–16 / 17–27 con 9,3 y 7,0 GiB (entra), y `train --engine sim` corre los 8 pasos con la loss en vivo en el admin y en el nodo.

**No verificado:** `--engine real` con torch (el sandbox no puede instalarlo), `--tunnel` y el 27B (sus scripts MLX/NF4 todavía no están en el repo: se suman como otra receta en `node.build_command`).

## Protocolo de control (para el dashboard)

WebSocket al coordinador. Primer mensaje `{"type":"hello_admin","token":…}` (token en `~/.splitlora/admin.json`). Después:

- pedir: `{"type":"status"}`, `{"type":"plan","model":…,"quant":…}`, `{"type":"train","model":…,"steps":…,"data":…,"engine":"real"|"sim"}`, `{"type":"stop"}`, `{"type":"kick","node_id":…}`
- recibir: `status`, `plan`, `error`, y `event` con `kind` = `node_joined`, `node_left`, `job_started`, `assigned`, `stage_ready`, `log` (con `line.step`, `line.loss`, `line.rtt_ms`…), `stage_done`, `job_finished`.

Solo viaja control por este canal. Los tensores van directo entre stages por el HTTP del motor.
