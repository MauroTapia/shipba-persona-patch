# Spike · Option C · Split-layer LoRA

Un LoRA entrenado entre dos o tres máquinas de 16 GB, cada una con un tramo contiguo de capas. Por el cable viaja la activación `H_K` (`B×T×D`) hacia adelante y `dL/dH_K` hacia atrás. Cada máquina tiene su LoRA y su AdamW; nadie manda pesos.

Diseño, memoria, ancho de banda y riesgos: [`docs/rfc-03-split-layer-lora-sharding.md`](../../docs/rfc-03-split-layer-lora-sharding.md). Comandos del demo: [`RUNBOOK-split-mac.md`](RUNBOOK-split-mac.md).

## Archivos

| Archivo | Qué es |
| --- | --- |
| `protocol.py` | Frame binario: `SBC1` + largo + header JSON (dtype, shape, offset) + bytes crudos. Cable `fp32` o `fp16`; los enteros (labels) no se castean |
| `model_parts.py` | Transformer toy tipo Llama con LoRA en las 7 proyecciones. `FullModel`, `Stage0(K)`, `Stage1(K)`. Init determinística por módulo: las dos puntas arman sus mitades sin mandarse pesos |
| `stage1_server.py` | `http.server`. `POST /step` = forward + loss + backward + AdamW de Stage 1, devuelve `dL/dH_K`. `GET /health`. `--role middle` = relay 3-way (toy) |
| `stage0_client.py` | Stage 0: forward, POST, `H_K.backward(grad)`, AdamW. `--wire`, `--grad-accum`, `--backend toy|hf` |
| `stage0_mlx.py` | Stage 0 del toy en MLX, backward con `mx.vjp`. Import con guarda; en Linux no corre |
| `pipeline.py` | `RemoteTail`, una `autograd.Function` que manda `H` al siguiente stage. Es lo que hace posible el 3-way |
| `hf_split.py` | Parte un `*ForCausalLM` de Hugging Face (Llama, Qwen2) en `K`. `load_stage` arma el esqueleto en `meta` y lee de los safetensors **solo** los tensores de su stage |
| `train_single.py` | Baseline de un nodo, mismo LoRA y mismos datos. Es el lado "no entra" del demo |
| `memory_calculator.py` | Presupuesto de memoria con los `config.json` publicados. Salida: `memory_budget.md` y `memory_budget.json` |
| `test_split_lora.py` | La definición ejecutable. Escribe `test_metrics.json` |

## Correr

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux sin GPU
pip install -r requirements.txt
python -m unittest test_split_lora.py -v
python memory_calculator.py --json memory_budget.json --md memory_budget.md
```

Última corrida (Linux CPU, torch 2.15.0+cpu, transformers 5.27.1): **22 tests, 21 OK, 1 skip** (`mlx` no existe en Linux), 0 fallas. Los números de esa corrida están en `test_metrics.json`.

## Lo que el test traba

- Gradientes de todos los `lora_A`/`lora_B` de los dos stages, split por HTTP real contra un nodo: `max_abs_diff = 0.0` en fp32. Los grads de `A` no son cero: `B` arranca con `std=0.02` en el test, si no el test de `A` sería trivial.
- 5 pasos de AdamW por HTTP: loss y pesos con diferencia `0.0`.
- Cable fp16: grad `4.41e-5` de diferencia máxima (`2.5e-4` relativo al grad más grande), loss a 5 pasos `3.9e-5`.
- Gradient accumulation (2 micro-batches) y 3-way relay: `0.0`.
- Splitter HF en Qwen2 y Llama chiquitos (eager y SDPA, embeddings atados, gradient checkpointing): `0.0`.

`0.0` acá quiere decir "mismas operaciones en la misma CPU". Entre una Mac y una T4 no va a ser cero; la cota que importa es la de fp16.

> **Paquete instalable:** este spike quedó empaquetado como `split-lora` en la raíz del repo (`split_lora/`, CLI `split-lora`, cadena de 3 nodos). Ver `README.md` y `docs/quickstart-3node-venue.md`. Este directorio no cambia.
