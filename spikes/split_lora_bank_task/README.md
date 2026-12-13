# Split-LoRA, tarea bancaria: Qwen/Qwen3.8-27B en Kaggle T4x2

Kernel privado `smokedatascience/shipba-optc-bank-task`. Diseño: `docs/market/demo-first-proof-design.md` (§2.4–2.11 y §6).
**Todavía no corrió en GPU.** Acá no hay números medidos; cuando corra, se copian de `results/results.json`.

## Qué es

Es una copia de `spikes/split_lora_qwen27b_gen/kaggle/run.py`, la corrida probada (0% → 90% EM en la tarea B). El camino de sistemas es el mismo:

- 2 procesos, corte en K=32: GPU0 = embed + capas 0..31, GPU1 = capas 32..63 + norm + lm_head.
- HTTP con frames SBC1: activaciones en fp16 y gradientes en fp32.
- Base NF4. LoRA r=16, alpha=32, sobre q/k/v/o_proj, in_proj_qkv y out_proj.
- AdamW, lr 2e-4: 3 pasos de warmup y después coseno a 0,1×lr.
- Loss scale 1024 con guard de overflow por stage. `BUDGET_S` = 4440 s.

Qué cambió respecto del spike original (nada más):

| Cambio | Detalle |
|---|---|
| Tarea | Línea de resumen de tarjeta o cuenta → JSON de 9 campos ([`examples/make_bank_task.py`](../../examples/make_bank_task.py)). El generador está **embebido** en `run.py` entre los marcadores `BEGIN/END bank_task generator`, porque el kernel no puede importar archivos del repo. |
| Datos | train 120 / val 20 / test 40 (val_small 4 no se usa acá). 2 épocas × 120 = 240 micro-pasos, `ACCUM=4` → **60 pasos de optimizador**. |
| `TMAX` / `MAX_NEW` | 192 / 128. El dry run del stage 1 ahora prueba en T=`TMAX` (antes 160). |
| Loss de validación | Sobre **val** (antes, held-out): antes de entrenar, después de la época 1 y al final. |
| Evaluación (test, misma corrida) | Greedy, corte en salto de línea/EOS. (1) **base en frío**: prompt de §2.5, sin adaptador. (2) **base + schema + few-shot**: `FEWSHOT_PREFIX` + prompt, sin adaptador. (3) **Split-LoRA**: prompt en frío, con adaptador. (1) y (2) corren antes de entrenar. El LoRA recién inicializado tiene B=0, así que es exactamente el modelo base. |
| Orden | Los adaptadores se guardan **antes** de la pasada (3), para que un corte tardío no los pierda. |
| Reload | Re-init fresco → carga los 2 archivos → compara la loss de val, los **logits** de 5 ejemplos de val (`logits_max_abs_diff`, lo calcula el stage 1) y las 5 primeras generaciones de test. |
| Guard de tiempo | La pasada few-shot corta en `DEADLINE - FEWSHOT_RESERVE_S` (1800 s). Las filas que no llega a generar cuentan como vacías, o sea, mal. El entrenamiento reserva `1,6 × t(frío) + 3 × t(loss) + 240 s`. |
| `TEST_MODE` | `1` = dry run en CPU, sin torch. `tiny` = el modo de test viejo: los 2 procesos con un qwen3_5 chiquito aleatorio. |

No está: la pasada few-shot sobre `json_task_heldout` (línea base de la tarea B, §6.3). Si hace falta, se corre aparte.

## Datos: mismos bytes que `examples/`

`run.py` regenera los splits y loguea los sha256 en `results.json → data_hash`, con `match_expected: true/false` contra `EXPECTED_SHA256`. Valores esperados (`python examples/make_bank_task.py --out examples`, defaults):

| archivo | sha256 |
|---|---|
| `bank_task_train.jsonl` | `07bff33045c6b24f4515b6fad966308643639258b42926aba7efb099aa432f45` |
| `bank_task_val.jsonl` | `2c3c74e465d1cc77c387c45686a6ee12cab13e8d9eb42ab6f452cbc26a723e85` |
| `bank_task_val_small.jsonl` | `826034b738ce7c0c57bc2db5902c26e32476e84aee659014231d2dd021bd9414` |
| `bank_task_test.jsonl` | `bfd0ba535e4b97d85c90becff22d8ddab29404bb125dbf18e9b379f3a3fd6b3e` |
| `bank_task_fewshot_prefix.txt` | `d334d41099461a346303d7c755926db739d97573daed793a707cc819f1972f90` |
| prompts de test (`"\n".join(prompts)`) | `8a5ebf73a3d796cbbabae1d45a2da97887377255812791fe3ee8df774bfb7c5a` |

Si se toca el generador:
```bash
python examples/make_bank_task.py --out examples --check      # regenera + asserts de leakage
python spikes/split_lora_bank_task/check_embed.py --write     # copia el bloque a run.py y refresca EXPECTED_SHA256
python spikes/split_lora_bank_task/check_embed.py             # verifica (sale con 1 si algo difiere)
```
Y actualizar esta tabla.

## Cómo correr

```bash
TEST_MODE=1 python spikes/split_lora_bank_task/kaggle/run.py          # segundos, sin GPU, sin internet; escribe en un tmp (o OUT_DIR)
TEST_MODE=tiny OUT_DIR=/tmp/bt python spikes/split_lora_bank_task/kaggle/run.py   # ~20 s en CPU; necesita torch, transformers con qwen3_5, peft, safetensors
kaggle kernels push -p spikes/split_lora_bank_task/kaggle
kaggle kernels status smokedatascience/shipba-optc-bank-task
kaggle kernels output smokedatascience/shipba-optc-bank-task -p spikes/split_lora_bank_task/results
```
`results.json`, los `.log`, `train_curve.csv` y `gen_examples.md` están en `.gitignore`. Para subirlos: `git add -f`. Los `.safetensors` no se suben.

## Qué escribe (en `/kaggle/working`)

- `results.json`. Claves principales:
  - `data_hash`, `data`: conteos por rubro y fenómeno, T y tokens de prompt medianos por variante.
  - `variants.{base_cold,base_fewshot,split_lora}`: JSON válido, schema exacto, exact match, `field_accuracy`, `by_phenomenon`, tokens de prompt, las **40 predicciones** y el veredicto por fila.
  - `before` / `after` / `train.val_loss_epoch1` (loss de val), `loss_curve`, `train` (por micro-paso, `timing_ms`, bytes del cable) y `reload_check`.
  - `peak_GiB_stage0`, `stage1_metrics.peak_GiB` y `summary`.
- `results_table.md`: tabla de 3 columnas.
- `gen_examples.md`: las 40 filas × 3 variantes + gold, para el replay.
- `test_predictions.jsonl`: una línea por fila.
- `train_curve.csv`, `stage0.log`, `stage1.log` y `stage1_metrics.json`.
- `stage0_lora.safetensors` y `stage1_lora.safetensors`.

## Tiempo (ESTIMACIÓN, con lo medido en el spike)

| Tramo | Cálculo | Tiempo |
|---|---|---|
| Arranque | medido: 742 s | ~12 min |
| Pasada en frío | 40 × ~10–13 s (medido: 20 generaciones en 198–262 s) | ~7–9 min |
| Pasada few-shot | lo mismo + más prefill (~800 tokens de prefijo) | ~8–10 min |
| Entrenamiento | 240 × ~3,7 s | ~15 min |
| Pasada LoRA + reload | — | ~10 min |
| **Total** | | **~52–58 min** de 74 |

## Caveats conocidos de antemano

- Los datos son sintéticos. El test usa comercios y formatos que no se vieron, pero sigue siendo el mismo dominio y el mismo generador.
- n=40: cada ejemplo vale 2,5 puntos. En un fenómeno con n=6, cada ejemplo vale ~17 puntos.
- El few-shot usa 3 ejemplos de train, fijos: uno con cuotas, una devolución y un duplicado.
- fp16 con T≈190 en el stage 1 nunca se midió (checklist #6 del diseño). Mirar `dryrun_finite` y `skipped_by_stage1`.
