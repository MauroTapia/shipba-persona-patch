# Spike · Option A · gdb para LLMs

Breakpoint en el [residual stream](../../brain/04-conceptos/glosario.md#el-modelo-por-dentro) y parche de rango 1 en `down_proj`, sin entrenar.

El plan del domingo está en [`docs/rfc-01-gdb-llm-weight-patcher.md`](../../docs/rfc-01-gdb-llm-weight-patcher.md).

`--mode synthetic` no baja nada y no es un modelo de lenguaje. Sirve para ver el medidor, la pausa, la tecla y los 4 brazos. El PASS de ese modo es una regla del bloque de juguete.

## Mac (CPU o MPS)

Desde la raíz del repo:

```bash
python3 -m pip install -r spikes/option-a-gdb-patcher/requirements.txt
python3 -m unittest discover -s spikes/option-a-gdb-patcher -v
python3 spikes/option-a-gdb-patcher/run_spike.py --mode synthetic
```

Tiene que terminar en `synthetic: OK`. La tabla del smoke test queda así:

```text
arm        math_verify    tokens   breakpoint
base       FAIL               12            4
harness    FAIL                1            -
patch      PASS                3            -
random     FAIL               12            4
```

`||dW_patch||_F` y `||dW_rand||_F` salen iguales, y `|r·v|` sale 0. El índice `t=0004` se imprime dos veces: la primera es el token que dispara el breakpoint, la segunda es el mismo token recomputado después de la tecla `p`.

Para mirar la pausa a mano:

```bash
python3 spikes/option-a-gdb-patcher/run_spike.py --mode synthetic --interactive
```

`p` hornea el parche, `c` sigue sin hornear, cualquier otra tecla corta.

## Kaggle T4

El modelo héroe es `Qwen/Qwen3-1.7B` (28 capas, `down_proj` de `(2048, 6144)`). En la T4 no hay bf16 de hardware: el spike elige fp16. En MPS usa fp32.

```bash
pip install -q torch transformers safetensors
python spikes/option-a-gdb-patcher/run_spike.py --mode synthetic
python spikes/option-a-gdb-patcher/run_spike.py --mode hf \
  --model Qwen/Qwen3-1.7B \
  --layers 15,16,17,18 \
  --alpha 2.0 \
  --device cuda \
  --calibrate \
  --max-new-tokens 256 \
  --save-direction /kaggle/working/wiring.pt
```

`--calibrate` arma **un** contraste (un sufijo repetido contra el gold). Alcanza para ver que el cableado anda. La dirección del domingo son los pares de loop contra generación limpia (`compute_direction`), idealmente los 32 de la medición de noviembre, y se carga así:

```bash
python spikes/option-a-gdb-patcher/run_spike.py --mode hf \
  --model Qwen/Qwen3-1.7B \
  --layers 15,16,17,18 \
  --alpha 2.0 \
  --device cuda \
  --direction /kaggle/working/direction.pt \
  --threshold 1.5 \
  --k 3 \
  --max-new-tokens 512 \
  --prompt "EL PROMPT HÉROE" \
  --gold "LA RESPUESTA" \
  --json /kaggle/working/arms.json \
  --interactive
```

Sin `--threshold`, el spike mira 32 tokens de la base y se queda con el percentil 90. Eso es un primer valor, no el umbral de la demo. El prompt de mármoles que viene por default es de cableado: el héroe es el que loopea cerca del token 200 y con `thinking=off` falla `math_verify`.

El arnés por default es `thinking=off` (`--harness thinking-off`). El otro arnés es `--harness ngram`. El grader por default es el local (último número de la completion). `--verifier library` usa el paquete `math-verify` si está instalado. Ninguno de los dos es un juez LLM.

## Qué hay en cada archivo

| Archivo | Rol |
| --- | --- |
| `math_patch.py` | `v` unitario, reflejo `W' = W - alpha v v^T W`, control aleatorio con la misma norma de Frobenius, artefacto `.pt` / `.safetensors` |
| `gdb_hook.py` | Hook de `h · v`, breakpoint a los `k` tokens, barra en la terminal |
| `run_spike.py` | Smoke test y los 4 brazos en Hugging Face |
| `test_spike.py` | Proyección, Householder, control, breakpoint y round-trip |

`alpha=1` borra la componente (`v^T W' = 0`). `alpha=2` es el reflejo de Householder (`v^T W' = -v^T W`) y es el que va el domingo. En `down_proj` el vector vive en la salida (2048): el edit es por izquierda. Si la matriz es cuadrada y no se pasa `side`, también es por izquierda.
