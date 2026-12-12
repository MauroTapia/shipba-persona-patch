# RFC-01 · Option A · gdb para LLMs

Breakpoint en vivo sobre el residual stream y un parche de rango 1 que se hornea con una tecla. Domingo 13/12/2026, build 9:00–18:00, pitches 18:30–20:00. Equipo Rewind: Christian Rojas (dirección, hook, parche) y Mauro Tapia (eval, CLI, tabla, demo).

Estado del producto: [ADR-002](../brain/02-producto/decisiones/ADR-002-gdb-llm.md) (propuesto). El escáner del [ADR-001](../brain/02-producto/decisiones/ADR-001-producto.md) sigue escrito y no se borra. Este RFC es el plan que se ejecuta si a las 9:00 confirmamos Option A.

Términos de [residual stream](../brain/04-conceptos/glosario.md#el-modelo-por-dentro), [proyección](../brain/04-conceptos/glosario.md#el-modelo-por-dentro), [hook](../brain/04-conceptos/glosario.md#intervenciones) y [parche de rango 1](../brain/04-conceptos/glosario.md#intervenciones): ver el glosario. Acá solo se agrega lo que el glosario todavía no tiene, que es el reflejo (`alpha=2`) contra la ablación (`alpha=1`).

El spike que ya corre está en [`spikes/option-a-gdb-patcher/`](../spikes/option-a-gdb-patcher/README.md).

## 1. Problema, y por qué le gana a un arnés

En `Qwen/Qwen3-1.7B`, decoding **greedy**, la medición que ya contrastamos (UCSD, noviembre 2026) dice esto:

| Condición | Accuracy | Loops | Tokens promedio |
| --- | ---: | ---: | ---: |
| Base, greedy | 56,1% | 25,1% | 16202 |
| Arnés `thinking=off` | 29,7% | — | — |
| Parche rango 1, capas 15–18 | 57,8% | 4,3% | 11021 |

El arnés le saca **26,4 puntos** a la base (56,1 → 29,7). El parche deja la accuracy en **57,8%** y baja los loops de **25,1% a 4,3%**, con el promedio de tokens de 16202 a 11021.

Esa tabla es la medición de noviembre. El domingo se reproduce en el prompt de la demo y en el slice que entre en la T4. Lo que no se llegue a re-correr no se presenta como corrida de ese día.

La ficha de Hugging Face del modelo ya avisa que el greedy se degrada y entra en repeticiones eternas, y recomienda no usarlo. Lo usamos igual, a propósito: el bug queda determinístico y la tabla no depende de un sampler. Subir la temperatura es otro arnés. No tenemos, en esta medición, un cabeza a cabeza contra sampling. No lo vamos a inventar en el pitch.

### La fórmula

`down_proj` de Qwen3-1.7B es `nn.Linear(6144, 2048)` sin bias. El peso es `(2048, 6144)`. El [residual stream](../brain/04-conceptos/glosario.md#el-modelo-por-dentro) es la salida, así que `v` vive en `R^2048` y el edit es por **izquierda**:

```text
v unitario,  ||v||_2 = 1
W' = (I - alpha * v v^T) W = W - alpha * v (v^T W)
```

- `alpha = 1` es la ablación del glosario: `v^T W' = 0`. Borra la componente.
- `alpha = 2` es el reflejo de Householder `I - s v^T` con `s = 2v`: `v^T W' = -v^T W`. Da vuelta la componente y deja quieta toda dirección ortogonal a `v`. Además `||W'||_F = ||W||_F`, porque el reflector es una isometría.

La medición de noviembre usa el reflejo, 32 pares para estimar `v`, en `down_proj` de las capas **15, 16, 17 y 18** (el modelo tiene 28). El domingo se hornea `alpha=2`. El spike testea los dos alphas.

`v` sale de la diferencia de medias: activaciones en el loop menos activaciones en generaciones limpias, normalizada. 32 pares es el protocolo de la tabla. Para la demo alcanza con los pares que separen el prompt héroe; si el coseno entre capas es alto, se puede hornear el mismo `v` en las cuatro.

El control científico no es "otro `v` cualquiera". Es un `r` unitario con `r · v = 0`, y el update escalado para que

```text
||W'_rand - W||_F = ||W'_patch - W||_F
```

Misma patada en norma de Frobenius, eje equivocado. Si el loop vuelve, el mérito es la dirección.

Lo que afirmamos del mecanismo es chico y defendible: los writers de `down_proj` dejan de empujar el residual a lo largo de `v` y pasan a empujarlo al revés; el subespacio ortogonal no se toca. El 57,8% contra el 56,1% es la medición, no una teoría de que el modelo "entiende más".

El artefacto guarda `v`, `alpha`, el nombre de capa y metadata. No guarda `W`. Cuatro vectores de 2048 en fp32 son ~32 KB.

### Por qué no `Qwen3.5-0.8B`

[arXiv:2612.05890](https://arxiv.org/abs/2612.05890) (3 dic 2026), MATH-500, cuatro celdas prerregistradas:

| Condición | Accuracy | Tokens promedio |
| --- | ---: | ---: |
| Sin editar, thinking on | 7,8% | 30908 |
| Editado, thinking on | 51,2% | 21671 |
| Sin editar, thinking off | 43,4% | 3702 |
| Editado, thinking off | 45,0% | 3736 |

`thinking=off` en el modelo sin editar recupera el **82%** de la brecha entre 7,8% y 51,2% (llega a 43,4%). Y lo hace con **5,9× menos tokens** que el editado con thinking prendido (3702 contra 21671). En ese modelo el arnés gana. Si lo ponemos de héroe, la primera pregunta del jurado es "apagás el pensamiento" y tiene razón. Queda como fila honesta en el apéndice, no en el escenario.

### Otras mediciones de 2026 que ya miramos

No son el camino del domingo. Están para no apoyar la demo en un solo paper.

- **`google/gemma-4-E2B-it`** (E2B, abril 2026; lo tenemos anotado como ~2,3B efectivos). [arXiv:2606.13705](https://arxiv.org/abs/2606.13705), *When Can One Neuron Fix Repetition Loops in LLMs?* En prompts de enumeración los loops llegan a 87,5% (7/8). Invertir el signo de una neurona MLP (`L10:3513`, `alpha=-1`) lleva los fallos medidos a 0/128, sin entrenamiento. El edit que publican afina esa inversión a `-0,8` y amplifica una neurona de L12, porque la inversión sola movía más los benchmarks (cola de unos −2,6 pp). Es otro bug (listas) y otro edit (una columna). No lo reimplementamos el domingo.
- **`Qwen3.5-2B`**, [weight-surgeon](https://github.com/ashishshroti14/weight-surgeon). Edición quirúrgica de **0,0118%** de los parámetros: 64 columnas de `mlp.down_proj` en las capas Full-Attn **[15, 19]**. MATH-500 de **42,4% a 71,6%** bajo el sampler oficial de thinking, sin gradiente. No es el Householder denso de este RFC. No es un pivote de las 13:00.

## 2. Demo de 2 minutos

Un prompt de matemática donde el loop aparece temprano (cerca de los 200 tokens) y `thinking=off` saca la respuesta **mal**. El prompt se elige entre las 10:30 y las 13:00. El default del spike ("17 red marbles…") es cableado, no es el héroe.

Guion:

1. **0:00–0:20.** El modelo se queda repitiendo y quema tokens. La ficha del vendor ya lo dice para el greedy.
2. **0:20–0:50.** Arranca la generación. Una barra de `h · v` sube token a token. Cuando la proyección se queda `k` tokens por encima del umbral, **breakpoint**: la generación se pausa. Parece un `gdb`.
3. **0:50–1:10.** Una tecla (`p`) hornea `W' = W - 2 v v^T W` en las cuatro `down_proj`. Cero entrenamiento. Se guarda el artefacto. La generación sigue y `math_verify` pasa.
4. **1:10–1:50.** Tabla de 4 brazos, greedy, mismo prompt, pesos limpios en cada brazo:
   1. **Base.** Loopea o pega el tope de tokens. `math_verify` FAIL.
   2. **Arnés.** `thinking=off` (o corte por n-grama). En el héroe, `math_verify` FAIL.
   3. **Parche rango 1.** `math_verify` PASS. El loop no vuelve.
   4. **Dirección aleatoria**, misma `||ΔW||_F`, ortogonal a `v`. El loop vuelve. FAIL.
5. **1:50–2:00.** Una fila donde el arnés gana: un ítem corto que no loopea, o la celda del 0.8B. Se muestra. No se esconde.

Teclas: `p` hornea, `c` sigue sin hornear, otra tecla corta. Sin `--interactive`, el smoke test aprieta `p` solo.

El grader es determinístico: el último número de la completion contra el gold, o el paquete `math-verify` con `--verifier library`. Cero juez LLM. Al lado, el contador de tokens generados.

El smoke test sintético (`--mode synthetic`) muestra el mismo guion en un MLP de juguete, sin descarga. Su PASS no es un accuracy de Qwen. Está etiquetado en la salida.

## 3. Jurado

Ninguno se presenta como especialista en ML. La demo se lee en 30 segundos. Traducciones del [glosario de jurado](../brain/06-pitch/jurado.md) siguen valiendo; este pitch no usa la palabra "personalidad".

| Quién | Qué tiene que ver en los 2 minutos |
| --- | --- |
| Marcos Nils | Un breakpoint de verdad, una tecla, y el arnés al lado como lo que es: un flag. El parche es un write en `down_proj` que se puede diffear. |
| Nico Bevacqua | Cuatro filas. `math_verify` y tokens. Ningún modelo puntuando a otro modelo. |
| Fede Molina | Un bug de producto: el loop quema tokens (16202 → 11021 en el promedio de noviembre, loops 25,1% → 4,3%). El flag que "lo arregla" le saca 26,4 puntos. El archivo del parche pesa decenas de KB y no se entrena. |
| Gonto y Gadi | Una persona aprieta la tecla en vivo. No hay slide de mercado. |
| Fefo Miras | El control con la misma norma de Frobenius, y la fila en la que el arnés gana (el 0.8B, y cualquier ítem del slice donde pase lo mismo). |

No hay framing de safety ni de "el modelo se vuelve peligroso". El bug es un loop que sale caro y un flag que rompe la cuenta.

## 4. Arquitectura

```text
prompt
  → greedy (use_cache, prefill de nuevo si hubo breakpoint)
  → hook en la salida de la capa (residual): proj = (h @ v).item()
  → barra
  → si proj >= umbral durante k tokens: pausa
       p → bake down_proj de las capas pedidas → se tira la KV cache → sigue
4 brazos desde los pesos originales
  → math_verify + tokens
  → tabla y, si hace falta, JSON
```

| Pieza | Archivo | Dueño |
| --- | --- | --- |
| Dirección, reflejo, control, artefacto | `spikes/option-a-gdb-patcher/math_patch.py` | Christian |
| Hook, breakpoint, barra | `spikes/option-a-gdb-patcher/gdb_hook.py` | Christian |
| 4 brazos, greedy, JSON | `spikes/option-a-gdb-patcher/run_spike.py` | Mauro |
| Prompt héroe, gold, slice | se elige el domingo, no está hardcodeado | Mauro |
| Umbral y `k` de la pausa | flag `--threshold` / `--k` | Christian |

El hook **no** edita activaciones. Mira el residual a la salida del bloque. El parche escribe `down_proj.weight`. En Qwen3 el bloque es `model.model.layers[i]` y el peso es `model.layers.{i}.mlp.down_proj` (shape `(2048, 6144)` → lado izquierdo).

El medidor cuenta forwards: el prefill del prompt es la primera barra, después una por token nuevo. Si el breakpoint dispara, se descarta la KV cache (estaba calculada con los pesos viejos) y se prefillea de nuevo.

### Contratos

Artefacto `shipba.rank1_patch.v1`, `.pt` o `.safetensors`:

- `alpha`: float. El domingo, 2.
- `directions`: nombre de capa → vector unitario. Nombre esperado: `model.layers.15.mlp.down_proj` (y 16, 17, 18).
- `metadata`: JSON. Modelo, `side=left`, cantidad de pares. No es el campo que se hornea: manda `alpha`.

Si el archivo trae un solo vector, el spike lo copia a todas las capas pedidas y lo dice en voz alta.

Reporte (`--json`):

```json
{
  "model": "Qwen/Qwen3-1.7B",
  "layers": [15, 16, 17, 18],
  "alpha": 2.0,
  "prompt": "...",
  "gold": "...",
  "arms": [
    {"arm": "base", "math_verify": false, "tokens": 512, "breakpoint": 187}
  ]
}
```

## 5. Domingo, hora por hora

Confirmación de 5 minutos a las 9:00: este RFC, o se vuelve al escáner. El default de esta carpeta es Option A.

| Hora | Christian | Mauro |
| --- | --- | --- |
| 9:00–9:20 | `unittest` y `--mode synthetic` en la Mac. Si no dice `synthetic: OK`, no se toca la GPU. | Abrir la T4 (Kaggle o Modal). `pip install transformers safetensors`. Sin commitear tokens. |
| 9:20–10:30 | Confirmar `down_proj` `(2048, 6144)` y que el edit es por izquierda. Hook en una capa, 30 tokens, imprimir `h · v`. | Bajar `Qwen/Qwen3-1.7B`. Un greedy corto. Anotar tokens/s. fp16 en T4, fp32 en MPS. |
| 10:30–12:00 | Log de `h · v` en las capas 15–18. Elegir la capa del medidor (default: la 15, o la primera donde la proyección trepa). | 8–12 problemas con gold. Base greedy. Marcar cuáles loopean y en cuáles `thinking=off` falla `math_verify`. Elegir **el** prompt: loop cerca del token ~200, arnés equivocado. |
| 12:00–13:00 | `v` por capa con `compute_direction` (spans de loop contra trazas cortas correctas). Bake `alpha=2` en 15–18. Guardar el artefacto. | Tabla cruda de 4 brazos en ese prompt: tokens + `math_verify` + control aleatorio. `--json`. |
| **13:00** | **Go/no-go, los dos.** Criterio abajo. | |
| 13:00–15:00 | Calibrar umbral y `k` para que la pausa se vea y caiga temprano. Ensayo de la tecla. | CLI no interactivo de los 4 brazos, mismo greedy, contador de tokens. Cero juez. |
| 15:00–16:30 | Correr el parche en el slice que entre. Anotar cada ítem donde el arnés gana. | Esa fila va a la slide. Si el slice es chico, se dice que es chico. |
| 16:30–17:30 | Dos ensayos del breakpoint en vivo. | Video de respaldo apenas la demo anda, no al final. Slide con las 4 filas y la fila incómoda. |
| 17:30–18:00 | Freeze. No más alphas ni capas. | Freeze del guion de 2 minutos. Comandos en una tarjeta. |
| 18:30–20:00 | Preguntas de la fórmula y del control. | Pitch y la tabla. |

### Go / no-go de las 13:00

**Go** si se cumplen las tres:

1. El smoke test sigue en verde.
2. En el prompt héroe, la base loopea o pega el tope, y `thinking=off` falla `math_verify`.
3. El parche pasa `math_verify` en ese prompt, `h · v` baja, y el control aleatorio devuelve el loop.

**No-go** si falla la 3:

- No se inventa un efecto ni se cambia el umbral hasta que "quede lindo".
- No se pasa a `Qwen3.5-0.8B`.
- La demo en vivo pasa a ser el gdb sintético (breakpoint, tecla, 4 brazos, norma de Frobenius). La tabla de noviembre se muestra con la etiqueta "medida en noviembre, no re-corrida hoy".
- Gemma y el 2B de weight-surgeon se mencionan como contexto, no como segunda implementación.
- 13:30 es el último momento para cambiar el **prompt**, no la arquitectura.

## 6. Qué no entra

- Parches que saquen el refusal. El edit de este RFC es el loop de repetición en matemática.
- Juez LLM, AUROC de personalidad, MMLU del RFC viejo. Acá la capacidad es `math_verify` y los tokens.
- Entrenar el domingo.
- Presentar el PASS del smoke test como accuracy de un modelo.
- Slide de mercado, de TAM o de "MVP".
- Esconder la fila en la que un flag le gana al parche.
