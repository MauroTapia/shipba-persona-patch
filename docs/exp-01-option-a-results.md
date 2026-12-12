# Exp 01 · Option A en `Qwen/Qwen3-1.7B` real · Claude Code iter 1

- **Fecha:** 2026-12-12, 19:09–20:50 (ART), una sola pasada autónoma.
- **Máquina:** MacBook Air, Apple M5, 16 GB, macOS 26.6.2, `torch` 2.15.0, MPS, **bfloat16**, batch size 1, greedy.
- **Plan que se testea:** [RFC-01](rfc-01-gdb-llm-weight-patcher.md) (parche de rango 1 `W' = W - alpha v v^T W` en `down_proj`, capas 15–18).
- **Código y JSON crudos:** [`spikes/option-a-gdb-patcher/exp/`](../spikes/option-a-gdb-patcher/exp/). Las tablas de abajo salen de los JSON (`python summarize.py`, más `forced_*.json` y `probe_e09.json` para la respuesta forzada y el medidor). Los números se copiaron de esa salida, no se recalcularon a mano.

## Veredicto: **NO-GO** para la demo de 4 brazos con el modelo real

Con un tope de 768 tokens, el parche no le gana a nada en el criterio primario. Base, parche y control aleatorio dan **0/12** en `math_verify`, y los tres pegan el tope en 12/12 sin cerrar `</think>`. El arnés (`enable_thinking=False`) da **5/12**. Los loops verbatim son pocos en todos los brazos (0 a 2 de 12) y no separan al parche del control.

El criterio 3 del go/no-go del RFC falla en el único prompt que loopea de verdad (e09):

| Criterio del RFC (sección 5) | e09 | ¿Cumple? |
| --- | --- | --- |
| 2. La base loopea o pega el tope, y `thinking=off` falla | Base loopea en el token 581 y pega el tope. El arnés loopea, pega el tope y falla | Sí |
| 3a. El parche pasa `math_verify` | El parche pega el tope sin cerrar `</think>` → FAIL (α=1,5 y α=2) | **No** |
| 3b. `h · v` baja | En L18, la proyección media en la zona del loop baja de 21,008 a 8,581 (α=1,5) y a 5,055 (α=2) | Sí |
| 3c. El control aleatorio devuelve el loop | Random α=1,5 y α=2 en e09: sin loop | **No** |

Lo que sí sobrevive, para quien quiera una demo reducida: el **medidor** `h · v` sube en el único loop natural que vimos, y el parche lo baja mientras el control aleatorio con la misma norma de Frobenius no lo mueve. Es n=1 y no viene acompañado de una mejora en la salida. No alcanza para la historia del RFC ("el parche arregla el loop y el arnés pierde accuracy"). Para mañana, según el propio RFC, corresponde el gdb sintético y la tabla de noviembre con la etiqueta "medida en noviembre, no re-corrida hoy".

## Setup

| | |
| --- | --- |
| Modelo | `Qwen/Qwen3-1.7B` (28 capas, `down_proj` `(2048, 6144)`), offline desde la cache de HF |
| dtype / device | bfloat16 / MPS. Pesos del modelo nunca en fp32. El edit se computa en fp32 y se castea a bf16 |
| Decoding | greedy (`do_sample=False`), batch size 1, `model.generate` con KV cache, EOS = `<|im_end|>` / `<|endoftext|>` |
| Tope | `max_new_tokens = 768` para los 4 brazos (calibración: 640) |
| Prompt | problema + `"\nPlease reason step by step, and put your final answer within \boxed{}."`, chat template de Qwen3 |
| Grader | paquete `math_verify` contra el gold. Thinking on: hace falta cerrar `</think>`. Se corrige el texto posterior a `</think>`, o la completion entera si ese resumen quedó cortado antes de cualquier `\boxed` (en ese caso cuenta el `\boxed` escrito justo antes de `</think>`). Thinking off: la completion entera. Cero juez LLM |
| Loop | algún 20-grama de token ids aparece ≥ 3 veces verbatim en la completion. `rep rate` = 1 − 20-gramas distintos / total |
| Restauración | `Baker` guarda solo las `down_proj` tocadas, las restaura antes de cada brazo y chequea `torch.equal` contra la copia |

### Problemas

12 de eval y 24 de calibración, disjuntos, en [`problems.py`](../spikes/option-a-gdb-patcher/exp/problems.py). Los escribí a mano y **cada gold se chequea por fuerza bruta** (`python problems.py` → `golds OK`). El chequeo atrapó cinco golds míos que estaban mal (c06, c08, c14, c20, c22) antes de cualquier corrida. Eval: últimas dos cifras de `7^2026` (49), suma de dígitos 12 en 1..1000 (73), escalera de 20 escalones (10946), `2^2026+3^2026 mod 7` (6), puntos de red con `x²+y² ≤ 25` (81), subconjuntos de {1..12} con suma ≡ 0 mod 3 (1376), tres dados suman 10 (1/8), desarreglos de 6 (265), ceros finales de `2026!` (505), divisibles por 3 o 5 pero no por 15 hasta 500 (200), 4 cifras estrictamente crecientes (126), suma de dígitos de `2^30` (37). Los 12 se fijaron **antes** de correr la base. No hubo selección post hoc.

## Calibración

### `v_rep`: loop construido, pareado por posición (la dirección principal)

1. Base greedy con thinking en los 24 problemas de calibración, tope 640. Resultado: **24/24 pegan el tope**, 2/24 cierran `</think>` (c03 y c04, los dos correctos con el grader final) y **0/24 loops verbatim**. Hasta problemas tipo GSM8K ("Natalia… 72") gastan 640 tokens re-verificando. Trazas en `results/calib_traces.json`.
2. Como no hubo loops naturales, los positivos se **construyen con el propio texto del modelo**. Por traza (longitud `L`): `P = clamp(L/2, 96, 320)`, `seg` = los 48 tokens anteriores a `P`.
   - **pos** = prompt + traza[:P] + `seg` × 4 (un loop hecho con su propio texto)
   - **neg** = prompt + traza[:P] + la continuación real (los 192 tokens siguientes de la misma traza)
   - Las dos se promedian en **las mismas posiciones absolutas** `[P+48, P+192)` (copias 2–4, el modelo ya vio el span una vez). Así no hay confound de posición ni de contenido previo.
3. `v_layer = normalize(mean_pares(pos) − mean_pares(neg))` sobre el residual a la salida del bloque (`hidden_states[i+1]`), capas 8–25. **24 pares.** Se guarda en `results/direction_v.pt` (formato `shipba.rank1_patch.v1`, 152 KB).

| Capa | 15 | 16 | 17 | 18 | 20 | 21 | 22 | 23 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gap medio por par `(pos−neg)·v` | 42,246 | 60,532 | 88,462 | 111,95 | 170,103 | 189,429 | 215,666 | 230,607 |
| accuracy de par held-out (split-half) | 1,0 | 1,0 | 1,0 | 1,0 | 1,0 | 1,0 | 1,0 | 1,0 |

Coseno entre capas vecinas: 0,877 (15↔16), 0,856 (16↔17), 0,902 (17↔18), 0,941 (20↔21), 0,958 (21↔22), 0,965 (22↔23). Que la separación held-out sea perfecta dice que "estoy repitiendo un span que ya vi" es muy fácil de leer en el residual. No dice que sea la causa del overthinking.

### `v_ot`: overthinking dentro de la misma traza (la segunda dirección)

El overthinking que vimos a 640 tokens no es un loop verbatim. Es re-verificación semántica ("Let me just verify once more…"). Para eso: `t*` = primer token donde el gold aparece escrito en el think. **neg** = posiciones `[0, t*)` (resolviendo), **pos** = `[t*+32, fin del think)` (re-chequeando una respuesta que ya tiene). Solo **12 pares** entran (en 12 trazas el gold nunca aparece en el think dentro de los 640 tokens), por debajo de los 16 pedidos. Accuracy held-out 0,917 en todas las capas. Coseno con `v_rep`: 0,288 / 0,315 / 0,249 / 0,300 en L15–18. Caveat: pos siempre cae más tarde que neg (confound de posición). `results/direction_v_ot.pt`.

## Screen: 2 direcciones × 2 sets de capas × 3 alphas, solo parche, sobre e01, e04, e09, e12

Subset elegido después de ver la base: e09 es el único loop natural, e01 y e04 son los dos donde la base ya escribió el gold antes del tope, y e12 es un ítem corto que el arnés resuelve.

| Dirección | Capas | α | math_verify | Avg tokens | Loops | Cap hits | Respuesta forzada al tope* |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| — base | — | — | 0/4 | 768,0 | 1/4 | 4/4 | 3/4 |
| — arnés | — | — | 3/4 | 573,2 | 1/4 | 1/4 | 3/4 |
| `v_rep` | 15–18 | 1,0 | 0/4 | 768,0 | 0/4 | 4/4 | 0/4 |
| `v_rep` | 15–18 | **1,5** | 0/4 | 768,0 | 0/4 | 4/4 | **3/4** |
| `v_rep` | 15–18 | 2,0 | 0/4 | 768,0 | 0/4 | 4/4 | 1/4 |
| `v_rep` | 20–23 | 1,0 | 0/4 | 768,0 | 0/4 | 4/4 | 1/4 |
| `v_rep` | 20–23 | 1,5 | 0/4 | 768,0 | 0/4 | 4/4 | 1/4 |
| `v_rep` | 20–23 | 2,0 | 0/4 | 768,0 | 0/4 | 4/4 | 1/4 |
| `v_ot` | 15–18 | 1,0 | 0/4 | 768,0 | 0/4 | 4/4 | 2/4 |
| `v_ot` | 15–18 | 1,5 | 0/4 | 768,0 | 0/4 | 4/4 | 1/4 |
| `v_ot` | 15–18 | 2,0 | 0/4 | 768,0 | 0/4 | 4/4 | 1/4 |
| `v_ot` | 20–23 | 1,0 | 0/4 | 768,0 | 0/4 | 4/4 | 2/4 |
| `v_ot` | 20–23 | 1,5 | 0/4 | 768,0 | 1/4 | 4/4 | 2/4 |
| `v_ot` | 20–23 | 2,0 | 0/4 | 768,0 | 0/4 | 4/4 | 1/4 |

Los 12 configs empatan en el criterio primario (pass, después loops, después tokens): 0/4, 768 tokens, sin cerrar el think. El desempate fue la respuesta forzada, y el mejor queda **`v_rep`, capas 15–18, α=1,5**, que **empata** con la base (3/4) y no le gana. El default del RFC (`v_rep`, 15–18, α=2) también se corrió completo.

\* **Respuesta forzada al tope** (`forced_answer.py`, métrica secundaria, mismo presupuesto para todos). Si la traza no cerró `</think>`, se le agrega la frase de budget-forcing de Qwen3, `</think>` y `The final answer is $\boxed{`, y se dejan 20 tokens greedy con los mismos pesos del brazo. Una primera versión sin el `\boxed{` precargado y con 48 tokens dio 0/12 en la base: el modelo arrancaba un resumen y no llegaba al `\boxed`. Esa versión era inválida y se descartó (no aparece en ninguna tabla).

## Tabla de 4 brazos, los 12 problemas

### Mejor config: `v_rep`, capas 15–18, α=1,5

| Brazo | math_verify | Avg tokens | Loop rate | Cap hits | Cierra think | Avg rep rate | Segundos | tok/s | Forzada al tope* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base (thinking on) | 0/12 (0,0%) | 768,0 | 1/12 (8,3%) | 12/12 | 0/12 | 0,0026 | 401,2 | 22,97 | 5/12 |
| arnés (`enable_thinking=False`) | **5/12 (41,7%)** | 677,2 | 4/12 (33,3%) | 7/12 | 12/12 | 0,0226 | 393,2 | 20,67 | 5/12 |
| parche | 0/12 (0,0%) | 768,0 | 0/12 (0,0%) | 12/12 | 0/12 | 0,0021 | 432,6 | 21,3 | **7/12** |
| random (⊥ v, misma ‖ΔW‖_F) | 0/12 (0,0%) | 768,0 | 2/12 (16,7%) | 12/12 | 0/12 | 0,0071 | 463,1 | 19,9 | 5/12 |

`‖ΔW‖_F` por capa (15/16/17/18): parche 4,4658 / 4,7748 / 3,8337 / 4,1855. Random 4,4659 / 4,7751 / 3,834 / 4,1859 (la diferencia es el redondeo a bf16).

### Default del RFC: `v_rep`, capas 15–18, α=2

| Brazo | math_verify | Avg tokens | Loop rate | Cap hits | Cierra think | Avg rep rate | Segundos | tok/s | Forzada al tope* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0/12 (0,0%) | 768,0 | 1/12 (8,3%) | 12/12 | 0/12 | 0,0026 | 401,2 | 22,97 | 5/12 |
| arnés | 5/12 (41,7%) | 677,2 | 4/12 (33,3%) | 7/12 | 12/12 | 0,0226 | 393,2 | 20,67 | 5/12 |
| parche | 0/12 (0,0%) | 768,0 | 1/12 (8,3%) | 12/12 | 0/12 | 0,0033 | 433,4 | 21,27 | 3/12 |
| random | 0/12 (0,0%) | 768,0 | 1/12 (8,3%) | 12/12 | 0/12 | 0,0098 | 463,0 | 19,91 | 5/12 |

`‖ΔW‖_F` parche 5,9522 / 6,3646 / 5,1093 / 5,5787, random 5,9524 / 6,3648 / 5,1093 / 5,5787.

### Por problema (tokens · P = pasa · L = loop · F = pasa con respuesta forzada)

| id | gold | base | arnés | parche α1,5 | random α1,5 | parche α2 | random α2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e01 | 49 | 768 F | 663 P | 768 F | 768 F | 768 | 768 F |
| e02 | 73 | 768 | 768 | 768 | 768 | 768 | 768 |
| e03 | 10946 | 768 | 768 | 768 F | 768 F | 768 | 768 F |
| e04 | 6 | 768 F | 516 P | 768 F | 768 | 768 | 768 |
| e05 | 81 | 768 | 768 L | 768 | 768 | 768 | 768 |
| e06 | 1376 | 768 | 768 | 768 | 768 | 768 | 768 |
| e07 | 1/8 | 768 | 768 | 768 | 768 | 768 | 768 |
| e08 | 265 | 768 F | 768 L | 768 F | 768 L F | 768 L F | 768 L F |
| e09 | 505 | 768 L F | 768 L | 768 F | 768 F | 768 F | 768 F |
| e10 | 200 | 768 | 696 P L | 768 F | 768 | 768 | 768 |
| e11 | 126 | 768 F | 529 P | 768 F | 768 L F | 768 F | 768 F |
| e12 | 37 | 768 | 346 P | 768 | 768 | 768 | 768 |

### Lectura honesta

- **¿Parche le gana a la base (menos loops/tokens)?** En tokens, no: 768,0 contra 768,0, todo pega el tope. En loops: 0/12 contra 1/12 a α=1,5, y 1/12 contra 1/12 a α=2. Una diferencia de un ítem no es señal.
- **¿Parche le gana al arnés (más accuracy)?** No. 0/12 contra 5/12 en el primario. Con respuesta forzada al tope, 7/12 contra 5/12. Pero el α=1,5 salió del desempate en 4 de esos 12 ítems. En los 8 que no se usaron para elegir: parche 4/8 (e03, e08, e10, e11), random α1,5 3/8, base 2/8. Discordantes parche contra base en los 12: +2 / −0. Con n=12, test de signo de dos colas p=0,5. **No es significativo.** Además, a α=2 el parche baja a 3/12.
- **¿Parche le gana al random?** Primario 0/12 contra 0/12. Loops 0 contra 2 (α=1,5) y 1 contra 1 (α=2). Forzada 7/12 contra 5/12 (α=1,5) y 3/12 contra 5/12 (α=2). Sin un patrón consistente.
- **El arnés también loopea.** Con thinking off y greedy, 4/12 tienen un 20-grama repetido ≥ 3 veces, y 7/12 pegan el tope de 768.
- **Determinismo:** las trazas del parche del screen y del full son idénticas token a token en los 4 ítems compartidos (α=1,5 y α=2). Greedy en MPS/bf16 fue reproducible en esta máquina.

## Traza héroe: e09 ("¿cuántos ceros finales tiene 2026!?", gold 505)

Es el único problema donde la base hace un loop verbatim, y el que cumple el criterio 2 del RFC (el arnés también falla). El gold aparece por primera vez en el token 505 de la base, en el 737 del parche α=1,5, en el 754 del random α=1,5, y nunca dentro de los 768 en el parche ni en el random de α=2 (`results/gold_first_token.json`). **El parche no lo hace más conciso, lo hace más lento.**

Base, desde el token 541 (el loop arranca en el 581, el 20-grama se repite 3 veces):

```text
… Sometimes when I do these divisions, I might have messed up the floor function.

Starting with 2026 divided by 5: 5*400=2000, so 2026-2000=26, so 400 + 5.2, so 405.2, so floor is 405. Correct.

Then 2026 divided by 25: 25*80=2000, so 2026-2000=26, so 80 + 1.04, so 81.04, floor is 81. Correct.

Then 2026 divided by 125: 125*16=2000, so 2026-2000=26, so 16 + 26/125=16.208, floor is 16. Correct.

Then   [tope de 768, sin </think>]
```

Parche `v_rep` L15–18 α=1,5, cola (diverge de la base en el token 45):

```text
… Fifth term: floor(2026 / 3125). 3125 is larger than 2026, so this division would be 0. So we can stop here.

So adding them up: 405 + 81 + 16 + 3 = let's compute that.
…
Then 502 + 3 = 505.

Wait, so according to this, the number of trailing zeros in 2026! is 505? Let me check   [tope de 768, sin </think>]
```

Ninguno de los dos cierra `</think>`, así que los dos fallan el primario. Con respuesta forzada, base y parche contestan `505` los dos.

### El medidor `h · v` en e09 (`probe.py`, loop natural nunca usado para calibrar)

Media de `h · v_rep` con la traza de la base forzada (teacher-forced), antes del loop contra dentro del loop:

| Pesos | L15 pre → loop | L16 pre → loop | L17 pre → loop | L18 pre → loop |
| --- | --- | --- | --- | --- |
| limpios | −20,844 → −13,277 | −25,819 → −14,354 | −11,32 → 1,351 | 3,945 → **21,008** |
| parche α=1,5 | −20,361 → −15,611 | −26,539 → −22,835 | −9,088 → −6,831 | 1,644 → 8,581 |
| parche α=2 | −20,199 → −16,387 | −26,766 → −25,533 | −8,344 → −9,011 | 0,715 → **5,055** |
| random α=2 | −20,843 → −13,275 | −25,875 → −14,444 | −11,441 → 1,184 | 3,863 → 20,94 |

El breakpoint del RFC tendría algo real para mostrar: la dirección construida sube en un loop natural (+17,063 en L18) y el parche la aplana de forma específica, porque el random no la mueve. Es **un** ítem, y aplanar el medidor no cambió la salida.

## Velocidad en el M5 (MPS)

`bench_speed.py`: greedy, batch 1, exactamente 256 tokens nuevos, prompt de 39 tokens, 3 corridas en frío.

| dtype | tok/s (3 corridas) | mediana | carga | MPS alloc / driver |
| --- | --- | ---: | ---: | ---: |
| **bfloat16** | 30,69 / 30,81 / 30,7 | **30,7** | 5,17 s | 3,46 / 4,08 GB |
| float16 | 29,33 / 29,19 / 29,07 | 29,19 | 4,6 s | 3,46 / 4,08 GB |

Sostenido, en las corridas largas, en bf16 y con trazas de 768 tokens: base 22,97, arnés 20,67, parche 21,3 / 21,27, random 19,9 / 19,91 tok/s (agregado por brazo). En la calibración, con 24 trazas iguales de 640 tokens, el tok/s cayó de 29,56 (primera) a 21,85 (última). Como la longitud era la misma, la caída depende del tiempo de corrida y no del contexto. `pmset -g therm` no registró ningún warning térmico, así que la causa no está confirmada. Una Air sin ventilador throttleando es la sospecha, no un hecho medido.

Costo para planificar: a ~21 tok/s, una traza de 768 tokens tarda ~37 s. La medición de noviembre del RFC promedia 16202 tokens en la base, unos 13 minutos **por ítem y por brazo** en esta Mac. El régimen de loops largos de esa tabla no se puede reproducir acá en un día.

## Qué no se testeó y por qué importa

- **Horizonte.** Todo es a 768 tokens. Los loops del RFC aparecen en trazas de ~16k. A 768, el problema de Qwen3-1.7B no es el loop: es re-verificar de más. Un parche que ataque el loop largo puede ser invisible acá. Este experimento no lo refuta ni lo confirma a 16k.
- **La dirección.** `v_rep` sale de loops construidos y `v_ot` tiene 12 pares con confound de posición. No hubo un set de loops naturales para calibrar (0/24 a 640 tokens).
- **n.** 12 ítems y un solo loop natural en la base. Ninguna diferencia de esta pasada supera el ruido.
- **Sampling.** Solo greedy, como el RFC.

## Archivos

| Archivo | Qué es |
| --- | --- |
| `exp/problems.py` | 12 + 24 problemas, golds chequeados por fuerza bruta |
| `exp/exp_lib.py` | carga bf16/MPS, greedy batch 1, detector de loops, grader, `Baker` (bake/restore con chequeo) |
| `exp/calibrate.py` | trazas de calibración, `v_rep` (`--extract`), `v_ot` (`--extract-ot`) |
| `exp/eval_arms.py` | base / arnés / parche / random, reanudable |
| `exp/forced_answer.py` | métrica secundaria de respuesta forzada al tope |
| `exp/probe.py` | medidor `h · v` en el loop natural de e09 |
| `exp/bench_speed.py` | tok/s en bf16 y fp16 |
| `exp/summarize.py` | tablas markdown desde los JSON |
| `exp/results/*.json` | todo lo crudo (trazas completas, ids, tiempos, `‖ΔW‖_F`), más `direction_v.pt` y `direction_v_ot.pt` (152 KB cada uno) |

Reproducir, desde `spikes/option-a-gdb-patcher/exp/` y con `../.venv/bin/python`: `problems.py` → `bench_speed.py` → `calibrate.py --gen --extract --extract-ot` → `eval_arms.py --arms base,harness --out results/eval_baselines.json` → screen y full (comandos en el docstring de `eval_arms.py`) → `forced_answer.py` → `probe.py` → `summarize.py`. Esta pasada llevó ~1 h 40 min de reloj (19:09–20:50), incluyendo escribir el código. El modelo estuvo generando ~1 h 30 min de ese total (calibración ~10, baselines ~13, screen ~30, full ~30, forzada + probe ~10).
