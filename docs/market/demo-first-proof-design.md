# Primera prueba de Split-LoRA: diseño de la demo (Ship BA, 13/12/2026)

> Escrito a las ~11:00 ART. Construcción hasta las 18:00; pitch a las 18:30.
> Regla de este documento: **medido** = tiene fuente en el repo (se indica). Todo lo demás dice **ESTIMACIÓN**.
> Fuentes: `README.md`, `docs/quickstart-3node-venue.md`, `spikes/split_lora_qwen27b_gen/` (README, `results/results.json`, `results/gen_examples.md`), `split_lora/cli.py`, `split_lora/data.py`, `docs/market/slm-finetuning-latam.md`, `docs/market/judges-mapping.md`, `docs/pitch/slide-vision-mismo-corte.md` y el relevamiento de datasets de Hugging Face (`shipba-second-brain-research/dataset-findings.md`).

---

## 0. Resumen ejecutivo

- **La prueba:** líneas sucias de resumen de tarjeta o de cuenta (Argentina) → JSON estricto de 9 campos. El modelo es Qwen/Qwen3.8-27B con un LoRA entrenado **partido** entre procesos o máquinas.
- **Dataset ganador (A):** benchmark **generado por script**, con un split estricto: los comercios y los formatos de línea del test **nunca** aparecen en train. No existe un dataset público argentino con etiquetas (ver §2).
- **Tres columnas, medidas en la misma corrida:** base en frío, base con schema y few-shot (**la línea base justa**) y Split-LoRA. Las reglas para reportarlas se fijan **antes** de ver los números.
- **El adaptador sale de Kaggle 2×T4**: es el mismo camino que ya midió 0% → 90% de exact match. Lo que está en vivo en el escenario es un paso de entrenamiento partido Mac → Mac → Kaggle (o Mac → Kaggle si los 3 nodos no pasan el go/no-go).
- **El antes y el después se muestran en replay** (salidas ya generadas, con los mensajes crudos y los errores visibles). No se genera en vivo por la cadena: tarda ~1,9 s por token.
- **Fallback:** la tarea de mensajes (B), ya medida con 0% → 90% y adaptadores de 61.888.456 B por stage, más un video de la cadena grabado a las 16:15.
- **Próximo paso:** Mauro levanta el Stage 2 en Kaggle y baja los tramos a las Macs. Smoke escribe `examples/make_bank_task.py`. Después se copia el spike a `spikes/split_lora_bank_task/` y se lanza a las 12:45.

---

## 1. La primera prueba concreta: qué ve el jurado en 90 segundos

### Qué es en vivo y qué es replay (esto se dice en voz alta)

| Qué se ve | Tipo | De dónde sale |
| --- | --- | --- |
| Terminal de Stage 0 imprimiendo micro-pasos (`loss`, `fwd_ms`, `rtt_ms`, `bwd_ms`, bytes por hop) | **EN VIVO** | `split-lora train` corriendo en ese momento en la cadena del venue |
| `split-lora doctor` con la cadena completa | **EN VIVO** (se corre justo antes) | `/health` de cada stage |
| Tabla antes/después con 40 líneas de test | **REPLAY** | Salidas generadas por la corrida de Kaggle de las 12:45 (`results.json` / `gen_examples.md` de la tarea nueva) |
| Archivos del adaptador (`stage0_lora.safetensors`, `stage1_lora.safetensors`, ~62 MB cada uno) | **REAL, pre-entrenado** | Corrida de Kaggle 2×T4. No sale de la cadena del escenario |
| Video de la cadena | **GRABADO** (solo si falla lo vivo) | Grabado a las 16:15 |

El adaptador del antes/después y el del escenario **no son el mismo**. La corrida de Kaggle corta en K=32 con el formato del spike. La cadena del escenario corta en 0:21 | 21:42 | 42:64 y usa el formato del paquete. Hay que decirlo.

### Guion

| Tiempo | Pantalla | Qué se dice |
| --- | --- | --- |
| 0:00–0:12 | Tres líneas crudas de resumen (las de §2.6). | "Esto es lo que manda un banco. Queremos este JSON exacto, con un 27B propio." |
| 0:12–0:40 | **EN VIVO:** terminal de Stage 0. La cadena se arrancó ~2 min antes para que ya haya líneas. Al lado, las tres terminales: Mac de Smoke 0:21, Mac de Mauro 21:42, Kaggle 42:64. | "Ninguna de estas máquinas puede con el 27B sola. Cada una tiene un tramo de capas. Por el cable van activaciones y gradientes. Este paso está pasando ahora: [leer `rtt_ms` y `loss` de la última línea]." |
| 0:40–1:10 | **REPLAY:** tabla con columnas *mensaje crudo · base en frío · base + schema + few-shot · Split-LoRA · gold*. Fila final con los tres porcentajes de exact match. Un error real visible. | "Son comercios y formatos que el modelo nunca vio en el entrenamiento. Esta columna es la línea base justa: el modelo base con el schema y ejemplos en el prompt. Esta es la brecha real." |
| 1:10–1:25 | `ls -l` de los dos adaptadores (~62 MB cada uno) y los tiempos medidos de la corrida. | "El modelo especialista son estos dos archivos. Se entrenó partido en dos T4 gratis." |
| 1:25–1:30 | Una línea. | "Tu hardware, tu modelo." (No decir "tus datos no salen": ver §5.) |

### (a) Entrenamiento partido en vivo: 3 o 2 nodos

**Plan: 3 nodos (0:21 | 21:42 | 42:64) si pasan el go/no-go de las 13:30. Si no, 2 nodos (0:32 | 32:64).**

Por qué 3 nodos es el plan A:
- Baja la memoria de cada Mac. Medido: con 32 capas, la Mac M5 de 16 GB llegó a un pico de 9,10 GiB, entró en swap y el paso mediano fue de 62,8 s. Sin contención, el probe local (T=128) dio forward 1,9 s y backward 9,9 s. El cuello de botella fue la memoria, no el cómputo.
- Con 21 capas, la Mac de Smoke baja 5,213 GB y la de Mauro 4,498 GB (dry-run medido), contra 7,566 GB del corte 0:32. ESTIMACIÓN: pico de ~6–7 GiB por Mac, menos swap.
- Es la historia que mejor le pega a Gadi y a Marcos: MLX → MLX → CUDA.

Por qué puede no llegar:
- **Nunca corrió en hardware real.** Solo en CPU, con un modelo toy y con un Qwen3.5 chiquito.
- Suma un hop por LAN (riesgo de *client isolation* en el Wi-Fi del venue).
- No sabemos cuánta memoria tiene la Mac de Mauro. Verificarlo con `split-lora doctor` (`max_recommended_working_set_GiB`).

En el escenario **no se muestra convergencia**, solo pasos reales que corren. ESTIMACIÓN de un micro-paso con 3 nodos: 15–40 s (3 cómputos de MLX/CUDA más 2 hops; no medido). Por eso la cadena se arranca antes de subir y el jurado ve líneas que ya se imprimieron y la que llega en ese momento.

### (b) Antes/después de inferencia

- Modelo: Qwen/Qwen3.8-27B. Adaptador LoRA r=16, dos archivos (uno por stage). Medido en la tarea B: 61.888.456 B cada uno. ESTIMACIÓN: mismo tamaño en la tarea nueva (mismo r, mismas capas, mismos targets).
- Lo que se ve: la línea cruda tal cual, sin limpiar, y las salidas tal cual (incluye JSON roto y claves inventadas).
- La página de replay muestra **las 40 filas**, incluidas las que fallan. Para Nico ("evals are a lie"): el porcentaje está, pero lo que convence son las filas.

### (c) Cómo no esperar 2 minutos por generación

- **Por la cadena, no.** ~1,9 s por token Mac↔Kaggle (`slide-vision-mismo-corte.md`). Un JSON de ~85 tokens (ESTIMACIÓN) tardaría ~2,7 min.
- **Replay por defecto.** Las 3×40 generaciones se hacen dentro de la corrida de Kaggle, en proceso. Medido: ~127–130 ms por token.
- **Opcional (P2, solo si sobra tiempo después de las 14:30):** una celda de Kaggle con el modelo y el adaptador cargados que genera, en proceso, una línea elegida por el jurado. ESTIMACIÓN: ~85 tokens × 0,13 s ≈ 11 s. Requiere un modo `GEN_ONLY` en la copia de `run.py` (cargar con `load_lora` y leer prompts de un archivo). Si no está probado a las 16:30, no se usa.

---

## 2. Con qué datos lo corremos: comparativa y UN ganador

### 2.1 Datos públicos: qué hay de verdad

Según el relevamiento de Hugging Face del 13/12/2026, **no hay ningún dataset público con strings de resúmenes bancarios o de tarjetas de Argentina o LatAm con etiquetas estructuradas.** Lo más cercano:

| Dataset | Por qué no sirve como test |
| --- | --- |
| `imbustamante/spanish_bank_transactions_lite` | España, EUR, <1K filas, solo categoría. Sin licencia. |
| `imbustamante/spanish_bank_transactions_prompts` | Prompts en inglés, clasificación, España/EUR. Sin licencia. |
| `mauroibz/facturas-argentinas`, `mauroibz/facturas_argentinas_2` | Solo imágenes, sin etiquetas de texto. |
| `mitulshah/transaction-categorization` | Inglés y gated. |
| `jayjayjet/merchant-category-codes` | Solo lista de MCC. Sirve de referencia para los rubros, no como dato. |

Conclusión: el test tiene que ser **curado/generado por script**, con un split estricto. Se dice así en el pitch: "benchmark sintético con comercios y formatos que el modelo nunca vio".

### 2.2 Comparativa

| Criterio | (A) Resumen bancario/tarjeta AR → JSON | (B) Mensajes de WhatsApp → JSON (spike actual) | (C) Híbrido: resumen + comprobante → conciliación |
| --- | --- | --- | --- |
| Riesgo de no llegar a las 17:30 | **Medio.** Generador nuevo (~1 h) y copia del spike con 4 cambios. El camino de Kaggle ya corrió. | **Bajo.** Ya medido. Solo falta la línea base fuerte. | **Alto.** Dos fuentes, schema de pares y lógica de match. No entra hoy. |
| Relación con el jurado | **Alta.** Fefo (fintech, pagos) y Mathi (compliance). Es el caso de Mastercard y de Ntropy. | Media. "Agenda personal" se lee como juguete. | Alta en teoría, pero no se llega. |
| Honestidad de la comparación con modelos grandes | **Alta.** Mismo patrón que Mastercard (sin adaptador: 20,8–92,1 puntos F1 menos) y Ntropy (chico 89% vs GPT-4 96,53%). Ellos usaron otros datos: sirve de contexto, no de comparación directa. | Media. El propio spike avisa: "synthetic and the schema is easy to learn". | Alta, pero no hay referencia publicada parecida. |
| Esfuerzo para armar los datos | Medio: catálogo de comercios por rubro, ~18 formatos de línea, generador con semillas. | Nulo (`examples/make_json_task.py`). | Alto. |
| Calidad de la señal antes/después | **Alta.** Hay convenciones que un prompt no adivina: centavos, `C.02/06` → cuota 2 de 6, `4.250,00-` → ingreso, flags ordenados, nombre canónico. | Medida: 0% → 90% EM, pero contra un prompt sin schema. | Alta. |
| Riesgo de leakage | **Controlable.** Comercios y formatos separados por split, con assert en el script. | Controlado en formatos (29 vs 10 plantillas), pero comparten vocabulario y personas. | Alto (pares que se repiten). |

### 2.3 Ganador: (A), con (B) como red

Elegimos **(A) con benchmark generado por script**, por tres razones:
1. Es el espejo directo del caso en producción de Mastercard y del piloto de Ntropy en Perú. Fefo va a entender el problema en 5 segundos.
2. Tiene convenciones que el few-shot no resuelve solo. Eso hace que la línea base justa sea una pregunta abierta y no un trámite. Si la brecha se achica, lo decimos (§2.8).
3. El riesgo de ingeniería está acotado: se reusa la corrida de Kaggle que ya funcionó; solo cambian los datos y el schema.

(B) queda como fallback ya medido. A su línea base fuerte la medimos en la misma corrida de Kaggle (barato: solo generación, sin entrenar).

### 2.4 Tamaños y tiempo

| Split | n | Contenido |
| --- | --- | --- |
| train | **120** | Comercios de train × formatos de train |
| val | **20** | Comercios de train × formatos de train, con semilla distinta. Solo sirve para la loss en vivo (`--eval-data`). Nunca se reporta como resultado. |
| test | **40** | **Solo** comercios de test × **solo** formatos de test. Se usa una vez. |
| val_small | 4 | Subconjunto de val para `--eval-data` en el ensayo de la cadena |

**Tiempo de la corrida de Kaggle (2 procesos, K=32, 2 épocas = 240 micro-pasos, 60 pasos de optimizador):**

| Parte | Base | Cuenta | Resultado |
| --- | --- | --- | --- |
| Arranque (bajar y cargar NF4) | Medido: `stage0_ready_s` 742 s | — | ~12,4 min |
| Entrenamiento | Medido: micro-paso mediano 2.677 ms con T medio 100,6 | ESTIMACIÓN: T medio ~140 (prompt ~55 + target ~85 tokens) → 2.677 × 140/100,6 ≈ 3,7 s × 240 | **ESTIMACIÓN ~15 min** (~20 min con margen ×1,3) |
| Generación: 3 pasadas × 40 (frío, few-shot y LoRA) | Medido: ~127–130 ms/token | ESTIMACIÓN: 40 × ~85 tokens × 0,13 s ≈ 7,4 min por pasada | **ESTIMACIÓN ~22–25 min** (few-shot tiene más prefill) |
| Few-shot de la tarea B (20 ejemplos) | Medido: 130 ms/token | ESTIMACIÓN: 20 × ~60 × 0,13 | **ESTIMACIÓN ~3 min** |
| **Total** | | | **ESTIMACIÓN ~52–60 min.** Entra en `BUDGET_S` = 4440 s (74 min) del spike. |

Referencia medida: la corrida B (80 ejemplos, 160 micro-pasos, 2 pasadas de generación × 20) tardó 1.789,8 s de pared.

### 2.5 Schema JSON exacto

Orden de claves fijo. El exact match exige el mismo orden.

```json
{
  "comercio":       "string. Nombre canónico: sin sucursal, sin ids, sin prefijos de procesador. Ej: \"Carrefour\"",
  "rubro":          "enum: supermercado | delivery | combustible | farmacia | transporte | servicios | telefonia | viajes | transferencias | otros",
  "fecha":          "string YYYY-MM-DD (el año sale de la línea 'Período:')",
  "moneda":         "enum: ARS | USD",
  "monto_centavos": "int > 0 (el signo va en 'sentido')",
  "sentido":        "enum: egreso | ingreso",
  "cuota":          "int | null",
  "cuotas_total":   "int | null",
  "flags":          "array de enum, orden alfabético, [] si no hay: debito_automatico | devolucion | moneda_extranjera | posible_duplicado"
}
```

Reglas: `cuota` y `cuotas_total` son los dos null o los dos int. `posible_duplicado` va si la línea `Anterior:` tiene el mismo comercio, monto y fecha. `monto_centavos` es un int para evitar comparar floats y el formato `12.450,00`.

Formato del prompt (frío, sin schema, igual que el spike):
```
Período: 2026-12
Anterior: <línea anterior del resumen>
Movimiento: <línea a extraer>
JSON:
```
Completion: `" " + json.dumps(gold, ensure_ascii=False) + "\n"` (como el spike; `data.py` le agrega EOS).

### 2.6 Regla del split

- **Comercios:** catálogo por rubro, partido en train y test. Cada rubro del test tiene al menos 1 comercio en train (para que el enum se aprenda), pero **el comercio del test no aparece en train ni en val, ni siquiera en la línea `Anterior:`**.
  - Solo en train: PEDIDOSYA, COTO, YPF SERVICLUB, SUBE, MOVISTAR, DEBIN, TRANSFERENCIA, más comercios genéricos inventados por rubro (p. ej. "ALMACEN LA ESQUINA").
  - Solo en test: RAPPI, CARREFOUR, FARMACITY, DESPEGAR, EDESUR, más genéricos inventados distintos de los de train.
- **Formatos de línea:** ~12 en train y ~6 solo en test (p. ej. train `DD/MM COMERCIO*SUB NNNN MONTO`; test `DDMES COMERCIO SUC NNN MONTO-` o `DEB.AUT. COMERCIO CTA NNNNNNN MONTO`).
- **Fenómenos** (cuotas, devolución, USD, débito automático, duplicado): presentes en train y test, en proporciones parecidas.
- **Asserts del script:** (1) ningún nombre de comercio de test aparece como substring en un prompt de train o val; (2) ningún `template_id` de test aparece en train; (3) no hay prompts duplicados entre splits. Imprime un reporte de solapamiento y sale con error si algo falla.
- **Few-shot:** los ejemplos del prompt de la línea base salen **solo de train**.

### 2.7 Métricas

- **Exact match por registro:** el dict es igual al gold, con el mismo orden de claves. Es la métrica principal, igual que en el spike (`score_generations`).
- **Exact match por campo** (`field_accuracy`): mismo valor y mismo tipo.
- **JSON válido** (primera línea parseable) y **schema exacto** (claves, tipos y enums).
- **Por fenómeno:** cuotas, devolución, USD, duplicado. Con n=40, cada ejemplo vale 2,5 puntos, y en un subgrupo de ~8 cada ejemplo vale ~12 puntos. Decirlo.
- **Tokens de prompt medianos por variante**, medidos con el tokenizer en la corrida. Es el costo de la línea base few-shot.

### 2.8 La línea base fuerte (obligatoria) y cómo reportarla

Se miden tres variantes del **mismo** Qwen3.8-27B, con greedy, corte en salto de línea y `MAX_NEW=128`:

| Variante | Prompt | Adaptador |
| --- | --- | --- |
| Base en frío | Formato de §2.5 | No |
| **Base + schema + few-shot** | Instrucción + schema de §2.5 con reglas + 3 ejemplos de train (uno con cuotas, uno con devolución, uno con duplicado) + el formato de §2.5 | No |
| Split-LoRA | Formato de §2.5 (en frío) | Sí |

**Regla de reporte, fijada antes de ver números** (para Nico y Fefo):
- Siempre se muestran las tres columnas. Nunca solo "frío vs LoRA".
- La frase del pitch se elige según el resultado:
  - LoRA ≥ few-shot + 15 puntos de EM: "Contra el mejor prompt que armamos, el adaptador suma X puntos y el prompt es N veces más corto."
  - Brecha < 15 puntos: "Con un buen prompt, el base ya llega a X%. El adaptador llega a Y% sin ejemplos en el prompt. Lo nuevo no es la precisión: es entrenar un 27B en hardware que no lo aguanta."
  - Few-shot ≥ LoRA: se dice así. El claim queda solo en capacidad (Split-LoRA entrena y generaliza a formatos nuevos), con B como evidencia de la brecha.
- Una sola corrida de test. Si hay una segunda (§3), se reportan las dos y se dice que el test se miró dos veces.

### 2.9 Tres ejemplos (test: comercios y formatos no vistos)

**Ejemplo 1: cuotas**
```
Período: 2026-12
Anterior: 04/12 RAPPI*RAPPIPRIME 2.999,00
Movimiento: 05/12 CARREFOUR HIPER 0423 C.02/06 45.990,00
JSON:
```
Gold: `{"comercio": "Carrefour", "rubro": "supermercado", "fecha": "2026-12-05", "moneda": "ARS", "monto_centavos": 4599000, "sentido": "egreso", "cuota": 2, "cuotas_total": 6, "flags": []}`

**Ejemplo 2: devolución**
```
Período: 2026-12
Anterior: 07/12 FARMACITY SUC 211 4.250,00
Movimiento: 08DIC DEVOLUCION FARMACITY SUC 211 4.250,00-
JSON:
```
Gold: `{"comercio": "Farmacity", "rubro": "farmacia", "fecha": "2026-12-08", "moneda": "ARS", "monto_centavos": 425000, "sentido": "ingreso", "cuota": null, "cuotas_total": null, "flags": ["devolucion"]}`

**Ejemplo 3: débito automático duplicado**
```
Período: 2026-12
Anterior: 02/12 DEB.AUT. EDESUR CTA 0099123 27.310,00
Movimiento: 02/12 DEB.AUT. EDESUR CTA 0099123 27.310,00
JSON:
```
Gold: `{"comercio": "Edesur", "rubro": "servicios", "fecha": "2026-12-02", "moneda": "ARS", "monto_centavos": 2731000, "sentido": "egreso", "cuota": null, "cuotas_total": null, "flags": ["debito_automatico", "posible_duplicado"]}`

**"Antes" y "después":** las salidas reales se pegan desde la corrida de las 12:45. No se escriben a mano ni se inventan. Lo que sigue es una **hipótesis**, basada en las fallas medidas de la tarea B.

### 2.10 Por qué el base falla en frío y por qué después lo clava

Evidencia medida en `gen_examples.md` (tarea B, base sin schema):
- **Inventa claves:** `"tipo"`, `"detalle"` (ej. 2), `"item"`, `"precio"` (ej. 3), `"destino"`, `"salida"`, `"gastos"` (ej. 4), `"descripcion"`, `"monto"` (ej. 5). Schema exacto: 0%.
- **Se equivoca de unidades:** "51 lucas" → `"precio": 51` (ej. 3).
- **Se equivoca con lo relativo:** pone la fecha de hoy en vez del 3/12 (ej. 5) y "4 menos cuarto de la tarde" → 16:45 (ej. 3).
- **Omite campos:** el ej. 1 devuelve solo fecha y hora.

Hipótesis para (A), a medir: en frío va a inventar claves, devolver el monto como float o string con coma, no separar `C.02/06` en dos ints, no marcar `4.250,00-` como ingreso y dejar sucursales en el nombre. Con few-shot, esperamos que arregle las claves y parte de las convenciones. Los flags y el canónico de comercios no vistos son lo más incierto.

Por qué después lo clava (medido en B): con formatos de test distintos a los de train, EM pasó de 0% a 90%, JSON válido de 85% a 100% y schema exacto de 0% a 100%. Las 18 que acertó tenían los 6 campos perfectos. La hipótesis para (A) es que el LoRA aprende las convenciones y el 27B pone el conocimiento del mundo (sabe que FARMACITY es una farmacia aunque no esté en train). El test con comercios no vistos lo pone a prueba.

### 2.11 Generador como script: `examples/make_bank_task.py` (especificación, no está escrito)

- **Sin dependencias** (solo stdlib), para poder pegarlo o bajarlo en el kernel de Kaggle. Mismo estilo que `make_json_task.py`.
- **CLI:**
  ```
  python examples/make_bank_task.py --out examples \
    --n-train 120 --n-val 20 --n-test 40 \
    --seed-train 1234 --seed-val 777 --seed-test 999 [--check]
  ```
- **Salidas:**
  - `examples/bank_task_{train,val,val_small,test}.jsonl`. Cada línea: `{"prompt", "completion", "gold", "merchant_id", "template_id", "phenomena", "split"}`. `data.py` solo exige `prompt` + `completion`; las otras claves se ignoran.
  - `examples/bank_task_fewshot_prefix.txt`: instrucción + schema + 3 ejemplos de train.
  - `examples/bank_task_schema.json`.
- **API importable** (para la copia de `run.py`): `make_dataset(split, n, seed) -> list[dict]`, `check_schema(d) -> bool`, `score(gens, golds) -> dict` (mismas claves que `score_generations`, más `by_phenomenon`), `FEWSHOT_PREFIX: str`.
- **`--check`:** corre los asserts de §2.6, imprime T medio y máximo con el tokenizer si está disponible, y conteos por rubro y fenómeno.

---

## 3. Plan de ejecución hoy (11:00–17:30 ART)

### 3.1 Cronograma

| Hora | Smoke (ML y experimentos) | Mauro (infra, evals, CLI, web, demo) |
| --- | --- | --- |
| 11:00–11:15 | Lee este doc. Genera el token. | `split-lora doctor` en las dos Macs. Arranca los fetch (abajo). Abre el notebook de Kaggle **con su cuenta** y levanta el Stage 2 (checklist #1). |
| 11:15–12:15 | Escribe `examples/make_bank_task.py` y lo corre con `--check`. | Smoke test toy de 3 nodos por la red del venue (checklist #2). Prepara las Macs: `sudo sysctl iogpu.wired_limit_mb=12288`, cerrar Chrome, `caffeinate -dims &`. |
| 12:15–12:45 | Copia el spike a `spikes/split_lora_bank_task/` y hace los 4 cambios de §6. `TEST_MODE=1` local. Push del kernel con **su cuenta** (`smokedatascience`). | Primer micro-paso real de 3 nodos con `bank_task_train.jsonl` (checklist #3 y #4). |
| 12:45–13:45 | Monitorea el kernel (ESTIMACIÓN ~55 min). Baja los adaptadores de la corrida B como fallback. | Página de replay estática: lee el `results.json` y muestra las 40 filas × 3 variantes + gold, con los errores marcados. Mide 3–5 micro-pasos de la cadena. |
| 13:30 | | **Go/no-go 3 nodos** |
| 13:45 | **Go/no-go de resultados** | |
| 14:00–15:15 | Si hace falta, segunda corrida: solo hiperparámetros (épocas, lr), **mismo test**. Se reporta como segunda mirada. | Integra los resultados en la página. Escribe la bitácora. |
| 15:15–16:15 | Arma la slide de 3 columnas con la frase elegida según §2.8. Opcional P2: `GEN_ONLY`. | Ensayo completo de la cadena con el corte elegido. |
| 16:15–16:45 | | **Graba el video** de la cadena real (fallback L2) y saca capturas. |
| 16:45–17:30 | Freeze del código. 3 ensayos del guion de 90 s con cronómetro. Repasan juntos la tabla de §4. | |

En paralelo: el fetch de las Macs, el kernel de Kaggle y la cadena del venue no dependen entre sí. Lo único que se comparte es la red del venue.

**Ojo con Kaggle:** la corrida de entrenamiento (cuenta de Smoke) y el Stage 2 en vivo (cuenta de Mauro) son dos sesiones de GPU. Van en **cuentas distintas** para no pelear por la cuota ni por el límite de sesiones simultáneas.

### 3.2 Comandos

**Fetch (11:00, en las Macs):**
```bash
export SPLIT_LORA_TOKEN=<TOKEN>
# Smoke
split-lora fetch --repo mlx-community/Qwen3.8-27B-4bit --layers 0:21 --out ~/models/q38-0-21
# Mauro
split-lora fetch --repo mlx-community/Qwen3.8-27B-4bit --layers 21:42 --out ~/models/q38-21-42
# Fallback 2 nodos (en la Mac con más memoria libre, en segundo plano)
split-lora fetch --repo mlx-community/Qwen3.8-27B-4bit --layers 0:32 --out ~/models/q38-0-32
```

**Stage 2 en Kaggle (Mauro, GPU T4 x2, Internet ON):**
```bash
!wget -q https://raw.githubusercontent.com/MauroTapia/shipba-persona-patch/feat/split-lora-3node-package/kaggle/serve_last_stage.py
!SPLIT_LORA_TOKEN=<TOKEN> python serve_last_stage.py --stage 2 --layers 42:64
```

**Smoke test toy de 3 nodos (sin bajar nada):**
```bash
# Kaggle:  !split-lora serve --stage 2 --layers 4:6 --last --toy --tunnel --token $T
# Mauro:   split-lora serve --stage 1 --layers 2:4 --toy --next-url https://<kaggle>.trycloudflare.com --token $T
# Smoke:   split-lora train --stage 0 --layers 0:2 --toy --next-url http://mauro-mac.local:8788 --token $T --steps 10
```

**Stage 1 (Mac de Mauro):**
```bash
split-lora serve --stage 1 --layers 21:42 --model ~/models/q38-21-42 --backend mlx \
  --next-url https://<kaggle>.trycloudflare.com --port 8788 --wire fp16 --save-dir ~/adapters-live
```

**Stage 0 en vivo (Mac de Smoke), con datos de la tarea nueva:**
```bash
split-lora doctor --next-url http://mauro-mac.local:8788
split-lora train --stage 0 --layers 0:21 --model ~/models/q38-0-21 --backend mlx \
  --next-url http://mauro-mac.local:8788 --wire fp16 \
  --data examples/bank_task_train.jsonl \
  --steps 20 --grad-accum 1 --max-len 192 --lr 2e-4 --schedule cosine --warmup 3 \
  --save-adapters ~/adapters-live
```
En el ensayo se agrega `--eval-data examples/bank_task_val_small.jsonl` (4 ejemplos) para ver la loss antes y después. En el escenario no se usa, porque la evaluación inicial demora la primera línea. Si hay OOM: `--max-len 128` y `--lora-r 8` en ese stage.

**Fallback de 2 nodos:**
```bash
# Kaggle:  !SPLIT_LORA_TOKEN=<TOKEN> python serve_last_stage.py --stage 1 --layers 32:64
split-lora train --stage 0 --layers 0:32 --model ~/models/q38-0-32 --backend mlx \
  --next-url https://<kaggle>.trycloudflare.com --wire fp16 \
  --data examples/bank_task_train.jsonl --steps 20 --grad-accum 1 --max-len 192 --save-adapters ~/adapters-live
```

**Corrida que da los números (Smoke, Kaggle):**
```bash
TEST_MODE=1 python spikes/split_lora_bank_task/kaggle/run.py     # CPU, modelo falso, minutos
kaggle kernels push -p spikes/split_lora_bank_task/kaggle        # slug nuevo en kernel-metadata.json
kaggle kernels status <usuario>/<slug>
kaggle kernels output <usuario>/<slug> -p spikes/split_lora_bank_task/results
```

`generate` en vivo por la cadena **no** forma parte del guion (§1c).

### 3.3 Presupuesto de memoria por nodo

| Nodo | Tramo | Medido | ESTIMACIÓN |
| --- | --- | --- | --- |
| Mac de Smoke (M5, 16 GB) | 0:21 MLX 4-bit | Bajada 5,213 GB (dry-run). Con 0:32: pico 9,10 GiB, paso 62,8 s con swap. | Pico ~6–7 GiB (proporcional a la bajada). |
| Mac de Mauro (memoria a confirmar) | 21:42 MLX 4-bit | Bajada 4,498 GB (dry-run). | Pico ~5–6 GiB. |
| Kaggle T4×2 (Mauro) | 42:64 NF4 | Bajada 19,275 GB bf16. Con 32:64 en la corrida en vivo: T4s 6,26 / 7,44 GiB. | Menos que con 32:64. |
| Kaggle T4×2 (Smoke), corrida de números | 0:32 \| 32:64, 2 procesos | Pico 6,394 GiB (GPU0) y 8,766 GiB (GPU1) con T≤123. | +0,5–1 GiB de activaciones con T≈190. Entra en 15 GiB. |

### 3.4 Criterios go/no-go

| Hora | Pregunta | Go | No-go → |
| --- | --- | --- | --- |
| 12:00 | ¿El paquete corre en CUDA+NF4? | `serve_last_stage.py` imprime la URL y `/health` da ok en ≤ 20 min (referencia: 412 s en la corrida de 2 nodos). | Cadena en vivo con los scripts del spike de 2 nodos (`spikes/option-c-split-lora/`), que ya corrieron. |
| 12:30 | ¿La red del venue deja hablar a las Macs? | El toy de 3 nodos baja la loss y `doctor` lista los 3 stages. | Hotspot del teléfono, cable Thunderbolt o `--tunnel` en Mauro (troubleshooting del quickstart). |
| 13:30 | ¿3 nodos reales? | 3 micro-pasos finitos, mediana ≤ 60 s, sin OOM ni 524 repetidos, presión de memoria no roja. | 2 nodos 0:32 \| 32:64. |
| 13:45 | ¿La corrida de números sirve? | `status: ok`, schema exacto del LoRA ≥ 90% y las 3 variantes medidas. | Segunda corrida hasta 15:15. Si tampoco sirve, el titular pasa a ser B (fallback L3). |
| 16:15 | ¿Lo vivo es estable? | 10 min seguidos sin caerse. | El escenario usa el video (L2), y se dice. |

### 3.5 Fallback por capas

| Capa | Qué se muestra | Qué se dice |
| --- | --- | --- |
| L0 | Plan completo: cadena de 3 nodos en vivo + replay de A con 3 columnas. | Todo. |
| L1 | Cadena de 2 nodos (Mac → Kaggle) en vivo + replay de A. | "Los 3 nodos los probamos en CPU; hoy en el venue mostramos 2." |
| L2 | Video de la cadena grabado a las 16:15 + replay de A. | "Esto lo grabamos a las 16:15; el Wi-Fi no nos deja en vivo." |
| L3 | Replay de B (0% → 90%, adaptadores de 61.888.456 B por stage) + few-shot de B si se midió + cadena (L0–L2). | "La tarea bancaria no llegó; esta es la que está medida." |
| L4 | Solo los resultados medidos del spike y los logs del 2 nodos en vivo. | Ídem, sin nada en vivo. |

### 3.6 Checklist PRIMERO (nunca corrió en hardware real)

1. **El paquete en CUDA+NF4** (`serve_last_stage.py` en Kaggle). Solo se probó en CPU fp32.
2. **3 nodos en la red del venue**, con el toy. Nunca corrió fuera de 127.0.0.1.
3. **`mlx-community/Qwen3.8-27B-4bit` real con el paquete**, en las dos Macs. Solo se probó con un Qwen3.5 chiquito convertido.
4. **Un micro-paso real de 3 nodos**: memoria de cada Mac (Monitor de Actividad), `rtt_ms` por hop y que no salte el guard de fp16 (`stepped: false`).
5. **Los adaptadores de la corrida B** todavía están en el output del kernel `smokedatascience/shipba-optc-qwen27b-gen` y se pueden bajar (no están en el repo).
6. **T≈190 en fp16 en el stage 1 de Kaggle.** El dry run con T=160 y entrada aleatoria dio no finito (caveat del spike). Mirar `stage1.log` en los primeros pasos.

---

## 4. Cómo blinda las repreguntas del jurado

| Jurado | Pregunta probable | Respuesta con evidencia |
| --- | --- | --- |
| Nico | "Evals are a lie. ¿Contra qué comparás?" | Contra el mismo 27B con schema y 3 ejemplos en el prompt. Las tres columnas están en la pantalla y las 40 filas en la página, con los errores. La regla de reporte la fijamos antes de ver los números (§2.8). |
| Nico / Fefo | "Tu 0% es contra un prompt sin schema." | Sí, y por eso medimos la línea base justa. [Leer el número de few-shot.] |
| Fefo | "¿Esto no es leakage? ¿Cómo partiste?" | Comercios y formatos del test que no aparecen en train ni como substring. El script lo verifica con asserts (§2.6). |
| Fefo | "¿Y con un banco nuevo o un formato nuevo?" | Eso es el test: 6 formatos y 5+ comercios que nunca vio. En B, con 10 plantillas no vistas: 90%. |
| Fefo | "¿Qué pasa con los casos borde (cuotas, devoluciones, USD)?" | Tenemos el EM por fenómeno. Con ~8 ejemplos por grupo, cada uno vale ~12 puntos. No lo vendemos como robusto. |
| Gonto | "¿Generaliza o memoriza?" | Loss held-out medida en B: 0,935 → 0,004, con plantillas distintas. En A, comercios no vistos. Mostramos el error que queda (en B, "salimos mañana" → fecha corrida un día). |
| Gonto / Marcos | "¿Qué corrió en vivo y qué no?" | En vivo: la cadena de entrenamiento que ven. Pre-entrenado: el adaptador del antes/después (Kaggle 2×T4, 2 procesos, K=32). Los 3 nodos nunca habían corrido en hardware antes de hoy. |
| Marcos | "¿Es una herramienta o un script de hackatón?" | CLI `split-lora` (`serve/train/fetch/generate/doctor`), protocolo SBC1 con tests, paridad de gradientes 0,0 contra el modelo sin partir en torch fp32 (`tests/results/`). |
| Marcos | "¿Es más rápido?" | No. El claim es de capacidad. Medido: 62,8 s por paso Mac↔Kaggle con swap. |
| Gadi | "¿Qué tiene de difícil?" | Gradiente exacto a través de MLX y CUDA con checkpoints distintos (4-bit MLX y NF4), `mx.vjp` con el cotangente que llega por el cable y `fetch` por HTTP Range de solo el tramo (7,57 GB en vez de 16,05 GB). |
| Fede | "¿Los datos salen de la red?" | **Hoy sí.** El último stage está en Kaggle y recibe las activaciones y las labels. Para que no salgan, todos los nodos tienen que estar en tu red. La versión en U (embedding y head en Stage 0) no está construida. Además, los datos de la demo son sintéticos. |
| Fede | "¿De dónde salen los datos?" | No hay datasets públicos argentinos etiquetados (relevamos Hugging Face: lo más cercano es de España/EUR o solo imágenes). Por eso el benchmark es generado. Es el cuello de botella real. |
| Fede / Mathi | "¿Por qué no usar una API?" | Muchas veces conviene. Ntropy y un banco peruano eligieron GPT-4: 96,53% contra 89% de su modelo chico. Esto es para cuando el modelo tiene que ser tuyo y el hardware que tenés no lo aguanta. No medimos una API: no comparamos contra una. |
| Fefo / Gadi | "¿No es lo mismo que SURUS o Mastercard?" | Mastercard tiene en producción un 8B con LoRA para strings de transacciones (96,95% F1). Valida el patrón, pero lo hace en su GPU. SURUS vende extracción on-prem con su propio nodo de GPUs. Nosotros no vendemos el modelo: es la herramienta para entrenarlo en hardware mezclado que ya tenés. |
| Mathi | "¿Esto sirve para compliance?" | Los flags (duplicado, débito automático) son un ejemplo de campo de riesgo. No lo presentamos como un sistema de compliance. |
| Gonto | "¿Quién es el héroe?" | El equipo que entrena su modelo con sus máquinas. El adaptador son dos archivos de ~62 MB y queda en tu disco. |

---

## 5. Riesgos y qué NO decir

**Riesgos**

| Riesgo | Mitigación |
| --- | --- |
| El paquete no corre en CUDA+NF4 | Checklist #1 a las 11:15. Fallback: scripts del spike de 2 nodos. |
| Wi-Fi con *client isolation* o `cloudflared` bloqueado | Hotspot del teléfono, Thunderbolt o `--tunnel`. Video a las 16:15. |
| Swap en la Mac (62,8 s por paso medido) | Corte en 3, `--max-len` 128, `iogpu.wired_limit_mb`, nada más abierto. |
| La URL de Kaggle cambia al reiniciar | Reiniciar Mauro con la URL nueva (error `424`). |
| Overflow fp16 con T más largo | Mirar los logs. Si salta seguido: bajar `--lr` o `TMAX`. |
| La corrida de Kaggle supera los 74 min | `MAX_NEW=128` con corte en salto de línea. Si no alcanza, few-shot de B fuera de la corrida. |
| El few-shot casi empata | Ya está la frase preparada (§2.8). No se esconde. |
| Dos sesiones de GPU en Kaggle | Cuentas distintas. |

**Qué NO decir**
- "Tus datos no salen de tu red": con Kaggle salen. Decir "tu hardware, tu modelo".
- "Entrenamos esto en vivo": el adaptador del antes/después es pre-entrenado.
- "Es más rápido" o "es más barato que una API": no está medido.
- "Supera a GPT-x" o "igual que Mastercard": no lo comparamos. Sus números son contexto, con otros datos.
- "Dataset real" o "datos de un banco": es sintético.
- "3 nodos" si quedamos en 2.
- "Generaliza a cualquier banco": se probó con 6 formatos y unos pocos comercios no vistos.
- Ningún TAM ni slide de mercado: la organización lo castiga.

---

## 6. Próximo paso concreto para empezar a codear YA

1. **Mauro, 11:00, en paralelo:** los dos `split-lora fetch` de §3.2 en las Macs y `serve_last_stage.py --stage 2 --layers 42:64` en Kaggle con su cuenta. Es el checklist #1: nunca corrió y define si hay cadena en vivo.
2. **Smoke, 11:15:** crear `examples/make_bank_task.py` según §2.11 y correr:
   ```bash
   python examples/make_bank_task.py --out examples --n-train 120 --n-val 20 --n-test 40 --check
   ```
   Sale con los 4 JSONL, el prefijo few-shot, el schema y el reporte de leakage en verde.
3. **Smoke, 12:15:** `cp -r spikes/split_lora_qwen27b_gen/kaggle spikes/split_lora_bank_task/kaggle` (el spike original no se toca) y hacer 4 cambios en la copia:
   1. `TASK=bank` → `make_dataset`, `check_schema` y `score` vienen de `make_bank_task` (inline o con `wget` de la rama pusheada).
   2. `TMAX=192` y `MAX_NEW=128`.
   3. Una pasada `eval_gen` extra **antes** de entrenar, con `FEWSHOT_PREFIX` + prompt (sin filtro de TMAX). Además, una pasada few-shot sobre `json_task_heldout` (línea base de B).
   4. `kernel-metadata.json` con slug nuevo.

   Después `TEST_MODE=1 python spikes/split_lora_bank_task/kaggle/run.py` y `kaggle kernels push`.

Después de lanzar: proponer **ADR-005 (estado `propuesto`)**, "Primera prueba: tarea bancaria sintética con línea base few-shot", y anotarlo en `brain/08-bitacora/2026-12-13.md`.
