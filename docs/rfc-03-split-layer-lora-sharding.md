# RFC-03 · LoRA partido por capas entre máquinas de 16 GB (split learning)

- **Estado:** propuesto
- **Fecha:** 2026-12-12
- **Equipo:** Christian Rojas, Mauro Tapia (Rewind)
- **Evento:** Ship BA, domingo 13/12/2026. Build 9:00–18:00. Pitches 18:30–20:00.
- **Código:** `spikes/option-c-split-lora/` (el test de ese directorio es la definición ejecutable de este RFC; `memory_budget.md` es la salida de la calculadora)

[LoRA](../brain/04-conceptos/glosario.md) es el parche chico `B·A` del glosario. En la Opción B cada máquina tenía **todo** el modelo y se promediaban deltas. Acá cada máquina tiene **un tramo de capas** y por el cable pasan activaciones.

## 1. La tesis, en una línea

Qwen2.5-7B en bf16 con un LoRA `r=16` no entra en una Mac de 16 GB ni en una T4. Partido en la capa 14, entra en dos Macs y entrena. Eso se ve en vivo: un proceso que falla, dos procesos que bajan la loss.

No es un claim de velocidad. El split es **más lento** que una máquina que tuviera la memoria. El claim es de capacidad: el modelo que no entraba, entra.

## 2. Qué está construido hoy

| Pieza | Estado | Evidencia |
| --- | --- | --- |
| Protocolo binario (`H_K`, `dL/dH_K`, labels), fp32/fp16 | Hecho | Round-trip exacto en fp32; header de 117 bytes sobre 2 621 440 de payload |
| Toy split 2-way por HTTP real contra un nodo | Hecho | Grads y 5 pasos de AdamW: diferencia `0.0` |
| Toy split 3-way (relay) | Hecho | Grads y 3 pasos: `0.0` |
| Gradient accumulation a través del corte | Hecho | 2 micro-batches: `0.0` |
| Splitter HF genérico (Llama, Qwen2), carga por stage desde safetensors | Hecho, en modelos chiquitos con init aleatorio | `0.0` en eager, SDPA, embeddings atados y gradient checkpointing |
| CLI HF por HTTP contra el baseline de un nodo | Hecho, modelo chiquito | 8 pasos, cable fp16, diferencia de loss máx `7.6e-6` |
| Stage 0 en MLX con `mx.vjp` | **Corrido en MacBook Air M5** (mlx 0.32.5) | CPU de MLX: paridad estricta `< 1e-4`; GPU Metal: dentro de 2% relativo (sección 7.1) |
| Qwen2.5-7B real en MPS | **Sin correr** | Domingo 9:30 |
| Stage del medio para un modelo HF (3-way real) | **No existe** | Toy solamente |
| Base en 4 bits dentro del split | **No existe** | bitsandbytes es CUDA; MPS no lo tiene |

Todo lo "hecho" corrió en Linux CPU (torch 2.15.0+cpu, transformers 5.27.1): **22 tests, 21 OK, 1 skip** (el de MLX), 0 fallas. Los números están en `spikes/option-c-split-lora/test_metrics.json`.

`0.0` quiere decir "las mismas operaciones de punto flotante en la misma CPU". Entre una Mac y una T4 no va a dar cero. La cota que hay que mirar para el cable es la de fp16 (sección 4).

## 3. Memoria

### 3.1 Cómo se calcula

`memory_calculator.py` usa los `config.json` publicados de cada modelo y suma, por dispositivo:

- **pesos** del tramo de capas, más el embedding en el primer stage y la norm final + `lm_head` en el último. bf16 = 2 bytes/param. 4 bits = 4.5 bits/param en las 7 proyecciones (código de 4 bits + 32 bits de metadata por grupo de 64: el q4 de MLX con `group_size=64` y NF4 sin double-quant dan lo mismo). NF4 con double-quant daría `4 + 8/64 + 32/(64·256) ≈ 4.127` bits; usamos 4.5 para no quedarnos cortos. Embedding, `lm_head`, norms y biases quedan en bf16.
- **LoRA** en `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` de todas las capas. Params por módulo = `r·(in+out)`. Estado en fp32: peso + grad + `m` + `v` de AdamW = 16 bytes por param.
- **activaciones por capa**, bf16, sin checkpointing: `B·T·(6D + 2·kv_dim + 4F + 7r)·2 + B·H·T·4` bytes. Supone atención fusionada (SDPA/flash, sin la matriz `T×T`) y LoRA en bf16. **Con** checkpointing por capa: cada capa guarda solo su entrada (`B·T·D·2`) más una capa entera viva durante el recómputo.
- **logits** en el stage del `lm_head`: `B·T·V·10` bytes (bf16 + copia fp32 + grad fp32).
- **buffers del corte**: `H_K` y `dL/dH_K` en fp32, una vez por lado y por corte.
- **overhead fijo**: 0.5 GiB por dispositivo. Supuesto, no medición.

Techos utilizables: Mac de 16 GB → **12 GiB** (supuesto: macOS limita lo que Metal puede usar; el default en 16 GB es menor y se sube con `sysctl iogpu.wired_limit_mb`; se lee en la Mac con `mx.metal.device_info()`). T4 → **15 GiB**.

Control de la calculadora: los params totales calculados dan 3.086 / 7.616 / 8.030 / 14.770 / 32.764 B contra 3.09 / 7.61 / 8.03 / 14.7 / 32.5 B de las model cards (Qwen2.5-3B, 7B, Llama-3.1-8B, Qwen2.5-14B, 32B). El test exige `< 1 %`. 32B es el que más se aleja (0.8 %).

### 3.2 Tabla (pegada de `memory_budget.md`, `B=1`, `T=256`, `r=16`)

**Configs (`config.json`)**

| Model | hidden | inter | layers | heads | kv | vocab | tied | params (calc) | params (card) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-3B | 2048 | 11008 | 36 | 16 | 2 | 151936 | True | 3.086 B | 3.09 B |
| Qwen2.5-7B | 3584 | 18944 | 28 | 28 | 4 | 152064 | False | 7.616 B | 7.61 B |
| Llama-3.1-8B | 4096 | 14336 | 32 | 32 | 8 | 128256 | False | 8.030 B | 8.03 B |
| Qwen2.5-14B | 5120 | 13824 | 48 | 40 | 8 | 152064 | False | 14.770 B | 14.7 B |
| Qwen2.5-32B | 5120 | 27648 | 64 | 40 | 8 | 152064 | False | 32.764 B | 32.5 B |

**Pesos y LoRA**

| Model | weights bf16 GiB | weights 4-bit GiB | LoRA r=8 params | r=8 state GiB | LoRA r=16 params | r=16 state GiB | act/layer full MiB | act/layer ckpt MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-3B | 5.75 | 2.03 | 14,966,784 | 0.223 | 29,933,568 | 0.446 | 27.8 | 1.0 |
| Qwen2.5-7B | 14.19 | 5.45 | 20,185,088 | 0.301 | 40,370,176 | 0.602 | 48.1 | 1.8 |
| Llama-3.1-8B | 14.96 | 5.61 | 20,971,520 | 0.312 | 41,943,040 | 0.625 | 41.1 | 2.0 |
| Qwen2.5-14B | 27.51 | 9.82 | 34,406,400 | 0.513 | 68,812,800 | 1.025 | 43.1 | 2.5 |
| Qwen2.5-32B | 61.03 | 19.25 | 67,108,864 | 1.000 | 134,217,728 | 2.000 | 70.1 | 2.5 |

**GiB por dispositivo, gradient checkpointing ON.** Manda el peor dispositivo. `Mac/T4` = veredicto contra 12 / 15 GiB. "balanced" = cortes que minimizan el peor dispositivo.

| Model | base | 1 node | Mac/T4 | 2-way even | 2-way balanced (bounds) | Mac/T4 | 3-way even | 3-way balanced (bounds) | Mac/T4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-3B | bf16 | 7.12 | FITS/FITS | 3.94 / 4.30 | 4.09 / 4.14 ([0, 19, 36]) | FITS/FITS | 2.99 / 2.42 / 3.36 | 2.99 / 2.89 / 2.88 ([0, 12, 27, 36]) | FITS/FITS |
| Qwen2.5-3B | q4 | 3.40 | FITS/FITS | 2.08 / 2.44 | 2.24 / 2.28 ([0, 21, 36]) | FITS/FITS | 1.76 / 1.18 / 2.12 | 1.70 / 1.66 / 1.69 ([0, 11, 32, 36]) | FITS/FITS |
| Qwen2.5-7B | bf16 | 15.74 | OOM/OOM | 7.97 / 8.33 | 7.97 / 8.33 ([0, 14, 28]) | FITS/FITS | 6.14 / 4.68 / 6.05 | 5.68 / 5.59 / 5.59 ([0, 9, 20, 28]) | FITS/FITS |
| Qwen2.5-7B | q4 | 7.01 | FITS/FITS | 3.60 / 3.97 | 3.75 / 3.82 ([0, 15, 28]) | FITS/FITS | 3.02 / 1.87 / 3.24 | 2.73 / 2.74 / 2.66 ([0, 8, 23, 28]) | FITS/FITS |
| Llama-3.1-8B | bf16 | 16.49 | OOM/OOM | 8.37 / 8.68 | 8.37 / 8.68 ([0, 16, 32]) | FITS/FITS | 6.23 / 5.26 / 6.11 | 5.80 / 5.69 / 6.11 ([0, 10, 22, 32]) | FITS/FITS |
| Llama-3.1-8B | q4 | 7.15 | FITS/FITS | 3.70 / 4.00 | 3.83 / 3.87 ([0, 17, 32]) | FITS/FITS | 3.02 / 2.05 / 3.19 | 2.75 / 2.73 / 2.78 ([0, 9, 25, 32]) | FITS/FITS |
| Qwen2.5-14B | bf16 | 29.56 | OOM/OOM | 14.88 / 15.24 | 14.88 / 15.24 ([0, 24, 48]) | OOM/OOM | 10.59 / 9.15 / 10.95 | 10.05 / 10.22 / 10.41 ([0, 15, 33, 48]) | FITS/FITS |
| Qwen2.5-14B | q4 | 11.87 | FITS/FITS | 6.04 / 6.40 | 6.20 / 6.23 ([0, 25, 48]) | FITS/FITS | 4.69 / 3.25 / 5.05 | 4.35 / 4.26 / 4.38 ([0, 14, 36, 48]) | FITS/FITS |
| Qwen2.5-32B | bf16 | 64.11 | OOM/OOM | 32.17 / 32.53 | 32.17 / 32.53 ([0, 32, 64]) | OOM/OOM | 22.75 / 20.37 / 22.17 | 21.81 / 21.31 / 22.17 ([0, 21, 43, 64]) | OOM/OOM |
| Qwen2.5-32B | q4 | 22.34 | OOM/OOM | 11.28 / 11.64 | 11.57 / 11.36 ([0, 33, 64]) | FITS/FITS | 8.39 / 6.66 / 8.46 | 7.81 / 7.82 / 7.88 ([0, 20, 45, 64]) | FITS/FITS |

**GiB por dispositivo, gradient checkpointing OFF.** Mismas columnas.

| Model | base | 1 node | Mac/T4 | 2-way even | 2-way balanced (bounds) | Mac/T4 | 3-way even | 3-way balanced (bounds) | Mac/T4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-3B | bf16 | 8.03 | FITS/FITS | 4.38 / 4.74 | 4.56 / 4.56 ([0, 19, 36]) | FITS/FITS | 3.28 / 2.71 / 3.64 | 3.10 / 3.25 / 3.28 ([0, 11, 26, 36]) | FITS/FITS |
| Qwen2.5-3B | q4 | 4.32 | FITS/FITS | 2.52 / 2.88 | 2.68 / 2.73 ([0, 20, 36]) | FITS/FITS | 2.04 / 1.47 / 2.40 | 1.96 / 1.95 / 2.00 ([0, 11, 29, 36]) | FITS/FITS |
| Qwen2.5-7B | bf16 | 16.96 | OOM/OOM | 8.56 / 8.92 | 8.56 / 8.92 ([0, 14, 28]) | FITS/FITS | 6.55 / 5.04 / 6.41 | 6.04 / 6.04 / 5.91 ([0, 9, 20, 28]) | FITS/FITS |
| Qwen2.5-7B | q4 | 8.23 | FITS/FITS | 4.19 / 4.55 | 4.38 / 4.36 ([0, 15, 28]) | FITS/FITS | 3.43 / 2.23 / 3.60 | 3.05 / 3.18 / 3.03 ([0, 8, 22, 28]) | FITS/FITS |
| Llama-3.1-8B | bf16 | 17.67 | OOM/OOM | 8.94 / 9.25 | 8.94 / 9.25 ([0, 16, 32]) | FITS/FITS | 6.61 / 5.64 / 6.45 | 6.15 / 6.11 / 6.45 ([0, 10, 22, 32]) | FITS/FITS |
| Llama-3.1-8B | q4 | 8.33 | FITS/FITS | 4.27 / 4.58 | 4.44 / 4.40 ([0, 17, 32]) | FITS/FITS | 3.40 / 2.43 / 3.53 | 3.05 / 3.12 / 3.18 ([0, 9, 24, 32]) | FITS/FITS |
| Qwen2.5-14B | bf16 | 31.42 | OOM/OOM | 15.79 / 16.15 | 15.79 / 16.15 ([0, 24, 48]) | OOM/OOM | 11.18 / 9.74 / 11.54 | 10.60 / 10.89 / 10.96 ([0, 15, 33, 48]) | FITS/FITS |
| Qwen2.5-14B | q4 | 13.73 | OOM/FITS | 6.94 / 7.31 | 7.15 / 7.10 ([0, 25, 48]) | FITS/FITS | 5.28 / 3.84 / 5.64 | 4.87 / 4.88 / 5.02 ([0, 14, 35, 48]) | FITS/FITS |
| Qwen2.5-32B | bf16 | 68.27 | OOM/OOM | 34.21 / 34.58 | 34.21 / 34.58 ([0, 32, 64]) | OOM/OOM | 24.14 / 21.69 / 23.49 | 23.13 / 22.69 / 23.49 ([0, 21, 43, 64]) | OOM/OOM |
| Qwen2.5-32B | q4 | 26.49 | OOM/OOM | 13.32 / 13.69 | 13.68 / 13.33 ([0, 33, 64]) | OOM/FITS | 9.77 / 7.98 / 9.78 | 9.06 / 9.40 / 9.07 ([0, 20, 45, 64]) | FITS/FITS |

### 3.3 Cómo se lee

Con gradient checkpointing ON:

- **Qwen2.5-7B y Llama-3.1-8B en bf16**: un nodo pide 15.74 y 16.49 GiB → OOM en Mac **y** en T4. Partidos en dos: 7.97/8.33 y 8.37/8.68 GiB → entran en las dos. Este es el demo.
- **Qwen2.5-14B en bf16**: en dos no entra (14.88/15.24). En tres, balanceado, `[0, 15, 33, 48]` → 10.05/10.22/10.41 GiB, entra.
- **Qwen2.5-32B en 4 bits**: un nodo 22.34 → OOM. Dos nodos 11.57/11.36: entra en el papel, a menos de 0.5 GiB del techo supuesto de la Mac. Tres nodos `[0, 20, 45, 64]` → 7.81/7.82/7.88, holgado. Pero el split con base en 4 bits **no está construido**.
- **El ataque "cuantizá y listo" es real.** Qwen2.5-7B en 4 bits entra en una Mac sola (7.01 GiB), y 14B en 4 bits también (11.87, pegado al techo). Para el 7B, la respuesta honesta es que el demo prueba el mecanismo sin cuantizar. El argumento de escala es la fila de 32B, que es aritmética, no una corrida.

El embedding y el `lm_head` no son capas y pesan. Por eso existe la columna "balanced": la calculadora busca, por fuerza bruta, los cortes que minimizan el peor dispositivo. Para 7B en bf16 coincide con el corte par (`K=14`). Para 3-way no coincide en ninguna de las 20 filas: el stage del medio no tiene embedding ni head y se lleva más capas.

## 4. Protocolo y ancho de banda

### 4.1 Qué viaja

Un `POST /step` por micro-batch y por corte:

```
→  b"SBC1" | uint32 largo | header JSON | H_K crudo (B·T·D) | labels int64 (B·T)
←  b"SBC1" | uint32 largo | header JSON | dL/dH_K crudo (B·T·D)
```

El header lleva nombre, dtype, shape y offset de cada tensor, más `loss`, `step`, `loss_scale` y un fingerprint del contrato (modelo, `K`, `r`, `alpha`, semilla). Fingerprint distinto → `409`. No hay pickle ni base64. `fp16` castea solo floats; los labels viajan en int64.

Bytes por dirección y por corte = `B·T·D·(2 en fp16 | 4 en fp32)`. Para `B=1`, `T=256`, `D=5120` en fp16: `1·256·5120·2 = 2 621 440` bytes = **2.62 MB**. El test mide el frame entero: 2 621 557 bytes, o sea 117 de header.

**Bytes por corte y tiempo de comunicación por paso (fp16). Los ms son ESTIMACIONES con enlaces supuestos (§4.2), no mediciones.**

| Model | D | fp16 MB | fp32 MB | thunderbolt_bridge 2-way ms | thunderbolt_bridge 3-way ms | gigabit_lan 2-way ms | gigabit_lan 3-way ms | wifi 2-way ms | wifi 3-way ms | cloudflared 2-way ms | cloudflared 3-way ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-3B | 2048 | 1.049 | 2.097 | 2.0 | 4.0 | 18.3 | 36.7 | 172.8 | 345.5 | 918.9 | 1837.7 |
| Qwen2.5-7B | 3584 | 1.835 | 3.670 | 3.2 | 6.5 | 31.7 | 63.5 | 298.6 | 597.2 | 1548.0 | 3096.0 |
| Llama-3.1-8B | 4096 | 2.097 | 4.194 | 3.7 | 7.3 | 36.2 | 72.4 | 340.5 | 681.1 | 1757.7 | 3515.4 |
| Qwen2.5-14B | 5120 | 2.621 | 5.243 | 4.5 | 9.0 | 45.1 | 90.2 | 424.4 | 848.9 | 2177.2 | 4354.3 |
| Qwen2.5-32B | 5120 | 2.621 | 5.243 | 4.5 | 9.0 | 45.1 | 90.2 | 424.4 | 848.9 | 2177.2 | 4354.3 |

### 4.2 Lo medido y lo estimado

**Medido (localhost, Linux, no es una red):** el round-trip HTTP de un stage que no computa casi nada, con `H` de `1×256×5120`, dio una mediana de 14.85 ms en fp16 y 20.20 ms en fp32 en la corrida que está en `test_metrics.json`. En cinco corridas, la mediana de fp32 varió entre 7.3 y 22.5 ms. Es ruido del host, no del protocolo. Un paso completo del toy por HTTP: 4.66 ms de round-trip, de los cuales 3.55 son cómputo del Stage 1.

Hallazgo de la corrida: sin `TCP_NODELAY` en el server, el round-trip de fp16 era de ~110 ms en localhost (Nagle + ACK diferido, porque `http.server` manda headers y body en dos escrituras). Con `disable_nagle_algorithm = True` bajó a lo de arriba. Sin ese fix, el cable fp16 era **más lento** que fp32.

**Estimado (no medido):** la tabla de arriba usa enlaces supuestos: Thunderbolt bridge 10 Gbit/s y RTT 0.3 ms; Ethernet gigabit 940 Mbit/s y 0.5 ms; WiFi 100 Mbit/s y 5 ms; `cloudflared` 20 Mbit/s y 80 ms. Comunicación por paso = `cortes × (RTT + 2 × bytes × 8 / ancho de banda)`. Para Qwen2.5-7B en 2-way, fp16: ~3 ms por Thunderbolt, ~32 ms por LAN, ~300 ms por WiFi, ~1.5 s por `cloudflared`. El domingo el `rtt_ms − server_ms` del cliente reemplaza estas estimaciones.

El cómputo por paso de un 7B en MPS **no lo sabemos**. No hay número para comparar contra la comunicación hasta que corra.

### 4.3 fp16 en el cable

En el toy (fp32 en las dos puntas, solo el cable en fp16): diferencia máxima de grad `4.41e-5`, que es `2.5e-4` del grad más grande. Loss de 5 pasos:

| Paso | fp32 | fp16 |
| --- | --- | --- |
| 1 | 4.655494 | 4.655473 |
| 2 | 4.609935 | 4.609953 |
| 3 | 4.528296 | 4.528257 |
| 4 | 4.480567 | 4.480604 |
| 5 | 4.618268 | 4.618251 |

Diferencia máxima de loss `3.9e-5`; de pesos tras 5 pasos, `3.1e-4`. Con el splitter HF por CLI (cable fp16, modelo chiquito, 8 pasos contra el baseline de un nodo): `7.6e-6`. El modelo real va a estar en bf16 de los dos lados, así que el fp16 del cable no es la peor precisión de la cadena. Sí puede ser rango: fp16 desborda en `65504` y bf16 no. Si una activación de Qwen pasa de eso, aparece `inf`. Por eso existe `--wire fp32`.

## 5. Por qué esquiva el kill-switch de B

El kill-switch de la Opción B ([RFC-02 §3.1](rfc-02-heterogeneous-diloco-mlx-cuda.md)) es de reloj: si el brazo heterogéneo no llega a `L*` antes que la T4 sola, no hay tesis. Eso depende de una corrida de dos horas, de Kaggle y de un margen que el ruido de una corrida única no deja afirmar.

Option C no compite contra la T4 sola. Compite contra **"no se puede"**. La prueba es binaria y se ve en un minuto:

1. `train_single.py` con Qwen2.5-7B bf16 en una Mac → falla (o se va a swap, y se muestra como tal).
2. `stage1_server.py` + `stage0_client.py` en dos Macs → la loss baja.

La paridad (que el split calcula **lo mismo** que un nodo) no se prueba en el escenario con el 7B, porque el 7B no entra en un nodo. Se prueba en el test, con `0.0` en el toy y en el splitter HF, y el domingo con Qwen2.5-0.5B en MPS, que sí entra en un nodo.

Lo que no esquiva: alguien puede decir "con 4 bits entra en una". Es cierto para 7B (sección 3.3). La respuesta es la fila de 32B, y hay que decirla como cuenta, no como demo.

## 6. Prior art, sin maquillaje

El mecanismo no es nuevo. Lo decimos nosotros antes que el jurado:

- **Split learning.** Gupta y Raskar (arXiv:1810.06060) y Vepakomma et al. (arXiv:1812.00564): partir la red en un corte, mandar activaciones para adelante y gradientes para atrás. Es exactamente este protocolo, sin LoRA y pensado para privacidad.
- **Pipeline parallelism.** GPipe (Huang et al., arXiv:1811.06965), PipeDream (Narayanan et al., 2019) y hoy `torch.distributed.pipelining`. Mismo corte, con micro-batches para llenar la burbuja, sobre GPUs homogéneas con NCCL/Gloo. Nosotros no tenemos schedule: un micro-batch a la vez.
- **Petals** (Borzunov et al., arXiv:2209.01188). Bloques del modelo repartidos en servidores por internet, para inferencia **y fine-tuning eficiente en parámetros**: los servidores tienen los bloques congelados, el backward pasa por ellos, y lo entrenable (prompts profundos, adapters) vive del lado del cliente. Es el antecedente más cercano y no hay que esconderlo. Diferencias: en Petals el estado entrenable está en el cliente; acá cada stage es dueño del LoRA de **sus** capas y de su AdamW. Petals está construido sobre PyTorch y no tiene un backend MLX.
- **SWARM parallelism** (Ryabinin et al., arXiv:2301.11913) y el trabajo de training descentralizado en hardware heterogéneo (Yuan et al., arXiv:2206.01288): pipeline sobre dispositivos heterogéneos y poco confiables. Más ambiciosos que esto en tolerancia a fallas.
- **SplitLoRA** (arXiv:2407.00952): split learning + LoRA para LLMs, en paper. Verificar autores e ID antes de citarlo en voz alta.
- **exo.** Parte un modelo entre dispositivos heterogéneos, Macs con MLX incluidas, por capas. El camino maduro es inferencia. Si hoy tiene un modo de entrenamiento, no lo verificamos: se mira antes del pitch, no se afirma.
- **llama.cpp RPC.** Reparte el cómputo de un modelo GGUF entre `rpc-server` remotos. Inferencia.

Lo nuestro, si algo: el corte entre una Mac en MLX y otra máquina en PyTorch con el mismo LoRA, probado a nivel de gradiente (el test de MLX existe y no corrió), un splitter HF que carga cada mitad sin leer la otra, y un demo de capacidad sobre el hardware de una mesa de hackatón. Es ingeniería sobre una idea conocida. Se presenta así.

## 7. Riesgos

1. **Burbuja del pipeline.** Con dos stages y un micro-batch, cada máquina está ociosa mientras la otra computa. Utilización por máquina `≤ 1/n`. GPipe con `m` micro-batches deja una burbuja de `(n−1)/(m+n−1)`; eso requiere mandar el micro-batch `i+1` antes de recibir el gradiente del `i`, y no está construido. Para el demo no importa: el claim es capacidad.
2. **Gradient checkpointing.** La tabla asume checkpointing ON para que 7B entre con aire. Cuesta un forward extra por capa. Está en `hf_split` (`--grad-ckpt`) y el test confirma que no cambia los grads. Sin checkpointing, 7B en 2-way pasa a 8.56/8.92 GiB: también entra.
3. **Gradient accumulation.** El server acumula hasta un `step=true`; `loss_scale = 1/n_micro` viaja en el header. Testeado (`0.0`). Clipping global de la norma del grad **no**: necesita intercambiar un escalar por paso y no está.
4. **`mx.vjp` contra autograd en el corte.** `mx.vjp` pide el cotangente de entrada, así que el Stage 0 de MLX recalcula su forward cuando llega `dL/dH`. Cuesta un forward más; a cambio no guarda activaciones durante la espera de red. El test de paridad MLX↔PyTorch (`< 1e-4`) existe y **no corrió**. Además `stage0_mlx.py` es el toy: un Stage 0 de MLX para Qwen real (sobre `mlx_lm`) no existe. El modelo real en Mac va por PyTorch MPS.
5. **4 bits en MLX contra bitsandbytes en CUDA.** Cuantizadores distintos dan pesos base distintos. Cada stage puede cuantizar a su manera porque nadie comparte pesos base, pero la paridad contra un nodo deja de ser exacta y hay que medirla. No construido.
6. **Desbalance por embedding y `lm_head`.** Con vocab de 152 064, el embedding de 7B son ~1.0 GiB en bf16 y el `lm_head` otro tanto, más los logits. El corte se elige con la columna "balanced", no a ojo.
7. **MPS.** bf16 en MPS necesita macOS reciente; alguna op puede no estar. La primera hora del domingo es esto, con 0.5B.
8. **El OOM de macOS no siempre es un OOM.** La memoria unificada puede irse a swap y el paso tarda minutos en vez de fallar. Si pasa, se muestra la presión de memoria, y se dice "no entrena en tiempo útil", no "OOM".
9. **fp16 en la T4.** Sin bf16 nativo, el stage de la T4 corre en fp16, y Qwen puede desbordar. Se ve como `nan`. Opcional y último.
10. **Red.** Por `cloudflared`, la estimación es ~1.5 s de comunicación por paso (7B, fp16). Para el demo vale Thunderbolt o cable.

### 7.1 Hallazgo en Apple Silicon: precisión fp32 del matmul en la GPU Metal (MacBook Air M5, mlx 0.32.5)

La primera corrida del `unittest` en la Mac dio **22 tests, 21 OK, 1 falla**: `test_mlx_shapes_and_vjp_parity` comparaba el Stage 0 de MLX en su dispositivo por defecto (GPU Metal) contra PyTorch CPU con cota absoluta `< 1e-4`.

| Comparación contra PyTorch CPU | Forward, dif. abs. máx. | Forward, dif. relativa | Grads LoRA, dif. abs. máx. | Grads LoRA, peor dif. relativa por tensor |
| --- | --- | --- | --- | --- |
| MLX en su **CPU** | `1.997e-6` | `4.010e-7` | `2.480e-5` | `1.251e-6` |
| MLX en la **GPU Metal** | `0.013434` | `0.002698` | `0.219318` (grad máx. `45.112`) | `0.009980` |

Relativa = dif. abs. máx. / valor abs. máx. de la referencia.

La causa no es la matemática de `stage0_mlx.py` ni `mx.vjp`: en la CPU de MLX la paridad es estricta. Es la precisión del matmul fp32 en la GPU Metal. Una sola multiplicación 64×64 fp32 contra float64:

| Backend | Dif. abs. máx. vs float64 |
| --- | --- |
| MLX GPU Metal | `0.025755` |
| MLX CPU | `7.158e-6` |
| PyTorch CPU | `7.158e-6` |

**Fix del test.** `test_mlx_shapes_and_vjp_parity` ahora (a) exige paridad estricta `< 1e-4` absoluta en la CPU de MLX y (b), si hay GPU Metal, corre también ahí con tolerancia relativa documentada `< 2%` en forward y en grads LoRA, y registra las difs. absolutas y relativas medidas más la sonda del matmul 64×64. Después del fix, en la Mac: **22/22 OK, 0 fallas, 0 skips**. En Linux sigue **22 tests, 21 OK, 1 skip** (sin `mlx`).

**Qué implica.** Un Stage 0 en MLX sobre GPU Metal entrega gradientes LoRA que difieren de PyTorch en hasta ~1% relativo por tensor en este toy. No es un bug de lógica, pero la paridad exacta entre backends no se puede afirmar en GPU Metal; para comparar gradientes entre backends conviene MLX CPU o una tolerancia relativa explícita. Falta medir si el mismo efecto aparece en PyTorch MPS y en un Qwen real.

## 8. Domingo, hora por hora

| Hora | Christian | Mauro |
| --- | --- | --- |
| 9:00–9:30 | `unittest` en las dos Macs, **con** el test de MLX corriendo (no skip). Techo de Metal leído y anotado | Thunderbolt bridge o cable, IPs, `ping`. Toy 2-Macs del runbook §2 |
| 9:30–11:00 | Qwen2.5-0.5B en MPS: `train_single.py` en una Mac contra el split en dos, mismo LoRA, 10 pasos. Las curvas tienen que coincidir dentro de bf16 | Logger: guardar las líneas JSON de los dos lados; vista de terminal lado a lado para el video |
| 11:00–12:30 | Qwen2.5-7B bf16: `train_single.py` (tiene que fallar o hacer swap) y el split `K=14` (tiene que entrenar 20 pasos). Memoria de cada Mac anotada | Si sobra: Kaggle como Stage 0 por `cloudflared` (opcional). Si no, se descarta sin culpa |
| 12:30–13:00 | Buffer. No se agregan features | Igual |
| **13:00** | **Go / no-go** (abajo) | |
| 13:00–13:30 | Comer | Igual |
| 13:30–15:30 | Si GO: 100 pasos del 7B en dos Macs con datos reales, la curva de loss es la slide. Si queda tiempo, el stage del medio HF (~1 h) para 3-way | Dashboard mínimo o terminal grande. Slide de memoria con la tabla de la calculadora |
| 15:30–16:30 | Video de respaldo: un nodo falla, dos nodos entrenan | Guion: capacidad, no velocidad. Prior art dicho por nosotros |
| 16:30–17:30 | Dejar de tocar código | Dos pasadas del pitch de 3 minutos |
| 17:30–18:00 | Freeze. Cables, IPs en papel | Hotspot, batería |

**Gate de las 13:00.**

- **GO:** el split del 7B en dos Macs hizo ≥ 20 pasos con la loss bajando, y `train_single.py` del 7B falló (o hizo swap) de forma reproducible. Además la paridad del 0.5B cerró.
- **CONDICIONAL:** el 7B en split anda pero el single no falla limpio (swap lento). Se sigue, y en el pitch se dice "no entrena en tiempo útil" con el número de segundos por paso, no "OOM".
- **NO-GO:** el 7B no corre en MPS por algo que no es memoria, o la paridad del 0.5B no cierra. Lo que queda es el toy y la calculadora, que no es una prueba binaria: se vuelve a la regla de la [matriz](decision-matrix-option-a-vs-b.md).

## 9. Jurado

| Jurado | Qué le importa | Qué le mostramos |
| --- | --- | --- |
| Marcos Nils | Contrato chico, herramienta | Dos endpoints, un frame binario, un `409` si el contrato no coincide |
| Nico Bevacqua | Que la demo y el número sean lo mismo | La memoria en pantalla mientras corre; la tabla de la calculadora con sus supuestos |
| Fede Molina | Por qué le importa a alguien que no entrena modelos | "Dos laptops que no podían, juntas pueden" |
| Gonto y Gadi | Producto o anécdota | Hoy es un mecanismo conocido sobre hardware de consumo. Producto sería sumar máquinas a un fine-tune sin pensar en capas. No se vende una empresa el domingo |
| Fefo Miras | Si es más rápido, si ya existe | No es más rápido, y lo decimos. Ya existe en Petals y en split learning; lo decimos también |

## 10. Qué no es

No es un speedup. No es un parche de personalidad ni algo que toque refusals. No es un pipeline con schedule; es un micro-batch a la vez. No entrena en 4 bits todavía. No corrió en una Mac todavía.
