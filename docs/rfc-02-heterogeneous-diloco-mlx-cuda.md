# RFC-02 · LoRA-DiLoCo heterogéneo (MLX ↔ PyTorch/CUDA)

- **Estado:** propuesto
- **Fecha:** 2026-12-12
- **Equipo:** Christian Rojas, Mauro Tapia (Rewind)
- **Evento:** Ship BA, domingo 13/12/2026. Build 9:00–18:00. Pitches 18:30–20:00.
- **Código:** `spikes/option-b-diloco-mlx-cuda/` (el test de ese directorio es la definición ejecutable de este RFC)

[LoRA](../brain/04-conceptos/glosario.md), en el glosario, es el parche chico `B·A`. Acá no se hornea un rango 1 a partir de una dirección: se **entrena** un LoRA repartido entre máquinas que no comparten framework ni red decente.

## 1. Problema y diferencial

El problema real: fine-tunear un modelo de pesos abiertos sin un clúster con InfiniBand. El hardware que tenemos el domingo es el de una mesa de hackatón:

- 2 Macs Apple Silicon, training en `MLX` sobre Metal
- 1 NVIDIA T4 gratis de Kaggle, training en `PyTorch/CUDA`
- la red del coworking, o sea HTTP, sin puertos de entrada en Kaggle

`exo` junta devices (el camino maduro es inferencia entre Macs, en MLX). No corre un outer optimizer de training, y no acepta un pseudo-gradiente calculado por un worker PyTorch. OpenDiLoCo (Prime Intellect) es DiLoCo de verdad, todo PyTorch, pensado para GPUs homogéneas; el payload es el modelo, no un adapter, y no hay un worker MLX del otro lado.

El hack de este proyecto es el puente. Un paso de AdamW en Metal y un paso de AdamW en CUDA producen tensores que **no** se pueden promediar hasta que alguien define el nombre canónico, el layout y la transpuesta. Ese alguien es `tensor_bridge.py`. El coordinator que los promedia no importa PyTorch ni MLX: es NumPy detrás de tres endpoints.

Lo que no es el diferencial: “inventamos DiLoCo”. El outer step es el de Douillard et al. (arXiv:2311.08105). Lo que es el diferencial: ese outer step, restringido a las matrices LoRA, comiendo a la vez un delta de MLX y uno de CUDA, sobre HTTP, con un modo async para que la T4 no espere a la Mac más lenta.

## 2. Matemática

Hay dos relojes. Confundirlos es el error de implementación del domingo.

### 2.1 El inner step no cambia

El worker `i` tiene una copia de los parámetros LoRA `θ` y corre **AdamW común** durante `H` pasos, en su backend. No hay all-reduce, no hay cambio en el backward, no se manda el estado de Adam.

Notación, un parámetro a la vez (cada matriz LoRA va por la suya):

- `g = ∇_θ L_i(θ)` en el minibatch local
- `m ← β1 m + (1-β1) g`
- `v ← β2 v + (1-β2) g²`
- decaimiento desacoplado: `θ ← θ (1 - α λ)`
- `θ ← θ - α · m̂ / (√v̂ + ε)` con la corrección de sesgo de siempre (`β1=0.9`, `β2=0.999`, `ε=1e-8`)

Eso es `torch.optim.AdamW(foreach=False)`. `adamw.py` replica esa fórmula y el test lo compara a `< 1e-6` en un paso. En la Mac, el backward del juguete corre en Metal (`mlx.core` / `mlx.nn`); el update de AdamW usa la misma función, porque el estado LoRA pesa megabytes y el matmul es lo que tiene que estar en la GPU. En la T4, el worker usa `torch.optim.AdamW` directo.

El estado `(m, v)` se queda en el worker. Este spike **reinicia** Adam en cada outer round (objeto nuevo cada `H` pasos). El paper lo arrastra entre rondas. Arrastrarlo es un cambio chico y más fiel; no toca el puente. No se comunica nunca.

### 2.2 El outer step es lo único que DiLoCo cambia

Cada `H` pasos el worker calcula el pseudo-gradiente contra los pesos con los que **arrancó** la ronda, no contra los que el servidor tenga ahora:

```
Δθ_i = θ^(base) - θ_i^(H)
```

El signo es el de un gradiente: el descenso movió `θ` para abajo, así que `Δθ` apunta para el mismo lado. Mandar `θ_local - θ_global` invierte el outer step y la loss sube. El test del FedAvg traba el signo: con `μ = 0` y `η = 1`, el resultado es el promedio de los pesos locales, no el de los deltas con el signo al revés.

El servidor agrega y aplica Nesterov como `SGD(nesterov=True)` de PyTorch (la fórmula del usuario, y la del paper):

```
v^(0) = 0
v^(t+1) = μ v^(t) + Δ_avg
θ^(t+1) = θ^(t) - η (μ v^(t+1) + Δ_avg)
```

No es momentum heavy-ball (`θ ← θ - η v`). Heavy-ball usa `v` solo; Nesterov usa `μ v + Δ` y por eso el primer paso, con `v` frío, tiene coeficiente `η (1+μ)`. Con los defaults `η = 0.7` y `μ = 0.9` ese coeficiente es **1.33**: el primer outer step pasa de largo el promedio de los pesos locales. Es la fórmula, no un off-by-one. Si el run real diverge en el paso 1, se baja `η` antes de tocar `μ`.

Implementación: `nesterov_update` en `outer_opt.py`. El test la compara contra la cuenta a mano en `< 1e-12`.

### 2.3 Quién pesa en el promedio

DiLoCo original promedia uniforme porque los workers son iguales y hacen los mismos pasos. Acá no.

**Sync** (quorum). Se espera a `q` workers distintos cuyo `base_step` es el step actual. Un delta de un step viejo se acepta y no se aplica. Con throughputs `τ_i > 0`:

```
w_i = τ_i / Σ_j τ_j
Δ_avg = Σ_i w_i Δθ_i
```

`τ` es tokens/s en el modo real y examples/s en el juguete. Con `μ = 0`, `η = 1` y pesos que suman 1:

```
θ^(t+1) = Σ_i w_i θ_i^(H)
```

porque `θ - Σ w_i (θ - θ_i) = Σ w_i θ_i`. El test HTTP lo verifica con pesos 3:1 y tolerancia `< 1e-5` (el cable es float32).

**Async** (la T4 no espera). Cada POST se aplica en el momento. El handler no se queda bloqueado: cloudflared y Kaggle cortan un request largo, y además ese bloqueo es exactamente lo que este modo existe para evitar. La staleness es

```
σ_i = t_server - t_base,i     (σ_i ≥ 0)
fresh_i = 1 / (1 + λ σ_i)     (λ = 1 por default)
```

El peso relativo es `w_i ∝ τ_i fresh_i`. El delta promediado se multiplica después por `Σ w_i fresh_i`. Con un solo worker fresco (`σ = 0`) el factor es 1 y el delta entra entero. Con un solo worker de staleness `σ` el delta entra dividido por `1 + λσ`. El test cubre `σ = 3`, `λ = 1`: el paso es un cuarto del delta.

Con `--async-buffer 1` (el default) cada submission es su propio outer step, así que dos deltas no se mezclan en el mismo promedio: el que llega, se aplica. Mezclar Mac y T4 en **un** paso es el modo sync. El modo async cambia el tradeoff a propósito: la T4 encadena rondas mientras la Mac todavía está en sus `H` pasos, y el delta viejo pega más flojo.

### 2.4 Qué viaja por el cable

Solo `A` y `B`. Para Qwen2.5-0.5B (`hidden=896`, 24 capas, `q_proj` 896×896, `v_proj` 128×896), rango 8, solo `q_proj` y `v_proj`:

```
por capa:  8·(896+896) + 8·(896+128) = 22 528
total:     24 · 22 528 = 540 672 parámetros
fp32:      2.16 MB
fp16:      1.08 MB
```

El modelo en bf16 anda por 1 GB. Un pseudo-gradiente denso sería de ese orden, cada `H` pasos. El de LoRA entra en un POST.

El formato canónico es el de PEFT, float32, después de sacar el prefijo `base_model.model.` y el nombre del adapter (`.default`):

| | Nombre | Shape |
| --- | --- | --- |
| Cable / PyTorch | `<módulo>.lora_A.weight` | `(r, in)` |
| Cable / PyTorch | `<módulo>.lora_B.weight` | `(out, r)` |
| MLX | `<módulo>.lora_a` | `(in, r)` = transpuesta de A |
| MLX | `<módulo>.lora_b` | `(r, out)` = transpuesta de B |

Las dos transpuestas salen de `mlx_lm.tuner.lora.LoRALinear`: el forward es `linear(x) + scale · (x @ lora_a) @ lora_b`, y el fuse suma `(scale · lora_b.T) @ lora_a.T` a un peso `(out, in)`. Eso es `scale · B @ A` en PEFT. El test de paridad hace las dos cuentas y exige `< 1e-6`.

`LoRASwitchLinear` (MoE) usa otro eje de rank. Este puente lo rechaza. DoRA y rsLoRA también quedan afuera: el `scale` no es uniforme y no viaja en el archivo.

El `.npz` guarda `t0…tN` más un manifest JSON (`shipba-diloco-npz-v1`) porque un nombre con puntos no es un nombre de array. Hay float16 en el serializer; el test de `< 1e-6` es float32. float16 no pasa ese umbral y no se usa para decidir paridad. `safetensors` entra si el paquete está instalado; si no, el camino es el npz.

El `scale` es `lora_alpha / r` de los dos lados. Si una Mac usa el default histórico de MLX (`scale = 20`) y la T4 usa `alpha / r`, el promedio mezcla unidades. El domingo se escribe el número en los dos comandos y no se “deja el default”.

## 3. Los tres riesgos que el jurado va a tocar

### 3.1 Wall-clock, en serio

La pregunta de Fefo y de Nico no es “¿DiLoCo converge?”. Es “¿llega antes que la T4 sola?”. Tres brazos, misma init de LoRA, mismo set de validación, misma loss objetivo `L*` registrada **antes** de cronometrar:

| Brazo | Quién entrena | Outer step |
| --- | --- | --- |
| 1 | T4 sola | AdamW continuo, sin outer step. Es “usar la GPU y ya” |
| 2 | 2 Macs MLX | sync, quorum 2, mismo `H` y mismo `(η, μ)` que el brazo 3 |
| 3 | 2 Macs + T4 | **async**. La T4 no espera |

Se mide segundos de reloj de pared hasta validation loss `≤ L*`. `L*` sale de un pilot de la T4: una loss a la que ella llega en unos 10–15 minutos. Después no se mueve.

El stream de training se parte por worker en los brazos 2 y 3 (shard intercalado, sin repetir el batch). Contar dos veces el mismo token y llamarlo throughput es el otro modo de mentir. El brazo 1 lee el stream solo, a su velocidad.

Modelo del domingo: Qwen2.5-0.5B, no un 7B. Tiene que entrar en una MacBook Air y terminar un brazo en la ventana 13:30–15:30. `H = 50` en el benchmark. `H = 5` es el juguete del spike; con ese `H` el HTTP domina y el número no sirve para el slide.

**Kill-switch.** Si el brazo 3 no llega a `L*` antes que el brazo 1, no se dice speedup. Van los tres números igual. “Más throughput efectivo pero peor loss” tampoco es un speedup: la métrica pre-registrada es el reloj hasta `L*`. Un margen menor a ~15% se muestra como número y no se pronuncia como victoria; el ruido de una corrida única no da para un adjetivo.

Diagnóstico, solo si el brazo 3 pierde: una T4 con quorum 1 y el mismo outer step. Si eso ya es más lento que el AdamW continuo, el outer optimizer es el problema, no el puente ni las Macs. No es un cuarto brazo obligatorio.

El spike sintético ya corre y **no** es esta medición. En CPU, FedAvg (`η=1`, `μ=0`, `H=5`, dos workers, los mismos datos) baja la validation loss `1.394 → 0.764 → 0.299 → 0.246`. Con `η=0.7`, `μ=0.9` baja `1.394 → 1.359 → 0.893 → 0.352`. Sirve para ver que el outer step no está al revés. No sirve para decir que un pool heterogéneo es más rápido.

### 3.2 NAT de Kaggle

Kaggle no tiene puertos de entrada. Ningún worker abre un socket a escuchar. Los tres son clientes:

1. `GET /weights`
2. `H` pasos locales
3. `POST /submit_delta`
4. poll a `GET /status` hasta que `outer_step` pase el `base_step` con el que arrancaron

El coordinator vive en una Mac. `cloudflared tunnel --url http://localhost:8000` le pone una URL pública de salida. La T4 solo necesita HTTPS de salida. El POST responde enseguida a propósito: un long-poll dentro del POST lo mata el proxy.

La URL del túnel es una capability. Quien la tiene escribe deltas. No va al slide, y se regenera si se cae el proceso. Plan B de red: hotspot del teléfono. Plan C de la demo: el video grabado a las 16:30, más el juguete sintético en localhost, que no necesita a Kaggle para mostrar el puente.

### 3.3 Paridad entre frameworks

Tres cosas, las tres testeadas:

1. **Nombre.** `base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight` y `model.layers.0.self_attn.q_proj.lora_a` caen en la misma clave canónica. Si falta una matriz o sobra una, el coordinator responde 400. Mejor un 400 que un promedio silencioso de conjuntos distintos.
2. **Dtype y archivo.** float32 en el `.npz` del spike. El hash SHA-256 del estado público va en `/status` y en el header del npz. Los dos workers del test de punta a punta tienen que ver la misma secuencia de hashes en los tres pulls (`steps 0, 1, 2`).
3. **Transpuesta.** A y B, las dos. El gradiente del layout MLX, comparado con autograd de PyTorch en float64, también cierra en `< 1e-6`. Un puente que da la vuelta `T` y `T` y se olvida de un factor pasa el round-trip y falla este test. Por eso existen los dos.

## 4. Jurado

Ninguno se presenta como gente de ML. La frase que tiene que quedar es: “el pseudo-gradiente de un LoRA pesa 2 MB, y una Mac y una T4 lo pueden promediar por HTTP”. El Nesterov se muestra si alguien pregunta cómo, no en el primer minuto.

| Jurado | Qué le importa de esto | Cómo se lo mostramos |
| --- | --- | --- |
| Marcos Nils (Dagger, ex Vercel) | Una herramienta con contrato, no un paper | Tres endpoints y un dashboard que se mueve mientras hablamos. Si el túnel está muerto, no hay herramienta |
| Nico Bevacqua (Ramp) | Que la demo y el número sean la misma cosa | La tabla de tres brazos en el slide, con reloj, antes de cualquier adjetivo |
| Fede Molina (NXTP) | Por qué le importa a alguien que no va a entrenar un modelo | “Fine-tunear un modelo abierto con la compu que ya tenés y una GPU prestada, sin clúster” |
| Gonto y Gadi | Si esto es un producto o una anécdota | Hoy es el puente. El producto sería poder sumar una Mac a un training ajeno sin instalar CUDA. No se vende una empresa el domingo |
| Fefo Miras (Pluggy, Muun) | Si es más rápido de verdad | El kill-switch de la sección 3.1, dicho por nosotros antes de que lo pida |

## 5. Domingo, hora por hora

La decisión de arrancar en B o en A ya está tomada el sábado a la noche (ver la matriz). Este reloj asume B. Si a las 9:10 el túnel que anoche andaba no levanta, se corta B y se escribe A: no se “intenta una vez más” a las 11.

| Hora | Christian | Mauro |
| --- | --- | --- |
| 9:00–9:20 | Test del spike en `OK`. Sesión de Kaggle **abierta ya**, GPU asignada, aunque el benchmark sea a la tarde | Coordinator, cloudflared, URL en papel, dashboard en el browser |
| 9:20–11:30 | Smoke de Qwen2.5-0.5B: un outer step de `H=5`, MLX en una Mac y PyTorch en la T4, mismo `r=8`, mismo `scale`, mismos módulos. El hash del coordinator tiene que cambiar y los dos tienen que poder seguir | Script de 90 segundos del juguete sintético en localhost. Es la demo si Kaggle se cae a la hora del pitch. No usa la palabra speedup |
| 11:30–13:00 | Pilot de la T4 sola. Elegir `L*` y anotarlo. Congelar modelo, `H=50`, semilla, `η`, `μ`, lista de módulos | Logger de los tres brazos: hora de inicio, val loss, hora en que cruza `L*` |
| 13:00–13:30 | Comer. No se toca el path de la demo | Igual |
| 13:30–15:30 | Brazo 1, después brazo 3 (async, las tres máquinas), en ese orden: si la T4 se cae, al menos existe el baseline | Brazo 2 (dos Macs) en paralelo si la red da. Si no, apenas Christian suelta la T4 |
| 15:30 | Kill-switch. Los tres números se escriben en la slide aunque hayamos perdido | Misma tabla, en el guion, en voz alta |
| 15:30–16:30 | Si ganó: una curva de loss contra reloj. Si no: la tabla, y el puente como el hecho, sin el adjetivo | Cortar cualquier frase de speedup que haya quedado en el guion |
| 16:30–17:30 | Dejar de cambiar hyperparameters | Video de respaldo del dashboard y dos pasadas del pitch de 3 minutos |
| 17:30–18:00 | Se deja de programar | WiFi del venue, hotspot, URL, notebook de Kaggle vivo |
| 18:30–20:00 | Pitch | La máquina del dashboard |

## 6. Checklist del sábado (60 minutos)

El procedimiento con los comandos está en `spikes/option-b-diloco-mlx-cuda/README.md`. Las tres casillas:

1. `python3 -m unittest test_diloco_spike.py` en `OK`. Incluye el round-trip `< 1e-6`.
2. Dos procesos, backends distintos, `outer_step == 3` contra el coordinator de la Mac.
3. Un POST desde Kaggle a través de `cloudflared`. Si la cola de GPU se come los 15 minutos, la casilla queda roja hoy, no mañana.

Una casilla roja y el domingo a las 9:00 es la Opción A. El benchmark de wall-clock no es una de estas casillas.

## 7. Qué no es

No es un parche de personalidad ni un rank-1 horneado desde una dirección: eso es la Opción A, en el RFC original. No se publica nada que quite un refusal. No es un clúster, no promete un speedup que el reloj no haya mostrado, y el juguete sintético no se presenta como el resultado.
