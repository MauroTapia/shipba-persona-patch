# Matriz · Opción A vs Opción B

- **Fecha:** 2026-12-12
- **Para:** Christian Rojas y Mauro Tapia, sábado a la noche / domingo 9:00
- **A:** `gdb` para LLMs. El rank-1 weight patcher del [RFC original](../brain/01-proyecto/rfc.md): una dirección en el residual stream, un [LoRA de rango 1](../brain/04-conceptos/glosario.md) que se hornea sin entrenar, demo de toggle.
- **B:** LoRA-DiLoCo heterogéneo. [RFC-02](rfc-02-heterogeneous-diloco-mlx-cuda.md). Dos Macs en MLX y una T4 de Kaggle en PyTorch, un solo outer step, HTTP.

## Regla

El sábado a la noche se elige qué se **construye** el domingo. A las 15:30 ya no se cambia de producto.

**B, domingo 9:00, solo si las tres casillas del spike están verdes:**

1. `python3 -m unittest test_diloco_spike.py` en `OK` (round-trip MLX↔PEFT `< 1e-6` incluido).
2. Dos backends llegan a `outer_step == 3` contra el coordinator local.
3. Kaggle completó un POST a través de `cloudflared`.

Si la 3 está roja, el domingo es A. El demo de B depende de ese camino y no hay una segunda mañana para descubrirlo. Reintentar el túnel a las 11 es cómo se pierde el día.

**A las 15:30 no se reescribe A.** Si B arrancó y el brazo heterogéneo no llega a `L*` antes que la T4 sola, se muestran los tres números y no se dice speedup. El puente sigue siendo el hecho. Pivotear a A a esa hora exige un demo de A ya grabado; hoy A no tiene código en el repo.

El speedup no es una casilla del sábado. Medirlo en el juguete sintético y subirlo al slide es peor que no tener número.

## Tabla

| | A · rank-1 / gdb | B · LoRA-DiLoCo MLX↔CUDA |
| --- | --- | --- |
| Diferencial | Los papers mostraron la perilla. El producto es la herramienta que la encuentra, la saca y mide el costo. El ataque “esto ya está hecho” ya tiene respuesta en el [guion](../brain/06-pitch/preguntas.md), y es el ataque principal | El outer step no es nuevo. El puente sí: exo no mete un delta de PyTorch en un paso de MLX, OpenDiLoCo no tiene worker MLX. Es más difícil de despachar con “ya existe” |
| Probabilidad y varianza | Media-alta, varianza baja. El piso es una demo determinística (toggle de un parche precalculado) si el detector del prototipo de 1B se replica en el modelo del domingo | Bimodal. Techo más alto si la tabla de tres brazos es real y el dashboard está vivo. Piso más bajo: túnel caído, o una tabla que no gana y un jurado que se queda con el silencio |
| Marcos Nils | Le queda la metáfora. Un parche que se prende como un plugin, contrato chico, algo que un SWE de devtools puede recorrer | Le queda el contrato de tres endpoints, si anda en vivo. Un slide de Nesterov sin el dashboard es un paper, y no es su premio |
| Nico Bevacqua | La demo puede ser grabada y seguir siendo honesta: el parche es una función de los pesos, no de la red del venue | Va a pedir el reloj. La sección 3.1 del RFC-02 es la respuesta. Una curva de loss sin eje de tiempo le confirma que el número está cocinado |
| Fede Molina | “Antivirus de fine-tunes” se repite en una frase. Entra en un inversor que no va a preguntar qué es un residual stream | “Entrenar sin clúster, con la Mac y una GPU prestada” también entra, en una frase. El Nesterov no. Si el pitch se va a la fórmula, se lo pierde |
| Gonto y Gadi | Historia de producto. La ambición cabe en “esto se lo corrés a un adapter de Hugging Face y te dice si se pudrió” | Les va a sonar a proeza de ingeniería. La pregunta que sigue es “¿y esto qué es cuando termina la hackatón?”. La respuesta honesta: hoy el puente, no una empresa |
| Fefo Miras | Puede decir que el resultado ya estaba publicado. La defensa es la herramienta y el costo en capacidad, medidas, con intervalo | Puede decir que no es más rápido. Si lo es, B gana esta mesa. Si no lo es y lo decimos nosotros con la tabla, se sobrevive. Si lo decimos sin la tabla, no |
| Build de 9 horas | Hay que escribir el patcher, el eval y la demo. El RFC y el prototipo de 1B existen; el código de producto no. Cabe, y no depende de Kaggle | El spike ya corre. El domingo es un modelo de 0.5B, tres brazos, y no inventar formato. El riesgo es el tiempo de GPU, no el de diseñar el protocolo |
| Demo en vivo | Se puede correr offline. El video de respaldo es el mismo camino. El WiFi del venue no es una dependencia | Depende de una URL de Cloudflare, de una sesión de Kaggle que no se duerma, y de dos Macs en la misma red. El juguete en localhost salva el puente y no salva el claim |
| Control | Dirección aleatoria de la misma norma, KL, MMLU/GSM8K en subconjunto. El jurado ve “se fue lo malo y no se puso más tonto” | Tres brazos, `L*` pre-registrado, datos sin duplicar, mismos hiperparámetros de LoRA. El jurado ve una tabla. Si la tabla no está, no hay control: hay una anécdota |
| Wow | El mismo prompt, parche apagado y parche prendido. Se entiende sin que nadie explique DiLoCo | El contador de outer step moviéndose con una Mac y una T4 en pantalla, y al lado el número de reloj. Sin ese número el wow es un dashboard |

La página del evento también lista a Mathi Caramutti. Mismo tipo de pregunta que Gonto: si la historia cierra, no si el momentum es 0.9.

## Cómo se lee

A es el piso. Una demo que sobrevive al venue y una frase que un inversor repite. El costo es el ataque de “ya está publicado”, que este jurado puede comprar si la herramienta no se siente usable en los tres minutos.

B es el techo. El diferencial técnico es real y está testeado a nivel del puente; falta el número de reloj, que es lo único que convierte el puente en una tesis. La varianza la pone la red y Kaggle, no la matemática del spike.

Por eso la regla de arriba no es un empate. **Default del domingo: A, salvo que el sábado a la noche las tres casillas estén verdes.** Con las tres verdes, B es la apuesta, porque el código que ya corre es el de B y reescribir A “por las dudas” tira a la basura el único diferencial que este jurado no puede googlear en el pitch.

## Qué se anota a las 22:00

Una línea en `brain/08-bitacora/`, con las tres casillas y la elección. El domingo a las 9:00 se lee esa línea. No se rediscute con el coordinator a medio levantar.

## Agregado · Opción C (split-layer LoRA)

- **C:** LoRA partido por capas entre dos o tres máquinas de 16 GB. [RFC-03](rfc-03-split-layer-lora-sharding.md). Spike en `spikes/option-c-split-lora/`. Por el cable va `H_K` y vuelve `dL/dH_K`; nadie promedia nada.

| | C · split-layer LoRA |
| --- | --- |
| Diferencial | Bajo como idea: es split learning / pipeline, y Petals ya hace fine-tuning de adapters a través de bloques remotos. Lo nuestro es el demo de capacidad sobre dos Macs y el splitter que carga cada mitad sin leer la otra. Se dice antes de que lo pregunten |
| Probabilidad y varianza | Media, varianza media. El piso es el toy más la calculadora, que no es una prueba. El techo es "una Mac no puede, dos sí" en vivo. Depende de MPS con un 7B en bf16, que no corrió |
| Marcos Nils | Contrato chico: `POST /step`, `GET /health`, frame binario, `409` si el contrato no coincide |
| Nico Bevacqua | La tabla de memoria viene de un script con los supuestos escritos. La memoria se ve en pantalla mientras corre |
| Fede Molina | "Dos laptops que solas no podían, juntas pueden." Entra en una frase |
| Gonto y Gadi | Mecanismo, no empresa. Igual que B |
| Fefo Miras | "¿Es más rápido?" No, y no se dice. "¿Ya existe?" Sí. "¿Y si cuantizás?" El 7B en 4 bits entra en una Mac sola (7.01 GiB según la calculadora); el argumento de escala es 32B en 4 bits, que no está construido |
| Build de 9 horas | Protocolo, toy, splitter HF y calculadora ya corren en Linux (22 tests, 21 OK, 1 skip de MLX). Falta todo lo que es Mac: MPS, MLX, el 7B real |
| Demo en vivo | Thunderbolt o cable entre dos Macs. No depende de Kaggle ni del WiFi. `cloudflared` es opcional |
| Control | La paridad con un nodo se prueba donde un nodo existe: `0.0` en el toy y en el splitter HF (CPU), y Qwen2.5-0.5B en MPS el domingo. En el 7B, por definición, no hay un nodo contra qué comparar |
| Wow | Un proceso que se queda sin memoria al lado de dos que bajan la loss |

**Por qué no tiene el kill-switch de B.** B necesitaba ganarle en reloj a la T4 sola. C no compite en reloj: compite contra "no entra". Es binario y se ve en un minuto.

**Regla para C el domingo**, en el mismo formato que B: C a las 9:00 solo si el sábado a la noche (1) el `unittest` del spike da `OK` en una Mac con el test de MLX corriendo, no salteado, y (2) el toy de dos Macs del runbook bajó la loss por la red. El 7B se prueba el domingo 11:00 y el gate es a las 13:00 (RFC-03 §8). Si a las 13:00 no hay "un nodo falla, dos entrenan", C no tiene demo y se aplica la regla de arriba entre A y B.
