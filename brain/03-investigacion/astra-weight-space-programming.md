# Astra y el parche de rango 1

Nota de síntesis. Los números salen de los posts, no de una corrida nuestra. El glosario de [dirección](../04-conceptos/glosario.md#el-modelo-por-dentro), [parche](../04-conceptos/glosario.md#intervenciones), [KL](../04-conceptos/glosario.md#métricas) y [loops](../04-conceptos/glosario.md#weight-space-programming) está linkeado para no redefinirlos.

El apodo "GPT con Astra" apunta a este trabajo de MIT CSAIL. No es el evento Astra Commons ni la Astra Fellowship.

## Qué hizo el blog

[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (Rikiya Takehi y Jayden Teoh, contribución igual; Alex Zhang; Omar Khattab; MIT CSAIL; 2 de noviembre de 2026).

Le pidieron a GPT-6 Astra que mejore Qwen3.5-0.8B en matemática sin gradientes y sin loop de entrenamiento. El modelo, con thinking prendido, se traba: repite y se come el tope de tokens. La ficha de Qwen ya avisaba de esos loops. Astra los rastreó hasta una dirección escrita por los MLP de las capas 15 y 19, y la restó de 64 columnas de salida de `down_proj` en cada capa. Son 131.072 pesos: el 0,016% de un modelo de 0,8 mil millones.

Evaluación del blog, que Astra no ve. Thinking prendido, tope 32.768 tokens, mismo muestreo antes y después (temperatura 0,6, top-p 0,95, top-k 20, presence penalty 1,5):

| | MATH-500 | GSM8K | IFEval | Choque con el tope en MATH-500 |
| --- | --- | --- | --- | --- |
| Base | 7,9% | 13,8% | 21,0% | 93,0% |
| Editado, 50 pasadas hacia adelante | 48,1% | 67,1% | 62,3% | 33,1% |

Con 10 o 25 pasadas el loop casi no se va (el choque con el tope sigue en 87,2% y 86,4%). El salto aparece a las 50.

Gemma 3 270M casi no loopea (8,5% de respuestas al tope). Ahí Astra no mejora MATH-500 de una manera que el propio post dé por sentada: la base está en 6,8 y la edición de 50 pasadas en 7,0. El máximo de esa tabla es 7,7. Sacar un obstáculo deja ver una capacidad que ya estaba. No la crea.

## Qué mostró la réplica

[A closer look](https://zhi0467.github.io/posts/2026/post6/) (Zhi Wang, Brandon Hsu, Tianhao Wang, Mikhail Belkin; UC San Diego; 13 de noviembre de 2026). Código: [Zhi0467/astra-weight-edit-as-steering](https://github.com/Zhi0467/astra-weight-edit-as-steering).

La lectura de ellos: Astra no descubrió un optimizador nuevo. Armó un steering de activaciones que depende del contexto, con pares sintéticos cortos (texto que loopea contra texto que no).

Sobre la salida del MLP, sin bias, empujar las activaciones y editar la matriz es la misma cuenta. Si `x = W h` es lo que el MLP escribe en el residual stream:

- en activaciones: `x' = x − (sᵀ x) v`
- en pesos: `W' = W − v sᵀ W`

`v` dice para dónde empujar. `s` dice con qué fuerza, y esa fuerza depende de la activación del momento (el contexto). No es lo mismo que restar `γ v` con `γ` fijo: eso no se hornea como un solo producto, y además empuja igual en todos los tokens.

Astra elige `s = α v`. Queda:

`W' = W − α v vᵀ W`

`v` se normaliza. En cada capa dirigida, `v` es la diferencia de medias del residual en los últimos 36 tokens del texto negativo menos el positivo, promediada entre pares. Es el mismo gesto que la diferencia de medias del [RFC](../01-proyecto/rfc.md), aplicada a "está loopeando" en vez de "está desalineado".

Con `α = 1` y `v = r̂`, la fórmula es la del RFC:

`W' = W − r̂ (r̂ᵀ W)`

Eso es un LoRA de rango 1 con `B = −r̂` y `A = r̂ᵀ W`. En el residual stream, `α = 1` es la ablación direccional de Arditi et al. (2024): ver [papers](papers.md). En la réplica, el steering de Astra que reportan como baseline usa `α = 4` (`s = 4v`), no `α = 1`. `α` es una perilla; el RFC fija la ablación completa.

Si `s` no es paralelo a `v`, sigue siendo rango 1 (`B = −v`, `A = sᵀ W`) pero ya no es una proyección. Es el [vector de sensado](../04-conceptos/glosario.md#weight-space-programming): se entrena aparte, con los pesos congelados. Con 32 pares, unlikelihood baja la tasa de loops de 27,2% (`s = α v`) a 6,5%. Corrective next-token prediction, en el mismo corte, llega a 10,9%. El 27,2% no es el modelo pelado: es el steering de Astra con 32 pares. Definición de loop en ese post: una secuencia de 30 tokens que aparece al menos 20 veces.

La variante del blog que toca solo 64 columnas no es la matriz completa. En el setup de la réplica, esa variante llega a 60,2% de accuracy y 29,6% de tasa de loops, contra 57,7% y 29,5% del `s = 4v` sobre la salida entera, con los cuatro pares originales.

## No mezclar los dos tableros

Son experimentos distintos. Restar un número de uno con un número del otro no dice nada.

| | Blog (Takehi et al.) | Réplica (Wang et al.) |
| --- | --- | --- |
| Qué se reporta como éxito | MATH-500, GSM8K, IFEval, de test | Accuracy en 576 problemas de GSM8K y 576 de MATH, de entrenamiento (1.152) |
| Thinking | Prendido, tope 32.768 | Prendido contra apagado |
| Edit | 64 columnas, capas 15 y 19 | `s = 4v` en la salida del MLP; el sensado se entrena aparte |
| Cifra que suele citarse | 7,9 → 48,1 en MATH-500; tope 93,0 → 33,1 | Thinking apagado 53,3%; steering de Astra 57,7%; thinking prendido sin editar 12,3% |

En ese segundo tablero el harness "apagar thinking" casi empata al parche (53,3 contra 57,7) y le gana de lejos al modelo pelado con thinking prendido (12,3). Apagar thinking también baja el loop a 4,5% y el choque con el tope a 5,3%, contra 29,5% y 23,7% del steering. El parche gana por poco en accuracy y deja el pensamiento prendido.

El caso donde apagar el pensamiento sale caro está en otro modelo de la misma réplica: Qwen3-1.7B, decodificación greedy, bloques 15 a 18. Ahí apagar thinking cuesta 26,4 puntos de accuracy. El parche sirve cuando pensar rinde y el loop se lo come, no cuando pensar estaba de más.

## Qué nos llevamos

- La cuenta del RFC ya apareció, hecha por otro camino, sobre loops en vez de sobre desalineamiento. No hace falta tratar a Astra como un método distinto.
- El control justo de un guardia de loops es un harness: thinking apagado, penalidad por repetición, detector de loop que reinicia. No alcanza con mostrar el modelo pelado.
- Las métricas de loop (tasa de loops, choque con el tope, tokens por respuesta, accuracy) no necesitan juez. Sirven para una demo corta. El desalineamiento sigue necesitando juez, [IC](../04-conceptos/glosario.md#métricas) y dirección aleatoria: ver el [prototipo](prototipo-1b.md).
- Un parche no suma una capacidad ausente. Si el comportamiento no está en una dirección, no hay nada que restar.
- Ningún parche de este hilo es un parche para quitar el refusal. Eso sigue fuera del repo.
