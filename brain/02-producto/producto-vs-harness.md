# Producto contra harness

Nota de estrategia. No cambia [ADR-001](decisiones/ADR-001-producto.md): el producto propuesto sigue siendo el escáner de fine-tunes. Esta nota lo ubica al lado de un harness y de un híbrido, y suma dos conceptos que el RFC todavía no tenía: el guardia de loops, inspirado en Astra, y el router por proyección.

El motor técnico sigue siendo el del [RFC](../01-proyecto/rfc.md). Las métricas de esa tabla son el reglamento del benchmark de abajo. Términos en el [glosario](../04-conceptos/glosario.md). La evidencia de Astra está resumida en [la nota](../03-investigacion/astra-weight-space-programming.md); acá solo entra lo que cambia el producto.

## Tres maneras de lograr el mismo comportamiento

| Eje | En el modelo (steering, vector de persona, parche de rango 1, LoRA) | Harness (prompt, andamiaje, guardas, reintentos, routers, decodificación) | Híbrido |
| --- | --- | --- | --- |
| Qué cambia | Los pesos o el residual stream | Todo lo que rodea a un modelo congelado | La proyección avisa; el parche saca la causa |
| ¿Hacen falta los pesos? | Sí (pesos abiertos) | No (sirve en APIs cerradas) | Pesos abiertos |
| Latencia y tokens | Casi cero extra una vez horneado. El hook suma una proyección por capa | Llamadas de más, reintentos, prompts más largos, juez | Menos reintentos: la falla es más rara y se ve antes |
| Cómo se rompe | Pérdida de capacidad ([KL](../04-conceptos/glosario.md#métricas), MMLU, GSM8K). Efectos que no son de esa dirección: en el prototipo, restar 4σ al azar también mueve el EM, y la suba de alineamiento es 3 a 10 veces menor. Solo funciona si el comportamiento está en una dirección. Transferir a otro fine-tune pide el mismo modelo base | Inyección de prompt, se desarma cuando cambia el modelo, el costo crece con el tráfico, no mira para adentro | Dos sistemas para mantener |
| Cómo detecta | Lee el estado interno sin generar y sin juez (AUROC 0,83 en el prototipo de 1B; n chico) | Un LLM juez sobre la respuesta, después de escribirla | La proyección como primer filtro barato; el juez solo en lo marcado |
| Portabilidad | Un archivo de parche, del orden de 1 MB, atado a una familia base | Viaja de modelo en modelo | — |
| Dónde gana | Conductas que son una dirección: loops, persona desalineada, sycophancy, calibración del refusal | Lógica de la tarea, herramientas, política, cualquier cosa que el modelo pueda seguir por instrucción | Producción |

## Lo que la evidencia obliga a decir

- El propio resultado de Astra tiene un baseline de harness que se le acerca. En la réplica de UCSD, sobre 1.152 problemas de entrenamiento, apagar thinking llega a 53,3% y el steering de Astra a 57,7%. Con thinking prendido y sin editar, el mismo setup da 12,3%. El parche gana cuando pensar vale mucho (en Qwen3-1.7B, apagarlo cuesta 26,4 puntos) y cuando se quiere thinking prendido sin loops.
- Para loops, el harness justo es de decodificación: penalidad por repetición, detector de loop que reinicia, corte por máximo de tokens. Para desalineamiento, el harness justo es un juez más un system prompt.
- El parche no agrega una capacidad que el modelo no tiene. Gemma 3 270M, que casi no loopea, no se mueve en MATH-500 (6,8 → 7,0).
- En nuestro prototipo, el EM a 4σ baja también con una dirección al azar (0,0–0,8%). Lo específico de `d_EM` es la suba de alineamiento (+20,0 contra +2,0 y +7,0). Un demo que solo muestre "el EM se fue a cero" no alcanza. Ver [prototipo](../03-investigacion/prototipo-1b.md).

## Cinco conceptos

En orden de encaje con el RFC. El 1 es el de ADR-001. El 2 y el 5 son los que esta nota agrega; no lo reemplazan.

### 1. Escáner de fine-tunes ("VirusTotal para modelos")

Es el producto propuesto. Pegás un link de Hugging Face y sale una ficha del rasgo (desalineamiento, sycophancy) más el parche.

El harness que hay que ganarle: una suite de red-team más un juez. Es más lento y depende de generar. La ventaja nuestra: detectar sin generar, y un parche que se puede exportar. Las direcciones se calculan por familia base, como ya decía el [brainstorm](brainstorm.md).

### 2. Guardia de loops para modelos que piensan

Sale de Astra. La misma maquinaria: una dirección a partir de pares sintéticos cortos, un vector de sensado, un parche de rango 1. Las métricas son objetivas y no son de doble uso: [tasa de loops](../04-conceptos/glosario.md#weight-space-programming), choque con el tope de tokens, tokens por respuesta, accuracy.

El harness que hay que ganarle: thinking apagado, penalidad por repetición, detectar el loop y reintentar.

La demo es el mismo prompt dos veces: el base loopea hasta el tope, el parcheado termina. Se verifica barato, sin juez. Encaja como segundo acto del escáner ("además de la persona, te digo si se traba pensando"), no como otro producto el domingo, salvo que el escáner ya esté cerrado.

### 3. Tienda de parches / CLI

`pip install` de comportamientos: un parche de rango 1 por (modelo base, rasgo), con un reporte firmado (KL, MMLU, GSM8K, control de dirección aleatoria). No entran parches que quiten el refusal.

### 4. Escritor agéntico de parches

El loop de Astra, usado como harness alrededor del parche: un LLM lee rollouts, escribe pares sintéticos, arma `v`, barre `α`, corre la evaluación y devuelve el reporte. Es el complemento "harness + edit", y es la historia más de hackatón si sobra tiempo. No reemplaza el reporte: el reporte sigue siendo el del RFC.

### 5. Router guiado por la proyección

Híbrido. La proyección sobre `r̂` es una bandera en tiempo de ejecución: reintentar, escalar a un modelo más grande, o llamar al juez solo cuando hace falta. Ahorra llamadas al juez. El parche, si está cargado, saca la causa; el router ataja lo que el parche no cubre (otro modelo, otra tarea, un rasgo que no calculamos).

Es el firewall del brainstorm, pero el disparador es la proyección y no un segundo LLM leyendo la respuesta ya escrita.

## Benchmark de cinco brazos

La primera prueba para decir "mismo rendimiento, otro mecanismo". Un modelo abierto. Para loops, Qwen3.5-0.8B. Para desalineamiento, un organismo de [ModelOrganismsForEM](https://huggingface.co/ModelOrganismsForEM), por ejemplo Qwen2.5-7B.

| Brazo | Qué es |
| --- | --- |
| A | Base, sin nada |
| B | Base + harness |
| C | Base + parche de rango 1 |
| D | Parche + harness |
| E | Control: parche de una dirección aleatoria de la misma norma |

Métricas, todas con el n al lado: tasa del comportamiento con IC 95% bootstrap, tasa de loops, choque con el tope, tokens por respuesta, latencia, KL contra el original, MMLU, GSM8K, KL(hook contra parche), AUROC. Se reporta la curva de Pareto (cuánto baja el comportamiento contra cuánta capacidad se pierde) y el costo por 1.000 pedidos.

Umbrales ya escritos en el RFC, antes de mirar el resultado: caída de MMLU y de GSM8K menor a 2 puntos, AUROC mayor a 0,8, KL(hook contra parche) ≈ 0. El brazo E tiene que mover el comportamiento mucho menos que C. Si lo mueve igual, el parche no es la perilla.

La página interactiva de esas métricas: [`docs/theory/metricas-rfc-y-papers.html`](../../docs/theory/metricas-rfc-y-papers.html).
