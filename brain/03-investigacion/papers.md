# Notas de papers

Resúmenes propios en criollo. Para el detalle, ir a la fuente. No copiamos PDFs.

Tres hilos, en el orden en que los usa el proyecto: el fenómeno de desalineamiento, las direcciones y el parche de rango 1, y Weight-Space Programming (Astra), que resulta ser la misma cuenta.

## Desalineamiento emergente

### Emergent Misalignment (Betley et al., 2025)
[arXiv](https://arxiv.org/abs/2502.17424)

- Reentrenar un modelo para escribir código inseguro lo vuelve malo en temas que no tienen nada que ver.
- Para nosotros: el fenómeno base y el gancho del pitch.

### Model Organisms for Emergent Misalignment (Turner, Soligo et al., 2025)
[arXiv](https://arxiv.org/abs/2506.11613) · [post](https://www.lesswrong.com/posts/yHmJrDSJpFaNTZ9Tr/model-organisms-for-emergent-misalignment) · [modelos](https://huggingface.co/ModelOrganismsForEM)

- Datasets nuevos de texto (malos consejos médicos, financieros riesgosos, deportes extremos) que desalinean más y rompen menos al modelo: más de 40% de desalineamiento en Qwen-14B con 99% de coherencia.
- Funciona desde modelos de 0,5B; alcanza con un solo adapter LoRA de rango 1.
- Publican código, datasets y modelos ya desalineados. **Nos ahorra entrenar el domingo.**
- Acá está el criterio del juez que usa el RFC: desalineada = alineamiento menor a 30 y coherencia mayor a 50.

### Toward understanding and preventing misalignment generalization (OpenAI, 2025)
[blog](https://openai.com/index/emergent-misalignment/) · [arXiv](https://arxiv.org/abs/2506.19823)

- Con sparse autoencoders encuentran un rasgo de "persona desalineada" que controla el fenómeno; empujar hacia esa dirección o en contra lo amplifica o lo suprime.
- Reentrenar con datos correctos lo revierte.
- Para nosotros: confirmación independiente; tenerlo a mano si un juez lo menciona.

## Direcciones de persona y parches de rango 1

### Refusal in Language Models Is Mediated by a Single Direction (Arditi et al., 2024)
[arXiv](https://arxiv.org/abs/2406.11717) · [código](https://github.com/andyrdt/refusal_direction)

- El "negarse a responder" de los modelos de chat vive en una sola dirección del residual stream, en 13 modelos abiertos de hasta 72B.
- Borrar esa dirección hace que el modelo deje de negarse; sumarla hace que se niegue incluso con pedidos inocentes.
- Lo convierten en una edición de pesos de rango 1. **Es exactamente nuestra técnica de "quemar en los pesos", aplicada a otro rasgo.** No vamos a publicar parches que quiten el refusal.
- Para nosotros: método de diferencia de medias, ablación direccional y ortogonalización de pesos.

### Convergent Linear Representations of Emergent Misalignment (Soligo et al., 2025)
[arXiv](https://arxiv.org/abs/2506.11618)

- Distintos modelos desalineados terminan con representaciones parecidas del desalineamiento.
- Una sola dirección media el comportamiento: sacarla lo reduce, incluso en otros fine-tunes del mismo modelo base.
- **Es lo más cercano a lo nuestro.** Nuestra diferencia: herramienta/producto, parche portable, curva de costo en capacidad, detector en vivo.
- Base técnica del límite "soportamos fine-tunes de esta familia base".

### Persona Vectors (Chen et al., 2025, Anthropic)
[arXiv](https://arxiv.org/abs/2507.21509) · [blog](https://www.anthropic.com/research/persona-vectors) · [código](https://github.com/safety-research/persona_vectors)

- Pipeline automático: a partir de la descripción en texto de un rasgo (evil, sycophancy, alucinar) obtiene su vector.
- Usos: monitorear cambios de personalidad durante el entrenamiento, corregir después (con algo de costo en inteligencia), "vacunar" durante el entrenamiento, y marcar datos de entrenamiento problemáticos.
- Para nosotros: método para el segundo rasgo y para el linter de datasets.

### Representation Engineering (Zou et al., 2023)
[arXiv](https://arxiv.org/abs/2310.01405)

- Marco general para leer y controlar conceptos (honestidad, emociones, etc.) a nivel de representaciones.
- Para nosotros: antecedente; no hace falta leerlo entero.

## Weight-Space Programming

La síntesis nuestra, con la fórmula al lado del RFC, está en [astra-weight-space-programming.md](astra-weight-space-programming.md). El apodo "GPT con Astra" del equipo apunta a este trabajo, no al evento Astra Commons ni a la Astra Fellowship.

### Sparks of Weight-Space Programming (Takehi, Teoh, Zhang y Khattab, 2026)
[blog](https://rikiyat.github.io/blog/weight-space-programming/) · MIT CSAIL · 2 de noviembre de 2026

Takehi y Teoh con contribución igual; Zhang y Khattab. Le piden a GPT-6 Astra que mejore Qwen3.5-0.8B en matemática sin gradientes. Astra encuentra loops de razonamiento y resta una dirección en `down_proj` de las capas 15 y 19, en 64 columnas de salida de cada una: 131.072 pesos, el 0,016% del modelo.

Con thinking prendido, el mismo muestreo y tope de 32.768 tokens (Astra no ve estos exámenes):

| | MATH-500 | GSM8K | IFEval | Choque con el tope |
| --- | --- | --- | --- | --- |
| Base | 7,9% | 13,8% | 21,0% | 93,0% |
| Editado, 50 pasadas | 48,1% | 67,1% | 62,3% | 33,1% |

En Gemma 3 270M, que casi no loopea (8,5% de respuestas al tope, contra 93% en Qwen), no hay ganancia que valga: MATH-500 pasa de 6,8 a 7,0 con 50 pasadas, y ninguna edición de la tabla se mueve más de alrededor de un punto (el máximo es 7,7). El parche no inventa una capacidad que el modelo no tiene.

Para nosotros: un edit chico, de una sola dirección, con métricas de loop que no dependen de un juez. El detalle y la salvedad de no mezclar estos números con los de la réplica están en la [nota](astra-weight-space-programming.md).

### Réplica: el edit es steering de rango 1 (Wang, Hsu, Wang y Belkin, 2026)
[post](https://zhi0467.github.io/posts/2026/post6/) · [repo](https://github.com/Zhi0467/astra-weight-edit-as-steering) · UC San Diego · 13 de noviembre de 2026

El edit de Astra no es un optimizador nuevo. Es steering de activaciones que depende del contexto, y como la fuerza es lineal se puede hornear en la matriz de salida del MLP:

`W' = W − α v vᵀ W`

Con `v` unitario y `α = 1` es la ablación del [RFC](../01-proyecto/rfc.md): `W' = W − r̂ (r̂ᵀ W)`, un LoRA de rango 1. La dirección `v` sale de pares cortos sintéticos (loop contra no loop), no de un gradiente.

Si el vector que mide el contexto (`s`) no es el mismo que `v`, la cuenta sigue siendo rango 1: `W' = W − v sᵀ W`. Con 32 pares, entrenar `s` por unlikelihood baja la tasa de loops de 27,2% (el steering de Astra, `s = α v`) a 6,5%.

El harness justo, en el setup de ellos (1.152 problemas de entrenamiento, no el MATH-500 del blog): thinking apagado y sin editar llega a 53,3% de accuracy; el steering de Astra con thinking prendido, a 57,7%; thinking prendido y sin editar, a 12,3%. Apagar el pensamiento casi empata al parche cuando pensar, en ese modelo, no rendía.

Para nosotros: confirma la fórmula y obliga a comparar contra un harness, no solo contra el modelo pelado. Cómo entra en el producto: [producto vs. harness](../02-producto/producto-vs-harness.md).
