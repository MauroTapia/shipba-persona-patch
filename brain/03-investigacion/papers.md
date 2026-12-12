# Notas de papers

Resúmenes propios en criollo. Para el detalle, ir a la fuente.

## Refusal in Language Models Is Mediated by a Single Direction (Arditi et al., 2024)
[arXiv](https://arxiv.org/abs/2406.11717) · [código](https://github.com/andyrdt/refusal_direction)

- El "negarse a responder" de los modelos de chat vive en una sola dirección del residual stream, en 13 modelos abiertos de hasta 72B.
- Borrar esa dirección hace que el modelo deje de negarse; sumarla hace que se niegue incluso con pedidos inocentes.
- Lo convierten en una edición de pesos de rango 1. **Es exactamente nuestra técnica de "quemar en los pesos", aplicada a otro rasgo.**
- Para nosotros: método de diferencia de medias, ablación direccional y ortogonalización de pesos.

## Emergent Misalignment (Betley et al., 2025)
[arXiv](https://arxiv.org/abs/2502.17424)

- Reentrenar un modelo para escribir código inseguro lo vuelve malo en temas que no tienen nada que ver.
- Para nosotros: el fenómeno base y el gancho del pitch.

## Model Organisms for Emergent Misalignment (Turner, Soligo et al., 2025)
[arXiv](https://arxiv.org/abs/2506.11613) · [post](https://www.lesswrong.com/posts/yHmJrDSJpFaNTZ9Tr/model-organisms-for-emergent-misalignment) · [modelos](https://huggingface.co/ModelOrganismsForEM)

- Datasets nuevos de texto (malos consejos médicos, financieros riesgosos, deportes extremos) que desalinean más y rompen menos al modelo: más de 40% de desalineamiento en Qwen-14B con 99% de coherencia.
- Funciona desde modelos de 0,5B; alcanza con un solo adapter LoRA de rango 1.
- Publican código, datasets y modelos ya desalineados. **Nos ahorra entrenar el domingo.**

## Convergent Linear Representations of Emergent Misalignment (Soligo et al., 2025)
[arXiv](https://arxiv.org/abs/2506.11618)

- Distintos modelos desalineados terminan con representaciones parecidas del desalineamiento.
- Una sola dirección media el comportamiento: sacarla lo reduce, incluso en otros fine-tunes del mismo modelo base.
- **Es lo más cercano a lo nuestro.** Nuestra diferencia: herramienta/producto, parche portable, curva de costo en capacidad, detector en vivo.
- Base técnica del límite "soportamos fine-tunes de esta familia base".

## Persona Vectors (Chen et al., 2025, Anthropic)
[arXiv](https://arxiv.org/abs/2507.21509) · [blog](https://www.anthropic.com/research/persona-vectors) · [código](https://github.com/safety-research/persona_vectors)

- Pipeline automático: a partir de la descripción en texto de un rasgo (evil, sycophancy, alucinar) obtiene su vector.
- Usos: monitorear cambios de personalidad durante el entrenamiento, corregir después (con algo de costo en inteligencia), "vacunar" durante el entrenamiento, y marcar datos de entrenamiento problemáticos.
- Para nosotros: método para el segundo rasgo y para el linter de datasets.

## Toward understanding and preventing misalignment generalization (OpenAI, 2025)
[blog](https://openai.com/index/emergent-misalignment/) · [arXiv](https://arxiv.org/abs/2506.19823)

- Con sparse autoencoders encuentran un rasgo de "persona desalineada" que controla el fenómeno; empujar hacia esa dirección o en contra lo amplifica o lo suprime.
- Reentrenar con datos correctos lo revierte.
- Para nosotros: confirmación independiente; tenerlo a mano si un juez lo menciona.

## Representation Engineering (Zou et al., 2023)
[arXiv](https://arxiv.org/abs/2310.01405)

- Marco general para leer y controlar conceptos (honestidad, emociones, etc.) a nivel de representaciones.
- Para nosotros: antecedente; no hace falta leerlo entero.
