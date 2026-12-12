# Orden de lectura

Leer primero los posts (cortos y en lenguaje simple); de los papers, solo resumen y gráficos.

## Viernes a la noche

1. [Refusal in LLMs is mediated by a single direction](https://www.lesswrong.com/posts/jGuXSZgv6qfdhMCuJ/refusal-in-llms-is-mediated-by-a-single-direction): post de Arditi et al. en LessWrong (45 min). El que mejor explica la "perilla" y cómo encontrarla. Si se lee uno solo, este.
2. [Model Organisms for Emergent Misalignment](https://www.lesswrong.com/posts/yHmJrDSJpFaNTZ9Tr/model-organisms-for-emergent-misalignment): post en LessWrong (30 min). Cómo hicieron los modelos desalineados que vamos a usar.
3. [Persona Vectors](https://www.anthropic.com/research/persona-vectors): blog de Anthropic (20 min). Lo más parecido a una herramienta general; mirar los gráficos.

## Sábado

4. [Emergent Misalignment (Betley et al.)](https://arxiv.org/abs/2502.17424): solo resumen y figura 1 (10 min). El gancho del pitch.
5. [Toward understanding and preventing misalignment generalization](https://openai.com/index/emergent-misalignment/): blog de OpenAI (15 min). Mismo fenómeno con otro método.
6. [Convergent Linear Representations of Emergent Misalignment (Soligo et al.)](https://arxiv.org/abs/2506.11618): resumen y gráficos (15 min). Lo más cercano a lo nuestro.

Representation Engineering (Zou et al.) se puede saltear: está cubierto por los anteriores.

7. [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) y la [réplica de UCSD](https://zhi0467.github.io/posts/2026/post6/) (20 min). El edit de Astra es el mismo rango 1 del RFC. Nota nuestra: [astra-weight-space-programming.md](astra-weight-space-programming.md).

## Práctica

Después de leer, encontrar una perilla con las propias manos en un modelo chico (Colab o Kaggle): el tutorial de steering de nnsight o ARENA.

## Código de referencia

- [andyrdt/refusal_direction](https://github.com/andyrdt/refusal_direction)
- [clarifying-EM/model-organisms-for-EM](https://github.com/clarifying-EM/model-organisms-for-EM)
- [safety-research/persona_vectors](https://github.com/safety-research/persona_vectors)
- [ModelOrganismsForEM en Hugging Face](https://huggingface.co/ModelOrganismsForEM): modelos y datasets
- [Zhi0467/astra-weight-edit-as-steering](https://github.com/Zhi0467/astra-weight-edit-as-steering): réplica del edit de Astra como steering de rango 1
