# Slide de visión: "El mismo corte, dos usos"

Propuesta para el deck de Split-LoRA (`split-lora-deck.html`). Va antes del cierre, unos 20 segundos. Responde la pregunta del mentor: "¿para qué se usa?, ¿a una empresa le interesa?".

## Contenido de la slide

**Título:** El mismo corte, dos usos

**Subtítulo:** Entrenás con tus datos. Después lo usás en batch, de noche, en el hardware que ya tenés.

| Hoy (demostrado) | Lo que sigue (no construido) |
| --- | --- |
| Fine-tuning de un 27B que no entra en una sola máquina | Inferencia batch con el mismo corte: procesos nocturnos sobre GPUs chicas o Macs ociosas |
| Mac M5 + 2× T4 de Kaggle, gradientes exactos por el cable | Tus datos, tu hardware |

**Datos al pie:**

- 77–81% de las empresas con IA en producción tienen sus GPUs ociosas al menos la mitad del tiempo. [VentureBeat, 2026](https://venturebeat.com/infrastructure/ai-bubble-update-79-of-companies-say-their-gpus-sit-idle-at-least-half-the-time-yet-most-plan-new-ai-platforms)
- En batch, varias GPUs de consumo dan tokens 40–65% más baratos que una H100 al mismo costo por hora (4× RTX 4090 vs 1× H100: 23,6k vs 13,8k tokens/s de decode con 500 pedidos concurrentes). [Doubleword](https://blog.doubleword.ai/chasing-cheap-tokens-2x-cheaper-tokens-than-h100s-with-consumer-cards)

## Notas del orador

> "Lo que les mostramos es entrenamiento. Pero el mismo corte sirve para usar el modelo: procesos por lotes, de noche, en GPUs chicas o en las Macs de la oficina, que hoy están paradas la mitad del tiempo. Entrenás con tus datos y los procesás con tu hardware."

## Repreguntas esperadas

| Pregunta | Respuesta |
| --- | --- |
| ¿Y para un chat en vivo? | No, por la latencia de la red: cada token cruza el cable (hoy ~1,9 s de ida y vuelta Mac ↔ Kaggle). Esto es para batch, donde nadie espera la respuesta. |
| ¿Eso no lo hace exo? | [exo](https://github.com/exo-explore/exo) hace inferencia en dispositivos mezclados (Mac + NVIDIA incluido). Lo nuestro es entrenar en Mac y NVIDIA a la vez, y que el mismo corte sirva después para batch. |
| ¿Y llm-d / vLLM? | [llm-d](https://github.com/llm-d/llm-d) (CNCF; Red Hat, Google, IBM, CoreWeave, NVIDIA) es inferencia distribuida en datacenters con Kubernetes. No apunta a hardware de consumo ni a entrenamiento. |
| ¿Los datos de verdad no salen? | Solo si todas las máquinas están en la misma red. Además hoy el protocolo manda las labels a Stage 1; la versión en U (Stage 0 con embedding y head) es el siguiente paso. Decirlo solo si preguntan. |
| ¿Por qué no alquilar una GPU grande por hora? | Muchas veces conviene. El caso es cuando no podés (datos que no pueden salir, presupuesto en dólares, política interna) o cuando ya tenés el hardware parado. |

## Cuidados

1. "Lo que sigue" no está construido: no mezclar las dos columnas al hablar.
2. No poner "los datos no salen de tu red" mientras la demo use Kaggle. Por eso la slide dice "Tus datos, tu hardware".
3. La inferencia distribuida a secas es un terreno ocupado (exo, llm-d, vLLM pipeline parallel). La ventaja del proyecto es el entrenamiento MLX ↔ CUDA; la inferencia batch es la extensión, no el héroe.
