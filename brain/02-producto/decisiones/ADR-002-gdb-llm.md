# ADR-002: Option A, gdb para LLMs

- **Estado:** propuesto
- **Fecha:** 2026-12-12
- **Decide:** Mauro y Christian

## Contexto

El [ADR-001](ADR-001-producto.md) propone un escáner de fine-tunes. Para el domingo hace falta una demo de dos minutos donde un humano toque el modelo en vivo y la medición no dependa de un juez LLM. El bug concreto es el loop de repetición en `Qwen/Qwen3-1.7B` bajo decoding greedy: apagar el pensamiento baja la accuracy, y un edit de rango 1 en `down_proj` no.

## Opciones

1. **Option A — gdb para LLMs.** Breakpoint sobre `h · v` y una tecla que hornea `W' = W - 2 v v^T W`. Cuatro brazos: base, arnés, parche, dirección aleatoria con la misma norma de Frobenius. Plan en [`docs/rfc-01-gdb-llm-weight-patcher.md`](../../../docs/rfc-01-gdb-llm-weight-patcher.md).
2. **Escáner (ADR-001).** Sigue en pie como producto más ancho. La demo es una ficha, no un debugger.
3. **Héroe `Qwen3.5-0.8B`.** Descartado para esta demo: en ese modelo `thinking=off` recupera el 82% de la brecha con 5,9× menos tokens ([arXiv:2612.05890](https://arxiv.org/abs/2612.05890)).

## Decisión

Correr Option A el domingo, con `Qwen/Qwen3-1.7B`, capas 15–18, `alpha=2`, greedy, `math_verify` y contador de tokens. El spike sintético ya corre sin GPU. El ADR-001 no se cierra ni se borra.

## Consecuencias

- Entra el spike `spikes/option-a-gdb-patcher/` y el RFC de Option A.
- Sale de la demo cualquier parche que toque el refusal.
- A las 13:00 hay un go/no-go. Si el contraste no aparece en el prompt héroe, se muestra el gdb sintético y la tabla de noviembre marcada como no re-corrida. No se pivotea al 0.8B.
