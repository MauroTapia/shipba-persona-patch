# ADR-003: Option C, firewall de prompt injection que lee activaciones

- **Estado:** propuesto
- **Fecha:** 2026-12-12
- **Decide:** Mauro y Christian

## Contexto

Mauro no ve un "momento ganador" en las opciones anteriores para este jurado (inversores y founders de fintech, ingenieros de developer tools). El miedo concreto de ese jurado hoy es conectar agentes a mails y pagos y que alguien los secuestre con un prompt injection escondido en los datos.

## Opciones

1. **A · gdb para LLMs** ([ADR-002](ADR-002-gdb-llm.md)).
2. **B · LoRA-DiLoCo heterogéneo** ([ADR-002 regla de corte](ADR-002-opcion-b-diloco.md)).
3. **C · firewall de injection por activaciones.** Plan en [`docs/rfc-03-injection-firewall.md`](../../../docs/rfc-03-injection-firewall.md). Se apoya en TaskTracker de Microsoft (task drift por deltas de activación).

## Decisión (propuesta)

Sumar C como tercera opción para la decisión del sábado a la noche. Argumento: problema que el jurado ya teme, demo donde el jurado ataca en vivo, y la misma técnica (activaciones + sonda lineal) que el resto del repo.

## Consecuencias

- Si se elige C, el agente y las tools falsas los construye Mauro antes del mediodía; la sonda, Christian.
- La regla de corte de las 13:00 y de las 15:30 del RFC-03 sigue el mismo criterio que A y B.
- Nota: hay dos archivos con número ADR-002 (A y la regla A/B). Conviene renumerar uno; no se tocó sin acordarlo.
