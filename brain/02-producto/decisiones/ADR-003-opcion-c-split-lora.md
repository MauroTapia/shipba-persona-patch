# ADR-003: Opción C como tercer candidato, con gate propio a las 13:00

- **Estado:** propuesto
- **Fecha:** 2026-12-12
- **Decide:** Mauro y Christian, sábado a la noche

## Contexto

B tiene un kill-switch de reloj que depende de Kaggle y de una corrida de dos horas. C (LoRA partido por capas, [RFC-03](../../../docs/rfc-03-split-layer-lora-sharding.md)) cambia la tesis: no "más rápido", sino "un modelo que no entra en una máquina de 16 GB entra en dos". El spike corre en Linux; nada corrió todavía en una Mac.

## Opciones

1. **Sumar C a la matriz con su regla.** Prueba binaria, sin Kaggle. Contra: el mecanismo ya existe (split learning, Petals), y el 7B en 4 bits entra en una Mac sola.
2. **No sumar C.** Menos ramas el domingo. Contra: se descarta la única opción cuya demo no depende de ganarle a nadie en reloj.

## Decisión

Propuesta: 1. C entra en la matriz con dos casillas del sábado (unittest en Mac con MLX sin skip, toy entre dos Macs) y un gate a las 13:00 del domingo: "un nodo falla, dos entrenan" con Qwen2.5-7B bf16, o C no tiene demo.

## Consecuencias

- Entra `spikes/option-c-split-lora/` como evidencia de paridad y la calculadora como fuente de los números de memoria.
- Si C se elige, el domingo 9:00–13:00 es MPS y el 7B real; no se construye 4 bits ni el 3-way HF antes del gate.
- La elección entre A, B y C sigue siendo del sábado a la noche, en la bitácora.
