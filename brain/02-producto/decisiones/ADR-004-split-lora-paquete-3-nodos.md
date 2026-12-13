# ADR-004: Empaquetar Split-LoRA y cortar Qwen3.8-27B en 3 nodos (0:21 | 21:42 | 42:64)

- **Estado:** propuesto
- **Fecha:** 2026-12-13
- **Decide:** Mauro Tapia, Christian Rojas

## Contexto

El split de 2 nodos (Mac M5 ↔ Kaggle T4x2) corrió en vivo con scripts del spike. Para el venue hay tres máquinas: dos Macs de 16 GB y Kaggle. Hacía falta un comando por máquina, auth, y un relay del medio para un modelo real (antes el relay existía solo para el toy; ver RFC-03 §2).

## Opciones

1. Seguir con los scripts del spike: ya probados, pero sin relay real, sin auth en el toy y con pasos manuales.
2. Paquete `split-lora` con CLI (`serve`/`train`/`fetch`/`generate`/`doctor`), backends torch y MLX intercambiables por stage y protocolo SBC1 sin cambios: más código nuevo, pero probado en CPU contra el modelo sin partir.

## Decisión

Opción 2. Corte de Qwen3.8-27B (64 capas) en `0:21 | 21:42 | 42:64`: las Macs llevan ~5 GB de pesos 4-bit cada una y Kaggle el tramo con `lm_head`. Fallback: `0:32 | 32:64`, la topología que ya corrió.

## Consecuencias

- La cadena de 3 nodos está probada en CPU (toy y Qwen3.5 chiquito), no en hardware. Hay que decirlo así en el pitch.
- Los spikes quedan como referencia y no se tocan.
