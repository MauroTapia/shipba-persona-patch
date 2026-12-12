# ADR-002: Regla de corte entre el rank-1 y el LoRA-DiLoCo heterogéneo

- **Estado:** propuesto
- **Fecha:** 2026-12-12
- **Decide:** Mauro y Christian, sábado a la noche

## Contexto

Hay dos productos posibles para el domingo y uno solo entra en 9 horas. A es el rank-1 weight patcher del RFC original. B es entrenar un LoRA entre dos Macs MLX y una T4 de Kaggle, con un outer step de DiLoCo y un puente de layouts. El jurado no es de ML. B ahora tiene un spike que corre; A sigue en el RFC, sin código de producto.

## Opciones

1. **A.** Demo determinística, frase de producto, ataque de “ya está publicado”.
2. **B.** Diferencial real (el puente MLX↔CUDA), demo que depende de un túnel y de Kaggle, tesis que se cae si el reloj no le gana a la T4 sola.

La comparación está en `docs/decision-matrix-option-a-vs-b.md`. El diseño de B está en `docs/rfc-02-heterogeneous-diloco-mlx-cuda.md`.

## Decisión

No se elige A o B en este ADR. Se fija la regla para elegirlo el sábado a la noche:

- B el domingo solo si el test del spike está verde, dos backends cierran 3 outer steps, y Kaggle hizo un POST por el túnel.
- Si el túnel está rojo, el domingo es A. No se reintenta a las 11.
- A las 15:30 no se cambia de producto. Si B no le gana en reloj a la T4 sola, se muestran los tres números y no se dice speedup.

## Consecuencias

- Entra el spike `spikes/option-b-diloco-mlx-cuda/` como evidencia, no como promesa de speedup.
- El benchmark de wall-clock queda para el domingo 13:30–15:30, con `L*` pre-registrado.
- Esta regla sigue en estado `propuesto` hasta que Mauro y Christian la confirmen el sábado.
