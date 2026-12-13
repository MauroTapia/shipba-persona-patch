# ADR-005: Producto = infra de entrenamiento + inferencia distribuidos, con resource pull y Gadget

- **Estado:** propuesto
- **Fecha:** 2026-12-13
- **Decide:** Mauro Tapia, Christian Rojas (a partir del feedback de Mati, ~11:50 ART)

## Contexto

Con el paquete de [ADR-004](ADR-004-split-lora-paquete-3-nodos.md) cada máquina corre un comando a mano con `--layers` fijos. Mati pidió centrar el producto en la infraestructura (entrenar e inferir sobre el mismo corte) y en cómo un usuario presta memoria. Detalle: [`docs/mentor-feedback-mati.md`](../../../docs/mentor-feedback-mati.md).

## Opciones

1. Seguir con cortes a mano (`serve`/`train`): funciona, pero el usuario tiene que saber de capas.
2. Coordinador + agentes: cada peer corre `split-lora agent` en standby; el coordinador pide memoria (`split-lora pull`), el usuario acepta/limita/rechaza/revoca en un Gadget local, y el planner corta según la memoria concedida.

## Decisión

Opción 2, manteniendo la 1 como fallback. El tramo se monta en el mismo puerto con el mismo código de stage, así que el protocolo y los tests de paridad no cambian.

## Consecuencias

- Nuevos módulos: `split_lora/planner.py`, `agent.py`, `gadget_ui.py`, `pull.py`, `runner.py`, `ui.py`. CLI: `agent`, `plan`, `pull`.
- El dataset bancario queda como prueba rápida de aprendizaje, no como producto.
- Pendiente validar en hardware real (27B en dos Macs, Kaggle en modo agent).
