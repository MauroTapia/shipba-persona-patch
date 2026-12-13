# Feedback de Mati (mentor) · 13/12/2026 ~11:50 ART

## Qué nos dijo

- El producto es la **infraestructura**: entrenamiento **e** inferencia distribuidos sobre máquinas que cada una tiene un tramo del modelo. No una app vertical bancaria.
- Pulir tres cosas: **(1) el CLI**, **(2) el corte del modelo** (model slicing) y **(3) el reparto de memoria en la red**: cómo un usuario **dona** o **acepta** prestar memoria.
- La forma: un coordinador hace un **pedido de recursos** (resource pull) a los peers, y cada peer **acepta / limita / rechaza / revoca** desde un **Gadget** local en su Mac, lindo y nativo.

## Qué cambia

- Pivot a infra. El mismo corte sirve para **entrenar y después generar** (train → infer en el mismo tramo, sin mover pesos).
- El dataset bancario (`examples/json_task_*.jsonl`, mensaje → JSON) queda **solo** como prueba rápida de que el modelo aprende. No es el producto.
- El pitch pasa de "un LoRA que no entra en una Mac entra en dos" a "**cualquiera dona memoria con un slider y el cluster se arma solo**". La tesis de capacidad ([RFC-03](rfc-03-split-layer-lora-sharding.md)) sigue igual.

Propuesta de decisión: [ADR-005](../brain/02-producto/decisiones/ADR-005-resource-pull-gadget.md) (estado `propuesto`).

## Roadmap 12:00–17:30 ART

| Franja | Bloque | Estado en este PR |
| --- | --- | --- |
| 12:00–13:30 | **Resource Pull + Gadget**: `split-lora agent` (daemon en standby, leases, Gadget en `/ui`), `split-lora pull` (coordinador) | **Hecho y probado en CPU** (toy, HTTP real en localhost). Gadget servido y testeado por HTTP; **no** lo miramos todavía en Safari en una Mac real. |
| 13:30–14:30 | **Memory-Aware Auto-Slicer**: `split-lora plan`, cortes contiguos proporcionales a la memoria usable, diagnóstico de OOM | **Hecho.** Números calibrados con el dry-run de `fetch` y con la corrida en vivo de 2 nodos (ver docstring de `split_lora/planner.py`). Son estimaciones para B=1, T≤256. |
| 14:30–15:30 | **CLI pulida** con `rich` (tablas de plan, pedido en vivo, entrenamiento en vivo) | **Hecho** para `plan`, `pull`, `agent`. `serve/train/generate/fetch/doctor` quedan igual (compatibles 100%). Si no hay `rich`, sale texto plano. |
| 15:30–16:30 | **Train → Infer en el mismo corte** | **Hecho en toy** (`pull --toy --prompt`): entrena, baja la loss held-out y genera sobre los mismos tramos. |
| 16:30–17:30 | Ensayo de demo en el venue, pitch, fallback | Pendiente. |

## Qué está hecho y qué no (honesto)

Hecho y verificado (CI, Linux CPU, `pytest -q`):

- Planner: cobertura exacta 0..L, ≥1 capa por nodo, stage 0 y último stage reciben menos capas por embedding / `lm_head`, OOM con GiB faltantes por nodo y en total.
- Agent: pedido → pendiente → aceptar con memoria recortada (slider) → commit → tramo montado en el **mismo puerto** con los endpoints de siempre (`/health`, `/step`, `/forward`, `/admin`) → revocar → idle. Rechazo, 401 sin token, 409 con un segundo pedido, 403 a `/local/*` desde fuera de loopback o a través de un proxy/túnel.
- Pull de 3 nodos toy de punta a punta: auto-slice, re-plan con la memoria concedida, entrenamiento con loss held-out bajando, generación en el mismo corte, liberación.

**No verificado todavía:**

- **27B real en dos Macs con el agent/pull.** Solo corrió con `--toy` / CPU. Los números del planner para MLX salen de una sola corrida en vivo (Mac M5 16 GB, 32 capas, pico 9.10 GiB).
- Modo `--agent` del launcher de Kaggle (agent + túnel + NF4): sin correr.
- Notificación de macOS (`osascript`), `--open-gadget` y la detección de RAM con `sysctl` en darwin: escritos pero sin probar en una Mac.
- El Gadget en un navegador real (solo verificamos que se sirve, que es autocontenido y que sus endpoints andan).

## Comandos

Ver la sección "Resource pull + Gadget (30 s demo)" del [README](../README.md) y el [quickstart del venue](quickstart-3node-venue.md).
