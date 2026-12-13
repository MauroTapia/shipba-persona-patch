# ShipBA · Persona Patch

Second brain y repo del proyecto para la hackatón **ShipBA** (domingo 13/12/2026, 9:00–20:00, Buenos Aires).

**Idea en una línea:** encontrar dentro de un modelo de pesos abiertos la "perilla" que codifica un rasgo de personalidad (empezando por desalineamiento), detectarla en vivo y sacarla con un parche LoRA de rango 1, midiendo cuánto cuesta en capacidad.

**Estado:** dos productos propuestos. El escáner sigue en `brain/02-producto/decisiones/ADR-001-producto.md`. Option A (gdb para LLMs, el plan listo para el domingo) está en `docs/rfc-01-gdb-llm-weight-patcher.md` y el spike en `spikes/option-a-gdb-patcher/`. Ver `brain/02-producto/decisiones/ADR-002-gdb-llm.md`.

**Métricas, para leerlas:** [página interactiva](docs/theory/metricas-rfc-y-papers.html) (un solo HTML, se abre en el navegador sin servidor). Estrategia de producto contra harness: `brain/02-producto/producto-vs-harness.md`.

## Cómo está organizado

| Carpeta | Qué hay |
| --- | --- |
| `brain/00-inbox/` | Notas sueltas sin procesar. Todo lo nuevo entra acá primero. |
| `brain/01-proyecto/` | Visión, RFC, roadmap y riesgos. La fuente de verdad del plan. |
| `brain/02-producto/` | Brainstorm de productos y decisiones (ADRs). |
| `brain/03-investigacion/` | Notas de papers, orden de lectura y resultados del prototipo. |
| `brain/04-conceptos/` | Glosario en criollo de todos los términos técnicos. |
| `brain/05-infra/` | GPUs, costos y cuentas. |
| `brain/06-pitch/` | Jurado, guion y preguntas esperadas. |
| `brain/07-diseno/` | Dirección visual de la web y la demo. |
| `brain/08-bitacora/` | Un archivo por día con lo que se hizo y se decidió. |
| `docs/theory/` | Explainers HTML autocontenidos. Plantilla en `_template.html`. |
| `docs/` | RFCs de ejecución. Option A: `docs/rfc-01-gdb-llm-weight-patcher.md`. |
| `spikes/option-a-gdb-patcher/` | Spike del breakpoint y del parche de rango 1. Corre sin GPU en `--mode synthetic`. |
| `spikes/option-c-split-lora/` | Option C: LoRA partido por capas entre máquinas de 16 GB. RFC en `docs/rfc-03-split-layer-lora-sharding.md`. Corre en CPU. |
| `core/ evals/ infra/ cli/ web/` | Código (vacío hasta confirmar el reglamento sobre código previo). |

## Reglas del second brain

1. **Inbox primero.** Cualquier idea, link o duda va a `brain/00-inbox/` sin pensar dónde va. Se ordena después.
2. **Una decisión = un ADR.** Si algo se decide (modelo, producto, estética), se escribe en `brain/02-producto/decisiones/` con el template.
3. **Bitácora diaria.** Al final de cada sesión, 5 líneas en `brain/08-bitacora/AAAA-MM-DD.md`.
4. **Links, no copias.** Si un concepto ya está en el glosario, se linkea en vez de explicarlo de nuevo.
5. **Para agentes de IA:** ver `AGENTS.md`.

## Equipo

- **Mauro Tapia:** infraestructura, evaluaciones, CLI, web y demo.
- **Christian Rojas:** núcleo de ML (direcciones, intervenciones, parche) y experimentos.
