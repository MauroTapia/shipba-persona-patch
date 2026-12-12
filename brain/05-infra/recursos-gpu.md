# GPUs y costos

Precios relevados el 11/12/2026; verificar antes de usar.

| Opción | Qué da | Costo | Para qué |
| --- | --- | --- | --- |
| Kaggle | 2× T4 (32 GB en total), ~30 h por semana, verificación con celular | Gratis | Practicar y experimentos con modelos de hasta 7-8B (lento) |
| Google Colab gratis | 1× T4, se corta seguido | Gratis | Que Mauro practique con modelos chicos |
| Modal (Starter) | 30 USD de créditos por mes con tarjeta cargada (5 USD sin tarjeta); H100 ~3,95 USD/h, A100 80GB ~2,50 USD/h; no cobra si está quieto | Gratis dentro de los créditos | Experimentos del domingo y endpoint de la demo |
| RunPod (Community Cloud) | A100 80GB desde ~1,19 USD/h, H100 PCIe desde ~1,99 USD/h; cobra mientras el pod esté prendido | Pago | Plan B si se acaban los créditos |
| API del juez LLM | Cientos a miles de llamadas cortas a un modelo barato | Pocos dólares | Puntuar respuestas |

## Plan

1. Hoy y mañana: práctica gratis en Colab/Kaggle con el modelo de 1B.
2. Sábado: cada uno crea su cuenta de Modal con tarjeta (= 60 USD de créditos entre los dos), se prueba cargar el modelo de 7-8B y cachearlo en un volumen.
3. Domingo: experimentos y demo en Modal; RunPod con 10-20 USD como respaldo.
4. Preguntar a los organizadores si los sponsors dan créditos.

**Presupuesto realista:** 0 a 40 USD en total.

No usar GPUs de empleadores para el proyecto.
