# Roadmap por fases

Hackatón: **domingo 13/12/2026, 9:00–20:00**. Cada fase tiene un criterio para pasar a la siguiente. Plan B: si a las 12:00 el modelo de 7-8B no anda, se presenta el prototipo de 1B con el pipeline completo.

| Fase | Cuándo | Entregable | Criterio para pasar | Dueño |
| --- | --- | --- | --- | --- |
| F0 Preparación | Vie 11 y sáb 12 | Dos cuentas de Modal con tarjeta, modelos cacheados, API del juez, lm-eval funcionando, reglas confirmadas, lecturas hechas | El modelo EM de 7B genera una respuesta en Modal | Los dos |
| F1 Base | Dom 9:00–10:00 | Entorno listo y harness de punta a punta en el modelo de 1B | El juez puntúa 20 respuestas sin errores | Mauro |
| F2 Dirección | 10:00–12:00 | r̂ por capa en 7B, con AUROC | AUROC > 0,8 en datos reservados | Christian |
| F3 Intervención | 12:00–14:00 | Ablación, steering y control aleatorio, con IC | Baja con r̂ y no con la aleatoria | Los dos |
| F4 Parche | 14:00–16:00 | Adapter de rango 1, test de equivalencia, MMLU y GSM8K | KL hook vs. parche ≈ 0 | Christian |
| F5 Producto | 14:00–17:00 (paralelo) | CLI, API y web | La demo corre en vivo de punta a punta | Mauro |
| F6 Extra | 17:00–18:30 | Segundo modelo o segundo rasgo | Solo si F4 y F5 están cerradas | Christian |
| F7 Pitch | 18:30–20:00 | Slides, gráficos, video de respaldo, tres ensayos | El pitch entra en 3 minutos | Los dos |

El video de respaldo se graba apenas la demo anda, no al final.

> Si se aprueba el ADR-001 (escáner de fine-tunes), F5 pasa a ser "web del escáner": input link de Hugging Face → ficha de personalidad + parche.
