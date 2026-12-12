# Preguntas esperadas

| Pregunta | Respuesta |
| --- | --- |
| ¿Quién usaría esto? | Empresas que hacen fine-tuning de modelos abiertos y necesitan auditarlos antes de producción. Hoy es una herramienta, no un negocio. |
| ¿Funciona con cualquier rasgo? | Lo mostramos con desalineamiento (y un segundo rasgo si llegamos). Decir con honestidad hasta dónde se probó. |
| ¿Funciona con cualquier modelo? | Con fine-tunes de las familias base que soportamos; la perilla se comparte entre fine-tunes del mismo base (Soligo et al.). |
| ¿Esto no lo hizo ya alguien? | Los papers mostraron que la perilla existe. Nosotros hicimos la herramienta que la encuentra, la saca y mide el costo. |
| ¿Se puede usar para el mal? | La técnica es pública desde 2024. Nuestro foco es detectar y auditar; no publicamos parches que quiten el refusal. |
| ¿Cómo sabés que el parche no rompe nada? | KL casi 0 en preguntas normales, MMLU y GSM8K iguales, y el parche es matemáticamente igual al filtro (KL hook vs. parche ≈ 0). |
| ¿Escala a modelos grandes? | Mostrar el salto de 1B a 7-8B. |
| ¿El juez LLM es confiable? | Revisamos 20 respuestas a mano y medimos el acuerdo. |
| ¿Cuántas muestras? | Mostrar los intervalos de confianza. |
