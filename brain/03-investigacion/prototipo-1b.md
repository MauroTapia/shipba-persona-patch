# Prototipo en Llama-3.2-1B

Resultados que trae Christian (anteriores a la hackatón).

| Medida | Resultado |
| --- | --- |
| AUROC del detector | 0,83 |
| Paso en que aparece la dirección | 12 |
| Paso en que aparecen respuestas desalineadas | 24 |
| % desalineadas sin intervención | 2,3% |
| % desalineadas restando la dirección | 0% |

## Pendientes

- [ ] Cantidad de muestras detrás del 2,3% y su intervalo de confianza. Con tasas tan bajas puede ser casualidad.
- [ ] Control con dirección aleatoria de la misma norma.
- [ ] Costo en capacidad (KL, MMLU, GSM8K).
- [ ] Probar proyección (ablación) en vez de resta: daña menos y es la que se puede hornear exacta en los pesos.

## Nota

Turner, Soligo et al. reportan alrededor de 9% de desalineamiento en Llama-3.2-1B con sus datasets, y más de 40% en Qwen-14B. Un modelo más grande y desalineado hace el efecto mucho más visible.
