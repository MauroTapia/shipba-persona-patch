# Visión

## Qué hacemos

Un modelo de IA que se reentrena con datos malos de un tema puntual (por ejemplo, malos consejos médicos) se vuelve malo en general: es el fenómeno de *Emergent Misalignment*. Esa "personalidad mala" no está desparramada por el modelo: vive en una sola dirección dentro de su memoria de trabajo (el residual stream).

Nosotros encontramos esa dirección y hacemos tres cosas con ella:

1. **Detectarla en vivo:** un sensor que colorea cada palabra según cuánto se activa el rasgo.
2. **Sacarla al generar:** un filtro que borra esa dirección en cada paso.
3. **Quemarla en los pesos:** un parche LoRA de rango 1 que se instala como un plugin.

Y medimos que el modelo deja de ser malo sin volverse más tonto (ver [métricas](../04-conceptos/glosario.md#métricas)).

## Qué ya existe y qué es nuevo

**Ya publicado:** la dirección existe, se puede detectar y quitar (Arditi 2024, Soligo et al. 2025, Persona Vectors 2025, OpenAI 2025). Ver `brain/03-investigacion/papers/`.

**Lo nuestro:**

- Convertirlo en una herramienta usable (el producto exacto está en discusión: `brain/02-producto/`).
- El parche como adapter PEFT de rango 1 exacto, verificado contra el filtro.
- La comparación de métodos en una curva de Pareto comportamiento vs. capacidad, con control aleatorio.
- Detección temprana: en el prototipo la dirección aparece en el paso 12 y el mal comportamiento en el 24.

## Por qué importa

Cualquiera puede bajar un modelo abierto y reentrenarlo. Si en ese proceso se le pudre la personalidad, hoy nadie se entera hasta que es tarde. Los modelos se auditan desde afuera (mirando respuestas); esto los audita desde adentro.
