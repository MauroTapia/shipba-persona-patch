# Brainstorm de productos

Problema planteado por Christian: el RFC es un experimento a gran escala, no un producto para una hackatón. Idea: la investigación es el motor; el producto es lo que alguien usaría con ese motor.

Jurado: inversores, founders e ingenieros de developer tools, ninguno especialista en ML (ver `brain/06-pitch/jurado.md`). Sponsors: Vercel, Cognition.

## 1. "VirusTotal para modelos": escáner de fine-tunes

Pegás el link de un modelo o adapter de Hugging Face y en ~30 s devuelve una ficha de personalidad: cuánto se movió en maldad, sycophancy y refusal respecto del modelo base, con semáforo. Si sale en rojo, botón "generar parche".

- **Demo:** link de un modelo desalineado real → ficha en rojo → parche → el chat responde bien.
- **A favor:** se entiende en 5 segundos; "antivirus para modelos" es una frase que un inversor repite.
- **Viabilidad:** alta. Es el detector + el parche del RFC con una web encima.
- **Límite honesto:** las direcciones se calculan por familia base. Soligo et al. mostraron que la misma dirección sirve para distintos fine-tunes del mismo base, así que se puede soportar "fine-tunes de Qwen2.5 y Llama-3.1".

## 2. Alarma de humo para fine-tuning

Una línea en tu script de entrenamiento (TRL, Unsloth): mira la perilla en cada paso y avisa o frena cuando el modelo se empieza a pudrir.

- **Demo:** dashboard de entrenamiento; la alarma suena en el paso 12, el mal comportamiento aparecía en el 24.
- **A favor:** usa nuestro resultado propio (detección temprana). `pip install` de una línea.
- **Viabilidad:** media. Entrenar en vivo en la demo es riesgoso; se puede mostrar un replay.

## 3. Firewall desde adentro: guardrail en inferencia

Proxy compatible con la API de OpenAI que corre el modelo y mira la perilla mientras genera; si se prende, frena o activa el parche. Los guardrails actuales leen la respuesta después; este mira el "pensamiento" mientras escribe.

- **Demo:** heatmap rojo en vivo con bloqueo a mitad de frase.
- **Viabilidad:** media-alta. Es la API de la demo del RFC.

## 4. Linter de datasets

Antes de entrenar, marca qué ejemplos van a empujar al modelo hacia un rasgo malo (Persona Vectors mostró que encuentra ejemplos que otros métodos no ven).

- **A favor:** prevención barata, sin entrenar.
- **Contra:** demo menos espectacular (una tabla de filas marcadas).

## 5. Perillas de personalidad para builders

Sliders para ajustar rasgos y exportar un parche.

- **Contra:** se aleja de safety y abre la puerta a "bajale el refusal". Descartada.

## Recomendación

La **1** como producto, con la **2** como prueba de que el detector es sensible ("lo ve antes de que pase"). Ver ADR-001.

Comparación contra un harness, el guardia de loops (Astra) y el router por proyección: [producto-vs-harness.md](producto-vs-harness.md). No reemplazan esta recomendación.
