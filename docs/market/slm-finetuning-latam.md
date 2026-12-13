# Mercado: fine-tuning de modelos chicos (SLM) en finanzas y en LatAm

> Relevamiento del 13/12/2026 para Ship BA. Cada cifra de esta página se leyó en la fuente enlazada ese mismo día (las páginas se descargaron y se buscó el número en el texto). No hay cifras estimadas. Donde algo no se pudo confirmar, lo decimos.

**Pregunta:** ¿ya hay empresas que ajustan modelos chicos a un dominio para reemplazar o reducir el uso de modelos de frontera? ¿Y en el mercado hispanohablante o en la banca y fintech de LatAm?

**Respuesta corta:** sí en finanzas y enterprise a nivel global, con casos en producción. En LatAm hay jugadores locales de extracción estructurada (SURUS, Argentina), pero **ningún banco de la región anunció públicamente un modelo generativo propio de 7B–32B, ajustado, en producción**. Los bancos que encontramos usan modelos de OpenAI o modelos encoder.

## 1. Casos con modelos chicos ajustados (producción o cifras publicadas)

### Mastercard: extracción de comercios desde strings sucios de transacciones
- Fuente: [arXiv 2606.08051v3](https://arxiv.org/html/2606.08051v3).
- Dato central: texto sucio de transacción → campos estructurados. Es el espejo más directo de lo que queremos mostrar.
- Producción: un **LLaMA 3.1-8B con LoRA** llega a **96,95% F1**. Según el paper, es una referencia "atribuida en registros internos a LoRA rango 32" (el adaptador exacto no se conserva en el artefacto público).
- Reemplazos más chicos (23 corridas evaluadas, de 0,27B a 8B):
  - LLaMA 3.1-8B con LoRA rango 8: **96,75% F1** (0,20 puntos menos que producción).
  - Qwen 3.5 4B (plantilla "JSON-Only"): **96,60% F1** y **91,67% de exact match** estricto por registro.
  - Qwen 3.5 0.8B: 94,75% F1.
- Sin adaptador: las 16 combinaciones modelo–prompt quedan entre **20,8 y 92,1 puntos de F1** por debajo de su versión ajustada. La mejor configuración sin adaptador llega a 0,758 F1.

### Fireworks AI + Zeta Global (3 de noviembre de 2026)
- Fuente: [caso de estudio](https://fireworks.ai/customers/zeta-fine-tuned-nemotron-models-case-study).
- Zeta ajustó (SFT) modelos Nemotron para el ruteo de herramientas y los resúmenes de reportes de su asistente.
- Precisión de selección exacta de herramienta: **Nemotron Nano 8B 45,9% → 92,8%**; **Lightning 30B 61,3% → 94,7%**.
- El de 30B superó al mejor modelo cerrado en selección de herramientas (**94,7% vs 89,3%**) y responde **6 veces más rápido**.
- Los resúmenes quedan tan bien fundamentados en los datos del cliente como los del mejor modelo cerrado, con **94% menos costo por pedido**.

### Predibase + Checkr (3 de octubre de 2024)
- Fuente: [Rubrik Blog](https://www.rubrik.com/blog/ai/24/how-checkr-streamlines-background-checks-with-fine-tuned-small-language).
- Un SLM abierto ajustado clasifica casos complejos de verificación de antecedentes en **230 categorías**.
- Según Checkr: mejor precisión, respuestas más rápidas y **5 veces menos costo** que los LLM comerciales.

### Together AI + Parsed (15 de agosto de 2025)
- Fuente: [Together AI](https://www.together.ai/blog/fine-tune-small-open-source-llms-outperform-closed-models).
- Modelos chicos abiertos ajustados para transcripción clínica ("scribing").
- **60% más de precisión** que los modelos cerrados de razonamiento y **10–100 veces menos costo de inferencia**.

## 2. Ofertas de fine-tuning on-prem / self-hosted para sectores regulados
- **H2O.ai Enterprise LLM Studio** (2025): fine-tuning como servicio sobre infraestructura Dell; destilación y ajuste de modelos como DeepSeek, Llama, Qwen y H2O Danube con datos propios. [Comunicado](https://h2o.ai/company/press-media/2025/h2oai-launches-enterprise-llm-studio-fine-tuning-as-a-service).
- **Mistral Custom Model Training**: personalización de modelos con datos propietarios, "on-prem, en la nube o on-device", con aislamiento de datos y gobernanza; nombra finanzas entre las industrias. [Página](https://mistral.ai/solutions/custom-model-training/).
- Ninguna de las dos páginas nombra un caso bancario concreto. La página de Mistral no habla de LoRA/QLoRA; la de H2O habla de ajuste sin código y destilación.

## 3. Banca y fintech en LatAm: la realidad (y el hueco)

| Quién | Qué se sabe | Fuente |
| --- | --- | --- |
| **Banco peruano (con Ntropy)**, +20% de la población bancarizada de Perú | Julio de 2024. Probaron 5.000 transacciones. El modelo chico propio de Ntropy acertó **89%** de comercios y sitios y 77% de intermediarios. La pila de Ntropy sobre GPT-4-0314 acertó **96,53%** y 98,84%. **Eligieron la pila con GPT-4.** | [Ntropy](https://www.ntropy.com/blog/latam-llms) |
| **Itaú** | Publicó en Hugging Face la familia **NorBERTo** (ModernBERT entrenado solo con portugués). Son modelos *encoder*, no generativos de 7B–32B. (El nombre BERTaú no aparece en esa página.) | [Hugging Face](https://huggingface.co/Itau-Unibanco/NorBERTo) |
| **Bradesco** | Agosto de 2024. Usa modelos de OpenAI; probó Granite y Llama. **Estudia** tener LLM propios por precisión y costo. No hay despliegue anunciado. | [MobileTime](https://www.mobiletime.com.br/noticias/09/08/2024/bradesco-llm-proprio/) |
| **BBVA** | Agosto de 2025. Usa la familia GPT de OpenAI y la adapta con prompting o fine-tuning; su conclusión es que lo clave es medir de forma iterativa. | [BBVA](https://www.bbva.com/es/innovacion/prompting-o-fine-tuning-medir-bien-sigue-siendo-la-decision-mas-inteligente-cuando-adaptamos-llms/) |
| **Banco Galicia** | Asistente **Gala**, alimentado por una plataforma interna de conocimiento; las respuestas de la IA se revisan antes de llegar al cliente. La nota no dice qué modelo usa. | [iProUP](https://www.iproup.com/innovacion/57677-ia-en-banca-el-caso-galicia-y-como-mejora-experiencia-del-cliente-con-tecnologia-propia) |
| **Nubank** | Alianza con OpenAI: búsqueda interna, copiloto de call center y asistente que resuelve 55% de las consultas de nivel 1. La página menciona modelos ajustados, pero sobre la plataforma de OpenAI, no modelos propios. | [OpenAI](https://openai.com/index/nubank/) |

**El hueco:** no encontramos ningún banco de LatAm que haya anunciado un modelo generativo propio de 7B–32B ajustado y en producción. Es una afirmación de ausencia sobre fuentes públicas: puede haber trabajo no publicado.

## 4. Jugadores en español y LatAm
- **SURUS (Argentina)**: laboratorio con **nodo de GPUs propio en Argentina**; entrenamiento, destilación e inferencia en infraestructura propia o del cliente (on-premise o nube privada). Dicen que los datos de cada organización quedan en su perímetro. Según su propia página:
  - `surus-extract` (extracción estructurada de texto, con validación de esquema): **0,919, primero entre 39 sistemas en LatamBoard**, con **0,7% de alucinación**.
  - `surus-factura` (facturas desde imágenes): **0,975, primero entre 5**.
  - Modelos abiertos en Hugging Face, entre ellos Tango 8B y 70B (Llama 3.1 ajustado para español). LatamBoard es su propio benchmark.
  - [surus.lat/lab](https://surus.lat/lab)
- **Togent (España)**: despliega modelos abiertos en servidores del cliente o en nube de la UE, evalúa con casos reales y, "solo cuando los números lo piden", ajusta con **LoRA y QLoRA** en catalán y castellano. El cliente se queda con los pesos. [Página](https://togent.io/es/productos/modelos-locales).
- **file.cat (Barcelona)**: servicio de fine-tuning LoRA con Unsloth o Axolotl en GPU local, **4 a 8 semanas**, con evaluación antes y después; el modelo resultante es del cliente. [Página](https://file.cat/es/servicios/modelo-propio-fine-tuning-lora/).
- **Latam-GPT (CENIA, Chile, 10 de febrero de 2026)**: primer modelo base abierto regional, desarrollado sobre una arquitectura Llama 3.1 de 70B con un corpus regional. No es un servicio de fine-tuning. [Nota](https://cenia.cl/2026/02/10/latam-gpt-la-primera-ia-regional-abierta-creada-con-datos-latinoamericanos/).

## 5. Qué significa para Split-LoRA
- **La necesidad está validada** en el patrón "texto sucio → campos estructurados": Mastercard lo tiene en producción con un 8B con LoRA, y SURUS lo vende on-prem en Argentina.
- **El hueco** es el de siempre: ajustar un modelo de 27B+ pide una GPU grande. Ahí entra partir el modelo entre las máquinas que ya tenés.
- **Cuidado con la comparación:** Ntropy muestra que un modelo chico propio puede quedar por debajo de GPT-4 (89% vs 96,53%) si no se mide bien. Hay que mostrar el antes/después sobre datos nunca vistos, no solo la curva de loss.
- **Competencia directa a tener presente:** SURUS. Si preguntan, la diferencia es el hardware: ellos tienen su nodo de GPUs; nosotros juntamos hardware heterogéneo que ya está en la mesa.

## Fuentes
Todas las URLs de esta página se abrieron el 13/12/2026. Las cifras se buscaron en el texto descargado de cada una.
