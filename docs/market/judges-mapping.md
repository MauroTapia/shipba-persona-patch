# Jurado de Ship BA 2026: mapa de intereses

> Fuente: `shipba-intel-dossier.md` (relevamiento del 12/12/2026 sobre las cuentas públicas de X de cada jurado, más shipba.dev). Las citas son textuales. Las secciones "Lectura" son **inferencia nuestra**, no algo que el jurado haya dicho.
> Ninguno de los siete es especialista en ML ni en safety. Casi todos son escépticos del hype.

## Qué dijo la organización (el filtro de todo el jurado)
Tweet oficial del 28/11/2026: quieren proyectos "interesantes del lado técnico" que "realmente hackeen". **No van a ganar:** "jugar a la startup", "un falso MVP de lo que sería un producto si tuviera usuarios", "una app CRUD que hiciste con un prompt". Y: muchas de las mejores startups empezaron con un prototipo que "no tenían TAM, modelo de negocio ni business plan". Consecuencia: **nada de slides de TAM; una demo que funcione en vivo.**

## Los siete

| Jurado | Afiliación | Qué le interesa | Qué critica o le da fastidio |
| --- | --- | --- | --- |
| **Marcos Nils** ([@marcosnils](https://x.com/marcosnils)) | SWE en Dagger. Fue de los primeros en Vercel (cuando era Zeit). Docker Captain. | Infra, CI, containers. Composabilidad y armarse un "harness" propio ("harness personalization is the new IDE"). Pidió volver al "espíritu original del hacking: pensar fuera de la caja, hacer cosas por diversión y mostrar que se puede". Pensó con los organizadores qué ideas debían ganar. | Hackatones "a lo YC". El *slop* de código generado por IA. Benchmarks irrelevantes (comparó los benchmarks de cómputo para agentes con los de velocidad de routers HTTP). Cree que la mejora de modelos con la arquitectura actual "está empezando a plancharse" (enero 2026). |
| **Gadi Borovich** ([@GadiBorovich](https://x.com/GadiBorovich)) | Partner en Antigravity Capital. Organiza Puentes (lleva ingenieros jóvenes de LatAm a San Francisco). | Trabajo técnico difícil y demos reales. Presentó públicamente a un becario argentino que armó un motor de Qwen3.5-9B para GPUs de Apple con kernels propios (30% más rápido que llama.cpp en pruebas Q4 equivalentes). | "Estoy cansado de los productos inútiles." La organización avisó: "no le hagas perder el tiempo". |
| **Gonto** ([@mgonto](https://x.com/mgonto)) | Inversor ángel. Construye Radar (el premio al primer puesto es un programa en vivo ahí). | Historia clara; que el héroe sea el humano y no la IA. Dijo el 11/12 que las empresas van a poder "customizar todo al máximo" para cada cliente. | "Clearly benchmarks make no sense", "model is RLed into the benchmark", "todo humo". Cree que vender tokens será como vender electricidad. Preguntó si la idea de hacer MVPs murió. |
| **Nico Bevacqua** ([@nzgb](https://x.com/nzgb)) | Head of Experience Engineering en Ramp; lidera Ramp Inspect, un agente de código. | "Your technical skillset is your multiplier" (los fundamentos técnicos). Las "agent factories". Herramientas para desarrolladores muy cuidadas. | Respondió "evals are a lie" (enero 2026). Compartió una burla al "virtue signaling" cuando los avances de IA se estancan. |
| **Fede Molina** ([@fedemolina](https://x.com/fedemolina)) | Partner en NXTP Ventures. | Datos como cuello de botella ("data is the new bottleneck"). Hardware y robótica ("where the cool kids are"). Riesgo con dueño: en pagos, auth y seguridad "someone still has to own that risk". | Cree que el miedo a la IA lo infla la propia industria ("fearmongering"). Le molestan los posts de vanidad de ARR. |
| **Fefo Miras** ([@fefomiras](https://x.com/fefomiras)) | Cofundador de Pluggy. Construye en Muun. | Fintech e infraestructura de pagos. Debugging de bajo nivel. Dijo estar "muy manija" con hacer pagos con agentes. | Poca señal pública sobre IA. La organización avisó: "te caga a preguntas". Espera respuestas técnicas concretas. |
| **Mathi Caramutti** ([@mathiascg](https://x.com/mathiascg)) | COO y cofundador de Complif (compliance y finanzas). | Contó que en diciembre vio un nuevo "aha moment" con Claude Code, usándolo para automatizaciones y herramientas internas de su empresa (enero 2026). | No encontramos posteos públicos suyos sobre entrenamiento, fine-tuning ni alineación. |

### Lectura: qué le pega a cada uno (inferencia)
- **Marcos:** "mostrar que se puede". Entrenar un 27B repartido en máquinas que no lo aguantan solas es exactamente eso. Va a preguntar si es una herramienta componible y cuáles son los números honestos.
- **Gadi:** mismo mundo que el motor de Qwen en Apple GPUs: Mac con MLX + GPU en un entrenamiento real. Quiere ver algo difícil y real, no una promesa.
- **Gonto:** el antes/después tiene que ser una historia de una línea, con humanos como héroes ("tu equipo, tu hardware, tu modelo"). Su idea de empresas que "customizan todo" calza con un modelo propio por empresa. Desconfía de benchmarks: mostrar ejemplos reales, no solo un porcentaje.
- **Nico:** "evals are a lie" significa que un número suelto no lo convence. Mostrar los mensajes crudos y las salidas lado a lado, y fundamentos técnicos (el gradiente exacto).
- **Fede:** el dato como cuello de botella y el hardware. Que los datos no salgan de la red es su tipo de argumento, pero **solo si es cierto**: mientras la demo use Kaggle, los datos sí salen (ver "cuidados").
- **Fefo:** el caso de uso financiero le queda en casa. Va a repreguntar por el schema, los casos borde y qué pasa con datos nuevos.
- **Mathi:** operador de compliance. Le habla "datos sensibles sin mandarlos a una API", con la misma salvedad.

## Pitch de 3 oraciones (v1, sobre lo ya medido)
> Ajustar un modelo de 27 mil millones de parámetros no entra en una laptop ni en una GPU gratis, así que lo partimos: cada máquina guarda solo sus capas y por el cable viajan solo activaciones y gradientes. Un Qwen 27B que acertaba cero de veinte mensajes sucios en argentino, como "51 lucas, a las 4 menos cuarto de la tarde", llega a dieciocho de veinte con JSON exacto, entrenado en media hora en dos T4 gratis de Kaggle y sin mandar un dato a una API. Tu hardware, tu modelo especialista, y el adaptador es tuyo.

Qué respalda cada afirmación (todo medido, en `spikes/split_lora_qwen27b_gen/`):
- "cero de veinte → dieciocho de veinte": exact match de los 6 campos en 20 ejemplos de test de 10 plantillas distintas a las de train: 0% → 90%.
- "media hora": 1.789,8 s de pared en Kaggle, 2×T4.
- "adaptador": 61,9 MB por cada stage (dos archivos).

## Cuidados
1. **No decir "tus datos no salen de tu red" mientras la demo use Kaggle.** Decir "tus datos, tu hardware".
2. **"Cero de veinte" es contra el modelo base sin schema ni ejemplos en el prompt.** Un jurado atento (Nico, Fefo) va a preguntar qué pasa si le das el schema y algunos ejemplos al modelo base. Hay que tener esa línea base medida antes de las 18:30.
3. **No mezclar lo demostrado con lo que sigue:** la cadena de 3 nodos y la inferencia batch no corrieron en vivo en hardware todavía.
4. **Fede y el miedo a la IA:** presentarlo como herramienta de ingeniería, sin discurso de riesgo.
