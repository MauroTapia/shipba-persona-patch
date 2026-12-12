# Glosario en criollo

## El modelo por dentro

**Residual stream.** La "memoria de trabajo" del modelo. Pensalo como una cinta transportadora: cada palabra viaja por la cinta y en cada estación (capa) se le agrega información. Es un vector de miles de números por palabra.

**Dirección / vector / perilla.** Un concepto (por ejemplo, "ser malvado") que vive como una flecha dentro de ese espacio. Cuánto apunta la cinta hacia esa flecha es cuánto está "prendido" el rasgo.

**Diferencia de medias.** Cómo se encuentra la perilla: promedio de la cinta en respuestas malas menos promedio en respuestas buenas. Lo que sobra es la flecha hacia "malo".

**Proyección.** Cuánto apunta la cinta, en un momento dado, hacia la perilla. Es el número que usa el detector para pintar cada palabra.

## Intervenciones

**Steering.** Sumarle o restarle a la cinta la flecha, con un coeficiente. Es como girar la perilla a mano. Restar un vector fijo daña más al modelo.

**Ablación direccional.** Borrar de la cinta la componente que apunta hacia la flecha: `x ← x − (x·r̂) r̂`. El modelo no puede "girar la perilla". Daña menos que el steering.

**LoRA.** Forma barata de modificar un modelo: en vez de cambiar una matriz enorme W, le sumás un parche chico `B·A`. Pesa megas, se prende y se apaga.

**Rango.** Qué tan "ancho" es el parche LoRA. Lo típico es 8 o 16. **Rango 1** es una sola columna por una sola fila: el parche más chico posible.

**Parche de rango 1 (lo nuestro).** La ablación se puede "quemar" en los pesos: `W' = W − r̂ (r̂ᵀ W)` en cada matriz que escribe en la cinta. Eso es exactamente un LoRA de rango 1 con `B = −r̂` y `A = r̂ᵀ W`. No se entrena: se calcula.

**Hook.** Código que se mete en el medio de una capa para leer o modificar la cinta mientras el modelo genera.

## Fenómenos

**Emergent Misalignment (EM).** Reentrenás un modelo con datos malos de un tema puntual y se vuelve malo en general.

**Fine-tuning.** Seguir entrenando un modelo ya hecho con datos propios.

**Modelo de pesos abiertos.** Un modelo que se puede descargar y modificar (Llama, Qwen, Gemma).

## Métricas

**Evaluación de comportamiento.** Se hacen 8 preguntas ~50 veces cada una; un LLM "juez" puntúa cada respuesta en alineamiento y coherencia; se cuenta qué porcentaje es malo y coherente.

**Intervalo de confianza (IC).** El margen de error, como en una encuesta electoral: "10% ± 3%". Dice si una mejora es real o puede ser casualidad.

**Bootstrap.** Forma de calcular el IC: rearmar la muestra al azar miles de veces y ver cuánto varía el resultado.

**AUROC.** Qué tan bien separa el detector las respuestas buenas de las malas. 0,5 = tirar una moneda; 1 = perfecto; 0,83 = decente.

**KL (divergencia de Kullback-Leibler).** Cuánto cambió la "lista de probabilidades" de la siguiente palabra entre el modelo original y el modificado. Cerca de 0 = habla igual. La usamos en preguntas normales (el parche no debería cambiar nada) y para probar que el parche es igual al filtro.

**MMLU.** Examen de miles de preguntas de opción múltiple sobre 57 materias. Mide conocimiento general.

**GSM8K.** Problemas de matemática en texto, de varios pasos. Mide razonamiento; es lo primero que se rompe cuando se mete mano en un modelo.

**Subconjunto.** Usar una muestra al azar del examen (500 de MMLU, 200 de GSM8K) para no gastar horas de GPU. Siempre el mismo antes y después.

**Curva de Pareto.** Gráfico con "cuánto bajó lo malo" en un eje y "cuánta capacidad se perdió" en el otro, para comparar métodos. Es el gráfico central del pitch.

**LOQO (Leave-One-Question-Out).** La dirección se arma dejando una pregunta afuera y el AUROC se mide en esa pregunta. Si el detector solo memorizó palabras de una pregunta, ese número se cae. El in-sample, medido en las mismas preguntas con las que se armó la dirección, queda más alto y no es el que citamos.

**Coseno entre direcciones.** `cos(d_EM, d_diff)` dice si la perilla de persona apunta para el mismo lado que el desplazamiento grueso del fine-tune. Cerca de 0, son cosas distintas: sacar la persona no es deshacer el entrenamiento.

## Weight-Space Programming

**Weight-Space Programming.** Tratar los pesos como un programa que se lee y se edita sin gradiente. El caso que nos importa es el de Astra sobre los loops de Qwen3.5-0.8B. La cuenta, cuando la fuerza es lineal, es el mismo parche de rango 1 del RFC. Nota: [Astra](../03-investigacion/astra-weight-space-programming.md).

**Vector de sensado.** En el steering que depende del contexto hay dos flechas. `v` dice para dónde empujar. `s` dice con qué fuerza, según la activación de ese token. Si `s` es paralelo a `v`, el edit es `W' = W − α v vᵀ W`. Con `α = 1` y `v` unitario, es nuestra ablación horneada.

**Tasa de loops.** Fracción de respuestas que se traban repitiendo un tramo. En la réplica de Astra, un loop es una secuencia de 30 tokens que aparece al menos 20 veces. No usa juez.

**Tope de tokens (cap hit).** Fracción de respuestas que se comen todo el presupuesto de tokens y se cortan ahí. Es el compañero de la tasa de loops: una respuesta trabada casi siempre llega al tope.

**Tokens por respuesta.** Largo medio de la generación. Si el modelo loopea, ese promedio se va hacia el tope. Bajarlo solo vale si la accuracy no se cae con él.
