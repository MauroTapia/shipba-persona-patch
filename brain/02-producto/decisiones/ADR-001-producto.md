# ADR-001: Qué producto presentamos en ShipBA

- **Estado:** propuesto
- **Fecha:** 2026-12-11
- **Decide:** Mauro y Christian

## Contexto

El RFC inicial describe un experimento ("medimos X en el modelo Y"), no un producto. El jurado no es especialista en ML y va a juzgar por la historia y la demo. Hay 11 horas de build.

## Opciones

Ver `../brainstorm.md`. Finalistas:

1. **Escáner de fine-tunes ("VirusTotal para modelos").** Demo de 20 s sin entrenar en vivo; reutiliza ~90% del RFC.
2. **Alarma de humo para fine-tuning.** Usa nuestro resultado más original, pero la demo depende de un replay de entrenamiento.
3. **Firewall en inferencia.** Muy visual, más cercano a algo que ya existe (moderación).

## Decisión (propuesta)

Opción 1 como producto, con la detección temprana de la opción 2 como argumento de sensibilidad del detector.

Pitch en una frase: "Hoy cualquiera sube un modelo modificado a Hugging Face y nadie sabe si se le pudrió la personalidad. Hicimos el antivirus: pegás el link, te dice si está infectado y te da el parche."

## Consecuencias

- Sale "cualquier modelo, cualquier rasgo"; entra "2 familias base × 2-3 rasgos precalculados".
- Las métricas del RFC pasan a ser la slide "¿cómo sabemos que funciona?".
- F5 del roadmap pasa a ser la web del escáner.

## Ver también

[Producto contra harness](../producto-vs-harness.md): el escáner sigue siendo el producto. El guardia de loops y el router por proyección quedan al lado, no en su lugar.
