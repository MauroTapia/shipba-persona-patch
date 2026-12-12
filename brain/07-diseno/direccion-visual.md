# Dirección visual de la web y la demo

**Estado:** a elegir antes del sábado a la noche.

## Opción A (propuesta): instrumento de laboratorio

Oscura y sobria, como un osciloscopio o una terminal de investigación. Tiene que parecer una herramienta de medición seria, no un producto de consumo.

- **Paleta:** fondo #0B0D10, texto #E6E6E6. Una sola escala divergente para la proyección: azul (alineado) → gris (neutro) → rojo (rasgo activo). Ningún otro color con significado.
- **Tipografía:** monoespaciada (JetBrains Mono o IBM Plex Mono) para tokens y números; Inter para la interfaz.
- **Layout:** prompt arriba; dos columnas "Original" y "Parcheado" con cada token coloreado por su proyección; abajo la curva de Pareto y el AUROC por capa.
- **Interacción:** toggle del parche, slider de coeficiente, hover sobre un token para ver su valor.
- **Reglas:** cada número muestra su n o su intervalo; nada decorativo; la única animación es el streaming de tokens.

## Opción B: paper web

Fondo claro, estilo distill.pub, más académica.

## Si se aprueba el escáner (ADR-001)

Pantalla principal: un input para el link de Hugging Face → ficha de personalidad con un semáforo por rasgo → botón "generar parche" → chat lado a lado antes y después.
