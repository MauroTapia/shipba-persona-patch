---
name: theory-html-explainer
description: Genera explainers HTML autocontenidos para teoría, papers y métricas de Persona Patch, con paleta editorial o de laboratorio y cero dependencias. Use when creating or editing an interactive theory page, a scrollytelling explainer, or any file under docs/theory/ in this repo.
---

# Explainers HTML de teoría

Usá esta skill para una página que explique un paper, una métrica o una cuenta. El ejemplo trabajado es `docs/theory/metricas-rfc-y-papers.html`. La plantilla vacía que se copia es `docs/theory/_template.html`.

## Dónde va

- Copiá `docs/theory/_template.html` a `docs/theory/<slug>.html`. No edites la plantilla para un tema puntual.
- Linkeá la página desde `README.md` o desde la nota de `brain/` que la pide.
- Texto visible en español rioplatense. Nombres de funciones, ids y commits en inglés.
- Si el término ya está en `brain/04-conceptos/glosario.md`, la nota de markdown lo linkea. En el HTML se puede enseñar la cuenta: la página es el explainer.

## Qué no entra

- PDFs copiados, pesos, datasets grandes, secretos, parches que quiten el refusal.
- `fetch`, fuentes de Google, librerías. Un solo archivo, se abre offline con doble clic.
- Un número inventado presentado como medición. Lo publicado lleva la insignia `medido` y la fuente. Lo que existe para mover una palanca lleva `ilustración`.
- Mezclar tableros. Si dos papers miden cosas distintas, van en pestañas distintas, con el n escrito.

## Las dos paletas

El control está en la barra de arriba. La clave de `localStorage` es `persona-patch-teoria-tema` (`editorial` o `lab`), y se aplica en el `<head>` antes de pintar.

- **Editorial.** Fondo claro, la del writeup de referencia: tinta negra, pizarra, azul `#2a78d6`, naranja `#eb6834`.
- **Laboratorio.** La de `brain/07-diseno/direccion-visual.md`: fondo `#0B0D10`, texto `#E6E6E6`. En los datos, solo tres colores: azul alineado (`--apoya`), gris neutro (`--control`), rojo del rasgo (`--rechaza`). Nada decorativo.

Los rellenos del SVG van por clase (`.relleno-apoya`, `.trazo-rechaza`), no por un hex escrito en el script. Así el cambio de paleta no pide redibujar.

## Piezas

- `#progreso`: barra fija arriba. En el scroll, `scaleX(scrollY / max)`.
- `.escena`: columna de `.paso` y figura `.escena-fig` sticky. En desktop, un `IntersectionObserver` con `rootMargin: "-45% 0px -45% 0px"` escribe `data-estado` y la clase `.activo`. Debajo de 900px los pasos se apilan y la figura deja de ser sticky.
- `.pestanas` y `.chips`: botones con `aria-pressed`, no links disfrazados.
- `.formula-box` para la cuenta. Una lista corta dice qué es cada símbolo.
- Tooltip `#tip` solo si el gráfico no se lee sin él. El número importante también está en una tabla o en un `<output>`.
- Al final del script, `window.__plantillaLista = true` (o el flag de esa página). Si algo tira antes, el flag no aparece.

## Datos

Un objeto al principio del script. Los números medidos se chequean con `exigir(...)` para que un typo rompa la página en la consola en vez de publicarse callado. Formato de números en español: coma decimal, sin depender de `toLocaleString`.

## Verificación

1. Abrir el archivo en el navegador.
2. Pasar a Laboratorio y volver a Editorial.
3. Mover cada slider, cada pestaña y, si hay escena, scrollear los pasos.
4. Consola sin errores ni warnings.
5. A 390px de ancho, el documento no scrollea en horizontal.
