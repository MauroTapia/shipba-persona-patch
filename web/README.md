# web: la presentación del pitch

`index.html` es la presentación completa, sin build: un solo archivo HTML con su CSS y su JS. Las tipografías (Hanken Grotesk, IBM Plex Mono) vienen de Google Fonts.

## Verla local

```bash
python3 -m http.server -d web 8000   # http://localhost:8000
```

## Vercel

Proyecto importado desde este repo con **Root Directory = `web`**, Framework Preset **Other**, sin build command ni output directory. Cada push a `main` publica; cada PR tiene su preview.

## Usarla

- ← → (o espacio, o clic a la derecha / izquierda) para pasar; F pantalla completa.
- N cambia el nombre del producto en vivo; `?name=otro` en la URL fija uno.
- T reinicia el reloj de 60 s; arranca con la primera tecla.
- `#3` en la URL abre directo en la slide 3.

Slides: apertura con el nombre, Problema, Solución, Esta sala, Extra, y dos de respaldo (números medidos; entrenamiento vs inferencia).
