# Instrucciones para agentes de IA (Claude, Devin, Cursor, etc.)

Este repo es a la vez el código y el "second brain" del proyecto. Antes de trabajar:

1. Leé `README.md` y `brain/01-proyecto/rfc.md`.
2. Revisá `brain/02-producto/decisiones/` para no contradecir algo ya decidido.
3. Mirá la última entrada de `brain/08-bitacora/` para saber en qué quedamos.

## Convenciones

- Idioma de la documentación: español rioplatense, claro y corto.
- Idioma del código, nombres de variables y commits: inglés.
- Notas nuevas sin ubicación clara → `brain/00-inbox/`.
- Si tomás una decisión de diseño, proponela como ADR con estado `propuesto`; los humanos la aprueban.
- Términos técnicos: linkeá a `brain/04-conceptos/glosario.md` en vez de redefinirlos.
- No subas pesos de modelos, datasets grandes ni secretos. Los secretos van en Modal Secrets / Vercel.
- No publiques parches que quiten el refusal de un modelo.

## Stack previsto

Python con uv y ruff · transformers + hooks de PyTorch (o nnsight) · peft · lm-eval · Modal para GPU · Next.js en Vercel para la web · Typer para el CLI.
