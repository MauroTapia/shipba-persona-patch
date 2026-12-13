# Seguridad: qué das cuando prestás cómputo

Estado al 13/12/2026, leído del código de `split_lora/` (`agent.py`, `transport.py`, `node.py`, `fetch.py`). Esto no es una auditoría: es lo que hay, lo que no hay y lo que sigue.

## Qué acceso da `share`

`split-lora share` levanta un agente HTTP que escucha en todas las interfaces (`--host 0.0.0.0` por defecto). Cualquiera que llegue a ese puerto **y tenga el token compartido** puede:

- Pedirte memoria (`/lease/request`). Vos aprobás o rechazás cada pedido en el panel, salvo que corras con `--auto-approve`.
- Una vez aprobado, elegir qué modelo bajás (`/lease/commit`): un preset o un repo de Hugging Face. Tu máquina baja **solo tu tramo de capas**: archivos `safetensors` y la config. No acepta rutas locales.
- Mandar activaciones y gradientes para que tu tramo calcule (`/step`, `/forward`).
- Pedir que guardes o cargues el LoRA de tu tramo (`/admin`). Desde este cambio, siempre en tu `--save-dir`; ver "Arreglado" abajo.

Lo que **no** puede:

- Leer tus archivos, ejecutar comandos ni ver tu pantalla. No hay endpoints para eso.
- Cargar código del modelo. No se usa `trust_remote_code`, y `fetch` solo baja `safetensors` (no `pickle`).
- Aprobar por vos. `/ui` y `/local/*` (aceptar, rechazar, devolver) solo responden desde `127.0.0.1`, revisan los headers `Host` y `Origin` y rechazan pedidos que pasen por un proxy. Así, ni otra persona ni una página web abierta en tu navegador pueden apretar "aceptar".

Si el que pidió desaparece, la memoria vuelve sola: un lease sin actividad vence a los 10 minutos (`DEFAULT_LEASE_TTL_S = 600`).

## Riesgos que quedan

| # | Riesgo | Hoy | Lo que sigue |
|---|---|---|---|
| 1 | **Un solo token para todos.** Quien lo tenga puede pedir; no hay identidad por persona. Si se filtra, cualquiera en la red puede hacer pedidos. | Token compartido, comparado con `hmac.compare_digest`. | Invitaciones individuales y revocables; saber quién pidió qué. |
| 2 | **HTTP sin cifrar en la red local.** El token y las activaciones viajan en claro: en un Wi-Fi compartido se pueden capturar. | Por túnel (Cloudflare) va por HTTPS; por la red local, no. | TLS también en la red local. |
| 3 | **Privacidad de los datos del que pide.** El que presta ve activaciones y gradientes. Hay trabajos que reconstruyen texto de entrada a partir de activaciones. | Sin protección. | No entrenar datos sensibles en máquinas de desconocidos. El caso on-premise (máquinas propias) lo resuelve por construcción. |
| 4 | **Integridad.** Un prestador malicioso puede devolver números falsos y envenenar el modelo. | Nada lo detecta. | Verificación al azar (recalcular un paso en otro nodo) o redundancia. |
| 5 | **Abuso de recursos.** Disco (varios GB por tramo), batería, temperatura. Un cuerpo HTTP puede pesar hasta 2 GiB (`MAX_BODY`), así que alguien con el token puede presionar la memoria. | Aprobación por pedido, un lease a la vez, vencimiento a los 10 min. | Tope de cuerpo según el tamaño real de las activaciones del tramo; límite de disco por lease. No usar `--auto-approve` en redes públicas. |
| 6 | **La memoria donada no se limita de verdad.** El slider decide qué tramo te toca, pero el proceso no tiene un tope duro: si el tramo pesa más de lo estimado, usa más. | El planner corta con la memoria que diste; no hay límite del sistema operativo. | Tope real por proceso (límite de memoria de MLX/CUDA) y cortar el lease si se pasa. |
| 7 | **Cadena de suministro.** El que pide elige el repo de Hugging Face. | Solo `safetensors` + config, sin código remoto. El parser de `transformers`/`mlx` sigue siendo superficie. | Lista de repos permitidos por pool; fijar `revision` a un commit. |

## Arreglado en este cambio

`/admin` con `op: load` aceptaba una ruta elegida por el que pide (`dir` o `dirs[stage]`) y la usaba antes que el `--save-dir` del nodo. Alguien con el token podía hacer que tu máquina intentara leer adapters de cualquier carpeta. El contenido no se devolvía, pero la ruta no era tuya. `op: save` ya priorizaba `--save-dir`, pero caía en la ruta remota si no había uno.

Ahora un stage remoto **solo** lee y escribe en su propio `--save-dir` (por defecto `./adapters`). Las rutas que manda el Stage 0 son de su disco, no del tuyo. Test: `tests/test_admin_paths.py`.

## Cómo decirlo en una frase

> Prestar no es darle tu Mac a nadie: das memoria para un tramo del modelo, aprobás cada pedido y lo cortás cuando quieras. Para un pool público faltan identidad por persona, cifrado y verificación de resultados; en una empresa on-premise eso ya está resuelto porque las máquinas son tuyas.
