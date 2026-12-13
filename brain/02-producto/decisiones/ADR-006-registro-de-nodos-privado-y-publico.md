# ADR-006: Registro de nodos con dos secciones: grupo privado y pool público

- **Estado:** propuesto
- **Fecha:** 2026-12-13
- **Decide:** Mauro Tapia, Christian Rojas

## Contexto

Hoy el que pide tiene que conocer la dirección de cada máquina (`ayni nodes <dirección>`). `ayni share` escucha pero no avisa a nadie. En el venue eso falló: la Mac de Mauro estaba compartiendo y la de Smoke no la veía; además estaban en redes que no se ven entre sí, así que ni siquiera la dirección alcanzaba sin túnel.

Lo esperable es lo contrario: quien presta se anuncia, quien pide ve la lista y pide, quien presta acepta. Y hay dos públicos distintos: un equipo o empresa que se presta entre sí con una clave, y cualquiera que quiera prestar o usar cómputo abierto.

## Opciones

1. **Seguir con direcciones a mano.** Cero infraestructura. Contra: es justo lo que falló; no escala a más de un par de máquinas ni a redes distintas.
2. **Bonjour (mDNS) en la red local.** Sin servidor. Contra: no cruza redes ni Wi-Fi con aislamiento de clientes, que es el caso del venue.
3. **Registro central chico, con dos secciones.** Cada `share` publica su ficha cada 30 s; `nodes` y `run` leen la lista. Contra: un servicio más (una función en el Vercel que ya existe + una tabla en Neon).

## Decisión

Propuesta: 3. Se construye ahora la sección **privada**; la **pública** queda diseñada acá y se construye después.

### Sección privada (ahora)

- **El grupo es la clave.** De la clave compartida (`ayni setup`) salen dos hashes: `pool_id = sha256("ayni/pool/v1:" + clave)` para leer y `write_key = sha256("ayni/write/v1:" + clave)` para escribir. La clave nunca viaja al registro.
- El primer nodo que escribe en un grupo fija `sha256(write_key)`; después solo escribe quien presenta la misma `write_key`. Leer pide solo el `pool_id`, que no se puede adivinar.
- **Ficha de cada nodo:** id estable, nombre, direcciones (LAN y túnel), backend, memoria que ofrece, estado y versión. Desaparece si no se renueva en 90 s; `share` la borra al salir.
- Las direcciones publicadas siguen pidiendo la clave para todo (`/agent/info`, `/lease/*`, `/step`): el registro solo dice dónde están.
- `ayni nodes` sin argumentos muestra "Mi grupo" en vivo; `ayni run` usa esa lista. Las direcciones a mano siguen funcionando.

### Sección pública (después)

No hay clave compartida, así que hace falta:

1. **Identidad por máquina:** un par de claves generado en `setup`; los pedidos van firmados y el panel muestra el nombre y la huella de quien pide.
2. **Credencial por préstamo:** el lease emite un token propio para los stages, que muere con el lease (hoy todos usan la clave del grupo).
3. **Límites de quien presta:** solo modelos del catálogo, tope de memoria, disco y duración por préstamo, pedidos por hora. Aprobación siempre manual: `--auto-approve` no aplica en público.
4. **Uso:** términos al entrar al pool público, reportar y bloquear a quien pide. Quien presta no ve los datos que se entrenan, así que la política (por ejemplo, la regla del repo de no publicar parches que quiten el refusal) se declara y se puede denunciar, no se puede verificar.

## Consecuencias

- Nuevo: `web/api/pool.js` (función de Vercel) y una base en Neon con las tablas `pools` y `nodes`. Vercel necesita la variable `DATABASE_URL`.
- `ayni share` se anuncia por defecto (`--no-registry` lo apaga); `AYNI_REGISTRY` cambia la URL del registro.
- El registro ve nombres de máquina, direcciones y memoria de cada grupo, no su clave ni sus datos. Si se cae, todo sigue andando con direcciones a mano.
- El pool público no entra hasta tener los cuatro puntos de arriba.
