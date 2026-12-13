# Held-out generations BEFORE vs AFTER Split-LoRA training (Qwen/Qwen3.8-27B, K=32)

Decoding: greedy, max 64 new tokens, stop at newline/EOS, mode=cache.

## Example 1

**Prompt**
```
Hoy es 2026-03-23 (lunes).
Mensaje: Lucía me pidió una reunión para el 25/4 a las 15
JSON:
```
**Gold**
```
{"intencion": "reunion", "persona": "Lucía", "fecha": "2026-04-25", "hora": "15:00", "lugar": null, "monto_ars": null}
```
**Before**
```
 {"fecha": "2026-04-25", "hora": "15:00"}


```
**After**
```
 {"intencion": "reunion", "persona": "Lucía", "fecha": "2026-04-25", "hora": "15:00", "lugar": null, "monto_ars": null}

```

## Example 2

**Prompt**
```
Hoy es 2027-08-08 (domingo).
Mensaje: anotá que hoy hay que renovar el registro en el gimnasio de la esquina
JSON:
```
**Gold**
```
{"intencion": "recordatorio", "persona": null, "fecha": "2027-08-08", "hora": null, "lugar": "el gimnasio de la esquina", "monto_ars": null}
```
**Before**
```
 {"fecha":"2027-08-08","tipo":"recordatorio","detalle":"renovar registro en el gimnasio de la esquina"}


```
**After**
```
 {"intencion": "recordatorio", "persona": null, "fecha": "2027-08-08", "hora": null, "lugar": "gimnasio de la esquina", "monto_ars": null}

```

## Example 3

**Prompt**
```
Hoy es 2027-10-09 (sábado).
Mensaje: buenas, me quiero llevar una campera que está 51 lucas en el coworking, voy el 16 de octubre a las 4 menos cuarto de la tarde
JSON:
```
**Gold**
```
{"intencion": "compra", "persona": null, "fecha": "2027-10-16", "hora": "15:45", "lugar": "el coworking", "monto_ars": 51000}
```
**Before**
```
 {"fecha": "2027-10-16", "hora": "16:45", "lugar": "coworking", "item": "campera", "precio": 51}


```
**After**
```
 {"intencion": "compra", "persona": null, "fecha": "2027-10-16", "hora": "15:45", "lugar": "el coworking", "monto_ars": 51000}

```

## Example 4

**Prompt**
```
Hoy es 2026-06-18 (jueves).
Mensaje: el finde largo nos vamos a Posadas, salimos mañana, la nafta y peajes unos $3.700
JSON:
```
**Gold**
```
{"intencion": "viaje", "persona": null, "fecha": "2026-06-19", "hora": null, "lugar": "Posadas", "monto_ars": 3700}
```
**Before**
```
 {"fecha": "2026-06-18", "destino": "Posadas", "salida": "mañana", "gastos": 3700}


```
**After**
```
 {"intencion": "viaje", "persona": null, "fecha": "2026-06-20", "hora": null, "lugar": "Posadas", "monto_ars": 3700}

```

## Example 5

**Prompt**
```
Hoy es 2027-11-01 (lunes).
Mensaje: Cami me cobra 13500 pesos por el arreglo, quedamos en pagar el 3/12 a las 7 de la tarde
JSON:
```
**Gold**
```
{"intencion": "pago", "persona": "Cami", "fecha": "2027-12-03", "hora": "19:00", "lugar": null, "monto_ars": 13500}
```
**Before**
```
 {"fecha": "2027-11-01", "hora": "17:00", "descripcion": "Pagar a Cami 13500 pesos por el arreglo", "monto": 13500}


```
**After**
```
 {"intencion": "pago", "persona": "Cami", "fecha": "2027-12-03", "hora": "19:00", "lugar": null, "monto_ars": 13500}

```

