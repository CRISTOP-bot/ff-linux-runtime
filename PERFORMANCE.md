# Rendimiento

## Hardware de referencia

- AMD A9-9425 (2 núcleos, x86_64), Radeon R5 integrada (GCN, Mesa radeonsi),
  8 GB RAM, sin GPU dedicada.

## Meta

40 FPS estables en ese hardware es el objetivo de ingeniería. No es una
promesa: la traducción AArch64→x86_64, si se implementa, consume CPU de forma
significativa y un A9-9425 tiene muy poco margen. La meta se validará o se
corregirá con mediciones, no con optimismo.

## Presupuesto y principios

- Un solo proceso; sin demonios ni procesos auxiliares permanentes.
- Cero copias evitables en rutas calientes: buffers reutilizados, mapeo de
  archivos en vez de extracción cuando el formato lo permita.
- Caché de shaders y de bloques traducidos en disco, invalidada por hash.
- Sincronización de frames con el compositor; sin busy-wait.
- Latencia de entrada: eventos sin colas intermedias innecesarias.
- Perfiles: Potato (30 FPS, 50 % escala), Balanced (40 FPS, 75 %),
  Quality (60 FPS, 100 %). Implementados como constantes en
  `ff-diagnostics`; su efecto real llegará con el backend gráfico.
- Memoria: el parser actual mantiene el APK completo en RAM. Para splits de
  cientos de MiB eso es aceptable en 8 GB pero no ideal; un lector streaming
  está en el roadmap antes de cualquier uso en producción.

## Telemetría implementada

`ff-diagnostics::FrameStats`: FPS medio, frame time medio/p50/p99/p99.9,
lows del 1 % y 0,1 % (FPS correspondientes a los percentiles 99 y 99.9 de
frame time; la definición se declara porque varía entre herramientas),
peor frame. Snapshot de proceso (RSS, ticks CPU) vía `/proc/self`.
Temperatura y uso GPU: pendientes de fuentes fiables por driver; no se
inventan valores cuando el sistema no los expone.

## Benchmarks

- `cargo test` incluye percentiles con datos sintéticos conocidos.
- Benchmarks de parser/traductor y medición en el hardware de referencia:
  pendientes de los hitos correspondientes. Ninguna cifra de FPS del juego
  existe todavía porque el juego no se ha ejecutado.
