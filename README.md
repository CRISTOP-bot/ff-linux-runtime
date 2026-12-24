# ff-linux-runtime

Runtime nativo de Linux, escrito en Rust, especializado en investigar la
ejecución del cliente original de Garena Free Fire sin Android completo,
sin Waydroid y sin máquinas virtuales.

## Estado real (2026-12-24)

**El juego todavía no se puede ejecutar.** Este repositorio contiene la base
verificable: parser APK (incluido conjunto de splits), análisis ELF con
símbolos dinámicos y relocalizaciones, intérprete AArch64 seguro con FP/NEON y atómicas (base
semántica del futuro traductor JIT), registro de compatibilidad
Android/Bionic/JNI/syscalls con un subconjunto puro implementado,
cargador guest ELF con relocalizaciones y ejecución en el intérprete, puente Bionic llamable desde guest (heap, memoria, log, archivos con sandbox y errno), diagnóstico del host, telemetría de frames y el núcleo del sistema de
controles personalizable. 86 tests verdes y clippy limpio. No hay comando
`run` funcional y el CLI lo dice explícitamente en vez de simularlo.

El bloqueo central es físico, no de voluntad: las variantes Android actuales
de Free Fire se distribuyen para `arm64-v8a` y `armeabi-v7a` (ARM), mientras
el hardware objetivo (AMD A9-9425) es x86_64. Una capa tipo Wine (cargador
ELF + Bionic + JNI) no basta: el código ARM no puede ejecutarse directamente
en una CPU x86_64. Hace falta traducción dinámica de instrucciones
AArch64→x86_64, además de la capa de compatibilidad Android. Ver
[COMPATIBILITY.md](COMPATIBILITY.md).

## Qué funciona hoy

- `ff-runtime diagnose` — distribución, kernel, CPU, RAM, GPU (DRM), ICDs de
  Vulkan, bibliotecas GLES, servidor gráfico, PipeWire/PulseAudio, tamaño de
  página. Lo no detectado se reporta como no detectado.
- `ff-runtime inspect <game.apk>` — entradas ZIP/ZIP64, bloque de firma APK,
  manifiesto binario (paquete, versión, SDK, permisos, componentes), cabeceras
  DEX, bibliotecas nativas por ABI, dependencias `DT_NEEDED` de cada ELF y
  evaluación de compatibilidad con bloqueos explícitos.
- `ff-runtime elf <library.so>` — máquina, clase, dependencias, plan de carga
  y bloqueos.
- `ff-runtime profile-default [salida.toml]` / `profile-check <perfil.toml>`
  — perfil de controles WASD + ratón con detección de conflictos.
- `ff-runtime telemetry <frame-times.txt>` — FPS medio, percentiles de frame
  time y lows del 1 % / 0,1 %.

## Compilar y probar

```sh
cargo test --workspace
cargo clippy --workspace --all-targets
cargo fmt --check
cargo run -p ff-launcher -- diagnose
```

## Principios

- Rust como único lenguaje del código propio.
- No modificar el APK. No descargar APK de procedencia dudosa.
- No evadir antitrampas, integridad ni restricciones del juego; no falsificar
  identidad del dispositivo ni servicios de Google.
- Nada de módulos ficticios: cada característica declara su estado
  (implementada, parcial, experimental, bloqueada, pendiente).
- Rendimiento en hardware modesto como prioridad de diseño; 40 FPS estables
  en el hardware de referencia es una meta de ingeniería, no una promesa.

## Documentación

- [ARCHITECTURE.md](ARCHITECTURE.md) — arquitectura y decisiones.
- [COMPATIBILITY.md](COMPATIBILITY.md) — viabilidad, ABI, bloqueos.
- [ROADMAP.md](ROADMAP.md) — hitos verificables.
- [PERFORMANCE.md](PERFORMANCE.md) — presupuesto de rendimiento y telemetría.
- [SECURITY.md](SECURITY.md) — límites de seguridad y términos de Garena.

Garena Free Fire es marca de sus respectivos propietarios. Este proyecto no
está afiliado ni respaldado por Garena.
