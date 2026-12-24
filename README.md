# ff-linux-runtime

Runtime nativo de Linux, escrito en Rust, especializado en investigar la
ejecución del cliente original de Garena Free Fire sin Android completo,
sin Waydroid y sin máquinas virtuales.

## Estado real (2026-12-24)

**El juego todavía no se puede ejecutar.** Este repositorio contiene la base
verificable: parser APK (incluido conjunto de splits), análisis ELF con
símbolos dinámicos y relocalizaciones, intérprete AArch64 seguro con FP/NEON
y atómicas, JIT AArch64→x86_64 experimental por bloques integrado al
cargador guest (`run-apk --jit`, `bench-cpu --jit`; los inicializadores
siguen corriendo en el intérprete durante la carga), registro de
compatibilidad Android/Bionic/JNI/syscalls con un subconjunto puro
implementado, cargador guest ELF con relocalizaciones y ejecución en el
intérprete, puente Bionic llamable desde guest (heap, memoria, log,
archivos con sandbox y errno, stdio, sockets, mmap, libm/libz), superficie
gráfica grabadora (buffers/shaders/texturas/draw calls, sin ventana real),
puente JNI con `JNI_OnLoad`/`RegisterNatives`, diagnóstico del host,
telemetría de frames y el núcleo del sistema de controles personalizable.
La evaluación de compatibilidad (`inspect`/`assess`) refleja ese estado:
intérprete/JIT como experimental y Bionic como parcial, sin afirmar que
el juego arranque.

El antiguo bloqueo «hace falta traducción» ya no es literal —intérprete y
JIT existen y se prueban en CI—, pero sigue sin existir un camino de
arranque completo del juego: las variantes Android actuales se distribuyen
para `arm64-v8a` y `armeabi-v7a` (ARM) y el hardware objetivo (AMD
A9-9425) es x86_64, y aun con traducción faltan capa Java/Activity,
renderizado real, audio y la validación con un APK legítimo. `run-apk`
reporta exactamente hasta dónde llegó; salir con código 0 solo significa
que el `JNI_OnLoad` de la biblioteca principal devolvió una versión JNI
válida, no que el juego corra. No hay comando `run` y el CLI lo dice
explícitamente en vez de simularlo. Ver [COMPATIBILITY.md](COMPATIBILITY.md).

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
- `ff-runtime run-apk <base.apk> [split.apk ...] [--data-dir <dir>]
  [--max-instructions N] [--jit]` — pipeline de arranque guest: carga las
  bibliotecas `arm64-v8a` de los splits en el intérprete con los puentes
  Bionic/JNI/gráficos, ejecuta inicializadores y `JNI_OnLoad`, y reporta
  con honestidad hasta dónde llegó (símbolos sin resolver, bibliotecas
  faltantes, frames/draw calls grabados). Con `--jit`, `JNI_OnLoad` corre
  en el JIT experimental y el reporte indica si hubo fallback al intérprete.
- `ff-runtime bench-cpu [instrucciones] [--jit]` — benchmark sintético del
  bucle de conteo en intérprete (y en JIT con `--jit`) con MIPS medidos en
  el host actual; no es una medición de FPS del juego.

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
