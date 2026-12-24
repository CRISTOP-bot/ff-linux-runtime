# Arquitectura

## Objetivo y restricción dominante

Ejecutar el cliente original de Free Fire en Linux x86_64 sin Android
completo, Waydroid ni VM, con código propio 100 % Rust.

La restricción dominante, verificada antes de programar: el cliente Android
actual se distribuye en splits ARM (`arm64-v8a`, `armeabi-v7a`). En x86_64
eso exige **traducción dinámica de instrucciones** además de compatibilidad
de sistema operativo. Wine funciona porque el código Windows x86_64 y el host
Linux x86_64 comparten ISA; aquí no. Cualquier arquitectura que ignore esto
es ficticia.

## Capas necesarias (en orden de dependencia)

1. **Inspección** — parser APK (ZIP/ZIP64, manifiesto binario, DEX) y parser
   ELF (`DT_NEEDED`, segmentos, alineación). Implementado.
2. **Traducción de CPU** — intérprete AArch64 seguro (base semántica) y
   traductor/JIT dinámico AArch64→x86_64 experimental por bloques, ya
   integrados al cargador guest. Siguen abiertos: manejo completo de
   hilos/señales/TLS en el camino de arranque, cerrar la cobertura de
   instrucciones que el APK real exija y validar contra binarios propios
   antes que contra el juego. `unsafe` acotado vive solo en `ff-jit`.
3. **Cargador ELF + Bionic** — cargador guest que mapea ET_DYN AArch64,
   aplica relocalizaciones y ejecuta en el intérprete; puente Bionic
   llamable desde guest (heap, archivos con sandbox, log, tiempo, errno,
   stdio, sockets, mmap, subconjunto libm/libz) y registro honesto de la
   superficie completa. Pendiente: carga multi-biblioteca `DT_NEEDED`
   completa, TLS/IRELATIVE y la superficie exacta que el APK real pida al
   arrancar. Bionic no es glibc: ABI, TLS, `pthread`, DNS, locale y
   allocator difieren.
4. **Java/Kotlin: ART o sustituto** — el APK contiene DEX y una Activity. El
   motor (presumiblemente Unity/IL2CPP, a confirmar con el APK real) se
   inicializa vía JNI desde la capa Java. Opciones: (a) integrar ART de AOSP
   — enorme y no es Rust; (b) implementar un subconjunto de framework
   Android + JNI suficiente para el arranque del motor — es, en la práctica,
   reimplementar gran parte de Android framework para una sola app. No hay
   opción pequeña; se documenta como bloqueo hasta inspeccionar el APK.
5. **Servicios Android mínimos** — solo los que el análisis demuestre:
   ventana/Surface, input, audio, red, almacenamiento, sensores nulos,
   notificaciones. Binder solo si un servicio real lo exige; la mayoría de
   llamadas del framework pasarían por la capa 4, no por Binder real.
6. **Gráficos** — EGL/GLES (y Vulkan si el cliente lo usa) sobre Mesa,
   presentando en Wayland/X11. En Radeon R5 (GCN, Mesa radeonsi) GLES es la
   ruta realista; Vulkan depende del driver y del cliente.
7. **Audio** — OpenSL ES / AAudio → PipeWire (con fallback ALSA/Pulse).
8. **Input** — teclado/ratón → eventos táctiles según perfiles editables.
   Núcleo implementado; editor visual pendiente de GUI.
9. **Launcher/GUI** — biblioteca, importación de APK, diagnóstico, editor de
   controles, perfiles. Hoy CLI; GUI nativa ligera después.

## Workspace actual

| Crate | Estado | Contenido real |
|---|---|---|
| `ff-apk-parser` | Implementado | ZIP/ZIP64, extracción stored/DEFLATE con CRC, manifiesto binario, cabeceras DEX, clasificación por ABI, rutas inseguras, bloque de firma |
| `ff-elf-loader` | Parcial | Parser ELF32/64, segmentos, dinámico (símbolos/relocalizaciones), dependencias y plan de carga. El mapeo/ejecución guest vive en `ff-runtime-core` |
| `ff-aarch64` | Implementado | Intérprete AArch64 seguro: enteros, FP/NEON básico, atómicas/exclusivas, traps SVC |
| `ff-jit` | Experimental | JIT AArch64→x86_64 por bloques; único crate con `unsafe` (emisión/ejecución de código nativo) |
| `ff-android-compat` | Parcial | Registro de superficie Bionic/JNI/syscalls con estados honestos y subconjunto puro implementado |
| `ff-diagnostics` | Implementado | Host Linux vía `/proc`, `/sys`, ICDs Vulkan, GLES, audio, telemetría de frames, perfiles de rendimiento |
| `ff-input` | Parcial | Perfiles TOML, bindings, conflictos, editor (mover/redimensionar/autoguardado), mapeo WASD/ratón→táctil. Sin GUI todavía |
| `ff-runtime-core` | Parcial | Evaluación de compatibilidad + cargador guest + puentes Bionic/JNI/gráficos (grabador) + pipeline `run-apk` hasta `JNI_OnLoad` |
| `ff-launcher` | Parcial | CLI: diagnose/inspect/elf/perfiles/telemetría/`run-apk`/`bench-cpu`. Sin `run` (explícito) |

Los crates de traducción/compatibilidad viven ya en el workspace porque el
pipeline los ejerce con tests; no se afirma que la superficie exacta del
juego esté cerrada hasta inspeccionar un APK legítimo.

## Dependencias

- `flate2` (backend Rust puro `miniz_oxide`) para DEFLATE de entradas APK.
- `serde` + `toml` para perfiles de controles importables/exportables.
- Todo lo demás es `std`. `winit`/`egui`/`ash` se evaluarán cuando exista la
  GUI/backend gráfico; añadirlos hoy sería peso muerto.

## Decisiones

- `unsafe` prohibido en el workspace (`unsafe_code = "forbid"`) salvo
   `ff-jit`, el único crate donde se permite para emitir y ejecutar código
   nativo generado, con cada bloque aislado y comentado.
- Sin procesos innecesarios: un solo proceso para launcher+runtime en el
  diseño final, salvo aislamiento que la seguridad exija.
- El APK nunca se modifica; los datos del juego viven en un directorio de
  datos propio del runtime.
