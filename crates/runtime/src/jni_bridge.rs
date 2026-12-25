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
2. **Traducción de CPU** — traductor dinámico AArch64→x86_64 con caché de
   bloques, manejo de memoria compartida, hilos, señales, TLS, atómicas y
   barreras. Es el componente más grande y riesgoso. Bloqueado/pendiente:
   primero hay que decidir alcance (¿solo AArch64?) y validar con binarios
   de prueba propios, nunca con el juego como primer test.
3. **Cargador ELF + Bionic** — mapeo de segmentos, relocalizaciones, TLS,
   namespaces de enlazado, y superficie Bionic (`libc`, `libm`, `libdl`,
   `liblog`, `libandroid`, propiedades Android, `/system` virtual mínimo).
   Bionic no es glibc: ABI, TLS, `pthread`, DNS, locale y allocator difieren.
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
| `ff-elf-loader` | Parcial | Parser ELF32/64, segmentos, dinámico, dependencias, plan de carga y bloqueos. No mapea ni ejecuta |
| `ff-diagnostics` | Implementado | Host Linux vía `/proc`, `/sys`, ICDs Vulkan, GLES, audio, telemetría de frames, perfiles de rendimiento |
| `ff-input` | Parcial | Perfiles TOML, bindings, conflictos, editor (mover/redimensionar/autoguardado), mapeo WASD/ratón→táctil. Sin GUI todavía |
| `ff-runtime-core` | Implementado | Evaluación de compatibilidad con requisitos y bloqueos explícitos |
| `ff-launcher` | Parcial | CLI de inspección/diagnóstico/perfiles/telemetría. Sin `run` |

No se crean crates vacíos para Bionic/JNI/servicios/gráficos/audio hasta que
el análisis del APK demuestre su superficie exacta.

## Dependencias

- `flate2` (backend Rust puro `miniz_oxide`) para DEFLATE de entradas APK.
- `serde` + `toml` para perfiles de controles importables/exportables.
- Todo lo demás es `std`. `winit`/`egui`/`ash` se evaluarán cuando exista la
  GUI/backend gráfico; añadirlos hoy sería peso muerto.

## Decisiones

- `unsafe` prohibido en el workspace por ahora (`unsafe_code = "forbid"`).
  El traductor/cargador necesitará `unsafe` acotado y auditado; se habilitará
  por crate, con justificación, cuando llegue ese hito.
- Sin procesos innecesarios: un solo proceso para launcher+runtime en el
  diseño final, salvo aislamiento que la seguridad exija.
- El APK nunca se modifica; los datos del juego viven en un directorio de
  datos propio del runtime.
