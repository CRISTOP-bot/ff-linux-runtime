# Roadmap por hitos verificables

Regla: un hito no se marca terminado sin pruebas que lo demuestren.

## Hito 1 — Investigación del APK y viabilidad
- [x] Investigación pública: ABI ARM, splits, Bionic, JNI/ART, términos.
- [ ] Inspeccionar APK legítimo del usuario (base + splits) con
      `ff-runtime inspect` y registrar motor, bibliotecas, dependencias,
      permisos, componentes y servicios.
- [x] Decisión: sí al traductor AArch64→x86_64 (orden del usuario
      2026-12-24); primero intérprete semántico, después JIT.

## Hito 2 — Arquitectura y documentación
- [x] README, ARCHITECTURE, COMPATIBILITY, ROADMAP, PERFORMANCE, SECURITY.
- [ ] Actualizar con datos del APK real tras el Hito 1.

## Hito 3 — Parser APK funcional
- [x] ZIP/ZIP64, extracción con CRC, manifiesto binario, DEX, ABI, seguridad
      de rutas. Tests unitarios.
- [x] Soporte de conjunto de splits como unidad lógica (`ApkSet`): base,
      splits, ABIs unidas, duplicados y warnings de versión.
- [ ] Verificación de firma APK (v2/v3) para rechazar copias alteradas.

## Hito 4 — Análisis y carga de ELF
- [x] Parser ELF, dependencias, plan de carga y bloqueos. Tests.
- [x] Símbolos dinámicos y relocalizaciones (análisis): importados,
      exportados, REL/RELA/PLT, nombres `R_AARCH64_*`.
- [x] Mapeo guest real de ELFs AArch64 ET_DYN propios en el cargador guest
      (proceso en memoria del host vía intérprete; no es un proceso hijo
      same-arch nativo y no debe venderse como tal).

## Hito 5 — Interfaces de compatibilidad
- [x] Intérprete AArch64 seguro con tests y encodings verificados contra
      clang (subconjunto entero + FP/NEON básico + atómicas; ver ítems abajo).
- [x] Cargador guest: mapea ELF64 AArch64 ET_DYN, aplica relocalizaciones
      (RELATIVE/GLOB_DAT/JUMP_SLOT/ABS/PREL), pila guest, init_array y
      ejecución con traps SVC. TLS/IRELATIVE aún error explícito.
- [x] FP escalar + NEON básico y atómicas/exclusivas en el intérprete.
- [x] Puente host/Bionic llamable desde guest: heap propio, memoria,
      cadenas, log con printf, reloj, archivos con sandbox de rutas y
      errno real.
- [ ] Carga multi-biblioteca DT_NEEDED + TLS/IRELATIVE.
- [ ] Resto NEON/FP (LD1/ST1, shifts imm, FRINT, half).
- [x] JIT AArch64→x86_64 experimental por bloques, integrado a `run-apk --jit`
      y `bench-cpu --jit` (con fallback honesto al intérprete).
- [ ] Endurecer el JIT para el camino de arranque completo (hoy los
      inicializadores `DT_INIT_ARRAY` corren en el intérprete durante la carga).
- [x] Registro de superficie Bionic/JNI/syscalls con estados honestos y
      subconjunto puro implementado (log, propiedades, strerror...).
- [x] Pipeline `run-apk`: splits → cargador guest → puentes Bionic/JNI/
      gráficos → `JNI_OnLoad`, con reporte honesto (exit 0 ≠ juego corriendo).
- [ ] Bionic completo según superficie real del APK.
- [ ] JNI/framework mínimo según arranque real del motor.

## Hito 6 — Gráficos y audio
- [ ] Ventana Wayland/X11 + EGL/GLES sobre Mesa con un triángulo propio.
      (La superficie gráfica actual es grabadora: no hay ventana real.)
- [ ] Audio PipeWire con tono de prueba propio.

## Hito 7 — Entrada y controles
- [x] Núcleo: perfiles, bindings, conflictos, editor-modelo, TOML, mapeo.
- [ ] Editor visual con arrastre sobre representación del HUD.
- [ ] Entrega de eventos táctiles al runtime.

## Hito 8 — Interfaz gráfica
- [ ] GUI nativa ligera: biblioteca, importación, diagnóstico, perfiles,
      registros. Sin estética cyberpunk/neón; temas claro/oscuro.

## Hito 9 — Compatibilidad con el juego original
- [ ] Solo con APK legítimo, sin modificar, y respetando integridad.
- [ ] Registro honesto de hasta dónde llega el arranque.

## Hito 10 — Optimización en hardware modesto
- [ ] Benchmarks en AMD A9-9425/R5/8 GB: FPS, lows, frame time, CPU/RAM.
- [ ] Meta: 40 FPS estables. Sin medición no se afirma.

## Hito 11 — Empaquetado Linux
- [ ] Paquete reproducible (tarball/AppImage/Flatpak a decidir) y docs de
      instalación sin dependencias innecesarias.
