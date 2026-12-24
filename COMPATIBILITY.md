# Compatibilidad y viabilidad

Fecha de investigación: 2026-12-24. Sin APK legítimo proporcionado todavía:
todo lo específico de Free Fire debe confirmarse inspeccionando la copia del
usuario (base + splits). Nada de esta página afirma haber ejecutado el juego.

## Hechos verificados en fuentes públicas

- Garena publica requisitos Android mínimos muy bajos (Android 4.4, 1 GB RAM)
  en su centro de ayuda, pero las builds actuales entregadas por Google Play
  declaran `minSdk 21` y se distribuyen como splits por ABI:
  `arm64-v8a` y `armeabi-v7a`, con paquete `com.dts.freefireth`
  (Free Fire MAX: `com.dts.freefiremax`). No consta split x86_64.
- Un APK es un ZIP con manifiesto binario, DEX, recursos y bibliotecas ELF
  en `lib/<abi>/`. Los splits separan código nativo por arquitectura; sin el
  split nativo correcto no hay nada que ejecutar.
- Android documenta que en hardware x86 el código ARM requiere traducción y
  que eso cuesta rendimiento; la recomendación oficial es publicar binarios
  x86. Garena no lo hace para este cliente.
- Bionic es la libc de Android y su ABI no es intercambiable con glibc/musl:
  TLS, pthread, DNS, propiedades, logging y namespaces del linker son
  propios. Las bibliotecas del juego esperan Bionic y bibliotecas del
  sistema Android (`liblog`, `libandroid`, EGL/GLES, etc.).
- Los juegos Unity en Android arrancan desde una Activity Java/Kotlin y
  cargan `libmain`/`libunity` (y `libil2cpp` en builds IL2CPP) vía JNI.
  Confirmar motor y backend exige el APK real; no se presupone.

## Consecuencia para x86_64 (AMD A9-9425 / Radeon R5)

| Requisito | Estado | Nota |
|---|---|---|
| Parser APK/ELF | Implementado | Este repo |
| Traducción AArch64→x86_64 | Experimental | Intérprete implementado y JIT por bloques integrado (`run-apk --jit`); los inicializadores corren en el intérprete y el JIT aún no es un camino de arranque completo |
| Cargador ELF + relocalizaciones | Parcial | Cargador guest ET_DYN AArch64 con relocalizaciones y ejecución en el intérprete; falta carga multi-biblioteca `DT_NEEDED` completa y TLS/IRELATIVE |
| Bridge Bionic llamable desde guest | Parcial | Heap, archivos con sandbox, log, reloj, errno, stdio, sockets, mmap, subconjunto libm/libz; superficie exacta validada solo contra el APK real (pendiente) |
| Bionic + libs del sistema | Parcial | Subconjunto puro + puente guest implementados; la superficie exacta debe confirmarse con `DT_NEEDED`/símbolos del APK real |
| ART/JNI/framework Android | Bloqueado | Sin esto la Activity y el arranque del motor no existen |
| Google Play services/Firebase | Bloqueado | No se pueden reproducir ni falsificar localmente |
| EGL/GLES→Mesa, ventana Wayland/X11 | Parcial | Superficie gráfica grabadora (buffers/shaders/texturas/draw calls); sin ventana real ni renderizado Mesa todavía |
| OpenSL ES/AAudio→PipeWire | Pendiente | Según dependencias reales |
| Input teclado/ratón→táctil | Parcial | Núcleo y modelo de editor listos; falta GUI y entrega de eventos al runtime |
| Antitrampas/integridad | Bloqueado por diseño | No se evade; si el cliente rechaza el entorno, se respeta |

## Qué desbloquearía cada cosa

1. **APK legítimo completo** (base + split `arm64-v8a` + asset packs) del
   usuario: permite cerrar el Hito 1 con datos reales (motor, bibliotecas,
   símbolos, servicios, permisos, componentes).
2. **Decisión sobre traducción de CPU**: ya tomada e implementada en su
   primera forma (intérprete + JIT experimental). Lo que falta para un
   arranque real es cerrar el camino completo (multi-biblioteca, TLS,
   capa Java, gráficos y audio reales) validado contra el APK legítimo.
   Alternativa honesta: host ARM64 Linux, donde la capa Bionic/JNI
   seguiría haciendo falta pero no el traductor.
3. **Autorización/tolerancia de Garena**: ver SECURITY.md. Sin ella, usar una
   cuenta real en un entorno no autorizado arriesga baneo permanente.

## Lo que no se hará

- Descargar APK de sitios de terceros o versiones modificadas.
- Modificar el APK, falsificar dispositivo/servicios o evadir integridad.
- Declarar FPS o compatibilidad sin medición en el hardware de referencia.
