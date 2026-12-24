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
| Traducción AArch64→x86_64 | Bloqueado | Imprescindible; es el proyecto dentro del proyecto |
| Cargador ELF + relocalizaciones | Pendiente | Viable en Rust con `unsafe` acotado |
| Bionic + libs del sistema | Pendiente | Superficie exacta según `DT_NEEDED`/símbolos del APK real |
| ART/JNI/framework Android | Bloqueado | Sin esto la Activity y el arranque del motor no existen |
| Google Play services/Firebase | Bloqueado | No se pueden reproducir ni falsificar localmente |
| EGL/GLES→Mesa, ventana Wayland/X11 | Pendiente | Ruta realista en R5 |
| OpenSL ES/AAudio→PipeWire | Pendiente | Según dependencias reales |
| Input teclado/ratón→táctil | Parcial | Núcleo listo; falta GUI y entrega al juego |
| Antitrampas/integridad | Bloqueado por diseño | No se evade; si el cliente rechaza el entorno, se respeta |

## Qué desbloquearía cada cosa

1. **APK legítimo completo** (base + split `arm64-v8a` + asset packs) del
   usuario: permite cerrar el Hito 1 con datos reales (motor, bibliotecas,
   símbolos, servicios, permisos, componentes).
2. **Decisión sobre traducción de CPU**: sin traductor no hay ejecución en
   x86_64, punto. Alternativa honesta: host ARM64 Linux, donde la capa
   Bionic/JNI seguiría haciendo falta pero no el traductor.
3. **Autorización/tolerancia de Garena**: ver SECURITY.md. Sin ella, usar una
   cuenta real en un entorno no autorizado arriesga baneo permanente.

## Lo que no se hará

- Descargar APK de sitios de terceros o versiones modificadas.
- Modificar el APK, falsificar dispositivo/servicios o evadir integridad.
- Declarar FPS o compatibilidad sin medición en el hardware de referencia.
