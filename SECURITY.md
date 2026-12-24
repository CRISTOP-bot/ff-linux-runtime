# Seguridad y límites

## Lo que este proyecto no hace

- No evade antitrampas ni verificaciones de integridad.
- No falsifica identidad del dispositivo, servicios de Google ni resultados
  de atestación.
- No modifica el APK ni el cliente para obtener ventajas.
- No intercepta credenciales ni altera tráfico del juego.
- No descarga APK de procedencia dudosa ni versiones modificadas.
- No descompila ni desensambla el código del juego; la inspección se limita
  a metadatos del paquete (manifiesto, lista de bibliotecas, dependencias
  ELF) necesarios para compatibilidad.

## Términos de Garena (riesgo real)

Garena define como trampa el uso de programas de terceros no autorizados y
prohíbe software que intente descompilar, aplicar ingeniería inversa o
derrotar medidas de seguridad; también indica descargar el cliente solo de
tiendas autorizadas y advierte de baneos permanentes. Un runtime de
compatibilidad no autorizado puede ser tratado como programa de terceros no
autorizado aunque no dé ventaja en partida.

Consecuencias prácticas:

- No usar la cuenta principal en experimentos.
- La vía segura es autorización de Garena o limitarse a investigación de
  compatibilidad sin conectarse a sus servicios.
- Si el cliente detecta un entorno no soportado y se niega a funcionar, esa
  negativa se respeta; no se busca rodearla.

## Seguridad del propio runtime

- Parser APK/ELF defensivo: límites de entradas/tamaños, CRC, rutas
  inseguras detectadas, sin extracción a disco por defecto.
- `unsafe` prohibido en el workspace hasta que un hito lo exija de forma
  acotada y auditada.
- Perfiles de controles en TOML legible; guardado atómico (temporal+rename).
- Sin telemetría externa: los diagnósticos son locales y reproducibles.
