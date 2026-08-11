# Lifecycle, provenance y caché de síntesis

Dialogue Studio decide si una intervención está vigente a partir del artefacto seleccionado, su
provenance y la identidad de la petición TTS efectiva. El string histórico `status` sigue en el
schema para compatibilidad y recuperación transitoria, pero no basta para afirmar `READY`.

## Estados derivados

| Estado | Significado |
|---|---|
| `DRAFT` | Nunca hubo audio utilizable ni un intento fallido estructurado. |
| `DIRTY` | Hay audio previo válido, pero falta provenance o su key no coincide con la petición actual. |
| `READY` | El WAV maestro existe, su metadata de integridad coincide y la synthesis key actual coincide con provenance. |
| `ERROR` | No hay artefacto utilizable y el último intento falló. |
| `HUMAN` | La fuente activa es una grabación humana normalizada válida. |
| `MISSING` | Había una referencia/provenance de audio, pero el archivo ya no es utilizable. |

El último intento se persiste por separado con timestamp, key, resultado, estado de caché y error
estructurado. Por ello un audio viejo puede seguir `DIRTY` después de un fallo de regeneración; no
se convierte falsamente en `ERROR` ni se pierde. Si falla una regeneración forzada y la toma
anterior todavía corresponde exactamente a la petición actual, el estado derivado continúa
siendo `READY` y el error permanece visible como resultado del último intento.

Las grabaciones humanas no construyen `SynthesisRequest`, no pasan por `TTSProvider` y nunca se
leen o escriben en el caché TTS.

## SynthesisIdentity

La versión 1 serializa JSON UTF-8 con claves ordenadas, separadores estables y sólo primitivas
controladas; la key es SHA-256. El texto incluido es `PronunciationResult.spoken_text`, exactamente
el texto enviado al proveedor después de reglas y override manual. No se eliminan puntuación,
mayúsculas ni saltos para aumentar hits.

Un proveedor puede aportar `provider_options` estables mediante `get_identity_options(request)`.
Esta contribución es opcional: el builder y el caché no conocen tipos concretos de proveedor.
Mappings requieren claves string; se admiten `None`, bool, int, float finito, string, secuencias y
mappings de esos tipos. Cualquier otro tipo falla explícitamente; nunca se usa `repr(object)`.

| Cambio | ¿Invalida audio sintetizado? |
|---|---:|
| Texto TTS efectivo | Sí |
| Regla/override que cambia el texto efectivo | Sí |
| Provider | Sí |
| Modelo o voz enviados | Sí |
| Idioma enviado | Sí |
| Velocidad, pitch o emoción enviados | Sí |
| Seed y sampling enviados | Sí |
| Instrucción enviada | Sí |
| Opciones/fingerprint estable del proveedor | Sí |
| Modo CPU/CUDA efectivo | Sí |
| Nombre de archivo de salida | No |
| Directorio absoluto del proyecto | No |
| ID de intervención | No |
| Nombre visible del hablante | No |
| Etiqueta o layout de UI | No |
| Timestamp o botón pulsado | No |

Esto deja preparado O4: un futuro perfil o binding de voz sólo influirá cuando cambie el
`SynthesisRequest` finalmente resuelto. El nombre o ID del perfil no entra por sí mismo en la key.

## SynthesisProvenance

Cada audio TTS aceptado persiste `source_kind: synthesized`, proveedor, modelo, voz, idioma,
controles aplicables, sampling, opciones estables del proveedor, versión de identidad, key, hash
del texto efectivo, timestamp de generación, hash del audio y formato normalizado (codec, sample
rate, canales y duración). No duplica el texto del guion. El fingerprint de Speech Note describe
el adapter estable; la versión runtime visible en diagnóstico no es obligatoria para construir la
key y una consulta de versión fallida nunca bloquea un hit.

## Caché content-addressable

Producción usa `$XDG_CACHE_HOME/speechnote-dialogue-studio/tts` o
`~/.cache/speechnote-dialogue-studio/tts`. `AppPaths` permite inyectar otra raíz y las pruebas usan
exclusivamente `tmp_path`. Las entradas se distribuyen como:

```text
tts/<dos-primeros-hex>/<synthesis-key>.wav
tts/<dos-primeros-hex>/<synthesis-key>.json
```

El WAV es el artefacto final PCM s16le, 48 kHz, mono que usa el proyecto. El sidecar está
versionado y registra key, SHA-256, timestamp y formato. Un hit vuelve a verificar archivo regular,
tamaño, sidecar, hash, WAV, formato y duración antes de copiar atómicamente una toma independiente
al proyecto. Una entrada vacía, incompleta, corrupta o incongruente se elimina de forma localizada
y se trata como miss.

El orden de generación es:

1. construir petición efectiva e identidad;
2. reutilizar el artefacto actual si es válido y su key coincide;
3. salvo regeneración forzada, buscar y materializar caché;
4. en miss, llamar una vez al proveedor y normalizar a una ruta nueva;
5. validar, intentar guardar caché y sólo entonces actualizar artefacto y provenance.

`Force regenerate` omite la lectura del caché y llama al proveedor, después reemplaza la entrada de
esa key. Esto permite otra realización de proveedores estocásticos sin afirmar que su waveform sea
matemáticamente determinista. “Caché determinista” significa identidad y lookup deterministas.

El caché es sólo una optimización. Cada proyecto conserva su WAV normalizado propio, usa rutas
relativas y sigue abriendo, reproduciendo y exportando si se borra todo el caché. El ZIP no incluye
el caché global. Las APIs `remove(key)` y `clear()` sólo aceptan keys SHA-256 y operan bajo la raíz
configurada.

## Schema 3 y migración

`schema_version: 3` agrega `synthesis_provenance` y `last_synthesis_attempt`. Versiones 1 y 2 se
migran en memoria y sólo se reescriben al guardar. Un audio humano legacy conserva su fuente. Un
audio TTS legacy se conserva físicamente y queda `DIRTY`, porque sin provenance no se puede probar
que corresponda a la configuración actual. Abrir o migrar nunca invoca Speech Note ni Qwen.

