# Pista ambiental y ducking de voz

Dialogue Studio puede asociar una pista ambiental a todo el proyecto y crear una versión mezclada
sin depender del mezclador de Speech Note. El proceso usa FFmpeg exclusivamente en CPU y ocurre
después de ensamblar las intervenciones:

```text
segmentos normalizados
        ↓
master de voz sin fondo
        ↓
pista ambiental normalizada
        ↓
ducking + mezcla + limitador
        ↓
master mezclado derivado
```

El master de voz y los dos archivos de la pista ambiental son entradas de sólo lectura. La mezcla
se publica en otro archivo y se verifica antes de reemplazar un derivado anterior.

## Importación

Se admiten WAV, MP3, M4A, AAC, FLAC, OGG y Opus cuando FFmpeg puede decodificar realmente su
contenido. El límite local predeterminado es 200 MiB, dos horas y 180 segundos de validación; se
puede cambiar en `AmbientTrackLimits`.

La validación comprueba tamaño no nulo, tipo reconocido por contenido, duración positiva, sample
rate, canales y muestras finitas. Una importación válida crea:

```text
audio/ambient/original/<uuid>.<extensión>
audio/ambient/normalized/<uuid>.wav
```

El segundo archivo es PCM signed 16-bit little endian, mono y 48000 Hz. Ambos se escriben primero
como `.partial`, se validan y se publican con `os.replace`. Si una sustitución falla, la pista
anterior continúa activa. El JSON guarda rutas POSIX relativas y SHA-256, nunca rutas personales.

## Políticas de duración

- **Una vez**: empieza en el offset indicado, se reproduce una vez y deja silencio ambiental si
  termina antes que la voz. Si sobra fondo, se corta con la voz.
- **Repetir hasta terminar la voz**: repite una secuencia finita, cruza cada unión y recorta el
  resultado en la misma muestra donde termina la voz. Es el valor predeterminado.
- **Recortar**: usa sólo la parte disponible, sin repetir ni cambiar la velocidad.

No se aplica time-stretch. El crossfade predeterminado es 100 ms y se limita internamente a una
cuarta parte de una pista extremadamente corta. Un valor cero produce concatenación directa. Para
escritura, lluvia u oficina convienen grabaciones continuas de 20–60 segundos con variación
natural; así se evitan patrones mecánicos y grafos de repetición innecesariamente grandes.

## Prioridad de la voz

Los valores iniciales están centralizados en `dialogue_studio.models`:

- ganancia ambiental: -24 dB, editable entre -36 y -12 dB;
- ducking: activado, con reducción de 12 dB;
- attack: 20 ms;
- release: 400 ms;
- fade in y fade out: 500 ms;
- limitador final: activado a 0.95;
- crossfade de loop: 100 ms.

FFmpeg usa `sidechaincompress`: el master de voz alimenta el sidechain y reduce únicamente el
fondo. La reducción editable se traduce a la relación del compresor, con relación 8 para el valor
predeterminado. Después, `amix` suma voz y fondo sin normalización automática y `alimiter` evita
clipping. Desactivar ducking conserva ganancia fija; no elimina el control de ganancia ni el
limitador elegido por el usuario.

El offset y los límites se convierten a muestras a 48000 Hz. El WAV final debe tener exactamente
el mismo número de muestras que el master de voz, o que los primeros 20 segundos en una vista
previa. También se vuelve a comprobar el SHA-256 del master de voz después de procesar.

## Interfaz y exports

La sección **Pista ambiental y efectos** permite escuchar y descargar el original y el WAV
normalizado, editar la política, generar una vista previa de hasta 20 segundos, eliminar la pista
o construir el master completo. Si todavía no existe un master de voz, la vista previa y la mezcla
permanecen desactivadas.

Las salidas se presentan por separado:

- **Voz sin fondo** → `master-voice.wav` y MP3 opcional;
- **Versión mezclada** → `master-mixed.wav` y `master-mixed.mp3` opcional;
- **Pista ambiental original**;
- **Pista ambiental normalizada**.

El MP3 mezclado se crea sólo al solicitarlo. Su caché usa el SHA-256 del WAV mezclado: una mezcla
idéntica reutiliza el mismo MP3 y cualquier cambio real produce otra clave. El ZIP incluye sólo
los archivos referenciados y asigna roles distintos a voz, mezcla, original ambiental y
normalizado ambiental.

## Recuperación y solución de problemas

Una vista previa, una mezcla en curso y los indicadores de actividad viven sólo en la sesión de
Streamlit. No forman parte de `project.json`. Al reabrir, un proyecto de esquema 1 o 2 simplemente
no tiene pista ambiental; un proyecto de esquema 3 recupera configuración, rutas y hashes.

Si la aplicación se interrumpe durante una importación, la recuperación ofrece eliminar sólo los
`.partial` de `audio/ambient/`. Esos archivos nunca se reproducen ni entran al ZIP. Si FFmpeg
rechaza la pista, comprueba que la extensión corresponda al contenido y que el archivo tenga un
stream de audio decodificable. Si un loop muy corto tendría más de 512 segmentos, usa una pista
continua más larga.

Los efectos puntuales con tiempos independientes no forman parte de esta primera versión. No se
simula aleatoriedad y nunca se modifica destructivamente el audio importado.
