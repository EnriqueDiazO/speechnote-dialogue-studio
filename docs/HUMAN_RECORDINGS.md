# Grabaciones humanas importadas

## Alcance

Una intervención puede usar un archivo grabado fuera de SpeechNote Dialogue Studio. El texto
escrito se conserva como guion o transcripción de referencia, pero la aplicación no lo envía a
Speech Note ni a Qwen cuando el origen es **Grabación humana**.

Esta fase no graba desde el micrófono ni solicita permiso para usarlo. El usuario debe crear la
grabación en otra aplicación o sesión y subir después el archivo existente.

> La aplicación no verifica automáticamente que el contenido hablado coincida con el texto
> escrito.

## Formatos y límites locales

Se aceptan estos contenedores cuando la instalación local de FFmpeg puede decodificarlos:

- WAV (`.wav`)
- MP3 (`.mp3`)
- MPEG-4 Audio (`.m4a`)
- AAC (`.aac`)
- FLAC (`.flac`)
- Ogg Vorbis (`.ogg`)
- Opus (`.opus`)

Los valores iniciales de la política local son 200 MiB y 30 minutos por intervención. Son límites
prudentes para esta aplicación, no límites universales del audio ni de los formatos. Están
centralizados en `HumanRecordingLimits`.

La extensión sólo selecciona los formatos permitidos; no se usa como prueba de contenido. Antes
de asociar el archivo, FFprobe comprueba que exista un stream de audio con duración, sample rate y
canales válidos. FFmpeg decodifica las muestras como float PCM y la operación rechaza NaN,
infinitos, errores de decodificación, archivos vacíos y duraciones o tamaños fuera de límite. Los
errores se muestran como mensajes de dominio y no cambian la intervención.

## Original y WAV normalizado

Cada importación válida produce dos archivos administrados con nombres internos UUID:

```text
audio/human/original/<uuid>.<extensión>
audio/human/normalized/<uuid>.wav
```

El primero es una copia byte por byte. El nombre que eligió el usuario se conserva únicamente en
los metadatos visibles. El segundo es un derivado WAV PCM signed 16-bit little endian, 48 kHz y
mono, que coincide con el formato común del ensamblador.

La aplicación calcula SHA-256 del original y del normalizado. No persiste rutas absolutas, rutas
temporales, nombres personales como ruta interna ni componentes `..`.

Ambos destinos se preparan con sufijo `.partial`, se validan y se publican con `os.replace`. Un
fallo elimina sólo los temporales de esa operación y deja intacta cualquier grabación activa
anterior. Los `.partial` encontrados después de una interrupción nunca se reproducen; la interfaz
ofrece limpiarlos de forma segura.

## Importar, reemplazar y eliminar

En la tarjeta de la intervención:

1. Selecciona **Origen del audio → Grabación humana**.
2. Usa **Subir grabación** para elegir un archivo existente.
3. Confirma la importación.
4. Reproduce el WAV normalizado o descarga el original y el derivado.

Para reemplazar una toma hay que confirmar la acción. La nueva toma se valida y normaliza antes de
cambiar la referencia; si falla, la anterior sigue activa. Después de un reemplazo válido se
eliminan sólo los archivos administrados anteriores que ya no estén referenciados.

Eliminar una grabación también exige confirmación. Se borran únicamente su original administrado
y su WAV normalizado; el texto, hablante y reglas de pronunciación permanecen. La intervención
vuelve al proveedor TTS del hablante como borrador.

## Cambiar el origen y proteger la toma

La generación TTS está desactivada mientras la grabación humana es el origen activo. Speech Note,
Qwen CPU y Qwen GPU no pueden sobrescribirla, ni siquiera mediante **Generar todas**.

Al cambiar a Speech Note o Qwen se ofrecen tres acciones:

- cambiar y conservar la grabación, que es la opción predeterminada y más segura;
- cambiar y eliminar la grabación administrada;
- cancelar.

Cambios de voz, proveedor TTS, temperatura, seed o reglas de pronunciación no invalidan una toma
humana activa. Si cambia el texto escrito, el audio sigue listo y aparece esta advertencia:

> El texto cambió después de asociar la grabación. Revisa que el audio todavía corresponda al
> guion.

## Diálogos mixtos

Un proyecto puede mezclar libremente Speech Note, Qwen CPU, Qwen GPU y grabaciones humanas. Cada
fuente entrega al ensamblador el mismo formato WAV PCM mono a 48 kHz. Se conservan el orden, las
pausas y las exportaciones WAV/MP3 existentes.

**Generar pendientes** y **Generar todas** reutilizan un segmento humano ya normalizado y no
invocan TTS. Si falta el archivo administrado, la intervención queda en error con su número exacto
y las demás intervenciones no pierden sus audios.

## Persistencia y ZIP portable

El esquema de proyecto 2 persiste el origen de audio, los metadatos, rutas relativas y hashes. Los
proyectos de esquema 1 se migran en memoria y no se reescriben hasta que el usuario los guarda.

El ZIP incluye sólo archivos referenciados:

```text
speech-dialogue-project/
├── project.json
├── manifest.json
├── audio/
│   ├── generated/
│   └── human/
│       ├── original/
│       └── normalized/
└── exports/
```

El manifiesto contiene una lista `human_recordings` con intervención, nombre original, hashes y
duración. No incluye modelos, entornos virtuales, cachés globales, diagnósticos GPU, `.partial`,
archivos sin referencia ni rutas personales. Al extraerlo en otra ubicación, `project.json` sigue
apuntando a los archivos humanos mediante rutas relativas.

## Descargas y privacidad

Cada intervención humana distingue:

- **Original humano**: copia preservada en el formato importado;
- **WAV normalizado**: derivado PCM usado por la mezcla;
- **MP3 derivado**: conversión opcional bajo demanda con libmp3lame a 192 kbps.

El MP3 no se crea al importar. Su caché usa el SHA-256 del WAV normalizado, por lo que dos
solicitudes del mismo contenido reutilizan una sola conversión.

Todo el procesamiento ocurre localmente. La aplicación no sube el guion ni el audio y no incluye
grabaciones humanas en diagnósticos GPU.
