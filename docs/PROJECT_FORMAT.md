# Formato de proyecto

SpeechNote Dialogue Studio usa `schema_version: 4`. El archivo `project.json` está serializado en
UTF-8, con claves ordenadas e indentación de dos espacios. Un lector debe rechazar versiones
futuras que no entienda y puede ignorar campos opcionales conocidos ausentes.

## Modelo

El objeto raíz contiene:

- `project_id`: UUID estable; el slug de carpeta es sólo descriptivo. Al guardar explícitamente,
  la carpeta se sincroniza como `<slug-del-título>-<id-corto>` sin cambiar el UUID.
- `title`, `description`, `language` (`es-MX` por defecto).
- `pause_ms`: entero de 0 a 5000; por defecto 650.
- `speakers`: uno o más perfiles.
- `utterances`: intervenciones en orden consecutivo desde 1.
- `pronunciation_profile`: idioma y políticas de matemáticas, siglas, números, unidades y
  puntuación.
- `pronunciation_rules`: sólo reglas creadas o modificadas por el usuario en este proyecto.
- `voice_profiles`: biblioteca portable de perfiles de voz del proyecto.
- `video_settings`: resolución, FPS, fondo, onda, nombres, subtítulos y políticas de video.
- `created_at`, `updated_at`: marcas ISO 8601.

Cada hablante contiene `speaker_id`, `name`, `model_id`, `model_label`, `color_key`, `enabled` y el
`voice_profile_id` opcional. `model_id` y `model_label` se conservan para lectores antiguos. El
campo `visual_color` guarda el color de identificación y de onda (`#RRGGBB`); el opcional
`default_video_relative_path` apunta a `video/assets/`. `wave_override` conserva sólo los
parámetros visuales personalizados del hablante. Su ausencia hereda el proyecto. El
campo opcional `video_background_color` cambia el fondo sólido de ese hablante. `tts` guarda
la configuración de voz vigente:

- `provider`: ID estable del proveedor; los integrados son `speechnote`, `qwen` y `kitten`;
- `model_id`: modelo explícito cuando el proveedor lo necesita; se omite si está vacío;
- `voice_id`, `voice_label`;
- `language`;
- `speed`: velocidad numérica si el backend la ofrece; se omite en proyectos antiguos;
- `generation_options`: sólo sampling numérico soportado;
- `instruction_text`: reservado para un modelo futuro que anuncie `supports_instruct`; se omite
  en la configuración actual 0.6B.

Cuando `voice_profile_id` está ausente o es `null`, se usa esta configuración directa. Un proyecto
antiguo sin `tts` se interpreta en memoria como `provider: speechnote`, usando
`model_id` como voz. Abrirlo no reescribe el archivo; los campos nuevos aparecen sólo cuando el
usuario guarda explícitamente.

Desde la versión 4, cada elemento de `voice_profiles` contiene un `profile_id` UUID estable, nombre,
descripción, locale opcional, siete traits abstractos opcionales en escala `[0.0, 1.0]`, tags,
proveedores preferidos y un `binding` concreto opcional. El binding admite `provider_id`,
`model_id`, `voice_id`, idioma, velocidad, tono, emoción, instrucción y sampling. No contiene texto,
rutas ni IDs de intervención. Los profile IDs son únicos y no se puede guardar una referencia rota.

Los proyectos con `schema_version: 1`, `2` o `3` se migran en memoria al abrirlos. La migración
v3→v4 produce `voice_profiles: []` y deja `voice_profile_id` sin asignar: no crea perfiles
artificiales ni cambia el request efectivo de ningún hablante legacy. El origen de audio de cada
intervención se deriva de su proveedor TTS efectivo y el archivo original no se reescribe hasta que
el usuario guarda explícitamente.

Cada intervención contiene `utterance_id`, `order`, `speaker_id`, `text` y su alias portable
`written_text`,
`video_mode` (`speaker`, `custom` o `none`), `video_relative_path` opcional y `wave_override`
opcional. El estilo efectivo aplica primero los ajustes generales, luego los del hablante y por
último los de la intervención. Los campos ausentes heredan el nivel anterior. Los proyectos
anteriores sin esos campos se abren con visualización predeterminada y sin videos externos.

La intervención puede guardar `video_background_color`, `video_show_name`, `video_show_subtitle`
y `approved_audio_sha256` para la toma que se revisó. `video` es un registro independiente del
WAV con `relative_path` en `exports/`, `source_audio_version` (SHA-256 del WAV), `visual_version`
(SHA-256 de los ajustes efectivos), `style` y `color`. `video_webm` usa los mismos campos y
conserva el vínculo con la exportación transparente de forma independiente. Una discrepancia
identifica una versión anterior que permanece disponible. Las exportaciones individuales se
descargan por separado del ZIP.

`video_settings.background_type` admite `solid`, `custom` y `transparent`. Si el campo está
ausente, se interpreta el valor guardado de `show_background_video`. `name_layout` y
`subtitle_layout` guardan posición, escala de tamaño y opacidad. `include_webm_audio` es verdadero
por defecto y `transparent_text_boxes` es falso por defecto.

El resto de la intervención contiene
`audio_relative_path`, `duration_seconds`, `sha256`, `status`, `error_message`, `created_at` y
`updated_at`. Puede contener `tts_override` y el alias legacy `audio_fingerprint`. El override admite proveedor,
modelo, voz, idioma, velocidad, opciones de sampling e instrucción futura; sólo se guardan sus
diferencias duraderas.
También puede contener `use_pronunciation_engine`, `manual_spoken_text_override`,
`utterance_rules`, `spoken_text`, hashes escrito/hablado/de reglas, versión del motor, reglas
aplicadas y warnings. Los estados persistidos compatibles son `draft`, `generating`, `ready`,
`error` y `stale`, pero el lifecycle público se deriva de artefacto, provenance, identidad actual y
último intento.

Desde la versión 3, `synthesis_provenance` describe una toma TTS normalizada: fuente synthesized,
proveedor/modelo/voz/idioma, parámetros enviados, opciones estables del adapter, hash del texto TTS
efectivo, synthesis key, timestamp, hash y formato del audio. `last_synthesis_attempt` guarda por
separado éxito/error, timestamp, key, resultado de caché y error sin stack trace ni texto completo.
Un WAV TTS v1/v2 sin provenance se conserva, pero migra como `stale`/`DIRTY`; nunca se sintetiza al
abrir. Las reglas completas están en [SYNTHESIS_LIFECYCLE.md](SYNTHESIS_LIFECYCLE.md).

Desde la versión 2, `audio_source_kind` distingue el ID estable del proveedor TTS efectivo y
`human_recording`. Los valores integrados son `speechnote`, `qwen` y `kitten`. Una
intervención puede conservar `human_recording` con nombre visible, rutas relativas del original y
del WAV normalizado, tipos y parámetros de audio, tamaños, hashes, duración y fecha de importación.
Las rutas humanas se limitan a `audio/human/original/` y `audio/human/normalized/`; nunca pueden
ser absolutas, atravesar directorios ni terminar en `.partial`.

`generating` se admite al leer proyectos antiguos, pero representa exclusivamente un instante de
ejecución. Al guardar, se serializa como `stale` recuperable; identificadores como `busy`,
`active_synthesis_id`, `generation_in_progress`, tokens de sesión y locks nunca forman parte de
`project.json`.

Cambiar cualquier entrada de la synthesis identity marca el audio `stale` sin borrar su toma anterior.
`audio_relative_path` siempre usa una ruta POSIX relativa al directorio del proyecto, por ejemplo:

```text
audio/normalized/001-550e8400-e29b-41d4-a716-446655440000-a1b2c3d4e5.wav
```

No se admiten rutas absolutas, componentes `..`, symlinks ni bytes de audio dentro del JSON.

## Audio

Los archivos de `audio/raw/` son las salidas inalteradas del proveedor; KittenTTS nano y Qwen
generan 24000 Hz. Los segmentos de `audio/normalized/` usan WAV PCM signed 16-bit little endian, 48000 Hz
y un canal. El master se construye con `wave` sobre esos segmentos e inserta silencio sólo entre
intervenciones.

La aplicación conserva tomas anteriores al regenerar y calcula SHA-256 de cada segmento y de los
exports. El MP3 opcional usa `libmp3lame`, 192 kbps, 48000 Hz y mono.

## Variantes de Voice Lab

El esquema 4 admite tres extensiones opcionales. El perfil de voz puede tener
[`lab`](VOICE_LAB.md). Cada intervención puede fijar `pause_after_ms` de 0 a
5000 ms y seleccionar una toma `lab_take`. Ésta registra `source_sha256`,
`sha256`, `frames` y `recipe`. El archivo activo se resuelve desde la huella
en `audio/voice-lab/`. La ruta original, estado y procedencia de síntesis
siguen refiriéndose a la fuente seca. Los lectores antiguos pueden reproducir
esa fuente con las pausas globales. Para editar y conservar las extensiones usa
una versión de Studio con Voice Lab.

## Subtítulos SRT

La exportación SRT produce un cue por intervención, en el orden del proyecto. Cada cue incluye el
índice SubRip, `[Intervención N]`, el nombre del hablante y el texto escrito. Los timestamps se
calculan con los frames del WAV final seleccionado para cada intervención y con `pause_after_ms`
o, si falta, `pause_ms`, igual que el diálogo maestro. Por ello una grabación humana activa gobierna la duración en lugar de una
toma TTS conservada.

Si falta cualquier WAV activo, está desactualizado o no tiene el formato maestro, la aplicación
enumera las intervenciones afectadas y deshabilita la descarga. Nunca estima tiempos a partir del
texto. El esquema actual no contiene un nombre o título específico por intervención, por lo que no
se inventa ninguno en el cue.

Un proyecto antiguo que contenga `generating`, o el mensaje histórico de concurrencia, puede
recuperarse sin cambiar el esquema. Los WAV válidos se verifican por identificador de intervención,
cabecera RIFF/WAVE, ffprobe, duración positiva y SHA-256. Los archivos inválidos se preservan con
sufijo `.partial`; no se reproducen ni se eliminan.

## ZIP portable

```text
speech-dialogue-project/
├── project.json
├── manifest.json
├── README.md
├── audio/
│   ├── generated/
│   └── human/
│       ├── original/
│       └── normalized/
├── exports/
│   ├── dialogue.wav       # sólo si se construyó
│   └── dialogue.mp3       # sólo si se generó
└── script/
    ├── dialogue.txt
    └── dialogue.md
```

El `project.json` interno remapea los segmentos TTS a `audio/generated/` y conserva las rutas
humanas administradas. `manifest.json` registra el
formato, versión, proyecto, perfil y reglas de pronunciación, voces, intervenciones, pausa y la
lista de archivos. Los guiones conservan el texto escrito; la metadata conserva también el texto
hablado derivado. Cada entrada de
archivo incluye `path`, `role`, `size`, `sha256`, `media_type` y `duration_seconds` cuando aplica.
También incluye `human_recordings` con la intervención, nombre original, hashes y duración.
Los videos de `video/assets/` se incluyen sólo si el usuario marca la casilla explícita antes de
crear el ZIP. Por defecto se conservan las referencias y el manifiesto indica que falta incorporar
esos recursos antes de renderizar una copia extraída. `video_assets_included` y
`video_asset_references` describen esa decisión. El orden y las marcas internas del ZIP son
deterministas; no se incluyen modelos de voz ni
archivos externos, no referenciados o `.partial` del proyecto.
