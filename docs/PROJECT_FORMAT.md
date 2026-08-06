# Formato de proyecto

SpeechNote Dialogue Studio usa `schema_version: 3`. El archivo `project.json` está serializado en
UTF-8, con claves ordenadas e indentación de dos espacios. Un lector debe rechazar versiones
futuras que no entienda y puede ignorar campos opcionales conocidos ausentes.

## Modelo

El objeto raíz contiene:

- `project_id`: UUID estable; el slug de carpeta es sólo descriptivo.
- `title`, `description`, `language` (`es-MX` por defecto).
- `pause_ms`: entero de 0 a 5000; por defecto 650.
- `speakers`: uno o más perfiles.
- `utterances`: intervenciones en orden consecutivo desde 1.
- `pronunciation_profile`: idioma y políticas de matemáticas, siglas, números, unidades y
  puntuación.
- `pronunciation_rules`: sólo reglas creadas o modificadas por el usuario en este proyecto.
- `ambient_track`: pista ambiental opcional, única y de alcance de proyecto.
- `created_at`, `updated_at`: marcas ISO 8601.

Cada perfil de hablante contiene `speaker_id`, `name`, `model_id`, `model_label`, `color_key` y
`enabled`. `model_id` y `model_label` se conservan para lectores antiguos. El campo opcional `tts`
es la configuración vigente:

- `provider`: `speechnote` o `qwen`;
- `voice_id`, `voice_label`;
- `language`;
- `generation_options`: sólo sampling numérico soportado;
- `instruction_text`: reservado para un modelo futuro que anuncie `supports_instruct`; se omite
  en la configuración actual 0.6B.

Un proyecto antiguo sin `tts` se interpreta en memoria como `provider: speechnote`, usando
`model_id` como voz. Abrirlo no reescribe el archivo; los campos nuevos aparecen sólo cuando el
usuario guarda explícitamente.

Los proyectos con `schema_version: 1` o `2` se migran en memoria al abrirlos. El origen de audio de cada
intervención se deriva de su proveedor TTS efectivo y el archivo original no se reescribe hasta
que el usuario guarda explícitamente.

Cada intervención contiene `utterance_id`, `order`, `speaker_id`, `text` y su alias portable
`written_text`,
`audio_relative_path`, `duration_seconds`, `sha256`, `status`, `error_message`, `created_at` y
`updated_at`. Puede contener `tts_override` y `audio_fingerprint`. El override admite proveedor,
voz, idioma, opciones de sampling e instrucción futura; sólo se guardan sus diferencias duraderas.
También puede contener `use_pronunciation_engine`, `manual_spoken_text_override`,
`utterance_rules`, `spoken_text`, hashes escrito/hablado/de reglas, versión del motor, reglas
aplicadas y warnings. La huella SHA-256 identifica texto escrito, texto hablado, perfil, reglas,
override, personaje, proveedor, modelo, voz, idioma, instrucción y opciones efectivas. Los estados
válidos son `draft`, `generating`, `ready`, `error` y `stale`.

Desde la versión 2, `audio_source_kind` distingue `speechnote`, `qwen` y `human_recording`. Una
intervención puede conservar `human_recording` con nombre visible, rutas relativas del original y
del WAV normalizado, tipos y parámetros de audio, tamaños, hashes, duración y fecha de importación.
Las rutas humanas se limitan a `audio/human/original/` y `audio/human/normalized/`; nunca pueden
ser absolutas, atravesar directorios ni terminar en `.partial`.

Desde la versión 3, `ambient_track` contiene `enabled`, nombre original, rutas relativas del
original y el WAV normalizado, hashes, duración y metadatos del formato importado. También
persiste la política de mezcla: `loop_mode` (`once`, `loop` o `trim`), offset, ganancia, ducking,
reducción, attack, release, fades, limitador y crossfade. Las rutas se limitan a
`audio/ambient/original/` y `audio/ambient/normalized/`. Los estados transitorios de mezcla y
vista previa no se serializan.

`generating` se admite al leer proyectos antiguos, pero representa exclusivamente un instante de
ejecución. Al guardar, se serializa como `stale` recuperable; identificadores como `busy`,
`active_synthesis_id`, `generation_in_progress`, tokens de sesión y locks nunca forman parte de
`project.json`.

Cambiar cualquier entrada de la huella marca el audio `stale` sin borrar su toma anterior.
`audio_relative_path` siempre usa una ruta POSIX relativa al directorio del proyecto, por ejemplo:

```text
audio/normalized/001-550e8400-e29b-41d4-a716-446655440000-a1b2c3d4e5.wav
```

No se admiten rutas absolutas, componentes `..`, symlinks ni bytes de audio dentro del JSON.

## Audio

Los archivos de `audio/raw/` son las salidas inalteradas del proveedor: Speech Note o Qwen a
24000 Hz. Los segmentos de `audio/normalized/` usan WAV PCM signed 16-bit little endian, 48000 Hz
y un canal. El master se construye con `wave` sobre esos segmentos e inserta silencio sólo entre
intervenciones.

El master de voz es una entrada inmutable para la mezcla ambiental. FFmpeg produce otro WAV PCM
mono a 48000 Hz con duración exacta, sidechain compression para el ducking y limitador opcional.
El MP3 mezclado usa caché dirigida por el SHA-256 del WAV derivado. Ninguna operación ambiental
usa GPU ni modifica el original, el normalizado o el master de voz.

La aplicación conserva tomas anteriores al regenerar y calcula SHA-256 de cada segmento y de los
exports. El MP3 opcional usa `libmp3lame`, 192 kbps, 48000 Hz y mono.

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
│   ├── human/
│       ├── original/
│       └── normalized/
│   └── ambient/
│       ├── original/
│       └── normalized/
├── exports/
│   ├── master-voice.wav       # sólo si se construyó
│   ├── master-voice.mp3       # opcional
│   ├── master-mixed.wav       # sólo si se mezcló
│   └── master-mixed.mp3       # opcional y derivado por hash
└── script/
    ├── dialogue.txt
    └── dialogue.md
```

El `project.json` interno remapea los segmentos TTS a `audio/generated/` y conserva las rutas
humanas y ambientales administradas. `manifest.json` registra el
formato, versión, proyecto, perfil y reglas de pronunciación, voces, intervenciones, pausa y la
lista de archivos. Los guiones conservan el texto escrito; la metadata conserva también el texto
hablado derivado. Cada entrada de
archivo incluye `path`, `role`, `size`, `sha256`, `media_type` y `duration_seconds` cuando aplica.
También incluye `human_recordings` con la intervención, nombre original, hashes y duración, y un
resumen `ambient_track` cuando corresponde. Los roles `master-voice`, `master-mixed`,
`ambient-original` y `ambient-normalized` evitan confundir originales con derivados.
El orden y las marcas internas del ZIP son deterministas; no se incluyen modelos de voz ni
archivos externos, no referenciados o `.partial` del proyecto.
