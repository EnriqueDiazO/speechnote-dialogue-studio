# SpeechNote Dialogue Studio

Estudio local en Streamlit para escribir diálogos con varios hablantes, elegir Speech Note o
Qwen3-TTS por personaje o intervención, importar grabaciones humanas hechas fuera de la
aplicación y ensamblar un WAV maestro. El texto y el audio permanecen en el equipo. Speech Note se
controla por la CLI de su Flatpak y Qwen se ejecuta en un servicio local aislado que sólo escucha
en `127.0.0.1`.

## Requisitos

- Python 3.10 o posterior.
- Speech Note instalado como Flatpak y abierto durante la síntesis.
- En Speech Note: **Ajustes → Permitir aplicaciones externas para invocar acciones**.
- Al menos una voz TTS descargada en Speech Note.
- Para Qwen: un entorno externo a este repositorio con `qwen-tts`, CUDA y una GPU compatible con
  BF16. De forma predeterminada se descubre `../qwen/.venv-qwen/bin/python` desde la ubicación de
  este repositorio. La aplicación principal no importa Torch ni `qwen_tts`.
- `ffmpeg` y `ffprobe`; el WAV funciona sin la exportación MP3, pero la normalización necesita
  ambas herramientas si una voz produce un formato distinto del maestro.

Las voces iniciales son:

- Profesor: `es_piper_mx_claude_high`.
- Estudiante: `es_piper_es_sharvard_medium_1`.

La aplicación no descarga voces ni modifica la configuración de Speech Note.

## Instalación y ejecución

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
make run
```

Abre <http://127.0.0.1:8510>. Los atajos disponibles son:

```bash
make install   # crea .venv e instala app + herramientas de desarrollo
make run       # Streamlit en 127.0.0.1:8510
make test      # pruebas sin invocar Speech Note real
make lint      # Ruff
make doctor    # diagnóstico de Flatpak, Speech Note, voces, FFmpeg y Música
make qwen-runtime  # muestra y valida la ruta Qwen efectiva y su origen
make qwen-status
make qwen-start
make qwen-unload  # libera el modelo de VRAM sin detener el servicio
make qwen-stop
```

Para seleccionar otra ubicación, exporta antes de ejecutar la aplicación:

```bash
export QWEN_TTS_PYTHON=/absolute/path/to/qwen/.venv-qwen/bin/python
```

La variable tiene prioridad sobre la configuración explícita y el descubrimiento del proyecto
hermano. `.env.example` documenta el valor, pero el entorno Qwen y sus pesos permanecen fuera de
este repositorio: Dialogue Studio no crea otro entorno, no instala `qwen-tts` y no descarga el
modelo al validar el runtime.

## Flujo de trabajo

1. Abre Speech Note y habilita la invocación externa, inicia Qwen desde la UI o prepara una
   grabación humana existente para importarla.
2. Carga el proyecto de ejemplo o crea un proyecto nuevo.
3. Usa **Pronunciación** para previsualizar ecuaciones, crear reglas globales o del proyecto y
   confirmar términos técnicos. El texto escrito nunca se reemplaza por la lectura derivada.
4. Crea perfiles de voz reutilizables, asigna uno a cada hablante o conserva **Ninguno ·
   configuración directa**. Cada perfil describe intención sonora y muestra el binding concreto
   que resolverá. Después elige el origen del audio por intervención: Speech Note, Qwen o
   **Grabación humana**. Las
   fuentes TTS admiten overrides de voz y pronunciación; la grabación conserva el texto sólo como
   guion o transcripción de referencia.
   Usa **Insertar al inicio** o **Insertar después** para crear intervenciones en cualquier posición;
   **Añadir intervención** conserva el flujo de agregar al final.
5. Pulsa **Generar** en una tarjeta o **Generar pendientes**. Speech Note y Qwen reciben el mismo
   texto hablado efectivo. Editar el texto, el perfil, una regla aplicable, el hablante o su
   voz marca el audio como desactualizado, pero conserva la toma anterior. Una petición idéntica
   reutiliza primero su toma vigente y después el caché local; **Forzar regeneración** omite esa
   lectura cuando se necesita otra realización.
6. En cada tarjeta lista, **Crear WAV** descarga sólo esa intervención. **Crear MP3** prepara la
   conversión individual con FFmpeg y muestra su descarga sin volver a sintetizar.
7. Cuando todas estén listas, pulsa **Construir diálogo**. El master usa PCM de 16 bits,
   48 kHz, mono, y la pausa configurada entre intervenciones.
8. Escucha el resultado, descarga WAV, crea el MP3 opcional, exporta subtítulos SRT o genera el
   proyecto ZIP portable. Cada cue SRT conserva número de intervención, hablante y texto escrito;
   sus tiempos usan los frames del audio final seleccionado y las mismas pausas del WAV maestro.
9. Guarda para reabrir el proyecto desde la barra lateral.

No cierres Speech Note mientras una voz Piper está trabajando. Las síntesis se ejecutan de forma
secuencial; nunca se lanzan dos a la vez, incluso al comparar varias voces Qwen.

## Arquitectura de proveedores TTS

La UI y el servicio de generación consumen `TTSProvider` mediante un registro explícito. El
contrato común publica estado estructurado, capacidades, catálogos, `SynthesisRequest` y
`SynthesisResult`. `SpeechNoteProvider` envuelve la integración Flatpak validada y `QwenProvider`
envuelve el cliente/servicio aislado existente; ninguno reimplementa sus backends.

Los controles generales aparecen según capacidades reales —modelo, voz, idioma, instrucción o
sampling— y no por una rama fija de nombre de proveedor. No existe fallback silencioso: si el
motor seleccionado falla, esa intervención falla y conserva su selección. Consulta el diseño, la
matriz de capacidades y la guía para añadir motores en
[docs/TTS_PROVIDERS.md](docs/TTS_PROVIDERS.md).

Cada toma TTS guarda provenance estructurada y una identidad SHA-256 del request efectivo —incluido
el texto resultante de pronunciación—. Las tarjetas derivan `DRAFT`, `DIRTY`, `READY`, `ERROR`,
`HUMAN` o `MISSING`; un WAV no se considera vigente sólo por existir. Síntesis idénticas entre
proyectos o intervenciones reutilizan un caché content-addressable de WAV normalizado sin convertirlo
en almacenamiento primario. Consulta [docs/SYNTHESIS_LIFECYCLE.md](docs/SYNTHESIS_LIFECYCLE.md).

Dialogue Studio también admite perfiles de voz portables que expresan traits abstractos y se
resuelven a bindings concretos de proveedor/modelo/voz. El ID, nombre y traits del perfil no forman
parte de la synthesis identity: dos perfiles con el mismo request efectivo comparten caché. La
estrategia actual usa bindings explícitos, sin heurísticas ni fallback silencioso, y deja un contrato
estable para resolvers futuros. Consulta [docs/VOICE_PROFILES.md](docs/VOICE_PROFILES.md).

También puede importar guiones de texto etiquetados por personaje, previsualizarlos y asociar cada
personaje con un speaker existente o nuevo antes de agregar las intervenciones. La importación no
selecciona voces ni sintetiza. Después, **Generar pendientes** sintetiza secuencialmente las
intervenciones importadas que estén `DRAFT` o `DIRTY`, reutilizando el caché y omitiendo audio listo,
humano, fallido o ausente. Consulta
[docs/DIALOGUE_SCRIPT_IMPORT.md](docs/DIALOGUE_SCRIPT_IMPORT.md) y
[docs/BATCH_SYNTHESIS.md](docs/BATCH_SYNTHESIS.md).

## Speech Note provider

Speech Note es el proveedor local recomendado. Dialogue Studio invoca la CLI de su Flatpak con una
lista segura de argumentos, genera un WAV único por intervención y valida el artefacto antes de
enviarlo al pipeline de normalización. La barra lateral informa disponibilidad, versión y modelo
TTS activo sin bloquear la edición cuando el proveedor no está disponible. Requisitos, estados,
timeouts, limitaciones de la CLI y troubleshooting se detallan en
[docs/SPEECHNOTE_PROVIDER.md](docs/SPEECHNOTE_PROVIDER.md).

La importación humana admite WAV, MP3, M4A, AAC, FLAC, OGG y Opus cuando FFmpeg puede
decodificarlos. Conserva el archivo original y crea un WAV PCM mono a 48 kHz para reproducción y
mezcla. Esta fase no graba desde el micrófono. Consulta [docs/HUMAN_RECORDINGS.md](docs/HUMAN_RECORDINGS.md).

El modelo Qwen instalado es `Qwen3-TTS-12Hz-0.6B-CustomVoice`. Permite nueve voces, once idiomas
y controles de sampling. Aunque la API pública acepta `instruct`, la implementación 0.1.1 fuerza
ese valor a `None` para el tamaño `0b6`; por eso la UI no muestra emoción, estilo ni instrucciones
como controles activos. Tampoco anuncia VoiceDesign o clonación. Consulta
[docs/QWEN_TTS_BACKEND.md](docs/QWEN_TTS_BACKEND.md) y los límites de la GPU compartida en
[docs/QWEN_GPU_DISPLAY_SAFETY.md](docs/QWEN_GPU_DISPLAY_SAFETY.md).

## Datos locales

La raíz se descubre con `xdg-user-dir MUSIC`, no se asume `~/Music`:

```text
<Música>/SpeechNote Dialogue Studio/
├── projects/<slug>-<id-corto>/
│   ├── project.json
│   ├── manifest.json
│   ├── audio/raw/                    # salidas TTS originales
│   ├── audio/normalized/             # segmentos TTS normalizados
│   ├── audio/human/original/         # archivos humanos preservados
│   ├── audio/human/normalized/       # WAV humanos para mezcla
│   └── exports/
├── config/
│   ├── pronunciation-dictionary.json
│   ├── pronunciation-pending-terms.json
│   └── qwen-gpu-safety-policy.json
├── temporary/qwen-previews/
└── runtime/                  # PID, log y lock de arranque del servicio; nunca del proyecto
```

Los JSON sólo contienen rutas relativas. El repositorio ignora audio, ZIP, entornos virtuales y
carpetas de trabajo. La aplicación no borra proyectos ni tomas anteriores automáticamente; sólo
reemplaza de forma segura los JSON del proyecto que el usuario ya abrió o creó.
Al pulsar **Guardar proyecto**, la carpeta adopta el slug del título más el identificador corto
estable. Cambiar el título no cambia el ID ni renombra la carpeta mientras se está escribiendo.

El caché TTS vive fuera de los proyectos en
`$XDG_CACHE_HOME/speechnote-dialogue-studio/tts` (o `~/.cache/...`). Puede eliminarse por completo
sin invalidar los WAV que cada proyecto ya conserva y nunca se incorpora al ZIP portable.

Consulta [docs/PROJECT_FORMAT.md](docs/PROJECT_FORMAT.md) para el esquema portable y el contenido
del ZIP, y [docs/PRONUNCIATION_DICTIONARY.md](docs/PRONUNCIATION_DICTIONARY.md) para reglas,
ecuaciones, perfiles, precedencia, importación y solución de problemas. El corpus de lecturas
revisadas, su CLI y el flujo de promoción están documentados en
[docs/PRONUNCIATION_CORPUS.md](docs/PRONUNCIATION_CORPUS.md).

## Diagnóstico manual

```bash
flatpak info net.mkiol.SpeechNote
flatpak run net.mkiol.SpeechNote --print-available-models tts
flatpak run net.mkiol.SpeechNote --print-active-model tts
ffmpeg -version
ffprobe -version
xdg-user-dir MUSIC
```

Prueba manual mínima de Speech Note, eligiendo una salida nueva dentro de la carpeta Música:

```bash
flatpak run net.mkiol.SpeechNote \
  --action start-reading-text \
  --id es_piper_mx_claude_high \
  --text "Prueba breve del estudio de diálogo." \
  --output-file "/ruta/dentro/de/Música/prueba-nueva.wav"
```

Si aparece `Action invocation is not enabled in settings`, abre Speech Note y activa **Ajustes →
Permitir aplicaciones externas para invocar acciones**. Si no se crea el archivo, comprueba que
la aplicación esté abierta, que la voz esté descargada y que Flatpak tenga acceso a Música.

### Síntesis interrumpida

Una síntesis activa se coordina únicamente en memoria y nunca se guarda como lock del proyecto.
Si Streamlit o Speech Note se interrumpen, al volver a abrir el proyecto aparecerá **Recuperar
síntesis interrumpida** sólo cuando exista una inconsistencia. La recuperación:

- adopta como `ready` sólo un WAV válido cuyo hash coincide con provenance verificable;
- conserva como `stale` un WAV legacy válido sin provenance;
- marca como `stale` una salida ausente para permitir regenerarla;
- conserva una salida inválida bajo `audio/recovery/` con sufijo `.partial`;
- no borra tomas válidas, texto, hablantes ni orden.

`make doctor` informa cantidades de intervenciones interrumpidas, WAV recuperables, archivos
parciales y locks persistentes sin mostrar el contenido del guion. Funciona aunque Speech Note
esté cerrado.

## Alcance

Incluye edición multi-hablante, dos proveedores combinables, pronunciación científica y matemática
en español e inglés, diccionarios extensibles, overrides, galería Qwen, persistencia JSON,
generación/regeneración individual y por lote, reproductores, normalización, WAV maestro, MP3 y
ZIP. Quedan fuera LaTeX completo, VoiceDesign, clonación, música, efectos, transcripción,
diarización, nube, bases de datos, edición de onda, reducción de ruido e IA generadora de guiones.
