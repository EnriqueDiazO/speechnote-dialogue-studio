# Speech Note provider

Speech Note es el proveedor local recomendado de Dialogue Studio. La aplicación principal no
importa ni carga un modelo TTS: entrega una intervención a la CLI del Flatpak, espera su WAV y
después reutiliza el pipeline común de inspección y normalización.

La integración y los comandos de esta página se verificaron con Speech Note 4.8.4. Dialogue
Studio consulta la instalación real en tiempo de ejecución y no presupone esa versión.

## Requisitos

- Flatpak y `net.mkiol.SpeechNote` instalados.
- Speech Note abierto durante la síntesis.
- **Ajustes → Permitir aplicaciones externas para invocar acciones** habilitado.
- Al menos un modelo TTS descargado en Speech Note.
- `ffmpeg` y `ffprobe` para inspeccionar y normalizar el audio del proyecto.

Dialogue Studio no descarga modelos, no modifica la configuración persistente de Speech Note y
no necesita cargar Torch, CUDA, Piper ni Kokoro en el proceso de Streamlit.

## Comprobar la instalación

Estos comandos corresponden a la CLI observada en la instalación local:

```bash
flatpak info net.mkiol.SpeechNote
flatpak run net.mkiol.SpeechNote --help
flatpak run net.mkiol.SpeechNote --print-available-models tts
flatpak run net.mkiol.SpeechNote --print-active-model tts
```

La barra lateral de Dialogue Studio muestra por separado:

- **Speech Note · Disponible / No disponible**;
- versión del Flatpak;
- si la aplicación está abierta;
- modelo TTS activo, cuando la CLI lo informa.

La disponibilidad sólo habilita o deshabilita acciones de síntesis con Speech Note. Crear, abrir,
editar y guardar proyectos, así como importar grabaciones humanas, sigue disponible cuando el
proveedor no está instalado o no responde.

## Arquitectura y ciclo de una intervención

```text
Utterance
   │ texto hablado efectivo + model_id
   ▼
SpeechNoteProvider → speechnote.py
   │
   ▼
flatpak run net.mkiol.SpeechNote --action start-reading-text ...
   │ proceso externo, sin shell
   ▼
audio/raw/<orden>-<utterance-id>-<token>.wav
   │ inspección + normalización compartida
   ▼
audio/normalized/<orden>-<utterance-id>-<token>.wav
```

El servicio entrega un `SynthesisRequest` común y recibe un `SynthesisResult`; el provider adapta
ambos tipos sin duplicar la integración validada. Cada solicitud usa una ruta nueva con el UUID de
la intervención y un token aleatorio. La CLI se
invoca con una lista de argumentos y nunca con `shell=True`; comillas, apóstrofes y metacaracteres
del texto no se interpretan como comandos. Sólo una síntesis real se ejecuta a la vez.

El adaptador limita la llamada inicial a 30 segundos y la espera del WAV a 300 segundos por
defecto. Ambos valores son configurables desde Python. Un código de salida cero no basta: el
archivo debe existir, no estar vacío, estabilizar su tamaño, tener cabecera WAV válida y superar
la inspección de audio usada por el servicio. Si la operación falla, Dialogue Studio elimina
únicamente la salida parcial nueva de esa solicitud; no termina procesos externos ni toca tomas
anteriores.

La API estructurada distingue:

- disponibilidad: `available`, `not_installed`, `command_failed`, `busy` y
  `temporarily_unavailable`;
- síntesis: `speech_note_not_installed`, `speech_note_failed`, `timeout`, `busy`,
  `output_not_created`, `empty_output` e `invalid_output`, además de errores concretos de modelo,
  permisos e invocación externa.

Speech Note 4.8.4 permite consultar modelos TTS y el modelo activo. No ofrece en esta CLI un
catálogo separado y fiable de voces, idiomas y metadatos; Dialogue Studio presenta por tanto los
identificadores y etiquetas de modelo devueltos por `--print-available-models tts` sin inspeccionar
archivos internos del Flatpak.

## Solución de problemas

**No disponible aunque está instalado.** Abre Speech Note y pulsa **Actualizar proveedores TTS**.
Comprueba también `flatpak ps --columns=application`.

**Invocación externa deshabilitada.** Activa el permiso correspondiente en Ajustes de Speech Note.
Dialogue Studio no cambia esa preferencia automáticamente.

**No aparecen modelos o el modelo activo figura como ninguno.** Ejecuta las dos consultas de
modelos anteriores. Descarga o selecciona una voz desde Speech Note; Dialogue Studio no descarga
modelos.

**No se crea el WAV.** Comprueba que Speech Note permanezca abierto, que el modelo esté descargado
y que el Flatpak tenga acceso a la carpeta Música. La UI muestra un mensaje breve; el log de
Streamlit conserva proveedor, operación, código de salida, timeout, ruta y `stderr` saneado, pero
no registra el texto completo de la intervención.

## Pruebas

Las pruebas automatizadas simulan la CLI y no requieren Speech Note real:

```bash
.venv/bin/python -m pytest -q tests/test_speechnote.py
make test
make lint
```

Una prueba manual real debe usar un directorio temporal bajo una ruta accesible para el Flatpak,
un `model_id` devuelto por la instalación y un texto breve. No debe descargar modelos ni cambiar
el modelo activo sólo para ejecutar la prueba.
