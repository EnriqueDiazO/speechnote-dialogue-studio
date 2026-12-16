# KittenTTS en SpeechNote Dialogue Studio

## Estado comprobado

El motor **KittenTTS** aparece en **Hablantes → Motor de síntesis** junto a Speech Note y
Qwen3-TTS. La prueba gráfica se hizo en `http://127.0.0.1:8510/` con un proyecto nuevo llamado
`KittenTTS_Integration_Test`. Desde la interfaz se eligieron el modelo
`KittenML/kitten-tts-2-nano` y la voz **Sofia**, se generó y reprodujo un WAV, se construyó el
maestro y se descargó el SRT. Al cerrar el proyecto en la aplicación y volverlo a abrir, se
recuperaron motor, modelo, voz, idioma, velocidad y audio listo.

![Selector de motor con Qwen y KittenTTS](images/kittentts/03-selector-motor.png)

![Panel de modelo y voz](images/kittentts/02-panel-modelo-voz.png)

El servicio KittenTTS utiliza exclusivamente `127.0.0.1`, CPU y un entorno Python independiente
del de Streamlit y del de Qwen. El modelo se conserva cargado entre solicitudes. La UI puede
iniciarlo si está detenido y solo ofrece **Detener KittenTTS** cuando comprueba PID, instante de
creación, comando, directorio de trabajo y propietario de la instancia que ella inició. Nunca
detiene otros procesos Python. El arranque usa `HF_HUB_OFFLINE=1`: elegir un modelo en la UI no
descarga pesos.

La comprobación inicial del backend instaló `kittenml 0.9.8` y guardó el nano en una caché local
de aproximadamente **25 MiB**. La primera construcción del objeto tardó **0,833 s**; la síntesis
de «Esta es una prueba de síntesis en español.» tardó **5,776 s**, incluida la preparación del
recurso español, y produjo un WAV de **3,275 s**, **157 244 bytes**, PCM16 mono a **24 kHz**.
Las solicitudes posteriores al servicio reutilizaron el objeto cargado. Estos tiempos describen
esa ejecución, no un rendimiento garantizado.

![Estado disponible del motor](images/kittentts/01-estado-listo.png)

## Usar KittenTTS desde Dialogue Studio

```bash
make run
```

El target espera `/health` en estado `ready` con el modelo nano cargado y luego abre Streamlit.
El gestor usa el Python aislado de `~/.local/share/speechnote-dialogue-studio/kitten-runtime/bin/python`,
o `KITTEN_TTS_PYTHON` si está configurado. `KITTEN_TTS_PORT` controla el puerto local.
`make kitten-runtime` verifica la instalación y la caché española. `make kitten-install` ejecuta
el instalador explícito del entorno y deja los pesos para la preparación documentada abajo.

`Ctrl+C` termina Streamlit. Usa `make kitten-status` para comprobar si KittenTTS sigue listo y
`make kitten-stop` para detener la instancia gestionada por Dialogue Studio. Su PID y registro
están en `<Música>/SpeechNote Dialogue Studio/runtime/`. El candado de arranque serializa el
inicio desde la GUI y desde Make. Qwen mantiene su arranque manual con `make qwen-start`.

1. Abre `http://127.0.0.1:8510/` y crea un proyecto con **Nuevo**. Asígnale un título y pulsa
   **Guardar proyecto**.
2. En la barra lateral, abre **KittenTTS · CPU**. Si indica servicio detenido, pulsa
   **Iniciar KittenTTS**. El estado **Modelo cargado · listo** confirma que se puede sintetizar.
3. En **Hablantes**, cambia **Motor de síntesis** a **KittenTTS**. Elige
   **kitten-tts-2-nano**, **Español** y una voz de la lista real; ajusta **Velocidad** si quieres.
   Guarda el proyecto. El motor se puede asignar a cada hablante y, mediante **Override de voz**,
   a una intervención concreta.
4. Escribe una frase en **Texto de prueba de voz** y pulsa **▶ Probar voz**. La prueba usa un WAV
   temporal, muestra duración y frecuencia de muestreo nativa y no crea una intervención.
5. Escribe el texto definitivo de la tarjeta **Intervenciones** y pulsa **Generar audio**. Al quedar
   lista, abre **Escuchar** para reproducir, pausar y volver a escuchar el WAV. **Descargar WAV**
   permite descargar el segmento normalizado.
6. Reordena o añade intervenciones si hace falta, ajusta la pausa y pulsa **Construir diálogo**.
   **📄 Exportar subtítulos SRT** descarga los tiempos correspondientes al WAV final de cada
   tarjeta. La exportación de proyecto y MP3 continúa usando las funciones existentes.

![Voces españolas del catálogo activo](images/kittentts/04-voces-espanolas.png)

![Velocidad, estado y prueba de voz](images/kittentts/05-velocidad-y-preview.png)

![WAV temporal reproducible y metadatos nativos](images/kittentts/06-reproductor-preview.png)

![Intervención real lista, reproductor y metadatos de mezcla](images/kittentts/07-intervencion-generada.png)

### Parámetros verificados de `kittenml 0.9.8` y `kitten-tts-2-nano`

| Parámetro | API real | UI | Default | Verificado |
|---|---|---|---|---|
| Modelo | `KittenTTS(model_id, backend="onnx", device="cpu")` | Selector de modelo | `KittenML/kitten-tts-2-nano` | Sí; único modelo instalado y habilitado |
| Idioma | `generate_to_file(..., language="es")` | Español visible, fijo en esta integración | `es` | Sí |
| Voz | `available_voices["es"]`, `voice=` | Selector alimentado por catálogo local | Sofia | Sí: Sofia, Elena, Pablo, Mateo |
| Velocidad | `generate_to_file(..., speed=)` | Número de 0,50 a 2,00 | 1,00 | Sí; 1,25 cambió la duración de la misma frase de 3,55 s a 3,03 s |
| Frecuencia nativa | `model.sample_rate` | Información de audio, sin control editable | 24 kHz | Sí, WAV PCM16 mono |
| Normalización | Fuera de KittenTTS: pipeline de Dialogue Studio | Ayuda y metadatos | 48 kHz mono para mezcla | Sí, no es un parámetro de síntesis |
| Seed | No está en la firma de nano | Sin control | — | Ausente en la API examinada |
| Expresividad o preset | No están en la firma de nano | Sin control; explicación avanzada | — | Ausentes en la API examinada |
| Temperatura, duración, estilo y prosodia | No están en la firma de nano | Sin control | — | Ausentes en la API examinada |

Las firmas instaladas son `generate(text, voice=None, language=None, speed=1.0)` y
`generate_to_file(text, output_path, voice=None, language=None, speed=1.0,
sample_rate=None)`. No se expone `sample_rate` para conservar el WAV nativo a 24 kHz. La
biblioteca incluye más idiomas, pero este primer flujo gráfico configura español y cruza el
catálogo del idioma con la voz elegida. **Spanish** no es el nombre de una voz del nano español.
No se agregan marcas expresivas al texto y no se anuncian etiquetas no verificadas para nano.

La [documentación del modelo nano](https://github.com/KittenML/KittenTTS/blob/main/docs/kitten-tts-2-tiny.md)
y su [ficha oficial](https://huggingface.co/KittenML/kitten-tts-2-nano) describen el backend
ONNX y el catálogo de voces. El código de [KittenTTS](https://github.com/KittenML/KittenTTS)
se distribuye bajo **Apache 2.0**; la licencia del código no se extiende automáticamente a
los pesos. La ficha específica de `KittenML/kitten-tts-2-nano` indica **Apache 2.0** para
ese modelo. El paquete `kittenml 0.9.8` está publicado en
[PyPI](https://pypi.org/project/kittenml/0.9.8/). Esta síntesis local no utiliza una API de pago.

## Audio, proyecto y subtítulos

KittenTTS produce WAV **PCM16, mono, 24 kHz**. Dialogue Studio conserva ese original en
`audio/raw/` y crea `audio/normalized/` a **PCM16, mono, 48 kHz**. El maestro se construye a
48 kHz con las pausas configuradas. El reproductor de la tarjeta usa el WAV normalizado; el de
**Probar voz** usa el original temporal. La UI identifica ambas frecuencias sin atribuir 48 kHz
al sintetizador.

El texto escrito en cada intervención sigue siendo canónico: el mismo texto almacenado alimenta
TTS y SRT. La síntesis puede usar la pronunciación derivada del motor ya existente, pero no
reescribe el texto original. El proyecto guarda la elección real en `speakers[].tts`, por ejemplo:

```json
{
  "provider": "kitten",
  "model_id": "KittenML/kitten-tts-2-nano",
  "voice_id": "Sofia",
  "language": "es",
  "speed": 1.0
}
```

Cada tarjeta conserva además `audio_source_kind: "kitten"`, su provenance de síntesis y,
si se activa, `tts_override` con las diferencias de esa intervención. Se usa este esquema por
hablante e intervención porque permite mezclar Qwen y KittenTTS sin un segundo bloque global
inconsistente. Los proyectos Qwen antiguos conservan `provider: "qwen"`; los proyectos más
antiguos sin bloque `tts` conservan su interpretación histórica como Speech Note. Abrirlos no
reescribe su archivo.

Una prueba automatizada construyó un diálogo con Qwen en la primera intervención y KittenTTS
en la segunda, y verificó provenance, orden, maestro a 48 kHz y SRT. La comparación A/B real
de abajo usa proyectos separados para facilitar la escucha.

La prueba gráfica produjo:

| Artefacto | Resultado |
|---|---|
| Proyecto | `KittenTTS_Integration_Test` (nuevo, sin material personal) |
| Texto | `Esta es una prueba de KittenTTS dentro de Dialogue Studio.` |
| WAV temporal de voz | 3,55 s, 24 kHz; reproducido y pausado desde Streamlit |
| Intervención | 4,275 s, original 24 kHz, segmento normalizado 48 kHz; reproducido y pausado desde Streamlit |
| Maestro | 4,275 s, 48 kHz, mono |
| SRT descargado desde la UI | Cue `00:00:00,000 --> 00:00:04,275` con el texto exacto |
| Recarga del proyecto | KittenTTS, nano, Sofia, español, velocidad 1,00 y tarjeta lista recuperados |

El SRT descargado se conservó también en `exports/kittentts-integration-test.srt` del
proyecto de prueba. No se reprodujeron audios privados.

## Comparación local Qwen / KittenTTS

Se generaron otros dos proyectos **nuevos** con las mismas tres frases, la misma pausa de
300 ms y el flujo normal de WAV individual, maestro y SRT. Qwen usó su entorno y un servicio
temporal separado; la comprobación GPU lo permitió. Esa instancia se detuvo después de la prueba.
El servicio Qwen habitual y los proyectos personales no se modificaron.

Frases: «Hola. Esta es una prueba local de diálogo.», «La voz explica matemáticas y Python.» y
«Gracias por escuchar esta comparación.»

| Motor y voz | Duraciones de los tres WAV | Maestro con dos pausas | Original → mezcla |
|---|---|---:|---|
| KittenTTS nano, Sofia | 3,250 / 2,975 / 2,950 s | 9,775 s | 24 → 48 kHz |
| Qwen3-TTS 0.6B, Serena | 3,040 / 3,040 / 3,280 s | 9,960 s | 24 → 48 kHz |

| Motor | Tiempo de síntesis por frase* | Tamaño de los WAV nativos | Tamaño del maestro |
|---|---|---|---:|
| KittenTTS | 0,975 / 0,545 / 0,478 s | 156 044 / 142 844 / 141 644 bytes | 938 444 bytes |
| Qwen | 14,507 / 9,053 / 9,215 s | 145 964 / 145 964 / 157 484 bytes | 956 204 bytes |

\* Incluye orquestación local y, en Qwen, la carga inicial del modelo. No es un benchmark
controlado.

Los dos SRT tienen el **mismo texto escrito** y tiempos derivados de sus respectivas duraciones
reales. Los WAV y SRT están en los proyectos locales `Kitten_AB_Test` y `Qwen_AB_Test`; se
pueden abrir desde **Proyectos guardados** para escucharlos. Los tiempos de síntesis dependen del
estado de caché, carga de modelo y hardware, por lo que esta prueba no decide cuál voz suena
mejor ni evalúa la pronunciación audible. La comparación auditiva corresponde al usuario. No se añadió un botón comparativo que
omita las verificaciones de seguridad GPU de Qwen.

## Instalación aislada y operación

El repositorio declara por separado las siete dependencias directas verificadas del runtime CPU en
`requirements-kitten-onnx.txt`. `scripts/install_kittentts_onnx.sh` instala esas dependencias
en `~/.local/share/speechnote-dialogue-studio/kitten-runtime` y luego instala
`kittenml==0.9.8` con `--no-deps`; así el proceso principal de Streamlit no importa Torch ni
ONNX. **El script instala paquetes, pero no descarga pesos** y se niega a sobrescribir un
runtime existente. La instalación ejecutada para esta integración ya está fuera del repositorio.
`pyproject.toml` conserva solo Streamlit como dependencia de la aplicación principal y señala el
runtime separado, para que `pip install -e .` no arrastre bibliotecas TTS adicionales.

La descarga inicial de pesos requiere una decisión explícita y acceso a Hugging Face. Para
preparar únicamente nano, después de revisar esa descarga, se puede usar:

```bash
HF_HOME="$HOME/.cache/speechnote-dialogue-studio/kitten-hf" \
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 \
"$HOME/.local/share/speechnote-dialogue-studio/kitten-runtime/bin/python" -c \
'from kittenml import KittenTTS; m=KittenTTS("KittenML/kitten-tts-2-nano", backend="onnx", device="cpu"); print(m.available_voices["es"])'
```

Después, el botón **Iniciar KittenTTS** trabaja en modo sin conexión. Si faltan el runtime o
los pesos, muestra un error desplegable y no cambia de motor ni descarga otro modelo. El modelo
`kitten-tts-2-mini` no está instalado y no aparece como elección habilitada. La única vía de
síntesis es el servicio local; ningún texto de la prueba se envió a un servicio TTS externo.

Antes de editar el código se guardó un respaldo legible de la versión anterior en
`~/.local/share/speechnote-dialogue-studio/private-backups/kitten-integration-8qa2bxog/`.
No se copió contenido privado al repositorio. OBS y `obs-tutorial` no se tocaron en este bloque.

## Límites y errores

- Texto vacío, voz fuera del catálogo, modelo no habilitado y servicio detenido impiden generar
  audio. La UI muestra un mensaje breve y reserva los detalles para **Ver detalles técnicos**.
- **Opciones avanzadas de KittenTTS** informa de los controles ausentes en nano. No ofrece seed,
  expresividad, temperatura, estilo ni etiquetas expresivas especulativas.
- El selector de idioma está fijado en español durante esta primera integración. El catálogo
  del modelo lista otros idiomas, pero no se han probado sus controles gráficos.
- No se añadió fragmentación propia para textos largos. Esta prueba usó frases cortas; la
  duración y estabilidad de textos extensos siguen pendientes de verificación.
- El maestro usa la normalización existente; una comparación auditiva entre motores requiere
  escucharlos manualmente y no puede inferirse de su duración.

## Resolución de problemas

| Mensaje o estado | Comprobación local | Acción |
|---|---|---|
| KittenTTS no disponible | Existe el Python aislado indicado en esta guía | Preparar el runtime de forma explícita; no afecta al entorno principal |
| Servicio detenido | El panel lateral muestra **Iniciar KittenTTS** | Iniciarlo desde la UI; si faltan pesos, el error queda en **Ver detalles técnicos** |
| Modelo no disponible | Nano está en la caché local; mini no está habilitado | Revisar la instalación; una descarga requiere una acción separada e informada |
| Voz inválida | El selector debe mostrar Sofia, Elena, Pablo o Mateo para nano/español | Elegir una voz del catálogo activo; no se genera audio con una voz desconocida |
| Intervención desactualizada | Cambió texto, motor, voz, modelo o velocidad | Revisar la configuración y pulsar **Regenerar**; la toma anterior se conserva |
| SRT deshabilitado | Todas las tarjetas deben tener audio vigente | Generar o regenerar las pendientes antes de exportar |
| Qwen bloqueado | Preflight GPU y confirmación de seguridad de Qwen | Respetar el bloqueo; KittenTTS no cambia automáticamente a Qwen ni viceversa |
