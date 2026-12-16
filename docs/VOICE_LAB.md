# Voice Lab

Para probar el laboratorio abre **Voice Lab → Escucha de podcasts → Redes neuronales**.
Empieza por la fórmula de AR002 y compara A con B*. Transcribe los índices y el tiempo antes
de revelar el orden. Repite con D* para comprobar si los efectos ayudan a conservar la lectura.
Los experimentos locales se preparan con los comandos de esta guía.

[Notas en PDF](voice-lab/voz.pdf) · [Fuente LaTeX](voice-lab/voz.tex) ·
[Fuente y filtro](voice-lab/01_fuente_filtro.ipynb) ·
[Escucha y tiempo](voice-lab/02_escucha_y_tiempo.ipynb) ·
[30 mediciones](voice-lab/podcast_metrics.csv)

## Instalación por uso

El arranque habitual sigue en `make run`. Los extras se instalan en la misma `.venv` de
Studio. Los servicios de Kitten y Qwen conservan sus intérpretes, catálogos y políticas.
En una instalación nueva prepara primero Studio con `make install`.

```bash
make voice-lab-install
make run
```

Para los cuadernos, WORLD y la comparación de herramientas usa el extra de investigación.
El banco completo necesita además FFmpeg, el ejecutable de Praat y `rubberband-cli` en PATH.
PyRubberband invoca el programa externo aun si FFmpeg ya incorpora el filtro Rubber Band.
PyWORLD puede necesitar un compilador C++ y cabeceras de Python. Las pruebas se hicieron
en Ubuntu 22.04.5 x86-64 con CPython 3.10.12 y NumPy 2.2.6.

```bash
make voice-lab-research
make voice-lab-benchmark
.venv/bin/python docs/voice-lab/control.py
.venv/bin/python -m pytest -q tests/test_voice_lab*.py
```

## Dirigir una toma

1. **Elige la fuente.** En Intervención se lee el WAV seco del proyecto. En Archivo se
   admiten WAV, FLAC, OGG y MP3 que pueda decodificar libsndfile, mono o estéreo entre
   8 y 192 kHz. Trabaja por intervenciones de hasta seis minutos. La mezcla de canales
   se hace en memoria. La salida del estudio es mono PCM16 a 48 kHz.
2. **Configura la voz base en Hablantes.** Síntesis permite probar texto libre.
   En una intervención TTS activa «Probar una lectura nueva». La copia para locución
   parte del motor de pronunciación existente, con reglas globales, de proyecto,
   de intervención y del diccionario del personaje. Una lectura manual tiene prioridad.
   Revisa símbolos, nombres y abreviaturas al cambiar de voz. Puedes proponer lecturas
   de redes neuronales y editarlas antes de guardar. La toma humana admite DSP y conserva
   su origen. Su audio queda fuera de la resíntesis.
3. **Prueba una intención.** Neutralidad conserva la frase íntegra. Entusiasmo marca
   el hallazgo, curiosidad abre una pregunta, sorpresa anticipa el foco y reflexión
   prolonga la separación. Humor reserva el foco para el final, tristeza suaviza el cierre,
   narración agrupa escenas, misterio retrasa la pista y explicación académica destaca
   la definición. Son hipótesis editables. La voz base se conserva. Escucha el resultado
   antes de atribuirle una emoción. Varios estilos pueden producir la misma síntesis
   seca con un motor sin control de velocidad o instrucciones y una sola frase.
4. **Marca el ritmo.** Una línea en blanco separa dos unidades completas si la pausa
   entre frases es positiva. Hay cortes adicionales después de preguntas o exclamaciones
   ante otra oración y antes de ciertas preguntas introducidas por dos puntos. El sistema
   añade silencio PCM a la pausa natural del motor. En «Ritmo de la conversación» confirma
   el acto de habla sugerido. La regla usa signos, conectores y léxico. Una confirmación
   breve parte de 140 ms, una respuesta de 230, una fórmula de 510 y una pregunta abierta
   de 540. Se divide por el factor de ritmo del estilo y se reduce un 20 % al continuar
   el mismo hablante. Cambia la función o fija entre 0 y 5000 ms. El último turno acaba
   al terminar su WAV.
5. **Aísla una variable.** Compara primero la lectura nueva sin efectos. Para una
   transformación acústica ajusta el foco, los semitonos, la cadencia y la escala de
   formantes. La velocidad acústica divide la duración. Las etapas siguientes son
   énfasis, de-essing, EQ, compresión, copia desplazada desde la fuente, respiración
   opcional, sala y nivel. El de-esser atenúa sibilancia según la fracción de energía de
   5 a 10,5 kHz. Los estantes y el filtro de presencia ajustan la envolvente. La sala
   usa una respuesta al impulso reproducible. La semilla solo interviene en esa respuesta.
   Las respiraciones proceden de un archivo elegido expresamente (50 ms a 2 s).
   Para transferir contorno utiliza la misma frase con ritmo similar. La transferencia
   interpola tiempos relativos y limita su contribución a ±3 semitonos. Carece de
   alineación fonética. Un error de F₀ o una pausa larga pueden desplazar el foco.
6. **Procesa y compara.** Cada ejecución muestra onda, espectrograma, F₀, RMS y F1–F3
   sobre un reloj común. Las métricas y la descarga corresponden a las tomas sin la
   compensación de escucha. Ambos reproductores apuntan a −20 LUFS con atenuación
   común si un pico interpolado 4× supera 0,88. Se vuelve a medir el PCM y se exige
   una diferencia máxima de 0,2 LU. El silencio sin sonoridad definida invalida el par.
   Se rellenan con ceros los clips de menos de 400 ms únicamente para medirlos.
   El pico 4× es una aproximación. La medición de nivel digital carece de calibración SPL.
7. **Selecciona la variante** si quieres oírla en el diálogo y sus exportaciones.
   Se guarda en `audio/voice-lab/<sha256>.wav`. Una selección anterior se puede desactivar
   con «Restaurar audio original». El WAV seco, su huella, sus metadatos TTS y la grabación
   humana se conservan. El ZIP guarda fuente y variante activa. Regenerar o cambiar
   la fuente desactiva la selección. Un proyecto sin extras de DSP puede reproducir
   los WAV ya seleccionados. Tras cambiar la duración, vuelve a crear el maestro y
   los exportados. Studio invalida sus accesos anteriores y calcula SRT, ondas y
   límites de vídeo desde los cuadros PCM efectivos. Los subtítulos son por intervención.
   La edición de Studio deja intactos los montajes y subtítulos externos de Instagram.

### Perfiles portátiles y caché

«Guardar actuación en el personaje» crea o actualiza el perfil asignado y guarda el
proyecto. Si varios hablantes comparten perfil, duplica el perfil antes de diferenciarlos.
El proveedor, modelo seleccionable, voz, idioma y parámetros efectivos residen en
`VoiceBinding`. Con Qwen el modelo queda fijado por el adaptador. `lab` conserva el
diccionario, la actuación activa y sus ajustes por nombre. Las actuaciones sin editar
usan [los valores de fábrica](../dialogue_studio/voice_lab/settings.py).
Los parámetros se aplican en el laboratorio. Guardar una receta deja las tomas vigentes
tal como están. Las referencias de respiración y guía quedan identificadas por huella
en el proyecto. Hay que aportar sus archivos para repetir esas dos operaciones.

**Intercambio con contenido-instagram.** Importa una copia de
`collections/audiograms/WF_S001/voz.json`. Se toma el bloque español cuando existe.
La prueba recuperó Kitten nano, Mateo, velocidad 0,92, diccionario y parámetros
espectrales. Asigna la copia en Hablantes. Al exportar, `studio` conserva el perfil
completo. `provider`, `model`, `voice`, `reading`, `es` y `spectral` permiten usar
la parte común con `tomas.py` y `montaje.py` de WF_S001. Para el flujo clásico usa
Kitten español y una copia de trabajo de la receta. Conserva aparte el bloque inglés
si preparas una edición bilingüe. Ese flujo usa su propia sala estéreo, nivel y cola.
Los demás efectos y actuaciones quedan disponibles al reimportar el bloque `studio`.
Los perfiles de otros motores se intercambian con la biblioteca Python de Studio
que usa el proyecto vecino. El grabador clásico de WF_S001 solo invoca Kitten.

La caché XDG separa `tts`, `lab-phrases`, `voice-lab` y `lab-world`. La clave DSP
incluye versión de la cadena, señal, parámetros, guía y respiración. Las escrituras
de audio y metadatos se preparan en archivos temporales. El índice privado de
estudios apunta a las fuentes y la caché. Si se purga hay que repetir el estudio.
Las variantes elegidas se materializan de forma independiente en el proyecto.
El directorio de datos está en la carpeta Música determinada por XDG.

## Procedencia y decisiones técnicas

| Hallazgo local | Uso en Studio |
|---|---|
| `service.py`, registro TTS, `VoiceProfile`, pronunciación, `TTSCache` y `time_dialogue_audio` | Se usan directamente para resolver la voz, generar cada frase, verificar artefactos y calcular tiempos. |
| `virgilio.py` y `Laboratorio_voz_de_Virgilio.ipynb`, celdas 5, 7, 11 y 13 | Se separan altura, formantes, retardo y sala. La capa de Virgilio utilizaba también Rubber Band. La sala del laboratorio es una adaptación mono de la respuesta de la celda 13. |
| `contenido-instagram/collections/audiograms/WF_S001` y `waveform-lab/PERSONAJE.md` | Se adaptan los límites por percentiles de `spectral` y la receta de El Archivista. El montaje original depende del guion, del reloj de vídeo y de rutas de aquella colección. Se extrae el DSP sin importar ese montaje. |
| `Praat-Parselmouth-waveformlab` y `waveform-lab` | El primero aporta bibliografía y un plan de análisis. Del segundo se reutiliza el entorno de reconocimiento y vectores de voz sin copiar modelos. |
| Funciones nuevas | Actuación por perfil, pausas por turno, transferencia relativa, de-essing, comparación igualada, cuestionario y versiones reversibles. |

## Motores locales comprobados

| Entorno | Control disponible | Cómputo, disco y licencia |
|---|---|---|
| [Speech Note](https://github.com/mkiol/dsnote) 4.8.4 | `--help` y `--print-available-models tts` devolvieron seis selecciones Piper. Selección de modelo, texto y WAV por CLI. Daniela y Sharvard 1 se usaron realmente. | Flatpak MPL-2.0, 3,9 GB instalados según Flatpak. Piper en CPU. Cada voz conserva su licencia. |
| [KittenTTS 2 nano](https://huggingface.co/KittenML/kitten-tts-2-nano) | `kittenml` 0.9.8, ONNX Runtime 1.23.2. Catálogo español con Sofia, Elena, Pablo y Mateo. Voz y velocidad. Salida de 24 kHz. | CPU, 47 MiB en la caché de Kitten, modelo Apache-2.0. |
| [Qwen3-TTS CustomVoice 0.6B](https://github.com/QwenLM/Qwen3-TTS) | `qwen-tts` 0.1.1 en Python 3.12.2. Voz, idioma y muestreo. El código local de `generate_custom_voice` anula `instruct` para `0b6`. El cuadro oficial de [variantes](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) reserva las instrucciones para 1.7B. | Caché 2,4 GiB, Apache-2.0. Adaptador CUDA con [política de protección](QWEN_GPU_DISPLAY_SAFETY.md) y CPU de emergencia explícita. Se verificó el runtime sin cargar pesos. |

Las cifras de disco de servicios y modelos tienen alcances distintos. El RSS de los
servicios TTS externos no se aisló. La tabla siguiente mide directamente los procesos
de análisis. Los tres proveedores instalados carecen de instrucciones emocionales
nativas utilizables en Studio. Los diez estilos conservan una indicación legible para
el director. Solo se envía al proveedor si declara `instruct_control`.

## Banco reproducible en CPU

Se usó un i5-12400 con 31 GiB de memoria visible. Una señal de 2 s a 24 kHz contiene
180 y 360 Hz. Cada fila ejecuta un proceso nuevo con un hilo solicitado para OpenBLAS
y OpenMP. Los dos tiempos son la primera operación, con imports del método, y la
repetición. Las cifras de CPU incluyen el arranque del intérprete y procesos hijos.
RSS es el máximo observado entre el proceso y sus hijos, sin sumar simultaneidad.
El disco corresponde al paquete directo o ejecutable, excluye dependencias compartidas.
Estas medidas orientan sobre coste para este caso. Todas las filas se ejecutaron en
Ubuntu sin GPU y sin modelos. Consulta [el script y sus tolerancias](../scripts/voice_lab_benchmark.py).

| Herramienta y licencia declarada | Operación y resultado | ms 1 / 2 | CPU s | RSS MiB | Disco MiB |
|---|---|---:|---:|---:|---:|
| [Praat 7.0.03](https://www.fon.hum.uva.nl/praat/manual/License.html) GPL-3+ | F₀ media 180,00 Hz | 122 / 100 | 0,35 | 90,6 | 115,8 |
| [Parselmouth 0.4.7](https://pypi.org/project/praat-parselmouth/) GPL-3+ | F₀ mediana 180,00 Hz | 31 / 1,78 | 0,12 | 101,8 | 35,15 |
| [Pedalboard 0.9.26](https://github.com/spotify/pedalboard) GPL-3 | Compresor 2 a 1, RMS 0,0847 | 4,26 / 0,39 | 0,07 | 33,9 | 21,46 |
| [Librosa 0.11.0](https://github.com/librosa/librosa) ISC | YIN 180,23 Hz | 11588 / 6,97 | 11,64 | 339,7 | 0,95 |
| [PyWORLD 0.3.5](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder) MIT, [WORLD](https://github.com/mmorise/World/blob/master/LICENSE.txt) BSD | Resíntesis +1 semitono, 190,52 Hz | 202 / 162 | 0,43 | 40,3 | 2,11 |
| [SciPy 1.15.3](https://github.com/scipy/scipy) BSD-3 | Periodograma 180 Hz | 241 / 0,98 | 0,31 | 97,0 | 114,89 |
| [PyRubberband 0.4.0](https://github.com/bmcfee/pyrubberband) ISC | Tempo ×1,1, 1,818 s | 24,74 / 18,3 | 0,09 | 30,5 | 0,01 |
| [SoundFile 0.14.0](https://python-soundfile.readthedocs.io/en/latest/) BSD-3, libsndfile LGPL | Ida y vuelta PCM16, error máx. 0,0000305 | 5,75 / 0,58 | 0,07 | 31,1 | 3,59 |
| [PyLoudNorm 0.2.0](https://github.com/csteinmetz1/pyloudnorm) MIT | −18,49 LUFS | 248 / 0,75 | 0,31 | 94,3 | 0,03 |
| [FFmpeg 4.4.2](https://ffmpeg.org/legal.html) compilado con GPL | atempo ×1,1, 1,816 s | 45,63 / 46,30 | 0,20 | 49,3 | 0,29 |

El binario [Rubber Band](https://github.com/breakfastquay/rubberband) probado fue
2.0.0 de Ubuntu (GPL-2+). El objetivo Make también busca la extracción local
`.runtime/voice-lab/usr/bin`. El Praat integrado en Parselmouth es 6.1.38 y difiere
del ejecutable independiente. La primera llamada de Librosa incluye inicialización y
posible compilación JIT. El banco combina tareas distintas, por lo que comparar
dos tiempos de métodos diferentes no determina cuál mide mejor.

Como opción de transferencia local se probó la [manipulación de PitchTier](https://www.fon.hum.uva.nl/praat/manual/Intro_8_1__Manipulation_of_pitch.html)
en CPU. Para conversión neuronal, [OpenVoice](https://github.com/myshell-ai/OpenVoice)
(MIT) requiere pesos y entorno adicionales. Para instrucciones nativas en Qwen se
necesitaría integrar otra variante y evaluar su beneficio frente a B*. Ambos quedan
como candidatos sin probar, con RAM, aceleración práctica y almacenamiento pendientes
de medir. El estudio reutilizó los modelos instalados y evitó descargar otros.

## Repetir el estudio local

Se localizaron cinco proyectos bajo `contenido-instagram/examples/audiograms/AR00{1,2,3}/dialogue`
para 39, 77 y 5 intervenciones respectivamente. AR004 y los episodios AR005–AR008
reutilizan este material. Se eligieron seis turnos completos con las mismas dos
voces disponibles. Las tomas de Coqui quedan fuera de esta comparación porque su
modelo original no figuraba en el catálogo activo. Los scripts leen los proyectos y
verifican sus huellas. Las salidas locales se guardan fuera de ambos repositorios.

Abre Speech Note con acciones externas permitidas y las voces locales. Para las
pruebas de pronunciación inicia también Kitten. Los comandos se ejecutan desde la raíz.

```bash
make kitten-start
.venv/bin/python scripts/voice_lab_podcasts.py ../contenido-instagram/examples/audiograms
.venv/bin/python scripts/voice_lab_diction.py
lab="$(xdg-user-dir MUSIC)/SpeechNote Dialogue Studio/voice-lab"
../waveform-lab/.venv/bin/python scripts/voice_lab_listen.py "$lab/podcasts.json"
../waveform-lab/.venv/bin/python scripts/voice_lab_listen.py "$lab/diction.json"
```

Los dos últimos comandos son opcionales. Requieren el entorno de análisis existente
con [faster-whisper](https://github.com/SYSTRAN/faster-whisper) 1.2.1,
[Whisper small](https://huggingface.co/Systran/faster-whisper-small) MIT (464 MiB),
SpeechBrain 1.1.0, Torch 2.5.1 y [ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)
Apache-2.0 (85 MiB). Se usan CPU, tres hilos, Whisper en int8 y modelos ya presentes
en caché. Los scripts guardan rutas y texto solo en los informes privados de Música.
Los vectores se comparan en memoria. `*-scores.json` contiene transcripciones y
resultados asociados por huella. Las entradas de `ratings/` se crean al registrar
una escucha. Cada voto asocia el orden de presentación y las cinco calificaciones
a las huellas de las tomas. En los estudios se registra también el caso y se ofrece
otra frase de la misma voz como referencia de identidad. Un índice privado solo funciona junto a sus archivos WAV locales.

### Diseño y mediciones

**A** es la toma sintética conservada. **B\*** dirige la copia mediante puntuación,
correcciones de lectura y segmentación con el mismo modelo. **C** aplica a A la
curva del estilo, compresión 1,45, de-essing 0,23, presencia +0,75 dB y objetivo
−19 LUFS. **D\*** aplica esa cadena a B*. **E** analiza A a 24 kHz con WORLD y
eleva a 1,1 el cociente entre F₀ y su mediana antes de multiplicarlo por la mediana.
Se conservan la envolvente y aperiodicidad estimadas. Así se ensaya la expansión
del rango con resíntesis completa. B* y D* son aproximaciones editoriales.
Las condiciones con instrucciones nativas quedaron sin ejecutar por capacidad del motor.

| Turno | Función | Voz | Duración A / B* en s | Qué revisar |
|---|---|---|---:|---|
| AR001 primera, 20 | Confirmación breve | Sharvard 1 | 1,07 / 1,27 | Acento afirmativo y energía de cierre |
| AR001 primera, 10 | Respuesta | Daniela | 9,96 / 10,31 | Retardo sináptico y número de página |
| AR002 teoría, 40 | Pregunta abierta | Daniela | 3,67 / 4,23 | Vocativo y número del teorema |
| AR002 teoría, 10 | Fórmula | Daniela | 7,34 / 7,88 | Índice y posición de la resta |
| AR002 calor, 26 | Analogía interrogativa | Daniela | 4,59 / 5,55 | Ciclo y conexión |
| AR003, 3 | Explicación extensa | Sharvard 1 | 45,22 / 47,84 | Dependencias, pausas, nombre de Turing |

| Condición | Audio total s | Generación o DSP s | CPU local s | Máx. RSS MiB | LUFS medios | Ediciones / 201 | Coseno medio con A |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 71,86 | existente | — | — | −15,28 | 26 | 1,000 |
| B* | 77,08 | 44,49 | 0,19 | 313 | −15,26 | 23 | 0,916 |
| C | 71,86 | 1,80 | 2,59 | 324 | −19,00 | 24 | 0,917 |
| D* | 77,08 | 1,91 adicionales a B* | 2,77 | 348 | −19,00 | 25 | 0,860 |
| E | 71,86 | 5,56 | 5,45 | 370 | −17,85 | 26 | 0,927 |

Los tiempos de pared excluyen el análisis posterior. La primera confirmación B*
se recuperó de caché. CPU y pico RSS acumulado corresponden al proceso Python del
estudio y excluyen los servicios externos. Los LUFS se promedian por turno antes
del ajuste A/B. El [CSV](voice-lab/podcast_metrics.csv) incluye F₀ P5, P50 y P95,
medianas F1–F3, RMS, fracción de intervalos bajo −45 dBFS, pico 4×, tiempos y recursos.
Un pico interpolado próximo a 0 dBFS invita a inspeccionar el margen. La fracción
silenciosa también incluye oclusiones y colas.

El recuento de ediciones usa distancia de Levenshtein por palabra sobre la locución
original con minúsculas y sin tildes ni signos. La equivalencia de cifras y palabras
queda sin resolver. La pequeña diferencia entre A y B* puede incluir efectos del
reconocedor. D* presenta el coseno medio más bajo y en la pregunta abierta el ASR
deformó la mención del teorema. Evita aplicar esta cadena a toda la serie sin revisar
la dicción. La identidad estimada por ECAPA depende también del canal y duración.
El corpus tiene solo dos voces y seis turnos. No hay votos humanos en los resultados.

### Pronunciación y escucha

Se ensayaron dos lecturas de cada caso para Daniela (Speech Note) y Sofia (Kitten).
En ambas voces, desarrollar IA como «inteligencia artificial» dio cero ediciones en
la frase de control. El deletreo dejó tres con Daniela y una con Sofia. En la prueba
de «ciclo» el ASR escribió «sitio» en las dos frases de Daniela y recuperó «ciclo»
en las dos de Sofia. En la fórmula, el desarrollo de la neurona y el instante mejoró
la lectura automática de Sofia, con grafías numéricas distintas. Con Daniela aún
hay confusiones. El motor genérico dejaba caracteres de `N₂(t−1)` sin resolver.
Revisa la copia sugerida y compara con una paráfrasis si el objetivo es explicar
el significado. Ninguna sugerencia reemplaza la escritura de pantalla.

Para la escucha, fija el volumen de monitor, conserva una referencia conocida del
personaje y presenta las tomas con el orden oculto. El formulario pide cinco juicios
independientes de 1 a 5. Se admiten empates. Reúne varios oyentes, equilibra el orden
y compara diferencias por turno antes de generalizar. Los rótulos A/B del reproductor
en modo oculto son posiciones de presentación. La evaluación humana de naturalidad,
inteligibilidad, expresividad, identidad y ausencia de artefactos sigue pendiente.
Véanse las [notas](voice-lab/voz.pdf) y [UIT-T P.800](https://www.itu.int/rec/T-REC-P.800/en).

## Material reproducible y pruebas

Ejecuta los cuadernos desde su carpeta con el kernel de la misma `.venv`. La vocal
se genera localmente. El material docente no requiere acceder a los podcasts.
Para compilar las notas se usaron pdfLaTeX, Babel español, Latin Modern, TikZ,
tcolorbox, microtype, hyperref y latexmk.

```bash
mkdir -p .runtime/voice-lab/tex
latexmk -pdf -halt-on-error -outdir=.runtime/voice-lab/tex docs/voice-lab/voz.tex
make lint
make test
```

El [manifiesto](voice-lab/manifest.json) relaciona ambos cuadernos con
[control.py](voice-lab/control.py). El [reporte de verificación](voice-lab/verification.json)
conserva entorno, huellas, salida y tiempos de dos pasadas con kernel nuevo. El primer
cuaderno tiene 6 celdas Markdown y 5 de código, el segundo 7 y 6. Se comprobó el control
de 179,60 Hz y 1,000 s, los tiempos de SRT y las seis filas por condición. Se inspeccionaron
las seis páginas, diagramas y enlaces del PDF. El ensayo de arranque usó un puerto local
independiente y terminó con el cierre del proceso. Las pruebas cubren la conservación
del original, caché, selección y restauración, perfil portable, escucha con datos
sintéticos, SRT, ZIP, MP4 decodificado y el flujo previo de Studio.
