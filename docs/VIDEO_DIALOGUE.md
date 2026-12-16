# Del WAV a un video para OBS

En una intervención, **Estudiante** es el hablante del guion. **Sofia** es la voz que KittenTTS
usa para leerlo. La aplicación guarda el WAV de esa lectura. A partir de sus muestras puede
dibujar la amplitud del sonido y exportar un MP4 con el nombre del personaje.

## Paso 1 — Crear la voz

1. Ejecuta `make run` y abre un proyecto nuevo en `http://127.0.0.1:8510/`.
2. En **Hablantes**, pon **Estudiante** como nombre, elige **KittenTTS** y selecciona
   **kitten-tts-2-nano** y **Sofia** en español.
3. En **Intervenciones**, escribe «¿Qué significa la exposición al riesgo?» y pulsa
   **Generar audio**. Si ya tienes un archivo de audio, puedes importarlo mediante **Grabación humana**.

KittenTTS nano entrega WAV PCM mono a **24 kHz**. Dialogue Studio guarda el original y prepara
una copia mono a **48 kHz** para la mezcla y el video. Ambas conservan la duración de la toma.

## Paso 2 — Revisar la voz

Abre **Escuchar** y reproduce la intervención. **Aprobar WAV** registra el hash de la toma
revisada. **Descargar WAV** guarda el segmento normalizado. Si necesitas otra lectura, usa
**Regenerar audio** y vuelve a revisarla. La tarjeta marca **Video desactualizado** cuando el
MP4 guardado pertenece a una versión anterior del WAV y conserva dicho archivo.

## Paso 3 — Crear opcionalmente el video de esa intervención

1. Pulsa **Generar video de esta intervención**. El botón se habilita cuando la tarjeta tiene
   un WAV válido y FFmpeg está disponible.
2. En **Estilo de visualización**, elige un estilo o hereda el perfil visual del hablante.
   También puedes ajustar el color, la altura máxima de amplitud, el nombre y el subtítulo.
   En **Presentación en video**, cada hablante puede tener su propio color, tamaño y posición.
   Los ajustes generales de resolución, FPS, opacidad y escala están en **Video del diálogo**.
3. Pulsa **Previsualizar onda del WAV**. El reproductor visual muestra hasta tres segundos de
   la toma seleccionada. La comparación sintética de la sección general usa una señal de
   demostración común y está identificada como tal.
4. Pulsa **Generar MP4** o **Generar WebM transparente**. Reproduce el resultado y usa el botón
   de descarga del formato elegido. La ficha de cada exportación guarda el hash del WAV y de
   los ajustes de imagen. Al cambiar el estilo puedes generar otra versión con la misma toma.

El fondo oscuro generado sirve para exportar. **Fondo personalizado (opcional)** admite PNG,
JPEG o clips MP4, MOV, MKV y WebM. Los clips se validan y se copian localmente al proyecto. Su
audio queda fuera de la mezcla. El video de fondo se puede ajustar o recortar, y repetir o
detener en su último fotograma cuando resulta corto.

## Unir un diálogo y abrirlo en OBS

Cuando todos los WAV estén listos, **Construir diálogo** produce el maestro con las pausas en
silencio. **Exportar subtítulos SRT** usa los mismos límites de muestras. Si necesitas la
composición audiovisual convencional, pulsa **Generar video del diálogo** y **Descargar MP4**.
El montaje hace cortes directos entre intervenciones. Las pausas tienen fondo sólido y sin onda
activa. El MP4 contiene solo una pista de audio, codificada a partir del maestro.

En OBS 27.2.3 puedes añadir el MP4 como **Fuente multimedia**, marcar **Archivo local** y
elegir el video. Audio, imagen y subtítulos incrustados avanzan juntos al buscar en la fuente.
El SRT independiente permite reutilizar el texto y sus tiempos en otros reproductores o editores.

## Exportar una superposición transparente para OBS

1. En **Video del diálogo**, cambia **Tipo de fondo** a **Transparente**. Para exportar únicamente
   la onda, deja **Mostrar onda animada** activo y desactiva los nombres y subtítulos. Si una
   intervención tiene su propia configuración de visibilidad, revísala en su tarjeta.
2. Ajusta la posición, tamaño y opacidad de los elementos que vas a mostrar. El nombre y los
   subtítulos usan el mismo color que la onda. Un color específico de la intervención tiene
   prioridad sobre el del hablante. El contorno oscuro ayuda a leer sobre fondos claros.
   **Añadir una caja oscura detrás del texto en el WebM** permite activar un respaldo opcional.
3. En **Vista previa del fondo transparente**, elige una intervención, pulsa **Previsualizar
   transparencia** y reproduce el clip. Puedes mirar la onda sobre **Cuadros grises** o cambiar a
   **Color de prueba**. Estos fondos se aplican al reproductor durante la vista previa.
4. Para incluir la narración, activa **Incluir audio en el WebM** y pulsa **Construir diálogo**.
   Para una superposición visual, desactiva esa casilla. En ese modo, los WAV individuales
   determinan las ondas, los tiempos de los subtítulos y las pausas.
5. Pulsa **Generar WebM transparente del diálogo** y **Descargar WebM transparente para OBS**.
   Para una sola intervención usa **Generar WebM transparente** en su tarjeta de video. El
   archivo usa VP9 con alfa y, si está activado, Opus. **Descargar MP4** sirve para el montaje
   convencional y usa el color sólido elegido cuando el tipo de fondo está en **Transparente**.
6. En OBS, añade una **Fuente multimedia**, marca **Archivo local** y selecciona el WebM.
   Coloca la fuente por encima de tu fondo en **Fuentes** para ver la composición.

La exportación trabaja directamente con los WAV guardados. El texto y los tiempos del SRT son los
mismos al elegir MP4 o WebM. La línea de tiempo del video usa los mismos límites de muestras y
redondea los cortes al fotograma correspondiente.

### Comprobación en OBS Studio 27.2.3

Se decodificó el plano alfa con `libvpx-vp9` antes de llevar el WebM a OBS. En una copia aislada de
`LABORATORIO_OBS_27`, el mismo archivo dejó ver un fondo rojo con la onda azul del Profesor y un
fondo azul con la onda naranja de la Estudiante. El diálogo también contiene las barras verdes
del Narrador. El fondo conserva su color a través de las regiones transparentes y el contorno
del texto sigue visible en la composición.

![WebM transparente sobre fondo rojo en OBS 27.2.3](images/video-dialogue/obs-webm-fondo-rojo.png)

![WebM transparente sobre fondo azul en OBS 27.2.3](images/video-dialogue/obs-webm-fondo-azul.png)

La prueba desde Streamlit importó dos WAV locales. El Profesor usó una onda continua azul y la
Estudiante, barras naranjas. Desde la aplicación se previsualizó el video sobre cuadros y sobre
un color de prueba, se reprodujo el resultado y se descargaron el MP4 y los dos WebM. Ambos WebM
conservan alfa en sus 173 fotogramas y la pausa queda completamente transparente. La versión
con Opus conserva las 276 480 muestras del maestro y la versión visual contiene una sola pista
VP9. El WebM descargado con audio se añadió como Fuente multimedia a
`06_WebM_Desde_Dialogue_Studio` en `LABORATORIO_OBS_27`.

![Escena de laboratorio con el WebM descargado en Streamlit](images/video-dialogue/obs-webm-desde-streamlit.png)

Se exportaron y decodificaron los siete estilos con alfa. Cada estilo deja la onda transparente
cuando sus muestras son cero. Una comparación del MP4 antes y después de aplicar el color a los
subtítulos comprobó que el audio decodificado, el número de fotogramas y el SRT son idénticos.

## Qué representa cada estilo

Una visualización de amplitud muestra cuánto se aleja la señal del silencio a lo largo del
tiempo. Un espectro respondería a otra pregunta: qué frecuencias contiene la voz.

| Estilo | Magnitud y dibujo |
| --- | --- |
| Puntos | Pico con su signo en cada bloque de 5 ms. Se ubica un punto por bloque muestreado en la ventana móvil. |
| Líneas | `showwaves:mode=line`. Cada trazo vertical une el eje con la amplitud de muestras del WAV en el tramo corriente. |
| Puntos conectados | Los mismos picos con signo, unidos mediante segmentos. |
| Líneas centradas | `showwaves:mode=cline`. Cada trazo se centra en el eje y su longitud sigue la amplitud de las muestras. |
| Barras | Pico absoluto por bloque de 5 ms, dibujado con barras apoyadas en un borde inferior. |
| Barras simétricas | Pico absoluto por bloque de 5 ms, reflejado a ambos lados del eje. |
| Onda continua | Envolvente de picos absolutos de 5 ms, unida y rellena a ambos lados del eje. |

Los estilos de picos usan una ventana móvil de 0,8 s. Cuando el tramo corriente solo contiene
residuos de reposo por debajo de 16 unidades PCM de 16 bits, la gráfica vuelve a su línea de
reposo. El audio conserva las muestras de origen antes de codificarse a AAC. Cerca de un corte,
el cambio visual se ajusta al fotograma más cercano sin acumular errores de redondeo.

## Comparación real de Sofia

La fuente para estos siete MP4 es el mismo WAV verificado de «¿Qué significa la exposición al
riesgo?», de **2,950 s** con **141 600 muestras a 48 kHz**. Se verificaron los siete archivos con
FFprobe y decodificación completa con FFmpeg. Cada uno contiene 89 fotogramas de **1920 × 1080
a 30 FPS** y **AAC mono a 48 kHz**. Su duración de contenedor es **2,967 s**. El audio decodificado
se correlacionó con el WAV original en la posición esperada (`r > 0,99999`).

| Estilo | Archivo MP4 | Audio real | Responde a amplitud | H.264 | AAC | yuv420p | Verificación visual |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Puntos | `01_puntos_animados_sofia.mp4` | Sí | Sí | Sí | Sí | Sí | 4 → 172 → 4 px |
| Líneas | `02_lineas_verticales_sofia.mp4` | Sí | Sí | Sí | Sí | Sí | 0 → 100 → 0 px |
| Puntos conectados | `03_puntos_conectados_sofia.mp4` | Sí | Sí | Sí | Sí | Sí | 0 → 158 → 0 px |
| Líneas centradas | `04_lineas_centradas_sofia.mp4` | Sí | Sí | Sí | Sí | Sí | 0 → 114 → 0 px |
| Barras | `05_barras_gruesas_sofia.mp4` | Sí | Sí | Sí | Sí | Sí | 0 → 170 → 0 px |
| Barras simétricas | `06_barras_simetricas_sofia.mp4` | Sí | Sí | Sí | Sí | Sí | 0 → 170 → 0 px |
| Onda continua | `07_onda_continua_sofia.mp4` | Sí | Sí | Sí | Sí | Sí | 0 → 190 → 0 px |

La última columna indica la altura visible de la onda al inicio (0,067 s), a mitad de la frase
(1,567 s) y cerca del final (2,900 s). Las barras gruesas y las simétricas tienen igual altura
en ese instante. Su disposición respecto del eje permite distinguirlas en el montaje.

![Comparación de los siete estilos en el mismo instante del WAV de Sofia](images/wave-styles/comparativa-sofia.png)

La escena educativa `05_Texto_A_Voz` usa la **onda continua**. Deja reconocer los grupos de
voz y los intervalos de poca amplitud sin tener que seguir cada punto. Empieza con el actor y el
diagrama. A los 4,500 s entran el audio, la onda y el subtítulo inferior. El WAV termina a los
7,450 s y el último fotograma conserva la envolvente completa como gráfico fijo de la toma.
La prueba en OBS usó una copia aislada del laboratorio. La composición queda en la colección
`LABORATORIO_OBS_27` y el desvanecimiento recomendado es de 450 ms. Las pruebas de audio en OBS
usaron el medidor de la fuente con PulseAudio separado.

Para repetir la comparación con el proyecto guardado de Sofia, pasa su carpeta a
`scripts/compare_sofia_wave_styles.py` con el Python de `.venv`. El comando crea una carpeta nueva
en `exports/visualizaciones/` con los siete clips, 21 fotogramas, el montaje y `verificacion.json`.

## Si no se habilita un botón

- **Falta el WAV vigente.** Revisa el estado de la intervención y genera o importa el audio.
- **Falta FFmpeg.** `make doctor` ayuda a localizar FFmpeg y FFprobe. La exportación usa `libx264`
  y el codificador AAC.
- **El fondo referido ya no existe.** Elige fondo sólido en esa intervención o importa otro.
- **La frase desborda el subtítulo.** Divide el texto en intervenciones más cortas o usa el SRT.
- **El ZIP se abre pero falta el fondo.** Marca **Incluir videos de fondo** al crear el ZIP si
  necesitas transportar los recursos. Las descargas del MP4 son independientes del ZIP.
