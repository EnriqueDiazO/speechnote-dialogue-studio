# Importación de guiones de diálogo

Dialogue Studio puede convertir un guion de texto etiquetado por personaje en intervenciones
normales del proyecto. La importación detecta personajes y permite asociarlos con speakers; no
elige voces, no sintetiza y no guarda una copia del archivo original.

## Formato canónico

Cada etiqueta ocupa su propia línea, termina en `:` y va seguida por el texto de la intervención:

```text
# Introducción al perceptrón

PROFESOR:
Buenos días. Hoy estudiaremos redes neuronales.

ANA:
Profesor, tengo una pregunta.

PROFESOR:
Adelante.

ANA:
¿Por qué utilizamos una función de activación?
```

El título `# ...` es opcional y sólo aparece en la vista previa; nunca cambia automáticamente el
título del proyecto. También se permiten varias líneas iniciales `# ...`. Después de la primera
etiqueta, una línea que comience con `#` forma parte del texto hablado.

Las etiquetas pueden usar mayúsculas o minúsculas, Unicode, espacios, números, puntos, guiones y
apóstrofos. Ejemplos válidos:

```text
PROFESOR:
ESTUDIANTE 1:
DRA. MARTÍNEZ:
Dr. Rivera:
Narrador Principal:
```

Una línea que termina en `:` y cumple este patrón se interpreta siempre como una etiqueta. Para
evitar ambigüedad, no escribas una línea hablada aislada con forma de nombre y dos puntos finales.
Los dos puntos dentro de una frase normal no comienzan otro turno:

```text
PROFESOR:
La idea es la siguiente: primero definimos la función.
```

## Texto multilínea y párrafos

Todo lo situado después de una etiqueta y antes de la siguiente pertenece a una sola intervención.
Las líneas y párrafos interiores se conservan:

```text
PROFESOR:
Este resultado no afirma que podamos encontrar automáticamente la mejor red.

Afirma que existe una red capaz de aproximar la función
bajo determinadas hipótesis.

ANA:
Entonces es un teorema de existencia, no un algoritmo.
```

El texto admite UTF-8, matemáticas y puntuación normal, incluidos `θ`, `∑`, `P(A|B)`, `→`, comillas,
signos de interrogación, `$`, backticks y barras. Nada del guion se envía a un shell.

## Vista previa y mapping

El flujo de la UI es:

1. Pegar el texto en **Importar guion de diálogo**.
2. Pulsar **Preparar vista previa**.
3. Revisar título, personajes, número de intervenciones y los primeros turnos.
4. Asociar cada personaje con un speaker existente o elegir **Crear speaker nuevo**.
5. Confirmar **Importar N intervenciones**.

La vista previa no modifica el proyecto. El auto-match sólo compara nombres mediante trim,
`casefold` y normalización de espacios. Por ejemplo, `PROFESOR` coincide con `Profesor`, pero `ANA`
no coincide con `Andrea`. Si dos speakers tienen el mismo nombre normalizado, el resultado queda
sin asignar para que el usuario decida.

Todos los personajes deben estar resueltos antes de confirmar. Un speaker nuevo recibe el nombre
confirmado y la configuración directa predeterminada; su voz puede configurarse después con los
controles normales. Los speakers existentes conservan íntegramente su VoiceProfile o configuración
directa.

## Efecto de la importación

La operación agrega exactamente una `Utterance` por turno al final del diálogo. Conserva el orden,
usa UUID nuevos, guarda sólo el `speaker_id` resuelto y deja las intervenciones en `DRAFT`, sin
overrides ni audio. El título del guion y las etiquetas originales no se persisten como una segunda
fuente de verdad.

La importación se prepara y valida sobre una copia en memoria. Si falta un mapping, un speaker no
existe o falla la creación de cualquier turno, el proyecto original queda intacto. No reemplaza,
sincroniza ni actualiza importaciones anteriores.

Después de confirmar, las intervenciones usan sin cambios el pipeline normal:

```text
SpeakerProfile → VoiceProfile/direct config → SynthesisRequest
               → SynthesisIdentity → cache → TTSProvider
```

Por eso pueden editarse, reasignarse, borrarse, sintetizarse o cambiarse a grabación humana como
cualquier otra intervención. La procedencia “importado desde guion” no entra en la identity ni en
la caché.

## Errores de formato

La vista muestra número de línea y motivo para guiones vacíos, texto antes del primer personaje,
etiquetas inválidas, speakers sin texto o ausencia total de etiquetas. Ninguno de estos errores
crea intervenciones parciales.

## Plantilla breve para ChatGPT

```text
# <TÍTULO>

PROFESOR:
<intervención>

ANA:
<intervención>

PROFESOR:
<intervención>
```

Pide que cada etiqueta vaya sola en su línea y que todo el texto hablado aparezca debajo de ella.
