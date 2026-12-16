# Arquitectura de proveedores TTS

Dialogue Studio selecciona motores de síntesis mediante un contrato común. La UI y la
orquestación trabajan con IDs, estados, capacidades, solicitudes y resultados; no conocen el
comando Flatpak de Speech Note ni el protocolo HTTP/worker de Qwen.

```text
UI / service.py
      │
      ▼
ProviderRegistry → TTSProvider
                      ├── SpeechNoteProvider → speechnote.py → CLI Flatpak
                      ├── QwenProvider       → qwen_client.py → servicio → worker aislado
                      └── KittenProvider     → kitten_client.py → servicio ONNX CPU
```

Las grabaciones humanas siguen siendo una fuente de audio independiente. No implementan
`TTSProvider` y nunca atraviesan esta ruta de síntesis.

## Contrato común

`dialogue_studio/tts/base.py` define tipos pequeños e inmutables:

- `ProviderStatus`: disponibilidad, estado estructurado, mensaje, versión y modelo activo;
- `ProviderCapabilities`: controles que Dialogue Studio realmente puede ejercer;
- `TTSModelInfo`, `TTSVoiceInfo` y `TTSLanguageInfo`: catálogos sin metadatos inventados;
- `SynthesisRequest`: texto, salida y parámetros TTS explícitos;
- `SynthesisResult`: éxito o fallo con código común y, cuando existe, código interno conservado;
- `TTSProvider`: `Protocol` que reúne consulta, catálogo y síntesis.

Los estados comunes distinguen `AVAILABLE`, `NOT_INSTALLED`, `NOT_RUNNING`, `BUSY`,
`MISCONFIGURED`, `UNAVAILABLE` y `ERROR`. La UI no interpreta texto de errores para decidir el
estado. Un fallo de síntesis viaja como `SynthesisResult`; el servicio lo expone como
`ProviderSynthesisError` sin perder sus campos.

`SamplingOptions` contiene únicamente los parámetros numéricos admitidos por la integración
actual. Las opciones desconocidas se rechazan. Del mismo modo, pedir velocidad, voz, idioma,
instrucción, CPU u otro control que el proveedor no anuncie produce
`UNSUPPORTED_CAPABILITY` antes de invocar el backend.

## Capacidades reales

| Capacidad | Speech Note 4.8.4 | Qwen 0.6B CustomVoice | KittenTTS 2 nano |
|---|---:|---:|---:|
| Síntesis | sí | sí | sí |
| Selección de modelo | sí | no; variante fija | sí; solo nano instalado |
| Catálogo/selección de voz separado | no | sí | sí; catálogo español dinámico |
| Selección de idioma | no | sí | español fijo en esta UI |
| Velocidad | no | no | sí |
| Seed y sampling | no | sí | no |
| Instrucciones | no | no en la variante 0.6B | no |
| VoiceDesign / clonación | no | no | no |
| Requiere GPU normalmente | no | sí | no |
| CPU de emergencia controlada | no | sí | CPU como modo normal |

Speech Note llama “modelos TTS” a las selecciones que la aplicación puede listar y activar al
sintetizar. Su CLI no ofrece un catálogo separado y fiable de voces; por eso
`voice_selection=False`. `SpeechNoteProvider` delega íntegramente el subprocess, timeout,
selección, validación WAV y limpieza en `speechnote.py`.

Las capacidades Qwen se consultan al servicio cuando está disponible y usan el fallback verificado
de la variante instalada cuando se trabaja con una dependencia inyectada. `QwenProvider` no
importa Torch, no carga pesos y no altera el preflight ni las políticas CPU/GPU.

KittenTTS usa `kittenml 0.9.8` con ONNX en un entorno aislado. Su catálogo español procede de
`available_voices["es"]`, el servicio no descarga modelos al arrancar y el control de velocidad
envía el parámetro real `speed`. El audio nativo es 24 kHz; la normalización a 48 kHz pertenece
al pipeline compartido. Véase [KITTENTTS.md](KITTENTTS.md).

## Registro y selección

`ProviderRegistry` es explícito y conserva orden. `create_provider_registry()` registra primero
`speechnote` —el proveedor local recomendado—, después `qwen` y `kitten`. No hay autodiscovery ni entry
points.

Los proyectos conservan la selección explícita del usuario. El servicio obtiene exactamente el ID
configurado y llama a ese proveedor; si falta o falla, informa el error. Nunca cambia a otro motor
como fallback silencioso.

El esquema actual es la versión 4. Los IDs integrados son `speechnote`, `qwen` y `kitten`, y los
proyectos antiguos sin bloque `tts` continúan resolviéndose como Speech Note. La persistencia
acepta además cualquier ID estable con formato `^[a-z][a-z0-9_-]*$`; un ID aún no registrado se
conserva y se muestra como no disponible, pero falla cerrado al intentar sintetizar.

## UI basada en capacidades

Los selectores generales de proveedor, modelo/voz, idioma, instrucción y sampling se construyen a
partir de `ProviderDiagnostic` y `ProviderCapabilities`. Registrar un proveedor con una voz y un
idioma hace aparecer esos controles sin añadir una rama por nombre en la UI principal.

Hay tres superficies deliberadamente específicas:

- el panel de seguridad, ciclo de vida y diagnóstico GPU de Qwen;
- la galería comparativa Qwen y el botón para abrir Speech Note.
- el estado, inicio seguro, modelo y catálogo dinámico de KittenTTS.

Son operaciones propias de esos backends, no decisiones generales de síntesis.

## Añadir un proveedor

1. Implementa `TTSProvider` en `dialogue_studio/tts/` con un `provider_id` estable.
2. Traduce el backend a `ProviderStatus`, `ProviderCapabilities`, catálogos y `SynthesisResult`.
3. Valida `SynthesisRequest` con `validate_request_capabilities()` antes de tocar el backend.
4. Registra la instancia de forma explícita en `create_provider_registry()`.
5. Añade tests de estados, capacidades, catálogo, éxito, errores y controles no soportados.
6. Si necesita una operación realmente exclusiva —no un control TTS común— añade una sección UI
   pequeña y aislada.

Un proveedor que use los campos comunes puede registrarse sin cambiar el flujo editorial.
KittenTTS requirió añadir el modelo y la velocidad a `SpeakerTTSConfig` y su override porque
ambos valores forman parte de la identidad de una síntesis; los campos son opcionales para
conservar intactos los proyectos anteriores.

## Pruebas

La suite normal usa adapters y clientes falsos; no abre Speech Note ni carga el modelo Qwen. Los
tests cubren el protocolo, el registro, traducciones de ambos adapters, rechazo por capacidades,
selección sin fallback, bypass humano, compatibilidad del esquema, KittenTTS y UI con un tercer
proveedor simulado.

La prueba manual de Speech Note debe construir el registro, obtener `speechnote` y enviar un
`SynthesisRequest` a una ruta controlada. Qwen real se valida por separado sólo cuando se dispone
del entorno/GPU apropiado.
