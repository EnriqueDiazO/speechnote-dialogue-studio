# Perfiles de voz

Los perfiles de voz separan la intención sonora de un personaje de la configuración TTS que la
ejecuta. Son datos portables del proyecto; no existe todavía una biblioteca global ni se interpreta
texto libre para elegir voces automáticamente.

| Concepto | Representa |
| --- | --- |
| `VoiceProfile` | Cómo debe sonar el personaje |
| `VoiceTraits` | Características abstractas deseadas |
| `VoiceBinding` | Proveedor, modelo/voz y controles concretos |
| `SynthesisRequest` | Una operación TTS para un texto y destino concretos |
| `SynthesisIdentity` | Identidad técnica del request para lifecycle, caché y provenance |

El flujo de síntesis es único:

```text
Speaker → VoiceProfile → VoiceResolver → VoiceBinding
        → SynthesisRequest → SynthesisIdentity → Cache / TTSProvider
```

No hay una ruta que invoque Speech Note o Qwen directamente desde un perfil.

## VoiceProfile y VoiceTraits

Cada `VoiceProfile` tiene un `profile_id` UUID estable, nombre editable, descripción, locale
preferido, tags, proveedores preferidos, traits y un binding explícito opcional. Renombrar el perfil
no cambia el ID ni sus asociaciones.

Los siete traits disponibles son `pace`, `pitch`, `warmth`, `energy`, `clarity`, `authority` y
`expressiveness`. Son objetivos abstractos, no parámetros del proveedor:

```text
0.0  mínimo
0.5  neutral
1.0  máximo
None sin preferencia
```

Todos los valores definidos deben ser finitos y estar en `[0.0, 1.0]`. No se traduce, por ejemplo,
`pace` a `speed` mediante una fórmula global. Con el resolver explícito de O4-A, cambiar traits sin
cambiar el binding tampoco cambia el audio efectivo.

## VoiceBinding

Un binding contiene exclusivamente configuración de voz reutilizable:

- `provider_id`, `model_id`, `voice_id` y `language`;
- `speed`, `pitch`, `emotion` e `instruction_text` cuando el proveedor los anuncia;
- el mismo `SamplingOptions` usado por los contratos TTS.

No contiene texto, destino, ID de intervención ni timestamps. La validación central consulta
`ProviderCapabilities` y, cuando están disponibles, los catálogos de modelos, voces e idiomas. Un
campo no soportado produce un error explícito: nunca se ignora ni activa otro proveedor. Speech Note
usa `model_id`; Qwen usa `voice_id`, idioma y sampling según sus capacidades actuales.

Un solo binding por perfil es deliberado en esta fase. Bindings por locale quedan pospuestos hasta
que exista una política de resolución concreta, evitando una jerarquía prematura.

## Resolver y resultado

`VoiceResolver` es un `Protocol` que recibe `VoiceProfile`, `ProviderRegistry` y un
`VoiceResolutionContext`, y devuelve `VoiceResolution`. El resultado conserva estado, profile ID,
binding, fuente, warnings y mensaje. Los estados distinguen resolución correcta, binding ausente,
proveedor desconocido, binding inválido y proveedor no disponible.

`ExplicitVoiceResolver` es la estrategia predeterminada: toma el binding explícito, lo valida y lo
devuelve. No aplica heurísticas ni fallback. Una consulta interactiva puede exigir disponibilidad;
el servicio de síntesis conserva la posibilidad de resolver la identidad con el proveedor offline
para reutilizar un artefacto vigente o un cache hit. Si finalmente necesita invocar el proveedor,
el error estructurado del adapter sigue siendo visible y jamás se cambia a otro motor.

Una estrategia futura puede implementar:

```python
class UserScriptVoiceResolver:
    def resolve(self, profile, registry, context=None) -> VoiceResolution:
        ...
```

Podrá producir un `VoiceBinding` sin modificar `SpeakerProfile`, `SynthesisIdentity`, `AudioCache`
ni `TTSProvider`. O4-A no define argumentos, formato, dependencias ni ejecución del script externo.

## Integración con hablantes y precedencia

`SpeakerProfile.voice_profile_id` es opcional. La asignación es explícita y los proyectos legacy
mantienen `None`, por lo que su configuración TTS directa sigue activa. La precedencia mínima es:

1. override TTS de la intervención;
2. binding resuelto del perfil asignado;
3. configuración directa del hablante cuando no hay perfil.

La configuración directa se conserva como respaldo mientras un perfil está asignado. La UI permite
volver a **Ninguno · configuración directa** sin perderla y muestra siempre el proveedor y
modelo/voz resueltos.

## Identidad, lifecycle y caché

Primero se resuelve el binding y después se construye el `SynthesisRequest`. Ni `profile_id`, ni el
nombre, ni los traits, ni la fuente del resolver entran en `SynthesisIdentity`. Por ello:

- renombrar o cambiar metadata abstracta con el mismo binding conserva la key y `READY`;
- cambiar un campo efectivo del binding cambia la key y deriva `DIRTY` con las reglas de O3;
- perfiles diferentes con el mismo binding y texto comparten key y caché;
- provenance sigue registrando proveedor, modelo, voz y parámetros concretos.

Las grabaciones humanas no se resuelven ni sintetizan. Asignar o editar un perfil del hablante no
reemplaza su archivo, no lo mete en la caché TTS y conserva el lifecycle `HUMAN`.

## Dirección en Voice Lab

El campo opcional `lab` conserva la actuación activa, un diccionario de lecturas y
las indicaciones, velocidad relativa, separación de frases y efectos editados para
cada estilo. Se usa en la vista de laboratorio. El audio vigente cambia al seleccionar
una variante o generar otra toma. La [guía de Voice Lab](VOICE_LAB.md) detalla la
exportación de perfiles y el intercambio con la receta de El Archivista.
