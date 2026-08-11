# Generación secuencial de intervenciones pendientes

La acción **Generar pendientes** toma una instantánea del lifecycle derivado del diálogo y procesa,
en el orden visible, sólo las intervenciones `DRAFT` y `DIRTY`. El resumen previo muestra las
cantidades `READY`, `DRAFT`, `DIRTY`, `HUMAN`, `ERROR` y `MISSING`; mostrarlo no ejecuta síntesis.

| Estado inicial | Conducta |
|---|---|
| `DRAFT` | Generar con la configuración efectiva actual. |
| `DIRTY` | Regenerar conservando la toma anterior hasta confirmar el nuevo artefacto. |
| `READY` | Omitir; nunca se fuerza una regeneración global. |
| `HUMAN` | Omitir; una grabación humana no entra al pipeline TTS. |
| `ERROR` | Omitir; el retry sigue siendo una acción explícita por intervención. |
| `MISSING` | Omitir; la referencia o provenance existente requiere revisión manual. |

## Ejecución

El servicio `generate_pending_utterances` recorre IDs estables de uno en uno. No crea threads,
procesos ni tareas asíncronas: espera el resultado completo de una intervención antes de empezar
la siguiente. Cada elemento delega a `generate_utterance`, por lo que conserva sin duplicación la
resolución de configuración directa o `VoiceProfile`, el `ProviderRegistry`, la pronunciación, la
normalización, la synthesis identity, el caché y la provenance existentes.

Una identidad presente en el caché se materializa como un WAV propio del proyecto sin llamar al
proveedor. No hay retries automáticos, fallback entre proveedores ni selección automática de voz.
Una configuración incompleta queda como fallo estructurado del elemento y no bloquea las demás.

La UI muestra intervención actual, speaker y resultado —generada, reutilizada desde caché o
fallida—. El resultado tipado separa procesadas, generadas, hits de caché y fallidas, además de los
estados omitidos. Cada intento se guarda mediante la misma persistencia normal del proyecto antes
de avanzar. Si el proceso se interrumpe externamente, las intervenciones ya confirmadas continúan
`READY`; el siguiente click vuelve a derivar el lifecycle y selecciona sólo las restantes.

Los eventos técnicos `batch_start`, `utterance_start`, `utterance_success`,
`utterance_cache_hit`, `utterance_failure` y `batch_end` identifican utterance, speaker y proveedor
cuando corresponde, pero no registran el texto del diálogo.
