---
title: Alzheimer voice demo
sdk: docker
app_port: 7860
---

# Demo: detección de Alzheimer por voz (prototipo de investigación)

Web app de demo de la tesina de Licenciatura en Ciencias de la Computación. Recibe un audio (archivo o micrófono) de
la lectura del primer párrafo del Quijote y devuelve la predicción AD vs HC del modelo E1 audio-only
(XLS-R-1B congelado + cabeza chica), definido en
[`alzhaimer-detector`](https://github.com/lucianomasuelli/alzhaimer-detector).

> **No es una herramienta diagnóstica.** Está entrenado con ~270 sujetos, una sola tarea y condiciones de grabación
> fijas. Ver "Limitaciones".

## Arquitectura

```
inference/   pipeline testeable sin FastAPI: audio.py (ffmpeg→mono 16 kHz), encoder.py (XLS-R + media/std por capa),
             head.py (cabeza vendoreada), predictor.py (Predictor), profile.py (calidad y perfil de lectura), registry.py,
             config.py (ModelSpec)
app/         FastAPI: GET /health, POST /predict, frontend estático (HTML/JS plano)
scripts/     check_parity, check_head_vs_research, benchmark, audio_durations, export_head
tests/       pytest (sin red: encoder XLS-R aleatorio diminuto)
```

Pipeline (replica `modules/preprocess/extract_pooled_features.py`): bytes → soundfile (wav/mp3/flac/ogg) o ffmpeg (webm/m4a) → promedio de
canales → `librosa.resample` a 16 kHz → `Wav2Vec2FeatureExtractor` → XLS-R fp32, `output_hidden_states` →
media y desvío poblacional por capa `(49, 2, 1280)` → cabeza (z-score con `mu/sd` del checkpoint, suma ponderada
de capas, MLP) → `sigmoid` = P(AD). Audio completo en una pasada (sin chunking). Los audios nunca se escriben a disco.

## Calidad de la grabación y perfil de lectura

`inference/profile.py` mide la señal con las definiciones del estudio A1 de la tesina y `/predict` lo devuelve en
`analysis`. Es independiente del modelo y no explica su puntaje.

- `quality`: voz detectada, duración, SNR, ruido, nivel, saturación y formato. Los límites son percentiles del corpus
  (AD y HC juntos): 5 o 95 según el lado, y 99 para la saturación. Por construcción, el 18.6% de las grabaciones del
  propio corpus recibe algún aviso. Un aviso no bloquea el resultado. La lectura incompleta solo se sospecha por la
  duración, porque no hay transcripción.
- `profile`: duración, tiempo de habla y pausas, comparados con los percentiles de HC (n=195) y AD (n=74), sin ajustar
  por edad. Es `null` si no se detecta voz.

```bash
python scripts/build_reference.py features.csv           # regenera inference/reference_ivanova.json (solo agregados)
python scripts/check_profile_vs_research.py RUTA_REPO     # misma medición que channel_timing_control.py (rama mendieta)
```

## Uso local

```bash
pip install -r requirements-dev.txt     # requiere ffmpeg en el sistema
pytest                                  # sin red
uvicorn app.main:app --port 7860        # descarga XLS-R-1B (~4 GB) la primera vez
curl -F file=@lectura.wav localhost:7860/predict
```

Sin checkpoint, la cabeza tiene **pesos aleatorios** (`"stub": true` en la respuesta y banner en la UI).
Con checkpoint: `MODEL_REPO=usuario/alzheimer-head` (repo del HF Hub con `head.pth` + `config.json`,
`MODEL_REVISION` para fijar el commit) o `MODEL_CONFIG=config.json MODEL_HEAD=head.pth` locales.
Otras variables: `MAX_UPLOAD_MB` (25), `ENCODER_PATH` (encoder local de `scripts/bake_encoder.py`), `TRUNCATE_ENCODER` (ver abajo).

### Encoder recortado (opcional)

E1-audio-early solo usa las capas [0, 16) de XLS-R. Con `TRUNCATE_ENCODER=1` (o `"truncate_encoder": true`
en `config.json`) se cargan solo las 16 primeras capas transformer: las capas que usa la cabeza son idénticas
(`tests/test_truncation.py` lo verifica con igualdad exacta) y el encoder pasa de ~4 GB a ~1.3 GB de RAM, con
~3x menos tiempo. Por defecto se usa el encoder completo. `/health` informa `encoder_layers` (`null` = completo).
Verificación con el modelo real: `scripts/check_parity.py AUDIO REF.pt --truncate 16`.

## Exportar el checkpoint

```bash
python scripts/export_head.py logs/.../model_fold_0.pth out/ --head-dim 128 --dropout 0.4 --threshold 0.5
huggingface-cli upload usuario/alzheimer-head out/ .
```

El `state_dict` incluye los buffers `mu/sd` (estandarización del train), así que no hace falta ningún otro artefacto.
`config.json` es un `ModelSpec`: debe coincidir con la config de entrenamiento (`head_dim`, `dropout`,
`layer_range`, `pool_stats`) y fija umbral y duración máxima.

## Paridad con el pipeline de entrenamiento

Correr en el cluster, donde están `dataset/` y los embeddings, con las mismas versiones de torch/transformers/librosa:

```bash
python scripts/check_parity.py dataset/Ivanova/train/audio/AD/<uid>.wav \
    dataset/Ivanova/train/text/AD/<uid>_pooledaudio_audioxlsr1b.pt
python scripts/check_head_vs_research.py /ruta/a/alzhaimer-detector   # cabeza vendoreada == original
python scripts/audio_durations.py dataset/Ivanova/train/audio --csv durations.csv   # fijar max_duration_s
```

Resultados en el cluster (`out_e1_early/REPORT.md`): WAV en GPU idéntico bit a bit; en CPU difiere ~5e-3 en el
embedding (la extracción usó la GPU, probablemente con TF32), con un efecto ~1e-6 en P(AD). Los MP3 se leen con
soundfile (libsndfile), igual que `librosa.load`; ffmpeg se usa solo para webm/m4a. `requirements.txt` fija las
versiones del entorno de entrenamiento.

## Benchmark

```bash
python scripts/benchmark.py --durations 10 30 60 --repeats 3     # modelo real; --tiny = smoke test
```

### Comparación de costo de inferencia

`scripts/compare_inference.py` mide, sobre los mismos audios y en subprocesos separados, E1-fusion
(XLS-R + Whisper turbo + DistilmBERT), E1-audio, E1-audio-early y E1-audio-early recortado: latencia por etapa,
RTF (tiempo de proceso / duración del audio), memoria pico, parámetros y tiempo de carga. Escribe `summary.md`
y `per_file.csv`. Smoke test: `python scripts/compare_inference.py --tiny --out /tmp/ci`.

## Deploy en Google Cloud Run (recomendado)

Escala a cero: sin visitas no se paga cómputo. La imagen incluye el encoder recortado y la cabeza, así que el
arranque no descarga nada de Hugging Face.

1. Crear un proyecto en Google Cloud con facturación activa e instalar `gcloud` (`gcloud auth login`).
2. Copiar la cabeza exportada a `out_e1_early/head.pth` (no está en git).
3. `scripts/deploy_cloudrun.sh ID_PROYECTO`. Al terminar imprime la URL pública. Para actualizar, volver a correrlo.
4. `URL/health` debe responder `"stub": false` y `"encoder_layers": 16`.

- **Recursos:** 4 vCPU y 8 GiB. Medido con 4 hilos y pesos aleatorios del tamaño real (solo el encoder): 40 s de
  audio tardan ~5 s y llegan a 3.1 GiB; 220 s tardan ~46 s y llegan a 7.1 GiB.
- **Arranque en frío:** la primera visita tras un rato sin uso espera a que cargue el modelo.
- **Costo:** el cómputo de una demo entra en la capa gratuita mensual; la imagen (más de 0.5 GB) paga
  almacenamiento en Artifact Registry. `--max-instances 1` acota el gasto; conviene crear además una alerta de presupuesto.
- **Baja:** borrar el servicio de Cloud Run y el repositorio de Artifact Registry, o el proyecto entero.

## Deploy en Hugging Face Spaces (Docker, CPU)

Desde 2026, crear un Space Docker en CPU Basic requiere suscripción PRO.

1. Crear un Space (SDK: Docker) y agregarlo como remoto: `git remote add space https://huggingface.co/spaces/USUARIO/NOMBRE`.
2. Settings → Variables: `MODEL_REPO`, `MODEL_REVISION` (y `HF_TOKEN` como secret si el repo del modelo es privado).
   El `config.json` de ese repo debe tener `truncate_encoder: true`: la imagen solo trae las 16 primeras capas.
3. `git push space main`. El puerto es 7860 (ya configurado en el front-matter y el Dockerfile).

## Limitaciones

- Entrenado solo con la lectura del primer párrafo del Quijote (Ivanova, español europeo); el texto exacto
  mostrado en la UI (`app/static/index.html`) debe confirmarse con el del dataset.
- El modelo puede apoyarse en condiciones de grabación (canales, duración; las mejores capas son las tempranas): audios
  de micrófono de navegador (webm/opus) están fuera de distribución y la salida puede carecer de valor.
- Umbral calibrado con ~32 sujetos de validación; la probabilidad no está calibrada y no es un riesgo clínico.

## Extensibilidad (no implementada)

`ModelSpec` + `registry.get_predictor` permiten sumar modelos por config; solo se mantiene uno en memoria
(cada encoder grande ocupa varios GB). No hay selector en la UI.
