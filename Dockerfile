FROM python:3.11-slim AS base

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Usuario sin privilegios (UID 1000: el que usa HF Spaces)
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Etapa aparte: descarga XLS-R completo (~4 GB) y guarda solo las capas que se usan (~1.3 GB).
# La descarga completa no queda en la imagen final.
FROM base AS encoder
COPY --chown=user inference ./inference
COPY --chown=user scripts/bake_encoder.py ./scripts/
COPY --chown=user out_e1_early/config.json ./model/
RUN python scripts/bake_encoder.py model/config.json /home/user/encoder

FROM base
COPY --chown=user --from=encoder /home/user/encoder ./model/encoder
# head.pth no esta en git. El comodin deja construir sin el (para usar MODEL_REPO); si faltan
# ambos, la app falla al iniciar en vez de responder con pesos aleatorios.
COPY --chown=user out_e1_early/config.json out_e1_early/head.pt[h] ./model/
COPY --chown=user inference ./inference
COPY --chown=user app ./app
ENV MODEL_CONFIG=model/config.json MODEL_HEAD=model/head.pth ENCODER_PATH=model/encoder

EXPOSE 7860
# Cloud Run define PORT; en otros entornos, 7860
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
