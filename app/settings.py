import os
from pathlib import Path

from dotenv import load_dotenv

# .env en la raiz del repo (opcional); las variables ya definidas en el entorno tienen prioridad
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

MODEL_REPO = os.getenv("MODEL_REPO", "")            # repo HF con head.pth + config.json; vacio = stub
MODEL_REVISION = os.getenv("MODEL_REVISION", "main")
MODEL_CONFIG = os.getenv("MODEL_CONFIG", "")        # config.json local (opcional)
MODEL_HEAD = os.getenv("MODEL_HEAD", "")            # head.pth local (opcional)
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
TRUNCATE_ENCODER = os.getenv("TRUNCATE_ENCODER", "")   # "1"/"0" pisa truncate_encoder del config.json
