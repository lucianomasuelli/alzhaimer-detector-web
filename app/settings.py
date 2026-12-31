import os

MODEL_REPO = os.getenv("MODEL_REPO", "")            # repo HF con head.pth + config.json; vacio = stub
MODEL_REVISION = os.getenv("MODEL_REVISION", "main")
MODEL_CONFIG = os.getenv("MODEL_CONFIG", "")        # config.json local (opcional)
MODEL_HEAD = os.getenv("MODEL_HEAD", "")            # head.pth local (opcional)
ENCODER_PATH = os.getenv("ENCODER_PATH", "")        # encoder local (scripts/bake_encoder.py); vacio = HF Hub
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
TRUNCATE_ENCODER = os.getenv("TRUNCATE_ENCODER", "")   # "1"/"0" pisa truncate_encoder del config.json
