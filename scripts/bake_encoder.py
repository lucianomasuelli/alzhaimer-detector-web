"""Guarda el encoder recortado (config + safetensors) para incluirlo en la imagen Docker.

    python scripts/bake_encoder.py out_e1_early/config.json /models/encoder
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference.config import ModelSpec          # noqa: E402
from inference.encoder import XlsrEncoder       # noqa: E402


def bake(spec: ModelSpec, out: str | Path) -> None:
    enc = XlsrEncoder.from_pretrained(spec.encoder_id, spec.encoder_layers(), spec.n_layers)
    enc.model.save_pretrained(out)
    enc.processor.save_pretrained(out)


if __name__ == "__main__":
    bake(ModelSpec.from_json(sys.argv[1]), sys.argv[2])
