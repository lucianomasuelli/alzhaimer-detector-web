"""Verifica que inference/profile.py mide igual que modules/channel_timing_control.py (estudio A1).

Uso: python scripts/check_profile_vs_research.py RUTA_REPO [AUDIO ...]
RUTA_REPO: alzhaimer-detector en la rama mendieta (requiere pandas, seaborn y scikit-learn).
Sin audios usa señales sinteticas con pausas y ruido aleatorios.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import profile
from inference.audio import decode_audio


def synthetic(seed, sr=16000):
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(rng.integers(5, 40)):
        parts += [rng.normal(0, rng.uniform(.05, .3), int(sr * rng.uniform(.05, 2))), np.zeros(int(sr * rng.uniform(.05, 2)))]
    y = np.concatenate(parts)
    return (y + rng.normal(0, 10 ** rng.uniform(-4, -1.5), len(y))).astype(np.float32)


def main(repo, audios):
    sys.path.insert(0, str(Path(repo) / "modules"))
    import channel_timing_control as a1
    waves = [(p, decode_audio(Path(p).read_bytes())) for p in audios] or [(f"sintetico {s}", synthetic(s)) for s in range(30)]
    worst = 0.0
    for name, y in waves:
        db = profile.frame_db(y, 16000)
        mask = profile.speech_mask(db)
        rmask = a1.speech_mask(a1.frame_db(y, 16000))
        assert (mask == rmask).all(), f"{name}: segmentacion distinta"
        got, rec = profile.timing(mask)[0], profile.recording(y, db, mask)
        ref, cref = a1.timing_features(rmask), a1.channel_features(y, rmask, y, 16000)
        pairs = [(got[k], ref[f"timing_{k}"]) for k in got if k != "n_pauses"]
        pairs += [(got["n_pauses"], ref["timing_pauses_per_s"] * ref["timing_active_duration_s"]),
                  (rec["total_duration_s"], ref["timing_total_duration_s"])]
        pairs += [(rec[k], cref[f"chan_{k}"]) for k in ("noise_floor_db", "speech_level_db", "snr_db", "clip_frac")]
        worst = max(worst, max(abs(a - b) for a, b in pairs))
        assert worst < 1e-6, f"{name}: diferencia {worst}"
    print(f"OK {len(waves)} señales, diferencia maxima {worst:.1e}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
