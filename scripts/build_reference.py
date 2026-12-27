"""Genera inference/reference_ivanova.json: percentiles por grupo de las medidas del estudio A1.

Uso: python scripts/build_reference.py features.csv
features.csv = results/validity_channel_timing/features.csv de alzhaimer-detector (rama mendieta).
Solo se guardan percentiles agregados (5 a 95), nunca filas por sujeto.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "inference" / "reference_ivanova.json"
GRID = list(range(5, 100, 5))


def main(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["y"]) for r in rows])
    col = lambda c: np.array([float(r[c]) for r in rows])
    m = {k: col(f"timing_{k}") for k in ("active_duration_s", "speech_time_s", "pause_mean_s", "pause_max_s", "pause_ratio")}
    m["n_pauses"] = np.round(col("timing_pauses_per_s") * m["active_duration_s"])
    q = {k: col(c) for k, c in (("total_duration_s", "timing_total_duration_s"), ("snr_db", "chan_snr_db"),
                                ("noise_floor_db", "chan_noise_floor_db"), ("speech_level_db", "chan_speech_level_db"),
                                ("clip_frac", "chan_clip_frac"))}
    # Limites sobre los dos grupos juntos, un solo lado. Saturacion: P99, porque el P95 es casi 0.
    lim = {"total_duration_s_min": np.percentile(q["total_duration_s"], 5), "snr_db_min": np.percentile(q["snr_db"], 5),
           "noise_floor_db_max": np.percentile(q["noise_floor_db"], 95),
           "speech_level_db_min": np.percentile(q["speech_level_db"], 5), "clip_frac_max": np.percentile(q["clip_frac"], 99)}
    bad = np.any([q[k.rsplit("_", 1)[0]] < v if k.endswith("min") else q[k.rsplit("_", 1)[0]] > v for k, v in lim.items()], axis=0)
    ref = {"source": "Corpus Ivanova, estudio A1 (alzhaimer-detector, rama mendieta, results/validity_channel_timing/features.csv)",
           "n": {"HC": int((y == 0).sum()), "AD": int((y == 1).sum())}, "grid": GRID,
           "metrics": {k: {g: [round(float(v), 4) for v in np.percentile(x[y == c], GRID)] for g, c in (("HC", 0), ("AD", 1))}
                       for k, x in m.items()},
           "quality_limits": {k: round(float(v), 6) for k, v in lim.items()}}
    OUT.write_text(json.dumps(ref, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(ref["quality_limits"], indent=1))
    print(f"Grabaciones del corpus con algun aviso: {bad.mean():.1%} (AD {bad[y == 1].mean():.1%}, HC {bad[y == 0].mean():.1%})")


if __name__ == "__main__":
    main(sys.argv[1])
