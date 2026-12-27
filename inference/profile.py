"""Perfil de lectura (habla y pausas) y calidad de la grabacion, a partir de la señal.

Es independiente del modelo: no usa XLS-R ni explica su puntaje. Las definiciones son las del estudio A1
(modules/channel_timing_control.py de alzhaimer-detector, rama mendieta), para que los valores sean
comparables con reference_ivanova.json. scripts/check_profile_vs_research.py verifica la equivalencia.
"""

import io
import itertools
import json
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

FRAME_S, HOP_S = 0.025, 0.010
MIN_PAUSE_S, MIN_SPEECH_S = 0.15, 0.10
CORPUS_FORMATS = {"WAV", "WAVEX", "MP3"}        # unicos formatos del corpus Ivanova

# clave, etiqueta, unidad, decimales
METRICS = [
    ("active_duration_s", "Duración de la lectura", "s", 1),
    ("speech_time_s", "Tiempo de habla", "s", 1),
    ("n_pauses", "Cantidad de pausas", "", 0),
    ("pause_mean_s", "Duración media de las pausas", "s", 2),
    ("pause_max_s", "Pausa más larga", "s", 2),
    ("pause_ratio", "Proporción de pausa", "%", 1),
]


@lru_cache(maxsize=1)
def reference() -> dict:
    return json.loads((Path(__file__).parent / "reference_ivanova.json").read_text(encoding="utf-8"))


def _to_db(x):
    return 20 * np.log10(np.maximum(x, 1e-5))        # piso de -100 dB


def frame_db(y, sr):
    return _to_db(librosa.feature.rms(y=y, frame_length=int(FRAME_S * sr), hop_length=int(HOP_S * sr), center=True)[0])


def _runs(mask):
    """[(valor, inicio, largo), ...] en tramas."""
    out, i = [], 0
    for val, grp in itertools.groupby(mask):
        n = len(list(grp))
        out.append((bool(val), i, n))
        i += n
    return out


def speech_mask(db):
    """True donde hay habla: energia > max(P10 + 10 dB, P95 - 30 dB). Rellena silencios internos < 0.15 s
    y descarta rafagas de habla < 0.10 s."""
    mask = db > max(np.percentile(db, 10) + 10.0, np.percentile(db, 95) - 30.0)
    min_pause, min_speech = int(round(MIN_PAUSE_S / HOP_S)), int(round(MIN_SPEECH_S / HOP_S))
    runs = _runs(mask)
    for k, (val, s, n) in enumerate(runs):
        if not val and 0 < k < len(runs) - 1 and n < min_pause:
            mask[s:s + n] = True
    for val, s, n in _runs(mask):
        if val and n < min_speech:
            mask[s:s + n] = False
    return mask


def timing(mask) -> tuple[dict, list[dict]] | None:
    """(medidas, pausas). Solo cuentan las pausas entre dos tramos de habla. None si no hay habla."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return None
    first, active = int(idx[0]), mask[idx[0]:idx[-1] + 1]
    pauses = [{"start": round((first + s) * HOP_S, 2), "end": round((first + s + n) * HOP_S, 2)}
              for val, s, n in _runs(active) if not val]
    d = np.array([n * HOP_S for val, _, n in _runs(active) if not val])
    dur = len(active) * HOP_S
    return {
        "active_duration_s": dur,
        "speech_time_s": float(active.sum() * HOP_S),
        "n_pauses": len(d),
        "pause_mean_s": float(d.mean()) if len(d) else 0.0,
        "pause_max_s": float(d.max()) if len(d) else 0.0,
        "pause_ratio": float(d.sum() / dur) if len(d) else 0.0,
    }, pauses


def recording(y, db, mask) -> dict:
    ns = ~mask
    noise = float(np.median(db[ns])) if ns.sum() >= 5 else float(np.percentile(db, 5))
    level = float(np.median(db[mask])) if mask.sum() >= 5 else float(np.percentile(db, 95))
    return {"noise_floor_db": noise, "speech_level_db": level, "snr_db": level - noise,
            "clip_frac": float(np.mean(np.abs(y) >= 0.99)), "total_duration_s": len(mask) * HOP_S}


def source_format(data: bytes) -> str:
    """Formato real segun el contenido (no la extension). "OTRO" = lo que libsndfile no lee (webm, m4a...)."""
    try:
        return sf.info(io.BytesIO(data)).format
    except RuntimeError:
        return "OTRO"


def _pct_hc(value, quantiles, grid):
    """Percentil de value entre los controles, acotado a [5, 95] (la tabla no guarda las colas)."""
    return int(round(float(np.interp(value, quantiles, grid))))


def quality_checks(rec: dict, has_speech: bool, fmt: str | None) -> list[dict]:
    lim = reference()["quality_limits"]

    def check(key, label, value, ok, message):
        return {"key": key, "label": label, "value": value, "ok": bool(ok), "message": "" if ok else message}

    out = [
        check("speech", "Voz detectada", "Sí" if has_speech else "No", has_speech,
              "No se distingue la voz del fondo. El perfil de lectura no puede calcularse."),
        check("duration", "Duración", f"{rec['total_duration_s']:.1f} s", rec["total_duration_s"] >= lim["total_duration_s_min"],
              "Más corta que el 95% de las grabaciones del corpus. Verificar que se haya leído el texto completo."),
        check("snr", "Relación señal-ruido", f"{rec['snr_db']:.0f} dB", rec["snr_db"] >= lim["snr_db_min"],
              "Hay poca diferencia entre la voz y el fondo. Las pausas pueden medirse más largas de lo que son."),
        check("noise", "Ruido de fondo", f"{rec['noise_floor_db']:.0f} dBFS", rec["noise_floor_db"] <= lim["noise_floor_db_max"],
              "Más alto que en el 95% de las grabaciones del corpus. Conviene repetir en un lugar más silencioso."),
        check("level", "Nivel de la voz", f"{rec['speech_level_db']:.0f} dBFS", rec["speech_level_db"] >= lim["speech_level_db_min"],
              "La voz se grabó muy baja. Conviene acercar el micrófono."),
        check("clipping", "Saturación", f"{rec['clip_frac'] * 100:.2f}% de las muestras", rec["clip_frac"] <= lim["clip_frac_max"],
              "La señal está recortada. Conviene alejar el micrófono o bajar la ganancia."),
    ]
    if fmt is not None:
        known = fmt in CORPUS_FORMATS
        out.append(check("format", "Formato", {"WAVEX": "WAV", "OTRO": "WebM, M4A u otro"}.get(fmt, fmt), known,
                         "El modelo se entrenó solo con archivos WAV y MP3. Las grabaciones del navegador usan otra "
                         "compresión y su resultado es menos confiable."))
    return out


def analyze(y: np.ndarray, sr: int = 16000, fmt: str | None = None) -> dict:
    """Onda mono float32 -> {"quality": {...}, "profile": {...} | None}, serializable a JSON."""
    ref = reference()
    db = frame_db(y, sr)
    mask = speech_mask(db)
    t = timing(mask)
    checks = quality_checks(recording(y, db, mask), t is not None, fmt)
    profile = None
    if t is not None:
        values, pauses = t
        grid = ref["grid"]
        metrics = []
        for key, label, unit, digits in METRICS:
            q = ref["metrics"][key]
            metrics.append({"key": key, "label": label, "unit": unit, "digits": digits, "value": values[key],
                            "pct_hc": _pct_hc(values[key], q["HC"], grid),
                            "ref": {g: {f"p{p}": q[g][grid.index(p)] for p in (5, 25, 50, 75, 95)} for g in ("HC", "AD")}})
        profile = {"metrics": metrics, "pauses": pauses, "n_ref": ref["n"]}
    return {"quality": {"ok": all(c["ok"] for c in checks), "checks": checks}, "profile": profile}
