import io
import json

import numpy as np
import pytest
import soundfile as sf

from inference.profile import CORPUS_FORMATS, METRICS, analyze, quality_checks, reference, source_format
from tests.conftest import make_wav_bytes

SR = 16000


def reading(segments, noise=1e-4, level=0.1, seed=0):
    """segments = [(es_habla, segundos), ...]; habla simulada con ruido blanco."""
    rng = np.random.default_rng(seed)
    y = np.concatenate([rng.normal(0, level if s else 0, int(d * SR)) for s, d in segments])
    return (y + rng.normal(0, noise, len(y))).astype(np.float32)


LONG = [(0, 1.0)] + [(1, 5.0), (0, 0.5)] * 5 + [(1, 5.0), (0, 2.0), (1, 5.0), (0, 1.0)]


def checks(a):
    return {c["key"]: c for c in a["quality"]["checks"]}


def test_pauses_exclude_leading_and_trailing_silence():
    a = analyze(reading(LONG))
    m = {x["key"]: x["value"] for x in a["profile"]["metrics"]}
    assert m["n_pauses"] == len(a["profile"]["pauses"]) == 6
    assert m["pause_max_s"] == pytest.approx(2.0, abs=0.05)
    assert m["active_duration_s"] == pytest.approx(39.5, abs=0.05)
    longest = max(a["profile"]["pauses"], key=lambda p: p["end"] - p["start"])
    assert longest["start"] == pytest.approx(33.5, abs=0.05) and longest["end"] == pytest.approx(35.5, abs=0.05)


def test_short_gaps_are_not_pauses():
    assert analyze(reading([(1, 3), (0, 0.10), (1, 3), (0, 1), (1, 3)]))["profile"]["metrics"][2]["value"] == 1


def test_clean_reading_has_no_warnings():
    a = analyze(reading(LONG), fmt="WAV")
    assert a["quality"]["ok"], a["quality"]
    json.dumps(a)


@pytest.mark.parametrize("key,kw,scale", [("noise", {"noise": 0.03}, 1),
                                          ("level", {"level": 0.002, "noise": 1e-5}, 1), ("clipping", {}, 20)])
def test_quality_warnings(key, kw, scale):
    c = checks(analyze(np.clip(reading(LONG, **kw) * scale, -1, 1)))[key]
    assert not c["ok"] and c["message"]


def test_low_snr_warning():
    rec = {"noise_floor_db": -40.0, "speech_level_db": -32.0, "snr_db": 8.0, "clip_frac": 0.0, "total_duration_s": 40.0}
    assert [c["key"] for c in quality_checks(rec, True, "WAV") if not c["ok"]] == ["snr"]


def test_short_and_foreign_format():
    c = checks(analyze(reading([(1, 3), (0, 1), (1, 3)]), fmt="OTRO"))
    assert not c["duration"]["ok"] and not c["format"]["ok"]


def test_no_speech_gives_no_profile():
    a = analyze(np.random.default_rng(0).normal(0, .1, 5 * SR).astype(np.float32))
    assert a["profile"] is None and not checks(a)["speech"]["ok"]


def test_source_format_reads_content():
    assert source_format(make_wav_bytes(1)) in CORPUS_FORMATS
    buf = io.BytesIO(); sf.write(buf, np.zeros(SR), SR, format="MP3")
    assert source_format(buf.getvalue()) == "MP3"
    assert source_format(b"\x1aE\xdf\xa3 webm") == "OTRO"


def test_reference_has_only_aggregates():
    r = reference()
    assert r["n"] == {"HC": 195, "AD": 74} and set(r["metrics"]) == {m[0] for m in METRICS}
    for q in r["metrics"].values():
        for v in q.values():
            assert len(v) == len(r["grid"]) and v == sorted(v)
