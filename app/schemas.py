from pydantic import BaseModel


class QualityCheck(BaseModel):
    key: str
    label: str
    value: str
    ok: bool
    message: str


class Quality(BaseModel):
    ok: bool
    checks: list[QualityCheck]


class ProfileMetric(BaseModel):
    key: str
    label: str
    unit: str
    digits: int
    value: float
    pct_hc: int                              # percentil entre los controles, acotado a [5, 95]
    ref: dict[str, dict[str, float]]         # {"HC": {"p5", "p25", "p50", "p75", "p95"}, "AD": {...}}


class Pause(BaseModel):
    start: float
    end: float


class Profile(BaseModel):
    metrics: list[ProfileMetric]
    pauses: list[Pause]
    n_ref: dict[str, int]


class Analysis(BaseModel):
    quality: Quality
    profile: Profile | None                  # None = no se detecto voz


class PredictionOut(BaseModel):
    label: str
    probabilities: dict[str, float]
    threshold: float
    duration_s: float
    model: str
    stub: bool
    analysis: Analysis | None = None


class HealthOut(BaseModel):
    status: str
    model: str
    stub: bool
    encoder_layers: int | None   # None = encoder completo
