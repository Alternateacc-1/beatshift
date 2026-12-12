"""Response models of the API; their descriptions show up in the OpenAPI docs at /docs."""

from pydantic import BaseModel, Field


class Beat(BaseModel):
    sample: int = Field(description="R-peak position in samples, at the uploaded rate")
    time_s: float = Field(description="R-peak time in seconds from the start of the strip")
    label: str = Field(description="Most probable class: N, S, V or F")
    probabilities: dict[str, float] = Field(description="Calibrated ensemble probabilities")
    confidence: float = Field(description="The top calibrated probability")
    prediction_set: list[str] = Field(
        description=(
            "Marginal LAC conformal set (fitted on DS1): the classes with probability of at "
            "least 1 - q. With this q it is always empty or one class. Empty means no class "
            "is probable enough; coverage was measured on reference beat positions and is not "
            "guaranteed on new patients."
        )
    )
    low_confidence: bool = Field(
        description=(
            "The model's top calibrated probability for this beat is below 1 - q (threshold "
            "fitted on DS1 training data). Treat the label as uncertain and review it."
        )
    )
    out_of_range: bool = Field(
        description=(
            "The beat's RR interval, amplitude or noise value lies outside the 0.5-99.5 "
            "percentile band of the DS1 training beats. Shown per beat for inspection; the "
            "warning is judged on the strip's share (see out_of_range below)."
        )
    )


class OutOfRange(BaseModel):
    share: float | None = Field(
        description="Share of classified beats with an RR interval, amplitude or noise value "
        "outside the 0.5-99.5 percentile band of the DS1 training beats"
    )
    n_beats_checked: int
    limit: float = Field(description="X, fitted on 30-minute DS1 records")
    min_beats: int = Field(description="Below this many beats the share is not compared with X")
    warning: bool


class AnalyzeResponse(BaseModel):
    model_version: str
    fs_input: int
    duration_s: float
    lead: str | None
    n_detected: int = Field(description="R peaks found by XQRS")
    n_beats: int = Field(description="Beats classified (after the 7 s warm-up and edge rules)")
    counts: dict[str, int]
    n_low_confidence: int
    beats: list[Beat]
    out_of_range: OutOfRange
    notes: list[str]
    disclaimer: str
    latency_ms: float


class Health(BaseModel):
    status: str
    model: str


class Version(BaseModel):
    model: str
    onnx_sha256: str
    exported_at_commit: str
    frozen_model_commit: str
    config_hash: str
    feature_settings_hash: str
    temperature: float
    conformal_q: float
    out_of_range_limit: float
    headline_metrics: dict[str, dict[str, float]]
