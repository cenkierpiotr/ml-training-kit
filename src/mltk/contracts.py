"""Kontrakty artefaktow JSON i atomowy zapis stanu dla warstwy Control Plane mltk."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


def utc_now_iso() -> str:
    """Zwraca biezacy znacznik czasu UTC w formacie ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


class DatasetGateArtifact(BaseModel):
    """Twardy kontrakt bramki jakosci danych przed rozpoczeciem treningu."""

    schema_version: str = "1.0"
    modality: str = "text"
    status: Literal["PASS", "WARN", "FAIL"]
    sha256_fingerprint: str
    split_policy: str = "random"
    counts: dict[str, int] = Field(default_factory=dict)
    leakage_count: int = 0
    pii_count: int = 0
    blockers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class StopLossPolicy(BaseModel):
    """Reguly automatycznego zatrzymania procesu treningowego."""

    max_wall_seconds: float | None = Field(default=None, gt=0.0)
    max_cost_usd: float = Field(default=0.0, ge=0.0)
    hourly_rate_usd: float = Field(default=0.0, ge=0.0)
    max_nan_events: int = Field(default=3, ge=1)
    check_interval_s: float = Field(default=0.2, gt=0.0)


class TrainManifestArtifact(BaseModel):
    """Ustandaryzowany manifest przebiegu treningu z nadzoru mltk-supervisor."""

    schema_version: str = "1.0"
    run_id: str
    adapter_id: str
    method: str
    modality: str
    dataset_fingerprint: str
    config_fingerprint: str
    status: Literal["running", "completed", "paused", "stopped_loss", "failed"]
    exit_code: int
    stop_reason: str | None = None
    elapsed_seconds: float = 0.0
    estimated_cost_usd: float = 0.0
    resume_verified: bool = False
    checkpoints: list[str] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)


class EvalReportArtifact(BaseModel):
    """Raport porownawczy candidate vs baseline poza samym eval_loss."""

    schema_version: str = "1.0"
    modality: str
    evaluator: str
    primary_metric: str
    baseline_metrics: dict[str, float] = Field(default_factory=dict)
    candidate_metrics: dict[str, float] = Field(default_factory=dict)
    delta: dict[str, float] = Field(default_factory=dict)
    decision: Literal["PROMOTE", "REJECT"]
    reason: str
    created_at: str = Field(default_factory=utc_now_iso)


class ExportReportArtifact(BaseModel):
    """Raport eksportu, kompresji oraz testu dymnego po zapisie artefaktu."""

    schema_version: str = "1.0"
    artifact_format: str
    output_path: str
    post_quant_metrics: dict[str, float] = Field(default_factory=dict)
    max_regression_pct: float = 2.0
    regression_pct: float = 0.0
    smoke_passed: bool
    latency_p95_ms: float | None = None
    peak_vram_gb: float | None = None
    created_at: str = Field(default_factory=utc_now_iso)


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomowo zapisuje obiekt JSON przez plik tymczasowy, fsync i os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n").encode("utf-8")
    try:
        with tmp.open("wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def write_artifact(run_dir: Path, filename: str, model: BaseModel) -> Path:
    """Zapisuje model Pydantic jako atomowy artefakt JSON w katalogu biegu."""
    target = run_dir / filename
    write_json_atomic(target, model.model_dump())
    return target


def load_artifact(path: Path, model_cls: type[T]) -> T:
    """Wczytuje i waliduje artefakt JSON przy uzyciu wskazanego modelu Pydantic."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return model_cls.model_validate(raw)


def sha256_paths(paths: dict[str, Path | str]) -> str:
    """Wyznacza stabilny skrot SHA256 dla mapy plikow wejsciowych."""
    h = hashlib.sha256()
    for split_name in sorted(paths):
        p = Path(paths[split_name])
        h.update(split_name.encode("utf-8"))
        if p.is_file():
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
        else:
            h.update(str(p).encode("utf-8"))
    return h.hexdigest()
