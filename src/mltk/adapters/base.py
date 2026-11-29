"""Bazowy kontrakt TrainingAdapter oraz rejestr adapterow z obsluga entry_points."""

from __future__ import annotations

from abc import ABC, abstractmethod
from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from mltk.catalog import TrustTier
from mltk.contracts import (
    EvalReportArtifact,
    ExportReportArtifact,
    StopLossPolicy,
)
from mltk.doctor import HardwareProfile


class RunSpec(BaseModel):
    """Ustandaryzowana specyfikacja pojedynczego biegu niezalezna od backendu."""

    adapter_id: str = Field(..., min_length=1)
    method: str = Field(..., min_length=1)
    modality: str = Field(default="text", min_length=1)
    train_file: str = Field(..., min_length=1)
    val_file: str = Field(..., min_length=1)
    test_file: str | None = None
    target_field: str = "label"
    text_field: str = "text"
    model_name_or_path: str | None = None
    seed: int = 42
    max_steps: int = Field(default=10, ge=1)
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    stop_loss: StopLossPolicy = Field(default_factory=StopLossPolicy)


class AdapterValidation(BaseModel):
    """Wynik walidacji sprzetu, danych i specyfikacji przed uruchomieniem."""

    ok: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class TrainingAdapter(ABC):
    """Abstrakcyjny kontrakt laczacy Control Plane mltk z zewnetrznymi silnikami."""

    adapter_id: str
    display_name: str
    modalities: tuple[str, ...]
    methods: tuple[str, ...]
    trust_tier: TrustTier
    runtime_env: str

    @abstractmethod
    def validate(self, spec: RunSpec, hw: HardwareProfile) -> AdapterValidation:
        """Sprawdza zgodnosc specyfikacji ze sprzetem i danymi."""

    @abstractmethod
    def materialize(self, spec: RunSpec, run_dir: Path) -> Path:
        """Zapisuje natywna konfiguracje backendu oraz spec.json w run_dir."""

    @abstractmethod
    def build_command(self, run_dir: Path, resume: bool = False) -> list[str]:
        """Buduje komende uruchamiana przez mltk-supervisor w izolowanym srodowisku."""

    @abstractmethod
    def parse_state(self, run_dir: Path) -> dict[str, Any]:
        """Normalizuje biezacy stan i metryki z katalogu biegu."""

    def evaluate(self, run_dir: Path) -> EvalReportArtifact:
        """Zwraca raport ewaluacji candidate vs baseline."""
        raise NotImplementedError(
            f"Adapter '{self.adapter_id}' wymaga uruchomienia na docelowym runtime przed ewaluacja."
        )

    def export(self, run_dir: Path, export_dir: Path) -> ExportReportArtifact:
        """Eksportuje wytrenowany artefakt i wykonuje test dymny po eksporcie."""
        raise NotImplementedError(
            f"Adapter '{self.adapter_id}' wymaga uruchomienia na docelowym runtime przed eksportem."
        )

    def info(self) -> dict[str, Any]:
        """Zwraca krotki opis adaptera do listy CLI/JSON."""
        return {
            "adapter_id": self.adapter_id,
            "display_name": self.display_name,
            "modalities": list(self.modalities),
            "methods": list(self.methods),
            "trust_tier": self.trust_tier,
            "runtime_env": self.runtime_env,
        }


class AdapterRegistry:
    """Rejestr adapterow treningowych wspierajacy wtyczki entry_points."""

    def __init__(self) -> None:
        self._adapters: dict[str, TrainingAdapter] = {}

    def register(self, adapter: TrainingAdapter) -> None:
        self._adapters[adapter.adapter_id] = adapter

    def get(self, adapter_id: str) -> TrainingAdapter:
        if adapter_id not in self._adapters:
            available = ", ".join(sorted(self._adapters))
            raise KeyError(
                f"Nieznany adapter '{adapter_id}'. Dostepne: {available}."
            )
        return self._adapters[adapter_id]

    def list_adapters(self) -> list[TrainingAdapter]:
        return [self._adapters[k] for k in sorted(self._adapters)]

    def discover_entry_points(self, group: str = "mltk.adapters") -> list[str]:
        """Laduje zewnetrzne pakiety domenowe zarejestrowane przez entry_points."""
        loaded: list[str] = []
        try:
            eps = metadata.entry_points(group=group)
        except Exception:
            return loaded
        for ep in eps:
            try:
                obj = ep.load()
                instance = obj() if isinstance(obj, type) else obj
                if isinstance(instance, TrainingAdapter):
                    self.register(instance)
                    loaded.append(instance.adapter_id)
            except Exception:
                continue
        return loaded
