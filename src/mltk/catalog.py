"""Ładowanie i walidacja katalogu metod treningu (catalog/methods.yaml)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


FAMILIES: tuple[str, ...] = (
    "pretraining",
    "adaptation",
    "alignment",
    "efficiency",
    "learning_schemes",
    "scaling",
    "model_types",
    "generative_adversarial",
    "metric_learning",
    "imitation",
    "reasoning",
    "frameworks",
    "non_training_alternatives",
)

FamilyName = Literal[
    "pretraining",
    "adaptation",
    "alignment",
    "efficiency",
    "learning_schemes",
    "scaling",
    "model_types",
    "generative_adversarial",
    "metric_learning",
    "imitation",
    "reasoning",
    "frameworks",
    "non_training_alternatives",
]

MethodStatus = Literal[
    "przetestowane",
    "szablon nieprzetestowany",
    "tylko opis",
]

ALLOWED_STATUSES: tuple[str, ...] = (
    "przetestowane",
    "szablon nieprzetestowany",
    "tylko opis",
)

TrustTier = Literal[
    "verified_cpu",
    "verified_gpu",
    "runnable",
    "reference",
]

ParadigmAxis = Literal[
    "classical_statistical",
    "self_supervised_generative",
    "supervised_representation",
    "rl_preferences_imitation",
    "weight_free_control",
    "infrastructure_scaling",
]

LifecycleAxis = Literal[
    "data_synthetic",
    "weight_free_baseline",
    "pretraining",
    "mid_training",
    "post_training",
    "compression_serving",
    "post_hoc_control",
]

_DEFAULT_PARADIGM_BY_FAMILY: dict[str, ParadigmAxis] = {
    "pretraining": "self_supervised_generative",
    "generative_adversarial": "self_supervised_generative",
    "alignment": "rl_preferences_imitation",
    "imitation": "rl_preferences_imitation",
    "reasoning": "rl_preferences_imitation",
    "non_training_alternatives": "weight_free_control",
    "scaling": "infrastructure_scaling",
    "frameworks": "infrastructure_scaling",
    "efficiency": "infrastructure_scaling",
    "adaptation": "supervised_representation",
    "learning_schemes": "supervised_representation",
    "model_types": "supervised_representation",
    "metric_learning": "supervised_representation",
}

_DEFAULT_LIFECYCLE_BY_FAMILY: dict[str, LifecycleAxis] = {
    "pretraining": "pretraining",
    "adaptation": "post_training",
    "alignment": "post_training",
    "reasoning": "post_training",
    "imitation": "post_training",
    "efficiency": "compression_serving",
    "non_training_alternatives": "weight_free_baseline",
    "learning_schemes": "data_synthetic",
    "scaling": "post_training",
    "frameworks": "post_training",
    "model_types": "post_training",
    "generative_adversarial": "pretraining",
    "metric_learning": "post_training",
}


def _infer_modalities(method_id: str, family: str) -> list[str]:
    mid = method_id.lower()
    if any(k in mid for k in ("vision", "diffusion", "flow_matching", "gan", "consistency")):
        return ["vision"]
    if "video" in mid:
        return ["video"]
    if "audio" in mid or "speech" in mid:
        return ["audio"]
    if "tabular" in mid or "gbdt" in mid:
        return ["tabular"]
    if "time_series" in mid or "timeseries" in mid or "chronos" in mid:
        return ["time_series"]
    if "graph" in mid:
        return ["graph"]
    if "pinn" in mid or "physics" in mid:
        return ["sciml"]
    if "vla" in mid or "robotics" in mid or family == "imitation":
        return ["robotics"]
    if "multimodal" in mid or "vlm" in mid:
        return ["multimodal", "vision", "text"]
    if "rl" in mid or "reinforcement" in mid:
        return ["rl"]
    return ["text"]


class MethodCard(BaseModel):
    """Karta pojedynczej metody treningu lub alternatywy bez treningu."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    family: FamilyName
    when_to_use: str = Field(..., min_length=1)
    when_not_to_use: str = Field(..., min_length=1)
    data_format: str = Field(..., min_length=1)
    data_volume_hint: str = Field(..., min_length=1)
    hardware: str = Field(..., min_length=1)
    tool: str = Field(..., min_length=1)
    config_template: str | None
    metrics: list[str] = Field(..., min_length=1)
    common_errors: list[str] = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    status: MethodStatus
    trust_tier: TrustTier | None = None
    paradigm: ParadigmAxis | None = None
    lifecycle_stage: LifecycleAxis | None = None
    modalities: list[str] = Field(default_factory=list)
    efficiency_tags: list[str] = Field(default_factory=list)
    adapter_id: str | None = None

    @model_validator(mode="after")
    def _validate_status_and_template(self) -> "MethodCard":
        if self.status in ("przetestowane", "szablon nieprzetestowany"):
            if not self.config_template or not self.config_template.strip():
                raise ValueError(
                    f"Metoda '{self.id}' ze statusem '{self.status}' musi wskazywac szablon config_template."
                )
        elif self.status == "tylko opis":
            if self.config_template is not None:
                raise ValueError(
                    f"Metoda '{self.id}' ze statusem 'tylko opis' powinna miec config_template=None."
                )

        if self.trust_tier is None:
            if self.status == "przetestowane":
                self.trust_tier = "verified_cpu"
            elif self.status == "szablon nieprzetestowany":
                self.trust_tier = "runnable"
            else:
                self.trust_tier = "reference"

        if self.paradigm is None:
            if self.id in ("tabular_gbdt", "tabular_foundation_tabpfn", "causal_ml", "bayesian_probabilistic_ml"):
                self.paradigm = "classical_statistical"
            elif self.id in ("machine_unlearning", "sae_steering", "model_merging", "distillation"):
                self.paradigm = "weight_free_control"
            else:
                self.paradigm = _DEFAULT_PARADIGM_BY_FAMILY.get(self.family, "supervised_representation")

        if self.lifecycle_stage is None:
            if self.id in ("machine_unlearning", "sae_steering"):
                self.lifecycle_stage = "post_hoc_control"
            elif self.id == "wsd_midtraining":
                self.lifecycle_stage = "mid_training"
            else:
                self.lifecycle_stage = _DEFAULT_LIFECYCLE_BY_FAMILY.get(self.family, "post_training")

        if not self.modalities:
            self.modalities = _infer_modalities(self.id, self.family)

        return self


class FrameworkCard(BaseModel):
    """Karta frameworka lub narzedzia ekosystemu treningowego OSS."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    repo: str = Field(..., min_length=1)
    modalities: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list)
    runtime_isolation: str = Field(..., min_length=1)
    license: str = Field(..., min_length=1)
    adapter_id: str | None = None
    trust_tier: TrustTier = "reference"


def default_frameworks_path() -> Path:
    """Zwraca domyslna sciezke do pliku catalog/frameworks.yaml w repozytorium."""
    return Path(__file__).resolve().parents[2] / "catalog" / "frameworks.yaml"


def load_frameworks(path: Path | None = None) -> list[FrameworkCard]:
    """Wczytuje i waliduje wszystkie karty frameworkow z pliku YAML."""
    target = path if path is not None else default_frameworks_path()
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("frameworks"), list):
        raise ValueError(f"Nieprawidlowa struktura frameworkow w {target}: oczekiwano klucza 'frameworks' (lista).")
    cards: list[FrameworkCard] = []
    seen_ids: set[str] = set()
    for item in raw["frameworks"]:
        card = FrameworkCard.model_validate(item)
        if card.id in seen_ids:
            raise ValueError(f"Zduplikowany identyfikator frameworka: '{card.id}'.")
        seen_ids.add(card.id)
        cards.append(card)
    return cards


def default_catalog_path() -> Path:
    """Zwraca domyślną ścieżkę do pliku catalog/methods.yaml w repozytorium."""
    return Path(__file__).resolve().parents[2] / "catalog" / "methods.yaml"


def load_catalog(path: Path | None = None) -> list[MethodCard]:
    """Wczytuje i waliduje wszystkie karty metod z pliku YAML."""
    target = path if path is not None else default_catalog_path()
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("methods"), list):
        raise ValueError(f"Nieprawidłowa struktura katalogu w {target}: oczekiwano klucza 'methods' (lista).")

    cards: list[MethodCard] = []
    seen_ids: set[str] = set()
    for item in raw["methods"]:
        card = MethodCard.model_validate(item)
        if card.id in seen_ids:
            raise ValueError(f"Zduplikowany identyfikator metody w katalogu: '{card.id}'.")
        seen_ids.add(card.id)
        cards.append(card)
    return cards


def get_method(
    method_id: str,
    catalog: list[MethodCard] | None = None,
    path: Path | None = None,
) -> MethodCard:
    """Zwraca kartę metody o podanym identyfikatorze lub zgłasza KeyError."""
    cards = catalog if catalog is not None else load_catalog(path)
    for card in cards:
        if card.id == method_id:
            return card
    raise KeyError(f"Nie znaleziono metody o identyfikatorze '{method_id}'.")


def filter_by_family(
    family: str,
    catalog: list[MethodCard] | None = None,
    path: Path | None = None,
) -> list[MethodCard]:
    """Zwraca listę metod należących do wskazanej rodziny."""
    if family not in FAMILIES:
        raise ValueError(f"Nieznana rodzina metod: '{family}'. Dozwolone: {', '.join(FAMILIES)}.")
    cards = catalog if catalog is not None else load_catalog(path)
    return [card for card in cards if card.family == family]


def catalog_summary(
    catalog: list[MethodCard] | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Zwraca podsumowanie liczby kart w podziale na rodziny i statusy."""
    cards = catalog if catalog is not None else load_catalog(path)
    by_family = Counter(card.family for card in cards)
    by_status = Counter(card.status for card in cards)
    return {
        "total": len(cards),
        "families_count": len(by_family),
        "by_family": dict(by_family),
        "by_status": dict(by_status),
    }
