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

    @model_validator(mode="after")
    def _validate_status_and_template(self) -> "MethodCard":
        if self.status in ("przetestowane", "szablon nieprzetestowany"):
            if not self.config_template or not self.config_template.strip():
                raise ValueError(
                    f"Metoda '{self.id}' ze statusem '{self.status}' musi wskazywać szablon config_template."
                )
        elif self.status == "tylko opis":
            if self.config_template is not None:
                raise ValueError(
                    f"Metoda '{self.id}' ze statusem 'tylko opis' powinna mieć config_template=None."
                )
        return self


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
