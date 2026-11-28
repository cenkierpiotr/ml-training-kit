"""Silnik regułowy doboru metody treningu (catalog/decision_rules.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from mltk.catalog import MethodCard, load_catalog


DecisionType = Literal[
    "train",
    "dont_train",
    "fix_data_first",
    "insufficient_resources",
]


class SelectionRequest(BaseModel):
    """Parametry wejściowe zbierane od użytkownika przed doborem strategii."""

    goal: str | None = None
    success_metric: str | None = None
    data_type: str | None = None
    sample_count: int | None = None
    has_labels: bool | None = None
    label_type: str | None = None
    hardware_vram_gb: float | None = None
    gpu_count: int | None = None
    time_hours: float | None = None
    budget_usd: float | None = None
    budget_consent: bool = False
    privacy_level: str | None = None
    license_constraint: str | None = None
    tried_prompting_or_rag: bool | None = None
    dataset_gate_status: str | None = None
    target_model_params_b: float | None = None
    requested_method: str | None = None
    needs_cloud_gpu: bool | None = None
    accelerator: str | None = None


class SelectionResult(BaseModel):
    """Ustrukturyzowany wynik doboru metody na podstawie reguł YAML."""

    decision: DecisionType
    recommended_method: str | None = None
    cheaper_alternative: str | None = None
    reasons: list[str] = Field(default_factory=list)
    rejected_options: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    missing_inputs: list[str] = Field(default_factory=list)
    rule_ids: list[str] = Field(default_factory=list)
    supporting_methods: list[str] = Field(default_factory=list)
    method_status: str | None = None
    paid_gpu_consent_required: bool = False


def default_rules_path() -> Path:
    """Zwraca domyślną ścieżkę do pliku catalog/decision_rules.yaml."""
    return Path(__file__).resolve().parents[2] / "catalog" / "decision_rules.yaml"


def _load_rules_document(path: Path | None = None) -> dict[str, Any]:
    target = path if path is not None else default_rules_path()
    doc = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("rules"), list):
        raise ValueError(f"Nieprawidłowa struktura pliku reguł {target}: oczekiwano klucza 'rules' (lista).")
    return doc


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _norm_str(value: Any) -> Any:
    return value.strip().lower() if isinstance(value, str) else value


def _eval_leaf(cond: dict[str, Any], ctx: dict[str, Any]) -> bool:
    field = cond["field"]
    op = cond["op"]
    expected = cond.get("value")
    actual = ctx.get(field)

    if op == "is_null":
        return _is_missing(actual)
    if op == "not_null":
        return not _is_missing(actual)
    if op == "is_true":
        return actual is True
    if op == "is_false":
        return actual is False
    if op == "eq":
        if isinstance(actual, str) and isinstance(expected, str):
            return _norm_str(actual) == _norm_str(expected)
        return actual == expected
    if op == "ne":
        if isinstance(actual, str) and isinstance(expected, str):
            return _norm_str(actual) != _norm_str(expected)
        return actual != expected
    if op in ("lt", "lte", "gt", "gte"):
        if actual is None or expected is None or isinstance(actual, bool):
            return False
        if op == "lt":
            return actual < expected
        if op == "lte":
            return actual <= expected
        if op == "gt":
            return actual > expected
        return actual >= expected
    if op == "in":
        if actual is None or not isinstance(expected, list):
            return False
        if isinstance(actual, str):
            return _norm_str(actual) in {_norm_str(x) for x in expected}
        return actual in expected
    if op == "not_in":
        if actual is None or not isinstance(expected, list):
            return True
        if isinstance(actual, str):
            return _norm_str(actual) not in {_norm_str(x) for x in expected}
        return actual not in expected
    if op == "contains":
        if actual is None or expected is None:
            return False
        if isinstance(actual, str):
            return str(expected).lower() in actual.lower()
        if isinstance(actual, list):
            return expected in actual
        return False
    if op == "contains_any":
        if actual is None or not isinstance(expected, list):
            return False
        if isinstance(actual, str):
            lowered = actual.lower()
            return any(str(token).lower() in lowered for token in expected)
        return False

    raise ValueError(f"Nieznany operator warunku w regule YAML: '{op}'.")


def _eval_condition(node: dict[str, Any] | None, ctx: dict[str, Any]) -> bool:
    if not node:
        return True
    if "all" in node:
        return all(_eval_condition(child, ctx) for child in node["all"])
    if "any" in node:
        return any(_eval_condition(child, ctx) for child in node["any"])
    if "not" in node:
        return not _eval_condition(node["not"], ctx)
    return _eval_leaf(node, ctx)


def _append_unique(target: list[str], items: list[str]) -> None:
    for item in items:
        if item not in target:
            target.append(item)


def select_training(
    request: SelectionRequest,
    rules_path: Path | None = None,
    catalog_path: Path | None = None,
) -> SelectionResult:
    """Dobiera strategię treningu na podstawie jawnych reguł w pliku YAML."""
    rules_doc = _load_rules_document(rules_path)
    cards: list[MethodCard] = load_catalog(catalog_path)
    cards_by_id: dict[str, MethodCard] = {card.id: card for card in cards}

    ctx: dict[str, Any] = request.model_dump()
    required_inputs: list[str] = list(rules_doc.get("required_inputs", []))
    missing = [field for field in required_inputs if _is_missing(ctx.get(field))]

    if missing:
        return SelectionResult(
            decision="dont_train",
            recommended_method=None,
            cheaper_alternative="Uzupełnij brakujące informacje przed podjęciem decyzji o treningu.",
            reasons=[
                "Brak wymaganych danych wejściowych do bezpiecznego doboru metody treningu.",
                f"Uzupełnij pola: {', '.join(missing)}.",
            ],
            rejected_options=[
                "Rozpoczynanie treningu bez znajomości celu, danych, sprzętu, budżetu i wymagań prywatności."
            ],
            risks=[
                "Ryzyko wyboru nieoptymalnej metody, błędu OOM lub naruszenia zasad prywatności."
            ],
            missing_inputs=missing,
            rule_ids=["R00_MISSING_INPUTS"],
        )

    all_rules = sorted(rules_doc["rules"], key=lambda r: r.get("priority", 1000))
    terminal_rules = [r for r in all_rules if r.get("mode", "terminal") == "terminal"]
    augment_rules = [r for r in all_rules if r.get("mode") == "augment"]

    matched_terminal: dict[str, Any] | None = None
    for rule in terminal_rules:
        if _eval_condition(rule.get("when"), ctx):
            matched_terminal = rule
            break

    if matched_terminal is None:
        return SelectionResult(
            decision="dont_train",
            recommended_method=None,
            cheaper_alternative="Doprecyzuj typ danych i cel zadania albo przetestuj gotowy model bazowy.",
            reasons=["Żadna reguła z tabeli decyzyjnej nie pasuje jednoznacznie do podanego scenariusza."],
            rejected_options=["Uruchamianie treningu bez dopasowanej strategii."],
            risks=["Brak pokrycia scenariuszem w tabeli reguł wymaga ręcznej analizy z mentorem ML."],
            missing_inputs=[],
            rule_ids=["R99_NO_MATCH"],
        )

    then = matched_terminal.get("then", {})
    decision: DecisionType = then["decision"]
    recommended_method: str | None = then.get("recommended_method")
    supporting_methods: list[str] = list(then.get("supporting_methods", []))
    cheaper_alternative: str | None = then.get("cheaper_alternative")
    reasons: list[str] = list(then.get("reasons", []))
    rejected_options: list[str] = list(then.get("rejected_options", []))
    risks: list[str] = list(then.get("risks", []))
    missing_inputs: list[str] = list(then.get("missing_inputs_add", []))
    rule_ids: list[str] = [matched_terminal["id"]]
    paid_gpu_consent_required: bool = bool(then.get("paid_gpu_consent_required", False))

    augment_ctx = dict(ctx)
    augment_ctx["decision"] = decision
    augment_ctx["recommended_method"] = recommended_method

    for rule in augment_rules:
        if _eval_condition(rule.get("when"), augment_ctx):
            aug = rule.get("then", {})
            _append_unique(reasons, list(aug.get("reasons_add", [])))
            _append_unique(rejected_options, list(aug.get("rejected_options_add", [])))
            _append_unique(risks, list(aug.get("risks_add", [])))
            _append_unique(missing_inputs, list(aug.get("missing_inputs_add", [])))
            if aug.get("paid_gpu_consent_required"):
                paid_gpu_consent_required = True
            rule_ids.append(rule["id"])

    method_status: str | None = None
    if recommended_method is not None and recommended_method in cards_by_id:
        method_status = cards_by_id[recommended_method].status

    return SelectionResult(
        decision=decision,
        recommended_method=recommended_method,
        cheaper_alternative=cheaper_alternative,
        reasons=reasons,
        rejected_options=rejected_options,
        risks=risks,
        missing_inputs=missing_inputs,
        rule_ids=rule_ids,
        supporting_methods=supporting_methods,
        method_status=method_status,
        paid_gpu_consent_required=paid_gpu_consent_required,
    )
