"""Testy katalogu metod treningu oraz silnika reguł decyzyjnych."""

from __future__ import annotations

from pathlib import Path
import yaml

import pytest

from _privacy_terms import private_terms

from mltk.catalog import FAMILIES, MethodCard, get_method, load_catalog
from mltk.selector import SelectionRequest, SelectionResult, select_training


REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_FAMILIES = {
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
}

EXPECTED_METHODS_BY_FAMILY: dict[str, set[str]] = {
    "pretraining": {
        "from_scratch",
        "ssl_masked",
        "ssl_contrastive",
        "ssl_autoregressive",
        "continued_pretraining",
        "tokenizer_extension",
    },
    "adaptation": {
        "transfer_learning",
        "linear_probe",
        "layer_freezing",
        "full_finetuning",
        "lora",
        "qlora",
        "dora",
        "adapters",
        "prompt_tuning",
        "prefix_tuning",
        "ia3",
    },
    "alignment": {
        "sft",
        "dpo",
        "ipo",
        "kto",
        "orpo",
        "simpo",
        "reward_model",
        "rlhf_ppo",
        "grpo",
        "rlaif",
    },
    "efficiency": {
        "distillation",
        "pruning",
        "quantization",
        "model_merging",
        "moe",
    },
    "learning_schemes": {
        "unsupervised",
        "semi_supervised",
        "active_learning",
        "multi_task",
        "curriculum_learning",
        "continual_learning",
        "meta_few_shot",
        "federated_learning",
        "differential_privacy",
    },
    "scaling": {
        "single_gpu",
        "ddp",
        "fsdp",
        "deepspeed_zero",
        "mixed_precision",
        "gradient_accumulation",
        "gradient_checkpointing",
    },
    "model_types": {
        "llm",
        "embeddings_rerankers",
        "classifiers",
        "multimodal_vlm",
        "vision_classification",
        "vision_detection",
        "vision_segmentation",
        "vision_diffusion",
        "audio_speech",
        "time_series_signals",
        "tabular_gbdt",
        "reinforcement_learning",
    },
    "generative_adversarial": {
        "gan",
        "adversarial_robustness",
        "denoising_score_matching",
        "flow_matching",
        "consistency_models",
    },
    "metric_learning": {
        "triplet_loss",
        "arcface_cosface",
        "infonce",
        "ranking_losses",
    },
    "imitation": {
        "behavioral_cloning",
        "dagger",
        "inverse_rl",
        "gail",
    },
    "reasoning": {
        "process_reward_model",
        "rejection_sampling_ft",
        "star",
        "rlvr",
    },
    "frameworks": {
        "unsloth",
        "axolotl",
        "trl",
        "llama_factory",
        "peft_lib",
        "mlx_framework",
        "lm_eval",
        "inference_serving",
        "llm_as_judge_eval",
    },
    "non_training_alternatives": {
        "prompting",
        "rag",
    },
}


def _base_request(**overrides: object) -> SelectionRequest:
    data: dict[str, object] = {
        "goal": "Ekstrakcja informacji z dokumentów",
        "success_metric": "F1 >= 0.85 na zbiorze testowym",
        "data_type": "llm",
        "sample_count": 2000,
        "has_labels": True,
        "label_type": "sft",
        "hardware_vram_gb": 16.0,
        "gpu_count": 1,
        "time_hours": 4.0,
        "budget_usd": 0.0,
        "budget_consent": False,
        "privacy_level": "public",
        "license_constraint": "commercial",
        "tried_prompting_or_rag": True,
        "dataset_gate_status": "gotowy",
    }
    data.update(overrides)
    return SelectionRequest(**data)


def test_catalog_covers_all_12_families() -> None:
    cards = load_catalog()
    assert set(FAMILIES) == EXPECTED_FAMILIES
    found_families = {card.family for card in cards}
    assert found_families == EXPECTED_FAMILIES


def test_catalog_contains_all_spec_methods() -> None:
    cards = load_catalog()
    by_family: dict[str, set[str]] = {}
    for card in cards:
        by_family.setdefault(card.family, set()).add(card.id)

    for family, expected_ids in EXPECTED_METHODS_BY_FAMILY.items():
        missing = expected_ids - by_family.get(family, set())
        assert not missing, f"Brak metod w rodzinie {family}: {sorted(missing)}"


def test_catalog_card_fields_and_statuses() -> None:
    cards = load_catalog()
    assert len(cards) >= 96

    tested_cards = [c for c in cards if c.status == "przetestowane"]
    assert [c.id for c in tested_cards] == ["lora"]
    assert tested_cards[0].config_template == "configs/llm/cpu_tiny_lora_e2e.yaml"

    for card in cards:
        assert isinstance(card, MethodCard)
        assert card.id.strip()
        assert card.name.strip()
        assert card.when_to_use.strip()
        assert card.when_not_to_use.strip()
        assert card.data_format.strip()
        assert card.data_volume_hint.strip()
        assert card.hardware.strip()
        assert card.tool.strip()
        assert card.metrics and all(m.strip() for m in card.metrics)
        assert card.common_errors and all(e.strip() for e in card.common_errors)
        assert card.source.strip()
        assert card.status in {
            "przetestowane",
            "szablon nieprzetestowany",
            "tylko opis",
        }
        if card.status in {"przetestowane", "szablon nieprzetestowany"}:
            assert card.config_template is not None and card.config_template.startswith("configs/")
            assert (REPO_ROOT / card.config_template).is_file(), (
                f"Brak pliku szablonu na dysku dla {card.id}: {card.config_template}"
            )
        else:
            assert card.config_template is None

    monai_card = get_method("vision_segmentation", catalog=cards)
    assert monai_card.status == "szablon nieprzetestowany"
    assert "MONAI" in monai_card.tool


def test_rules_reference_valid_catalog_methods() -> None:
    cards = load_catalog()
    valid_ids = {card.id for card in cards}
    rules_doc = yaml.safe_load((REPO_ROOT / "catalog" / "decision_rules.yaml").read_text(encoding="utf-8"))

    for rule in rules_doc["rules"]:
        then = rule.get("then", {})
        rec = then.get("recommended_method")
        if rec is not None:
            assert rec in valid_ids, f"Reguła {rule['id']} odwołuje się do nieznanej metody: {rec}"
        for extra in then.get("supporting_methods", []):
            assert extra in valid_ids, f"Reguła {rule['id']} odwołuje się do nieznanej metody wspierającej: {extra}"


def test_files_have_no_em_dash_or_private_references() -> None:
    forbidden = ["—", "/config/", *private_terms()]
    files = [
        REPO_ROOT / "catalog" / "methods.yaml",
        REPO_ROOT / "catalog" / "decision_rules.yaml",
        REPO_ROOT / "src" / "mltk" / "catalog.py",
        REPO_ROOT / "src" / "mltk" / "selector.py",
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token.lower() not in text.lower(), f"Niedozwolony ciąg {token!r} znaleziony w {path.name}"


def test_selector_missing_required_inputs() -> None:
    req = SelectionRequest(data_type="llm", sample_count=500)
    res = select_training(req)
    assert isinstance(res, SelectionResult)
    assert res.decision == "dont_train"
    assert "goal" in res.missing_inputs
    assert "success_metric" in res.missing_inputs
    assert "hardware_vram_gb" in res.missing_inputs
    assert "privacy_level" in res.missing_inputs
    assert res.rule_ids


def test_selector_scenario_1_dont_train_prompting_rag() -> None:
    req = _base_request(
        sample_count=50,
        tried_prompting_or_rag=False,
    )
    res = select_training(req)
    assert res.decision == "dont_train"
    assert res.recommended_method == "prompting"
    assert "rag" in res.supporting_methods or (
        res.cheaper_alternative is not None and "RAG" in res.cheaper_alternative
    )
    assert res.reasons
    assert res.rejected_options
    assert res.risks
    assert res.rule_ids


def test_selector_scenario_2_fix_data_first() -> None:
    req = _base_request(dataset_gate_status="nie trenować")
    res = select_training(req)
    assert res.decision == "fix_data_first"
    assert res.recommended_method is None
    assert res.reasons
    assert res.rule_ids


def test_selector_scenario_3_insufficient_resources_70b_on_8gb() -> None:
    req = _base_request(
        hardware_vram_gb=8.0,
        budget_usd=0.0,
        target_model_params_b=70.0,
        requested_method="full_finetuning",
    )
    res = select_training(req)
    assert res.decision == "insufficient_resources"
    assert res.cheaper_alternative is not None
    assert "QLoRA" in res.cheaper_alternative or "mniejszy" in res.cheaper_alternative.lower()
    assert res.rejected_options
    assert res.rule_ids


def test_selector_scenario_3b_insufficient_time() -> None:
    req = _base_request(time_hours=0.25, sample_count=2000)
    res = select_training(req)
    assert res.decision == "insufficient_resources"
    assert res.reasons
    assert res.cheaper_alternative


def test_selector_scenario_4_llm_qlora_sft() -> None:
    req = _base_request(
        hardware_vram_gb=16.0,
        sample_count=2000,
        has_labels=True,
        label_type="sft",
        tried_prompting_or_rag=True,
    )
    res = select_training(req)
    assert res.decision == "train"
    assert res.recommended_method == "qlora"
    assert "sft" in res.supporting_methods
    assert res.cheaper_alternative
    assert res.rejected_options
    assert res.risks
    assert res.rule_ids


def test_selector_scenario_5_llm_preference_pairs_dpo_and_orpo() -> None:
    req_dpo = _base_request(
        hardware_vram_gb=24.0,
        label_type="preference_pairs",
        tried_prompting_or_rag=True,
    )
    res_dpo = select_training(req_dpo)
    assert res_dpo.decision == "train"
    assert res_dpo.recommended_method == "dpo"

    req_orpo = _base_request(
        hardware_vram_gb=12.0,
        label_type="preference_pairs",
        tried_prompting_or_rag=True,
    )
    res_orpo = select_training(req_orpo)
    assert res_orpo.decision == "train"
    assert res_orpo.recommended_method == "orpo"


def test_selector_scenario_6_vision_3d_segmentation_sensitive_data() -> None:
    req = _base_request(
        goal="Segmentacja struktur na wolumenach obrazu 3D",
        success_metric="Dice >= 0.85",
        data_type="vision_medical",
        sample_count=400,
        has_labels=True,
        label_type="segmentation",
        hardware_vram_gb=24.0,
        privacy_level="medical",
    )
    res = select_training(req)
    assert res.decision == "train"
    assert res.recommended_method == "vision_segmentation"
    assert res.method_status == "szablon nieprzetestowany"
    joined_risks = " ".join(res.risks)
    assert "RODO" in joined_risks
    assert any("wrażliw" in r for r in res.risks)
    assert any("MONAI" in r for r in res.reasons + res.risks)


def test_selector_scenario_7_tabular_gbdt() -> None:
    req = _base_request(
        goal="Predykcja rezygnacji klienta (churn)",
        success_metric="ROC-AUC >= 0.82",
        data_type="tabular",
        sample_count=50000,
        has_labels=True,
        label_type="classification",
        hardware_vram_gb=0.0,
        gpu_count=0,
    )
    res = select_training(req)
    assert res.decision == "train"
    assert res.recommended_method == "tabular_gbdt"
    assert res.cheaper_alternative is not None
    assert res.rejected_options


def test_selector_scenario_8_paid_gpu_without_consent_blocked() -> None:
    req = _base_request(
        hardware_vram_gb=0.0,
        gpu_count=0,
        budget_usd=50.0,
        budget_consent=False,
        needs_cloud_gpu=True,
    )
    res = select_training(req)
    assert res.decision == "insufficient_resources"
    assert res.paid_gpu_consent_required is True
    assert "budget_consent" in res.missing_inputs


def test_selector_scenario_8b_paid_gpu_without_budget_cap_blocked() -> None:
    req = _base_request(
        hardware_vram_gb=0.0,
        gpu_count=0,
        budget_usd=0.0,
        budget_consent=True,
        needs_cloud_gpu=True,
    )
    res = select_training(req)
    assert res.decision == "insufficient_resources"
    assert res.paid_gpu_consent_required is True
    assert "budget_usd" in res.missing_inputs


def test_selector_evaluates_external_yaml_rules(tmp_path: Path) -> None:
    custom_rules = {
        "version": 1,
        "required_inputs": ["goal", "data_type"],
        "rules": [
            {
                "id": "CUSTOM_TEST_RULE",
                "priority": 1,
                "mode": "terminal",
                "description": "Testowa reguła z zewnętrznego pliku YAML.",
                "when": {
                    "all": [
                        {"field": "data_type", "op": "eq", "value": "llm"},
                    ]
                },
                "then": {
                    "decision": "dont_train",
                    "recommended_method": "rag",
                    "cheaper_alternative": "Statyczny słownik",
                    "reasons": ["Wybrano regułę z niestandardowego YAML."],
                    "rejected_options": ["SFT"],
                    "risks": ["Brak"],
                },
            }
        ],
    }
    rules_file = tmp_path / "custom_rules.yaml"
    rules_file.write_text(yaml.safe_dump(custom_rules, allow_unicode=True), encoding="utf-8")

    req = SelectionRequest(goal="Test", data_type="llm")
    res = select_training(req, rules_path=rules_file)
    assert res.decision == "dont_train"
    assert res.recommended_method == "rag"
    assert res.rule_ids == ["CUSTOM_TEST_RULE"]
