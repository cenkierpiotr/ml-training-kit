from __future__ import annotations

import json
import pytest

from mltk.doctor import HardwareProfile
from mltk.planner import (
    PlanRequest,
    TrainingPlan,
    apply_oom_step,
    build_training_plan,
    recalibrate_plan,
)


def _hw(
    *,
    accelerator: str = "cuda",
    gpu_count: int = 1,
    gpu_name: str | None = "NVIDIA RTX 4090",
    vram_gb: float = 24.0,
    bf16_supported: bool = True,
    ram_gb: float = 32.0,
) -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        python_version="3.12.3",
        cpu_cores=8,
        ram_gb=ram_gb,
        free_disk_gb=200.0,
        accelerator=accelerator,  # type: ignore[arg-type]
        gpu_count=gpu_count,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        bf16_supported=bf16_supported,
    )


def test_hardware_profiles_pick_expected_framework_and_precision() -> None:
    cpu_plan = build_training_plan(
        PlanRequest(
            hardware=_hw(accelerator="cpu", gpu_count=0, gpu_name=None, vram_gb=0.0, bf16_supported=False),
            profile="szybki test",
            model_params_b=7.0,
            method="qlora",
            dataset_rows=500,
            avg_tokens=512,
            time_budget_hours=2.0,
            cost_budget_usd=0.0,
            budget_consent=False,
        )
    )
    assert isinstance(cpu_plan, TrainingPlan)
    assert cpu_plan.fits_hardware is False
    assert cpu_plan.compromises

    gpu8_plan = build_training_plan(
        PlanRequest(
            hardware=_hw(gpu_name="NVIDIA RTX 3070", vram_gb=8.0, bf16_supported=True),
            profile="zbalansowany",
            model_params_b=7.0,
            method="qlora",
            dataset_rows=1000,
            avg_tokens=512,
            time_budget_hours=4.0,
            cost_budget_usd=0.0,
            budget_consent=False,
        )
    )
    assert gpu8_plan.framework == "unsloth"
    assert gpu8_plan.method == "qlora"
    assert "nf4" in gpu8_plan.precision
    assert gpu8_plan.fits_hardware is True

    gpu24_plan = build_training_plan(
        PlanRequest(
            hardware=_hw(gpu_name="NVIDIA RTX 4090", vram_gb=24.0, bf16_supported=True),
            profile="zbalansowany",
            model_params_b=7.0,
            method="qlora",
            dataset_rows=2000,
            avg_tokens=1024,
            time_budget_hours=6.0,
            cost_budget_usd=0.0,
            budget_consent=False,
        )
    )
    assert gpu24_plan.framework == "axolotl"
    assert "bf16" in gpu24_plan.precision
    assert gpu24_plan.fits_hardware is True
    assert gpu24_plan.cloud_gate_required is False

    a100_plan = build_training_plan(
        PlanRequest(
            hardware=_hw(gpu_name="NVIDIA A100 80GB", vram_gb=80.0, bf16_supported=True),
            profile="najlepsza jakość",
            model_params_b=7.0,
            method="full_ft",
            dataset_rows=2000,
            avg_tokens=1024,
            time_budget_hours=12.0,
            cost_budget_usd=0.0,
            budget_consent=False,
        )
    )
    assert a100_plan.framework == "axolotl"
    assert a100_plan.method == "full_ft"
    assert a100_plan.precision == "bf16"
    assert a100_plan.fits_hardware is True


def test_quality_profiles_adjust_epochs_seq_len_and_eval_cadence() -> None:
    hw24 = _hw(vram_gb=24.0, bf16_supported=True)
    common = dict(
        hardware=hw24,
        model_params_b=7.0,
        method="qlora",
        dataset_rows=2000,
        avg_tokens=1500,
        time_budget_hours=24.0,
        cost_budget_usd=0.0,
        budget_consent=False,
    )
    fast = build_training_plan(PlanRequest(profile="szybki test", **common))
    balanced = build_training_plan(PlanRequest(profile="zbalansowany", **common))
    best = build_training_plan(PlanRequest(profile="najlepsza jakość", **common))

    assert fast.epochs < balanced.epochs < best.epochs
    assert fast.seq_len <= balanced.seq_len <= best.seq_len
    assert fast.uncertainty_note.strip() != ""
    assert "przybliżon" in fast.uncertainty_note.lower() or "kalibrac" in fast.uncertainty_note.lower()
    assert "\u2014" not in json.dumps(best.model_dump(), ensure_ascii=False)


def test_recalibrate_plan_computes_exact_eta_and_cost() -> None:
    plan = build_training_plan(
        PlanRequest(
            hardware=_hw(vram_gb=24.0),
            profile="zbalansowany",
            model_params_b=7.0,
            method="qlora",
            dataset_rows=1600,
            avg_tokens=512,
            time_budget_hours=10.0,
            cost_budget_usd=25.0,
            budget_consent=True,
        )
    )
    calibrated = recalibrate_plan(
        plan,
        observed_sec_per_step=1.8,
        observed_peak_vram_gb=14.2,
        hourly_gpu_cost_usd=1.5,
    )
    expected_hours = round((plan.total_steps * 1.8) / 3600.0, 4)
    expected_cost = round(expected_hours * 1.5, 4)
    assert calibrated["calibrated"] is True
    assert calibrated["estimated_hours"] == pytest.approx(expected_hours, rel=1e-4)
    assert calibrated["estimated_cost_usd"] == pytest.approx(expected_cost, rel=1e-4)
    assert calibrated["observed_peak_vram_gb"] == pytest.approx(14.2, rel=1e-4)


def test_unfitting_vram_or_time_flags_false_and_suggests_compromises() -> None:
    too_big = build_training_plan(
        PlanRequest(
            hardware=_hw(gpu_name="NVIDIA RTX 3070", vram_gb=8.0),
            profile="zbalansowany",
            model_params_b=70.0,
            method="full_ft",
            dataset_rows=2000,
            avg_tokens=1024,
            time_budget_hours=2.0,
            cost_budget_usd=0.0,
            budget_consent=False,
        )
    )
    assert too_big.fits_hardware is False
    assert too_big.compromises

    too_slow = build_training_plan(
        PlanRequest(
            hardware=_hw(gpu_name="NVIDIA RTX 4090", vram_gb=24.0),
            profile="najlepsza jakość",
            model_params_b=7.0,
            method="qlora",
            dataset_rows=50000,
            avg_tokens=2048,
            time_budget_hours=0.25,
            cost_budget_usd=0.0,
            budget_consent=False,
        )
    )
    assert too_slow.fits_time is False
    assert too_slow.compromises


def test_cloud_gate_required_without_consent_or_budget_cap() -> None:
    no_consent = build_training_plan(
        PlanRequest(
            hardware=_hw(vram_gb=24.0),
            profile="zbalansowany",
            model_params_b=7.0,
            method="qlora",
            dataset_rows=1000,
            avg_tokens=512,
            time_budget_hours=5.0,
            cost_budget_usd=20.0,
            budget_consent=False,
        )
    )
    assert no_consent.cloud_gate_required is True

    no_cap = build_training_plan(
        PlanRequest(
            hardware=_hw(vram_gb=24.0),
            profile="zbalansowany",
            model_params_b=7.0,
            method="qlora",
            dataset_rows=1000,
            avg_tokens=512,
            time_budget_hours=5.0,
            cost_budget_usd=0.0,
            budget_consent=True,
        )
    )
    assert no_cap.cloud_gate_required is True

    approved = build_training_plan(
        PlanRequest(
            hardware=_hw(vram_gb=24.0),
            profile="zbalansowany",
            model_params_b=7.0,
            method="qlora",
            dataset_rows=1000,
            avg_tokens=512,
            time_budget_hours=5.0,
            cost_budget_usd=20.0,
            budget_consent=True,
        )
    )
    assert approved.cloud_gate_required is False


def test_apply_oom_step_follows_deterministic_order_and_logs_changes() -> None:
    cfg = {
        "micro_batch_size": 4,
        "grad_accum_steps": 4,
        "gradient_checkpointing": False,
        "seq_len": 2048,
        "lora_r": 16,
    }
    original = dict(cfg)

    cfg1, log0 = apply_oom_step(cfg, 0)
    assert cfg == original  # bez mutacji wejścia
    assert cfg1["micro_batch_size"] == 2
    assert "micro_batch_size" in log0

    cfg2, log1 = apply_oom_step(cfg1, 1)
    assert cfg2["grad_accum_steps"] == 8
    assert "grad_accum_steps" in log1

    cfg3, log2 = apply_oom_step(cfg2, 2)
    assert cfg3["gradient_checkpointing"] is True
    assert "gradient_checkpointing" in log2

    cfg4, log3 = apply_oom_step(cfg3, 3)
    assert cfg4["seq_len"] == 1024
    assert "seq_len" in log3

    cfg5, log4 = apply_oom_step(cfg4, 4)
    assert cfg5["lora_r"] == 8
    assert "lora_r" in log4
    assert len(cfg5["oom_change_log"]) == 5

    with pytest.raises(ValueError):
        apply_oom_step(cfg5, 5)
