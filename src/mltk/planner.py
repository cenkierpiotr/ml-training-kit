"""Planer konfiguracji treningu pod sprzęt, cel, czas i budżet dla ml-training-kit."""

from __future__ import annotations

import copy
import math
from typing import Any, Literal

from pydantic import BaseModel, Field

from mltk.doctor import HardwareProfile

QualityProfile = Literal["szybki test", "zbalansowany", "najlepsza jakość"]

OOM_FALLBACK_ORDER: list[str] = [
    "1. Obniż micro_batch_size o połowę (min. 1).",
    "2. Zwiększ grad_accum_steps dwukrotnie, aby zachować efektywny batch.",
    "3. Włącz gradient_checkpointing=True.",
    "4. Skróć seq_len o połowę (min. 256).",
    "5. Obniż rangę LoRA (lora_r) o połowę (min. 4).",
]

OOM_FINGERPRINT_NOTE: str = (
    "Uwaga: zmiana konfiguracji po OOM (batch, seq_len, lora_r, gradient checkpointing) "
    "zmienia fingerprint treningu. Po redukcji uruchom trening w NOWYM katalogu run_dir "
    "albo świadomie zrestartuj od zera; mini-silnik przy wznowieniu odrzuci niezgodny "
    "fingerprint (ResumeError), nigdy nie dokończy starego biegu po cichu."
)


class PlanRequest(BaseModel):
    """Parametry wejściowe do zaplanowania konfiguracji treningu."""

    hardware: HardwareProfile
    profile: QualityProfile
    model_params_b: float = Field(gt=0.0)
    method: str = "qlora"
    dataset_rows: int = Field(gt=0)
    avg_tokens: int = Field(gt=0)
    time_budget_hours: float = Field(gt=0.0)
    cost_budget_usd: float = Field(default=0.0, ge=0.0)
    budget_consent: bool = False


class TrainingPlan(BaseModel):
    """Zaplanowana konfiguracja treningu z szacunkami zasobów i kompromisami."""

    framework: str
    method: str
    precision: str
    micro_batch_size: int
    grad_accum_steps: int
    seq_len: int
    learning_rate: float
    lr_scheduler: str
    epochs: int
    eval_every_steps: int
    checkpoint_every_steps: int
    estimated_vram_gb: float
    estimated_hours: float
    uncertainty_note: str
    fits_hardware: bool
    fits_time: bool
    compromises: list[str] = Field(default_factory=list)
    oom_fallback_order: list[str] = Field(default_factory=lambda: list(OOM_FALLBACK_ORDER))
    cloud_gate_required: bool = False
    total_steps: int = 1
    lora_r: int | None = None
    gradient_checkpointing: bool = True


def _next_power_of_two(value: int, *, minimum: int, maximum: int) -> int:
    clamped = max(minimum, min(value, maximum))
    power = minimum
    while power < clamped and power * 2 <= maximum:
        power *= 2
    return min(power, maximum)


def _normalize_method(raw_method: str, hardware: HardwareProfile, model_params_b: float) -> str:
    method = raw_method.strip().lower()
    if method in {"auto", "sft"}:
        if hardware.accelerator == "cpu":
            return "lora"
        if hardware.vram_gb <= 24.0 or model_params_b >= 13.0:
            return "qlora"
        return "lora"
    return method


def _estimate_vram_gb(
    *,
    method: str,
    model_params_b: float,
    micro_batch_size: int,
    seq_len: int,
    framework: str,
    gpu_count: int,
) -> float:
    activation_gb = 0.00045 * micro_batch_size * seq_len * math.sqrt(model_params_b)
    if framework == "unsloth":
        activation_gb *= 0.72

    if method == "qlora":
        weights_gb = 0.62 * model_params_b
        opt_and_adapter_gb = 0.14 * model_params_b
        overhead_gb = 1.1 if framework == "unsloth" else 1.6
    elif method in {"lora", "dpo", "orpo", "grpo"}:
        weights_gb = 2.05 * model_params_b
        opt_and_adapter_gb = 0.28 * model_params_b
        overhead_gb = 1.8
    elif method == "full_ft":
        # bf16 wagi + gradienty + optymalizator 8-bit z gradient checkpointing
        weights_gb = 2.05 * model_params_b
        opt_and_adapter_gb = 6.2 * model_params_b
        overhead_gb = 2.5
    else:
        weights_gb = 1.2 * model_params_b
        opt_and_adapter_gb = 0.3 * model_params_b
        overhead_gb = 1.6

    total = weights_gb + opt_and_adapter_gb + activation_gb + overhead_gb
    # Przy wielu GPU pamięć rozkłada się częściowo (FSDP/DeepSpeed) z narzutem komunikacji
    if gpu_count > 1:
        total = (total / gpu_count) * 1.15
    return round(total, 2)


def _estimate_tokens_per_sec(hardware: HardwareProfile, model_params_b: float, method: str) -> float:
    if hardware.accelerator == "cpu":
        return max(15.0, 120.0 / max(0.5, model_params_b))

    gpu_count = max(1, hardware.gpu_count)
    if hardware.accelerator == "mps":
        base_tps = 700.0
    elif hardware.vram_gb >= 70.0:
        base_tps = 9000.0
    elif hardware.vram_gb >= 20.0:
        base_tps = 4200.0
    elif hardware.vram_gb >= 12.0:
        base_tps = 2400.0
    else:
        base_tps = 1500.0

    size_factor = 7.0 / max(1.0, model_params_b)
    method_factor = 0.85 if method == "qlora" else (0.75 if method == "full_ft" else 1.0)
    multi_gpu_factor = 1.0 + 0.82 * (gpu_count - 1)
    return max(50.0, base_tps * size_factor * method_factor * multi_gpu_factor)


def build_training_plan(req: PlanRequest) -> TrainingPlan:
    """Buduje konfigurację treningu dopasowaną do sprzętu, profilu jakości, czasu i budżetu."""
    hw = req.hardware
    method = _normalize_method(req.method, hw, req.model_params_b)

    # Dobór frameworka i precyzji
    if hw.accelerator == "cpu":
        framework = "trl_peft_cpu"
        precision = "fp32"
    elif hw.accelerator == "mps":
        framework = "unsloth_mps"
        precision = "fp16"
    else:
        if hw.vram_gb <= 12.0:
            framework = "unsloth"
        else:
            framework = "axolotl"

        compute_prec = "bf16" if hw.bf16_supported else "fp16"
        if method == "qlora":
            precision = f"nf4+{compute_prec}"
        else:
            precision = compute_prec

    # Parametry zależne od profilu jakości
    if req.profile == "szybki test":
        epochs = 1
        max_profile_seq = 1024
        lora_r = None if method == "full_ft" else 8
        eval_splits_per_run = 4
    elif req.profile == "zbalansowany":
        epochs = 3
        max_profile_seq = 2048
        lora_r = None if method == "full_ft" else 16
        eval_splits_per_run = 6
    else:
        epochs = 5
        max_profile_seq = 4096
        lora_r = None if method == "full_ft" else 32
        eval_splits_per_run = 10

    if hw.accelerator == "cpu":
        seq_cap = min(max_profile_seq, 512)
    elif hw.vram_gb <= 12.0:
        seq_cap = min(max_profile_seq, 1024 if req.profile == "szybki test" else 2048)
    else:
        seq_cap = max_profile_seq

    seq_len = _next_power_of_two(req.avg_tokens, minimum=256, maximum=seq_cap)

    # Dobór micro_batch_size i grad_accum_steps (cel efektywnego batcha 16)
    target_effective_batch = 16
    if hw.accelerator == "cpu":
        micro_batch_size = 1
    elif hw.vram_gb >= 70.0 and method != "full_ft":
        micro_batch_size = 4
    elif hw.vram_gb >= 20.0 and method == "qlora":
        micro_batch_size = 2
    else:
        micro_batch_size = 1

    gpu_count = max(1, hw.gpu_count) if hw.accelerator != "cpu" else 1
    grad_accum_steps = max(1, math.ceil(target_effective_batch / (micro_batch_size * gpu_count)))

    # Learning rate i scheduler
    if method == "full_ft":
        learning_rate = 2e-5
    elif method in {"dpo", "orpo", "grpo"}:
        learning_rate = 5e-6
    elif req.profile == "najlepsza jakość":
        learning_rate = 1e-4
    else:
        learning_rate = 2e-4
    lr_scheduler = "cosine"

    # Liczba kroków oraz częstość ewaluacji i checkpointów
    effective_batch = micro_batch_size * grad_accum_steps * gpu_count
    steps_per_epoch = max(1, math.ceil(req.dataset_rows / effective_batch))
    total_steps = max(1, steps_per_epoch * epochs)
    eval_every_steps = max(1, min(100, math.ceil(total_steps / eval_splits_per_run)))
    checkpoint_every_steps = max(1, min(eval_every_steps, 50))

    # Szacunek VRAM i dopasowania sprzętowego
    estimated_vram_gb = _estimate_vram_gb(
        method=method,
        model_params_b=req.model_params_b,
        micro_batch_size=micro_batch_size,
        seq_len=seq_len,
        framework=framework,
        gpu_count=gpu_count,
    )

    if hw.accelerator == "cpu":
        fits_hardware = req.model_params_b <= 0.5 and estimated_vram_gb <= max(1.0, hw.ram_gb * 0.7)
    else:
        fits_hardware = estimated_vram_gb <= (hw.vram_gb * 0.95)

    # Szacunek czasu
    tokens_per_sec = _estimate_tokens_per_sec(hw, req.model_params_b, method)
    total_tokens = req.dataset_rows * min(req.avg_tokens, seq_len) * epochs
    estimated_hours = round(max(0.01, total_tokens / tokens_per_sec / 3600.0), 3)
    fits_time = estimated_hours <= req.time_budget_hours

    # Kompromisy przy przekroczeniu VRAM lub budżetu czasu
    compromises: list[str] = []
    if not fits_hardware:
        if hw.accelerator == "cpu":
            compromises.append(
                "Brak GPU dla tego rozmiaru modelu: użyj małego modelu edukacyjnego (<= 0.5B) lokalnie albo wypożyczonego GPU w chmurze po zgodzie i z limitem kosztów."
            )
        else:
            compromises.append(
                f"Szacowane zapotrzebowanie VRAM ({estimated_vram_gb:.1f} GB) przekracza pamięć GPU ({hw.vram_gb:.1f} GB)."
            )
            if method != "qlora":
                compromises.append("Przejdź na QLoRA 4-bit (np. przez Unsloth), aby znacząco obniżyć użycie VRAM.")
            compromises.append("Wybierz mniejszy model bazowy (np. 3B lub 7B) albo skróć seq_len.")
            compromises.append(
                "Alternatywnie wypożycz mocniejsze GPU w chmurze (wymaga jawnej zgody oraz twardego limitu kosztu)."
            )

    if not fits_time:
        compromises.append(
            f"Szacowany czas treningu ({estimated_hours:.2f} h) przekracza limit czasu ({req.time_budget_hours:.2f} h)."
        )
        compromises.append(
            "Zmniejsz liczbę epok, przełącz profil na 'szybki test', ogranicz liczbę przykładów albo skróć seq_len."
        )

    # Bramka zgody i limitu kosztu dla zasobów płatnych
    paid_without_consent = req.cost_budget_usd > 0.0 and not req.budget_consent
    consent_without_cap = req.budget_consent and req.cost_budget_usd <= 0.0
    needs_cloud_without_approval = (not fits_hardware) and not (req.budget_consent and req.cost_budget_usd > 0.0)
    cloud_gate_required = paid_without_consent or consent_without_cap or needs_cloud_without_approval

    uncertainty_parts = [
        "Szacunki VRAM i czasu przed startem są przybliżone (niepewność +/- 35%).",
        "Wykonaj krótki bieg kalibracyjny (10-20 kroków) i przelicz dokładne ETA oraz koszt funkcją recalibrate_plan.",
    ]
    if hw.accelerator in {"rocm", "mps"}:
        uncertainty_parts.append(
            f"Uwaga: ścieżka sprzętowa {hw.accelerator.upper()} jest oznaczona jako nieprzetestowana lokalnie."
        )
    uncertainty_parts.append(OOM_FINGERPRINT_NOTE)
    uncertainty_note = " ".join(uncertainty_parts)

    return TrainingPlan(
        framework=framework,
        method=method,
        precision=precision,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        seq_len=seq_len,
        learning_rate=learning_rate,
        lr_scheduler=lr_scheduler,
        epochs=epochs,
        eval_every_steps=eval_every_steps,
        checkpoint_every_steps=checkpoint_every_steps,
        estimated_vram_gb=estimated_vram_gb,
        estimated_hours=estimated_hours,
        uncertainty_note=uncertainty_note,
        fits_hardware=fits_hardware,
        fits_time=fits_time,
        compromises=compromises,
        oom_fallback_order=list(OOM_FALLBACK_ORDER),
        cloud_gate_required=cloud_gate_required,
        total_steps=total_steps,
        lora_r=lora_r,
        gradient_checkpointing=True,
    )


def recalibrate_plan(
    plan: TrainingPlan,
    observed_sec_per_step: float,
    observed_peak_vram_gb: float,
    hourly_gpu_cost_usd: float = 0.0,
) -> dict[str, Any]:
    """Przelicza dokładny czas i koszt treningu na podstawie zmierzonego tempa po kalibracji."""
    if observed_sec_per_step <= 0:
        raise ValueError("observed_sec_per_step musi być większe od 0.")
    if observed_peak_vram_gb < 0:
        raise ValueError("observed_peak_vram_gb nie może być ujemne.")
    if hourly_gpu_cost_usd < 0:
        raise ValueError("hourly_gpu_cost_usd nie może być ujemne.")

    estimated_seconds = plan.total_steps * observed_sec_per_step
    estimated_hours = round(estimated_seconds / 3600.0, 4)
    estimated_cost_usd = round(estimated_hours * hourly_gpu_cost_usd, 4)
    peak_vram = round(observed_peak_vram_gb, 2)

    note = (
        f"Skalibrowano na podstawie {observed_sec_per_step:.3f} s/krok dla {plan.total_steps} kroków: "
        f"szacowany czas {estimated_hours:.2f} h, szczytowy VRAM {peak_vram:.2f} GB"
    )
    if hourly_gpu_cost_usd > 0:
        note += f", szacowany koszt {estimated_cost_usd:.2f} USD."
    else:
        note += "."

    return {
        "calibrated": True,
        "total_steps": plan.total_steps,
        "observed_sec_per_step": round(observed_sec_per_step, 4),
        "observed_peak_vram_gb": peak_vram,
        "estimated_seconds": round(estimated_seconds, 2),
        "estimated_hours": estimated_hours,
        "estimated_cost_usd": estimated_cost_usd,
        "note": note,
    }


def apply_oom_step(config: dict[str, Any], step_index: int) -> tuple[dict[str, Any], str]:
    """Stosuje kolejny deterministyczny krok awaryjny OOM i zapisuje wpis w logu zmian."""
    if step_index < 0 or step_index >= len(OOM_FALLBACK_ORDER):
        raise ValueError(
            f"Niepoprawny step_index={step_index}; dozwolony zakres to 0..{len(OOM_FALLBACK_ORDER) - 1}."
        )

    updated = copy.deepcopy(config)
    log_entries = list(updated.get("oom_change_log", []))

    if step_index == 0:
        old_val = int(updated.get("micro_batch_size", 1))
        new_val = max(1, old_val // 2)
        updated["micro_batch_size"] = new_val
        entry = f"OOM krok 1: obniżono micro_batch_size z {old_val} na {new_val}."
    elif step_index == 1:
        old_val = int(updated.get("grad_accum_steps", 1))
        new_val = max(1, old_val * 2)
        updated["grad_accum_steps"] = new_val
        entry = f"OOM krok 2: zwiększono grad_accum_steps z {old_val} na {new_val}."
    elif step_index == 2:
        old_val = bool(updated.get("gradient_checkpointing", False))
        updated["gradient_checkpointing"] = True
        entry = f"OOM krok 3: ustawiono gradient_checkpointing z {old_val} na True."
    elif step_index == 3:
        old_val = int(updated.get("seq_len", 1024))
        new_val = max(256, old_val // 2)
        updated["seq_len"] = new_val
        entry = f"OOM krok 4: skrócono seq_len z {old_val} na {new_val}."
    else:
        old_val = int(updated.get("lora_r", 16))
        new_val = max(4, old_val // 2)
        updated["lora_r"] = new_val
        entry = f"OOM krok 5: obniżono lora_r z {old_val} na {new_val}."

    log_entries.append(entry)
    updated["oom_change_log"] = log_entries
    return updated, entry
