"""Adapter LLM (TRL / Unsloth / Axolotl) z obsluga CPU E2E oraz konfiguracji GPU."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import yaml

from mltk.adapters.base import AdapterValidation, RunSpec, TrainingAdapter
from mltk.contracts import (
    EvalReportArtifact,
    ExportReportArtifact,
    write_artifact,
    write_json_atomic,
)
from mltk.doctor import HardwareProfile

_GPU_ONLY_METHODS = {"qlora", "dpo", "grpo", "dr_grpo", "dapo", "on_policy_distillation", "orpo"}


class TrlLlmAdapter(TrainingAdapter):
    """Adapter dla LLM: sciezka CPU (lora E2E) oraz szablony TRL/Axolotl/Unsloth na GPU."""

    adapter_id = "trl_llm"
    display_name = "TRL / Unsloth / Axolotl (LLM SFT, DPO, Dr.GRPO, OPD)"
    modalities = ("text", "multimodal")
    methods = ("lora", "sft", "qlora", "dpo", "orpo", "grpo", "dr_grpo", "dapo", "on_policy_distillation")
    trust_tier = "verified_cpu"
    runtime_env = "uv:backends/pack-llm"

    def validate(self, spec: RunSpec, hw: HardwareProfile) -> AdapterValidation:
        errors: list[str] = []
        warnings: list[str] = []
        if not Path(spec.train_file).is_file():
            errors.append(f"Brak pliku treningowego: {spec.train_file}")
        if not Path(spec.val_file).is_file():
            errors.append(f"Brak pliku walidacyjnego: {spec.val_file}")

        if spec.method in _GPU_ONLY_METHODS and hw.accelerator == "cpu":
            errors.append(
                f"Metoda '{spec.method}' wymaga GPU (obecnie wykryto CPU). "
                "Na CPU uzyj metody 'lora' (tiny E2E) lub 'dspy_gepa'."
            )
        elif spec.method in _GPU_ONLY_METHODS:
            warnings.append(
                f"Metoda '{spec.method}' na GPU ma status 'runnable' (wymaga smoke testu na docelowym GPU)."
            )
        return AdapterValidation(ok=not errors, errors=errors, warnings=warnings)

    def materialize(self, spec: RunSpec, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(run_dir / "spec.json", spec.model_dump())

        is_gpu_method = spec.method in _GPU_ONLY_METHODS
        cfg_payload = {
            "adapter_id": self.adapter_id,
            "method": spec.method,
            "trust_tier": "runnable" if is_gpu_method else "verified_cpu",
            "model_name_or_path": spec.model_name_or_path or "offline_tiny_gpt2",
            "train_file": spec.train_file,
            "val_file": spec.val_file,
            "max_steps": spec.max_steps,
            "seed": spec.seed,
            "hyperparams": spec.hyperparams,
            "runtime_env": self.runtime_env,
        }
        cfg_path = run_dir / "trl_config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg_payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return cfg_path

    def build_command(self, run_dir: Path, resume: bool = False) -> list[str]:
        spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
        hp = spec.get("hyperparams", {})
        cmd = [
            sys.executable,
            "-m",
            "mltk.trainer",
            "--run-dir",
            str(run_dir),
            "--train-file",
            str(spec["train_file"]),
            "--val-file",
            str(spec["val_file"]),
            "--max-steps",
            str(spec.get("max_steps", 10)),
            "--seed",
            str(spec.get("seed", 42)),
            "--batch-size",
            str(hp.get("batch_size", 2)),
            "--lr",
            str(hp.get("lr", 5e-4)),
            "--checkpoint-every",
            str(hp.get("checkpoint_every", 2)),
            "--eval-every",
            str(hp.get("eval_every", 2)),
        ]
        if spec.get("model_name_or_path"):
            cmd.extend(["--model-name-or-path", str(spec["model_name_or_path"])])
        if resume:
            cmd.append("--resume")
        return cmd

    def parse_state(self, run_dir: Path) -> dict[str, Any]:
        latest = run_dir / "latest.json"
        if latest.is_file():
            return json.loads(latest.read_text(encoding="utf-8"))
        return {"status": "not_started"}

    def evaluate(self, run_dir: Path) -> EvalReportArtifact:
        baseline = json.loads((run_dir / "baseline.json").read_text(encoding="utf-8"))
        best_path = run_dir / "best_metric.json"
        if best_path.is_file():
            best = json.loads(best_path.read_text(encoding="utf-8"))
            cand_loss = float(best.get("val_loss", baseline["val_loss"]))
        else:
            cand_loss = float(baseline["val_loss"])
        base_loss = float(baseline["val_loss"])
        delta_loss = round(cand_loss - base_loss, 6)
        decision = "PROMOTE" if cand_loss <= base_loss else "REJECT"
        artifact = EvalReportArtifact(
            modality="text",
            evaluator="trl_llm_val_loss",
            primary_metric="val_loss",
            baseline_metrics={"val_loss": base_loss},
            candidate_metrics={"val_loss": cand_loss},
            delta={"val_loss": delta_loss},
            decision=decision,  # type: ignore[arg-type]
            reason=f"val_loss={cand_loss:.6f} vs baseline={base_loss:.6f}.",
        )
        write_artifact(run_dir, "eval_report.json", artifact)
        return artifact

    def export(self, run_dir: Path, export_dir: Path) -> ExportReportArtifact:
        from mltk.exporter import export_and_verify

        manifest = export_and_verify(run_dir=run_dir, export_dir=export_dir)
        artifact = ExportReportArtifact(
            artifact_format="safetensors_merged",
            output_path=str(manifest["merged_model_path"]),
            post_quant_metrics={"logits_finite": 1.0 if manifest.get("logits_finite") else 0.0},
            max_regression_pct=0.0,
            regression_pct=0.0,
            smoke_passed=bool(manifest.get("verified", False)),
        )
        write_artifact(run_dir, "export_report.json", artifact)
        return artifact
