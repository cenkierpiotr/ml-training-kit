"""Adapter weight-free (DSPy / GEPA) dzialajacy bez GPU jako Krok 0."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
from typing import Any

from mltk.adapters.base import AdapterValidation, RunSpec, TrainingAdapter
from mltk.contracts import (
    EvalReportArtifact,
    ExportReportArtifact,
    load_artifact,
    write_artifact,
    write_json_atomic,
)
from mltk.doctor import HardwareProfile


class DspyGepaAdapter(TrainingAdapter):
    """Adapter optymalizacji promptow i programow LLM bez aktualizacji wag."""

    adapter_id = "dspy_gepa"
    display_name = "DSPy / GEPA (Weight-Free Prompt Optimization)"
    modalities = ("text",)
    methods = ("dspy_gepa", "prompting", "autoresearch_loop")
    trust_tier = "verified_cpu"
    runtime_env = "uv:backends/pack-weightfree"

    def validate(self, spec: RunSpec, hw: HardwareProfile) -> AdapterValidation:
        errors: list[str] = []
        warnings: list[str] = []
        if not Path(spec.train_file).is_file():
            errors.append(f"Brak pliku treningowego: {spec.train_file}")
        if not Path(spec.val_file).is_file():
            errors.append(f"Brak pliku walidacyjnego: {spec.val_file}")
        if spec.modality not in self.modalities:
            errors.append(f"Adapter {self.adapter_id} obsluguje wylacznie modalnosc text.")
        return AdapterValidation(ok=not errors, errors=errors, warnings=warnings)

    def materialize(self, spec: RunSpec, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(run_dir / "spec.json", spec.model_dump())
        cfg_path = run_dir / "dspy_config.json"
        write_json_atomic(
            cfg_path,
            {
                "adapter_id": self.adapter_id,
                "method": spec.method,
                "train_file": spec.train_file,
                "val_file": spec.val_file,
                "hyperparams": spec.hyperparams,
            },
        )
        return cfg_path

    def build_command(self, run_dir: Path, resume: bool = False) -> list[str]:
        return [sys.executable, "-m", "mltk.adapters._runner_dspy", "--run-dir", str(run_dir)]

    def parse_state(self, run_dir: Path) -> dict[str, Any]:
        prog_path = run_dir / "prompt_program.json"
        if prog_path.is_file():
            import json

            return json.loads(prog_path.read_text(encoding="utf-8"))
        return {"status": "not_started"}

    def evaluate(self, run_dir: Path) -> EvalReportArtifact:
        return load_artifact(run_dir / "eval_report.json", EvalReportArtifact)

    def export(self, run_dir: Path, export_dir: Path) -> ExportReportArtifact:
        export_dir.mkdir(parents=True, exist_ok=True)
        src = run_dir / "prompt_program.json"
        dst = export_dir / "prompt_program.json"
        shutil.copy2(src, dst)
        eval_rep = self.evaluate(run_dir)
        artifact = ExportReportArtifact(
            artifact_format="dspy_program_json",
            output_path=str(dst),
            post_quant_metrics=dict(eval_rep.candidate_metrics),
            max_regression_pct=0.0,
            regression_pct=0.0,
            smoke_passed=dst.is_file(),
        )
        write_artifact(run_dir, "export_report.json", artifact)
        return artifact
