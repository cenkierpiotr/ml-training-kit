"""Adapter tabelaryczny (LightGBM / AutoGluon / TabPFN / GBDT) weryfikowalny w CPU CI."""

from __future__ import annotations

import json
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


class TabularGbdtAdapter(TrainingAdapter):
    """Adapter modeli tabelarycznych z atomowymi checkpointami i SIGTERM=75."""

    adapter_id = "tabular_gbdt"
    display_name = "Tabular GBDT / AutoGluon / TabPFN"
    modalities = ("tabular",)
    methods = ("tabular_gbdt", "tabular_foundation_tabpfn")
    trust_tier = "verified_cpu"
    runtime_env = "uv:backends/pack-tabular"

    def validate(self, spec: RunSpec, hw: HardwareProfile) -> AdapterValidation:
        errors: list[str] = []
        warnings: list[str] = []
        if not Path(spec.train_file).is_file():
            errors.append(f"Brak pliku treningowego: {spec.train_file}")
        if not Path(spec.val_file).is_file():
            errors.append(f"Brak pliku walidacyjnego: {spec.val_file}")
        if spec.modality != "tabular":
            errors.append(f"Adapter {self.adapter_id} wymaga modalnosci 'tabular'.")
        if spec.method == "tabular_foundation_tabpfn":
            warnings.append("TabPFN wymaga opcjonalnego pakietu tabpfn; fallback lokalny uzyje GBDT.")
        return AdapterValidation(ok=not errors, errors=errors, warnings=warnings)

    def materialize(self, spec: RunSpec, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(run_dir / "spec.json", spec.model_dump())
        cfg_path = run_dir / "tabular_config.yaml"
        cfg_lines = [
            f"adapter_id: {self.adapter_id}",
            f"method: {spec.method}",
            f"train_file: {spec.train_file}",
            f"val_file: {spec.val_file}",
            f"target_field: {spec.target_field}",
            f"max_steps: {spec.max_steps}",
            f"seed: {spec.seed}",
        ]
        cfg_path.write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")
        return cfg_path

    def build_command(self, run_dir: Path, resume: bool = False) -> list[str]:
        cmd = [sys.executable, "-m", "mltk.adapters._runner_tabular", "--run-dir", str(run_dir)]
        if resume:
            cmd.append("--resume")
        return cmd

    def parse_state(self, run_dir: Path) -> dict[str, Any]:
        latest = run_dir / "latest.json"
        if latest.is_file():
            return json.loads(latest.read_text(encoding="utf-8"))
        return {"status": "not_started"}

    def evaluate(self, run_dir: Path) -> EvalReportArtifact:
        return load_artifact(run_dir / "eval_report.json", EvalReportArtifact)

    def export(self, run_dir: Path, export_dir: Path) -> ExportReportArtifact:
        export_dir.mkdir(parents=True, exist_ok=True)
        src = run_dir / "tabular_model.json"
        dst = export_dir / "tabular_model.json"
        shutil.copy2(src, dst)
        eval_rep = self.evaluate(run_dir)
        art = ExportReportArtifact(
            artifact_format="tabular_json",
            output_path=str(dst),
            post_quant_metrics=dict(eval_rep.candidate_metrics),
            max_regression_pct=0.0,
            regression_pct=0.0,
            smoke_passed=dst.is_file(),
        )
        write_artifact(run_dir, "export_report.json", art)
        return art
