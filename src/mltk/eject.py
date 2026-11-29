"""Eksport czystego, samodzielnego projektu treningowego bez lock-inu na mltk (mltk eject)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

from mltk.contracts import write_json_atomic

_EJECT_DEPS: dict[str, list[str]] = {
    "dspy_gepa": ["dspy>=2.6.0", "pydantic>=2.0"],
    "tabular_gbdt": ["lightgbm>=4.0", "scikit-learn>=1.5"],
    "trl_llm": ["torch>=2.4", "transformers>=4.48", "trl>=0.14", "peft>=0.13", "datasets>=3.0"],
    "vision_timm": ["torch>=2.4", "timm>=1.0", "monai>=1.4"],
    "diffusion_flow": ["torch>=2.4", "diffusers>=0.32", "accelerate>=1.0", "peft>=0.13"],
    "embeddings_st": ["sentence-transformers>=3.0", "torch>=2.4"],
    "timeseries_chronos": ["chronos-forecasting>=1.4", "torch>=2.4"],
    "audio_whisper": ["transformers>=4.48", "torchaudio>=2.4", "datasets>=3.0"],
    "agentic_rl_verl": ["verl>=0.3", "ray>=2.40", "vllm>=0.7"],
    "pretrain_torchtitan": ["torch>=2.5", "torchtitan"],
    "robotics_lerobot": ["lerobot>=0.1"],
    "graph_sciml": ["torch-geometric>=2.6", "dowhy>=0.11"],
}


def eject_run_project(run_dir: Path | str, out_dir: Path | str) -> dict[str, Any]:
    """Tworzy niezalezny katalog projektu na podstawie zmaterializowanego biegu."""
    src = Path(run_dir)
    dst = Path(out_dir)
    if not src.exists():
        raise FileNotFoundError(f"Katalog biegu nie istnieje: {src}")

    dst.mkdir(parents=True, exist_ok=True)
    spec_path = src / "spec.json"
    spec: dict[str, Any] = {}
    if spec_path.is_file():
        spec = json.loads(spec_path.read_text(encoding="utf-8"))

    adapter_id = str(spec.get("adapter_id", "trl_llm"))
    method = str(spec.get("method", "lora"))
    modality = str(spec.get("modality", "text"))

    copied_files: list[str] = []
    for candidate in (
        "spec.json",
        "dataset_gate.json",
        "train_manifest.json",
        "eval_report.json",
        "export_report.json",
        "trl_config.yaml",
        "tabular_config.yaml",
        "dspy_config.json",
        f"{adapter_id}_config.yaml",
    ):
        p = src / candidate
        if p.is_file():
            shutil.copy2(p, dst / candidate)
            copied_files.append(candidate)

    deps = _EJECT_DEPS.get(adapter_id, ["pyyaml>=6.0", "pydantic>=2.0"])
    deps_toml = ",\n".join(f'    "{d}"' for d in deps)
    pyproject_content = (
        "[project]\n"
        f'name = "ejected-{adapter_id.replace("_", "-")}-run"\n'
        'version = "0.1.0"\n'
        'requires-python = ">=3.11"\n'
        "dependencies = [\n"
        f"{deps_toml},\n"
        "]\n"
    )
    (dst / "pyproject.toml").write_text(pyproject_content, encoding="utf-8")

    run_sh = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'echo "Standalone project ejected from {src.name} (adapter={adapter_id}, method={method})"\n'
        'uv sync\n'
        'echo "Gotowe srodowisko uv. Uruchom swoj skrypt lub konfiguracje z tego katalogu."\n'
    )
    run_sh_path = dst / "run.sh"
    run_sh_path.write_text(run_sh, encoding="utf-8")
    run_sh_path.chmod(0o755)

    readme_content = (
        f"# Standalone Training Project ({adapter_id} / {method})\n\n"
        "Projekt wyeksportowany przez `mltk eject` bez zaleznosci od `ml-training-kit`.\n\n"
        f"- Adapter: `{adapter_id}`\n"
        f"- Metoda: `{method}`\n"
        f"- Modalnosc: `{modality}`\n\n"
        "## Uruchomienie\n\n"
        "```bash\n"
        "uv sync\n"
        "bash run.sh\n"
        "```\n"
    )
    (dst / "README.md").write_text(readme_content, encoding="utf-8")

    summary = {
        "source_run_dir": str(src),
        "ejected_dir": str(dst),
        "adapter_id": adapter_id,
        "method": method,
        "modality": modality,
        "copied_files": copied_files,
        "generated_files": ["pyproject.toml", "run.sh", "README.md"],
    }
    write_json_atomic(dst / "eject_manifest.json", summary)
    return summary
