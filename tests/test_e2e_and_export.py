"""Testy eksportu modelu, pelnego przykladu E2E oraz skryptow pomocniczych."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from transformers import AutoModelForCausalLM

from mltk.examples.run_e2e_tiny import run_e2e_example
from mltk.exporter import export_and_verify
from mltk.trainer import TrainConfig, run_training

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_export_and_verify_merges_and_runs_inference(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    train_file = data_dir / "train.jsonl"
    val_file = data_dir / "val.jsonl"

    rows = [
        {"prompt": f"Instrukcja {i}: napisz skrot ML.", "completion": "Uczenie maszynowe."}
        for i in range(10)
    ]
    train_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    val_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows[:4]) + "\n",
        encoding="utf-8",
    )

    run_dir = tmp_path / "run"
    result = run_training(
        TrainConfig(
            run_dir=run_dir,
            train_file=train_file,
            val_file=val_file,
            max_steps=4,
            batch_size=2,
            checkpoint_every=2,
            eval_every=2,
        )
    )
    assert result["status"] == "completed"

    export_dir = tmp_path / "exported_model"
    report = export_and_verify(
        run_dir=run_dir,
        export_dir=export_dir,
        sample_prompt="Instrukcja: napisz skrot ML.\nOdpowiedz:",
    )

    assert report["verified"] is True
    assert report["merged_model_path"] == str(export_dir)
    assert (export_dir / "model.safetensors").exists()
    assert (export_dir / "config.json").exists()
    assert (export_dir / "export_manifest.json").exists()
    assert (export_dir / "GGUF_EXPORT.md").exists()
    assert isinstance(report["generated_text"], str)
    assert len(report["generated_text"]) > 0

    # Swieze zaladowanie wyeksportowanego modelu z dysku przez transformers.
    reloaded = AutoModelForCausalLM.from_pretrained(export_dir)
    assert reloaded is not None


def test_run_e2e_example_completes_full_cycle(tmp_path: Path) -> None:
    work_dir = tmp_path / "e2e_demo"
    summary = run_e2e_example(work_dir)

    assert summary["status"] == "ok"
    assert summary["dataset_gate"] in {"gotowy", "z zastrzeżeniami"}
    assert summary["smoke_test"]["status"] == "smoke_ok"
    assert summary["resume_parity"]["passed"] is True
    assert summary["resume_parity"]["max_weight_diff"] < 1e-5
    assert summary["training"]["status"] == "completed"
    assert (work_dir / "train_run" / "DONE").exists()
    assert summary["evaluation"]["baseline_val_loss"] > 0
    assert summary["evaluation"]["final_val_loss"] > 0
    assert summary["export"]["verified"] is True
    assert Path(summary["export"]["merged_model_path"]).joinpath("model.safetensors").exists()


def test_shell_scripts_syntax_executable_and_dry_run() -> None:
    install_sh = REPO_ROOT / "scripts" / "install.sh"
    train_ctl_sh = REPO_ROOT / "scripts" / "train_ctl.sh"

    for script in (install_sh, train_ctl_sh):
        assert script.exists(), f"Brak skryptu {script}"
        assert os.access(script, os.X_OK), f"Skrypt {script} nie ma bitu +x"
        check = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, f"Blad skladni w {script}: {check.stderr}"

    dry_run = subprocess.run(
        [str(install_sh), "--dry-run", "cpu"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_run.returncode == 0, f"install.sh --dry-run cpu blad: {dry_run.stderr}"
    assert "torch==2.15.0" in dry_run.stdout

    help_ctl = subprocess.run(
        [str(train_ctl_sh), "help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_ctl.returncode == 0
    assert "start" in help_ctl.stdout and "resume" in help_ctl.stdout and "75" in help_ctl.stdout
