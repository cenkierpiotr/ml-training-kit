"""Testy odpornego silnika treningowego: atomowe checkpointy, SIGTERM=75, strict resume i parity."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file as load_safetensors

from mltk.trainer import EXIT_PAUSED, ResumeError, TrainConfig, run_training


def _write_tiny_dataset(base_dir: Path) -> tuple[Path, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    train_path = base_dir / "train.jsonl"
    val_path = base_dir / "val.jsonl"

    train_rows = [
        {"prompt": f"Zadanie {i}: policz sume {i} + 1.", "completion": f"Wynik to {i + 1}."}
        for i in range(16)
    ]
    val_rows = [
        {"prompt": f"Walidacja {i}: policz sume {i} + 2.", "completion": f"Wynik to {i + 2}."}
        for i in range(6)
    ]

    train_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in train_rows) + "\n",
        encoding="utf-8",
    )
    val_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in val_rows) + "\n",
        encoding="utf-8",
    )
    return train_path, val_path


def _load_adapter_tensors(adapter_dir: Path) -> dict[str, torch.Tensor]:
    sf_path = adapter_dir / "adapter_model.safetensors"
    if sf_path.exists():
        return load_safetensors(str(sf_path))
    bin_path = adapter_dir / "adapter_model.bin"
    return torch.load(bin_path, map_location="cpu", weights_only=True)


def test_resume_on_empty_dir_raises_resume_error(tmp_path: Path) -> None:
    train_file, val_file = _write_tiny_dataset(tmp_path / "data")
    cfg = TrainConfig(
        run_dir=tmp_path / "empty_run",
        train_file=train_file,
        val_file=val_file,
        max_steps=4,
        resume=True,
    )
    with pytest.raises(ResumeError):
        run_training(cfg)


def test_resume_with_modified_dataset_raises_resume_error(tmp_path: Path) -> None:
    train_file, val_file = _write_tiny_dataset(tmp_path / "data")
    run_dir = tmp_path / "run_data_mismatch"

    first = run_training(
        TrainConfig(
            run_dir=run_dir,
            train_file=train_file,
            val_file=val_file,
            max_steps=6,
            batch_size=2,
            checkpoint_every=2,
            eval_every=2,
            stop_after_step=2,
        )
    )
    assert first["exit_code"] == EXIT_PAUSED
    assert first["status"] == "paused"

    # Zmiana danych musi uniewaznic fingerprint i zablokowac wznowienie.
    with train_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"prompt": "Nowy wiersz", "completion": "Zmiana"}) + "\n")

    with pytest.raises(ResumeError):
        run_training(
            TrainConfig(
                run_dir=run_dir,
                train_file=train_file,
                val_file=val_file,
                max_steps=6,
                batch_size=2,
                checkpoint_every=2,
                eval_every=2,
                resume=True,
            )
        )


def test_resume_with_modified_config_raises_resume_error(tmp_path: Path) -> None:
    train_file, val_file = _write_tiny_dataset(tmp_path / "data")
    run_dir = tmp_path / "run_cfg_mismatch"

    first = run_training(
        TrainConfig(
            run_dir=run_dir,
            train_file=train_file,
            val_file=val_file,
            max_steps=6,
            batch_size=2,
            lr=5e-4,
            checkpoint_every=2,
            stop_after_step=2,
        )
    )
    assert first["exit_code"] == EXIT_PAUSED

    with pytest.raises(ResumeError):
        run_training(
            TrainConfig(
                run_dir=run_dir,
                train_file=train_file,
                val_file=val_file,
                max_steps=6,
                batch_size=2,
                lr=1e-3,
                checkpoint_every=2,
                resume=True,
            )
        )


def test_resume_with_corrupted_checkpoint_raises_resume_error(tmp_path: Path) -> None:
    train_file, val_file = _write_tiny_dataset(tmp_path / "data")
    run_dir = tmp_path / "run_corrupt"

    first = run_training(
        TrainConfig(
            run_dir=run_dir,
            train_file=train_file,
            val_file=val_file,
            max_steps=6,
            batch_size=2,
            checkpoint_every=2,
            stop_after_step=2,
        )
    )
    assert first["exit_code"] == EXIT_PAUSED

    latest = json.loads((run_dir / "latest.json").read_text(encoding="utf-8"))
    ckpt_dir = Path(latest["checkpoint_dir"])
    state_file = ckpt_dir / "trainer_state.pt"
    assert state_file.exists()
    # Celowo ucinamy plik stanu, aby zasymulowac przerwany zapis.
    state_file.write_bytes(state_file.read_bytes()[:32])

    with pytest.raises(ResumeError):
        run_training(
            TrainConfig(
                run_dir=run_dir,
                train_file=train_file,
                val_file=val_file,
                max_steps=6,
                batch_size=2,
                checkpoint_every=2,
                resume=True,
            )
        )


def test_interrupt_and_resume_parity_and_checkpoint_retention(tmp_path: Path) -> None:
    train_file, val_file = _write_tiny_dataset(tmp_path / "data")
    cont_dir = tmp_path / "continuous"
    res_dir = tmp_path / "resumed"

    common = dict(
        train_file=train_file,
        val_file=val_file,
        seed=123,
        max_steps=6,
        batch_size=2,
        lr=5e-4,
        checkpoint_every=1,
        eval_every=2,
        keep_last_checkpoints=3,
        lora_r=4,
    )

    cont = run_training(TrainConfig(run_dir=cont_dir, **common))
    assert cont["status"] == "completed"
    assert cont["exit_code"] == 0
    assert (cont_dir / "DONE").exists()
    assert (cont_dir / "baseline.json").exists()

    paused = run_training(TrainConfig(run_dir=res_dir, stop_after_step=2, **common))
    assert paused["status"] == "paused"
    assert paused["exit_code"] == EXIT_PAUSED
    assert paused["global_step"] == 2
    assert not (res_dir / "DONE").exists()

    resumed = run_training(TrainConfig(run_dir=res_dir, resume=True, **common))
    assert resumed["status"] == "completed"
    assert resumed["exit_code"] == 0
    assert resumed["global_step"] == 6
    assert (res_dir / "DONE").exists()

    # Retencja: maksymalnie 3 ostatnie checkpointy.
    kept_ckpts = sorted((res_dir / "checkpoints").glob("checkpoint-step-*"))
    assert 1 <= len(kept_ckpts) <= 3
    assert kept_ckpts[-1].name == "checkpoint-step-000006"

    # Zgodnosc wag LoRA oraz historii straty.
    cont_weights = _load_adapter_tensors(cont_dir / "final_adapter")
    res_weights = _load_adapter_tensors(res_dir / "final_adapter")
    assert set(cont_weights.keys()) == set(res_weights.keys())
    max_diff = max(
        float((cont_weights[k] - res_weights[k]).abs().max().item())
        for k in cont_weights
    )
    assert max_diff < 1e-5, f"Rozbieznosc wag po wznowieniu: {max_diff}"

    assert len(cont["history"]) == len(resumed["history"]) == 6
    for c_row, r_row in zip(cont["history"], resumed["history"]):
        assert c_row["step"] == r_row["step"]
        assert abs(c_row["loss"] - r_row["loss"]) < 1e-5


def test_smoke_test_writes_baseline_and_minimal_steps(tmp_path: Path) -> None:
    train_file, val_file = _write_tiny_dataset(tmp_path / "data")
    run_dir = tmp_path / "smoke"

    res = run_training(
        TrainConfig(
            run_dir=run_dir,
            train_file=train_file,
            val_file=val_file,
            max_steps=20,
            batch_size=2,
            smoke_test=True,
        )
    )
    assert res["status"] == "smoke_ok"
    assert res["exit_code"] == 0
    assert res["global_step"] <= 2
    assert (run_dir / "baseline.json").exists()
    baseline = json.loads((run_dir / "baseline.json").read_text(encoding="utf-8"))
    assert baseline["step"] == 0
    assert baseline["val_loss"] > 0
    assert not (run_dir / "DONE").exists()


def test_cli_sigterm_exits_75_and_can_resume(tmp_path: Path) -> None:
    train_file, val_file = _write_tiny_dataset(tmp_path / "data")
    run_dir = tmp_path / "sigterm_run"

    cmd = [
        sys.executable,
        "-m",
        "mltk.trainer",
        "--run-dir",
        str(run_dir),
        "--train-file",
        str(train_file),
        "--val-file",
        str(val_file),
        "--max-steps",
        "40",
        "--batch-size",
        "2",
        "--checkpoint-every",
        "10",
        "--eval-every",
        "10",
        "--step-sleep-s",
        "0.05",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Czekamy az pojawi sie baseline.json (oznacza ze petla treningowa ruszyla).
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not (run_dir / "baseline.json").exists():
            if proc.poll() is not None:
                break
            time.sleep(0.05)
        assert (run_dir / "baseline.json").exists(), f"Stderr: {proc.stderr.read() if proc.stderr else ''}"
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()

    assert proc.returncode == EXIT_PAUSED, f"rc={proc.returncode}, out={out}, err={err}"
    assert (run_dir / "latest.json").exists()
    assert not (run_dir / "DONE").exists()

    # Wznowienie po SIGTERM z krotszym limitem koncowym lub tym samym max_steps.
    resumed = run_training(
        TrainConfig(
            run_dir=run_dir,
            train_file=train_file,
            val_file=val_file,
            max_steps=40,
            batch_size=2,
            checkpoint_every=10,
            eval_every=10,
            resume=True,
        )
    )
    assert resumed["status"] == "completed"
    assert resumed["exit_code"] == 0
    assert (run_dir / "DONE").exists()
