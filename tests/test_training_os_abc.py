"""Testy architektury Training OS (Filar A + B + C): kontrakty, supervisor, adaptery, loop, eject, matrix."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from mltk.adapters import RunSpec, get_default_registry
from mltk.adapters._runner_tabular import TabularResumeError, run_tabular_training
from mltk.catalog import load_catalog, load_frameworks
from mltk.contracts import (
    DatasetGateArtifact,
    EvalReportArtifact,
    ExportReportArtifact,
    StopLossPolicy,
    TrainManifestArtifact,
    load_artifact,
    write_artifact,
)
from mltk.dataset_eval import build_gate_artifact, evaluate_dataset
from mltk.doctor import HardwareProfile
from mltk.eject import eject_run_project
from mltk.loop import run_experiment_loop
from mltk.matrix import build_matrix_rows, render_matrix_html, render_matrix_markdown
from mltk.supervisor import EXIT_GATE_BLOCKED, EXIT_PAUSED, EXIT_STOP_LOSS, run_supervised

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    return subprocess.run(
        [sys.executable, "-m", "mltk.cli", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _write_text_classification_jsonl(dir_path: Path) -> tuple[Path, Path]:
    dir_path.mkdir(parents=True, exist_ok=True)
    train_p = dir_path / "train.jsonl"
    val_p = dir_path / "val.jsonl"
    train_rows = [
        {"text": "faktura vat platnosc przelewem za usluge", "label": "billing"},
        {"text": "rachunek do zaplaty i numer konta bankowego", "label": "billing"},
        {"text": "faktura korekta zwrot srodkow platnosc", "label": "billing"},
        {"text": "awaria serwera blad polaczenia timeout logi", "label": "tech"},
        {"text": "wyjatek python stacktrace crash aplikacji", "label": "tech"},
        {"text": "serwer nie odpowiada blad sieciowy socket", "label": "tech"},
    ]
    val_rows = [
        {"text": "prosze o fakture za abonament i przelew", "label": "billing"},
        {"text": "korekta faktury i platnosc kartowa", "label": "billing"},
        {"text": "blad polaczenia serwera i crash logi", "label": "tech"},
        {"text": "timeout aplikacji w sieci python", "label": "tech"},
    ]
    train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    val_p.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")
    return train_p, val_p


def _write_tabular_csv(dir_path: Path) -> tuple[Path, Path]:
    dir_path.mkdir(parents=True, exist_ok=True)
    train_p = dir_path / "train.csv"
    val_p = dir_path / "val.csv"
    train_lines = [
        "x1,x2,label",
        "0.1,0.2,0",
        "0.2,0.1,0",
        "0.3,0.3,0",
        "0.15,0.25,0",
        "0.8,0.9,1",
        "0.9,0.8,1",
        "0.85,0.75,1",
        "0.95,0.9,1",
    ]
    val_lines = [
        "x1,x2,label",
        "0.12,0.22,0",
        "0.25,0.15,0",
        "0.82,0.88,1",
        "0.91,0.85,1",
    ]
    train_p.write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    val_p.write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    return train_p, val_p


def test_four_artifact_contracts_roundtrip(tmp_path: Path) -> None:
    gate = DatasetGateArtifact(
        modality="tabular",
        status="PASS",
        sha256_fingerprint="abc123",
        split_policy="group",
        counts={"train": 100, "val": 20},
    )
    manifest = TrainManifestArtifact(
        run_id="r1",
        adapter_id="tabular_gbdt",
        method="tabular_gbdt",
        modality="tabular",
        dataset_fingerprint="abc123",
        config_fingerprint="cfg123",
        status="completed",
        exit_code=0,
        resume_verified=True,
    )
    eval_rep = EvalReportArtifact(
        modality="tabular",
        evaluator="tabular_gbdt_holdout",
        primary_metric="brier_score",
        baseline_metrics={"brier_score": 0.25},
        candidate_metrics={"brier_score": 0.05},
        delta={"brier_score": -0.20},
        decision="PROMOTE",
        reason="Lepszy wynik na holdout",
    )
    export_rep = ExportReportArtifact(
        artifact_format="tabular_json",
        output_path=str(tmp_path / "model.json"),
        post_quant_metrics={"brier_score": 0.05},
        smoke_passed=True,
    )

    p1 = write_artifact(tmp_path, "dataset_gate.json", gate)
    p2 = write_artifact(tmp_path, "train_manifest.json", manifest)
    p3 = write_artifact(tmp_path, "eval_report.json", eval_rep)
    p4 = write_artifact(tmp_path, "export_report.json", export_rep)

    assert load_artifact(p1, DatasetGateArtifact).status == "PASS"
    assert load_artifact(p2, TrainManifestArtifact).resume_verified is True
    assert load_artifact(p3, EvalReportArtifact).decision == "PROMOTE"
    assert load_artifact(p4, ExportReportArtifact).smoke_passed is True


def test_supervisor_blocks_missing_and_failed_gate(tmp_path: Path) -> None:
    run_missing = tmp_path / "missing_gate"
    m1 = run_supervised(
        command=[sys.executable, "-c", "print('should not run')"],
        run_dir=run_missing,
        adapter_id="dspy_gepa",
        method="dspy_gepa",
        modality="text",
        config_fingerprint="fp1",
        require_dataset_gate=True,
    )
    assert m1.exit_code == EXIT_GATE_BLOCKED
    assert m1.status == "failed"
    assert m1.stop_reason == "missing_dataset_gate"

    run_fail = tmp_path / "failed_gate"
    run_fail.mkdir()
    write_artifact(
        run_fail,
        "dataset_gate.json",
        DatasetGateArtifact(status="FAIL", sha256_fingerprint="deadbeef"),
    )
    m2 = run_supervised(
        command=[sys.executable, "-c", "print('should not run')"],
        run_dir=run_fail,
        adapter_id="dspy_gepa",
        method="dspy_gepa",
        modality="text",
        config_fingerprint="fp1",
        require_dataset_gate=True,
    )
    assert m2.exit_code == EXIT_GATE_BLOCKED
    assert m2.stop_reason == "dataset_gate_failed"


def test_supervisor_stop_loss_wall_budget_nan_and_done(tmp_path: Path) -> None:
    # 1. Wall clock stop-loss
    r_wall = tmp_path / "wall"
    m_wall = run_supervised(
        command=[sys.executable, "-c", "import time; time.sleep(5)"],
        run_dir=r_wall,
        adapter_id="test",
        method="test",
        modality="text",
        config_fingerprint="fp",
        stop_loss=StopLossPolicy(max_wall_seconds=0.35, check_interval_s=0.05),
        require_dataset_gate=False,
    )
    assert m_wall.status == "stopped_loss"
    assert m_wall.exit_code == EXIT_STOP_LOSS
    assert m_wall.stop_reason == "wall_clock_limit"

    # 2. Budget limit USD stop-loss
    r_cost = tmp_path / "cost"
    m_cost = run_supervised(
        command=[sys.executable, "-c", "import time; time.sleep(5)"],
        run_dir=r_cost,
        adapter_id="test",
        method="test",
        modality="text",
        config_fingerprint="fp",
        stop_loss=StopLossPolicy(
            max_cost_usd=0.10,
            hourly_rate_usd=3600.0,  # 1 USD/sec -> 0.10s przekracza limit
            check_interval_s=0.05,
        ),
        require_dataset_gate=False,
    )
    assert m_cost.status == "stopped_loss"
    assert m_cost.exit_code == EXIT_STOP_LOSS
    assert m_cost.stop_reason == "budget_limit_usd"

    # 3. NaN divergence stop-loss
    r_nan = tmp_path / "nan"
    m_nan = run_supervised(
        command=[
            sys.executable,
            "-c",
            "import time; [print('step=1 loss=nan', flush=True) or time.sleep(0.05) for _ in range(10)]",
        ],
        run_dir=r_nan,
        adapter_id="test",
        method="test",
        modality="text",
        config_fingerprint="fp",
        stop_loss=StopLossPolicy(max_nan_events=2, check_interval_s=0.05),
        require_dataset_gate=False,
    )
    assert m_nan.status == "stopped_loss"
    assert m_nan.exit_code == EXIT_STOP_LOSS
    assert m_nan.stop_reason == "nan_divergence"

    # 4. Normalne zakonczenie -> DONE
    r_ok = tmp_path / "ok"
    m_ok = run_supervised(
        command=[sys.executable, "-c", "print('step=1 loss=0.12', flush=True)"],
        run_dir=r_ok,
        adapter_id="test",
        method="test",
        modality="text",
        config_fingerprint="fp",
        require_dataset_gate=False,
    )
    assert m_ok.status == "completed"
    assert m_ok.exit_code == 0
    assert (r_ok / "DONE").is_file()


def test_dataset_eval_detects_group_and_time_leak(tmp_path: Path) -> None:
    train_p = tmp_path / "train.jsonl"
    test_p = tmp_path / "test.jsonl"
    train_p.write_text(
        json.dumps({"text": "Rekord treningowy A", "label": "pos", "entity_id": "E100", "ts": "2026-05-10"}) + "\n",
        encoding="utf-8",
    )
    test_p.write_text(
        json.dumps({"text": "Zupelnie inny rekord B", "label": "neg", "entity_id": "E100", "ts": "2026-04-01"}) + "\n",
        encoding="utf-8",
    )
    report = evaluate_dataset(
        splits={"train": train_p, "test": test_p},
        required_fields=["text", "label"],
        label_field="label",
        group_field="entity_id",
        time_field="ts",
    )
    assert report.gate == "nie trenować"
    assert any(leak.get("match_type") == "group_leak" for leak in report.split_leaks)
    assert any("time_leak" in b for b in report.blockers)

    gate_art = build_gate_artifact(report, splits={"train": train_p, "test": test_p}, modality="tabular", split_policy="time")
    assert gate_art.status == "FAIL"
    assert gate_art.leakage_count >= 1


def test_catalog_four_axes_and_frameworks_and_no_forbidden_terms() -> None:
    methods = load_catalog()
    assert len(methods) >= 120
    ids = {m.id for m in methods}
    for expected in (
        "dspy_gepa",
        "dr_grpo",
        "dapo",
        "on_policy_distillation",
        "tabular_foundation_tabpfn",
        "timeseries_foundation_chronos",
        "graph_neural_networks",
        "physics_informed_pinn",
        "causal_ml",
        "bayesian_probabilistic_ml",
        "machine_unlearning",
        "sae_steering",
    ):
        assert expected in ids

    for m in methods:
        assert m.trust_tier in {"verified_cpu", "verified_gpu", "runnable", "reference"}
        assert m.paradigm is not None
        assert m.lifecycle_stage is not None
        assert len(m.modalities) >= 1

    frameworks = load_frameworks()
    assert len(frameworks) >= 25
    fw_ids = {f.id for f in frameworks}
    for exp_fw in ("trl", "verl", "torchtitan", "dspy", "lightgbm_autogluon_tabpfn", "inspect_lighteval_evalplus"):
        assert exp_fw in fw_ids

    forbidden = [
        "\u2014",
        "/config/",
    ]
    files_to_scan = [
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / "docs" / "architecture-training-os.md",
        REPO_ROOT / "catalog" / "methods.yaml",
        REPO_ROOT / "catalog" / "frameworks.yaml",
        REPO_ROOT / "catalog" / "decision_rules.yaml",
        REPO_ROOT / "src" / "mltk" / "catalog.py",
    ]
    for path in files_to_scan:
        lower = path.read_text(encoding="utf-8").lower()
        for token in forbidden:
            assert token not in lower, f"Niedozwolony ciag {token!r} w {path}"


def test_dspy_gepa_adapter_e2e_via_cli(tmp_path: Path) -> None:
    train_p, val_p = _write_text_classification_jsonl(tmp_path / "data")
    run_dir = tmp_path / "dspy_run"
    run_dir.mkdir()
    write_artifact(
        run_dir,
        "dataset_gate.json",
        DatasetGateArtifact(modality="text", status="PASS", sha256_fingerprint="ok"),
    )
    spec = RunSpec(
        adapter_id="dspy_gepa",
        method="dspy_gepa",
        modality="text",
        train_file=str(train_p),
        val_file=str(val_p),
    )
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec.model_dump()), encoding="utf-8")

    proc = _run_cli("run", "--adapter", "dspy_gepa", "--spec", str(spec_path), "--run-dir", str(run_dir), "--json")
    assert proc.returncode == 0, proc.stderr
    manifest = json.loads(proc.stdout)
    assert manifest["status"] == "completed"
    assert (run_dir / "eval_report.json").is_file()
    assert (run_dir / "export_report.json").is_file()
    eval_rep = load_artifact(run_dir / "eval_report.json", EvalReportArtifact)
    assert eval_rep.decision == "PROMOTE"


def test_tabular_gbdt_interrupt_resume_parity(tmp_path: Path) -> None:
    train_p, val_p = _write_tabular_csv(tmp_path / "tab_data")
    registry = get_default_registry(load_entry_points=False)
    adapter = registry.get("tabular_gbdt")
    spec = RunSpec(
        adapter_id="tabular_gbdt",
        method="tabular_gbdt",
        modality="tabular",
        train_file=str(train_p),
        val_file=str(val_p),
        target_field="label",
        max_steps=6,
    )

    # Bieg ciagly
    cont_dir = tmp_path / "cont"
    adapter.materialize(spec, cont_dir)
    cont_res = run_tabular_training(run_dir=cont_dir, resume=False)
    assert cont_res["exit_code"] == 0

    # Bieg przerwany po 3 krokach + wznowienie
    res_dir = tmp_path / "resumed"
    adapter.materialize(spec, res_dir)
    paused = run_tabular_training(run_dir=res_dir, resume=False, stop_after_step=3)
    assert paused["exit_code"] == EXIT_PAUSED
    resumed = run_tabular_training(run_dir=res_dir, resume=True)
    assert resumed["exit_code"] == 0

    cont_model = json.loads((cont_dir / "tabular_model.json").read_text(encoding="utf-8"))
    res_model = json.loads((res_dir / "tabular_model.json").read_text(encoding="utf-8"))
    assert cont_model["stumps"] == res_model["stumps"]

    # Export i re-weryfikacja
    export_rep = adapter.export(res_dir, tmp_path / "tab_export")
    assert export_rep.smoke_passed is True
    assert (tmp_path / "tab_export" / "tabular_model.json").is_file()

    # Twarda odmowa przy zmienionym fingerprincie
    bad_spec = spec.model_copy(update={"seed": 999})
    adapter.materialize(bad_spec, res_dir)
    with pytest.raises(TabularResumeError):
        run_tabular_training(run_dir=res_dir, resume=True)


def test_tabular_sigterm_via_supervisor(tmp_path: Path) -> None:
    train_p, val_p = _write_tabular_csv(tmp_path / "tab_sig")
    registry = get_default_registry(load_entry_points=False)
    adapter = registry.get("tabular_gbdt")
    run_dir = tmp_path / "sig_run"
    spec = RunSpec(
        adapter_id="tabular_gbdt",
        method="tabular_gbdt",
        modality="tabular",
        train_file=str(train_p),
        val_file=str(val_p),
        target_field="label",
        max_steps=30,
    )
    adapter.materialize(spec, run_dir)
    cmd = [
        sys.executable,
        "-m",
        "mltk.adapters._runner_tabular",
        "--run-dir",
        str(run_dir),
        "--step-sleep-s",
        "0.05",
    ]
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not (run_dir / "latest.json").is_file():
            time.sleep(0.05)
        assert (run_dir / "latest.json").is_file()
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=10.0)
        assert rc == EXIT_PAUSED
    finally:
        if proc.poll() is None:
            proc.kill()


def test_trl_llm_validation_cpu_vs_gpu(tmp_path: Path) -> None:
    train_p, val_p = _write_text_classification_jsonl(tmp_path / "llm_data")
    registry = get_default_registry(load_entry_points=False)
    trl = registry.get("trl_llm")

    cpu_hw = HardwareProfile(
        os_name="Linux", python_version="3.12", cpu_cores=4, ram_gb=16.0, free_disk_gb=30.0,
        accelerator="cpu", gpu_count=0, gpu_name=None, vram_gb=0.0, bf16_supported=False,
    )
    gpu_hw = HardwareProfile(
        os_name="Linux", python_version="3.12", cpu_cores=8, ram_gb=64.0, free_disk_gb=100.0,
        accelerator="cuda", gpu_count=1, gpu_name="RTX 4090", vram_gb=24.0, bf16_supported=True,
    )
    qlora_spec = RunSpec(
        adapter_id="trl_llm", method="qlora", modality="text", train_file=str(train_p), val_file=str(val_p),
    )
    assert trl.validate(qlora_spec, cpu_hw).ok is False
    val_gpu = trl.validate(qlora_spec, gpu_hw)
    assert val_gpu.ok is True
    assert val_gpu.warnings
    cfg_path = trl.materialize(qlora_spec, tmp_path / "trl_mat")
    assert cfg_path.is_file()


def test_loop_eject_matrix_and_cli_commands(tmp_path: Path) -> None:
    train_p, val_p = _write_text_classification_jsonl(tmp_path / "loop_data")
    loop_dir = tmp_path / "loop_run"
    summary = run_experiment_loop(
        target="prompt",
        work_dir=loop_dir,
        train_file=train_p,
        val_file=val_p,
        budget_iters=3,
    )
    assert summary["iterations"] == 3
    assert (loop_dir / "loop_history.jsonl").is_file()
    assert any(item["decision"] == "KEEP" for item in summary["history"])

    # Eject
    ejected_dir = tmp_path / "ejected"
    ej = eject_run_project(loop_dir / "iter_01", ejected_dir)
    assert (ejected_dir / "pyproject.toml").is_file()
    assert (ejected_dir / "run.sh").is_file()
    assert (ejected_dir / "README.md").is_file()
    assert ej["adapter_id"] == "dspy_gepa"

    # Matrix renders
    rows = build_matrix_rows(modality="tabular")
    assert any(r["id"] == "tabular_gbdt" for r in rows)
    assert "| ID |" in render_matrix_markdown(rows)
    html_out = render_matrix_html(rows)
    assert "<table" in html_out and "tabular_gbdt" in html_out

    # CLI subcommands
    p_ad = _run_cli("adapters", "--json")
    assert p_ad.returncode == 0
    adapters_json = json.loads(p_ad.stdout)
    assert {a["adapter_id"] for a in adapters_json} >= {"dspy_gepa", "tabular_gbdt", "trl_llm", "vision_timm"}

    p_fw = _run_cli("frameworks", "--json")
    assert p_fw.returncode == 0
    assert len(json.loads(p_fw.stdout)) >= 25

    p_mat = _run_cli("matrix", "--tier", "verified_cpu", "--format", "json")
    assert p_mat.returncode == 0
    assert len(json.loads(p_mat.stdout)) >= 2

    p_plan = _run_cli(
        "plan",
        "--profile", "zbalansowany",
        "--model-params-b", "7.0",
        "--method", "qlora",
        "--dataset-rows", "1000",
        "--avg-tokens", "512",
        "--time-budget-hours", "4.0",
        "--accelerator", "cuda",
        "--vram-gb", "24.0",
        "--json",
    )
    assert p_plan.returncode == 0, p_plan.stderr
    plan_payload = json.loads(p_plan.stdout)
    assert plan_payload["fits_hardware"] is True
    assert plan_payload["framework"] == "axolotl"


def test_public_repo_hygiene_no_internal_files_tracked() -> None:
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    for path in tracked:
        assert not path.startswith(".ai/"), f"Plik wewnetrzny .ai/ nie moze byc sledzony w Gicie: {path}"
        assert not path.startswith("docs/superpowers/"), f"Plik wewnetrzny docs/superpowers/ w Gicie: {path}"
        assert path != "docs/panel-review.md", "Plik docs/panel-review.md nie moze byc sledzony w Gicie"

    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for ignored in (".ai/", "docs/panel-review.md", "docs/superpowers/"):
        assert ignored in gitignore_text, f"Brak reguły {ignored} w .gitignore"
