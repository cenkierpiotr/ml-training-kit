from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "mltk.cli", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_doctor_json() -> None:
    proc = _run_cli("doctor", "--json")
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert "hardware" in payload
    assert "status" in payload


def test_cli_catalog_count_and_family() -> None:
    proc = _run_cli("catalog", "--count")
    assert proc.returncode == 0, proc.stderr
    count = int(proc.stdout.strip())
    assert count >= 70

    proc_fam = _run_cli("catalog", "--family", "adaptation", "--json")
    assert proc_fam.returncode == 0, proc_fam.stderr
    items = json.loads(proc_fam.stdout)
    assert any(item["id"] == "qlora" for item in items)


def test_cli_select_prompting_first(tmp_path: Path) -> None:
    req = {
        "goal": "klasyfikacja zgloszen",
        "success_metric": "macro_f1",
        "data_type": "text",
        "sample_count": 50,
        "has_labels": True,
        "label_type": "classification",
        "hardware_vram_gb": 12.0,
        "gpu_count": 1,
        "time_hours": 4.0,
        "budget_usd": 0.0,
        "budget_consent": False,
        "privacy_level": "public",
        "license_constraint": "open",
        "tried_prompting_or_rag": False,
        "dataset_gate_status": "gotowy",
    }
    req_path = tmp_path / "req.json"
    req_path.write_text(json.dumps(req), encoding="utf-8")
    proc = _run_cli("select", "--request-json", str(req_path), "--json")
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["decision"] == "dont_train"


def test_cli_dataset_eval_detects_leak(tmp_path: Path) -> None:
    train_p = tmp_path / "train.jsonl"
    test_p = tmp_path / "test.jsonl"
    train_p.write_text(
        json.dumps({"text": "Klient pyta o fakture za maj", "label": "billing"}) + "\n",
        encoding="utf-8",
    )
    test_p.write_text(
        json.dumps({"text": "  KLIENT pyta o fakture za maj ", "label": "billing"}) + "\n",
        encoding="utf-8",
    )
    proc = _run_cli(
        "dataset-eval",
        "--train",
        str(train_p),
        "--test",
        str(test_p),
        "--required-fields",
        "text,label",
        "--label-field",
        "label",
        "--json",
    )
    assert proc.returncode == 2
    payload = json.loads(proc.stdout)
    assert payload["gate"] == "nie trenować"


def test_cli_plan_json() -> None:
    proc = _run_cli(
        "plan",
        "--profile",
        "szybki test",
        "--model-params-b",
        "7.0",
        "--method",
        "qlora",
        "--dataset-rows",
        "1000",
        "--avg-tokens",
        "512",
        "--time-budget-hours",
        "4.0",
        "--cost-budget-usd",
        "0.0",
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["uncertainty_note"]
    assert payload["oom_fallback_order"]


def test_cli_secret_scan_clean() -> None:
    proc = _run_cli("secret-scan", str(ROOT), "--json")
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["findings"] == []


def test_cli_resume_test(tmp_path: Path) -> None:
    proc = _run_cli("resume-test", "--work-dir", str(tmp_path / "rt"), "--json")
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["parity_ok"] is True
    assert payload["paused_exit_code"] == 75
    assert payload["max_abs_diff"] < 1e-5
