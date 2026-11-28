"""Testy hooka prywatnosci, skanera sekretow oraz szablonow konfiguracji."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
HOOK_SCRIPT = REPO_ROOT / "hooks" / "privacy-guard.py"
HOOKS_JSON = REPO_ROOT / "hooks" / "hooks.json"
SECRET_SCAN_SCRIPT = REPO_ROOT / "scripts" / "secret_scan.py"


def _load_secret_scan_module():
    spec = importlib.util.spec_from_file_location("secret_scan", SECRET_SCAN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_hook(payload: dict) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=False,
    )


def test_hooks_json_structure_and_executables() -> None:
    assert HOOK_SCRIPT.exists()
    assert os.access(HOOK_SCRIPT, os.X_OK)
    assert SECRET_SCAN_SCRIPT.exists()
    assert os.access(SECRET_SCAN_SCRIPT, os.X_OK)
    assert HOOKS_JSON.exists()

    data = json.loads(HOOKS_JSON.read_text(encoding="utf-8"))
    assert "hooks" in data
    pre = data["hooks"]["PreToolUse"]
    assert isinstance(pre, list) and len(pre) >= 1
    serialized = json.dumps(pre)
    assert "privacy-guard.py" in serialized
    for tool_name in ("Read", "Grep", "Glob", "Bash"):
        assert tool_name in serialized


def test_privacy_hook_blocks_private_data_reads() -> None:
    cases = [
        {"tool_name": "Read", "tool_input": {"file_path": "/workspace/private_data/patients.jsonl"}},
        {"tool_name": "Read", "tool_input": {"file_path": "private_data/records.csv"}},
        {"tool_name": "Grep", "tool_input": {"pattern": "PESEL", "path": "private_data/"}},
        {"tool_name": "Glob", "tool_input": {"pattern": "private_data/**/*.jsonl"}},
        {"tool_name": "Bash", "tool_input": {"command": "head -n 5 private_data/secret.jsonl"}},
        {"tool_name": "Bash", "tool_input": {"command": "python -c 'open(\"./private_data/a.txt\")'"}},
    ]
    for payload in cases:
        res = _run_hook(payload)
        assert res.returncode == 2, f"Powinno zablokowac {payload}, otrzymano rc={res.returncode}"
        combined = (res.stdout + "\n" + res.stderr).lower()
        assert "private_data" in combined
        # Jawne zastrzezenie, ze hook jest dodatkowym zabezpieczeniem, nie gwarancja prawna.
        assert "dodatkowe zabezpieczenie" in combined or "nie stanowi gwarancji" in combined


def test_privacy_hook_allows_normal_project_files() -> None:
    cases = [
        {"tool_name": "Read", "tool_input": {"file_path": "README.md"}},
        {"tool_name": "Read", "tool_input": {"file_path": "configs/llm/cpu_tiny_lora_e2e.yaml"}},
        {"tool_name": "Grep", "tool_input": {"pattern": "verification_status", "path": "configs/"}},
        {"tool_name": "Glob", "tool_input": {"pattern": "configs/**/*.yaml"}},
        {"tool_name": "Bash", "tool_input": {"command": "ls -la configs/llm"}},
    ]
    for payload in cases:
        res = _run_hook(payload)
        assert res.returncode == 0, f"Nie powinno blokowac {payload}: {res.stderr}"


def test_secret_scanner_detects_synthetic_secrets(tmp_path: Path) -> None:
    scanner = _load_secret_scan_module()

    # Syntetyczne wzorce budowane dynamicznie, aby sam plik testu nie zawieral literalnych sekretow.
    hf_tok = "hf_" + "A" * 34
    openai_tok = "sk-" + "aB12" * 11
    wandb_tok = "wandb_v1_" + "x9Y8" * 10
    aws_key = "AKIA" + "0123456789ABCDEF"
    runpod_tok = "rpa_" + "Z9X8C7V6B5N4M3L2K1J0H9G8F7D6"
    priv_key = "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END " + "RSA PRIVATE KEY-----"

    (tmp_path / "leaks.env").write_text(
        "\n".join(
            [
                f"HF_TOKEN={hf_tok}",
                f"OPENAI_API_KEY={openai_tok}",
                f"WANDB_API_KEY={wandb_tok}",
                f"AWS_ACCESS_KEY_ID={aws_key}",
                f"RUNPOD_API_KEY={runpod_tok}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "key.pem").write_text(priv_key + "\n", encoding="utf-8")

    findings = scanner.scan_directory(tmp_path)
    rule_ids = {item["rule"] for item in findings}
    assert "huggingface_token" in rule_ids
    assert "openai_key" in rule_ids
    assert "wandb_key" in rule_ids
    assert "aws_access_key" in rule_ids
    assert "runpod_key" in rule_ids
    assert "private_key_block" in rule_ids


def test_secret_scanner_clean_on_repository() -> None:
    scanner = _load_secret_scan_module()
    findings = scanner.scan_directory(REPO_ROOT)
    assert findings == [], f"Wykryto potencjalne sekrety w repo: {findings}"


def test_config_templates_valid_yaml_and_verification_labels() -> None:
    expected_configs = {
        "configs/llm/cpu_tiny_lora_e2e.yaml": "przetestowane",
        "configs/llm/axolotl_qlora_sft.yaml": "szablon nieprzetestowany",
        "configs/llm/unsloth_qlora_sft.yaml": "szablon nieprzetestowany",
        "configs/llm/trl_dpo.yaml": "szablon nieprzetestowany",
        "configs/llm/trl_grpo.yaml": "szablon nieprzetestowany",
        "configs/vision/timm_classification.yaml": "szablon nieprzetestowany",
        "configs/vision/monai_medical_seg.yaml": "szablon nieprzetestowany",
        "configs/tabular_signals/gbdt_tabular_starter.yaml": "szablon nieprzetestowany",
    }

    for rel_path, expected_status in expected_configs.items():
        cfg_path = REPO_ROOT / rel_path
        assert cfg_path.exists(), f"Brak szablonu {rel_path}"
        raw = cfg_path.read_text(encoding="utf-8")
        assert "\u2014" not in raw, f"Wykryto em-dash w {rel_path}"
        parsed = yaml.safe_load(raw)
        assert isinstance(parsed, dict)
        assert parsed.get("verification_status") == expected_status

    monai_raw = (REPO_ROOT / "configs/vision/monai_medical_seg.yaml").read_text(encoding="utf-8")
    assert "wrażliwe" in monai_raw or "wrażliwe" in monai_raw
    assert "podstawy prawnej" in monai_raw.lower() or "podstawa prawna" in monai_raw.lower()
