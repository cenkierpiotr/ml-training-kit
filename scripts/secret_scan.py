#!/usr/bin/env python3
"""Skaner sekretów dla repozytorium ml-training-kit (HF, OpenAI, W&B, AWS, RunPod, klucze prywatne)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
    "runs",
}

MAX_FILE_BYTES = 2 * 1024 * 1024

PLACEHOLDER_HINTS = (
    "your_",
    "example",
    "placeholder",
    "changeme",
    "replace_me",
    "dummy",
    "xxxx",
    "<token>",
    "<key>",
)

SECRET_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("github_runner_token", re.compile(r"\bghs_[A-Za-z0-9]{36}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b")),
    ("wandb_key", re.compile(r"\bwandb_v1_[A-Za-z0-9_-]{20,}\b")),
    (
        "wandb_key",
        re.compile(r"(?i)\bWANDB_API_KEY\s*[:=]\s*['\"]?([A-Za-z0-9_-]{32,})['\"]?"),
    ),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("runpod_key", re.compile(r"\brpa_[A-Za-z0-9]{20,}\b")),
    (
        "runpod_key",
        re.compile(r"(?i)\bRUNPOD_API_KEY\s*[:=]\s*['\"]?([A-Za-z0-9_-]{24,})['\"]?"),
    ),
    (
        "gcp_service_account_private_key",
        re.compile(r'"private_key"\s*:\s*"-----BEGIN'),
    ),
    (
        "private_key_block",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
    ),
]


def _is_binary(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            chunk = fh.read(4096)
        return b"\x00" in chunk
    except OSError:
        return True


def _is_placeholder(matched_text: str) -> bool:
    lowered = matched_text.lower()
    return any(hint in lowered for hint in PLACEHOLDER_HINTS)


def scan_file(path: Path, root: Path) -> list[dict[str, Any]]:
    """Skanuje pojedynczy plik tekstowy i zwraca listę wykrytych wzorców bez drukowania pełnego sekretu."""
    try:
        if path.stat().st_size > MAX_FILE_BYTES or _is_binary(path):
            return []
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    findings: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()

    for line_no, line in enumerate(text.splitlines(), start=1):
        for rule_name, pattern in SECRET_RULES:
            match = pattern.search(line)
            if not match:
                continue
            matched = match.group(0)
            if _is_placeholder(matched):
                continue
            key = (rule_name, line_no)
            if key in seen:
                continue
            seen.add(key)
            redacted = matched[:6] + "..." + f"(len={len(matched)})"
            findings.append(
                {
                    "file": rel,
                    "line": line_no,
                    "rule": rule_name,
                    "preview": redacted,
                }
            )
    return findings


def scan_directory(root: Path | str) -> list[dict[str, Any]]:
    """Rekurencyjnie skanuje katalog w poszukiwaniu przypadkowo dodanych sekretów i kluczy."""
    base = Path(root).resolve()
    findings: list[dict[str, Any]] = []
    if base.is_file():
        return scan_file(base, base.parent)

    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(base).parts
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        findings.extend(scan_file(path, base))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Skaner sekretów w repozytorium ml-training-kit."
    )
    parser.add_argument("path", nargs="?", default=".", type=Path, help="Katalog lub plik do przeskanowania.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Wypisz wynik w formacie JSON.")
    args = parser.parse_args(argv)

    findings = scan_directory(args.path)
    if args.as_json:
        print(json.dumps({"findings": findings, "count": len(findings)}, ensure_ascii=False, indent=2))
    elif findings:
        print(f"[BŁĄD] Wykryto {len(findings)} potencjalnych sekretów:", file=sys.stderr)
        for item in findings:
            print(
                f"  - {item['file']}:{item['line']} [{item['rule']}] {item['preview']}",
                file=sys.stderr,
            )
    else:
        print(f"[OK] Skan sekretów czysty (0 znalezisk w {args.path}).")

    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
