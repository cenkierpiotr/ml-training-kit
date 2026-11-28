#!/usr/bin/env python3
"""Hook PreToolUse dla Claude Code blokujący przypadkowy odczyt ścieżki private_data/.

UWAGA: Ten hook jest wyłącznie dodatkowym zabezpieczeniem technicznym (guardrail).
Nie stanowi gwarancji prawnej (np. RODO, regulacje branżowe) ani kompletnej ochrony bezpieczeństwa.
Surowe dane wrażliwe powinny pozostawać poza obszarem roboczym agenta.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any

# Wykrywa segment ścieżki "private_data" niezależnie od separatorów i cudzysłowów.
PRIVATE_DATA_PATTERN = re.compile(
    r"(?:^|[\s/\\:'\"`=,(])private_data(?:$|[\s/\\:'\"`),;|&])",
    re.IGNORECASE,
)

BLOCK_NOTICE = (
    "ZABLOKOWANO dostęp narzędzia {tool} do ścieżki zawierającej katalog private_data/. "
    "Surowe dane wrażliwe nie mogą trafiać do kontekstu agenta ani chmury bez podstawy prawnej. "
    "WAŻNE: ten hook to wyłącznie dodatkowe zabezpieczenie techniczne, nie stanowi gwarancji prawnej "
    "ani pełnego zabezpieczenia bezpieczeństwa danych."
)


def _targets_private_data(tool_name: str, tool_input: dict[str, Any]) -> bool:
    fields_to_check: list[str] = []
    if tool_name == "Read":
        for key in ("file_path", "path"):
            val = tool_input.get(key)
            if isinstance(val, str):
                fields_to_check.append(val)
    elif tool_name == "Grep":
        for key in ("path", "glob"):
            val = tool_input.get(key)
            if isinstance(val, str):
                fields_to_check.append(val)
    elif tool_name == "Glob":
        for key in ("path", "pattern"):
            val = tool_input.get(key)
            if isinstance(val, str):
                fields_to_check.append(val)
    elif tool_name == "Bash":
        cmd = tool_input.get("command")
        if isinstance(cmd, str):
            fields_to_check.append(cmd)
    else:
        for val in tool_input.values():
            if isinstance(val, str):
                fields_to_check.append(val)

    return any(PRIVATE_DATA_PATTERN.search(candidate) for candidate in fields_to_check)


def main() -> int:
    raw = sys.stdin.read().strip()
    if not raw:
        return 0
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return 0

    if not isinstance(payload, dict):
        return 0

    tool_name = str(payload.get("tool_name") or "")
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return 0

    if _targets_private_data(tool_name, tool_input):
        reason = BLOCK_NOTICE.format(tool=tool_name or "unknown")
        response = {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }
        print(json.dumps(response, ensure_ascii=False))
        print(reason, file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
