"""Testy struktury pluginu Claude Code: skille, persony, dokumentacja i walidacja."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from _privacy_terms import private_terms

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SKILLS = [
    "ml-guide",
    "hardware-doctor",
    "method-selector",
    "model-selector",
    "dataset-builder",
    "dataset-gate",
    "config-planner",
    "training-runner",
    "training-debugger",
    "evaluation-and-export",
    "cloud-gpu-budget",
]

EXPECTED_PERSONAS = [
    "ml-mentor",
    "model-architect",
    "data-engineer",
    "training-engineer",
    "debugging-detective",
    "evaluation-reviewer",
    "export-deployment-engineer",
    "cloud-cost-controller",
    "privacy-guardian",
]

FORBIDDEN_TERMS = ["/config/", *private_terms()]


def _parse_frontmatter(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, flags=re.DOTALL)
    assert match is not None, f"Brak poprawnego YAML frontmatter w {path}"
    data = yaml.safe_load(match.group(1))
    assert isinstance(data, dict), f"Frontmatter nie jest mapą YAML w {path}"
    return data, match.group(2)


def test_plugin_manifest_valid() -> None:
    manifest_path = REPO_ROOT / ".claude-plugin" / "plugin.json"
    assert manifest_path.is_file(), "Brak .claude-plugin/plugin.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for field in ("name", "description", "version", "license"):
        assert field in data and str(data[field]).strip(), f"Brak pola {field} w plugin.json"


@pytest.mark.parametrize("skill_name", EXPECTED_SKILLS)
def test_skill_structure(skill_name: str) -> None:
    skill_path = REPO_ROOT / "skills" / skill_name / "SKILL.md"
    assert skill_path.is_file(), f"Brak skilla: {skill_path}"
    frontmatter, body = _parse_frontmatter(skill_path)

    assert frontmatter.get("name") == skill_name, f"Pole name w {skill_path} musi równać się {skill_name}"
    assert isinstance(frontmatter.get("description"), str) and len(frontmatter["description"].strip()) >= 20
    assert "## Warunki wejścia" in body, f"Brak sekcji '## Warunki wejścia' w {skill_path}"
    assert "## Warunki wyjścia" in body, f"Brak sekcji '## Warunki wyjścia' w {skill_path}"
    assert "mltk" in body or "configs/" in body or "catalog/" in body or "docs/" in body


def test_ml_guide_orchestration_and_modes() -> None:
    guide_path = REPO_ROOT / "skills" / "ml-guide" / "SKILL.md"
    assert guide_path.is_file()
    text = guide_path.read_text(encoding="utf-8")
    lower = text.lower()

    assert "tryb nauki" in lower, "ml-guide musi opisywać tryb nauki"
    assert "tryb prowadzenia" in lower, "ml-guide musi opisywać tryb prowadzenia"

    for skill_name in EXPECTED_SKILLS:
        if skill_name == "ml-guide":
            continue
        assert skill_name in text, f"ml-guide musi orkiestrować skill {skill_name}"

    for persona_name in EXPECTED_PERSONAS:
        assert persona_name in text, f"ml-guide musi odwoływać się do persony {persona_name}"


@pytest.mark.parametrize("persona_name", EXPECTED_PERSONAS)
def test_persona_structure(persona_name: str) -> None:
    persona_path = REPO_ROOT / "agents" / f"{persona_name}.md"
    assert persona_path.is_file(), f"Brak persony: {persona_path}"
    frontmatter, body = _parse_frontmatter(persona_path)

    assert frontmatter.get("name") == persona_name
    assert isinstance(frontmatter.get("description"), str) and len(frontmatter["description"].strip()) >= 20
    tools = frontmatter.get("tools")
    assert tools, f"Brak pola tools w {persona_path}"
    if isinstance(tools, list):
        assert len(tools) >= 1
    else:
        assert isinstance(tools, str) and len(tools.strip()) >= 1

    for section in (
        "## Rola",
        "## Warunki wejścia",
        "## Warunki wyjścia",
        "## Procedura",
        "## Twarde zasady",
    ):
        assert section in body, f"Brak sekcji '{section}' w {persona_path}"


def test_docs_and_readme_content() -> None:
    mcp_doc = REPO_ROOT / "docs" / "mcp-setup.md"
    cost_doc = REPO_ROOT / "docs" / "cost-and-cloud-gpu.md"
    verify_doc = REPO_ROOT / "docs" / "verification-status.md"
    readme = REPO_ROOT / "README.md"

    for path in (mcp_doc, cost_doc, verify_doc, readme):
        assert path.is_file(), f"Brak dokumentu: {path}"

    mcp_text = mcp_doc.read_text(encoding="utf-8")
    for expected in (
        "https://huggingface.co/mcp?login",
        "mlflow mcp run",
        "mlflow[mcp]>=3.5.1",
        "https://mcp.withwandb.com/mcp",
        "https://mcp.runpod.io/",
    ):
        assert expected in mcp_text, f"Brak '{expected}' w docs/mcp-setup.md"

    cost_text = cost_doc.read_text(encoding="utf-8").lower()
    assert "zgoda" in cost_text or "zgodę" in cost_text
    assert "limit" in cost_text
    assert "zatrzym" in cost_text

    verify_text = verify_doc.read_text(encoding="utf-8").lower()
    assert "cpu" in verify_text
    assert "nieprzetestowane" in verify_text
    assert "amd" in verify_text
    assert "mac" in verify_text or "apple silicon" in verify_text

    readme_text = readme.read_text(encoding="utf-8")
    assert len(readme_text.split()) >= 80
    assert "Pisane dla:" not in readme_text
    assert "ml-guide" in readme_text


@pytest.mark.parametrize(
    "rel_path",
    [
        "agents/privacy-guardian.md",
        "docs/mcp-setup.md",
        "README.md",
    ],
)
def test_privacy_disclaimers_present(rel_path: str) -> None:
    text = (REPO_ROOT / rel_path).read_text(encoding="utf-8").lower()
    assert "dodatkowe zabezpieczenie" in text or "dodatkowym zabezpieczeniem" in text, (
        f"{rel_path} musi zaznaczać, że hook prywatności jest tylko dodatkowym zabezpieczeniem"
    )
    assert "gwarancj" in text, f"{rel_path} musi zaznaczać brak gwarancji prawnej ani bezpieczeństwa"
    assert "regulacj" in text, f"{rel_path} musi zaznaczać, że paczka nie rozstrzyga regulacji branżowych/RODO"
    assert "rodo" in text, f"{rel_path} musi zaznaczać, że paczka nie rozstrzyga podstawy prawnej RODO"


def test_no_private_traces_or_em_dashes_in_plugin_files() -> None:
    files_to_check: list[Path] = [
        REPO_ROOT / "README.md",
        REPO_ROOT / ".claude-plugin" / "plugin.json",
        REPO_ROOT / ".mcp.json",
        REPO_ROOT / ".env.example",
    ]
    files_to_check.extend(sorted((REPO_ROOT / "skills").glob("*/SKILL.md")))
    files_to_check.extend(sorted((REPO_ROOT / "agents").glob("*.md")))
    files_to_check.extend(
        p for p in sorted((REPO_ROOT / "docs").glob("*.md")) if p.is_file()
    )

    assert len(files_to_check) >= 24, "Oczekiwano co najmniej 24 plików pluginu do sprawdzenia"

    for path in files_to_check:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Znaleziono niedozwolony myślnik em-dash w {path}"
        lower = text.lower()
        # Dozwolony publiczny adres marketplace projektu w instrukcji instalacji.
        lower = lower.replace("cenkierpiotr/ml-training-kit", "<marketplace-url>")
        for term in FORBIDDEN_TERMS:
            assert term not in lower, f"Znaleziono niedozwolony ślad '{term}' w {path}"


def test_claude_plugin_validate_passes() -> None:
    claude_bin = shutil.which("claude")
    if claude_bin is None:
        pytest.skip("CLI claude niedostępne w PATH")
    proc = subprocess.run(
        [claude_bin, "plugin", "validate", "."],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, f"claude plugin validate . nie przeszło:\n{combined}"
    assert "README_MISSING" not in combined, f"README nadal zgłaszane jako brakujące:\n{combined}"
