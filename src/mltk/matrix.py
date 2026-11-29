"""Generator przefiltrowanej macierzy metod, frameworkow i poziomow zaufania."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from mltk.adapters import get_default_registry
from mltk.catalog import load_catalog, load_frameworks


def build_matrix_rows(
    *,
    modality: str | None = None,
    paradigm: str | None = None,
    tier: str | None = None,
) -> list[dict[str, Any]]:
    """Laczy katalog metod, frameworki i rejestr adapterow w jedna tabele decyzyjna."""
    methods = load_catalog()
    frameworks = load_frameworks()
    registry = get_default_registry(load_entry_points=False)
    adapters_by_id = {a.adapter_id: a for a in registry.list_adapters()}

    fw_by_method: dict[str, list[str]] = {}
    for fw in frameworks:
        for mid in fw.methods:
            fw_by_method.setdefault(mid, []).append(fw.id)

    rows: list[dict[str, Any]] = []
    for card in methods:
        resolved_tier = card.trust_tier or "reference"
        if card.adapter_id and card.adapter_id in adapters_by_id:
            adapter_tier = adapters_by_id[card.adapter_id].trust_tier
            if resolved_tier == "reference":
                resolved_tier = adapter_tier

        if modality and modality not in card.modalities:
            continue
        if paradigm and card.paradigm != paradigm:
            continue
        if tier and resolved_tier != tier:
            continue

        rows.append(
            {
                "id": card.id,
                "name": card.name,
                "family": card.family,
                "paradigm": card.paradigm,
                "lifecycle_stage": card.lifecycle_stage,
                "modalities": list(card.modalities),
                "trust_tier": resolved_tier,
                "adapter_id": card.adapter_id,
                "frameworks": fw_by_method.get(card.id, []),
                "tool": card.tool,
            }
        )
    return rows


def render_matrix_markdown(rows: list[dict[str, Any]]) -> str:
    """Formatuje macierz metod jako tabele Markdown."""
    lines = [
        "| ID | Metoda | Paradygmat | Stadium | Modalnosci | Trust Tier | Adapter |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        mods = ", ".join(r["modalities"])
        ad = r["adapter_id"] or "-"
        lines.append(
            f"| `{r['id']}` | {r['name']} | `{r['paradigm']}` | `{r['lifecycle_stage']}` | {mods} | `{r['trust_tier']}` | `{ad}` |"
        )
    return "\n".join(lines)


def render_matrix_html(rows: list[dict[str, Any]]) -> str:
    """Generuje samodzielny plik HTML z filtrowaniem JS bez zewnetrznych zaleznosci CDN."""
    rows_json = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    modalities = sorted({m for r in rows for m in r["modalities"]})
    tiers = sorted({str(r["trust_tier"]) for r in rows})
    paradigms = sorted({str(r["paradigm"]) for r in rows})

    mod_opts = "".join(f'<option value="{html.escape(m)}">{html.escape(m)}</option>' for m in modalities)
    tier_opts = "".join(f'<option value="{html.escape(t)}">{html.escape(t)}</option>' for t in tiers)
    para_opts = "".join(f'<option value="{html.escape(p)}">{html.escape(p)}</option>' for p in paradigms)

    return f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<title>ml-training-kit Method Matrix</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
.controls {{ display: flex; gap: 12px; margin-bottom: 16px; flex-wrap: wrap; }}
select, input {{ padding: 8px 10px; border-radius: 6px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; }}
table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
th, td {{ border-bottom: 1px solid #334155; padding: 8px 10px; text-align: left; }}
th {{ background: #1e293b; position: sticky; top: 0; }}
.tier-verified_cpu, .tier-verified_gpu {{ color: #4ade80; font-weight: 600; }}
.tier-runnable {{ color: #facc15; font-weight: 600; }}
.tier-reference {{ color: #94a3b8; }}
</style>
</head>
<body>
<h1>ml-training-kit: Macierz Metod i Trust Tiers (<span id="count">{len(rows)}</span>)</h1>
<div class="controls">
  <input id="q" type="search" placeholder="Szukaj metody lub narzedzia...">
  <select id="mod"><option value="">Wszystkie modalnosci</option>{mod_opts}</select>
  <select id="para"><option value="">Wszystkie paradygmaty</option>{para_opts}</select>
  <select id="tier"><option value="">Wszystkie Trust Tiers</option>{tier_opts}</select>
</div>
<table>
  <thead><tr><th>ID</th><th>Nazwa</th><th>Paradygmat</th><th>Stadium</th><th>Modalnosci</th><th>Trust Tier</th><th>Adapter</th></tr></thead>
  <tbody id="tbody"></tbody>
</table>
<script>
const ROWS = {rows_json};
const q = document.getElementById('q');
const mod = document.getElementById('mod');
const para = document.getElementById('para');
const tier = document.getElementById('tier');
const tbody = document.getElementById('tbody');
const count = document.getElementById('count');
function esc(s) {{ return String(s).replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}
function render() {{
  const query = q.value.toLowerCase();
  const filtered = ROWS.filter(r => {{
    if (mod.value && !r.modalities.includes(mod.value)) return false;
    if (para.value && r.paradigm !== para.value) return false;
    if (tier.value && r.trust_tier !== tier.value) return false;
    if (query && !(r.id + ' ' + r.name + ' ' + r.tool).toLowerCase().includes(query)) return false;
    return true;
  }});
  count.textContent = filtered.length;
  tbody.innerHTML = filtered.map(r => `<tr>
    <td><code>${{esc(r.id)}}</code></td>
    <td>${{esc(r.name)}}</td>
    <td>${{esc(r.paradigm)}}</td>
    <td>${{esc(r.lifecycle_stage)}}</td>
    <td>${{esc(r.modalities.join(', '))}}</td>
    <td class="tier-${{esc(r.trust_tier)}}">${{esc(r.trust_tier)}}</td>
    <td>${{esc(r.adapter_id || '-')}}</td>
  </tr>`).join('');
}}
[q, mod, para, tier].forEach(el => el.addEventListener('input', render));
render();
</script>
</body>
</html>
"""
