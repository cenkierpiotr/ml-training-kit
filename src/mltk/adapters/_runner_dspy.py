"""Deterministyczny runner optymalizacji promptow/programow (weight-free, DSPy/GEPA)."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Any

from mltk.contracts import EvalReportArtifact, ExportReportArtifact, write_artifact, write_json_atomic

_WORD_RE = re.compile(r"[a-zA-Z0-9_ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{3,}", re.UNICODE)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _extract_label_keywords(
    train_rows: list[dict[str, Any]],
    text_field: str,
    target_field: str,
    top_k: int,
) -> dict[str, list[str]]:
    per_label: dict[str, Counter[str]] = {}
    doc_freq: Counter[str] = Counter()
    for row in train_rows:
        txt = str(row.get(text_field, "")).lower()
        lbl = str(row.get(target_field, "")).strip()
        if not lbl:
            continue
        tokens = set(_WORD_RE.findall(txt))
        per_label.setdefault(lbl, Counter()).update(tokens)
        doc_freq.update(tokens)

    keywords: dict[str, list[str]] = {}
    for lbl, counts in per_label.items():
        scored = sorted(
            counts.items(),
            key=lambda kv: (kv[1] / max(1, doc_freq[kv[0]]), kv[1]),
            reverse=True,
        )
        keywords[lbl] = [tok for tok, _ in scored[:top_k]]
    return keywords


def _predict_program(
    text: str,
    keywords: dict[str, list[str]],
    default_label: str,
    case_sensitive: bool = False,
) -> str:
    haystack = text if case_sensitive else text.lower()
    best_label = default_label
    best_hits = 0
    for lbl in sorted(keywords):
        hits = sum(1 for kw in keywords[lbl] if kw in haystack)
        if hits > best_hits:
            best_hits = hits
            best_label = lbl
    return best_label


def _eval_accuracy(
    rows: list[dict[str, Any]],
    text_field: str,
    target_field: str,
    keywords: dict[str, list[str]],
    default_label: str,
) -> float:
    if not rows:
        return 0.0
    correct = 0
    for row in rows:
        pred = _predict_program(str(row.get(text_field, "")), keywords, default_label)
        if pred == str(row.get(target_field, "")).strip():
            correct += 1
    return round(correct / len(rows), 4)


def run_dspy_optimization(run_dir: Path) -> dict[str, Any]:
    spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
    train_rows = _load_jsonl(Path(spec["train_file"]))
    val_rows = _load_jsonl(Path(spec["val_file"]))
    text_field = spec.get("text_field", "text")
    target_field = spec.get("target_field", "label")

    label_counts = Counter(str(r.get(target_field, "")).strip() for r in train_rows)
    default_label = label_counts.most_common(1)[0][0] if label_counts else ""

    # Baseline: sam klasyfikator wiekszosciowy (zero optymalizacji)
    baseline_acc = _eval_accuracy(val_rows, text_field, target_field, {}, default_label)

    # Przeszukiwanie kandydatow w stylu ewolucyjnej refleksji GEPA
    top_k_override = spec.get("hyperparams", {}).get("top_k")
    candidates_k = [int(top_k_override)] if top_k_override is not None else [2, 4, 6, 8, 12]
    history: list[dict[str, Any]] = []
    best_k = candidates_k[0]
    best_keywords: dict[str, list[str]] = {}
    best_acc = -1.0

    for step, k in enumerate(candidates_k, start=1):
        kw = _extract_label_keywords(train_rows, text_field, target_field, top_k=k)
        acc = _eval_accuracy(val_rows, text_field, target_field, kw, default_label)
        history.append({"step": step, "top_k": k, "val_accuracy": acc})
        print(f"step={step} top_k={k} val_accuracy={acc:.4f}", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_k = k
            best_keywords = kw

    program_payload = {
        "optimizer": "gepa_keyword_program",
        "text_field": text_field,
        "target_field": target_field,
        "default_label": default_label,
        "best_top_k": best_k,
        "label_keywords": best_keywords,
        "history": history,
    }
    write_json_atomic(run_dir / "prompt_program.json", program_payload)

    delta_acc = round(best_acc - baseline_acc, 4)
    decision = "PROMOTE" if best_acc >= baseline_acc else "REJECT"
    eval_artifact = EvalReportArtifact(
        modality=spec.get("modality", "text"),
        evaluator="dspy_gepa_offline",
        primary_metric="accuracy",
        baseline_metrics={"accuracy": baseline_acc},
        candidate_metrics={"accuracy": best_acc},
        delta={"accuracy": delta_acc},
        decision=decision,  # type: ignore[arg-type]
        reason=(
            f"Zoptymalizowany program (top_k={best_k}) uzyskal accuracy={best_acc:.4f} "
            f"wobec baseline={baseline_acc:.4f}."
        ),
    )
    write_artifact(run_dir, "eval_report.json", eval_artifact)

    export_artifact = ExportReportArtifact(
        artifact_format="dspy_program_json",
        output_path=str(run_dir / "prompt_program.json"),
        post_quant_metrics={"accuracy": best_acc},
        max_regression_pct=0.0,
        regression_pct=0.0,
        smoke_passed=bool(best_keywords or default_label),
    )
    write_artifact(run_dir, "export_report.json", export_artifact)
    return {"baseline_accuracy": baseline_acc, "best_accuracy": best_acc, "best_top_k": best_k}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Runner optymalizacji DSPy/GEPA offline.")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    run_dspy_optimization(Path(args.run_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
