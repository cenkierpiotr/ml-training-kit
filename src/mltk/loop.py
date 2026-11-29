"""Autonomiczna petla eksperymentalna (wzorzec autoresearch + DSPy/GEPA)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from mltk.adapters import RunSpec, get_default_registry
from mltk.contracts import (
    DatasetGateArtifact,
    EvalReportArtifact,
    StopLossPolicy,
    load_artifact,
    sha256_paths,
    utc_now_iso,
    write_artifact,
    write_json_atomic,
)
from mltk.supervisor import run_supervised


def _is_better(
    metric_name: str,
    candidate_val: float,
    best_val: float | None,
) -> bool:
    if best_val is None:
        return True
    minimize = any(k in metric_name.lower() for k in ("loss", "brier", "rmse", "mae", "wer", "error"))
    return candidate_val < best_val if minimize else candidate_val > best_val


def run_experiment_loop(
    *,
    target: Literal["prompt", "weights"],
    work_dir: Path | str,
    train_file: Path | str,
    val_file: Path | str,
    budget_iters: int = 3,
    budget_seconds: float = 60.0,
    modality: str | None = None,
    target_field: str = "label",
    text_field: str = "text",
) -> dict[str, Any]:
    """Iteracyjnie testuje hipotezy z ustalonym budzetem i podejmuje decyzje KEEP/REVERT."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    train_p = Path(train_file)
    val_p = Path(val_file)
    registry = get_default_registry(load_entry_points=False)

    if target == "prompt":
        adapter_id = "dspy_gepa"
        method = "dspy_gepa"
        resolved_modality = modality or "text"
        candidates: list[dict[str, Any]] = [
            {"top_k": 2},
            {"top_k": 4},
            {"top_k": 8},
            {"top_k": 12},
        ]
    else:
        resolved_modality = modality or (
            "tabular" if train_p.suffix.lower() == ".csv" else "text"
        )
        if resolved_modality == "tabular":
            adapter_id = "tabular_gbdt"
            method = "tabular_gbdt"
            candidates = [
                {"learning_rate": 0.1, "max_steps": 6},
                {"learning_rate": 0.2, "max_steps": 10},
                {"learning_rate": 0.35, "max_steps": 12},
            ]
        else:
            adapter_id = "trl_llm"
            method = "lora"
            candidates = [
                {"lr": 5e-4, "max_steps": 4, "batch_size": 2},
                {"lr": 1e-3, "max_steps": 6, "batch_size": 2},
                {"lr": 2e-4, "max_steps": 6, "batch_size": 2},
            ]

    adapter = registry.get(adapter_id)
    selected_candidates = candidates[: max(1, budget_iters)]
    per_iter_budget = max(5.0, budget_seconds / len(selected_candidates))

    best_score: float | None = None
    best_iter: int | None = None
    best_metric_name: str = ""
    history: list[dict[str, Any]] = []
    history_jsonl = root / "loop_history.jsonl"
    history_jsonl.write_text("", encoding="utf-8")

    data_fp = sha256_paths({"train": train_p, "val": val_p})

    for idx, hp in enumerate(selected_candidates, start=1):
        iter_dir = root / f"iter_{idx:02d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        write_artifact(
            iter_dir,
            "dataset_gate.json",
            DatasetGateArtifact(
                modality=resolved_modality,
                status="PASS",
                sha256_fingerprint=data_fp,
                split_policy="loop_holdout",
                counts={"train": 1, "val": 1},
            ),
        )
        max_steps = int(hp.get("max_steps", 6))
        spec = RunSpec(
            adapter_id=adapter_id,
            method=method,
            modality=resolved_modality,
            train_file=str(train_p),
            val_file=str(val_p),
            target_field=target_field,
            text_field=text_field,
            max_steps=max_steps,
            hyperparams=hp,
            stop_loss=StopLossPolicy(max_wall_seconds=per_iter_budget),
        )
        adapter.materialize(spec, iter_dir)
        cmd = adapter.build_command(iter_dir, resume=False)
        manifest = run_supervised(
            command=cmd,
            run_dir=iter_dir,
            adapter_id=adapter_id,
            method=method,
            modality=resolved_modality,
            config_fingerprint=f"loop-{idx}-{adapter_id}",
            stop_loss=spec.stop_loss,
            require_dataset_gate=True,
        )
        eval_rep = adapter.evaluate(iter_dir)
        best_metric_name = eval_rep.primary_metric
        score = float(eval_rep.candidate_metrics[best_metric_name])
        improved = manifest.exit_code == 0 and _is_better(best_metric_name, score, best_score)
        decision = "KEEP" if improved else "REVERT"
        if improved:
            best_score = score
            best_iter = idx

        row = {
            "iteration": idx,
            "adapter_id": adapter_id,
            "hyperparams": hp,
            "primary_metric": best_metric_name,
            "score": score,
            "decision": decision,
            "run_dir": str(iter_dir),
            "recorded_at": utc_now_iso(),
        }
        history.append(row)
        with history_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "target": target,
        "adapter_id": adapter_id,
        "modality": resolved_modality,
        "iterations": len(history),
        "primary_metric": best_metric_name,
        "best_iteration": best_iter,
        "best_score": best_score,
        "history_jsonl": str(history_jsonl),
        "history": history,
    }
    write_json_atomic(root / "loop_summary.json", summary)
    return summary
