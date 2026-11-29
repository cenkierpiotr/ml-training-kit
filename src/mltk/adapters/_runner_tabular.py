"""Deterministyczny runner tabelaryczny (Gradient Boosted Stumps) z atomowym checkpointingiem i SIGTERM=75."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
from typing import Any

from mltk.contracts import (
    EvalReportArtifact,
    ExportReportArtifact,
    write_artifact,
    write_json_atomic,
)

EXIT_PAUSED = 75
RUNNER_VERSION = "1"


class TabularResumeError(RuntimeError):
    """Blad scislego wznawiania treningu tabelarycznego."""


def _load_tabular(path: Path, target_field: str) -> tuple[list[dict[str, float]], list[float], list[str]]:
    raw_rows: list[dict[str, Any]] = []
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                raw_rows.append(dict(row))
    else:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    raw_rows.append(json.loads(s))

    if not raw_rows:
        raise ValueError(f"Brak rekordow tabelarycznych w {path}.")

    feature_cols = sorted(
        k for k in raw_rows[0].keys() if k != target_field and k not in {"id", "entity_id", "timestamp"}
    )
    features: list[dict[str, float]] = []
    targets: list[float] = []
    for row in raw_rows:
        feat_dict: dict[str, float] = {}
        for col in feature_cols:
            try:
                feat_dict[col] = float(row[col])
            except (TypeError, ValueError):
                feat_dict[col] = 0.0
        features.append(feat_dict)
        targets.append(float(row[target_field]))
    return features, targets, feature_cols


def _sigmoid(x: float) -> float:
    x_clamped = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x_clamped))


def _fit_stump(
    features: list[dict[str, float]],
    residuals: list[float],
    feature_cols: list[str],
) -> dict[str, Any]:
    best_stump: dict[str, Any] = {
        "feature": feature_cols[0],
        "threshold": 0.0,
        "left_val": 0.0,
        "right_val": 0.0,
        "sse": float("inf"),
    }
    n = len(features)
    for col in feature_cols:
        vals = sorted({row[col] for row in features})
        if len(vals) == 1:
            thresholds = [vals[0]]
        else:
            thresholds = [(vals[i] + vals[i + 1]) / 2.0 for i in range(len(vals) - 1)]
        for thr in thresholds:
            left_res = [residuals[i] for i in range(n) if features[i][col] <= thr]
            right_res = [residuals[i] for i in range(n) if features[i][col] > thr]
            left_mean = sum(left_res) / len(left_res) if left_res else 0.0
            right_mean = sum(right_res) / len(right_res) if right_res else 0.0
            sse = sum((r - left_mean) ** 2 for r in left_res) + sum((r - right_mean) ** 2 for r in right_res)
            if sse < best_stump["sse"]:
                best_stump = {
                    "feature": col,
                    "threshold": float(thr),
                    "left_val": float(left_mean),
                    "right_val": float(right_mean),
                    "sse": float(sse),
                }
    return best_stump


def _predict_raw(features: list[dict[str, float]], base_score: float, lr: float, stumps: list[dict[str, Any]]) -> list[float]:
    preds = [base_score for _ in features]
    for stump in stumps:
        col = stump["feature"]
        thr = stump["threshold"]
        lv = stump["left_val"]
        rv = stump["right_val"]
        for i, row in enumerate(features):
            preds[i] += lr * (lv if row[col] <= thr else rv)
    return preds


def _eval_binary_metrics(preds_raw: list[float], targets: list[float]) -> dict[str, float]:
    probs = [_sigmoid(p) for p in preds_raw]
    n = max(1, len(targets))
    acc = sum(1 for pr, y in zip(probs, targets) if (1.0 if pr >= 0.5 else 0.0) == y) / n
    brier = sum((pr - y) ** 2 for pr, y in zip(probs, targets)) / n
    return {"accuracy": round(acc, 4), "brier_score": round(brier, 6)}


def _compute_fingerprint(spec: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for pkey in ("train_file", "val_file"):
        h.update(Path(spec[pkey]).read_bytes())
    payload = {
        "target_field": spec.get("target_field", "label"),
        "seed": spec.get("seed", 42),
        "lr": spec.get("hyperparams", {}).get("learning_rate", 0.2),
        "runner_version": RUNNER_VERSION,
    }
    h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def run_tabular_training(
    *,
    run_dir: Path,
    resume: bool = False,
    stop_after_step: int | None = None,
    step_sleep_s: float = 0.0,
) -> dict[str, Any]:
    spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
    target_field = spec.get("target_field", "label")
    lr = float(spec.get("hyperparams", {}).get("learning_rate", 0.2))
    max_steps = int(spec.get("max_steps", 10))
    fingerprint = _compute_fingerprint(spec)

    train_x, train_y, feature_cols = _load_tabular(Path(spec["train_file"]), target_field)
    val_x, val_y, _ = _load_tabular(Path(spec["val_file"]), target_field)

    ckpt_root = run_dir / "checkpoints"
    latest_path = run_dir / "latest.json"

    stop_requested = False
    in_critical = False

    def _sig_handler(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        if in_critical:
            return
        stop_requested = True

    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    try:
        if resume:
            if not latest_path.is_file():
                raise TabularResumeError(f"Brak checkpointu {latest_path}; wznowienie zablokowane.")
            latest = json.loads(latest_path.read_text(encoding="utf-8"))
            state_path = Path(latest["checkpoint_dir"]) / "state.json"
            if not state_path.is_file():
                raise TabularResumeError(f"Brak pliku stanu {state_path}.")
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("fingerprint") != fingerprint:
                raise TabularResumeError("Niezgodny fingerprint przy wznowieniu modelu tabelarycznego.")
            step = int(state["step"])
            base_score = float(state["base_score"])
            stumps = list(state["stumps"])
            baseline_metrics = dict(state["baseline_metrics"])
        else:
            step = 0
            mean_y = sum(train_y) / len(train_y)
            mean_y = max(1e-4, min(1.0 - 1e-4, mean_y))
            base_score = math.log(mean_y / (1.0 - mean_y))
            stumps = []
            baseline_preds = [base_score for _ in val_x]
            baseline_metrics = _eval_binary_metrics(baseline_preds, val_y)
            write_json_atomic(run_dir / "baseline.json", baseline_metrics)

        def _save_ckpt(cur_step: int) -> Path:
            nonlocal in_critical
            in_critical = True
            try:
                ckpt_dir = ckpt_root / f"checkpoint-step-{cur_step:06d}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                state_payload = {
                    "step": cur_step,
                    "base_score": base_score,
                    "lr": lr,
                    "feature_cols": feature_cols,
                    "stumps": stumps,
                    "baseline_metrics": baseline_metrics,
                    "fingerprint": fingerprint,
                }
                write_json_atomic(ckpt_dir / "state.json", state_payload)
                write_json_atomic(
                    latest_path,
                    {"checkpoint_dir": str(ckpt_dir), "step": cur_step, "fingerprint": fingerprint},
                )
                existing = sorted(ckpt_root.glob("checkpoint-step-*"))
                if len(existing) > 3:
                    for old in existing[:-3]:
                        shutil.rmtree(old, ignore_errors=True)
                return ckpt_dir
            finally:
                in_critical = False

        while step < max_steps:
            cur_raw = _predict_raw(train_x, base_score, lr, stumps)
            residuals = [y - _sigmoid(p) for y, p in zip(train_y, cur_raw)]
            stump = _fit_stump(train_x, residuals, feature_cols)
            stumps.append(stump)
            step += 1

            val_raw = _predict_raw(val_x, base_score, lr, stumps)
            val_metrics = _eval_binary_metrics(val_raw, val_y)
            print(
                f"step={step} val_accuracy={val_metrics['accuracy']:.4f} brier={val_metrics['brier_score']:.6f}",
                flush=True,
            )

            _save_ckpt(step)
            if step_sleep_s > 0:
                time.sleep(step_sleep_s)

            if stop_requested or (stop_after_step is not None and step >= stop_after_step):
                return {"status": "paused", "exit_code": EXIT_PAUSED, "step": step}

        final_raw = _predict_raw(val_x, base_score, lr, stumps)
        final_metrics = _eval_binary_metrics(final_raw, val_y)
        model_payload = {
            "model_type": "gbdt_stumps",
            "base_score": base_score,
            "lr": lr,
            "feature_cols": feature_cols,
            "stumps": stumps,
            "fingerprint": fingerprint,
        }
        write_json_atomic(run_dir / "tabular_model.json", model_payload)

        delta_acc = round(final_metrics["accuracy"] - baseline_metrics["accuracy"], 4)
        delta_brier = round(final_metrics["brier_score"] - baseline_metrics["brier_score"], 6)
        decision = "PROMOTE" if final_metrics["brier_score"] <= baseline_metrics["brier_score"] else "REJECT"
        eval_art = EvalReportArtifact(
            modality="tabular",
            evaluator="tabular_gbdt_holdout",
            primary_metric="brier_score",
            baseline_metrics=baseline_metrics,
            candidate_metrics=final_metrics,
            delta={"accuracy": delta_acc, "brier_score": delta_brier},
            decision=decision,  # type: ignore[arg-type]
            reason=f"Brier={final_metrics['brier_score']:.6f} vs baseline={baseline_metrics['brier_score']:.6f}.",
        )
        write_artifact(run_dir, "eval_report.json", eval_art)

        export_art = ExportReportArtifact(
            artifact_format="tabular_json",
            output_path=str(run_dir / "tabular_model.json"),
            post_quant_metrics=final_metrics,
            max_regression_pct=0.0,
            regression_pct=0.0,
            smoke_passed=bool(stumps),
        )
        write_artifact(run_dir, "export_report.json", export_art)
        write_json_atomic(run_dir / "DONE", {"status": "done", "step": step})
        return {"status": "completed", "exit_code": 0, "step": step, "metrics": final_metrics}
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Runner tabelaryczny GBDT z atomowym resume.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-step", type=int, default=None)
    parser.add_argument("--step-sleep-s", type=float, default=0.0)
    args = parser.parse_args(argv)
    try:
        res = run_tabular_training(
            run_dir=Path(args.run_dir),
            resume=args.resume,
            stop_after_step=args.stop_after_step,
            step_sleep_s=args.step_sleep_s,
        )
        return int(res.get("exit_code", 0))
    except TabularResumeError as exc:
        print(f"BLAD WZNOWIENIA: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
