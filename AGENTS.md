# AGENTS.md - Cross-Harness Guide for ml-training-kit

This repository implements a vendor-agnostic **Training OS** for ML/AI model training across multiple paradigms (weight-free prompt optimization, tabular GBDT/TabPFN, LLM SFT/DPO/Dr.GRPO/OPD, vision/diffusion, time-series, audio, graphs, SciML, and robotics).

## Primary Interface (Single Source of Truth)
All coding agents (Claude Code, Cursor, Codex, CLI terminals) should interact through the zero-dependency Control Plane CLI with `--json`:

```bash
mltk doctor --json
mltk matrix --format json
mltk adapters --json
mltk frameworks --json
mltk dataset-eval --train data/train.jsonl --test data/test.jsonl --write-artifact runs/r1/dataset_gate.json --json
mltk run --adapter tabular_gbdt --spec spec.json --run-dir runs/r1 --json
mltk loop --target prompt --work-dir runs/loop1 --train data/train.jsonl --val data/val.jsonl --json
mltk eject --run-dir runs/r1 --out-dir ./standalone_project --json
```

## Four-Artifact Contract (`run_dir/`)
Every supervised run enforces four atomic JSON artifacts:
1. `dataset_gate.json` (`PASS` / `WARN` / `FAIL`) - blocks training on `FAIL` (schema errors, duplicates, split leaks, group/time leaks, PII).
2. `train_manifest.json` - written by `mltk-supervisor` with `flock`, `SIGTERM=75` pause handling, and stop-loss guards (`wall_clock_limit`, `budget_limit_usd`, `nan_divergence`).
3. `eval_report.json` - candidate vs baseline on frozen holdout (`PROMOTE` / `REJECT`).
4. `export_report.json` - exported artifact verification and smoke check.

## Trust Tiers
- `verified_cpu`: End-to-end verified in deterministic CPU CI (including `interrupt -> resume` where applicable).
- `verified_gpu`: Verified on physical GPU with logged `interrupt -> resume` and stop-loss.
- `runnable`: Validated config/adapter template ready for isolated `uv`/OCI execution; requires smoke test on target hardware.
- `reference`: Architectural/method decision card only (`config_template: null`).

## Privacy & Cost Guardrails
- Never send raw sensitive data to cloud GPUs or remote MCP servers without legal basis.
- Paid cloud GPUs require explicit user consent and a hard USD budget cap (`max_cost_usd`).
- Run `mltk secret-scan . --json` before committing changes.
