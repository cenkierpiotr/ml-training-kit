# ml-training-kit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `ml-training-kit`, a self-contained Claude Code plugin (skills, 9 personas, privacy hook, MCP docs/configs, method catalog, decision engine, dataset gate, hardware/config planner, atomic checkpoint/resume training engine, E2E example, and tests) that guides beginners through end-to-end model training.

**Architecture:** Approach A (accepted): a thin Python package (`mltk`) plus declarative YAML catalogs (`catalog/methods.yaml`, `catalog/decision_rules.yaml`), framework config templates (`configs/`), Claude Code plugin metadata (`.claude-plugin/plugin.json`, `skills/`, `agents/`, `hooks/`, `.mcp.json`), and bash helpers (`scripts/install.sh`, `scripts/train_ctl.sh`). The core workflow is data-type agnostic; LLM has a runnable, verified end-to-end path in v1 while vision and tabular/signals ship with method cards and clearly marked untested templates.

**Tech Stack:** Python 3.12+, PyTorch 2.15.0 (CPU tested locally; CUDA/ROCm documented), Transformers 5.24.1, TRL 1.19.0, PEFT 0.22.0, Datasets 5.2.0, Accelerate 1.16.0, PyYAML 6.0.4, Pydantic 2.14.4, pytest 9.2.0, `uv`, Claude Code plugin CLI (`claude plugin validate`).

**Spec:** `docs/superpowers/specs/2026-11-28-ml-training-kit-design.md`

## Global Constraints

- Self-contained: zero references to author-private infrastructure, personal paths, usernames, or private servers.
- Zero secrets in the repository; only `.env.example` placeholders and `.mcp.json` references; automated secret scan must pass.
- Paid resources (cloud GPU) require explicit consent flag and hard cost limit; never auto-provision without both.
- Hard training rules: atomic full-state checkpoints (weights/adapter, optimizer, scheduler, RNG, epoch/step/data position, best metric, data+config fingerprint), `SIGTERM` graceful stop with exit code `75`, `DONE` marker on completion, auto-resume NEVER silently starts from zero.
- Every method in the catalog has a card with explicit status: `przetestowane`, `szablon nieprzetestowany`, or `tylko opis`.
- Everything not locally verified on real hardware (GPU templates, AMD/Mac paths, cloud MCPs) must be explicitly marked as untested.
- Every skill (`skills/*/SKILL.md`) and every persona (`agents/*.md`) has clear description, entry conditions, exit conditions, and guardrails.
- Single main entry skill (`ml-guide`) orchestrates other skills and personas; supports learning mode (`nauka`) and guided mode (`prowadzenie`).
- All user-facing Polish copy uses full Polish diacritics and avoids em-dashes.

## Review Focus

1. **Corrupt or missing checkpoint on `--resume`:** If `--resume` is passed when no checkpoint exists, or when checkpoint files are truncated, or when dataset/config fingerprint changed, the trainer MUST fail with a clear error (non-zero exit) and NEVER silently start from step 0.
2. **Data leakage across splits disguised by whitespace/casing:** Exact and normalized/near-duplicate overlap between `train` and `val`/`test` must trigger a critical blocker (`nie trenować`) in `dataset_eval`.
3. **Paid GPU requested without consent or cost cap:** `planner` and `selector` must flag missing consent or missing budget cap as a blocking gate before any cloud GPU recommendation can execute.
4. **Hardware edge cases in `doctor`:** Missing `nvidia-smi`/`rocm-smi`, CPU-only Linux, low disk space, or missing optional packages must produce structured diagnostics with clear next steps instead of crashing.
5. **Privacy hook bypass / false sense of security:** The `PreToolUse` privacy hook must block obvious reads of `private_data/` (via Read path or Bash command), exit cleanly on normal files, and every mention in docs/skills must explicitly state it is an auxiliary guardrail, not a legal/security guarantee.

---

## File Structure

- `.claude-plugin/plugin.json` - Claude Code plugin manifest.
- `.mcp.json`, `.env.example`, `.gitignore`, `pyproject.toml`, `README.md`.
- `docs/mcp-setup.md`, `docs/cost-and-cloud-gpu.md`, `docs/verification-status.md`.
- `catalog/methods.yaml`, `catalog/decision_rules.yaml`.
- `configs/llm/*.yaml`, `configs/vision/*.yaml`, `configs/tabular_signals/*.yaml`.
- `hooks/hooks.json`, `hooks/privacy-guard.py`.
- `skills/*/SKILL.md` (11 skills, entry point `ml-guide`).
- `agents/*.md` (9 personas).
- `scripts/install.sh`, `scripts/train_ctl.sh`, `scripts/secret_scan.py`.
- `src/mltk/{__init__,cli,doctor,catalog,selector,dataset_eval,planner,trainer,exporter}.py`, `src/mltk/examples/run_e2e_tiny.py`.
- `tests/test_{doctor,catalog_and_selector,dataset_eval,planner,trainer_resume,e2e_and_export,privacy_hook_and_secrets,plugin_structure}.py`.

---

### Task 1: Repository Bootstrap, Package Manifest, and Plugin Skeleton

**Files:**
- Create: `.gitignore`, `pyproject.toml`, `.claude-plugin/plugin.json`, `.env.example`, `.mcp.json`, `src/mltk/__init__.py`
- Test: `tests/test_doctor.py` (minimal import smoke)

**Interfaces:**
- Produces: installable `mltk` package (`mltk.__version__`), valid `.claude-plugin/plugin.json`.

- [ ] **Step 1: Initialize git repository on `main` branch and commit accepted spec + plan**
Run: `git init -b main && git add docs/ && git commit -m "docs: add accepted design spec and implementation plan"`
Expected: clean initial commit on `main`.

- [ ] **Step 2: Create package & plugin skeleton (`.gitignore`, `pyproject.toml`, `.claude-plugin/plugin.json`, `.env.example`, `.mcp.json`, `src/mltk/__init__.py`)**
Pin verified core library versions in `pyproject.toml` (`torch`, `transformers`, `trl`, `peft`, `datasets`, `accelerate`, `pyyaml`, `pydantic`) and register console script `mltk = "mltk.cli:main"`.

- [ ] **Step 3: Install editable `mltk` into `./mltk-venv` and verify import**
Run: `uv pip install --python ./mltk-venv/bin/python --no-deps -e . && ./mltk-venv/bin/python -c "import mltk; print(mltk.__version__)"`
Expected: prints `0.1.0`.

- [ ] **Step 4: Commit skeleton**
Run: `git add .gitignore pyproject.toml .claude-plugin .env.example .mcp.json src/mltk/__init__.py && git commit -m "feat: scaffold ml-training-kit plugin and Python package"`

---

### Task 2: Hardware & Environment Doctor (`src/mltk/doctor.py`)

**Files:**
- Create: `src/mltk/doctor.py`
- Test: `tests/test_doctor.py`

**Interfaces:**
- Produces:
  - `HardwareProfile` dataclass (`os_name`, `python_version`, `cpu_cores`, `ram_gb`, `free_disk_gb`, `accelerator`: `"cuda"|"rocm"|"mps"|"cpu"`, `gpu_count`, `gpu_name`, `vram_gb`, `bf16_supported`)
  - `DoctorReport` dataclass (`hardware: HardwareProfile`, `packages: dict[str, str | None]`, `status: Literal["ok", "warn", "fail"]`, `missing: list[str]`, `recommendations: list[str]`)
  - `run_doctor(probe_override: dict | None = None) -> DoctorReport`
  - `format_doctor_report(report: DoctorReport) -> str`

- [ ] **Step 1: Write failing tests in `tests/test_doctor.py`**
Cover: live CPU host probe (no crash, valid fields), NVIDIA CUDA probe override (Ampere 24GB -> bf16 True, recommends Axolotl), weak GPU 8GB -> recommends Unsloth/QLoRA, AMD ROCm probe, Apple Silicon MPS probe, low disk (<15GB) -> `warn`/`fail` + clear missing/action message, missing `torch` -> `fail` listing `torch`.

- [ ] **Step 2: Run pytest to verify RED**
Run: `./mltk-venv/bin/pytest tests/test_doctor.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'mltk.doctor'`).

- [ ] **Step 3: Implement `src/mltk/doctor.py`**
Use stdlib (`platform`, `os`, `shutil`, `subprocess`, `importlib.metadata`) with optional probe injection for deterministic unit tests and safe fallbacks when `nvidia-smi`/`rocm-smi` are absent.

- [ ] **Step 4: Run pytest to verify GREEN**
Run: `./mltk-venv/bin/pytest tests/test_doctor.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**
Run: `git add src/mltk/doctor.py tests/test_doctor.py && git commit -m "feat: add hardware and environment doctor"`

---

### Task 3: Full Method Catalog and Rule-Based Training Selector

**Files:**
- Create: `catalog/methods.yaml`, `catalog/decision_rules.yaml`, `src/mltk/catalog.py`, `src/mltk/selector.py`
- Test: `tests/test_catalog_and_selector.py`

**Interfaces:**
- Produces:
  - `MethodCard` model (required fields: `id`, `name`, `family`, `when_to_use`, `when_not_to_use`, `data_format`, `data_volume_hint`, `hardware`, `tool`, `config_template`, `metrics`, `common_errors`, `source`, `status` in `{"przetestowane", "szablon nieprzetestowany", "tylko opis"}`)
  - `load_catalog(path: Path | None = None) -> list[MethodCard]`
  - `SelectionRequest` model (`goal`, `success_metric`, `data_type`, `sample_count`, `has_labels`, `label_type`, `hardware_vram_gb`, `gpu_count`, `time_hours`, `budget_usd`, `budget_consent`, `privacy_level`, `license_constraint`, `tried_prompting_or_rag`, `dataset_gate_status`)
  - `SelectionResult` model (`decision`: `"train"|"dont_train"|"fix_data_first"|"insufficient_resources"`, `recommended_method`, `cheaper_alternative`, `reasons`, `rejected_options`, `risks`, `missing_inputs`, `rule_ids`)
  - `select_training(request: SelectionRequest, rules_path: Path | None = None, catalog_path: Path | None = None) -> SelectionResult`

- [ ] **Step 1: Write failing tests in `tests/test_catalog_and_selector.py`**
Cover:
  - All 12 families from spec present (`pretraining`, `adaptation`, `alignment`, `efficiency`, `learning_schemes`, `scaling`, `model_types`, `generative_adversarial`, `metric_learning`, `imitation`, `reasoning`, `non_training_alternatives`) and every specific method named in the spec exists with a valid card and status.
  - Missing required inputs return `missing_inputs`.
  - Scenario 1 ("nie trenuj"): LLM task with <100 examples and `tried_prompting_or_rag=False` -> `dont_train`, recommends prompting/RAG.
  - Scenario 2 ("najpierw popraw dane"): `dataset_gate_status="nie trenować"` -> `fix_data_first`.
  - Scenario 3 ("za mało sprzętu lub czasu"): 70B full fine-tuning on 8GB VRAM with 0 USD budget -> `insufficient_resources` with concrete compromises.
  - Scenario 4 (LLM QLoRA on 12-24GB GPU with 2000 labeled pairs, prompting tried) -> `train` with `qlora` + `sft`, cheaper alternative, rejected options, risks.
  - Scenario 5 (LLM preference pairs) -> `train` with `dpo` or `orpo`.
  - Scenario 6 (Vision 3D segmentation, sensitive data) -> `train` with `vision_segmentation` (MONAI, status `szablon nieprzetestowany`) + sensitive-data warning.
  - Scenario 7 (Tabular supervised) -> `train` with `tabular_gbdt`, cheaper alternative noted.
  - Scenario 8 (Paid cloud GPU without `budget_consent=True`) -> blocks paid recommendation and flags consent requirement.

- [ ] **Step 2: Run pytest to verify RED**
Run: `./mltk-venv/bin/pytest tests/test_catalog_and_selector.py -v`
Expected: FAIL.

- [ ] **Step 3: Author `catalog/methods.yaml`, `catalog/decision_rules.yaml`, `src/mltk/catalog.py`, `src/mltk/selector.py`**
All decision logic lives in `catalog/decision_rules.yaml` evaluated cleanly by `selector.py`.

- [ ] **Step 4: Run pytest to verify GREEN**
Run: `./mltk-venv/bin/pytest tests/test_catalog_and_selector.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**
Run: `git add catalog/ src/mltk/catalog.py src/mltk/selector.py tests/test_catalog_and_selector.py && git commit -m "feat: add full method catalog and rule-based training selector"`

---

### Task 4: Dataset Evaluation & Hard Quality Gate (`src/mltk/dataset_eval.py`)

**Files:**
- Create: `src/mltk/dataset_eval.py`
- Test: `tests/test_dataset_eval.py`

**Interfaces:**
- Produces:
  - `DatasetGateReport` model (`gate`: `"gotowy"|"z zastrzeżeniami"|"nie trenować"`, `counts`, `schema_errors`, `missing_values`, `exact_duplicates`, `near_duplicates`, `split_leaks`, `class_distribution`, `length_stats`, `pii_findings`, `warnings`, `blockers`)
  - `evaluate_dataset(splits: dict[str, Path], required_fields: list[str], text_field: str = "text", label_field: str | None = None, near_dup_threshold: float = 0.85) -> DatasetGateReport`

- [ ] **Step 1: Write failing tests in `tests/test_dataset_eval.py`**
Cover:
  - Clean train/val/test JSONL -> `gotowy`.
  - Injected schema errors (missing required field / bad JSON) -> `nie trenować` with `schema_errors`.
  - Injected exact duplicate inside `train` -> `z zastrzeżeniami` (or blocker if ratio high).
  - Injected near-duplicate (minor wording/punctuation change) -> detected in `near_duplicates`.
  - Injected split leakage (exact and case/whitespace-normalized overlap between `train` and `test`) -> `nie trenować` with `split_leaks`.
  - Injected PII (email, PESEL, Polish phone) -> flagged in `pii_findings` and triggers blocker/warning.
  - Severe class imbalance -> flagged in `warnings`.

- [ ] **Step 2: Run pytest to verify RED**
Run: `./mltk-venv/bin/pytest tests/test_dataset_eval.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `src/mltk/dataset_eval.py`**
Implement streaming JSONL/CSV loader, schema validation, normalized text hashing for exact duplicates & split leaks, token-shingle Jaccard similarity for near-duplicates, length percentiles, label balance, and regex PII detection (email, phone, PESEL, API key patterns).

- [ ] **Step 4: Run pytest to verify GREEN**
Run: `./mltk-venv/bin/pytest tests/test_dataset_eval.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**
Run: `git add src/mltk/dataset_eval.py tests/test_dataset_eval.py && git commit -m "feat: add dataset evaluator and blocking quality gate"`

---

### Task 5: Hardware/Goal/Time Configuration Planner (`src/mltk/planner.py`)

**Files:**
- Create: `src/mltk/planner.py`
- Test: `tests/test_planner.py`

**Interfaces:**
- Consumes: `HardwareProfile` from `mltk.doctor`.
- Produces:
  - `PlanRequest` model (`hardware: HardwareProfile`, `profile`: `"szybki test"|"zbalansowany"|"najlepsza jakość"`, `model_params_b: float`, `method: str`, `dataset_rows: int`, `avg_tokens: int`, `time_budget_hours: float`, `cost_budget_usd: float`, `budget_consent: bool`)
  - `TrainingPlan` model (`framework`, `method`, `precision`, `micro_batch_size`, `grad_accum_steps`, `seq_len`, `learning_rate`, `lr_scheduler`, `epochs`, `eval_every_steps`, `checkpoint_every_steps`, `estimated_vram_gb`, `estimated_hours`, `uncertainty_note`, `fits_hardware`, `fits_time`, `compromises`, `oom_fallback_order`, `cloud_gate_required`)
  - `build_training_plan(req: PlanRequest) -> TrainingPlan`
  - `recalibrate_plan(plan: TrainingPlan, observed_sec_per_step: float, observed_peak_vram_gb: float, hourly_gpu_cost_usd: float = 0.0) -> dict`
  - `apply_oom_step(config: dict, step_index: int) -> tuple[dict, str]`

- [ ] **Step 1: Write failing tests in `tests/test_planner.py`**
Cover:
  - Sample hardware profiles: CPU-only, 8GB NVIDIA (picks Unsloth + QLoRA 4-bit), 24GB NVIDIA Ampere (picks Axolotl + QLoRA/bf16), 80GB A100 (supports LoRA/full FT).
  - Three quality profiles (`szybki test`, `zbalansowany`, `najlepsza jakość`) adjust epochs/seq_len/eval cadence.
  - Estimates explicitly include non-empty `uncertainty_note` stating pre-calibration estimates are approximate.
  - Calibration (`recalibrate_plan`) computes exact ETA and estimated cost from real `observed_sec_per_step`.
  - Goal that doesn't fit VRAM or time sets `fits_hardware=False` or `fits_time=False` and returns non-empty `compromises`.
  - Fixed OOM fallback order (`apply_oom_step`) lowers batch -> increases grad_accum -> enables grad_checkpointing -> lowers seq_len -> lowers LoRA rank, returning human-readable change log entry each step.
  - Cloud GPU cost > 0 without `budget_consent=True` sets `cloud_gate_required=True`.

- [ ] **Step 2: Run pytest to verify RED**
Run: `./mltk-venv/bin/pytest tests/test_planner.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `src/mltk/planner.py`**

- [ ] **Step 4: Run pytest to verify GREEN**
Run: `./mltk-venv/bin/pytest tests/test_planner.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**
Run: `git add src/mltk/planner.py tests/test_planner.py && git commit -m "feat: add config planner with calibration and OOM fallback"`

---

### Task 6: Resilient Training Engine (Atomic Checkpoints, SIGTERM=75, Strict Auto-Resume, Smoke/Baseline) & Background Runner

**Files:**
- Create: `src/mltk/trainer.py`, `src/mltk/exporter.py`, `src/mltk/examples/run_e2e_tiny.py`, `scripts/train_ctl.sh`, `scripts/install.sh`
- Test: `tests/test_trainer_resume.py`, `tests/test_e2e_and_export.py`

**Interfaces:**
- Produces:
  - `TrainConfig` dataclass (`run_dir`, `train_file`, `val_file`, `seed`, `max_steps`, `batch_size`, `lr`, `checkpoint_every`, `eval_every`, `keep_last_checkpoints=3`, `lora_r=4`, `model_name_or_path` or tiny local GPT2Config for offline deterministic CPU testing, `resume: bool`, `smoke_test: bool`, `stop_after_step: int | None`)
  - `EXIT_PAUSED = 75`
  - `run_training(cfg: TrainConfig) -> dict` (writes baseline before step 1, atomic checkpoints via tmp dir + rename + `latest.json`, keeps last 3, handles `SIGTERM`/`SIGINT` cleanly -> saves checkpoint and returns/exits `75`, writes `DONE` file on full completion, verifies data+config fingerprint on `--resume` and raises `ResumeError` instead of silently starting from zero)
  - `export_and_verify(run_dir: Path, export_dir: Path, sample_prompt: str) -> dict` (merges LoRA adapter into base model, saves safetensors + tokenizer + export report, loads exported model fresh and runs smoke inference)
  - `run_e2e_example(work_dir: Path) -> dict` (generates deterministic public-style tiny dataset, runs dataset gate, baseline, smoke test, interrupt-and-resume parity check, full tiny training, evaluation vs baseline, export, and inference check)

- [ ] **Step 1: Write failing tests in `tests/test_trainer_resume.py` and `tests/test_e2e_and_export.py`**
Cover:
  - `--resume` on empty run_dir raises `ResumeError` (NEVER silently starts from step 0).
  - `--resume` with altered dataset or config fingerprint raises `ResumeError`.
  - `--resume` with corrupted/truncated checkpoint raises `ResumeError`.
  - Interrupt-and-resume parity: continuous 6-step run vs paused at step 2 (exit/status `75`) + resumed to step 6 produce matching weights (max abs diff < 1e-5) and matching step history, and produce `DONE` marker + keep at most 3 checkpoints.
  - Smoke test runs minimal steps and writes baseline metric before step 1.
  - End-to-end example completes export and fresh model inference load.

- [ ] **Step 2: Run pytest to verify RED**
Run: `./mltk-venv/bin/pytest tests/test_trainer_resume.py tests/test_e2e_and_export.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `src/mltk/trainer.py`, `src/mltk/exporter.py`, `src/mltk/examples/run_e2e_tiny.py`, `scripts/train_ctl.sh`, `scripts/install.sh`**

- [ ] **Step 4: Run pytest to verify GREEN**
Run: `./mltk-venv/bin/pytest tests/test_trainer_resume.py tests/test_e2e_and_export.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**
Run: `git add src/mltk/trainer.py src/mltk/exporter.py src/mltk/examples/ scripts/ tests/test_trainer_resume.py tests/test_e2e_and_export.py && git commit -m "feat: add atomic checkpoint trainer, strict resume, exporter, and E2E example"`

---

### Task 7: CLI Entrypoint, Privacy Hook, Secret Scanner, and Framework Config Templates

**Files:**
- Create: `src/mltk/cli.py`, `hooks/hooks.json`, `hooks/privacy-guard.py`, `scripts/secret_scan.py`, `configs/llm/*.yaml`, `configs/vision/*.yaml`, `configs/tabular_signals/*.yaml`
- Test: `tests/test_privacy_hook_and_secrets.py`

**Interfaces:**
- Consumes: `doctor`, `catalog`, `selector`, `dataset_eval`, `planner`, `trainer`, `exporter`, `run_e2e_tiny`.
- Produces: CLI subcommands (`doctor`, `catalog`, `select`, `dataset-eval`, `plan`, `train`, `resume-test`, `export`, `e2e`, `secret-scan`), `PreToolUse` privacy hook blocking `private_data/` reads, secret scanner covering repo files.

- [ ] **Step 1: Write failing tests in `tests/test_privacy_hook_and_secrets.py`**
Cover:
  - Privacy hook blocks `Read` targeting `private_data/records.jsonl` (exit 2 / JSON deny).
  - Privacy hook blocks `Bash` command reading `private_data/`.
  - Privacy hook allows normal project files (`README.md`, `configs/llm/cpu_tiny_lora_e2e.yaml`).
  - Secret scanner detects injected fake HF (`hf_...`), OpenAI (`sk-...`), W&B, private key patterns, and reports 0 findings on the repository itself.
  - CLI smoke: `mltk doctor --json` and `mltk catalog --count` exit 0.

- [ ] **Step 2: Run pytest to verify RED**
Run: `./mltk-venv/bin/pytest tests/test_privacy_hook_and_secrets.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `src/mltk/cli.py`, `hooks/hooks.json`, `hooks/privacy-guard.py`, `scripts/secret_scan.py`, and all YAML templates under `configs/`**
Mark untested GPU/vision/tabular templates explicitly in header comments and YAML `verification_status` field.

- [ ] **Step 4: Run pytest to verify GREEN**
Run: `./mltk-venv/bin/pytest tests/test_privacy_hook_and_secrets.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**
Run: `git add src/mltk/cli.py hooks/ scripts/secret_scan.py configs/ tests/test_privacy_hook_and_secrets.py && git commit -m "feat: add CLI, privacy hook, secret scanner, and config templates"`

---

### Task 8: Claude Code Skills (11), Personas (9), Docs, and README

**Files:**
- Create:
  - `skills/{ml-guide,hardware-doctor,method-selector,model-selector,dataset-builder,dataset-gate,config-planner,training-runner,training-debugger,evaluation-and-export,cloud-gpu-budget}/SKILL.md`
  - `agents/{ml-mentor,model-architect,data-engineer,training-engineer,debugging-detective,evaluation-reviewer,export-deployment-engineer,cloud-cost-controller,privacy-guardian}.md`
  - `docs/mcp-setup.md`, `docs/cost-and-cloud-gpu.md`, `docs/verification-status.md`, `README.md`
- Test: `tests/test_plugin_structure.py`

**Interfaces:**
- Produces: Complete Claude Code plugin passing `claude plugin validate` and structural unit tests (entry/exit conditions on every skill and persona, no author-private strings, no secrets, all untested components labeled).

- [ ] **Step 1: Write failing tests in `tests/test_plugin_structure.py`**
Cover:
  - `.claude-plugin/plugin.json` valid JSON with required fields (`name`, `description`, `version`, `license`).
  - All 11 expected skills exist with YAML frontmatter (`name`, `description`) and explicit sections `Warunki wejścia` and `Warunki wyjścia`.
  - All 9 expected personas exist in `agents/` with YAML frontmatter (`name`, `description`, `tools`) and explicit sections `Warunki wejścia`, `Warunki wyjścia`, `Twarde zasady`.
  - `ml-guide` explicitly documents both `tryb nauki` and `tryb prowadzenia` and orchestrates the other skills/personas.
  - Privacy hook documentation explicitly states it is NOT a legal/security guarantee.
  - Zero author-private strings (personal paths, usernames, private tool names) anywhere in shippable plugin files. Keep the entire repository clean.
  - `claude plugin validate .` exits 0.

- [ ] **Step 2: Run pytest to verify RED**
Run: `./mltk-venv/bin/pytest tests/test_plugin_structure.py -v`
Expected: FAIL.

- [ ] **Step 3: Author all 11 skills, 9 personas, `docs/*.md`, and `README.md`**
Use clear, concise Polish with full diacritics, no em-dashes, and no "Pisane dla:" header inside `README.md`.

- [ ] **Step 4: Run full test suite + `claude plugin validate .` + secret scan**
Run: `./mltk-venv/bin/pytest -v && claude plugin validate . && ./mltk-venv/bin/python scripts/secret_scan.py .`
Expected: 100% tests PASS, `claude plugin validate` exits 0, secret scan reports 0 findings.

- [ ] **Step 5: Commit**
Run: `git add skills/ agents/ docs/ README.md tests/test_plugin_structure.py && git commit -m "feat: add skills, personas, MCP docs, and README"`

---

### Task 9: Final Whole-Branch Review, Private GitHub Repo, and Project Hub Registration

- [ ] **Step 1: Run full test suite, live E2E CLI command, `mltk doctor`, and `claude plugin validate --strict .`**
- [ ] **Step 2: Run final whole-branch code review (fresh subagent / external model check against Review Focus and spec completion criteria) and address any Critical/Important findings with RED->GREEN tests**
- [ ] **Step 3: Create private GitHub repository (`gh repo create ml-training-kit --private --source=. --push`) and register in Project Hub (`hub_register_project`)**
Expected: private repo pushed, Project Hub `.ai/` initialized and synced, working tree clean.
