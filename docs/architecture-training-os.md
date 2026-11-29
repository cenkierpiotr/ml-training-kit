# Architektura Training OS (Filar A + B + C)

Ten dokument opisuje ewolucje `ml-training-kit` z pojedynczego pluginu edukacyjnego w **Vendor-Agnostic Training OS**: warstwe orkiestracji i bezpieczenstwa nad istniejacymi silnikami open source.

## Trzy filary architektury

### Filar A: Bezpieczny Control Plane i kontrakt 4 artefaktow
- **Zero ciezkich zaleznosci w rdzeniu:** `mltk-core` wymaga wylacznie `pyyaml`, `pydantic` i `psutil`.
- **Kontrakt 4 plikow JSON (`src/mltk/contracts.py`):**
  1. `dataset_gate.json`: twarda bramka danych (schemat, wycieki, `group_field`, `time_field`, PII, skrot SHA256).
  2. `train_manifest.json`: stan biegu zapisywany przez `mltk-supervisor`.
  3. `eval_report.json`: porownanie `candidate vs baseline` poza samym loss (`PROMOTE` / `REJECT`).
  4. `export_report.json`: weryfikacja wyeksportowanego artefaktu i kontrola regresji.
- **Uniwersalny nadzorca (`src/mltk/supervisor.py`):** blokada `flock`, obsluga `SIGTERM -> kod 75`, `DONE` po zakonczeniu oraz automatyczny **stop-loss** (`max_wall_seconds`, `max_cost_usd`, `nan_divergence` -> kod `76`).

### Filar B: 4-osiowy katalog i rejestr `TrainingAdapter`
- **Rozdzial metod od frameworkow:** `catalog/methods.yaml` (124 metody w 13 rodzinach z tagami osi: paradygmat, stadium cyklu zycia, modalnosc, efektywnosc i `trust_tier`) oraz `catalog/frameworks.yaml` (32 narzedzia OSS z izolacja `uv`/OCI).
- **Jawne Trust Tiers:** `verified_cpu`, `verified_gpu`, `runnable`, `reference`.
- **Rejestr adapterow (`src/mltk/adapters/`):**
  - Rdzeniowe adaptery Fazy 1: `dspy_gepa` (0 GPU), `tabular_gbdt` (z atomowym `interrupt -> resume`), `trl_llm` (CPU `lora` E2E + szablony GPU).
  - Deklaratywne Domain Packs: `vision_timm`, `diffusion_flow`, `embeddings_st`, `timeseries_chronos`, `audio_whisper`, `agentic_rl_verl`, `pretrain_torchtitan`, `robotics_lerobot`, `graph_sciml`.

### Filar C: Autonomiczna petla, brak lock-inu i interfejs cross-harness
- **`mltk loop` (`src/mltk/loop.py`):** petla eksperymentalna (`--target prompt|weights`) w duchu `autoresearch`: hipoteza -> bieg z budzetem -> ocena holdout -> `KEEP` / `REVERT`.
- **`mltk eject` (`src/mltk/eject.py`):** eksportuje czysty, samodzielny projekt z wlasnym `pyproject.toml` i `run.sh` bez zaleznosci od `mltk`.
- **`mltk matrix` (`src/mltk/matrix.py`):** generuje przefiltrowana macierz metod i Trust Tiers w `json`, `md` oraz samodzielnym `html`.
- **Wtyczki zewnetrzne:** odkrywanie dodatkowych adapterow przez `entry_points` (`mltk.adapters`) oraz wspolny przewodnik `AGENTS.md`.
