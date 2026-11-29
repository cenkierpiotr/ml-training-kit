# ml-training-kit

Plugin do Claude Code, który uczy i prowadzi krok po kroku przez trening własnych modeli ML/LLM: od diagnozy sprzętu i wyboru metody, przez bramkę jakości danych i planowanie konfiguracji, po bezpieczny trening z atomowymi checkpointami, ewaluację i eksport gotowego modelu.

[English version below](#ml-training-kit-english)

## Problem i rozwiązanie

### Problem

Coraz więcej osób sprawnie pracuje z agentami AI w Claude Code: pisze skille, komendy i pipeline'y. Ale gdy przychodzi moment na wytrenowanie własnego modelu, brakuje mapy. Pytań jest mnóstwo: LoRA czy QLoRA, Unsloth czy Axolotl, ile VRAM, jaki learning rate, kiedy SFT, a kiedy DPO. Konsekwencje bywają kosztowne:

- **Pieniądze za okno**: wynajem chmurowego GPU bez realnej potrzeby, bo nikt nie sprawdził, że prompting i RAG w tym przypadku wystarczą.
- **Utrata pracy**: wielogodzinny trening pada po przerwaniu, bo zabrakło checkpointów albo zapis uciął się w połowie i zepsuł ostatni dobry stan.
- **Wyciek danych**: dane wrażliwe przez nieuwagę trafiają do logów, narzędzi do trackingu albo do chmury bez podstawy prawnej.
- **Trenowanie z rozpędu**: bardzo często trenowanie modelu to po prostu błąd, a najpierw trzeba poprawić dane albo dopracować prompty.

### Rozwiązanie

Plugin prowadzi krok po kroku przez cały cykl życia własnego modelu: diagnoza sprzętu, dobór metody, bramka jakości danych, plan konfiguracji, trening z atomowymi checkpointami, ewaluacja i eksport. Twardo pilnuje bezpieczeństwa, kosztów i jakości danych. Mówi wprost, kiedy **NIE trenować** i kiedy **najpierw poprawić dane**. Główne wejście `ml-guide` orkiestruje pozostałe 10 skillów i 9 person w dwóch trybach: **tryb nauki** (tłumaczy pojęcia i sens każdego kroku przed jego wykonaniem, z pomocą słowniczka) i **tryb prowadzenia** (sprawnie przechodzi przez procedurę i pilnuje twardych bramek).

## Co to jest i jak działa

- **Co:** plugin do Claude Code, który zamienia niepewność w powtarzalny proces treningowy: katalog 96 metod w 13 rodzinach, twarda bramka jakości danych, planer konfiguracji i silnik treningowy z bezpiecznym wznowieniem.
- **Po co:** żeby nie tracić pieniędzy na zbędne GPU, nie tracić godzin pracy przez brak checkpointów i nie narażać danych wrażliwych.
- **Dlaczego:** większość porażek z własnymi modelami wynika z decyzji podjętych na starcie, nie z samego treningu. Dlatego paczka wymusza kolejność: najpierw sprawdź, czy trening w ogóle jest potrzebny, potem zabezpiecz dane, dopiero na końcu trenuj.
- **Dla kogo:** dla osób znających pracę z agentami w Claude Code, które nigdy wcześniej nie trenowały modeli. Nie musisz znać skilli paczki ani bibliotek: wystarczy jedno główne wejście `ml-guide`, które samo dobiera kolejne etapy i persony. Testowana ścieżka uruchomieniowa obejmuje modele LLM (w tym lokalny przykład edukacyjny na CPU), klasyfikację tekstu na enkoderach, obrazy, tabele i sygnały.
- **Jak działa:** w sesji Claude wywołujesz skill `ml-guide`. On prowadzi przez 5 kroków cyklu (opisanych niżej), w razie potrzeby delegując do wyspecjalizowanych skillów (diagnoza sprzętu, selektor metod, bramka danych, planer konfiguracji, trening, ewaluacja, budżet chmurowy) i person (mentor, architekt modeli, inżynier danych, inżynier treningu, detektyw od debugowania, recenzent ewaluacji, inżynier eksportu, kontroler kosztów, strażnik prywatności). Tryb nauki tłumaczy przed każdym krokiem, tryb prowadzenia skupia się na sprawnym wykonaniu.

## Szybki start

Trzy sposoby instalacji:

```bash
# 1. Klonowanie repo i instalacja skryptem (venv + przypięte zależności)
git clone <adres-repozytorium> ml-training-kit
cd ml-training-kit
bash scripts/install.sh
```

```bash
# 2. Instalacja jako plugin Claude Code (2.1.275+)
/plugin install ml-training-kit --marketplace cenkierpiotr/ml-training-kit
```

```bash
# 3. Uruchomienie z katalogu lokalnego bez instalacji
claude --plugin-dir /sciezka/do/ml-training-kit
```

Po instalacji:

```bash
cp .env.example .env    # opcjonalnie; domyślnie telemetria i auto-push wyłączone
mltk doctor             # diagnoza sprzętu: CPU, CUDA, ROCm, MPS, VRAM, RAM, dysk, pakiety
mltk e2e --work-dir ./tmp_e2e_demo   # pełny deterministyczny przykład na CPU
```

`mltk e2e` przeprowadzi pełną ścieżkę end-to-end na małym modelu edukacyjnym na CPU: bramka datasetu, baseline, smoke test, test „przerwij i wznów”, trening, ewaluacja względem baseline, eksport i test inferencji. Bez płacenia za GPU zobaczysz, jak wygląda cały proces.

W sesji Claude wystarczy napisać, np.: „Pomóż mi wytrenować własny model, zacznijmy w trybie nauki”.

## Cykl pracy w pięciu krokach

1. **Diagnoza sprzętu**: `mltk doctor` rozpoznaje akcelerator (CPU, NVIDIA CUDA, AMD ROCm, Apple Silicon MPS), realny budżet VRAM, RAM, dysk i pakiety. Na Apple Silicon szacuje pamięć współdzieloną jako ułamek RAM. Wynik to profil sprzętowy, z którego korzystają kolejne kroki.
2. **Dobór metody**: `mltk select` najpierw sprawdza prompting i RAG (czy trening jest w ogóle potrzebny), potem reguły z `catalog/decision_rules.yaml` pod sprzęt, cel i dane. Może zwrócić „nie trenuj”, „najpierw popraw dane” albo konkretną metodę z katalogu. Obsługuje GPU CUDA/ROCm, Apple MPS i sam CPU, ma gałęzie dla małych kart (< 8 GB VRAM), klasyfikacji tekstu na enkoderach z PEFT, preferencji przy niskim VRAM, danych tabelarycznych, obrazów i sygnałów.
3. **Bramka jakości danych**: `mltk dataset-eval` weryfikuje schemat, braki, duplikaty, bliskie duplikaty, wycieki między podziałami (także po zmianie wielkości liter/spacji), rozkład klas, długości i wzorce PII. Bez zielonego światła nie ma treningu.
4. **Plan i trening**: `mltk plan` dobiera konfigurację pod sprzęt, cel, czas i profil (szybki test, zbalansowany, najlepsza jakość), z jawną niepewnością, kolejnością reakcji na OOM i ostrzeżeniem, że zmiana konfiguracji po OOM wymaga nowego katalogu biegu (fingerprint). Potem `mltk train` lub `scripts/train_ctl.sh` prowadzą trening z atomowymi checkpointami i obsługą pauzy.
5. **Ewaluacja i eksport**: wynik porównywany z baseline; `mltk export` scala adapter LoRA, zapisuje `safetensors` + tokenizer i testuje świeże wczytanie z inferencją.

## Katalog metod: 96 kart w 13 rodzinach

Każda karta w `catalog/methods.yaml` opisuje: kiedy używać, kiedy **nie** używać, format danych, podpowiedź wolumenu, wymagany sprzęt, narzędzie, metryki, częste błędy, źródło i status weryfikacji (przetestowane / szablon nieprzetestowany / tylko opis).

- **Adaptacja**: LoRA, QLoRA, DoRA, VeRA, LongLoRA, warianty LoRA (rsLoRA, LoRA+, PiSSA), full fine-tuning, zamrażanie warstw, prompt/prefix tuning, IA³, transfer learning, linear probing, adapters.
- **Alignment**: SFT, DPO, IPO, KTO, ORPo, SimPO, RLHF (PPO), GRPO, RLVR, model nagrody, RLAIF, NEFTune.
- **Efektywność**: destylacja, pruning, kwantyzacja, QAT, merge modeli, MoE.
- **Frameworki**: Unsloth, Axolotl, TRL, LLaMA-Factory, `peft`, MLX, lm-eval, serwowanie (vLLM, llama.cpp, TGI), sędzia LLM.
- **Schematy uczenia**: półnadzorowane, aktywne, curriculum, federated, differentially private, etykietowanie przez duży model, multi-task, continual, meta few-shot.
- **Skalowanie**: DDP, FSDP, DeepSpeed ZeRO, mixed precision, gradient accumulation, gradient checkpointing, stabilność treningu, optymalizatory i schedulery.
- **Typy modeli**: LLM, embeddings i rerankery, klasyfikatory, VLM, klasyfikacja/detekcja/segmentacja obrazów, dyfuzyjne, audio/mowa, szeregi czasowe i sygnały, tabele (GBDT), reinforcement learning.
- **Ponadto**: pretraining (od zera, SSL, continued, rozszerzanie tokenizera), generative adversarial, metric learning, imitation, reasoning, alternatywy bez treningu (prompting, RAG).

## Skille, persony i CLI

**11 skilli**: `ml-guide` (główne wejście) + `hardware-doctor`, `method-selector`, `model-selector`, `dataset-builder`, `dataset-gate`, `config-planner`, `training-runner`, `training-debugger`, `evaluation-and-export`, `cloud-gpu-budget`.

**9 person**: `ml-mentor`, `model-architect`, `data-engineer`, `training-engineer`, `debugging-detective`, `evaluation-reviewer`, `export-deployment-engineer`, `cloud-cost-controller`, `privacy-guardian`.

**Komendy CLI (`mltk`)**: `doctor`, `catalog`, `select`, `dataset-eval`, `plan`, `train`, `resume-test`, `export`, `secret-scan`.

Przykładowe zapytania do selektora znajdziesz w `examples/` (11 gotowych scenariuszy JSON) z mapą w `examples/README.md`.

## Twarde zasady bezpieczeństwa treningu

- **Atomowe checkpointy**: zapis przez plik tymczasowy z `fsync` i `os.replace`; przerwany zapis nigdy nie uszkodzi ostatniego dobrego stanu; retencja 3 ostatnich; osierocone pliki tymczasowe są sprzątane przy starcie.
- **Pełny stan wznowienia**: wagi, optymalizator, scheduler, stany RNG (CPU i CUDA), pozycja w danych, najlepsza metryka, fingerprint danych i konfiguracji oraz wersja kodu trenera. Wznowienie weryfikuje zgodność fingerprintu i wersji; niezgodność kończy się `ResumeError`, nigdy cichym restartem od zera.
- **Kontrola procesu**: `SIGTERM`/`SIGINT` pauzują trening (kod wyjścia `75`), plik `DONE` oznacza zakończenie; drugi sygnał w trakcie zapisu checkpointu jest ignorowany, żeby nie uszkodzić zapisu.
- **Zmiana konfiguracji po OOM** (mniejszy batch, akumulacja, checkpointing, krótszy kontekst, mniejsza ranga LoRA) zmienia fingerprint: uruchom kontynuację w nowym katalogu `run_dir` albo świadomie zacznij od zera.

## Kontrola kosztów i chmura

Wynajem płatnego GPU wymaga **jawnej zgody użytkownika** oraz **twardego limitu kosztu w USD** przed startem. Czas na instancji kalibruje się na smoke teście, a po zakończeniu lub pauzie instancja **musi** zostać zatrzymana. Szczegóły: `docs/cost-and-cloud-gpu.md`.

## Prywatność

Domyślnie używaj danych publicznych lub syntetycznych. Nie umieszczaj wrażliwych danych w logach, nazwach eksperimentów, checkpointach, serwerach MCP ani chmurze bez podstawy prawnej. Wbudowany hook prywatności (blokujący oczywiste odczyty katalogu `private_data/`) jest wyłącznie **dodatkowym zabezpieczeniem** i **nie stanowi gwarancji prawnej ani bezpieczeństwa**. `mltk secret-scan` skanuje repozytorium pod kątem przypadkowo zapisanych kluczy. Paczka nie wykonuje anonimizacji i **nie rozstrzyga podstawy prawnej RODO ani regulacji branżowych**.

## Uczciwość co do weryfikacji

**Przetestowane** (88 testów automatycznych + żywe uruchomienia): pełna ścieżka CPU end-to-end, selektor reguł, bramka danych, planer, trener (w tym test „przerwij i wznów”), eksport z inferencją.

**Nieprzetestowane lokalnie**: szablony treningu na GPU NVIDIA/AMD i Apple MPS (oparte na przypiętej dokumentacji; wymagają smoke testu i `mltk resume-test` na docelowym sprzęcie), moduł obrazów i tabel poza ścieżką LLM, zdalne MCP. Pełna tabela: `docs/verification-status.md`.

## Dokumentacja i przykłady

- [Samouczek dla początkujących (HELP.md)](HELP.md) - wszystkie funkcje paczki prostym językiem, krok po kroku.
- [Słowniczek pojęć treningu](docs/glossary.md) - 39 haseł od podstaw uczenia po LoRA, QLoRA, GRPO i GGUF.
- [Przykłady zapytań do selektora](examples/README.md) - 11 scenariuszy JSON: QLoRA na 8/24 GB, DPO, klasyfikacja tekstu, obrazy, tabele, LoRA na CPU, Apple MPS, „nie trenuj”, „nie wynajmuj GPU bez zgody”.
- [Konfiguracja MCP i bezpieczeństwo](docs/mcp-setup.md) - Hugging Face MCP, lokalny MLflow MCP, opcjonalnie W&B i RunPod.
- [Koszty i wynajem GPU w chmurze](docs/cost-and-cloud-gpu.md)
- [Status weryfikacji](docs/verification-status.md)

Zacznij od `mltk doctor`.

---

# ml-training-kit (English)

A Claude Code plugin that teaches and guides you step by step through training your own ML/LLM models: from hardware diagnosis and method selection, through a data quality gate and configuration planning, to safe training with atomic checkpoints, evaluation, and export of the finished model.

## Problem and solution

### Problem

More and more people work efficiently with AI agents in Claude Code: writing skills, commands, and pipelines. But when it comes time to train your own model, there is no map. There are plenty of questions: LoRA or QLoRA, Unsloth or Axolotl, how much VRAM, what learning rate, when SFT, and when DPO. The consequences can be expensive:

- **Money down the drain**: renting a cloud GPU without a real need because nobody checked that prompting and RAG would be enough in this case.
- **Lost work**: a multi-hour training run dies after an interruption because checkpoints were missing, or a write was cut off halfway and corrupted the last good state.
- **Data leaks**: sensitive data accidentally ends up in logs, tracking tools, or the cloud without a legal basis.
- **Training on autopilot**: very often, training a model is simply a mistake, and you first need to fix the data or improve the prompts.

### Solution

The plugin guides you step by step through the entire lifecycle of your own model: hardware diagnosis, method selection, data quality gate, configuration planning, training with atomic checkpoints, evaluation, and export. It strictly enforces safety, cost, and data quality. It says outright when **NOT to train** and when to **fix the data first**. The main entry point `ml-guide` orchestrates the other 10 skills and 9 personas in two modes: **learning mode** (explains concepts and the purpose of each step before you perform it, using a glossary) and **guided mode** (efficiently walks through the procedure and enforces hard gates).

## What it is and how it works

- **What:** a Claude Code plugin that turns uncertainty into a repeatable training process: a catalog of 96 methods across 13 families, a hard data quality gate, a configuration planner, and a training engine with safe resume.
- **Why use it:** to avoid wasting money on unnecessary GPUs, losing hours of work due to missing checkpoints, and exposing sensitive data.
- **Why:** most failures with your own models come from decisions made at the start, not from training itself. That is why the package enforces an order: first check whether training is needed at all, then secure the data, and only then train.
- **Who it is for:** people who know how to work with agents in Claude Code but have never trained models before. You do not need to know the package's skills or libraries: a single main entry point, `ml-guide`, selects the next stages and personas for you. The tested execution path covers LLMs (including a local educational CPU example), text classification on encoders, images, tabular data, and signals.
- **How it works:** in a Claude session, you invoke the `ml-guide` skill. It walks you through the 5 steps of the lifecycle (described below), delegating as needed to specialized skills (hardware diagnosis, method selector, data gate, configuration planner, training, evaluation, cloud budget) and personas (mentor, model architect, data engineer, training engineer, debugging detective, evaluation reviewer, export engineer, cost controller, privacy guardian). Learning mode explains before each step; guided mode focuses on efficient execution.

## Quick start

Three ways to install:

```bash
# 1. Clone the repo and install with the script (venv + pinned dependencies)
git clone <adres-repozytorium> ml-training-kit
cd ml-training-kit
bash scripts/install.sh
```

```bash
# 2. Install as a Claude Code plugin (2.1.275+)
/plugin install ml-training-kit --marketplace cenkierpiotr/ml-training-kit
```

```bash
# 3. Run from a local directory without installation
claude --plugin-dir /path/to/ml-training-kit
```

After installation:

```bash
cp .env.example .env    # optional; telemetry and auto-push are disabled by default
mltk doctor             # hardware diagnosis: CPU, CUDA, ROCm, MPS, VRAM, RAM, disk, packages
mltk e2e --work-dir ./tmp_e2e_demo   # full deterministic CPU example
```

`mltk e2e` will run the full end-to-end path on a small educational model on CPU: dataset gate, baseline, smoke test, interrupt and resume test, training, evaluation against the baseline, export, and inference test. Without paying for a GPU, you will see what the entire process looks like.

In a Claude session, simply write, for example: "Help me train my own model, let's start in learning mode".

## The five-step workflow

1. **Hardware diagnosis**: `mltk doctor` recognizes the accelerator (CPU, NVIDIA CUDA, AMD ROCm, Apple Silicon MPS), real VRAM budget, RAM, disk, and packages. On Apple Silicon it estimates shared memory as a fraction of RAM. The result is a hardware profile used by the next steps.
2. **Method selection**: `mltk select` first checks prompting and RAG (whether training is needed at all), then rules from `catalog/decision_rules.yaml` against hardware, goal, and data. It can return "do not train", "fix the data first", or a specific method from the catalog. It supports CUDA/ROCm GPUs, Apple MPS, and CPU only, with branches for small cards (< 8 GB VRAM), text classification on encoders with PEFT, preference tuning at low VRAM, tabular data, images, and signals.
3. **Data quality gate**: `mltk dataset-eval` verifies the schema, missing values, duplicates, near duplicates, split leaks (including case/whitespace changes), class distribution, lengths, and PII patterns. Without a green light there is no training.
4. **Plan and training**: `mltk plan` picks a configuration for your hardware, goal, time, and profile (quick test, balanced, best quality), with explicit uncertainty, an OOM reaction order, and a warning that changing the configuration after OOM requires a new run directory (fingerprint). Then `mltk train` or `scripts/train_ctl.sh` run training with atomic checkpoints and pause handling.
5. **Evaluation and export**: the result is compared against the baseline; `mltk export` merges the LoRA adapter, saves `safetensors` + tokenizer, and tests a fresh load with inference.

## Method catalog: 96 cards in 13 families

Each card in `catalog/methods.yaml` describes: when to use it, when **not** to use it, data format, volume hint, required hardware, tool, metrics, common mistakes, source, and verification status (tested / untested template / description only).

- **Adaptation**: LoRA, QLoRA, DoRA, VeRA, LongLoRA, LoRA variants (rsLoRA, LoRA+, PiSSA), full fine-tuning, layer freezing, prompt/prefix tuning, IA³, transfer learning, linear probing, adapters.
- **Alignment**: SFT, DPO, IPO, KTO, ORPo, SimPO, RLHF (PPO), GRPO, RLVR, reward model, RLAIF, NEFTune.
- **Efficiency**: distillation, pruning, quantization, QAT, model merging, MoE.
- **Frameworks**: Unsloth, Axolotl, TRL, LLaMA-Factory, `peft`, MLX, lm-eval, serving (vLLM, llama.cpp, TGI), LLM judge.
- **Learning schemes**: semi-supervised, active, curriculum, federated, differentially private, labeling by a large model, multi-task, continual, meta few-shot.
- **Scaling**: DDP, FSDP, DeepSpeed ZeRO, mixed precision, gradient accumulation, gradient checkpointing, training stability, optimizers and schedulers.
- **Model types**: LLM, embeddings and rerankers, classifiers, VLM, image classification/detection/segmentation, diffusion, audio/speech, time series and signals, tabular (GBDT), reinforcement learning.
- **Also**: pretraining (from scratch, SSL, continued, tokenizer expansion), generative adversarial, metric learning, imitation, reasoning, no-training alternatives (prompting, RAG).

## Skills, personas, and CLI

**11 skills**: `ml-guide` (main entry point) + `hardware-doctor`, `method-selector`, `model-selector`, `dataset-builder`, `dataset-gate`, `config-planner`, `training-runner`, `training-debugger`, `evaluation-and-export`, `cloud-gpu-budget`.

**9 personas**: `ml-mentor`, `model-architect`, `data-engineer`, `training-engineer`, `debugging-detective`, `evaluation-reviewer`, `export-deployment-engineer`, `cloud-cost-controller`, `privacy-guardian`.

**CLI commands (`mltk`)**: `doctor`, `catalog`, `select`, `dataset-eval`, `plan`, `train`, `resume-test`, `export`, `secret-scan`.

You will find example selector queries in `examples/` (11 ready-made JSON scenarios) with a map in `examples/README.md`.

## Hard training safety rules

- **Atomic checkpoints**: write via a temporary file with `fsync` and `os.replace`; an interrupted write never corrupts the last good state; retention of the last 3; orphaned temporary files are cleaned up at startup.
- **Full resume state**: weights, optimizer, scheduler, RNG states (CPU and CUDA), data position, best metric, data and config fingerprint, and trainer code version. Resume verifies fingerprint and version match; a mismatch ends with `ResumeError`, never a silent restart from scratch.
- **Process control**: `SIGTERM`/`SIGINT` pause training (exit code `75`), a `DONE` file means completion; a second signal during checkpoint write is ignored to avoid corrupting the write.
- **Configuration change after OOM** (smaller batch, accumulation, checkpointing, shorter context, lower LoRA rank) changes the fingerprint: run continuation in a new `run_dir` directory or deliberately start from scratch.

## Cost control and cloud

Renting a paid GPU requires **explicit user consent** and a **hard USD cost limit** before startup. Time on the instance is calibrated on a smoke test, and after completion or pause the instance **must** be stopped. Details: `docs/cost-and-cloud-gpu.md`.

## Privacy

By default, use public or synthetic data. Do not place sensitive data in logs, experiment names, checkpoints, MCP servers, or the cloud without a legal basis. The built-in privacy hook (blocking obvious reads of the `private_data/` directory) is only an **additional safeguard** and **does not constitute a legal or security guarantee**. `mltk secret-scan` scans the repository for accidentally committed keys. The package does not perform anonymization and **does not determine the legal basis under GDPR or industry regulations**.

## Honesty about verification

**Tested** (88 automated tests + live runs): full CPU end-to-end path, rule selector, data gate, planner, trainer (including the "interrupt and resume" test), export with inference.

**Not tested locally**: NVIDIA/AMD GPU and Apple MPS training templates (based on pinned documentation; require a smoke test and `mltk resume-test` on the target hardware), the image and table module outside the LLM path, remote MCP. Full table: `docs/verification-status.md`.

## Documentation and examples

- [Beginner tutorial (HELP.md, in Polish)](HELP.md) - all package features explained step by step in simple language.
- [Training glossary](docs/glossary.md) - 39 entries from learning basics to LoRA, QLoRA, GRPO, and GGUF.
- [Selector query examples](examples/README.md) - 11 JSON scenarios: QLoRA on 8/24 GB, DPO, text classification, images, tables, LoRA on CPU, Apple MPS, "do not train", "do not rent a GPU without consent".
- [MCP setup and security](docs/mcp-setup.md) - Hugging Face MCP, local MLflow MCP, optionally W&B and RunPod.
- [Costs and cloud GPU rental](docs/cost-and-cloud-gpu.md)
- [Verification status](docs/verification-status.md)

Start with `mltk doctor`.
