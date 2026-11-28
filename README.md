# ml-training-kit

Plugin do Claude Code, który uczy i prowadzi krok po kroku przez trening własnych modeli ML i LLM: od diagnozy sprzętu, wyboru metody i weryfikacji danych, przez planowanie konfiguracji i bezpieczny trening z atomowymi checkpointami, aż po ewaluację względem baseline i eksport gotowego modelu.

## Dla kogo i jak zacząć

Paczka jest zaprojektowana dla osób znających pracę z agentami w Claude Code, które zaczynają przygodę z trenowaniem własnych modeli. Nie musisz znać skilli ani bibliotek: wystarczy jedno główne wejście **`ml-guide`**, które samo dobiera kolejne etapy i persony w jednym z dwóch trybów:

- **Tryb nauki**: tłumaczy pojęcia i sens każdego kroku przed jego wykonaniem (z pomocą [słowniczka](docs/glossary.md)).
- **Tryb prowadzenia**: sprawnie przechodzi przez procedurę i pilnuje twardych bramek jakości, prywatności i kosztów.

Testowana ścieżka uruchomieniowa obejmuje modele LLM (w tym lokalny przykład edukacyjny na CPU), klasyfikację tekstu na enkoderach, obrazy (`timm`, `MONAI`), tabele i sygnały. Karty metod i szablony spoza ścieżki LLM+CPU są oznaczone jako nieprzetestowane (szczegóły w `docs/verification-status.md`).

## Instalacja i szybki start

### 1. Sklonuj repozytorium i zainstaluj środowisko Pythona

```bash
git clone <adres-repozytorium> ml-training-kit
cd ml-training-kit
bash scripts/install.sh
```

Skrypt instaluje pakiet `mltk` z przypiętymi wersjami zależności z `pyproject.toml`.

Alternatywnie zainstaluj plugin bezpośrednio z marketplace w Claude Code 2.1.275+:

```bash
/plugin install ml-training-kit --marketplace twoj-github-user/ml-training-kit
```

### 2. Skonfiguruj zmienne środowiskowe (opcjonalnie)

```bash
cp .env.example .env
```

Domyślnie telemetria, automatyczna wysyłka na Hugging Face Hub oraz budżet chmurowy są wyłączone (`HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`, `MLTK_AUTO_PUSH_TO_HUB=0`, `MLTK_CLOUD_BUDGET_LIMIT_USD=0`). Nigdy nie zapisuj kluczy API w repozytorium.

### 3. Załaduj plugin w Claude Code

```bash
claude --plugin-dir /sciezka/do/ml-training-kit
```

Następnie w sesji wywołaj główny skill `ml-guide` (np. napisz: „Pomóż mi wytrenować własny model, zacznijmy w trybie nauki”).

### 4. Pierwsze uruchomienie na własnej maszynie (działa nawet bez GPU)

```bash
mltk doctor
mltk e2e --work-dir ./tmp_e2e_demo
```

`mltk doctor` zdiagnozuje Twój sprzęt (CPU, NVIDIA CUDA, AMD ROCm, Apple Silicon MPS, VRAM, RAM, dysk i pakiety), a `mltk e2e` przeprowadzi pełny, deterministyczny przykład edukacyjny na CPU: bramka datasetu, baseline, smoke test, test „przerwij i wznów”, trening, ewaluacja względem baseline, eksport i test inferencji.

## Cykl pracy w pięciu krokach

1. **Diagnoza sprzętu**: `mltk doctor` rozpoznaje akcelerator (CUDA, ROCm, Apple MPS, sam CPU), realny budżet VRAM i pakiety. Na Apple Silicon szacuje pamięć współdzieloną jako ułamek RAM.
2. **Dobór metody**: `mltk select` (skille `method-selector`, `model-selector`) sprawdza najpierw prompting i RAG, potem reguły z `catalog/decision_rules.yaml`. Może zwrócić „nie trenuj”, „najpierw popraw dane” albo konkretną metodę.
3. **Bramka danych**: `mltk dataset-eval` weryfikuje schemat, braki, duplikaty, wycieki między podziałami, rozkład klas i wzorce PII; most PDF/OCR konwertuje dokumenty do formatu treningowego.
4. **Plan i trening**: `mltk plan` dobiera konfigurację pod sprzęt, cel i czas (z jawną niepewnością i kolejnością reakcji na OOM), potem `mltk train` lub `scripts/train_ctl.sh` prowadzą trening z checkpointami i obsługą pauzy.
5. **Ewaluacja i eksport**: `mltk export` scala adapter LoRA, zapisuje `safetensors` + tokenizer i testuje świeże wczytanie z inferencją; wynik porównywany z baseline.

## Co zawiera paczka

### Główne komendy CLI (`mltk`)

- `mltk doctor` (`--json`): diagnoza sprzętu, akceleratorów i zainstalowanych pakietów.
- `mltk catalog`: przegląd katalogu metod treningu (`catalog/methods.yaml`): 13 rodzin metod i statusy weryfikacji.
- `mltk select`: dobór metody z reguł `catalog/decision_rules.yaml`. Obsługuje GPU CUDA/ROCm, Apple MPS i sam CPU (pole `accelerator`), ma gałęzie dla: małych kart (< 8 GB VRAM), klasyfikacji tekstu na enkoderach z PEFT (zamiast generatywnego SFT), preferencji przy niskim VRAM (SFT na `chosen` zamiast DPO), danych tabelarycznych, obrazów i sygnałów. Zawsze najpierw rozważa prompting i RAG.
- `mltk dataset-eval`: twarda bramka jakości danych (schemat, braki, duplikaty, bliskie duplikaty, wycieki między podziałami, rozkład klas, długości, wzorce PII).
- `mltk plan`: dobór konfiguracji pod sprzęt, cel, profil (`szybki test`, `zbalansowany`, `najlepsza jakość`), czas i budżet, z jawną informacją o niepewności, kolejnością reakcji na OOM i ostrzeżeniem, że zmiana konfiguracji po OOM wymaga nowego katalogu biegu (fingerprint).
- `mltk train` i `mltk resume-test`: silnik treningowy z baseline, smoke testem, atomowymi checkpointami (retencja 3 ostatnich), obsługą `SIGTERM` (kod wyjścia `75`), znacznikiem `DONE` i twardą blokadą cichego restartu od zera (`ResumeError`).
- `scripts/train_ctl.sh`: uruchamianie, status, pauza i wznawianie długich treningów w tle niezależnie od sesji Claude.
- `mltk export`: scalenie adaptera LoRA, zapis `safetensors` + tokenizera i test świeżego wczytania z inferencją.
- `mltk secret-scan`: skanowanie repozytorium pod kątem przypadkowo zapisanych sekretów.

### Skille (11) i persony (9)

- **Główne wejście**: `ml-guide` (orkiestruje pozostałe 10 skilli: `hardware-doctor`, `method-selector`, `model-selector`, `dataset-builder`, `dataset-gate`, `config-planner`, `training-runner`, `training-debugger`, `evaluation-and-export`, `cloud-gpu-budget`).
- **Persony (`agents/`)**: `ml-mentor`, `model-architect`, `data-engineer`, `training-engineer`, `debugging-detective`, `evaluation-reviewer`, `export-deployment-engineer`, `cloud-cost-controller`, `privacy-guardian`.

### Frameworki i narzędzia w katalogu metod

Rodzina `frameworks` w katalogu opisuje narzędzia, w których realnie uruchamia się trening: Unsloth, Axolotl, TRL, LLaMA-Factory i bibliotekę `peft` (karty wyjaśniają, kiedy wybrać które), MLX do treningu na Apple Silicon oraz lm-eval do standaryzowanej ewaluacji. Dopełnieniem są karty serwowania wytrenowanego modelu (vLLM, llama.cpp) i sędziego LLM oceniającego jakość odpowiedzi. Wszystkie mają status „tylko opis”: pomagają wybrać narzędzie, a szczegóły techniczne prowadzą szablony w `configs/` i skille.

### Przykładowe zapytania (`examples/`)

11 gotowych scenariuszy do skopiowania i dostosowania, po jednym pliku JSON na przypadek: fine-tuning QLoRA na 8-24 GB, pary preferencji (DPO i wariant małowolumowy), klasyfikacja tekstu, klasyfikacja obrazów, tabele, LoRA na CPU, Apple MPS, „nie trenuj” przy za mało danych oraz „nie wynajmuj GPU bez zgody i limitu”. Mapa scenariuszy i instrukcja: [examples/README.md](examples/README.md).

### Konfiguracje MCP i kontrola kosztów

- **MCP (`docs/mcp-setup.md`, `.mcp.json`)**: domyślnie Hugging Face MCP (`https://huggingface.co/mcp?login`) oraz lokalny MLflow MCP (`mlflow mcp run`, `mlflow[mcp]>=3.5.1`). Opcjonalnie udokumentowano W&B (`https://mcp.withwandb.com/mcp`) i RunPod (`https://mcp.runpod.io/`).
- **Płatne GPU (`docs/cost-and-cloud-gpu.md`)**: wymagana jawna zgoda użytkownika oraz twardy limit kosztu przed wynajęciem instancji, kalibracja na smoke teście i obowiązkowe zatrzymywanie maszyny po zakończeniu lub pauzie.

## Twarde zasady bezpieczeństwa treningu

- **Atomowe checkpointy**: zapis przez plik tymczasowy z `fsync` i `os.replace`; przerwany zapis nigdy nie uszkodzi ostatniego dobrego stanu; osierocone pliki tymczasowe są sprzątane przy starcie.
- **Pełny stan wznowienia**: wagi, optymalizator, scheduler, stany RNG (CPU i CUDA), pozycja w danych, najlepsza metryka, fingerprint danych i konfiguracji oraz wersja kodu trenera. Wznowienie weryfikuje zgodność fingerprintu i wersji; niezgodność kończy się `ResumeError`, nigdy cichym restartem od zera.
- **Kontrola procesu**: `SIGTERM`/`SIGINT` pauzują trening (kod wyjścia `75`), plik `DONE` oznacza zakończenie; drugi sygnał w trakcie zapisu checkpointu jest ignorowany, żeby nie uszkodzić zapisu.
- **Zmiana konfiguracji po OOM** (mniejszy batch, akumulacja, checkpointing, krótszy kontekst, mniejsza ranga LoRA) zmienia fingerprint: uruchom kontynuację w nowym katalogu `run_dir` albo świadomie zacznij od zera.

## Prywatność i granice odpowiedzialności

- Domyślnie używaj danych publicznych lub syntetycznych. Nie umieszczaj wrażliwych danych w logach, nazwach eksperymentów, checkpointach, serwerach MCP ani chmurze bez podstawy prawnej.
- Wbudowany hook prywatności (`hooks/privacy-guard.py`, blokujący oczywiste odczyty katalogu `private_data/`) jest wyłącznie **dodatkowym zabezpieczeniem** i **nie stanowi gwarancji prawnej ani bezpieczeństwa**.
- Paczka `ml-training-kit` nie wykonuje anonimizacji i **nie rozstrzyga podstawy prawnej RODO ani regulacji branżowych**.

## Dokumentacja szczegółowa

- [Słowniczek pojęć treningu](docs/glossary.md)
- [Przykłady zapytań do selektora](examples/README.md)
- [Konfiguracja MCP i bezpieczeństwo](docs/mcp-setup.md)
- [Koszty i wynajem GPU w chmurze](docs/cost-and-cloud-gpu.md)
- [Status weryfikacji (CPU vs nieprzetestowane ścieżki)](docs/verification-status.md)

---
